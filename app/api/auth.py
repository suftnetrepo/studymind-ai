"""
Authentication endpoints — Sprint 1.
AUTH-01: Register
AUTH-02: Login → JWT access + refresh tokens
AUTH-03: Refresh access token
AUTH-04: Logout (revoke refresh token)
AUTH-08: Get current user profile (/me)
"""
from __future__ import annotations

import time
import uuid
import asyncio
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request, status
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import require_auth
from app.auth.security import (
    create_access_token,
    generate_refresh_token,
    hash_password,
    hash_refresh_token,
    refresh_token_expiry,
    verify_login,
)
from app.config import get_settings
from app.gcse import (
    ensure_gcse_enrolments, gcse_open_to, has_gcse_profile, merge_profile_update, new_gcse_profile,
)
from app.db.engine import get_db
from app.db.models import RefreshToken, User, PasswordResetToken, MagicToken
from app.db.schemas import (
    ForgotPasswordRequest,
    LoginRequest,
    RefreshRequest,
    RegisterRequest,
    TokenResponse,
    UserSchema,
    UserUpdateRequest,
)
from app.logging_config import get_logger
from app.email.welcome import send_welcome_email
from app.auth.recovery import new_recovery_token, hash_recovery_token, recovery_expiry, recovery_configured, send_recovery_email
from app.auth.magic import new_magic_token, hash_magic_token, magic_token_expiry
from pydantic import BaseModel, EmailStr, Field

log    = get_logger(__name__)
router = APIRouter(prefix="/api/auth", tags=["auth"])


# ── Public app config (which sign-up roles are open) ────────────────────────

@router.get("/config")
async def public_config():
    s = get_settings()
    return {"enabled_roles": s.enabled_role_list, "gcse_enabled": s.gcse_enabled}


# ── AUTH-01: Register ──────────────────────────────────────────────────────

@router.post("/register", response_model=UserSchema, status_code=201)
async def register(body: RegisterRequest, background_tasks: BackgroundTasks, db: AsyncSession = Depends(get_db)):
    """Register a new user account. Role must be one of: lecturer | student | self_learner."""

    # Admin accounts are provisioned by staff (seed script / database), never self-served.
    if body.role == "admin":
        raise HTTPException(status_code=403, detail="Admin accounts cannot be created through registration")

    # GCSE sign-up is its own gated path: student accounts carrying the GCSE learning profile. It is closed unless
    # GCSE_ENABLED is on (or the email is on the internal allowlist), and it does not open general student sign-up.
    is_gcse = body.learning_profile == "gcse"
    if is_gcse:
        if body.role != "student":
            raise HTTPException(status_code=422, detail="GCSE accounts are student accounts")
        if not gcse_open_to(email=body.email):
            raise HTTPException(status_code=403, detail="GCSE sign-up isn't open yet.")

    # Launch gating: only the roles switched on in ENABLED_ROLES can sign up.
    if not is_gcse and body.role not in get_settings().enabled_role_list:
        raise HTTPException(
            status_code=403,
            detail="Sign-up for this account type isn't open yet. Choose Self-learner to get started.",
        )

    # Check email uniqueness
    existing = await db.execute(select(User).where(User.email == body.email))
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists",
        )

    user = User(
        id=uuid.uuid4(),
        email=body.email,
        password_hash=hash_password(body.password),
        full_name=body.full_name,
        role=body.role,
        is_active=True,
        is_verified=False,   # email verification — Phase 2
        profile=new_gcse_profile() if is_gcse else None,
    )
    db.add(user)
    await db.commit()
    await db.refresh(user)

    log.info("user_registered", user_id=str(user.id), role=user.role, gcse=is_gcse)
    if is_gcse:
        # Best effort: a failure never blocks sign-up and the next login retries.
        await ensure_gcse_enrolments(db, user)
        await db.refresh(user)
    # Welcome message after the response is sent; a delivery problem never affects sign-up.
    background_tasks.add_task(send_welcome_email, user.email, user.full_name, user.role)
    return user


# ── Simple password reset (email + new password) ──────────────────────────
# Deliberately email-free for the launch stage. To limit abuse it only works for self-learner
# accounts (never staff or institution accounts), is rate limited, and signs out every device.

_RESET_ATTEMPTS: dict[str, list[float]] = {}


def _throttle(key: str, limit: int, window_s: int = 3600) -> bool:
    now = time.time()
    hits = [t for t in _RESET_ATTEMPTS.get(key, []) if now - t < window_s]
    if len(hits) >= limit:
        _RESET_ATTEMPTS[key] = hits
        return False
    hits.append(now)
    _RESET_ATTEMPTS[key] = hits
    return True


@router.post("/forgot-password")
async def forgot_password(
    body: ForgotPasswordRequest,
    request: Request,
):
    """Fail closed: legacy email-only password changes are unsafe.

    A verified, single-use recovery flow must replace this endpoint before
    password recovery can be re-enabled. Never change credentials here.
    """
    raise HTTPException(
        status_code=410,
        detail="Password recovery is temporarily unavailable. Please contact support.",
    )


class RecoveryRequest(BaseModel):
    email: EmailStr


class RecoveryConfirm(BaseModel):
    token: str = Field(min_length=30, max_length=256)
    new_password: str = Field(min_length=8, max_length=128)


RECOVERY_LINKS_PER_HOUR = 3


async def _deliver_recovery_email(email: str, full_name: str, raw_token: str) -> None:
    try:
        await send_recovery_email(email, full_name, raw_token)
    except Exception as exc:
        log.error("recovery_delivery_failed", error_type=type(exc).__name__)


@router.post("/password-recovery/request", status_code=202)
async def request_password_recovery(
    body: RecoveryRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """Email a one-time reset link without revealing account existence, through the answer or through its timing."""
    if not recovery_configured():
        raise HTTPException(status_code=503, detail="Password recovery is temporarily unavailable.")
    ip = request.client.host if request.client else "unknown"
    email = body.email.lower()
    if not (_throttle(f"recovery-ip:{ip}", 10) and _throttle(f"recovery-email:{email}", RECOVERY_LINKS_PER_HOUR)):
        raise HTTPException(status_code=429, detail="Too many attempts. Please try later.")
    # The row lock makes concurrent requests for one account count each other's links.
    user = (await db.execute(
        select(User).where(User.email == email, User.is_active == True).with_for_update()  # noqa: E712
    )).scalar_one_or_none()
    if user is not None:
        # The in-memory limit above is per worker and resets on restart; this one is shared. Over the limit nothing is
        # sent, and the answer stays the same.
        recent = await db.scalar(select(func.count(PasswordResetToken.id)).where(
            PasswordResetToken.user_id == user.id,
            PasswordResetToken.created_at > datetime.now(timezone.utc) - timedelta(hours=1),
        ))
        if (recent or 0) < RECOVERY_LINKS_PER_HOUR:
            # Only the newest link works.
            await db.execute(update(PasswordResetToken).where(
                PasswordResetToken.user_id == user.id, PasswordResetToken.used == False,  # noqa: E712
            ).values(used=True))
            raw, digest = new_recovery_token()
            db.add(PasswordResetToken(user_id=user.id, token_hash=digest, expires_at=recovery_expiry(), used=False))
            await db.commit()
            # Sent after the response, so a registered address does not take longer to answer.
            background_tasks.add_task(_deliver_recovery_email, user.email, user.full_name, raw)
    return {"message": "If an eligible account exists, a reset link will be sent."}


@router.post("/password-recovery/confirm", status_code=204)
async def confirm_password_recovery(
    body: RecoveryConfirm,
    db: AsyncSession = Depends(get_db),
):
    """Consume the hashed token once, change password, revoke all refresh tokens."""
    if not recovery_configured():
        raise HTTPException(status_code=503, detail="Password recovery is temporarily unavailable.")
    if not any(c.isupper() for c in body.new_password) or not any(c.isdigit() for c in body.new_password):
        raise HTTPException(status_code=422, detail="Password requires an uppercase letter and a digit.")
    token = (await db.execute(select(PasswordResetToken).where(
        PasswordResetToken.token_hash == hash_recovery_token(body.token),
    ).with_for_update())).scalar_one_or_none()
    now = datetime.now(timezone.utc)
    if token is None or token.used or token.expires_at < now:
        raise HTTPException(status_code=400, detail="Reset link is invalid or expired.")
    user = (await db.execute(select(User).where(User.id == token.user_id).with_for_update())).scalar_one_or_none()
    if user is None or not user.is_active:
        raise HTTPException(status_code=400, detail="Reset link is invalid or expired.")
    user.password_hash = hash_password(body.new_password)
    token.used = True
    # Invalidate all other outstanding reset links for this account.
    await db.execute(
        PasswordResetToken.__table__.update().where(
            PasswordResetToken.user_id == user.id,
            PasswordResetToken.used == False,
        ).values(used=True)
    )
    # Sign out every device: revoke all refresh sessions and any unused mobile-to-web sign-in link. Access JWTs already
    # issued stay valid until they expire (JWT_ACCESS_TOKEN_EXPIRE_MINUTES).
    await db.execute(delete(MagicToken).where(MagicToken.user_id == user.id))
    await db.execute(
        RefreshToken.__table__.update().where(RefreshToken.user_id == user.id).values(revoked=True)
    )
    await db.commit()
    log.info("password_recovered", user_id=str(user.id))


# ── AUTH-02: Login ─────────────────────────────────────────────────────────

@router.post("/login", response_model=TokenResponse)
async def login(
    body: LoginRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    """Authenticate and receive access + refresh tokens."""

    result = await db.execute(select(User).where(User.email == body.email))
    user   = result.scalar_one_or_none()

    if not verify_login(body.password, user.password_hash if user else None) or user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is deactivated — contact support",
        )

    # Issue tokens
    access_token          = create_access_token(str(user.id), user.role, user.email)
    raw_refresh, hashed   = generate_refresh_token()
    s                     = get_settings()

    rt = RefreshToken(
        user_id=user.id,
        token_hash=hashed,
        expires_at=refresh_token_expiry(),
        device_info=request.headers.get("User-Agent", "")[:255],
    )
    db.add(rt)

    # Update last login
    user.last_login = datetime.now(timezone.utc)
    await db.commit()

    # Reconcile GCSE subject enrolments (idempotent, never blocks sign-in).
    if has_gcse_profile(user):
        await ensure_gcse_enrolments(db, user)

    log.info("user_login", user_id=str(user.id), role=user.role)

    return TokenResponse(
        access_token=access_token,
        refresh_token=raw_refresh,
        token_type="bearer",
        expires_in=s.jwt_access_token_expire_minutes * 60,
    )


# ── AUTH-02: Refresh access token ─────────────────────────────────────────

@router.post("/refresh", response_model=TokenResponse)
async def refresh_token(body: RefreshRequest, db: AsyncSession = Depends(get_db)):
    """Exchange a valid refresh token for a new access token."""

    hashed = hash_refresh_token(body.refresh_token)
    result = await db.execute(
        select(RefreshToken).where(
            RefreshToken.token_hash == hashed,
            RefreshToken.revoked == False,
        )
    )
    rt = result.scalar_one_or_none()

    invalid_exc = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired refresh token",
    )

    if not rt:
        raise invalid_exc
    if rt.expires_at.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc):
        rt.revoked = True
        await db.commit()
        raise invalid_exc

    # Load user
    user_result = await db.execute(select(User).where(User.id == rt.user_id))
    user        = user_result.scalar_one_or_none()
    if not user or not user.is_active:
        raise invalid_exc

    # Rotate: revoke old, issue new
    rt.revoked           = True
    new_raw, new_hashed  = generate_refresh_token()
    s                    = get_settings()

    new_rt = RefreshToken(
        user_id=rt.user_id,
        token_hash=new_hashed,
        expires_at=refresh_token_expiry(),
        device_info=rt.device_info,
    )
    db.add(new_rt)

    new_access = create_access_token(str(user.id), user.role, user.email)
    await db.commit()

    log.info("token_refreshed", user_id=str(user.id))

    return TokenResponse(
        access_token=new_access,
        refresh_token=new_raw,
        token_type="bearer",
        expires_in=s.jwt_access_token_expire_minutes * 60,
    )


# ── AUTH-04: Logout ────────────────────────────────────────────────────────

@router.post("/logout", status_code=204)
async def logout(body: RefreshRequest, db: AsyncSession = Depends(get_db)):
    """Revoke the provided refresh token. Client should discard the access token."""

    hashed = hash_refresh_token(body.refresh_token)
    result = await db.execute(
        select(RefreshToken).where(RefreshToken.token_hash == hashed)
    )
    rt = result.scalar_one_or_none()
    if rt:
        rt.revoked = True
        await db.commit()
    # Always return 204 — do not reveal whether the token existed


# ── GET /me ────────────────────────────────────────────────────────────────

@router.get("/me", response_model=UserSchema)
async def get_me(current_user: User = Depends(require_auth)):
    """Return the currently authenticated user's profile."""
    return current_user


@router.patch("/me", response_model=UserSchema)
async def update_me(
    body: UserUpdateRequest,
    current_user: User = Depends(require_auth),
    db: AsyncSession = Depends(get_db),
):
    """Update the current user's name or profile data."""
    if body.full_name is not None:
        current_user.full_name = body.full_name
    if body.profile is not None:
        # The server-managed GCSE marker can't be added or removed from here.
        current_user.profile = merge_profile_update(current_user.profile, body.profile)
    await db.commit()
    await db.refresh(current_user)
    return current_user


# ── DELETE /me (App Store guideline 5.1.1(v): in-app account deletion) ──────

@router.delete("/me", status_code=204)
async def delete_me(
    current_user: User = Depends(require_auth),
    db: AsyncSession = Depends(get_db),
):
    """
    Permanently delete the signed-in account and everything it owns: modules, documents, indexed
    chunks, chats, quizzes, flashcards, summaries and activity. Admins are removed by staff only.
    """
    if current_user.role == "admin":
        raise HTTPException(status_code=403, detail="Administrator accounts must be removed by staff")

    from sqlalchemy import delete as sa_delete, union
    from app.db.models import Document, Module, ModuleDocument
    from app.retrieval.typesense_client import delete_document_chunks, get_typesense_client

    owned_modules = select(Module.id).where(Module.owner_id == current_user.id)
    rows = await db.execute(union(
        select(Document.id).where(Document.owner_id == current_user.id),
        select(ModuleDocument.document_id).where(ModuleDocument.module_id.in_(owned_modules)),
    ))
    doc_ids = [str(r[0]) for r in rows.all()]

    # Remove the search index entries first; a failure here must not leave the account half-deleted.
    def _purge():
        client = get_typesense_client()
        for doc_id in doc_ids:
            try:
                delete_document_chunks(client, doc_id)
            except Exception as exc:
                log.warning("account_delete_chunk_purge_failed", document_id=doc_id, error=str(exc))

    import asyncio
    await asyncio.get_running_loop().run_in_executor(None, _purge)

    if doc_ids:
        await db.execute(sa_delete(Document).where(Document.id.in_([uuid.UUID(d) for d in doc_ids])))
    await db.delete(current_user)
    await db.commit()
    log.info("account_deleted", user_id=str(current_user.id), documents=len(doc_ids))


@router.get("/learning-overview")
async def learning_overview(
    current_user: User = Depends(require_auth),
    db: AsyncSession = Depends(get_db),
):
    """Authenticated summary of the caller's account and learning modules.

    Additive endpoint for Web integration. Does not mutate existing records.
    """
    from sqlalchemy import func
    from app.db.models import Enrolment, Module
    from app.gcse import not_gcse_clause

    owned_count = await db.scalar(
        select(func.count(Module.id)).where(Module.owner_id == current_user.id)
    )
    enrolled_query = (
        select(func.count(Enrolment.id))
        .join(Module, Module.id == Enrolment.module_id)
        .where(
            Enrolment.student_id == current_user.id,
            Enrolment.status == "active",
            Module.owner_id != current_user.id,
        )
    )
    if not gcse_open_to(current_user):
        enrolled_query = enrolled_query.where(not_gcse_clause())
    enrolled_count = await db.scalar(enrolled_query)
    user_out = {
        "id": str(current_user.id),
        "email": current_user.email,
        "full_name": current_user.full_name,
        "role": current_user.role,
    }
    # Added only for GCSE students, and only while GCSE is open to them, so every other account's payload is unchanged
    # and a closed GCSE leaves no trace in the UI.
    learning_profile = getattr(current_user, "learning_profile", None)
    if learning_profile is not None and gcse_open_to(current_user):
        user_out["learning_profile"] = learning_profile
    return {
        "user": user_out,
        "modules": {"owned": owned_count or 0, "enrolled": enrolled_count or 0},
    }


# ── Magic-link: mobile → web handoff ────────────────────────────────────────

@router.post("/magic-link", status_code=201)
async def create_magic_link(
    current_user: User = Depends(require_auth),
    db: AsyncSession = Depends(get_db),
):
    """Generate a single-use magic token for the authenticated mobile user.

    The mobile app uses this to hand the user off to the web billing page
    without requiring them to sign in again.  Token is valid for 10 minutes.
    """
    # Purge any existing unused tokens for this user (one at a time is enough)
    existing = (await db.execute(
        select(MagicToken).where(
            MagicToken.user_id == current_user.id,
            MagicToken.used == False,  # noqa: E712
        )
    )).scalars().all()
    for t in existing:
        await db.delete(t)

    raw, token_hash = new_magic_token()
    db.add(MagicToken(
        user_id=current_user.id,
        token_hash=token_hash,
        expires_at=magic_token_expiry(),
        used=False,
    ))
    await db.commit()
    # Raw token returned once — never stored, never logged
    return {"token": raw}


class MagicVerifyRequest(BaseModel):
    token: str


@router.post("/magic-verify")
async def verify_magic_link(
    body: MagicVerifyRequest,
    db: AsyncSession = Depends(get_db),
):
    """Exchange a raw magic token for a JWT pair.

    Called by the web app's /auth/magic page.  Single-use and time-limited.
    Returns the same shape as /api/auth/login so the web can set its session.
    """
    invalid = HTTPException(status_code=400, detail="Magic link is invalid or has expired.")

    token_hash = hash_magic_token(body.token)
    record = (await db.execute(
        select(MagicToken).where(MagicToken.token_hash == token_hash)
    )).scalar_one_or_none()

    if record is None or record.used:
        raise invalid
    if record.expires_at.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc):
        raise invalid

    # Mark used before issuing tokens (prevents replay on concurrent requests)
    record.used = True
    await db.flush()

    user = (await db.execute(
        select(User).where(User.id == record.user_id)
    )).scalar_one_or_none()
    if user is None or not user.is_active:
        raise invalid

    # Issue a full JWT pair so the web can establish a normal session
    access_token = create_access_token(str(user.id), user.role, user.email)
    refresh_token_raw, refresh_token_hash = generate_refresh_token()
    db.add(RefreshToken(
        user_id=user.id,
        token_hash=refresh_token_hash,
        expires_at=refresh_token_expiry(),
    ))
    await db.commit()

    return {
        "access_token": access_token,
        "refresh_token": refresh_token_raw,  # raw token, single use
        "token_type": "bearer",
        "user": {
            "id": str(user.id),
            "email": user.email,
            "full_name": user.full_name,
            "role": user.role,
        },
    }
