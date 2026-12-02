"""
GCSE learning pathway helpers.

GCSE students are ordinary `student` accounts carrying a server-managed `profile["gcse"]` marker.
GCSE subject modules are ordinary class modules carrying `module_metadata["gcse"]`. Neither marker can be set
through the public API (`PATCH /me` preserves it, module creation only writes `emoji`), so only registration
and the seed script create them.

Everything here is switched by `GCSE_ENABLED`, off by default.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from fastapi import HTTPException
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Enrolment, Module, User
from app.logging_config import get_logger

log = get_logger(__name__)

GCSE_KEY = "gcse"
LEARNING_PROFILE_GCSE = "gcse"


def is_gcse_module(module: Module) -> bool:
    meta = getattr(module, "module_metadata", None)
    return isinstance(meta, dict) and isinstance(meta.get(GCSE_KEY), dict)


def is_published_gcse_module(module: Module) -> bool:
    return (
        is_gcse_module(module)
        and (module.module_metadata or {}).get(GCSE_KEY, {}).get("published") is True
        and module.status == "active"
        and module.access_type == "class"
    )


def is_internal_email(email: str | None) -> bool:
    return bool(email) and email.strip().lower() in get_settings().gcse_internal_email_list


def gcse_open_to(user: User | None = None, email: str | None = None) -> bool:
    """May this person use GCSE right now? Everyone when enabled; otherwise admins and the internal allowlist."""
    if get_settings().gcse_enabled:
        return True
    if user is not None and user.role == "admin":
        return True
    return is_internal_email(email or (user.email if user is not None else None))


def assert_gcse_module_visible(module: Module, user: User) -> None:
    """404 (not 403, so existence isn't revealed) when a GCSE module is requested while GCSE is closed to this user."""
    if not is_gcse_module(module):
        return
    if module.owner_id == user.id or gcse_open_to(user):
        return
    raise HTTPException(status_code=404, detail="Module not found")


def not_gcse_clause():
    """SQL filter that keeps only non-GCSE modules (NULL metadata counts as non-GCSE)."""
    return or_(Module.module_metadata.is_(None), ~Module.module_metadata.has_key(GCSE_KEY))  # noqa: W601


def has_gcse_profile(user: User) -> bool:
    return user.learning_profile is not None


def gcse_quiz_title(module: Module, topic: str | None) -> str | None:
    """A quiz on a GCSE curriculum topic is titled with the topic: that is how its score becomes topic progress. None otherwise."""
    topic = (topic or "").strip()
    return topic[:255] if topic and is_gcse_module(module) else None


def set_tier(user: User, tier: str) -> None:
    """Record the student's tier in the server-managed GCSE marker. A new dict is assigned so SQLAlchemy sees the JSONB change."""
    profile = dict(user.profile or {})
    gcse = dict(profile.get(GCSE_KEY) or {})
    gcse["tier"] = tier
    profile[GCSE_KEY] = gcse
    user.profile = profile


VALID_EXAM_BOARDS = {"aqa", "edexcel", "ocr"}


def new_gcse_profile(exam_board: str | None = None) -> dict:
    board = exam_board.lower() if exam_board and exam_board.lower() in VALID_EXAM_BOARDS else None
    return {GCSE_KEY: {"since": datetime.now(timezone.utc).isoformat(), "tier": None, "exam_board": board}}


def merge_profile_update(existing: dict | None, incoming: dict) -> dict:
    """User-supplied profile data replaces theirs, but the server-managed GCSE marker can neither be added nor removed."""
    merged = {k: v for k, v in incoming.items() if k != GCSE_KEY}
    if isinstance(existing, dict) and GCSE_KEY in existing:
        merged[GCSE_KEY] = existing[GCSE_KEY]
    return merged


async def ensure_gcse_enrolments(db: AsyncSession, user: User) -> int:
    """
    Enrol a GCSE student in every published GCSE subject module. Idempotent and safe to retry (registration and every login
    call it): existing enrolments, including ones the student archived or left, are never touched or duplicated.
    Returns the number of new enrolments. Never raises: a failure is logged and the next login retries.
    """
    if not has_gcse_profile(user) or not gcse_open_to(user):
        return 0
    created = 0
    try:
        modules = (await db.execute(select(Module).where(Module.module_metadata.has_key(GCSE_KEY)))).scalars().all()  # noqa: W601
        have = {
            r[0] for r in (await db.execute(select(Enrolment.module_id).where(Enrolment.student_id == user.id))).all()
        }
        for module in modules:
            if not is_published_gcse_module(module) or module.id in have:
                continue
            try:
                async with db.begin_nested():
                    db.add(Enrolment(id=uuid.uuid4(), student_id=user.id, module_id=module.id, status="active"))
                created += 1
            except IntegrityError:
                continue  # enrolled concurrently
        await db.commit()
    except Exception as exc:  # noqa: BLE001
        await db.rollback()
        log.error("gcse_enrol_failed", user_id=str(user.id), error_type=type(exc).__name__, error=str(exc))
        return 0
    if created:
        log.info("gcse_enrolled", user_id=str(user.id), modules=created)
    return created
