"""
Password hashing and JWT token management.
Uses passlib (bcrypt) for passwords and python-jose for JWT.
"""
from __future__ import annotations
import hashlib
import secrets
from functools import lru_cache
from datetime import datetime, timedelta, timezone

from jose import JWTError, jwt
from passlib.context import CryptContext

from app.config import get_settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password: str) -> str:
    return pwd_context.hash(password)


def verify_password(plain: str, hashed: str) -> bool:
    """False for a wrong password, and also for a stored value that is not a hash (platform accounts have no usable password)."""
    try:
        return pwd_context.verify(plain, hashed)
    except ValueError:
        return False


@lru_cache(maxsize=1)
def _dummy_hash() -> str:
    return pwd_context.hash(secrets.token_urlsafe(16))


def verify_login(plain: str, hashed: str | None) -> bool:
    """Password check that costs the same whether or not the account exists, so timing does not reveal registered emails."""
    if hashed is None or pwd_context.identify(hashed) is None:
        verify_password(plain, _dummy_hash())
        return False
    return verify_password(plain, hashed)


def create_access_token(user_id: str, role: str, email: str) -> str:
    s = get_settings()
    expire = datetime.now(timezone.utc) + timedelta(
        minutes=s.jwt_access_token_expire_minutes
    )
    payload = {
        "sub":   user_id,
        "role":  role,
        "email": email,
        "exp":   expire,
        "type":  "access",
    }
    return jwt.encode(payload, s.jwt_secret_key, algorithm=s.jwt_algorithm)


def decode_access_token(token: str) -> dict:
    s = get_settings()
    payload = jwt.decode(token, s.jwt_secret_key, algorithms=[s.jwt_algorithm])
    if payload.get("type") != "access":
        raise JWTError("Invalid token type")
    return payload


def generate_refresh_token() -> tuple[str, str]:
    """Returns (raw_token, hashed_token). Store only the hash."""
    raw    = secrets.token_urlsafe(64)
    hashed = hashlib.sha256(raw.encode()).hexdigest()
    return raw, hashed


def hash_refresh_token(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def refresh_token_expiry() -> datetime:
    s = get_settings()
    return datetime.now(timezone.utc) + timedelta(days=s.jwt_refresh_token_expire_days)
