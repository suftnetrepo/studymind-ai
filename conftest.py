"""Global pytest configuration — stubs required env vars before any import."""
import os
import pytest

from tests.db_safety import UnsafeTestDatabase, install_connection_check, resolve_test_target

try:
    target = resolve_test_target(os.environ)
    if target:
        target.verify_local_cluster()
    elif os.environ.get("CI"):
        raise UnsafeTestDatabase("CI requires TEST_DATABASE_URL")
except UnsafeTestDatabase as exc:
    raise pytest.UsageError(str(exc)) from None

# Set these before importing the app so settings cannot load a dotenv database URL.
os.environ.update(
    DATABASE_URL="",
    POSTGRES_HOST=target.host if target else "127.0.0.1",
    POSTGRES_PORT=str(target.port if target else 1),
    POSTGRES_DB=target.name if target else "unconfigured_test",
    POSTGRES_USER=target.user if target else "pytest",
    POSTGRES_PASSWORD=target.password if target else "",
)
for key in ("PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE", "PGOPTIONS"):
    os.environ.pop(key, None)
install_connection_check(target)

os.environ.setdefault("OPENAI_API_KEY",   "sk-test-key")
os.environ.setdefault("JWT_SECRET_KEY",   "test-secret-key-minimum-32-characters-long")
os.environ.setdefault("TYPESENSE_API_KEY","test-key")
