"""
Global pytest configuration. Runs before any application import.

Tests truncate tables, so they may only ever reach a local database whose name ends in `_test`.
See docs/database-safety.md before changing anything here.
"""
import os

# Environment variables override .env, so blanking these stops a developer's .env from redirecting tests to a real service.
# libpq would silently use PGHOSTADDR / PGSERVICE in place of the host we checked.
os.environ["DATABASE_URL"] = ""
os.environ["TYPESENSE_URL"] = ""
os.environ["APP_ENV"] = "development"
for _name in ("PGHOST", "PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE", "PGDATABASE"):
    os.environ.pop(_name, None)

os.environ.setdefault("OPENAI_API_KEY",   "sk-test-key")
os.environ.setdefault("JWT_SECRET_KEY",   "test-secret-key-minimum-32-characters-long")
os.environ.setdefault("POSTGRES_HOST",    "127.0.0.1")
os.environ.setdefault("POSTGRES_DB",      "studymind_test")
os.environ.setdefault("TYPESENSE_HOST",   "127.0.0.1")
os.environ.setdefault("TYPESENSE_API_KEY","test-key")

import pytest  # noqa: E402
from sqlalchemy import create_engine, event  # noqa: E402
from sqlalchemy.engine import Engine  # noqa: E402
from sqlalchemy.pool import NullPool  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.safety import UnsafeDatabaseError, assert_test_dsn, verify_test_connection  # noqa: E402


# Every connection from any engine (sync or async) must identify itself as a test database.
event.listen(Engine, "connect", verify_test_connection)


def pytest_configure(config):
    """Stop the whole run, before collection, if the resolved database is not a local test database."""
    settings = get_settings()
    try:
        assert_test_dsn(settings.postgres_dsn_sync)
        assert_test_dsn(settings.postgres_dsn)
    except UnsafeDatabaseError as exc:
        pytest.exit(f"DATABASE SAFETY: {exc}", returncode=3)
    # Database tests skip themselves when Postgres is absent. CI sets this so that they can never be skipped silently.
    if os.environ.get("REQUIRE_TEST_DATABASE") == "1":
        try:
            create_engine(settings.postgres_dsn_sync, poolclass=NullPool).connect().close()
        except Exception as exc:
            pytest.exit(f"REQUIRE_TEST_DATABASE is set but the test database is unusable: {type(exc).__name__}", returncode=3)

