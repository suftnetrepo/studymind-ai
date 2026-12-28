"""
Guards that keep tests, seeds and development servers away from real databases.

A check on the POSTGRES_DB *setting* is not enough, because DATABASE_URL overrides it. These checks look at the DSN
actually used and then ask the connected server what it is. Everything is an allowlist: a target that is not
recognised as local is refused, so every hosted database (production, recovery, staging) is covered without naming it.
"""
from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlsplit

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

# Run on every connection a test opens. The neon.* settings exist only on Neon, so they also expose a tunnel or proxy.
IDENTITY_SQL = (
    "SELECT current_database(), current_setting('neon.project_id', true), current_setting('neon.endpoint_id', true)"
)


class UnsafeDatabaseError(RuntimeError):
    """The target is not a database this operation may touch."""


def _is_test_name(name: str | None) -> bool:
    return bool(re.fullmatch(r"[a-z0-9_]+_test", name or ""))


def assert_local_dsn(dsn: str) -> None:
    """Refuse any DSN that is not plainly on this machine. Messages never include credentials."""
    parts = urlsplit(dsn)
    host = (parts.hostname or "").lower()
    if host not in LOCAL_HOSTS:
        raise UnsafeDatabaseError(f"Refusing: host {host or '(none)'!r} is not local")
    # libpq lets these query parameters replace the host shown in the URL.
    if {key.lower() for key, _ in parse_qsl(parts.query, keep_blank_values=True)} & {"host", "hostaddr", "service", "dbname"}:
        raise UnsafeDatabaseError("Refusing: the DSN overrides its own host or database in the query string")


def assert_dsn_allowed_for_env(dsn: str, app_env: str) -> None:
    """A development process (the default APP_ENV) may only use a local database. Hosted ones need APP_ENV set on purpose."""
    if app_env not in {"staging", "production"}:
        try:
            assert_local_dsn(dsn)
        except UnsafeDatabaseError as exc:
            raise UnsafeDatabaseError(f"{exc}. APP_ENV={app_env} may only use a local database; check DATABASE_URL in .env") from None


def assert_test_dsn(dsn: str) -> None:
    """Refuse any DSN that is not a local database whose name ends in `_test`."""
    assert_local_dsn(dsn)
    name = urlsplit(dsn).path.lstrip("/")
    if not _is_test_name(name):
        raise UnsafeDatabaseError(f"Refusing: database {name!r} is not a test database (its name must end in _test)")


def assert_test_identity(database: str | None, neon_project: str | None, neon_endpoint: str | None) -> None:
    """Check what the connected server says it is (the row returned by IDENTITY_SQL)."""
    if neon_project or neon_endpoint:
        raise UnsafeDatabaseError(f"Refusing: connected to Neon endpoint {neon_endpoint or neon_project}, not a local test server")
    if not _is_test_name(database):
        raise UnsafeDatabaseError(f"Refusing: connected to database {database!r}, which is not a test database")


def verify_test_connection(dbapi_connection, _record=None) -> None:
    """SQLAlchemy `connect` listener: vet a new connection before any test can use it."""
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute(IDENTITY_SQL)
        row = cursor.fetchone()
    finally:
        cursor.close()
        dbapi_connection.rollback()
    assert_test_identity(*row)
