"""Fail-closed PostgreSQL test connection checks."""
import re
from dataclasses import dataclass, field

from sqlalchemy import event
from sqlalchemy.engine import Engine, make_url


class UnsafeTestDatabase(RuntimeError):
    pass


@dataclass(frozen=True)
class TestTarget:
    host: str
    port: int
    name: str
    user: str
    password: str = field(repr=False)

    def verify(self, actual):
        if tuple(actual) != (self.name, self.host, self.port):
            raise UnsafeTestDatabase("Connected PostgreSQL target differs from TEST_DATABASE_URL")


def resolve_test_target(env):
    if env.get("DATABASE_URL"):
        raise UnsafeTestDatabase("Unset DATABASE_URL before running pytest; use TEST_DATABASE_URL only")
    raw = env.get("TEST_DATABASE_URL")
    if not raw:
        return None
    try:
        url = make_url(raw)
        port = url.port
    except Exception:
        raise UnsafeTestDatabase("Invalid TEST_DATABASE_URL") from None
    if (url.drivername not in {"postgres", "postgresql"} or url.query
            or url.host not in {"127.0.0.1", "localhost"} or not port or not url.username):
        raise UnsafeTestDatabase("TEST_DATABASE_URL must name local TCP PostgreSQL with an explicit port")
    name = url.database or ""
    if not re.fullmatch(r"[a-z0-9_]+_test(?:_[a-z0-9]+)?", name) or re.search(r"prod|live", name):
        raise UnsafeTestDatabase("TEST_DATABASE_URL must name a designated, non-production test database")
    return TestTarget("127.0.0.1", port, name, url.username, url.password or "")


def install_connection_check(target):
    @event.listens_for(Engine, "do_connect")
    def check_before_connect(dialect, record, args, params):
        if dialect.name != "postgresql":
            return
        if target is None:
            raise UnsafeTestDatabase("TEST_DATABASE_URL is required for PostgreSQL tests")
        if (args or params.get("database", params.get("dbname")) != target.name
                or params.get("host") != target.host or str(params.get("port")) != str(target.port)
                or params.get("hostaddr") or params.get("service")):
            raise UnsafeTestDatabase("PostgreSQL connection parameters differ from TEST_DATABASE_URL")
        record.info["validated_postgres_target"] = True

    @event.listens_for(Engine, "checkout")
    def check_connected(connection, record, _proxy):
        if not record.info.get("validated_postgres_target"):
            return
        cursor = connection.cursor()
        try:
            cursor.execute("SELECT current_database(), host(inet_server_addr()), inet_server_port()")
            target.verify(cursor.fetchone())
        finally:
            cursor.close()
            connection.rollback()
