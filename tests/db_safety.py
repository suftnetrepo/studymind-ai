"""Fail-closed PostgreSQL test connection checks."""
import os
import re
import subprocess
from pathlib import Path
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
    data_directory: Path | None = None

    def verify(self, actual):
        if tuple(actual) != (self.name, self.host, self.port, str(self.data_directory)):
            raise UnsafeTestDatabase("Connected PostgreSQL target differs from TEST_DATABASE_URL")

    def verify_local_cluster(self):
        try:
            directory = self.data_directory
            if directory is None or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
                raise ValueError
            if not (directory / "PG_VERSION").is_file() or not (directory / "global/pg_control").is_file():
                raise ValueError
            pid, data_path, _, port, *_ = (directory / "postmaster.pid").read_text().splitlines()
            if int(pid) <= 1 or Path(data_path).resolve() != directory or int(port) != self.port:
                raise ValueError
            os.kill(int(pid), 0)
            return int(pid)
        except (OSError, ValueError):
            raise UnsafeTestDatabase("TEST_POSTGRES_DATA_DIR must identify a running, user-owned local test cluster") from None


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
    directory = env.get("TEST_POSTGRES_DATA_DIR")
    return TestTarget("127.0.0.1", port, name, url.username, url.password or "",
                      Path(directory).resolve() if directory else None)


def install_connection_check(target):
    @event.listens_for(Engine, "do_connect")
    def check_before_connect(dialect, record, args, params):
        if dialect.name != "postgresql":
            return
        if target is None:
            raise UnsafeTestDatabase("TEST_DATABASE_URL is required for PostgreSQL tests")
        target.verify_local_cluster()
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
            cursor.execute(
                "SELECT current_database(), host(inet_server_addr()), inet_server_port(), "
                "current_setting('data_directory'), pg_backend_pid()"
            )
            *actual, backend_pid = cursor.fetchone()
            target.verify(actual)
            parent = subprocess.run(
                ["/bin/ps", "-o", "ppid=", "-p", str(int(backend_pid))],
                capture_output=True, text=True, timeout=3,
            )
            if parent.returncode or parent.stdout.strip() != str(target.verify_local_cluster()):
                raise UnsafeTestDatabase("PostgreSQL backend is not a child of the approved local postmaster")
        finally:
            cursor.close()
            connection.rollback()
