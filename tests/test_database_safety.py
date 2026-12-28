"""The guards that keep tests off real databases. No database is needed or contacted here."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from app.config import get_settings
from app.db.safety import (
    UnsafeDatabaseError, assert_dsn_allowed_for_env, assert_local_dsn, assert_test_dsn, assert_test_identity, verify_test_connection,
)


@pytest.mark.parametrize("dsn", [
    "postgresql://u:p@127.0.0.1:5432/studymind_test",
    "postgresql+psycopg2://u:p@localhost/studymind_test",
    "postgresql+asyncpg://u:p@[::1]:5432/studymind_test",
])
def test_local_test_databases_are_allowed(dsn):
    assert_test_dsn(dsn)


@pytest.mark.parametrize("dsn", [
    "postgresql://u:s3cret@ep-example-prod-pooler.eu-west-2.aws.neon.tech/neondb",
    "postgresql://u:s3cret@ep-example-prod.eu-west-2.aws.neon.tech/studymind_test",
    "postgresql://u:s3cret@ep-example-recovery.eu-west-2.aws.neon.tech/studymind_test",
    "postgresql://u:s3cret@db.example.com/studymind_test",
    "postgresql://u:s3cret@127.0.0.1.example.com/studymind_test",
    "postgresql://u:s3cret@127.0.0.1/studymind",
    "postgresql://u:s3cret@127.0.0.1/latest",
    "postgresql://u:s3cret@127.0.0.1/studymind_test?host=db.example.com",
    "postgresql://u:s3cret@127.0.0.1/studymind_test?hostaddr=10.0.0.1",
    "postgresql:///studymind_test",
    "",
])
def test_everything_else_is_refused_without_leaking_the_password(dsn):
    with pytest.raises(UnsafeDatabaseError) as exc:
        assert_test_dsn(dsn)
    assert "s3cret" not in str(exc.value)


HOSTED = "postgresql://u:s3cret@ep-example-prod.eu-west-2.aws.neon.tech/neondb"


def test_development_server_cannot_use_a_hosted_database():
    assert_dsn_allowed_for_env("postgresql://u:p@localhost/studymind", "development")
    for env in ("development", "", "test"):
        with pytest.raises(UnsafeDatabaseError) as exc:
            assert_dsn_allowed_for_env(HOSTED, env)
        assert "s3cret" not in str(exc.value)
    assert_dsn_allowed_for_env(HOSTED, "production")
    assert_dsn_allowed_for_env("postgresql://u:p@postgres:5432/studymind_staging", "staging")


def _python(code, **env):
    root = Path(__file__).resolve().parent.parent
    base = {"PATH": os.environ["PATH"], "PYTHONPATH": str(root), "OPENAI_API_KEY": "x", "JWT_SECRET_KEY": "x" * 40}
    return subprocess.run([sys.executable, "-c", code], cwd=root, env={**base, **env}, capture_output=True, text=True, timeout=60)


def test_importing_the_app_engine_in_development_with_a_hosted_url_fails():
    result = _python("import app.db.engine", DATABASE_URL=HOSTED, APP_ENV="development")
    assert result.returncode != 0 and "UnsafeDatabaseError" in result.stderr and "s3cret" not in result.stderr


def test_demo_seed_refuses_a_hosted_database_even_in_production_mode():
    result = _python("import runpy; runpy.run_path('scripts/seed_demo.py', run_name='__main__')", DATABASE_URL=HOSTED, APP_ENV="production")
    assert result.returncode != 0 and "UnsafeDatabaseError" in result.stderr


def test_destructive_sql_in_tests_goes_through_the_guard():
    """A new fixture that truncates or drops tables must call the guard as well."""
    for path in Path(__file__).parent.glob("test_*.py"):
        source = path.read_text()
        if path.name != Path(__file__).name and re.search(r"TRUNCATE\s+\{|DROP (TABLE|SCHEMA|DATABASE)|drop_all\(", source):
            assert "assert_test_dsn(" in source, f"{path.name} runs destructive SQL without assert_test_dsn()"


def test_demo_seed_target_must_be_local():
    assert_local_dsn("postgresql://u:p@localhost/studymind")
    with pytest.raises(UnsafeDatabaseError):
        assert_local_dsn("postgresql://u:p@db.example.com/studymind")


@pytest.mark.parametrize("row", [
    ("neondb", "example-project", "ep-example-prod"),
    ("studymind_test", "some-other-project", None),   # e.g. a tunnel on localhost that ends at Neon
    ("studymind", None, None),
    (None, None, None),
])
def test_server_identity_is_refused(row):
    with pytest.raises(UnsafeDatabaseError):
        assert_test_identity(*row)


class _Connection:
    def __init__(self, row): self.row, self.closed, self.rolled_back = row, False, False
    def cursor(self): return self
    def execute(self, sql): pass
    def fetchone(self): return self.row
    def close(self): self.closed = True
    def rollback(self): self.rolled_back = True


def test_connect_listener_checks_the_real_server():
    ok = _Connection(("studymind_test", None, None))
    verify_test_connection(ok)
    assert ok.closed and ok.rolled_back
    with pytest.raises(UnsafeDatabaseError):
        verify_test_connection(_Connection(("neondb", "example-project", "ep-example-prod")))


def test_this_run_ignores_any_database_url():
    assert not get_settings().database_url
    assert_test_dsn(get_settings().postgres_dsn_sync)


def test_production_search_index_is_never_dropped_at_startup(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    from app.retrieval import typesense_client as ts

    client = MagicMock()
    client.collections.__getitem__.return_value.retrieve.return_value = {"fields": []}
    monkeypatch.setattr(ts, "get_settings", lambda: SimpleNamespace(is_production=True))
    with pytest.raises(RuntimeError, match="refusing to delete"):
        ts.ensure_collection(client)
    client.collections.__getitem__.return_value.delete.assert_not_called()
