import os

import pytest
from sqlalchemy import create_engine, text

from tests.db_safety import UnsafeTestDatabase, resolve_test_target


LOCAL = "postgresql://tester@127.0.0.1:55499/studymind_test"


def test_missing_test_dsn_blocks_postgres():
    assert resolve_test_target({"POSTGRES_DB": "studymind_test"}) is None
    if os.environ.get("TEST_DATABASE_URL"):
        pytest.skip("No-target runtime check requires an unconfigured runner")
    with pytest.raises(UnsafeTestDatabase, match="is required"):
        create_engine(LOCAL.replace("postgresql:", "postgresql+psycopg2:")).connect()


def test_inherited_production_dsn_rejected_even_with_local_test_target():
    with pytest.raises(UnsafeTestDatabase, match="Unset DATABASE_URL"):
        resolve_test_target({
            "DATABASE_URL": "postgresql://user:fake-secret@db.example.test/studymind",
            "TEST_DATABASE_URL": LOCAL,
        })


def test_legacy_settings_cannot_override_explicit_test_target():
    target = resolve_test_target({
        "TEST_DATABASE_URL": LOCAL, "POSTGRES_HOST": "db.example.test",
        "POSTGRES_DB": "production", "POSTGRES_PORT": "1234",
    })
    assert (target.host, target.port, target.name) == ("127.0.0.1", 55499, "studymind_test")


@pytest.mark.parametrize("url", [
    LOCAL.replace("studymind_test", "studymind"),
    LOCAL.replace("studymind_test", "production_test"),
    LOCAL.replace("127.0.0.1", "db.example.test"),
    LOCAL + "?hostaddr=192.0.2.1",
])
def test_unsafe_test_target_rejected(url):
    with pytest.raises(UnsafeTestDatabase):
        resolve_test_target({"TEST_DATABASE_URL": url})


@pytest.mark.parametrize("actual", [
    ("other_test", "127.0.0.1", 55499, "None"),
    ("studymind_test", "192.0.2.1", 55499, "None"),
    ("studymind_test", "127.0.0.1", 5432, "None"),
    ("studymind_test", "127.0.0.1", 55499, "/remote/data"),
])
def test_server_identity_mismatch_rejected(actual):
    with pytest.raises(UnsafeTestDatabase, match="differs"):
        resolve_test_target({"TEST_DATABASE_URL": LOCAL}).verify(actual)


def test_live_checkout_and_mismatched_engine():
    if not os.environ.get("TEST_DATABASE_URL"):
        pytest.skip("Requires a disposable local PostgreSQL server")
    from app.config import get_settings

    settings = get_settings()
    with create_engine(settings.postgres_dsn_sync).connect() as conn:
        assert conn.scalar(text("SELECT current_database()")) == settings.postgres_db
    wrong = create_engine(settings.postgres_dsn_sync).url.set(database="different_test")
    with pytest.raises(UnsafeTestDatabase, match="parameters differ"):
        create_engine(wrong).connect()


def test_pool_checkout_revalidates_and_preserves_transaction_behaviour():
    if not os.environ.get("TEST_DATABASE_URL"):
        pytest.skip("Requires a disposable local PostgreSQL server")
    from app.config import get_settings
    from tests.db_safety import TestTarget

    engine = create_engine(get_settings().postgres_dsn_sync, pool_size=1, max_overflow=0)
    try:
        with engine.connect() as conn:
            first_pid = conn.scalar(text("SELECT pg_backend_pid()"))
            conn.execute(text("CREATE TEMP TABLE pytest_rollback_probe (id integer)"))
            conn.rollback()
        with engine.connect() as conn:
            assert conn.scalar(text("SELECT pg_backend_pid()")) == first_pid
            assert conn.scalar(text("SELECT to_regclass('pg_temp.pytest_rollback_probe')")) is None
        from unittest.mock import patch
        with patch.object(TestTarget, "verify", side_effect=UnsafeTestDatabase("checkout mismatch")):
            with pytest.raises(UnsafeTestDatabase, match="checkout mismatch"):
                engine.connect()
    finally:
        engine.dispose()
