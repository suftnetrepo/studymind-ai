"""Independent ASGI processes, real disposable Postgres, optional isolated Typesense."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from sqlalchemy import select

from tests.test_v1_documents import (INGEST, api_key, auth, client, db, session_token,
                                     sync_engine, pytestmark, fakes)  # noqa: F401
from app.db.models import Document, Module, PlatformCourse, ModuleDocument
from app.api.v1.platform import _claim, _set_claim


def test_three_workers_and_restart(client, db, api_key, tmp_path):
    real_search = os.getenv("LOCAL_SEARCH_TEST") == "1"
    if real_search:
        from app.retrieval.typesense_client import get_typesense_client, ensure_collection
        from app.config import get_settings
        node = get_settings().get_typesense_node()
        assert node["host"] == "127.0.0.1" and int(node["port"]) == 18118
        ts = get_typesense_client()
        ensure_collection(ts)

    def spawn(student, mode):
        token = session_token(client, api_key, user_id=student, role="student")
        return subprocess.Popen([sys.executable, "-m", "tests.platform_worker", str(tmp_path), mode],
                                env={**os.environ, "LOCAL_TOKEN": token},
                                stdout=subprocess.DEVNULL)

    def wait_for(name):
        for _ in range(1200):
            if (tmp_path / name).exists():
                return
            time.sleep(.05)
        pytest.fail(f"worker did not reach {name}")

    # Block the first worker inside embedding. Both followers must join it
    # and finish their requests while that process is still running.
    leader = spawn("alice", "leader")
    try:
        wait_for("entered")
        followers = [spawn(name, "join") for name in ("bob", "cara")]
        assert [p.wait(timeout=80) for p in followers] == [0, 0]
        assert leader.poll() is None
        rows = db.scalars(select(PlatformCourse)).all()
        assert len(rows) == 3 and len({r.module_id for r in rows}) == 1
        assert {r.status for r in rows} == {"indexing"}
        db.rollback()
    finally:
        (tmp_path / "release").touch()
        leader.wait(timeout=40)
    assert leader.returncode == 0
    calls = (tmp_path / "embeds").read_text().splitlines()
    assert len(calls) == 1
    assert {r.status for r in db.scalars(select(PlatformCourse))} == {"ready"}
    print("overlap", leader.pid, *(p.pid for p in followers), "students=3 embeds=1")
    db.rollback()

    # Crash after search accepted the replacement but before database commit: students keep the published version.
    published = db.scalars(select(ModuleDocument.document_id)).one()
    db.rollback()
    assert spawn("alice", "crash").wait(timeout=60) == 73
    module = db.scalars(select(Module)).one()
    claim = _claim(module)
    assert claim["active"]
    db.expire_all()
    assert {r.status for r in db.scalars(select(PlatformCourse))} == {"ready"}
    token = session_token(client, api_key, user_id="cara", role="student")
    status = client.get("/api/v1/courses/status", headers=auth(token)).json()
    assert status["status"] == "ready" and status["update"] == "indexing"
    assert db.scalars(select(ModuleDocument.document_id).where(ModuleDocument.is_latest)).one() == published
    db.rollback()
    if real_search:
        # Simulate losing part of the uncommitted search write before retry.
        ts.collections["document_chunks"].documents[claim["document"] + "__0"].delete()
    _set_claim(module, {**claim, "until": 0})
    db.commit()
    assert spawn("bob", "restart").wait(timeout=60) == 0
    assert spawn("cara", "restart").wait(timeout=60) == 0
    db.expire_all()
    assert {r.status for r in db.scalars(select(PlatformCourse))} == {"ready"}
    assert len(db.scalars(select(Document)).all()) == 2
    latest = db.scalars(select(ModuleDocument).where(ModuleDocument.is_latest)).one()
    assert str(latest.document_id) == claim["document"]
    calls = (tmp_path / "embeds").read_text().splitlines()
    assert len(calls) == 3 and calls[1] == calls[2] == claim["document"]
    if real_search:
        matches = ts.collections["document_chunks"].documents.search(
            {"q": "*", "filter_by": f"module_id:={module.id}", "exclude_fields": "embedding"})
        assert matches["found"] == 2   # overview + lecture
        assert {h["document"]["document_id"] for h in matches["hits"]} == {claim["document"]}
        print("restart: one live Typesense chunk, one latest document")
