"""GCSE bulk ingestion: permission gating, dry run, duplicate prevention, retries, production guard."""
import json
from argparse import Namespace
from pathlib import Path

import pytest

from scripts.gcse import ingest_gcse as ing


def make_dir(tmp_path: Path, entries: list[dict], files: dict[str, bytes]) -> Path:
    for rel, data in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (tmp_path / "manifest.json").write_text(json.dumps({"items": entries}))
    return tmp_path


def entry(path, subject="mathematics", permission="original", **kw):
    return {"path": path, "subject": subject, "permission_status": permission, "review_status": "approved", **kw}


def args(tmp_path, **kw):
    base = dict(content_dir=str(tmp_path), api_base="http://127.0.0.1:8000", subject=None, apply=False,
                update_changed=False, allow_production=False, include_unreviewed=False, log_dir=str(tmp_path / "logs"))
    base.update(kw)
    return Namespace(**base)


class FakeApi:
    docs: dict[str, list[dict]] = {}
    uploads: list[tuple[str, str]] = []
    upload_results: list = []

    def __init__(self, base):
        self.base = base

    def login(self, email, password):
        self.email = email

    def modules(self):
        return [{"title": "GCSE Mathematics", "id": "m1"}, {"title": "GCSE Chemistry", "id": "c1"}]

    def documents(self, module_id):
        return FakeApi.docs.get(module_id, [])

    def upload(self, module_id, path):
        FakeApi.uploads.append((module_id, path.name))
        r = FakeApi.upload_results.pop(0) if FakeApi.upload_results else {"status": "indexed", "message": "Indexed 3 chunks"}
        if isinstance(r, Exception):
            raise r
        return r


@pytest.fixture(autouse=True)
def reset_fake(monkeypatch):
    FakeApi.docs, FakeApi.uploads, FakeApi.upload_results = {}, [], []
    monkeypatch.setenv("GCSE_SYSTEM_PASSWORD", "Sup3rSecretPassw0rd")


# ── Plan validation (offline) ───────────────────────────────────────────────

def test_only_cleared_permissions_are_planned(tmp_path):
    d = make_dir(tmp_path, [
        entry("mathematics/a.md", permission="original"),
        entry("mathematics/b.md", permission="open_licence"),
        entry("mathematics/c.md", permission="permission_granted"),
        entry("mathematics/d.md", permission="unverified"),
        entry("mathematics/e.md", permission="pending_written_permission"),
        entry("mathematics/f.md", permission="restricted"),
    ], {f"mathematics/{n}.md": b"x" for n in "abcdef"})
    plan = {i.path: i for i in ing.build_plan(d, {"mathematics"})}
    assert [p for p, i in plan.items() if i.action == "upload"] == ["mathematics/a.md", "mathematics/b.md", "mathematics/c.md"]
    assert "not cleared" in plan["mathematics/e.md"].reason


def test_entry_without_permission_status_is_unverified_and_skipped(tmp_path):
    d = make_dir(tmp_path, [{"path": "mathematics/a.md", "subject": "mathematics"}], {"mathematics/a.md": b"x"})
    assert ing.build_plan(d, {"mathematics"})[0].action == "skip"


def test_missing_empty_unsupported_oversize_and_duplicate_names_are_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(ing, "MAX_BYTES", 10)
    d = make_dir(tmp_path, [
        entry("mathematics/missing.md"), entry("mathematics/empty.md"), entry("mathematics/x.exe"),
        entry("mathematics/big.md"), entry("mathematics/a/same.md"), entry("mathematics/b/same.md"),
    ], {"mathematics/empty.md": b"", "mathematics/x.exe": b"x", "mathematics/big.md": b"x" * 11,
        "mathematics/a/same.md": b"1", "mathematics/b/same.md": b"2"})
    reasons = {i.path: i.reason for i in ing.build_plan(d, {"mathematics"})}
    assert reasons["mathematics/missing.md"] == "file not found"
    assert reasons["mathematics/empty.md"] == "empty file"
    assert "unsupported" in reasons["mathematics/x.exe"]
    assert "50 MB" in reasons["mathematics/big.md"]
    assert reasons["mathematics/a/same.md"] == "" and "already used" in reasons["mathematics/b/same.md"]


def test_subject_filter(tmp_path):
    d = make_dir(tmp_path, [entry("mathematics/a.md"), entry("chemistry/b.md", subject="chemistry")],
                 {"mathematics/a.md": b"x", "chemistry/b.md": b"x"})
    plan = {i.path: i for i in ing.build_plan(d, {"chemistry"})}
    assert plan["mathematics/a.md"].action == "skip" and plan["chemistry/b.md"].action == "upload"


# ── Dry run ─────────────────────────────────────────────────────────────────

def test_dry_run_touches_no_network(tmp_path):
    d = make_dir(tmp_path, [entry("mathematics/a.md")], {"mathematics/a.md": b"hello"})

    def boom(_):
        raise AssertionError("the dry run must not create an API client")

    assert ing.run(args(d), api_factory=boom) == 0
    rows = [json.loads(l) for l in next((d / "logs").glob("ingest-*.jsonl")).read_text().splitlines()]
    assert rows[0]["outcome"] == "would-upload" and rows[0]["sha256"]


# ── Apply: duplicates, versions, failures ───────────────────────────────────

def test_apply_uploads_then_rerun_skips_the_duplicate(tmp_path):
    d = make_dir(tmp_path, [entry("mathematics/a.md")], {"mathematics/a.md": b"hello"})
    assert ing.run(args(d, apply=True), api_factory=FakeApi) == 0
    assert FakeApi.uploads == [("m1", "a.md")]
    FakeApi.docs = {"m1": [{"filename": "a.md"}]}  # the backend now lists it
    assert ing.run(args(d, apply=True), api_factory=FakeApi) == 0
    assert FakeApi.uploads == [("m1", "a.md")]  # not uploaded again


def test_changed_file_is_reported_and_only_updated_when_asked(tmp_path):
    d = make_dir(tmp_path, [entry("mathematics/a.md")], {"mathematics/a.md": b"v1"})
    ing.run(args(d, apply=True), api_factory=FakeApi)
    FakeApi.docs = {"m1": [{"filename": "a.md"}]}
    (d / "mathematics/a.md").write_bytes(b"v2")
    ing.run(args(d, apply=True), api_factory=FakeApi)
    assert len(FakeApi.uploads) == 1  # reported, not re-uploaded
    ing.run(args(d, apply=True, update_changed=True), api_factory=FakeApi)
    assert len(FakeApi.uploads) == 2


def test_failed_indexing_is_reported_with_nonzero_exit(tmp_path):
    d = make_dir(tmp_path, [entry("mathematics/a.md")], {"mathematics/a.md": b"x"})
    FakeApi.upload_results = [{"status": "failed", "message": "Document indexing failed"}]
    assert ing.run(args(d, apply=True), api_factory=FakeApi) == 1
    assert not (d / ".ingest-ledger.json").exists()  # a failure is not remembered as done


def test_missing_module_is_reported(tmp_path):
    d = make_dir(tmp_path, [entry("chemistry/a.md", subject="chemistry")], {"chemistry/a.md": b"x"})

    class NoChem(FakeApi):
        def modules(self):
            return [{"title": "GCSE Mathematics", "id": "m1"}]

    assert ing.run(args(d, apply=True), api_factory=NoChem) == 1
    assert FakeApi.uploads == []


def test_apply_needs_the_system_password(tmp_path, monkeypatch):
    monkeypatch.delenv("GCSE_SYSTEM_PASSWORD")
    d = make_dir(tmp_path, [entry("mathematics/a.md")], {"mathematics/a.md": b"x"})
    assert ing.run(args(d, apply=True), api_factory=FakeApi) == 2


# ── Production guard ────────────────────────────────────────────────────────

@pytest.mark.parametrize("base,prod", [
    ("https://api.aismartlearner.com", True), ("https://ciquis.com", True), ("https://www.ciquis.com/api", True),
    ("http://127.0.0.1:8000", False), ("https://staging.example.org", False), ("https://notciquis.com", False),
])
def test_production_detection(base, prod):
    assert ing.is_production(base) is prod


def test_production_is_refused_without_the_explicit_flag(tmp_path):
    d = make_dir(tmp_path, [entry("mathematics/a.md")], {"mathematics/a.md": b"x"})
    assert ing.run(args(d, apply=True, api_base="https://api.aismartlearner.com"), api_factory=FakeApi) == 3
    assert FakeApi.uploads == []


# ── Retry ───────────────────────────────────────────────────────────────────

class HttpErr(Exception):
    def __init__(self, status):
        self.response = type("R", (), {"status_code": status})()


def test_server_errors_are_retried_with_backoff():
    sleeps = []
    FakeApi.upload_results = [HttpErr(502), HttpErr(503), {"status": "indexed", "message": "ok"}]
    item = ing.Item(path="p", subject="mathematics", abs_path=Path("a.md"))
    assert ing.upload_with_retry(FakeApi("x"), "m1", item, sleep=sleeps.append)["status"] == "indexed"
    assert sleeps == [2, 4]


def test_client_errors_are_not_retried():
    FakeApi.upload_results = [HttpErr(422), {"status": "indexed"}]
    item = ing.Item(path="p", subject="mathematics", abs_path=Path("a.md"))
    assert ing.upload_with_retry(FakeApi("x"), "m1", item, sleep=lambda s: None)["status"] == "failed"
    assert len(FakeApi.uploads) == 1


# ── Review gate: unreviewed original material never reaches students ─────────

@pytest.mark.parametrize("status", ["pending_teacher_review", "not_started", "draft", "rejected", None])
def test_unreviewed_original_material_is_not_planned(tmp_path, status):
    e = entry("mathematics/a.md")
    if status is None:
        e.pop("review_status")
    else:
        e["review_status"] = status
    d = make_dir(tmp_path, [e], {"mathematics/a.md": b"x"})
    item = ing.build_plan(d, {"mathematics"})[0]
    assert item.action == "skip" and "not approved" in item.reason


def test_approved_original_material_is_planned(tmp_path):
    d = make_dir(tmp_path, [entry("mathematics/a.md")], {"mathematics/a.md": b"x"})
    assert ing.build_plan(d, {"mathematics"})[0].action == "upload"


def test_official_open_licence_documents_do_not_need_teacher_review(tmp_path):
    d = make_dir(tmp_path, [entry("mathematics/spec.pdf", permission="open_licence", review_status="official_source")], {"mathematics/spec.pdf": b"%PDF x"})
    assert ing.build_plan(d, {"mathematics"})[0].action == "upload"


def test_include_unreviewed_is_for_local_testing_only(tmp_path):
    d = make_dir(tmp_path, [entry("mathematics/a.md", review_status="pending_teacher_review")], {"mathematics/a.md": b"x"})
    assert ing.build_plan(d, {"mathematics"}, include_unreviewed=True)[0].action == "upload"
    # the local API accepts it...
    assert ing.run(args(d, apply=True, include_unreviewed=True), api_factory=FakeApi) == 0
    assert FakeApi.uploads == [("m1", "a.md")]


def test_include_unreviewed_is_refused_for_production_even_with_the_production_flag(tmp_path):
    d = make_dir(tmp_path, [entry("mathematics/a.md", review_status="pending_teacher_review")], {"mathematics/a.md": b"x"})
    code = ing.run(args(d, apply=True, include_unreviewed=True, allow_production=True, api_base="https://api.aismartlearner.com"), api_factory=FakeApi)
    assert code == 3 and FakeApi.uploads == []
