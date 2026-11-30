"""GCSE open-resource downloader: permissions, robots, validation, resumability, duplicates, Oak key handling."""
import json
from pathlib import Path

import httpx
import pytest

from scripts.gcse import download_open_resources as dl


def make_pdf(text: str = "Open Government Licence v3.0", pages: int = 1, text_on_page: int = 1) -> bytes:
    """A small but valid PDF (with a real cross-reference table) so pypdf can read its text. `text` goes on one page."""
    objs = [b"<</Type/Catalog/Pages 2 0 R>>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(pages))
    objs.append(f"<</Type/Pages/Kids[{kids}]/Count {pages}>>".encode())
    font_no = 3 + 2 * pages
    for i in range(pages):
        body = f"BT /F1 12 Tf 10 100 Td ({text if i + 1 == text_on_page else 'Filler page'}) Tj ET".encode()
        objs.append(f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 144]/Contents {4 + 2 * i} 0 R/Resources<</Font<</F1 {font_no} 0 R>>>>>>".encode())
        objs.append(f"<</Length {len(body)}>>\nstream\n".encode() + body + b"\nendstream")
    objs.append(b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>")
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + o + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{off:010d} 00000 n \n".encode() for off in offsets)
    return out + f"trailer\n<</Root 1 0 R/Size {len(objs) + 1}>>\nstartxref\n{xref}\n%%EOF\n".encode()


UA = "test-collector"
ASSET = "https://assets.publishing.service.gov.uk/media/abc/spec.pdf"


def sources(extra=None):
    q = {"mathematics-8300": {"subject": "mathematics", "board": "AQA", "code": "8300", "title": "GCSE Mathematics"}}
    base = {"id": "dfe-maths", "kind": "govuk", "qualification": "mathematics-8300", "slug": "gcse-maths", "doc_type": "curriculum_specification",
            "board": "DfE", "permission_status": "open_licence", "licence": "OGL v3.0", "attribution": "OGL"}
    return {"user_agent": UA, "qualifications": q, "sources": [base] + (extra or [])}


class Server:
    def __init__(self, pdf=None, robots="User-agent: *\nAllow: /\n", asset_status=None):
        self.pdf, self.robots, self.asset_status, self.calls = pdf if pdf is not None else make_pdf(), robots, list(asset_status or []), []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.calls.append(url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text=self.robots)
        if "/api/content/" in url:
            return httpx.Response(200, json={"title": "GCSE mathematics", "first_published_at": "2013-11-01T09:47:00+00:00",
                                             "public_updated_at": "2014-01-02T00:00:00+00:00",
                                             "details": {"attachments": [{"title": "GCSE maths: subject content", "content_type": "application/pdf", "url": ASSET}]}})
        if url == ASSET:
            if self.asset_status:
                return httpx.Response(self.asset_status.pop(0))
            return httpx.Response(200, content=self.pdf, headers={"content-length": str(len(self.pdf))})
        return httpx.Response(404)


def collector(tmp_path, server, srcs=None, **kw):
    sleeps = []
    c = dl.Collector(root=tmp_path / "materials", sources=srcs or sources(), delay=0, client=httpx.Client(transport=httpx.MockTransport(server)),
                     sleep=sleeps.append, **kw)
    c.sleeps = sleeps
    return c


def manifest(root):
    return json.loads((root / "manifests" / "manifest.json").read_text())["items"]


# ── Download, manifest, licence ─────────────────────────────────────────────

def test_downloads_validates_and_writes_complete_manifests(tmp_path):
    c = collector(tmp_path, Server())
    assert c.run(None, False) == 0
    row = manifest(c.root)[0]
    for f in dl.MANIFEST_FIELDS:
        assert f in row
    assert row["download_status"] == "downloaded" and row["permission_status"] == "open_licence"
    assert row["licence_verified_in_document"] is True and row["qualification_code"] == "8300" and row["exam_board"] == "DfE"
    assert len(row["sha256"]) == 64 and row["file_size"] > 0 and row["source_url"] == ASSET
    assert (c.root / row["local_path"]).read_bytes().startswith(b"%PDF")
    assert (c.root / "manifests" / "manifest.csv").read_text().splitlines()[0].split(",")[0] == "title"
    assert not list(c.root.rglob("*.part"))


def test_document_without_the_licence_statement_is_not_cleared(tmp_path):
    c = collector(tmp_path, Server(pdf=make_pdf("All rights reserved")))
    c.run(None, False)
    row = manifest(c.root)[0]
    assert row["permission_status"] == "unverified" and row["licence_verified_in_document"] is False


def test_licence_statement_on_the_back_cover_is_found(tmp_path):
    # DfE documents carry the OGL statement on their last page; a long document must still verify.
    c = collector(tmp_path, Server(pdf=make_pdf(pages=20, text_on_page=20)))
    c.run(None, False)
    row = manifest(c.root)[0]
    assert row["licence_verified_in_document"] is True and row["permission_status"] == "open_licence"


def test_licence_statement_only_in_the_middle_is_not_enough(tmp_path):
    c = collector(tmp_path, Server(pdf=make_pdf(pages=20, text_on_page=10)))
    c.run(None, False)
    assert manifest(c.root)[0]["permission_status"] == "unverified"


def test_truncated_or_invalid_pdf_is_a_reported_failure(tmp_path):
    c = collector(tmp_path, Server(pdf=b"%PDF-1.4 this is cut off"))
    assert c.run(None, False) == 1
    assert c.failures and "validation failed" in c.failures[0]["reason"]
    assert (c.root / "manifests" / "failed.json").exists()
    assert not list((c.root / "raw").rglob("*.pdf")) if (c.root / "raw").exists() else True


def test_pdf_validation_rules():
    assert dl.validate_pdf(make_pdf())[0] is True
    assert dl.validate_pdf(b"<html>not a pdf</html>")[1] == "missing %PDF header"
    assert "Content-Length" in dl.validate_pdf(make_pdf(), expected_size=5)[1]
    assert "EOF" in dl.validate_pdf(b"%PDF-1.4\n" + b"x" * 100)[1]


# ── Resumable, incremental, duplicates ──────────────────────────────────────

def test_rerun_does_not_fetch_again(tmp_path):
    server = Server()
    collector(tmp_path, server).run(None, False)
    first = len([u for u in server.calls if u == ASSET])
    c2 = collector(tmp_path, server)
    c2.run(None, False)
    assert len([u for u in server.calls if u == ASSET]) == first
    assert manifest(c2.root)[0]["download_status"] == "already_present"


def test_identical_content_is_stored_once(tmp_path):
    second = {**sources()["sources"][0], "id": "dfe-maths-2", "slug": "gcse-maths-copy"}
    c = collector(tmp_path, Server(), srcs=sources([second]))
    c.run(None, False)
    statuses = sorted(r["download_status"] for r in manifest(c.root))
    assert statuses == ["downloaded", "duplicate"]
    assert len(list((c.root / "raw").rglob("*.pdf"))) == 1


# ── Discovery, dry run, politeness ──────────────────────────────────────────

def test_list_discovers_without_downloading(tmp_path):
    server = Server()
    c = collector(tmp_path, server)
    c.run(None, True)
    assert ASSET not in server.calls and manifest(c.root)[0]["download_status"] == "discovered"


def test_dry_run_writes_nothing(tmp_path):
    server = Server()
    c = collector(tmp_path, server, dry_run=True)
    c.run(None, False)
    assert ASSET not in server.calls and not (tmp_path / "materials").exists()


def test_robots_txt_is_honoured(tmp_path):
    server = Server(robots="User-agent: *\nDisallow: /media/\n")
    c = collector(tmp_path, server)
    assert c.run(None, False) == 1
    assert ASSET not in server.calls and "robots" in c.failures[0]["reason"]


def test_transient_errors_are_retried_with_exponential_backoff(tmp_path):
    server = Server(asset_status=[503, 429])
    c = collector(tmp_path, server)
    assert c.run(None, False) == 0
    assert [s for s in c.sleeps if s >= 2] == [2, 4]
    assert server.calls.count(ASSET) == 3


def test_a_client_error_is_not_retried(tmp_path):
    server = Server(asset_status=[404])
    c = collector(tmp_path, server)
    assert c.run(None, False) == 1
    assert server.calls.count(ASSET) == 1


# ── Permission: AQA is catalogued, never contacted ──────────────────────────

AQA = {"id": "aqa-maths", "kind": "aqa_catalogue", "qualification": "mathematics-8300", "board": "AQA",
       "catalogue_url": "https://www.aqa.org.uk/subjects/mathematics/gcse/mathematics-8300/assessment-resources",
       "permission_status": "pending_written_permission", "download_allowed": False, "licence": "AQA copyright"}


def test_aqa_is_catalogued_and_never_contacted(tmp_path):
    server = Server()
    c = collector(tmp_path, server, srcs={**sources(), "sources": [AQA]})
    assert c.run(None, False) == 0
    assert server.calls == []  # not even robots.txt
    row = manifest(c.root)[0]
    assert row["download_status"] == "not_attempted_pending_permission" and row["permission_status"] == "pending_written_permission"
    assert not (c.root / "raw").exists()


def test_a_source_that_is_not_open_licence_cannot_be_fetched_even_if_misconfigured(tmp_path):
    bad = {**sources()["sources"][0], "permission_status": "unverified"}
    server = Server()
    c = collector(tmp_path, server, srcs={**sources(), "sources": [bad]})
    c.run(None, False)
    assert ASSET not in server.calls and not any("/api/content/" in u for u in server.calls)


def test_shipped_config_marks_aqa_pending_and_never_downloadable():
    cfg = json.loads((Path(dl.__file__).parent / "sources.json").read_text())
    aqa = [s for s in cfg["sources"] if s["id"].startswith("aqa-")]
    assert len(aqa) == 2
    assert all(s["permission_status"] == "pending_written_permission" and s["download_allowed"] is False for s in aqa)
    assert all(s["permission_status"] == "open_licence" for s in cfg["sources"] if s["kind"] in ("govuk", "oak"))


# ── Oak: official API only, key required, restricted lessons skipped ────────

OAK = {"id": "oak-maths", "kind": "oak", "qualification": "mathematics-8300", "key_stage": "ks4", "oak_subject": "maths",
       "permission_status": "open_licence", "licence": "OGL", "attribution": "OGL. Source: Oak National Academy."}


def oak_server(auth_seen):
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/robots.txt"):
            return httpx.Response(200, text="User-agent: *\nAllow: /\n")
        auth_seen.append(request.headers.get("authorization"))
        if "/check-restricted" in url:
            return httpx.Response(200, json={"restricted-lesson": True, "good-lesson": False})
        if url.split("?")[0].endswith("/subject/maths/lessons"):
            return httpx.Response(200, json=[{"unitSlug": "u", "unitTitle": "Algebra", "lessons": [
                {"lessonSlug": "good-lesson", "lessonTitle": "Solving equations"}, {"lessonSlug": "restricted-lesson", "lessonTitle": "Third party"}]}])
        if url.endswith("/lessons/good-lesson/summary"):
            return httpx.Response(200, json={"lessonTitle": "Solving equations", "oakUrl": "https://example.org/l", "subjectTitle": "Maths",
                                             "keyStageTitle": "Key stage 4", "units": [{"programmeFactors": {"examBoard": None, "tier": "higher"}}],
                                             "keyLearningPoints": [{"keyLearningPoint": "Do the same to both sides"}],
                                             "lessonKeywords": [{"keyword": "equation", "description": "A statement of equality"}],
                                             "misconceptionsAndCommonMistakes": [{"misconception": "Only change one side", "response": "Balance it"}],
                                             "pupilLessonOutcome": "I can solve linear equations"})
        if url.endswith("/lessons/good-lesson/quiz"):
            return httpx.Response(200, json={"starterQuiz": [{"question": "2x = 6, x = ?", "answers": [{"distractor": "3", "answerIsCorrect": True}]}], "exitQuiz": []})
        if url.endswith("/lessons/good-lesson/transcript"):
            return httpx.Response(200, json={"transcript": "Today we solve equations."})
        return httpx.Response(404)
    return handler


def test_oak_without_a_key_makes_no_requests(tmp_path, monkeypatch):
    monkeypatch.delenv("OAK_API_KEY", raising=False)
    server = Server()
    c = collector(tmp_path, server, srcs={**sources(), "sources": [OAK]})
    assert c.run(None, False) == 0
    assert server.calls == [] and manifest(c.root)[0]["download_status"] == "pending_api_key"


def test_oak_skips_restricted_lessons_and_writes_attributed_markdown(tmp_path, monkeypatch):
    monkeypatch.setenv("OAK_API_KEY", "test-key")
    seen = []
    c = dl.Collector(root=tmp_path / "m", sources={**sources(), "sources": [OAK]}, delay=0,
                     client=httpx.Client(transport=httpx.MockTransport(oak_server(seen))), sleep=lambda s: None)
    assert c.run(None, False) == 0
    rows = {r["title"]: r for r in manifest(c.root)}
    assert rows["Third party"]["download_status"] == "skipped_restricted"
    good = rows["Solving equations"]
    assert good["download_status"] == "downloaded" and good["tier"] == "higher"
    text = (c.root / good["local_path"]).read_text()
    assert "Do the same to both sides" in text and "Today we solve equations." in text and "Source: Oak National Academy" in text
    assert set(seen) == {"Bearer test-key"}


# ── Never write inside a git repository ─────────────────────────────────────

def test_refuses_a_root_inside_a_git_repository(tmp_path, capsys):
    (tmp_path / ".git").mkdir()
    assert dl.main(["--root", str(tmp_path / "materials")]) == 2
    assert "git repository" in capsys.readouterr().err
