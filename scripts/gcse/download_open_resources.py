"""
Collect GCSE source material from sources whose licence permits it, and write an acquisition manifest.

Only sources with permission_status "open_licence" can be fetched. Sources pending written permission (AQA) are catalogued in
the manifest and never contacted. Nothing is uploaded or indexed here; ingestion is scripts/gcse/ingest_gcse.py.

  python -m scripts.gcse.download_open_resources --root ~/dev/ciquis-gcse-materials --list      # discover only
  python -m scripts.gcse.download_open_resources --root ... --dry-run                           # plan, write nothing
  python -m scripts.gcse.download_open_resources --root ...                                     # download
  options: --only SOURCE_ID (repeatable)  --delay SECONDS  --retries N

Reliability: robots.txt is honoured; requests are rate limited and retried with exponential backoff; downloads are resumable
and incremental (an existing file with the recorded checksum is not fetched again); identical content is stored once (SHA-256);
PDFs are validated and size-checked; every event is logged as JSON lines; failures are reported at the end.

Oak: set OAK_API_KEY (request one from Oak; it is free under the Open Government Licence). Without it Oak sources are
reported as pending_api_key and skipped.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
import urllib.robotparser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx

HERE = Path(__file__).parent
OGL_MARKERS = ("open government licence", "open-government-licence")
MANIFEST_FIELDS = [
    "title", "qualification_code", "subject", "exam_board", "document_type", "exam_year", "exam_series", "tier",
    "paper_component_code", "publication_date", "source_url", "local_path", "file_size", "sha256", "download_status",
    "permission_status", "licence", "licence_verified_in_document", "attribution", "source_id", "note",
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:90] or "item"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_pdf(data: bytes, expected_size: int | None = None) -> tuple[bool, str, str]:
    """(ok, reason, text_of_first_and_last_pages). Checks size, header, trailer and that pages parse."""
    if expected_size is not None and len(data) != expected_size:
        return False, f"size {len(data)} does not match Content-Length {expected_size}", ""
    if not data.startswith(b"%PDF-"):
        return False, "missing %PDF header", ""
    if b"%%EOF" not in data[-2048:]:
        return False, "missing %%EOF trailer (truncated?)", ""
    try:
        import pypdf
        reader = pypdf.PdfReader(io.BytesIO(data))
        if len(reader.pages) == 0:
            return False, "no pages", ""
        n = len(reader.pages)
        # Licence statements sit on the first pages or, for DfE documents, on the back cover.
        wanted = sorted(set(range(min(3, n))) | set(range(max(0, n - 3), n)))
        text = "\n".join((reader.pages[i].extract_text() or "") for i in wanted)
        return True, "", text
    except ImportError:
        return True, "", ""
    except Exception as exc:  # noqa: BLE001
        return False, f"unreadable PDF: {type(exc).__name__}", ""


def has_ogl(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in OGL_MARKERS)


@dataclass
class Collector:
    root: Path
    sources: dict
    delay: float = 1.0
    retries: int = 3
    dry_run: bool = False
    client: httpx.Client | None = None
    sleep: object = time.sleep
    rows: list[dict] = field(default_factory=list)
    failures: list[dict] = field(default_factory=list)
    _robots: dict = field(default_factory=dict)
    _last: float = 0.0

    # ── plumbing ────────────────────────────────────────────────────────────
    def log(self, event: str, **kw) -> None:
        line = {"ts": now(), "event": event, **kw}
        print(f"  {event:<22} " + " ".join(f"{k}={v}" for k, v in kw.items() if k in ("source", "url", "reason", "file", "status")))
        if not self.dry_run:
            (self.root / "logs").mkdir(parents=True, exist_ok=True)
            with (self.root / "logs" / f"download-{datetime.now(timezone.utc):%Y%m%d}.jsonl").open("a") as f:
                f.write(json.dumps(line) + "\n")

    def http(self) -> httpx.Client:
        if self.client is None:
            self.client = httpx.Client(headers={"User-Agent": self.sources["user_agent"]}, timeout=60.0, follow_redirects=True)
        return self.client

    def allowed_by_robots(self, url: str) -> bool:
        p = urlsplit(url)
        origin = f"{p.scheme}://{p.netloc}"
        if origin not in self._robots:
            rp = urllib.robotparser.RobotFileParser()
            try:
                r = self.http().get(origin + "/robots.txt")
                if r.status_code in (401, 403):
                    rp.parse(["User-agent: *", "Disallow: /"])
                elif r.status_code >= 400:
                    rp.parse([])  # no robots.txt: nothing is disallowed
                else:
                    rp.parse(r.text.splitlines())
            except httpx.HTTPError:
                rp.parse(["User-agent: *", "Disallow: /"])  # cannot read it: do not guess
            self._robots[origin] = rp
        return self._robots[origin].can_fetch(self.sources["user_agent"], url)

    def get(self, url: str, **kw) -> httpx.Response:
        """Rate limited, robots-checked GET with exponential backoff on 429/5xx and network errors."""
        if not self.allowed_by_robots(url):
            raise PermissionError(f"disallowed by robots.txt: {url}")
        last: Exception | None = None
        for attempt in range(1, self.retries + 1):
            wait = self.delay - (time.monotonic() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = time.monotonic()
            try:
                r = self.http().get(url, **kw)
                if r.status_code == 429 or r.status_code >= 500:
                    raise httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
                r.raise_for_status()
                return r
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                last = exc
                code = getattr(getattr(exc, "response", None), "status_code", None)
                if code is not None and 400 <= code < 500 and code != 429:
                    break
                if attempt < self.retries:
                    self.sleep(2 ** attempt)
        raise RuntimeError(f"giving up on {url}: {last}")

    # ── manifest ────────────────────────────────────────────────────────────
    def row(self, src: dict, **kw) -> dict:
        q = self.sources["qualifications"][src["qualification"]]
        row = {k: "" for k in MANIFEST_FIELDS}
        row.update(
            qualification_code=q["code"], subject=q["subject"], exam_board=src.get("board", q["board"]),
            permission_status=src["permission_status"], licence=src.get("licence", ""), attribution=src.get("attribution", ""),
            source_id=src["id"], note=src.get("note", ""), download_status="pending", licence_verified_in_document="",
        )
        row.update(kw)
        self.rows.append(row)
        return row

    def load_ledger(self) -> dict:
        p = self.root / "manifests" / "ledger.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def save_outputs(self, ledger: dict) -> None:
        if self.dry_run:
            return
        (self.root / "manifests").mkdir(parents=True, exist_ok=True)
        existing = {}
        mj = self.root / "manifests" / "manifest.json"
        if mj.exists():
            existing = {f"{r['source_id']}|{r['source_url']}": r for r in json.loads(mj.read_text())["items"]}
        for r in self.rows:  # incremental: new results replace old rows for the same source and URL
            existing[f"{r['source_id']}|{r['source_url']}"] = r
        items = sorted(existing.values(), key=lambda r: (r["source_id"], r["title"]))
        mj.write_text(json.dumps({"generated": now(), "items": items}, indent=2))
        with (self.root / "manifests" / "manifest.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
            w.writeheader()
            w.writerows(items)
        (self.root / "manifests" / "ledger.json").write_text(json.dumps(ledger, indent=2, sort_keys=True))

    # ── sources ─────────────────────────────────────────────────────────────
    def run(self, only: set[str] | None, list_only: bool) -> int:
        ledger = self.load_ledger()
        seen_hashes = {v["sha256"]: k for k, v in ledger.items()}
        for src in self.sources["sources"]:
            if only and src["id"] not in only:
                continue
            kind = src["kind"]
            print(f"\n[{src['id']}] {kind}  permission={src['permission_status']}")
            if kind == "aqa_catalogue" or src["permission_status"] != "open_licence" or src.get("download_allowed") is False:
                self.row(src, title=f"{src['id']} (catalogue only)", source_url=src.get("catalogue_url", ""), download_status="not_attempted_pending_permission")
                self.log("catalogued-only", source=src["id"], reason=src["permission_status"])
                continue
            try:
                if kind == "govuk":
                    self.run_govuk(src, ledger, seen_hashes, list_only)
                elif kind == "oak":
                    self.run_oak(src, ledger, seen_hashes, list_only)
                else:
                    raise ValueError(f"unknown source kind {kind}")
            except Exception as exc:  # noqa: BLE001
                self.fail(src, src.get("slug", src["id"]), f"{type(exc).__name__}: {exc}")
        self.save_outputs(ledger)
        self.report()
        return 1 if self.failures else 0

    def fail(self, src: dict, url: str, reason: str) -> None:
        self.failures.append({"source": src["id"], "url": url, "reason": reason})
        self.row(src, title=url, source_url=url, download_status="failed", note=reason)
        self.log("failed", source=src["id"], url=url, reason=reason)

    def store(self, src: dict, ledger: dict, seen: dict, *, key: str, url: str, title: str, data: bytes, rel: str, extra: dict) -> None:
        digest = sha256_bytes(data)
        if digest in seen and seen[digest] != key:
            self.row(src, title=title, source_url=url, sha256=digest, download_status="duplicate",
                     local_path=ledger[seen[digest]]["local_path"], file_size=len(data), **extra)
            self.log("duplicate", source=src["id"], url=url, reason=f"same content as {seen[digest]}")
            return
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        part.write_bytes(data)
        part.replace(path)  # a partial file is never left under the final name
        ledger[key] = {"sha256": digest, "local_path": rel, "size": len(data), "fetched": now()}
        seen[digest] = key
        self.row(src, title=title, source_url=url, local_path=rel, file_size=len(data), sha256=digest, download_status="downloaded", **extra)
        self.log("downloaded", source=src["id"], url=url, file=rel)

    def run_govuk(self, src: dict, ledger: dict, seen: dict, list_only: bool) -> None:
        api = f"https://www.gov.uk/api/content/government/publications/{src['slug']}"
        item = self.get(api).json()
        published = (item.get("first_published_at") or "")[:10]
        updated = (item.get("public_updated_at") or "")[:10]
        pdfs = [a for a in item.get("details", {}).get("attachments", []) if a.get("content_type") == "application/pdf" and a.get("url")]
        if not pdfs:
            raise RuntimeError("publication has no PDF attachments")
        for att in pdfs:
            url, title = att["url"], att.get("title") or item.get("title", src["id"])
            key = f"{src['id']}::{url}"
            extra = dict(document_type=src["doc_type"], publication_date=updated or published, exam_year="", exam_series="", tier="both")
            if list_only or self.dry_run:
                self.row(src, title=title, source_url=url, download_status="discovered" if list_only else "would_download", **extra)
                self.log("discovered" if list_only else "would-download", source=src["id"], url=url)
                continue
            rel = f"raw/dfe/{src['qualification']}/{slugify(title)}.pdf"
            if key in ledger and (self.root / ledger[key]["local_path"]).exists():
                self.row(src, title=title, source_url=url, local_path=ledger[key]["local_path"], file_size=ledger[key]["size"],
                         sha256=ledger[key]["sha256"], download_status="already_present",
                         licence_verified_in_document=ledger[key].get("licence_verified", ""), **extra)
                self.log("already-present", source=src["id"], url=url)
                continue
            r = self.get(url)
            expected = int(r.headers["content-length"]) if r.headers.get("content-length", "").isdigit() and not r.headers.get("content-encoding") else None
            ok, why, text = validate_pdf(r.content, expected)
            if not ok:
                self.fail(src, url, f"validation failed: {why}")
                continue
            verified = has_ogl(text)
            ext = dict(extra)
            if not verified:  # the licence statement must be in the document itself; otherwise it is not cleared for ingestion
                ext["note"] = "no Open Government Licence statement found in the first or last pages; treated as unverified"
            self.store(src, ledger, seen, key=key, url=url, title=title, data=r.content, rel=rel, extra=ext)
            self.rows[-1]["licence_verified_in_document"] = verified
            if not verified:
                self.rows[-1]["permission_status"] = "unverified"
            if key in ledger:
                ledger[key]["licence_verified"] = verified

    def run_oak(self, src: dict, ledger: dict, seen: dict, list_only: bool) -> None:
        key_env = os.environ.get("OAK_API_KEY", "")
        if not key_env:
            self.row(src, title=f"{src['id']} (needs OAK_API_KEY)", source_url="https://open-api.thenational.academy/", download_status="pending_api_key")
            self.log("skipped", source=src["id"], reason="OAK_API_KEY not set; request a key from Oak")
            return
        base = "https://open-api.thenational.academy/api/v0"
        hdr = {"Authorization": f"Bearer {key_env}"}
        ks, subj = src["key_stage"], src["oak_subject"]
        units = self.get(f"{base}/key-stages/{ks}/subject/{subj}/lessons", headers=hdr, params={"limit": 1000}).json()
        restricted_raw = self.get(f"{base}/key-stages/{ks}/subject/{subj}/check-restricted", headers=hdr).json()
        restricted = {k for k, v in restricted_raw.items() if v} if isinstance(restricted_raw, dict) else set()
        for unit in units:
            for lesson in unit.get("lessons", []):
                slug, title = lesson["lessonSlug"], lesson.get("lessonTitle", lesson["lessonSlug"])
                url = f"{base}/lessons/{slug}/summary"
                if slug in restricted:
                    self.row(src, title=title, source_url=url, download_status="skipped_restricted", note="Oak flags third-party restricted content")
                    self.log("skipped", source=src["id"], url=url, reason="restricted by Oak")
                    continue
                if list_only or self.dry_run:
                    self.row(src, title=title, source_url=url, download_status="discovered" if list_only else "would_download")
                    continue
                k = f"{src['id']}::{slug}"
                if k in ledger and (self.root / ledger[k]["local_path"]).exists():
                    self.row(src, title=title, source_url=url, local_path=ledger[k]["local_path"], sha256=ledger[k]["sha256"], download_status="already_present")
                    continue
                summary = self.get(url, headers=hdr).json()
                quiz = self.get(f"{base}/lessons/{slug}/quiz", headers=hdr).json()
                try:
                    transcript = self.get(f"{base}/lessons/{slug}/transcript", headers=hdr).json().get("transcript", "")
                except RuntimeError:
                    transcript = ""  # not every lesson has a video transcript
                md = oak_markdown(summary, quiz, transcript, src)
                factors = (summary.get("units") or [{}])[0].get("programmeFactors", {}) or {}
                self.store(src, ledger, seen, key=k, url=url, title=summary.get("lessonTitle", title), data=md.encode(),
                           rel=f"raw/oak/{src['qualification']}/{slugify(slug)}.md",
                           extra=dict(document_type="lesson", tier=factors.get("tier") or "both", exam_series=factors.get("examBoard") or ""))

    def report(self) -> None:
        by: dict[str, int] = {}
        for r in self.rows:
            by[r["download_status"]] = by.get(r["download_status"], 0) + 1
        print("\nSummary:", ", ".join(f"{k}={v}" for k, v in sorted(by.items())))
        if self.failures:
            print("Failed:")
            for f in self.failures:
                print(f"  - {f['source']}: {f['url']}  ({f['reason']})")
            if not self.dry_run:
                (self.root / "manifests").mkdir(parents=True, exist_ok=True)
                (self.root / "manifests" / "failed.json").write_text(json.dumps(self.failures, indent=2))


def oak_markdown(summary: dict, quiz: dict, transcript: str, src: dict) -> str:
    units = summary.get("units") or [{}]
    f = (units[0].get("programmeFactors") or {})
    out = [f"# {summary.get('lessonTitle', 'Lesson')}", "",
           f"Source: Oak National Academy, {summary.get('oakUrl') or summary.get('canonicalUrl', '')}",
           f"{src.get('attribution', '')}", "",
           f"Subject: {summary.get('subjectTitle', '')} | Key stage: {summary.get('keyStageTitle', '')} | "
           f"Exam board: {f.get('examBoard') or 'n/a'} | Tier: {f.get('tier') or 'n/a'}", ""]
    if summary.get("pupilLessonOutcome"):
        out += ["## Lesson outcome", summary["pupilLessonOutcome"], ""]
    if summary.get("keyLearningPoints"):
        out += ["## Key learning points"] + [f"- {p.get('keyLearningPoint', '')}" for p in summary["keyLearningPoints"]] + [""]
    if summary.get("lessonKeywords"):
        out += ["## Keywords"] + [f"- **{k.get('keyword', '')}**: {k.get('description', '')}" for k in summary["lessonKeywords"]] + [""]
    if summary.get("misconceptionsAndCommonMistakes"):
        out += ["## Common mistakes"] + [f"- {m.get('misconception', '')} Response: {m.get('response', '')}" for m in summary["misconceptionsAndCommonMistakes"]] + [""]
    for name in ("starterQuiz", "exitQuiz"):
        qs = quiz.get(name) or []
        if qs:
            out += [f"## {'Starter' if name == 'starterQuiz' else 'Exit'} quiz"]
            for i, q in enumerate(qs, 1):
                out += [f"{i}. " + (q.get("question") or q.get("questionStem") or json.dumps(q, ensure_ascii=False))]
                for a in q.get("answers") or []:
                    if isinstance(a, dict):
                        label = a.get("distractor") or a.get("answer") or json.dumps(a, ensure_ascii=False)
                        out.append(f"   - {'(correct) ' if a.get('answerIsCorrect') else ''}{label}")
            out.append("")
    if transcript:
        out += ["## Teaching transcript", transcript, ""]
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="e.g. ~/dev/ciquis-gcse-materials (keep it outside any git repository)")
    ap.add_argument("--sources", default=str(HERE / "sources.json"))
    ap.add_argument("--only", action="append")
    ap.add_argument("--list", action="store_true", help="discover only: no downloads, still writes the manifest")
    ap.add_argument("--dry-run", action="store_true", help="plan only: no downloads, no files written")
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--retries", type=int, default=3)
    a = ap.parse_args(argv)
    root = Path(a.root).expanduser()
    try:
        in_repo = any((p / ".git").exists() for p in [root, *root.parents])
    except OSError:
        in_repo = False
    if in_repo:
        print("REFUSED: --root is inside a git repository. Downloaded materials must not be committed.", file=sys.stderr)
        return 2
    c = Collector(root=root, sources=json.loads(Path(a.sources).read_text()), delay=a.delay, retries=a.retries, dry_run=a.dry_run)
    return c.run(set(a.only) if a.only else None, a.list)


if __name__ == "__main__":
    raise SystemExit(main())
