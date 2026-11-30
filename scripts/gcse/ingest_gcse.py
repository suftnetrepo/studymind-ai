"""
Bulk-ingest GCSE materials into the GCSE subject modules through the existing upload and indexing API.

Nothing new is indexed here: this logs in as the GCSE Academy lecturer and calls the same
POST /api/modules/{id}/documents endpoint the web app uses, so extraction, chunking, embedding and Typesense indexing
are unchanged.

  Dry run (default; no network, no writes; validates everything):
      python -m scripts.gcse.ingest_gcse --content-dir ~/dev/ciquis-gcse-materials/gcse-content
  Apply to a local or staging API:
      GCSE_SYSTEM_PASSWORD='...' python -m scripts.gcse.ingest_gcse --content-dir DIR --api-base http://127.0.0.1:8000 --apply

Content directory layout: <subject>/**/<file> plus a manifest.json describing every file:
  {"items": [{"path": "mathematics/notes/algebra.md", "subject": "mathematics", "title": "...", "type": "revision_notes",
              "tier": "both", "permission_status": "original", "licence": "original", "source_url": "", "attribution": ""}]}

Safety rules:
  * Original material is uploaded only once its review_status is "approved" (--include-unreviewed is for local/staging tests and is
    refused for production).
  * Only files whose permission_status is original, open_licence or permission_granted are uploaded. Anything else
    (unverified, pending_written_permission, restricted, a missing entry) is skipped and reported.
  * Re-runs are safe: a file already in the module with the same checksum is skipped; a changed file is reported and only
    re-uploaded (as a new version) with --update-changed.
  * A production API (ciquis.com / aismartlearner.com) is refused unless --allow-production is given. Production ingestion
    needs explicit approval.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ALLOWED_PERMISSIONS = {"original", "open_licence", "permission_granted"}
ALLOWED_EXT = {".pdf", ".docx", ".txt", ".md", ".csv"}
MAX_BYTES = 50 * 1024 * 1024
SUBJECT_TITLES = {"mathematics": "GCSE Mathematics", "chemistry": "GCSE Chemistry"}
PRODUCTION_HOSTS = ("ciquis.com", "aismartlearner.com")


@dataclass
class Item:
    path: str
    subject: str
    abs_path: Path
    sha256: str = ""
    size: int = 0
    permission: str = ""
    meta: dict = field(default_factory=dict)
    action: str = "upload"      # upload | skip
    reason: str = ""

    @property
    def filename(self) -> str:
        return self.abs_path.name


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def is_production(api_base: str) -> bool:
    host = (urlsplit(api_base).hostname or "").lower()
    return any(host == h or host.endswith("." + h) for h in PRODUCTION_HOSTS)


def build_plan(content_dir: Path, subjects: set[str], include_unreviewed: bool = False) -> list[Item]:
    """Validate every manifest entry. Pure and offline: used by both the dry run and --apply."""
    manifest_path = content_dir / "manifest.json"
    entries = json.loads(manifest_path.read_text())["items"]
    plan: list[Item] = []
    seen: dict[tuple[str, str], str] = {}
    for e in entries:
        subject = e.get("subject", "")
        item = Item(path=e.get("path", ""), subject=subject, abs_path=content_dir / e.get("path", ""),
                    permission=e.get("permission_status", "unverified"), meta=e)
        plan.append(item)
        if subject not in subjects:
            item.action, item.reason = "skip", f"subject '{subject}' not selected"
        elif subject not in SUBJECT_TITLES:
            item.action, item.reason = "skip", f"unknown subject '{subject}'"
        elif item.permission not in ALLOWED_PERMISSIONS:
            item.action, item.reason = "skip", f"permission_status '{item.permission}' is not cleared for ingestion"
        elif item.permission == "original" and e.get("review_status") != "approved" and not include_unreviewed:
            item.action, item.reason = "skip", f"review_status '{e.get('review_status', 'missing')}' is not approved for students"
        elif not item.abs_path.is_file():
            item.action, item.reason = "skip", "file not found"
        elif item.abs_path.suffix.lower() not in ALLOWED_EXT:
            item.action, item.reason = "skip", f"unsupported file type {item.abs_path.suffix}"
        else:
            item.size = item.abs_path.stat().st_size
            if item.size == 0:
                item.action, item.reason = "skip", "empty file"
            elif item.size > MAX_BYTES:
                item.action, item.reason = "skip", "larger than the 50 MB upload limit"
            else:
                item.sha256 = sha256_of(item.abs_path)
                key = (subject, item.filename)
                if key in seen:
                    item.action, item.reason = "skip", f"filename '{item.filename}' already used by {seen[key]}"
                else:
                    seen[key] = item.path
    return plan


class Api:
    def __init__(self, base: str):
        import httpx
        self.c = httpx.Client(base_url=base.rstrip("/"), timeout=300.0)
        self.token = ""

    def login(self, email: str, password: str) -> None:
        r = self.c.post("/api/auth/login", json={"email": email, "password": password})
        r.raise_for_status()
        self.token = r.json()["access_token"]

    @property
    def h(self) -> dict:
        return {"Authorization": f"Bearer {self.token}"}

    def modules(self) -> list[dict]:
        r = self.c.get("/api/modules", headers=self.h); r.raise_for_status(); return r.json()

    def documents(self, module_id: str) -> list[dict]:
        r = self.c.get(f"/api/modules/{module_id}/documents", headers=self.h); r.raise_for_status(); return r.json()

    def upload(self, module_id: str, path: Path) -> dict:
        with path.open("rb") as f:
            r = self.c.post(f"/api/modules/{module_id}/documents", params={"visibility": "class"},
                            files={"file": (path.name, f)}, headers=self.h)
        r.raise_for_status()
        return r.json()


def upload_with_retry(api, module_id: str, item: Item, attempts: int = 3, sleep=time.sleep) -> dict:
    last = ""
    for n in range(1, attempts + 1):
        try:
            return api.upload(module_id, item.abs_path)
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
            status = getattr(getattr(exc, "response", None), "status_code", None)
            if status is not None and 400 <= status < 500 and status != 429:
                break  # a client error will not fix itself
            if n < attempts:
                sleep(2 ** n)
    return {"status": "failed", "message": last}


def run(args, api_factory=Api) -> int:
    content_dir = Path(args.content_dir).expanduser()
    subjects = set(args.subject or SUBJECT_TITLES)
    plan = build_plan(content_dir, subjects, include_unreviewed=args.include_unreviewed)
    log_dir = Path(args.log_dir).expanduser() if args.log_dir else content_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"ingest-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
    ledger_path = content_dir / ".ingest-ledger.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    results: list[dict] = []

    def record(item: Item, outcome: str, detail: str = "") -> None:
        row = {"ts": datetime.now(timezone.utc).isoformat(), "path": item.path, "subject": item.subject,
               "sha256": item.sha256, "outcome": outcome, "detail": detail}
        results.append(row)
        with log_file.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"  {outcome:<18} {item.path}" + (f"  ({detail})" if detail else ""))

    if args.apply and args.include_unreviewed and is_production(args.api_base):
        print("REFUSED: --include-unreviewed is for local and staging testing only. Unreviewed material is never ingested into production.", file=sys.stderr)
        return 3
    if args.apply and is_production(args.api_base) and not args.allow_production:
        print(f"REFUSED: {args.api_base} is production. Production ingestion needs explicit approval; "
              f"re-run with --allow-production only once it is given.", file=sys.stderr)
        return 3

    print(f"Content: {content_dir}  ({len(plan)} manifest entries)")
    print(f"Mode: {'APPLY to ' + args.api_base if args.apply else 'DRY RUN (no network, nothing uploaded)'}")
    to_upload = [i for i in plan if i.action == "upload"]
    for i in plan:
        if i.action == "skip":
            record(i, "skipped", i.reason)

    if not args.apply:
        for i in to_upload:
            record(i, "would-upload", f"{i.size:,} bytes, sha256 {i.sha256[:12]}")
    else:
        email = os.environ.get("GCSE_SYSTEM_EMAIL", "gcse@ciquis.com")
        password = os.environ.get("GCSE_SYSTEM_PASSWORD", "")
        if not password:
            print("ERROR: set GCSE_SYSTEM_PASSWORD to the GCSE Academy account password", file=sys.stderr)
            return 2
        api = api_factory(args.api_base)
        api.login(email, password)
        module_ids = {m["title"]: m["id"] for m in api.modules()}
        existing: dict[str, set[str]] = {}
        for subject in {i.subject for i in to_upload}:
            title = SUBJECT_TITLES[subject]
            if title not in module_ids:
                for i in [x for x in to_upload if x.subject == subject]:
                    record(i, "failed", f"module '{title}' not found for {email}; run seed_gcse first")
                continue
            existing[subject] = {d.get("filename", "") for d in api.documents(module_ids[title])}
        for i in to_upload:
            if i.subject not in existing:
                continue
            key = f"{i.subject}/{i.filename}"
            if i.filename in existing[i.subject]:
                if ledger.get(key) == i.sha256:
                    record(i, "duplicate", "already in the module with the same checksum"); continue
                if not args.update_changed:
                    record(i, "changed-not-updated", "in the module with a different checksum; use --update-changed"); continue
            res = upload_with_retry(api, module_ids[SUBJECT_TITLES[i.subject]], i)
            if res.get("status") == "indexed":
                ledger[key] = i.sha256
                ledger_path.write_text(json.dumps(ledger, indent=2, sort_keys=True))
                record(i, "indexed", res.get("message", ""))
            else:
                record(i, "failed", res.get("message") or res.get("status", ""))

    counts: dict[str, int] = {}
    for r in results:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    print("Summary:", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())) or "nothing to do")
    print(f"Log: {log_file}")
    return 1 if counts.get("failed") else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--content-dir", required=True)
    ap.add_argument("--api-base", default="http://127.0.0.1:8000")
    ap.add_argument("--subject", action="append", choices=sorted(SUBJECT_TITLES), help="repeatable; default: all")
    ap.add_argument("--apply", action="store_true", help="upload (default is a dry run)")
    ap.add_argument("--update-changed", action="store_true", help="re-upload files whose checksum changed (new version)")
    ap.add_argument("--include-unreviewed", action="store_true", help="local/staging only: also ingest original material that is not yet approved")
    ap.add_argument("--allow-production", action="store_true", help="only with explicit approval for production ingestion")
    ap.add_argument("--log-dir")
    return run(ap.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
