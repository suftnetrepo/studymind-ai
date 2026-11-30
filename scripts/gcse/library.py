"""
Tools for the local GCSE learning library (kept outside git, e.g. ~/dev/ciquis-gcse-materials/library).

  report              coverage by subject and area: topics drafted/approved/planned, review status, word counts
  export-curriculum   write the structure-only curriculum maps into scripts/gcse/curriculum/ (what seed_gcse loads)
  build-manifest      write library/manifest.json (what ingest_gcse reads), with each topic's review status
  validate            automatic content checks (sections, question and answer counts, banner, balanced equations); not academic approval
  review-manifest     write REVIEW_MANIFEST.json/.csv: one row per topic with validation result and review status

The library's curriculum maps (library/curriculum/<subject>.json) hold, per topic: id, area, title, tiers (both or higher), the DfE
statements it covers, its file, status (planned, drafted, approved) and review status. Only topics whose review_status is
"approved" are ever ingested for students; see ingest_gcse.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
STRUCTURE_FIELDS = ("id", "order", "area", "title", "tiers", "curriculum_refs")


def load(library: Path, subject: str) -> dict:
    return json.loads((library / "curriculum" / f"{subject}.json").read_text())


def report(library: Path) -> int:
    print(f"GCSE learning library: {library}\n")
    tot = {"topics": 0, "drafted": 0, "approved": 0, "words": 0}
    for subject in ("mathematics", "chemistry"):
        d = load(library, subject)
        print(f"{subject.title()} (AQA {d['spec_code']}), curriculum reference: {d['curriculum_reference']}")
        for area in d["areas"]:
            topics = [t for t in d["topics"] if t["area"] == area["id"]]
            if not topics:
                continue
            print(f"  {area['title']}")
            for t in topics:
                words = len((library / subject / t["file"]).read_text().split()) if t.get("file") else 0
                tier = "Higher only" if t["tiers"] == "higher" else "F + H"
                print(f"    [{t['status']:<7}] {t['id']:<5} {t['title'][:62]:<62} {tier:<11} {words:>5}w  review: {t['review_status']}")
                tot["topics"] += 1
                tot["drafted"] += t["status"] in ("drafted", "approved")
                tot["approved"] += t["review_status"] == "approved"
                tot["words"] += words
        done = sum(t["status"] != "planned" for t in d["topics"])
        print(f"  -> {done}/{len(d['topics'])} topics written\n")
    print(f"Total: {tot['drafted']}/{tot['topics']} topics written, {tot['approved']} approved for students, {tot['words']:,} words")
    return 0


def export_curriculum(library: Path) -> int:
    out = HERE / "curriculum"
    out.mkdir(exist_ok=True)
    for subject in ("mathematics", "chemistry"):
        d = load(library, subject)
        slim = {k: d[k] for k in ("subject", "board", "spec_code", "curriculum_reference", "areas")}
        slim["topics"] = [{k: t[k] for k in STRUCTURE_FIELDS} for t in d["topics"]]
        (out / f"{subject}.json").write_text(json.dumps(slim, indent=2, ensure_ascii=False) + "\n")
        print(f"wrote {out / (subject + '.json')} ({len(slim['topics'])} topics)")
    return 0


def build_manifest(library: Path, download_manifest: Path | None) -> int:
    """library/manifest.json for ingest_gcse: every written topic (with its review status) plus verified open-licence official documents."""
    import shutil
    from scripts.gcse.library_validate import effective_review, load_reviews
    reviews = load_reviews(library)
    items = []
    for subject in ("mathematics", "chemistry"):
        d = load(library, subject)
        for t in d["topics"]:
            if not t.get("file"):
                continue
            items.append({"path": f"{subject}/{t['file']}", "subject": subject, "title": t["title"], "topic_id": t["id"], "type": "topic_notes",
                          "tier": "higher" if t["tiers"] == "higher" else "both", "board": "AQA-style (original)", "permission_status": "original",
                          "licence": "Original Ciquis content", "review_status": effective_review(library, subject, t, reviews), "source_url": "", "attribution": ""})
    if download_manifest and download_manifest.exists():
        root = download_manifest.parent.parent
        for r in json.loads(download_manifest.read_text())["items"]:
            if r.get("permission_status") != "open_licence" or r.get("licence_verified_in_document") is not True or not r.get("local_path"):
                continue
            if r["source_id"] == "dfe-gcse-combined-science-subject-content":
                continue  # mixes biology and physics into the Chemistry module
            subject = r["subject"]
            dest = library / "official" / subject / Path(r["local_path"]).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / r["local_path"], dest)
            items.append({"path": f"official/{subject}/{dest.name}", "subject": subject, "title": r["title"], "type": "curriculum_specification",
                          "tier": "both", "board": r["exam_board"], "permission_status": "open_licence", "licence": r["licence"],
                          "review_status": "official_source", "source_url": r["source_url"], "attribution": r["attribution"], "sha256": r["sha256"]})
    (library / "manifest.json").write_text(json.dumps({"note": "Ingestable items. Original material is ingested only when review_status is approved.", "items": items}, indent=2))
    print(f"wrote {library / 'manifest.json'}: {len(items)} items "
          f"({sum(i['permission_status'] == 'original' for i in items)} original, {sum(i['permission_status'] == 'open_licence' for i in items)} open licence)")
    return 0


def validate(library: Path) -> int:
    from scripts.gcse.library_validate import validate_library
    r = validate_library(library)
    print(f"Practice papers checked: {r.get('papers', 0)} (every printed mark is accounted for in its mark scheme)")
    print(f"Topics written: {r['written']}/{r['topics']} | files: {r['files']} | words: {r['words']:,} | "
          f"practice questions: {r['foundation_questions']} Foundation + {r['higher_questions']} Higher = {r['foundation_questions'] + r['higher_questions']}")
    print("No validation problems found." if not r["problems"] else f"{len(r['problems'])} problem(s):")
    for p in r["problems"]:
        print(f"  - {p}")
    print("This is automatic validation only. It is not academic approval: see review-manifest.")
    return 1 if r["problems"] else 0


def write_review_manifest(library: Path) -> int:
    import csv
    from scripts.gcse.library_validate import review_manifest
    rows = review_manifest(library)
    (library / "REVIEW_MANIFEST.json").write_text(json.dumps({"note": "Approval needs a human reviewer recorded in reviews.json with the file's sha256. Nothing here is academically approved unless review_status is 'approved'.", "topics": rows}, indent=2))
    with (library / "REVIEW_MANIFEST.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    by: dict[str, int] = {}
    for r in rows:
        by[r["review_status"]] = by.get(r["review_status"], 0) + 1
    print(f"wrote REVIEW_MANIFEST.json and .csv: {len(rows)} topics; " + ", ".join(f"{k}={v}" for k, v in sorted(by.items())))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["report", "export-curriculum", "build-manifest", "validate", "review-manifest"])
    ap.add_argument("--library", required=True)
    ap.add_argument("--download-manifest", help="for build-manifest: manifests/manifest.json written by download_open_resources")
    a = ap.parse_args()
    lib = Path(a.library).expanduser()
    if a.command == "report":
        return report(lib)
    if a.command == "export-curriculum":
        return export_curriculum(lib)
    if a.command == "validate":
        return validate(lib)
    if a.command == "review-manifest":
        return write_review_manifest(lib)
    return build_manifest(lib, Path(a.download_manifest).expanduser() if a.download_manifest else None)


if __name__ == "__main__":
    sys.exit(main())
