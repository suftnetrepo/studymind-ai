"""
Provision the GCSE pathway: the "Ciquis GCSE Academy" system lecturer and the GCSE subject modules.

Idempotent. Safe to re-run: existing accounts and modules are found and left alone. It creates no content.

  Dry run (default; shows what would happen and which database it would touch):
      python -m scripts.gcse.seed_gcse
  Apply:
      GCSE_SYSTEM_PASSWORD='...' python -m scripts.gcse.seed_gcse --apply

Environment:
  GCSE_SYSTEM_EMAIL     default gcse@ciquis.com
  GCSE_SYSTEM_PASSWORD  required with --apply when the account does not exist yet (min 12 chars, an uppercase letter and a
                        digit). Never printed or logged. Keep it in your secrets store: scripts/gcse/ingest_gcse.py
                        logs in with it.
  --unpublished         create the modules unpublished: students are not auto-enrolled until you publish them.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import uuid
from urllib.parse import urlsplit

from pathlib import Path

from sqlalchemy import select

from app.auth.security import hash_password
from app.config import get_settings
from app.db.engine import AsyncSessionLocal, engine
from app.db.models import Module, User

# Modules are matched by (owner, board, spec_code), not by title, so renaming a title never creates a duplicate.
SUBJECTS = [
    {
        "title": "GCSE Mathematics",
        "emoji": "➗",
        "description": "GCSE Mathematics (AQA 8300), Foundation and Higher. Shared revision materials, worked examples and practice.",
        "gcse": {"board": "AQA", "subject": "mathematics", "spec_code": "8300", "tiers": ["foundation", "higher"]},
    },
    {
        "title": "GCSE Chemistry",
        "emoji": "⚗️",
        "description": "GCSE Chemistry (AQA 8462), Foundation and Higher. Shared revision materials, worked examples and practice.",
        "gcse": {"board": "AQA", "subject": "chemistry", "spec_code": "8462", "tiers": ["foundation", "higher"]},
    },
]


CURRICULUM_DIR = Path(__file__).parent / "curriculum"


def load_curriculum(subject: str) -> dict:
    """The topic map for a subject: areas and topics (id, title, tiers, DfE statements). Structure only, no teaching content."""
    d = json.loads((CURRICULUM_DIR / f"{subject}.json").read_text())
    return {"areas": d["areas"], "topics": d["topics"]}


def db_target() -> str:
    s = get_settings()
    if s.database_url:
        p = urlsplit(s.database_url)
        return f"{p.hostname}:{p.port or ''}{p.path}"
    return f"{s.postgres_host}:{s.postgres_port}/{s.postgres_db}"


def password_ok(pw: str) -> bool:
    return len(pw) >= 12 and any(c.isupper() for c in pw) and any(c.isdigit() for c in pw)


async def run(apply: bool, published: bool) -> int:
    # The app's engine can echo SQL, parameters included. Never let that put a password hash in this script's output.
    engine.sync_engine.echo = False
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    verb = "CREATING" if apply else "would be CREATED"
    email = os.environ.get("GCSE_SYSTEM_EMAIL", "gcse@ciquis.com").strip().lower()
    print(f"Database: {db_target()}")
    print(f"Mode: {'APPLY' if apply else 'DRY RUN (nothing will be written; pass --apply)'}")
    async with AsyncSessionLocal() as db:
        owner = (await db.execute(select(User).where(User.email == email))).scalar_one_or_none()
        if owner is None:
            pw = os.environ.get("GCSE_SYSTEM_PASSWORD", "")
            print(f"- system lecturer {email}: {verb}")
            if apply:
                if not password_ok(pw):
                    print("ERROR: set GCSE_SYSTEM_PASSWORD (min 12 chars, one uppercase letter, one digit)", file=sys.stderr)
                    return 2
                owner = User(
                    id=uuid.uuid4(), email=email, password_hash=hash_password(pw), full_name="Ciquis GCSE Academy",
                    role="lecturer", is_active=True, is_verified=True,
                )
                db.add(owner)
                await db.flush()
        elif owner.role != "lecturer":
            print(f"ERROR: {email} exists with role '{owner.role}', not lecturer. Refusing to touch it.", file=sys.stderr)
            return 2
        else:
            print(f"- system lecturer {email}: exists")

        for spec in SUBJECTS:
            existing = None
            if owner is not None:
                rows = (await db.execute(select(Module).where(Module.owner_id == owner.id))).scalars().all()
                existing = next(
                    (m for m in rows if isinstance(m.module_metadata, dict)
                     and m.module_metadata.get("gcse", {}).get("spec_code") == spec["gcse"]["spec_code"]
                     and m.module_metadata.get("gcse", {}).get("board") == spec["gcse"]["board"]), None)
            curriculum = load_curriculum(spec["gcse"]["subject"])
            if existing:
                print(f"- {spec['title']}: exists (id {existing.id}, published={existing.module_metadata['gcse'].get('published')})")
                if existing.module_metadata["gcse"].get("topics") != curriculum["topics"]:
                    print(f"    curriculum {'UPDATING' if apply else 'would be UPDATED'}: {len(curriculum['topics'])} topics")
                    if apply:  # assign a new dict so SQLAlchemy sees the JSONB change; published and everything else is kept
                        meta = dict(existing.module_metadata)
                        meta["gcse"] = {**meta["gcse"], **curriculum}
                        existing.module_metadata = meta
                continue
            print(f"- {spec['title']}: {verb} ({'published' if published else 'unpublished'})")
            if apply:
                module = Module(
                    id=uuid.uuid4(), owner_id=owner.id, title=spec["title"], description=spec["description"],
                    access_type="class", status="active", course_code=None,  # no code: not joinable by code, only auto-enrolled
                    module_metadata={"emoji": spec["emoji"], "gcse": {**spec["gcse"], **curriculum, "published": published}},
                )
                db.add(module)
                await db.flush()
                print(f"    created id {module.id}")
        if apply:
            await db.commit()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="write changes (default is a dry run)")
    ap.add_argument("--unpublished", action="store_true", help="create modules unpublished (no auto-enrolment yet)")
    a = ap.parse_args()
    return asyncio.run(run(a.apply, not a.unpublished))


if __name__ == "__main__":
    raise SystemExit(main())
