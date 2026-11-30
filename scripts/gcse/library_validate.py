"""
Content validation and academic review tracking for the local GCSE learning library. Pure functions, no network.

Validation is automatic and is NOT academic approval: it checks structure (every required section, question and answer counts,
the original-material banner), the curriculum map, placeholder text, and that every chemical equation balances. A topic is
approved for students only through a recorded human review (library/reviews.json): a named reviewer, a date, the outcome
"approved", and the checksum of the file that was reviewed. If the file changes afterwards the approval no longer applies.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

REQUIRED_SECTIONS = [
    "## Learning objectives", "## Teaching notes", "## Key definitions and formulae", "## Worked examples",
    "## Foundation practice questions", "## Higher practice questions", "## Answers and marking guidance",
    "## Common mistakes", "## Revision summary",
]
SUBJECTS = ("mathematics", "chemistry")
Q = re.compile(r"^\d+\. \[\d+ marks?\]", re.M)
A = re.compile(r"^\d+\. ", re.M)


def sha256_text(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── chemical equations ──────────────────────────────────────────────────────

def _formula_atoms(formula: str) -> Counter:
    formula = re.sub(r"\((?:s|l|g|aq)\)$", "", formula)
    stack = [Counter()]
    i = 0
    while i < len(formula):
        c = formula[i]
        if c == "(":
            stack.append(Counter()); i += 1
        elif c == ")":
            if len(stack) == 1:
                raise ValueError(f"unmatched bracket in {formula!r}")
            i += 1
            m = re.match(r"\d+", formula[i:]); n = int(m.group()) if m else 1
            i += len(m.group()) if m else 0
            top = stack.pop()
            for k, v in top.items():
                stack[-1][k] += v * n
        else:
            m = re.match(r"[A-Z][a-z]?", formula[i:])
            if not m:
                raise ValueError(formula)
            el = m.group(); i += len(el)
            m2 = re.match(r"\d+", formula[i:]); n = int(m2.group()) if m2 else 1
            i += len(m2.group()) if m2 else 0
            stack[-1][el] += n
    if len(stack) != 1:
        raise ValueError(f"unclosed bracket in {formula!r}")
    return stack[0]


def _side_atoms(side: str) -> Counter:
    total: Counter = Counter()
    for species in re.split(r" \+ ", side.strip()):
        m = re.match(r"^(\d+)?\s*(.+)$", species.strip())
        n = int(m.group(1)) if m.group(1) else 1
        for k, v in _formula_atoms(m.group(2)).items():
            total[k] += v * n
    return total


_F = r"(?:\d+)?[A-Z][A-Za-z0-9()]*(?:\((?:s|l|g|aq)\))?"
EQUATION = re.compile(rf"({_F}(?: \+ {_F})*) gives ({_F}(?: \+ {_F})*)")


def unbalanced_equations(text: str) -> list[str]:
    """
    Equations written "A + B gives C + D" whose atoms do not balance. Lines that are exercises (a "Balance:" instruction) or that deliberately
    leave a blank ("...") are skipped. Ionic equations with charges are not parsed.
    """
    bad = []
    for line in text.splitlines():
        if re.search(r"\bBalance\b|\.\.\.", line):
            continue
        for m in EQUATION.finditer(line):
            try:
                if _side_atoms(m.group(1)) != _side_atoms(m.group(2)):
                    bad.append(f"{m.group(1)} gives {m.group(2)}")
            except ValueError:
                continue
    return bad


# ── topics and library ──────────────────────────────────────────────────────

def validate_topic(text: str, topic: dict, subject: str) -> list[str]:
    problems = [f"missing section '{s}'" for s in REQUIRED_SECTIONS if s not in text]
    if problems:
        return problems
    if "Review status: DRAFT" not in text and topic.get("review_status") != "approved":
        problems.append("no draft banner")
    if "not** an exam-board resource" not in text:
        problems.append("does not say it is original Ciquis material and not an exam-board resource")
    f = text.split("## Foundation practice questions")[1].split("## Higher practice questions")[0]
    h = text.split("## Higher practice questions")[1].split("## Answers and marking guidance")[0]
    ans = text.split("## Answers and marking guidance")[1].split("## Common mistakes")[0]
    fq, hq, na = len(Q.findall(f)), len(Q.findall(h)), len(A.findall(ans))
    if fq < 2 or hq < 2:
        problems.append(f"too few practice questions ({fq} Foundation, {hq} Higher)")
    if na != fq + hq:
        problems.append(f"{fq + hq} questions but {na} answers")
    if re.search(r"\bTODO\b|\bTBD\b|lorem ipsum", text, re.I):
        problems.append("placeholder text")
    if topic.get("tiers") == "higher" and "Higher tier" not in text:
        problems.append("Higher-only topic is not labelled as Higher tier")
    if subject == "chemistry":
        problems += [f"equation does not balance: {e}" for e in unbalanced_equations(text)]
    return problems


def counts(text: str) -> dict:
    f = text.split("## Foundation practice questions")[1].split("## Higher practice questions")[0]
    h = text.split("## Higher practice questions")[1].split("## Answers and marking guidance")[0]
    return {"words": len(text.split()), "foundation_questions": len(Q.findall(f)), "higher_questions": len(Q.findall(h))}


def load_reviews(library: Path) -> dict:
    p = library / "reviews.json"
    return json.loads(p.read_text()).get("reviews", {}) if p.exists() else {}


def effective_review(library: Path, subject: str, topic: dict, reviews: dict | None = None) -> str:
    """
    "approved" only if reviews.json holds, for this topic, outcome "approved", a reviewer, a date, and the sha256 of the file as it is now.
    Otherwise the topic's own status (pending_teacher_review, not_started) or "changes_requested" / "approval_void_file_changed".
    """
    reviews = load_reviews(library) if reviews is None else reviews
    base = topic.get("review_status") if topic.get("review_status") != "approved" else "pending_teacher_review"
    r = reviews.get(f"{subject}/{topic['id']}")
    if not r or not topic.get("file"):
        return base or "not_started"
    if r.get("outcome") != "approved":
        return "changes_requested" if r.get("outcome") == "changes_requested" else base
    if not (r.get("reviewer") or "").strip() or not (r.get("date") or "").strip():
        return base
    if r.get("sha256") != sha256_text(library / subject / topic["file"]):
        return "approval_void_file_changed"
    return "approved"


def validate_library(library: Path) -> dict:
    out = {"topics": 0, "written": 0, "problems": [], "files": 0, "words": 0, "foundation_questions": 0, "higher_questions": 0}
    for subject in SUBJECTS:
        d = json.loads((library / "curriculum" / f"{subject}.json").read_text())
        mapped = set()
        for t in d["topics"]:
            out["topics"] += 1
            if not t.get("file"):
                out["problems"].append(f"{subject}/{t['id']}: no file written yet")
                continue
            mapped.add(t["file"])
            path = library / subject / t["file"]
            if not path.is_file():
                out["problems"].append(f"{subject}/{t['id']}: mapped file {t['file']} is missing"); continue
            text = path.read_text()
            out["written"] += 1
            c = counts(text) if all(s in text for s in REQUIRED_SECTIONS) else {"words": len(text.split()), "foundation_questions": 0, "higher_questions": 0}
            for k in ("words", "foundation_questions", "higher_questions"):
                out[k] += c[k]
            out["problems"] += [f"{subject}/{t['id']}: {p}" for p in validate_topic(text, t, subject)]
        out["files"] += len(mapped)
        for f in sorted({p.name for p in (library / subject).glob("*.md")} - mapped):
            out["problems"].append(f"{subject}/{f}: file is not in the curriculum map")
    return out


def review_manifest(library: Path) -> list[dict]:
    reviews = load_reviews(library)
    rows = []
    for subject in SUBJECTS:
        d = json.loads((library / "curriculum" / f"{subject}.json").read_text())
        for t in d["topics"]:
            row = {"subject": subject, "topic_id": t["id"], "title": t["title"], "tiers": t["tiers"], "curriculum_refs": "; ".join(t["curriculum_refs"]),
                   "file": t.get("file") or "", "words": 0, "foundation_questions": 0, "higher_questions": 0, "sha256": "",
                   "automatic_validation": "not_written", "review_status": "not_started", "reviewer": "", "review_date": "", "review_notes": ""}
            if t.get("file") and (library / subject / t["file"]).is_file():
                path = library / subject / t["file"]; text = path.read_text()
                problems = validate_topic(text, t, subject)
                row.update(counts(text) if not any(p.startswith("missing section") for p in problems) else {}, sha256=sha256_text(path),
                           automatic_validation="passed" if not problems else "problems: " + "; ".join(problems))
                row["review_status"] = effective_review(library, subject, t, reviews)
                r = reviews.get(f"{subject}/{t['id']}", {})
                row.update(reviewer=r.get("reviewer", ""), review_date=r.get("date", ""), review_notes=r.get("notes", ""))
            rows.append(row)
    return rows
