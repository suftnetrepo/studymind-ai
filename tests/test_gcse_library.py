"""GCSE learning library: automatic validation and tamper-evident review approval (nothing is approved without a recorded human review)."""
import json
from pathlib import Path

import pytest

from scripts.gcse import library_validate as v

BANNER = "> **Original Ciquis learning material**. Written by Ciquis; it is **not** an exam-board resource. **Review status: DRAFT, pending review by a qualified teacher.**"


def topic_text(f_q=2, h_q=2, answers=None, extra="", tier_label=False):
    fq = "\n".join(f"{i}. [2 marks] Foundation question {i}." for i in range(1, f_q + 1))
    hq = "\n".join(f"{i}. [3 marks] Higher question {i}." for i in range(1, h_q + 1))
    n = f_q + h_q if answers is None else answers
    ans = "\n".join(f"{i}. M1 method. A1 answer." for i in range(1, n + 1))
    return f"""# Topic

{BANNER}
{'This topic is assessed at Higher tier.' if tier_label else ''}

## Learning objectives
- x

## Teaching notes
text

## Key definitions and formulae
- y

## Worked examples
1. z
{extra}
## Foundation practice questions
{fq}

## Higher practice questions
{hq}

## Answers and marking guidance
{ans}

## Common mistakes
- m

## Revision summary
- r
"""


TOPIC = {"id": "t1", "tiers": "both", "file": "t1-topic.md", "review_status": "pending_teacher_review"}


def lib(tmp_path: Path, text: str, tiers="both", subject="mathematics") -> Path:
    for s in v.SUBJECTS:
        (tmp_path / s).mkdir(parents=True, exist_ok=True)
    (tmp_path / "curriculum").mkdir(exist_ok=True)
    for s in v.SUBJECTS:
        topics = [{"id": "t1", "order": 1, "area": "a", "title": "Topic", "tiers": tiers, "curriculum_refs": ["Number 1"],
                   "file": "t1-topic.md", "status": "drafted", "review_status": "pending_teacher_review"}] if s == subject else []
        (tmp_path / "curriculum" / f"{s}.json").write_text(json.dumps({"subject": s, "spec_code": "1", "curriculum_reference": "x", "areas": [{"id": "a", "title": "A"}], "topics": topics}))
    (tmp_path / subject / "t1-topic.md").write_text(text)
    return tmp_path


# ── Equations ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("eq", ["2H2 + O2 gives 2H2O", "CH4 + 2O2 gives CO2 + 2H2O", "4Fe + 3O2 gives 2Fe2O3", "Ca(OH)2 + 2HCl gives CaCl2 + 2H2O",
                                "2Al + 6HCl gives 2AlCl3 + 3H2", "Mg(s) + 2HCl(aq) gives MgCl2(aq) + H2(g)", "(NH4)2SO4 + 2NaOH gives Na2SO4 + 2NH3 + 2H2O"])
def test_balanced_equations_pass(eq):
    assert v.unbalanced_equations(f"Example: {eq}.") == []


@pytest.mark.parametrize("eq", ["H2 + O2 gives H2O", "Fe + O2 gives Fe2O3", "CH4 + O2 gives CO2 + H2O", "2Mg + O2 gives MgO"])
def test_unbalanced_equations_are_found(eq):
    assert v.unbalanced_equations(f"Worked example: {eq}.") == [eq]


def test_exercise_lines_and_blanks_are_skipped():
    text = "1. [3 marks] Balance: H2 + O2 gives H2O.\n2. [2 marks] Complete: C10H22 gives C8H18 + ...\n"
    assert v.unbalanced_equations(text) == []


def test_prose_and_stray_brackets_do_not_crash():
    assert v.unbalanced_equations("The ion (NO3) gives nothing; Ca gives Mg) odd.") == []


# ── Topic validation ────────────────────────────────────────────────────────

def test_a_complete_topic_passes():
    assert v.validate_topic(topic_text(), TOPIC, "mathematics") == []


def test_a_missing_section_is_reported():
    t = topic_text().replace("## Common mistakes", "## Oops")
    assert v.validate_topic(t, TOPIC, "mathematics") == ["missing section '## Common mistakes'"]


def test_question_and_answer_counts_must_match():
    assert any("questions but" in p for p in v.validate_topic(topic_text(answers=3), TOPIC, "mathematics"))


def test_too_few_questions_are_reported():
    assert any("too few practice questions" in p for p in v.validate_topic(topic_text(f_q=1), TOPIC, "mathematics"))


def test_the_original_material_statement_and_draft_banner_are_required():
    no_stmt = topic_text().replace("it is **not** an exam-board resource", "")
    assert any("exam-board resource" in p for p in v.validate_topic(no_stmt, TOPIC, "mathematics"))
    no_banner = topic_text().replace("Review status: DRAFT", "Review status: fine")
    assert "no draft banner" in v.validate_topic(no_banner, TOPIC, "mathematics")


def test_placeholders_and_unlabelled_higher_topics_are_reported():
    assert "placeholder text" in v.validate_topic(topic_text(extra="TODO write this\n"), TOPIC, "mathematics")
    assert any("Higher tier" in p for p in v.validate_topic(topic_text(), {**TOPIC, "tiers": "higher"}, "mathematics"))
    assert v.validate_topic(topic_text(tier_label=True), {**TOPIC, "tiers": "higher"}, "mathematics") == []


def test_chemistry_equations_are_checked_but_maths_text_is_not():
    t = topic_text(extra="Example: H2 + O2 gives H2O\n")
    assert any("does not balance" in p for p in v.validate_topic(t, TOPIC, "chemistry"))
    assert v.validate_topic(t, TOPIC, "mathematics") == []


def test_library_validation_counts_and_flags(tmp_path):
    r = v.validate_library(lib(tmp_path, topic_text()))
    assert r["written"] == 1 and r["foundation_questions"] == 2 and r["higher_questions"] == 2 and r["problems"] == []
    (tmp_path / "mathematics" / "stray.md").write_text("x")
    assert any("not in the curriculum map" in p for p in v.validate_library(tmp_path)["problems"])


# ── Review: approval is human, recorded, and tied to the exact file ─────────

def review(tmp_path, **kw):
    sha = v.sha256_text(tmp_path / "mathematics" / "t1-topic.md")
    entry = {"outcome": "approved", "reviewer": "A. Teacher", "date": "2026-12-05", "sha256": sha, **kw}
    (tmp_path / "reviews.json").write_text(json.dumps({"reviews": {"mathematics/t1": entry}}))
    return entry


def status(tmp_path):
    t = json.loads((tmp_path / "curriculum" / "mathematics.json").read_text())["topics"][0]
    return v.effective_review(tmp_path, "mathematics", t)


def test_nothing_is_approved_without_a_recorded_review(tmp_path):
    lib(tmp_path, topic_text())
    assert status(tmp_path) == "pending_teacher_review"
    # even if someone edits the curriculum map to say approved
    m = json.loads((tmp_path / "curriculum" / "mathematics.json").read_text())
    m["topics"][0]["review_status"] = "approved"
    (tmp_path / "curriculum" / "mathematics.json").write_text(json.dumps(m))
    assert status(tmp_path) == "pending_teacher_review"


def test_a_complete_review_approves_the_topic(tmp_path):
    lib(tmp_path, topic_text()); review(tmp_path)
    assert status(tmp_path) == "approved"


@pytest.mark.parametrize("bad", [{"reviewer": ""}, {"reviewer": "   "}, {"date": ""}, {"outcome": "pending"}])
def test_an_incomplete_review_does_not_approve(tmp_path, bad):
    lib(tmp_path, topic_text()); review(tmp_path, **bad)
    assert status(tmp_path) != "approved"


def test_changes_requested_is_recorded(tmp_path):
    lib(tmp_path, topic_text()); review(tmp_path, outcome="changes_requested")
    assert status(tmp_path) == "changes_requested"


def test_editing_the_file_after_review_voids_the_approval(tmp_path):
    lib(tmp_path, topic_text()); review(tmp_path)
    assert status(tmp_path) == "approved"
    f = tmp_path / "mathematics" / "t1-topic.md"
    f.write_text(f.read_text() + "\nA late edit.\n")
    assert status(tmp_path) == "approval_void_file_changed"


def test_the_review_manifest_lists_every_topic_with_its_checksum(tmp_path):
    lib(tmp_path, topic_text()); review(tmp_path)
    rows = v.review_manifest(tmp_path)
    assert len(rows) == 1 and rows[0]["review_status"] == "approved" and rows[0]["reviewer"] == "A. Teacher"
    assert rows[0]["sha256"] == v.sha256_text(tmp_path / "mathematics" / "t1-topic.md") and rows[0]["automatic_validation"] == "passed"
    assert rows[0]["foundation_questions"] == 2 and rows[0]["higher_questions"] == 2


def test_the_ingest_manifest_uses_the_effective_status_not_the_map(tmp_path, monkeypatch):
    from scripts.gcse import library as L
    lib(tmp_path, topic_text())
    L.build_manifest(tmp_path, None)
    assert json.loads((tmp_path / "manifest.json").read_text())["items"][0]["review_status"] == "pending_teacher_review"
    review(tmp_path)
    L.build_manifest(tmp_path, None)
    assert json.loads((tmp_path / "manifest.json").read_text())["items"][0]["review_status"] == "approved"


# ── Practice papers: the scheme must account for every printed mark ─────────

PAPER = """# Paper

## Question 1
(a) [2 marks] Work out 3 + 4.
(b) [3 marks] Work out 6 x 7.

## Question 2
(a) [1 mark] Say hello.
"""
SCHEME = """# Scheme

## Question 1
(a) M1 add. A1 7.
(b) M1 multiply. M1 correct place value. A1 42.

## Question 2
(a) B1 hello.
"""


def test_a_scheme_that_matches_the_paper_passes():
    assert v.validate_paper(PAPER, SCHEME) == []
    assert v.paper_marks(PAPER) == {"Question 1(a)": 2, "Question 1(b)": 3, "Question 2(a)": 1}
    assert v.scheme_marks(SCHEME) == {"Question 1(a)": 2, "Question 1(b)": 3, "Question 2(a)": 1}


def test_marks_that_disagree_are_reported():
    bad = SCHEME.replace("M1 correct place value. ", "")
    assert v.validate_paper(PAPER, bad) == ["Question 1(b) is worth 3 on the paper but the scheme gives 2"]


def test_missing_and_extra_parts_are_reported():
    assert any("not in the mark scheme" in p for p in v.validate_paper(PAPER, SCHEME.replace("(a) B1 hello.", "")))
    assert any("not on the paper" in p for p in v.validate_paper(PAPER, SCHEME + "\n## Question 3\n(a) A1 x.\n"))


def test_a_paper_without_marked_parts_is_a_problem():
    assert v.validate_paper("# nothing", "# nothing") == ["the paper has no marked parts"]


def test_two_mark_tokens_count_by_their_digit():
    assert v.scheme_marks("## Question 1\n(a) B2 for the answer. M1 method.\n") == {"Question 1(a)": 3}


# ── Practice papers in the library ──────────────────────────────────────────

PBANNER = "> **Original Ciquis practice material**. It is **not** an official AQA past paper. **Review status: DRAFT, pending review by a qualified teacher.**"


def with_paper(tmp_path, paper=PAPER, scheme=SCHEME, slug="maths-test-paper"):
    d = tmp_path / "practice"; d.mkdir(exist_ok=True)
    (d / f"{slug}.md").write_text(paper.replace("# Paper", f"# Paper\n\n{PBANNER}", 1))
    if scheme is not None:
        (d / f"{slug}-mark-scheme.md").write_text(scheme.replace("# Scheme", f"# Scheme\n\n{PBANNER}", 1))


def test_a_good_practice_paper_validates_and_is_counted(tmp_path):
    lib(tmp_path, topic_text()); with_paper(tmp_path)
    r = v.validate_library(tmp_path)
    assert r["papers"] == 1 and r["problems"] == []


def test_a_paper_without_a_scheme_or_with_wrong_marks_is_a_problem(tmp_path):
    lib(tmp_path, topic_text()); with_paper(tmp_path, scheme=None)
    assert any("has no mark scheme" in p for p in v.validate_library(tmp_path)["problems"])
    with_paper(tmp_path, scheme=SCHEME.replace("A1 7.", ""))
    assert any("worth 2 on the paper" in p for p in v.validate_library(tmp_path)["problems"])


def test_a_paper_must_say_it_is_not_an_official_paper(tmp_path):
    lib(tmp_path, topic_text()); with_paper(tmp_path)
    f = tmp_path / "practice" / "maths-test-paper.md"
    f.write_text(f.read_text().replace("not** an official AQA past paper", "an AQA paper"))
    assert any("not an official AQA paper" in p for p in v.validate_library(tmp_path)["problems"])


def test_papers_appear_in_the_review_manifest_and_approval_needs_both_files(tmp_path):
    import hashlib
    lib(tmp_path, topic_text()); with_paper(tmp_path)
    row = [r for r in v.review_manifest(tmp_path) if r["subject"] == "practice"][0]
    assert row["review_status"] == "pending_teacher_review" and row["automatic_validation"] == "passed" and "6 marks in 3 parts" in row["review_notes"]
    (tmp_path / "reviews.json").write_text(json.dumps({"reviews": {"practice/maths-test-paper": {"outcome": "approved", "reviewer": "A. Teacher", "date": "2026-12-05", "sha256": row["sha256"]}}}))
    assert [r for r in v.review_manifest(tmp_path) if r["subject"] == "practice"][0]["review_status"] == "approved"
    s = tmp_path / "practice" / "maths-test-paper-mark-scheme.md"
    s.write_text(s.read_text() + "\nlate edit\n")
    assert [r for r in v.review_manifest(tmp_path) if r["subject"] == "practice"][0]["review_status"] == "approval_void_file_changed"
