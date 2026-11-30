"""GCSE learning features: tier, topic progress, revision recommendations, curriculum maps, tier-aware tutoring."""
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app import gcse
from app.agents.rag_pipeline import build_system_prompt, TIER_RULES, YOUNG_LEARNER_RULES
from app.api.gcse import router
from app.auth.dependencies import require_auth
from app.db.engine import get_db
from app.db.models import User
from app.gcse_progress import build_subject, in_tier, norm, recommend, topic_status

CURR = Path(__file__).parent.parent / "scripts" / "gcse" / "curriculum"


# ── Status thresholds ───────────────────────────────────────────────────────

@pytest.mark.parametrize("score,status", [(None, "not_started"), (0, "needs_work"), (49.9, "needs_work"), (50, "improving"), (79.9, "improving"), (80, "secure"), (100, "secure")])
def test_topic_status_thresholds(score, status):
    assert topic_status(score) == status


def test_higher_only_topics_are_hidden_from_foundation_students_only():
    higher, both = {"tiers": "higher"}, {"tiers": "both"}
    assert in_tier(higher, "foundation") is False
    assert in_tier(higher, "higher") is True and in_tier(higher, None) is True
    assert in_tier(both, "foundation") is True


# ── Subject progress ────────────────────────────────────────────────────────

META = {"subject": "mathematics", "spec_code": "8300",
        "areas": [{"id": "number", "title": "Number"}, {"id": "algebra", "title": "Algebra"}],
        "topics": [
            {"id": "n1", "order": 1, "area": "number", "title": "Standard form", "tiers": "both"},
            {"id": "n2", "order": 2, "area": "number", "title": "Surds and exact calculation", "tiers": "higher"},
            {"id": "a1", "order": 3, "area": "algebra", "title": "Quadratic equations", "tiers": "both"},
            {"id": "a2", "order": 4, "area": "algebra", "title": "Simultaneous equations", "tiers": "both"},
        ]}


def attempt(title, score, at="2026-12-01T10:00:00+00:00"):
    return {"title": title, "score": score, "at": at}


def subject(attempts, tier=None):
    return build_subject("m1", "GCSE Mathematics", META, attempts, tier)


def topic(s, tid):
    return next(t for a in s["areas"] for t in a["topics"] if t["id"] == tid)


def test_no_quizzes_means_nothing_started():
    s = subject([])
    assert s["topics_total"] == 4 and s["topics_started"] == 0 and s["topics_secure"] == 0
    assert [t["status"] for a in s["areas"] for t in a["topics"]] == ["not_started"] * 4
    assert [a["title"] for a in s["areas"]] == ["Number", "Algebra"]


def test_quiz_scores_become_topic_progress_matching_titles_loosely():
    s = subject([attempt("  quadratic EQUATIONS ", 90), attempt("Standard form", 40)])
    assert topic(s, "a1")["status"] == "secure" and topic(s, "n1")["status"] == "needs_work"
    assert s["topics_started"] == 2 and s["topics_secure"] == 1


def test_latest_score_decides_the_status_and_best_is_kept():
    s = subject([attempt("Standard form", 70), attempt("Standard form", 30), attempt("Standard form", 95)])  # newest first
    t = topic(s, "n1")
    assert t["latest_score"] == 70 and t["status"] == "improving" and t["best_score"] == 95 and t["attempts"] == 3


def test_unsubmitted_quizzes_and_other_titles_do_not_count():
    s = subject([attempt("Standard form", None), attempt("Some unrelated quiz", 100)])
    assert s["topics_started"] == 0


def test_foundation_students_do_not_see_higher_topics_or_count_them():
    s = subject([attempt("Surds and exact calculation", 100)], tier="foundation")
    t = topic(s, "n2")
    assert t["in_tier"] is False and s["topics_total"] == 3 and s["topics_secure"] == 0  # not counted toward their progress
    assert subject([], tier="higher")["topics_total"] == 4


# ── Recommendations ─────────────────────────────────────────────────────────

def test_recommendations_order_weakest_first_then_untried_then_improving():
    s = subject([attempt("Standard form", 65), attempt("Quadratic equations", 20)])
    recs = recommend([s])
    assert [r["topic"] for r in recs] == ["Quadratic equations", "Surds and exact calculation", "Simultaneous equations", "Standard form"]
    assert recs[0]["status"] == "needs_work" and "20%" in recs[0]["reason"]
    assert "haven't tried" in recs[1]["reason"] and "65%" in recs[3]["reason"]


def test_secure_topics_are_not_recommended_and_foundation_skips_higher_only():
    s = subject([attempt("Standard form", 95)], tier="foundation")
    topics = [r["topic"] for r in recommend([s])]
    assert "Standard form" not in topics and "Surds and exact calculation" not in topics
    assert topics == ["Quadratic equations", "Simultaneous equations"]


def test_recommendations_are_limited_and_carry_the_module():
    big = {"subject": "x", "spec_code": "1", "areas": [{"id": "a", "title": "A"}],
           "topics": [{"id": f"t{i}", "order": i, "area": "a", "title": f"Topic {i}", "tiers": "both"} for i in range(12)]}
    recs = recommend([build_subject("m9", "GCSE X", big, [], None)])
    assert len(recs) == 5 and all(r["module_id"] == "m9" for r in recs)
    assert [r["topic"] for r in recs] == [f"Topic {i}" for i in range(5)]  # curriculum order among untried topics


def test_everything_secure_gives_no_recommendations():
    assert recommend([subject([attempt(t["title"], 90) for t in META["topics"]])]) == []


def test_norm_collapses_case_and_whitespace():
    assert norm("  A   b\tC ") == "a b c" and norm(None) == ""


# ── Curriculum maps ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("subject_name,code", [("mathematics", "8300"), ("chemistry", "8462")])
def test_curriculum_maps_are_well_formed(subject_name, code):
    d = json.loads((CURR / f"{subject_name}.json").read_text())
    assert d["subject"] == subject_name and d["spec_code"] == code and d["curriculum_reference"]
    areas = {a["id"] for a in d["areas"]}
    ids = [t["id"] for t in d["topics"]]
    titles = [norm(t["title"]) for t in d["topics"]]
    assert len(ids) == len(set(ids)) and len(titles) == len(set(titles))  # unique ids and titles (titles are how quizzes map to topics)
    assert [t["order"] for t in d["topics"]] == list(range(1, len(ids) + 1))
    for t in d["topics"]:
        assert t["area"] in areas and t["tiers"] in ("both", "higher") and t["curriculum_refs"] and len(t["title"]) <= 200
        assert set(t) == {"id", "order", "area", "title", "tiers", "curriculum_refs"}  # structure only: no teaching content in the repo


def test_every_area_has_topics_and_maths_covers_all_dfe_areas():
    d = json.loads((CURR / "mathematics.json").read_text())
    assert {t["area"] for t in d["topics"]} == {"number", "algebra", "ratio", "geometry", "probability", "statistics"}
    refs = {r.split()[0] for t in d["topics"] for r in t["curriculum_refs"]}
    assert {"Number", "Algebra", "Ratio", "Geometry", "Probability", "Statistics"} <= refs


# ── Quiz titles ─────────────────────────────────────────────────────────────

def test_gcse_quiz_title_is_the_topic_only_for_gcse_modules():
    gcse_module = SimpleNamespace(module_metadata={"gcse": {"published": True}})
    assert gcse.gcse_quiz_title(gcse_module, "  Standard form ") == "Standard form"
    assert gcse.gcse_quiz_title(gcse_module, "") is None and gcse.gcse_quiz_title(gcse_module, None) is None
    assert gcse.gcse_quiz_title(SimpleNamespace(module_metadata=None), "Standard form") is None
    assert gcse.gcse_quiz_title(gcse_module, "x" * 400) == "x" * 255


# ── Tutor prompt ────────────────────────────────────────────────────────────

def test_tier_rules_apply_only_to_gcse_audiences():
    assert TIER_RULES["foundation"] in build_system_prompt("normal", "gcse:foundation")
    assert TIER_RULES["higher"] in build_system_prompt("normal", "gcse:higher")
    plain = build_system_prompt("normal", "gcse")
    assert YOUNG_LEARNER_RULES in plain and "FOUNDATION tier" not in plain and "HIGHER tier" not in plain
    assert "FOUNDATION" not in build_system_prompt("normal", "other:foundation") and "FOUNDATION" not in build_system_prompt("normal")


def test_gcse_prompt_covers_practice_questions_and_marking():
    p = build_system_prompt("normal", "gcse:higher")
    assert "Practice questions" in p and "worked solution" in p and "not an official mark" in p


# ── Endpoints ───────────────────────────────────────────────────────────────

def set_flag(monkeypatch, enabled, internal=""):
    monkeypatch.setattr(gcse, "get_settings", lambda: SimpleNamespace(
        gcse_enabled=enabled, gcse_internal_email_list=[e.strip().lower() for e in internal.split(",") if e.strip()]))


class OverviewDb:
    def __init__(self, modules, rows, assessments=()):
        self.queue = [SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: modules)), SimpleNamespace(all=lambda: rows),
                      SimpleNamespace(all=lambda: list(assessments))]
        self.commits = 0

    async def execute(self, *_a, **_k):
        return self.queue.pop(0)

    async def commit(self):
        self.commits += 1


def gcse_module(title="GCSE Mathematics", published=True):
    return SimpleNamespace(id=uuid4(), title=title, status="active", access_type="class", owner_id=uuid4(),
                           module_metadata={"gcse": {**META, "published": published}})


def student(profile=None, role="student", email="kid@example.com"):
    return User(id=uuid4(), email=email, role=role, full_name="Sam", password_hash="x", profile=profile)


async def call(monkeypatch, method, path, user, db, **kw):
    app = FastAPI(); app.include_router(router)
    app.dependency_overrides[require_auth] = lambda: user
    app.dependency_overrides[get_db] = lambda: db
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        return await c.request(method, path, **kw)


@pytest.mark.asyncio
async def test_overview_returns_progress_and_recommendations(monkeypatch):
    set_flag(monkeypatch, True)
    m = gcse_module()
    from datetime import datetime, timezone
    rows = [(m.id, "Quadratic equations", 90.0, datetime(2026, 12, 2, tzinfo=timezone.utc)), (m.id, "Standard form", 30.0, datetime(2026, 12, 1, tzinfo=timezone.utc))]
    user = student({"gcse": {"since": "2026-12-01", "tier": "higher"}})
    r = await call(monkeypatch, "GET", "/api/gcse/overview", user, OverviewDb([m], rows))
    body = r.json()
    assert r.status_code == 200 and body["tier"] == "higher"
    s = body["subjects"][0]
    assert s["title"] == "GCSE Mathematics" and s["topics_total"] == 4 and s["topics_secure"] == 1 and s["topics_started"] == 2
    assert body["recommendations"][0]["topic"] == "Standard form"  # the weakest topic first


@pytest.mark.asyncio
async def test_overview_skips_unpublished_modules(monkeypatch):
    set_flag(monkeypatch, True)
    r = await call(monkeypatch, "GET", "/api/gcse/overview", student({"gcse": {}}), OverviewDb([gcse_module(published=False)], []))
    assert r.json()["subjects"] == []


@pytest.mark.asyncio
async def test_overview_and_tier_are_404_while_gcse_is_closed(monkeypatch):
    set_flag(monkeypatch, False)
    user = student({"gcse": {}})
    assert (await call(monkeypatch, "GET", "/api/gcse/overview", user, OverviewDb([], []))).status_code == 404
    assert (await call(monkeypatch, "PUT", "/api/gcse/tier", user, OverviewDb([], []), json={"tier": "higher"})).status_code == 404


@pytest.mark.asyncio
async def test_internal_testers_can_use_the_endpoints_while_closed(monkeypatch):
    set_flag(monkeypatch, False, internal="kid@example.com")
    r = await call(monkeypatch, "GET", "/api/gcse/overview", student({"gcse": {}}), OverviewDb([], []))
    assert r.status_code == 200


@pytest.mark.asyncio
async def test_choosing_a_tier_updates_only_the_marker(monkeypatch):
    set_flag(monkeypatch, True)
    user = student({"gcse": {"since": "2026-12-01", "tier": None}, "bio": "hi"})
    db = OverviewDb([], [])
    r = await call(monkeypatch, "PUT", "/api/gcse/tier", user, db, json={"tier": "foundation"})
    assert r.status_code == 200 and r.json()["learning_profile"]["tier"] == "foundation" and db.commits == 1
    assert user.profile["bio"] == "hi" and user.profile["gcse"]["since"] == "2026-12-01"


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["expert", "", "HIGHER", None])
async def test_an_invalid_tier_is_rejected(monkeypatch, bad):
    set_flag(monkeypatch, True)
    r = await call(monkeypatch, "PUT", "/api/gcse/tier", student({"gcse": {}}), OverviewDb([], []), json={"tier": bad})
    assert r.status_code == 422


@pytest.mark.asyncio
async def test_only_gcse_students_can_choose_a_tier(monkeypatch):
    set_flag(monkeypatch, True)
    db = OverviewDb([], [])
    r = await call(monkeypatch, "PUT", "/api/gcse/tier", student(None), db, json={"tier": "higher"})
    assert r.status_code == 403 and db.commits == 0


def test_the_tier_cannot_be_set_through_the_profile_update():
    existing = {"gcse": {"since": "x", "tier": "foundation"}}
    assert gcse.merge_profile_update(existing, {"gcse": {"tier": "higher"}})["gcse"]["tier"] == "foundation"
