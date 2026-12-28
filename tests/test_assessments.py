"""
GCSE student assessments, end to end against a real Postgres test database (see test_v1_documents.py for the conventions).
The question generator and the AI marker are replaced with fakes, so no model or search index is needed.
"""
import json
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from app import gcse
from app.api import assessments as api
from app.api.main import app
from app.assessments import generator, marker
from app.auth.dependencies import require_auth
from app.config import get_settings
from app.db.engine import Base, get_db
from app.db.models import Assessment, AssessmentQuestion, Enrolment, Module, User

settings = get_settings()


def _db_available() -> bool:
    from os import environ
    from tests.db_safety import UnsafeTestDatabase

    if not environ.get("TEST_DATABASE_URL"):
        return False
    try:
        eng = create_engine(settings.postgres_dsn_sync, poolclass=NullPool)
        with eng.connect():
            pass
        eng.dispose()
        return True
    except UnsafeTestDatabase:
        raise
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _db_available(), reason=f"Postgres test database '{settings.postgres_db}' not reachable")

META = {"subject": "mathematics", "spec_code": "8300", "published": True,
        "areas": [{"id": "number", "title": "Number"}],
        "topics": [
            {"id": "n1", "order": 1, "area": "number", "title": "Standard form", "tiers": "both"},
            {"id": "n2", "order": 2, "area": "number", "title": "Surds", "tiers": "higher"},
            {"id": "n3", "order": 3, "area": "number", "title": "Fractions", "tiers": "both"},
            {"id": "n4", "order": 4, "area": "number", "title": "Percentages", "tiers": "both"},
        ]}


@pytest.fixture(scope="module")
def sync_engine():
    assert "test" in settings.postgres_db, "refusing to run destructive tests against a non-test DB"
    eng = create_engine(settings.postgres_dsn_sync, poolclass=NullPool)
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def db(sync_engine):
    with Session(sync_engine) as session:
        yield session
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    with sync_engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))


class Who:
    """The signed-in user for the next request."""
    user_id = None


@pytest.fixture
def world(db, sync_engine, monkeypatch):
    """A GCSE module, two enrolled students (one Higher, one Foundation), and a lecturer owner."""
    owner = User(id=uuid.uuid4(), email="owner@x.dev", password_hash="x", full_name="Owner", role="lecturer")
    db.add(owner); db.flush()
    mod = Module(id=uuid.uuid4(), title="GCSE Mathematics", owner_id=owner.id, access_type="class", status="active", module_metadata={"gcse": META})
    other = Module(id=uuid.uuid4(), title="Ordinary", owner_id=owner.id, access_type="class", status="active")
    db.add_all([mod, other]); db.flush()

    def kid(name, tier):
        u = User(id=uuid.uuid4(), email=f"{name}@x.dev", password_hash="x", full_name=name, role="student", profile={"gcse": {"tier": tier}})
        db.add(u); db.flush()
        db.add_all([Enrolment(student_id=u.id, module_id=mod.id), Enrolment(student_id=u.id, module_id=other.id)])
        return u

    higher, foundation = kid("higher", "higher"), kid("foundation", "foundation")
    db.commit()

    monkeypatch.setattr(gcse, "get_settings", lambda: SimpleNamespace(gcse_enabled=True, gcse_internal_email_list=[]))
    engine = create_async_engine(settings.postgres_dsn, poolclass=NullPool)
    Session_ = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)

    async def _get_db():
        async with Session_() as session:
            yield session

    async def _auth():
        async with Session_() as session:
            return await session.get(User, Who.user_id)

    app.dependency_overrides[get_db] = _get_db
    app.dependency_overrides[require_auth] = _auth
    Who.user_id = higher.id
    yield SimpleNamespace(module=mod, ordinary=other, higher=higher, foundation=foundation, owner=owner, client=TestClient(app))
    app.dependency_overrides.clear()


class FakeAI:
    """Writes a valid question for every requested slot, and marks 'good' answers fully, 'half' answers partially, others zero."""
    def __init__(self):
        self.fail_generate = self.fail_mark = False
        self.generate_calls = self.mark_calls = 0

    def retrieve(self, query, module_id, student_id):
        return "Standard form writes numbers as a x 10^n."

    def generate(self, prompt):
        self.generate_calls += 1
        if self.fail_generate:
            raise RuntimeError("provider down")
        out = []
        for qtype, topic in re.findall(r'type=(\w+), topic="([^"]+)"', prompt):
            q = {"question": f"{topic}: question ({qtype}) with $x^2$", "explanation": "Because.", "worked_solution": "Step 1."}
            if qtype == "mcq":
                q.update(options=[{"id": i, "text": f"opt {i}"} for i in "abcd"], correct_answer="b")
            else:
                n = 2 if qtype == "short_answer" else 4
                q.update(correct_answer="the answer", mark_scheme=[{"point": f"point {k}", "marks": 1} for k in range(n)])
            out.append(q)
        return out

    def mark(self, prompt):
        self.mark_calls += 1
        if self.fail_mark:
            raise RuntimeError("provider down")
        results = []
        for block in prompt.split("Question ")[1:]:
            mx = int(re.search(r"max (\d+) marks", block).group(1))
            ans = block.split("Student answer:")[1].strip().split("\n")[0]
            results.append({"marks": mx if "good" in ans else (mx // 2 if "half" in ans else 0), "feedback": f"fb:{ans[:12]}"})
        return results


@pytest.fixture
def ai(monkeypatch):
    f = FakeAI()
    monkeypatch.setattr(generator, "retrieve", f.retrieve)
    monkeypatch.setattr(generator, "call_json", f.generate)
    monkeypatch.setattr(marker, "call_json", f.mark)
    return f


@pytest.fixture
def quota(monkeypatch):
    events = []

    @asynccontextmanager
    async def metered(user_id, feature):
        events.append("reserve")
        try:
            yield
        except BaseException:
            events.append("refund")
            raise
    monkeypatch.setattr(api, "metered_generation", metered)
    return events


def body(w, **kw):
    base = {"module_id": str(w.module.id), "scope": "single", "topic_ids": ["n1"], "question_types": ["mcq"], "question_count": 5, "mode": "now"}
    return {**base, **kw}


def create(w, **kw):
    return w.client.post("/api/assessments", json=body(w, **kw))


def answer_all(w, a, text_for):
    for q in a["questions"]:
        r = w.client.put(f"/api/assessments/{a['id']}/answers/{q['id']}", json={"answer": text_for(q)})
        assert r.status_code == 200, r.text


# ── Creating ────────────────────────────────────────────────────────────────

def test_empty_state_lists_nothing(world, ai):
    r = world.client.get(f"/api/assessments?module_id={world.module.id}")
    assert r.status_code == 200 and r.json() == {"assessments": []}


def test_single_topic_start_now_is_in_progress(world, ai, quota):
    r = create(world)
    assert r.status_code == 201
    a = r.json()
    assert a["status"] == "in_progress" and a["scope"] == "single" and a["question_count"] == 5
    assert [t["id"] for t in a["topics"]] == ["n1"] and a["started_at"] and a["deadline_at"] is None
    assert quota == ["reserve"]
    assert all(q["topic"] == "Standard form" and q["qtype"] == "mcq" for q in a["questions"])


def test_combined_needs_two_topics_and_spreads_questions(world, ai):
    assert create(world, scope="combined", topic_ids=["n1"]).status_code == 422
    a = create(world, scope="combined", topic_ids=["n1", "n3"], question_count=10).json()
    topics = [q["topic"] for q in a["questions"]]
    assert topics.count("Standard form") == 5 and topics.count("Fractions") == 5


def test_all_topics_uses_every_topic_visible_to_the_tier(world, ai):
    a = create(world, scope="all", topic_ids=[], question_count=10).json()   # Higher
    assert [t["id"] for t in a["topics"]] == ["n1", "n2", "n3", "n4"]
    Who.user_id = world.foundation.id
    a = create(world, scope="all", topic_ids=[], question_count=10).json()
    assert [t["id"] for t in a["topics"]] == ["n1", "n3", "n4"]       # "Surds" is Higher only


def test_foundation_student_cannot_pick_a_higher_only_topic(world, ai):
    Who.user_id = world.foundation.id
    r = create(world, topic_ids=["n2"])
    assert r.status_code == 422 and ai.generate_calls == 0
    assert create(world, topic_ids=["nope"]).status_code == 422


def test_mixed_types_get_their_own_marks(world, ai):
    a = create(world, question_types=["mcq", "short_answer", "exam_style"], question_count=15).json()
    by = {}
    for q in a["questions"]:
        by.setdefault(q["qtype"], []).append(q["max_marks"])
    assert {k: (len(v), set(v)) for k, v in by.items()} == {"mcq": (5, {1}), "short_answer": (5, {2}), "exam_style": (5, {4})}
    assert a["marking_method"] == "AI-assisted practice marking"
    assert create(world).json()["marking_method"] == "Automatic"


@pytest.mark.parametrize("count", [0, 7, 31, 100])
def test_only_the_offered_question_counts_are_accepted(world, ai, count):
    assert create(world, question_count=count).status_code == 422


def test_time_limit_sets_a_deadline_and_only_listed_limits_are_allowed(world, ai):
    a = create(world, time_limit_minutes=20).json()
    assert a["deadline_at"] and a["time_limit_minutes"] == 20
    assert create(world, time_limit_minutes=7).status_code == 422


def test_save_for_later_then_start(world, ai):
    a = create(world, mode="later").json()
    assert a["status"] == "draft" and a["started_at"] is None
    r = world.client.put(f"/api/assessments/{a['id']}/answers/{a['questions'][0]['id']}", json={"answer": "b"})
    assert r.status_code == 409                                    # cannot answer before starting
    s = world.client.post(f"/api/assessments/{a['id']}/start").json()
    assert s["status"] == "in_progress" and s["started_at"]


def test_scheduled_needs_a_future_time_and_can_start_now(world, ai):
    past = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    assert create(world, mode="scheduled", scheduled_for=past).status_code == 422
    assert create(world, mode="scheduled").status_code == 422
    future = (datetime.now(timezone.utc) + timedelta(days=1)).isoformat()
    a = create(world, mode="scheduled", scheduled_for=future).json()
    assert a["status"] == "scheduled" and a["scheduled_for"]
    assert world.client.post(f"/api/assessments/{a['id']}/start").json()["status"] == "in_progress"


def test_double_submitted_create_makes_one_assessment(world, ai, quota):
    first = create(world, client_request_id="req-1").json()
    second = create(world, client_request_id="req-1").json()
    assert first["id"] == second["id"] and ai.generate_calls == 1 and quota == ["reserve"]
    assert len(world.client.get(f"/api/assessments?module_id={world.module.id}").json()["assessments"]) == 1


def test_only_gcse_modules_take_assessments(world, ai):
    assert create(world, module_id=str(world.ordinary.id)).status_code == 404
    assert world.client.get(f"/api/assessments?module_id={world.ordinary.id}").status_code == 404


# ── Taking ──────────────────────────────────────────────────────────────────

def test_no_answers_or_guidance_leave_the_server_before_submission(world, ai):
    a = create(world, question_types=["mcq", "short_answer", "exam_style"], question_count=5).json()
    raw = json.dumps(world.client.get(f"/api/assessments/{a['id']}").json())
    for secret in ("correct_answer", "mark_scheme", "explanation", "worked_solution", "the answer", "point 0", "Because."):
        assert secret not in raw
    assert "result" not in a


def test_autosave_and_resume_keep_every_answer(world, ai):
    a = create(world, question_types=["mcq", "short_answer"], question_count=5).json()
    answers = {q["id"]: ("c" if q["qtype"] == "mcq" else "my working $x=3$") for q in a["questions"][:3]}
    for qid, text_ in answers.items():
        r = world.client.put(f"/api/assessments/{a['id']}/answers/{qid}", json={"answer": text_})
        assert r.status_code == 200
    again = world.client.get(f"/api/assessments/{a['id']}").json()        # "resume"
    assert again["status"] == "in_progress" and again["answered"] == 3
    assert {q["id"]: q["answer"] for q in again["questions"] if q["answer"]} == answers
    # overwriting works and clearing an answer removes it
    qid = a["questions"][0]["id"]
    world.client.put(f"/api/assessments/{a['id']}/answers/{qid}", json={"answer": ""})
    assert world.client.get(f"/api/assessments/{a['id']}").json()["answered"] == 2


def test_mcq_answer_must_be_one_of_the_options(world, ai):
    a = create(world).json()
    r = world.client.put(f"/api/assessments/{a['id']}/answers/{a['questions'][0]['id']}", json={"answer": "z"})
    assert r.status_code == 422


def test_answers_after_the_time_limit_are_refused_but_submitting_still_works(world, ai, db):
    a = create(world, time_limit_minutes=10).json()
    row = db.get(Assessment, uuid.UUID(a["id"]))
    row.deadline_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    db.commit()
    assert world.client.put(f"/api/assessments/{a['id']}/answers/{a['questions'][0]['id']}", json={"answer": "b"}).status_code == 409
    assert world.client.post(f"/api/assessments/{a['id']}/submit").json()["status"] == "completed"


# ── Marking and results ─────────────────────────────────────────────────────

def test_submit_marks_mcq_exactly_and_written_answers_with_partial_marks(world, ai):
    a = create(world, scope="combined", topic_ids=["n1", "n3"], question_types=["mcq", "short_answer", "exam_style"], question_count=10).json()
    def reply(q):
        if q["qtype"] == "mcq":
            return "b" if q["topic"] == "Standard form" else "a"
        return "good working" if q["topic"] == "Standard form" else "half working"
    answer_all(world, a, reply)
    r = world.client.post(f"/api/assessments/{a['id']}/submit")
    assert r.status_code == 200
    done = r.json()
    assert done["status"] == "completed" and done["submitted_at"]
    assert done["marks_available"] == sum(q["max_marks"] for q in done["questions"])
    assert done["marks_awarded"] == sum(q["marks_awarded"] for q in done["questions"])
    assert done["score"] == round(100 * done["marks_awarded"] / done["marks_available"], 1)
    verdicts = {q["verdict"] for q in done["questions"]}
    assert {"correct", "incorrect"} <= verdicts
    for q in done["questions"]:
        assert q["correct_answer"] and q["explanation"] and q["marking_method"] in ("auto", "ai") and q["feedback"]
        assert 0 <= q["marks_awarded"] <= q["max_marks"]
        if q["qtype"] == "mcq":
            assert q["marking_method"] == "auto" and q["marks_awarded"] in (0, 1)
    res = done["result"]
    assert res["correct"] + res["partial"] + res["incorrect"] == 10
    assert {t["topic"] for t in res["topics"]} == {"Standard form", "Fractions"}
    assert "not a GCSE grade" in res["note"] and "grade" not in {k for k in done}
    assert ai.mark_calls == 1                                         # one call marks every written answer


def test_partial_credit_is_recorded(world, ai):
    a = create(world, question_types=["exam_style"], question_count=5).json()
    answer_all(world, a, lambda q: "half working")
    done = world.client.post(f"/api/assessments/{a['id']}/submit").json()
    assert {q["verdict"] for q in done["questions"]} == {"partial"} and done["score"] == 50.0
    assert done["result"]["partial"] == 5


def test_unanswered_questions_score_zero_without_asking_the_marker(world, ai):
    a = create(world, question_types=["mcq", "short_answer"], question_count=5).json()
    done = world.client.post(f"/api/assessments/{a['id']}/submit").json()
    assert done["score"] == 0 and ai.mark_calls == 0
    assert all(q["feedback"] == "No answer given." for q in done["questions"])
    assert [t["topic"] for t in done["result"]["recommended"]] == ["Standard form"]


def test_results_stay_available_and_submitting_twice_is_harmless(world, ai):
    a = create(world).json()
    answer_all(world, a, lambda q: "b")
    first = world.client.post(f"/api/assessments/{a['id']}/submit").json()
    second = world.client.post(f"/api/assessments/{a['id']}/submit").json()
    assert first["score"] == second["score"] == 100.0 and first["submitted_at"] == second["submitted_at"]
    got = world.client.get(f"/api/assessments/{a['id']}").json()
    assert got["status"] == "completed" and got["questions"][0]["correct_answer"] == "b"
    assert world.client.put(f"/api/assessments/{a['id']}/answers/{a['questions'][0]['id']}", json={"answer": "a"}).status_code == 409
    assert world.client.post(f"/api/assessments/{a['id']}/start").status_code == 409


def test_cannot_submit_a_draft(world, ai):
    a = create(world, mode="later").json()
    assert world.client.post(f"/api/assessments/{a['id']}/submit").status_code == 409


def test_list_shows_progress_and_score(world, ai):
    a = create(world, question_count=5).json()
    answer_all(world, {**a, "questions": a["questions"][:2]}, lambda q: "b")
    row = world.client.get(f"/api/assessments?module_id={world.module.id}").json()["assessments"][0]
    assert row["status"] == "in_progress" and row["answered"] == 2 and row["question_count"] == 5 and row["score"] is None
    assert "questions" not in row


# ── Progress and recommendations ────────────────────────────────────────────

def test_completed_assessments_feed_gcse_progress(world, ai):
    a = create(world, scope="combined", topic_ids=["n1", "n3"], question_count=10).json()
    answer_all(world, a, lambda q: "b" if q["topic"] == "Standard form" else "a")
    world.client.post(f"/api/assessments/{a['id']}/submit")
    o = world.client.get("/api/gcse/overview").json()
    by = {t["title"]: t for area in o["subjects"][0]["areas"] for t in area["topics"]}
    assert by["Standard form"]["status"] == "secure" and by["Standard form"]["latest_score"] == 100
    assert by["Fractions"]["status"] == "needs_work" and by["Fractions"]["latest_score"] == 0
    assert by["Surds"]["status"] == "not_started"
    assert o["recommendations"][0]["topic"] == "Fractions"


# ── Failures ────────────────────────────────────────────────────────────────

def test_ai_failure_while_creating_stores_nothing_and_refunds_the_allowance(world, ai, quota, db):
    ai.fail_generate = True
    r = create(world, client_request_id="r1")
    assert r.status_code == 503 and "temporarily unavailable" in r.json()["detail"]
    assert "provider" not in r.text
    assert quota == ["reserve", "refund"]
    assert db.scalar(select(Assessment.id)) is None
    ai.fail_generate = False
    assert create(world, client_request_id="r1").status_code == 201     # the same request can simply be retried


def test_unusable_model_output_is_a_502_not_a_broken_assessment(world, ai, monkeypatch, db):
    monkeypatch.setattr(generator, "call_json", lambda p: [{"question": "x", "correct_answer": "q", "options": []}] * 5)
    assert create(world).status_code == 502 and db.scalar(select(Assessment.id)) is None


def test_no_materials_is_a_clear_422(world, ai, monkeypatch):
    monkeypatch.setattr(generator, "retrieve", lambda *a: "")
    r = create(world)
    assert r.status_code == 422 and "study materials" in r.json()["detail"]


def test_marking_failure_keeps_answers_and_a_retry_succeeds(world, ai):
    a = create(world, question_types=["short_answer"], question_count=5).json()
    answer_all(world, a, lambda q: "good")
    ai.fail_mark = True
    r = world.client.post(f"/api/assessments/{a['id']}/submit")
    assert r.status_code == 503 and "answers are saved" in r.json()["detail"]
    mid = world.client.get(f"/api/assessments/{a['id']}").json()
    assert mid["status"] == "in_progress" and mid["answered"] == 5 and mid["score"] is None
    ai.fail_mark = False
    assert world.client.post(f"/api/assessments/{a['id']}/submit").json()["score"] == 100.0


# ── Access ──────────────────────────────────────────────────────────────────

def test_another_student_gets_a_404_on_everything(world, ai):
    a = create(world).json()
    q = a["questions"][0]["id"]
    Who.user_id = world.foundation.id
    c = world.client
    assert c.get(f"/api/assessments/{a['id']}").status_code == 404
    assert c.post(f"/api/assessments/{a['id']}/start").status_code == 404
    assert c.put(f"/api/assessments/{a['id']}/answers/{q}", json={"answer": "b"}).status_code == 404
    assert c.post(f"/api/assessments/{a['id']}/submit").status_code == 404
    assert c.delete(f"/api/assessments/{a['id']}").status_code == 404
    assert c.get(f"/api/assessments?module_id={world.module.id}").json() == {"assessments": []}
    Who.user_id = world.higher.id
    assert c.get(f"/api/assessments/{a['id']}").status_code == 200       # untouched for the owner


def test_a_student_not_enrolled_cannot_use_the_module(world, ai, db):
    stranger = User(id=uuid.uuid4(), email="s@x.dev", password_hash="x", full_name="S", role="student", profile={"gcse": {}})
    db.add(stranger); db.commit()
    Who.user_id = stranger.id
    assert create(world).status_code in (403, 404)


def test_everything_is_closed_when_the_gcse_flag_is_off(world, ai, monkeypatch):
    a = create(world).json()
    monkeypatch.setattr(gcse, "get_settings", lambda: SimpleNamespace(gcse_enabled=False, gcse_internal_email_list=[]))
    c = world.client
    assert c.get(f"/api/assessments?module_id={world.module.id}").status_code == 404
    assert create(world).status_code == 404
    assert c.get(f"/api/assessments/{a['id']}").status_code == 404
    assert c.post(f"/api/assessments/{a['id']}/submit").status_code == 404


def test_delete_removes_the_assessment_and_its_questions(world, ai, db):
    a = create(world).json()
    assert world.client.delete(f"/api/assessments/{a['id']}").status_code == 204
    assert world.client.get(f"/api/assessments/{a['id']}").status_code == 404
    assert db.scalar(select(AssessmentQuestion.id)) is None


def test_existing_quiz_tables_are_untouched_by_the_new_tables():
    new = {"assessments", "assessment_questions"}
    assert new <= set(Base.metadata.tables) and {"quiz_attempts", "quiz_questions"} <= set(Base.metadata.tables)
