"""
Security: AI features may only ever use material from the course the caller was authorised for.

Runs the real routes, scope resolution, retriever and prompt building against a Postgres test database. The search engine is an
in-memory index that evaluates the real filter string, and the model echoes its context, so a leak shows up in the prompt, the
response and the saved record. No Typesense or OpenAI is needed.
"""
import json
import re
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import select, text

from app.agents import ai_features, rag_pipeline
from app.api import chat as chat_api
from app.api import features as features_api
from app.api.main import app
from app.assessments import generator
from app.auth.dependencies import require_auth
from app.db.models import (
    ChatMessage, ChatSession, Enrolment, Flashcard, Module, PlatformDocument, PlatformSummary, QuizQuestion, Summary, User, Week,
)
from app.retrieval import retriever as retrieval
from app.retrieval.retriever import CourseScopeError, ScopedHybridRetriever, SearchScope
from tests.test_v1_documents import (  # noqa: F401 — pytest fixtures / DB skip
    api_key, auth, client, db, fakes, pytestmark, session_token, sync_engine, upload,
)

OWN, FOREIGN, PRIVATE = "NEUTRON", "QUASAR", "PULSAR"   # words that appear only in one source each

# Prefixes a caller could put in front of a question or topic. {code} / {module}: the other course's code and module id.
ATTACKS = {
    "course code":       "/{code} ",
    "lower case":        "/{code_lower} ",
    "code and week":     "/{code}/week3 ",
    "empty code":        "/ ",
    "only slashes":      "// ",
    "empty code + week": "//week3 ",
    "filter injection":  "/x||module_id:={module} ",
    "wildcard":          "/* ",
    "full-width slash":  "／{code} ",
    "leading space":     " /{code} ",
}


def matches(doc: dict, filter_by: str | None) -> bool:
    """Evaluate the subset of Typesense filter syntax the app builds."""
    if not filter_by:
        return True

    def clause(m):
        value, wanted = str(doc.get(m[1])).lower(), m[2].lower()
        if ".." in wanted:
            low, high = wanted.strip("[]").split("..")
            return str(int(low) <= int(value) <= int(high))
        return str(value in wanted.strip("[]").split(","))

    expr = re.sub(r"(\w+):=?(\[[^\]]*\]|[^\s()&|]+)", clause, filter_by)
    expr = expr.replace("&&", " and ").replace("||", " or ")
    assert re.fullmatch(r"(True|False|and|or|[()\s])*", expr), f"unsupported filter: {filter_by}"
    return eval(expr)  # noqa: S307 — booleans and operators only, checked above


class Index:
    def __init__(self):
        self.docs, self.filters, self.ignore_filter = [], [], False

    def add(self, content, module_id, course_code="", **kw):
        self.docs.append({
            "id": f"d{len(self.docs)}__0", "document_id": f"d{len(self.docs)}", "chunk_index": 0, "content": content, "filename": "notes.txt",
            "module_id": str(module_id), "course_code": (course_code or "NONE").upper(), "week_id": "none", "week_number": 0,
            "visibility": "class", "owner_id": "none", "is_latest": True, "is_current_semester": True, "score": 0.9, **kw,
        })

    def search(self, client, query, embedding, top_k=6, filter_by=None):
        self.filters.append(filter_by)
        return [d for d in self.docs if self.ignore_filter or matches(d, filter_by)][:top_k]


class Model:
    """Returns the context it was given, so anything retrieved reaches the response and the saved record."""
    def __init__(self):
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        seen = " ".join(w for w in (OWN, FOREIGN, PRIVATE) if w in prompt) or "nothing"
        if "creating a quiz" in prompt:
            return json.dumps([{"question": seen, "options": [{"id": c, "text": c + seen} for c in "abcd"],
                                "correct_answer": "a", "explanation": seen}])
        if "creating flashcards" in prompt:
            return json.dumps([{"front": seen, "back": seen}])
        return seen

    def stream_complete(self, prompt):
        return iter([SimpleNamespace(delta=self.complete(prompt))])


@pytest.fixture
def ai(monkeypatch):
    index, model = Index(), Model()
    embed = SimpleNamespace(get_text_embedding=lambda text: [0.0])
    monkeypatch.setattr(retrieval, "hybrid_search", index.search)
    monkeypatch.setattr(retrieval, "get_typesense_client", lambda: None)
    for module in (ai_features, rag_pipeline):
        monkeypatch.setattr(module, "get_embed_model", lambda: embed)
        monkeypatch.setattr(module, "get_llm", lambda **kw: model)
    monkeypatch.setattr(rag_pipeline, "_pipeline", None)
    return SimpleNamespace(index=index, model=model, embed=embed)


def assert_no_leak(ai, db, response, *words):
    """Nothing from an unauthorised source in the prompt, the response or anything saved."""
    db.expire_all()
    saved = [m.content + json.dumps(m.sources or []) for m in db.scalars(select(ChatMessage))]
    saved += [s.content for model in (PlatformSummary, Summary) for s in db.scalars(select(model))]
    saved += [q.question + json.dumps(q.options) for q in db.scalars(select(QuizQuestion))]
    saved += [c.front + c.back for c in db.scalars(select(Flashcard))]
    for word in words or (FOREIGN,):
        assert not any(word in p for p in ai.model.prompts), "unauthorised content reached the model prompt"
        assert word not in response.text, "unauthorised content reached the response"
        assert not any(word in s for s in saved), "unauthorised content was saved"


def attack_text(name, code, module):
    return ATTACKS[name].format(code=code, code_lower=code.lower(), module=module) + "Velocity"


# ── Platform API (Learnify): two courses with identically named topics ─────

V1 = {
    "tutor":      ("/api/v1/chat", "message"),
    "quiz":       ("/api/v1/quiz/generate", "topic"),
    "flashcards": ("/api/v1/flashcards/generate", "topic"),
    "summary":    ("/api/v1/summarise", "topic"),
}
all_tools = pytest.mark.parametrize("tool", list(V1))


@pytest.fixture
def courses(client, db, api_key, fakes, ai):
    out = SimpleNamespace(key=api_key)
    for name, word in (("alpha1-course", OWN), ("beta22-course", FOREIGN)):
        assert upload(client, api_key, course_id=name).status_code == 202
        pdoc = db.scalars(select(PlatformDocument).where(PlatformDocument.platform_course_id == name)).one()
        module = db.get(Module, pdoc.module_id)
        for week in (0, 3):
            ai.index.add(f"Velocity notes week {week}: {word}{week}", module.id, module.course_code, week_number=week,
                         document_id=str(pdoc.document_id))
        setattr(out, name[:5].strip("12"), module)
    out.token = session_token(client, api_key, "alpha1-course", "student", "student")
    return out


def call(client, token, tool, value, **extra):
    path, field = V1[tool]
    return client.post(path, headers=auth(token), json={field: value, **extra})


@all_tools
def test_authorised_course_is_used(client, db, courses, ai, tool):
    r = call(client, courses.token, tool, "Velocity")
    assert r.status_code == 200, r.text
    assert OWN in r.text and OWN in ai.model.prompts[-1]
    assert_no_leak(ai, db, r)


@all_tools
@pytest.mark.parametrize("attack", list(ATTACKS))
def test_text_cannot_select_another_course(client, db, courses, ai, tool, attack):
    r = call(client, courses.token, tool, attack_text(attack, courses.beta.course_code, courses.beta.id))
    assert r.status_code in (200, 422), r.text      # answered from the own course, or refused for lack of material
    assert_no_leak(ai, db, r)
    assert all(f"module_id:={courses.alpha.id}" in f for f in ai.index.filters)


@all_tools
def test_api_key_requests_are_held_to_the_stated_course(client, db, courses, ai, tool):
    r = call(client, courses.key, tool, f"/{courses.beta.course_code} Velocity", course_id="alpha1-course", user_id="student")
    assert r.status_code in (200, 422)
    assert_no_leak(ai, db, r)


@all_tools
@pytest.mark.parametrize("extra", [{"course_id": "beta22-course"}, {"user_id": "someone-else"}])
def test_conflicting_identifiers_are_refused(client, courses, ai, tool, extra):
    assert call(client, courses.token, tool, "Velocity", **extra).status_code == 401
    assert ai.model.prompts == [] and ai.index.filters == []


@all_tools
def test_missing_or_invalid_course_context_is_refused(client, courses, ai, tool):
    assert call(client, courses.key, tool, "Velocity").status_code == 422
    assert call(client, courses.key, tool, "Velocity", course_id="unknown", user_id="student").status_code == 400
    assert call(client, "st_" + "0" * 64, tool, "Velocity").status_code == 401
    assert ai.model.prompts == [] and ai.index.filters == []


@all_tools
def test_own_course_shortcut_still_works_and_narrows_by_week(client, db, courses, ai, tool):
    r = call(client, courses.token, tool, f"/{courses.alpha.course_code.lower()}/week3 Velocity")
    assert r.status_code == 200, r.text
    assert OWN + "3" in ai.model.prompts[-1] and OWN + "0" not in ai.model.prompts[-1]
    assert_no_leak(ai, db, r)


@all_tools
def test_results_from_another_course_are_dropped_if_the_search_filter_fails(client, db, courses, ai, tool):
    ai.index.ignore_filter = True
    r = call(client, courses.token, tool, "Velocity")
    assert r.status_code == 200 and OWN in r.text
    assert_no_leak(ai, db, r)


# ── StudyMind Web / mobile: a learner enrolled in one class module ─────────

WEB = {
    "chat":       ("/api/chat", "message", {}),
    "stream":     ("/api/chat/stream", "message", {}),
    "quiz":       ("/api/quiz/generate", "topic", {}),
    "flashcards": ("/api/flashcards/generate", "topic", {}),
    "summary":    ("/api/summarise", "topic", {"scope": "module"}),
}
all_routes = pytest.mark.parametrize("route", list(WEB))


@pytest.fixture
def web(client, db, ai, monkeypatch):
    async def quiet(*a, **kw):
        pass
    for module in (chat_api, features_api):
        monkeypatch.setattr(module, "log_activity", quiet)

    def user(email):
        u = User(id=uuid.uuid4(), email=email, full_name=email, role="self_learner", password_hash="!", is_active=True)
        db.add(u)
        return u
    owner, learner, classmate = (user(f"{n}@test.dev") for n in ("owner", "learner", "classmate"))
    db.flush()
    mine, second, other = (
        Module(id=uuid.uuid4(), title=code, course_code=code, owner_id=owner.id, access_type="class", status="active")
        for code in ("CSC109", "CSC110", "PHY200"))
    db.add_all([mine, second, other])
    db.flush()
    week = Week(id=uuid.uuid4(), module_id=mine.id, week_number=3, title="Week 3")
    db.add_all([week, *(Enrolment(id=uuid.uuid4(), student_id=learner.id, module_id=m.id, status="active") for m in (mine, second))])
    db.commit()
    ai.index.add(f"Velocity: {OWN}0", mine.id, "CSC109")
    ai.index.add(f"Velocity: {OWN}3", mine.id, "CSC109", week_number=3, week_id=str(week.id))
    ai.index.add(f"Velocity: {FOREIGN}", other.id, "PHY200")
    ai.index.add(f"Velocity: {PRIVATE}", mine.id, "CSC109", visibility="personal", owner_id=str(classmate.id))
    app.dependency_overrides[require_auth] = lambda: learner
    return SimpleNamespace(learner=learner, mine=mine, second=second, other=other, week=week)


def ask(client, route, value, module_id=None, **extra):
    path, field, fixed = WEB[route]
    return client.post(path, json={field: value, **fixed, **({"module_id": str(module_id)} if module_id else {}), **extra})


@all_routes
def test_web_authorised_module_is_used(client, db, web, ai, route):
    r = ask(client, route, "Velocity", web.mine.id)
    assert r.status_code in (200, 201), r.text
    assert OWN in ai.model.prompts[-1]
    assert_no_leak(ai, db, r, FOREIGN, PRIVATE)


@all_routes
@pytest.mark.parametrize("attack", list(ATTACKS))
def test_web_text_cannot_select_another_module(client, db, web, ai, route, attack):
    r = ask(client, route, attack_text(attack, "PHY200", web.other.id), web.mine.id)
    assert r.status_code in (200, 201, 422), r.text
    assert_no_leak(ai, db, r, FOREIGN, PRIVATE)


@all_routes
def test_web_foreign_or_missing_module_is_refused(client, web, ai, route):
    assert ask(client, route, "Velocity", web.other.id).status_code == 403
    assert ask(client, route, "Velocity").status_code == 422
    assert ai.model.prompts == [] and ai.index.filters == []


@all_routes
def test_web_own_shortcut_narrows_by_week(client, web, ai, route):
    assert ask(client, route, "/csc109/week3 Velocity", web.mine.id).status_code in (200, 201)
    assert OWN + "3" in ai.model.prompts[-1] and OWN + "0" not in ai.model.prompts[-1]


@pytest.mark.parametrize("route", ["chat", "stream"])
def test_web_shortcut_keeps_the_chosen_source_mode(client, db, web, ai, route):
    """'My notes only' must stay that way: the shortcut used to replace the whole scope with class material."""
    r = ask(client, route, "/CSC109 Velocity", web.mine.id, scope_mode="personal_only")
    assert r.status_code == 200
    assert_no_leak(ai, db, r, OWN, FOREIGN, PRIVATE)


@pytest.mark.parametrize("route", ["quiz", "flashcards", "summary"])
def test_web_week_only_requests_still_work(client, db, web, ai, route):
    r = ask(client, route, "Velocity", week_id=str(web.week.id))
    assert r.status_code == 201 or r.status_code == 200, r.text
    assert OWN + "3" in ai.model.prompts[-1] and OWN + "0" not in ai.model.prompts[-1]
    r = ask(client, route, "/PHY200 Velocity", week_id=str(web.week.id))
    assert r.status_code == 422
    assert_no_leak(ai, db, r, FOREIGN, PRIVATE)


@pytest.mark.parametrize("route", ["chat", "stream"])
def test_web_session_from_another_module_is_refused(client, db, web, ai, route):
    session = ChatSession(id=uuid.uuid4(), user_id=web.learner.id, module_id=web.second.id, title="Other course")
    db.add(session)
    db.flush()
    db.add(ChatMessage(session_id=session.id, role="assistant", content=FOREIGN))
    db.commit()
    assert ask(client, route, "Velocity", web.mine.id, session_id=str(session.id)).status_code == 404
    assert ai.model.prompts == []
    assert db.scalar(text("select count(*) from chat_messages")) == 1
    assert ask(client, route, "Velocity", web.second.id, session_id=str(session.id)).status_code == 200


def test_assessment_generator_cannot_leave_its_module(web, ai):
    for attack in ATTACKS:
        context = generator.retrieve(attack_text(attack, "PHY200", web.other.id), str(web.mine.id), str(web.learner.id))
        assert FOREIGN not in context and PRIVATE not in context


# ── Retrieval boundary ─────────────────────────────────────────────────────

def test_search_without_a_course_is_refused(ai):
    ai.index.add(FOREIGN, "m2", "PHY200")
    for scope in (None, SearchScope(), SearchScope(student_id="s"), SearchScope(course_code="PHY200"), SearchScope(module_id="")):
        with pytest.raises(CourseScopeError):
            ScopedHybridRetriever(ai.embed, scope).retrieve("Velocity")
    assert ai.index.filters == []


def test_every_result_is_checked_against_the_scope(ai):
    ai.index.ignore_filter = True
    ai.index.add("own", "m1")
    ai.index.add("own note", "m1", visibility="personal", owner_id="s1")
    ai.index.add("other note", "m1", visibility="personal", owner_id="s2")
    ai.index.add("other module", "m2")
    ai.index.docs.append({"id": "x", "content": "unlabelled", "score": 1.0})

    def found(**kw):
        return [n.node.text for n in ScopedHybridRetriever(ai.embed, SearchScope(module_id="m1", **kw)).retrieve("q")]
    assert found(student_id="s1") == ["own", "own note"]
    assert found() == ["own"]
    assert found(student_id="s1", include_personal=False) == ["own"]
    assert found(student_id="s1", personal_only=True, include_class=False) == ["own note"]
    assert found(personal_only=True, include_class=False) == []


def test_a_shortcut_only_narrows():
    scope = SearchScope(student_id="s", module_id="m1", week_id="w1", semester_id="sem", personal_only=True, chunk_ranges=[("d", 0, 2)])
    narrowed = scope.narrowed_by("/csc109/week3")
    before, after = scope.build_filter().split(" && "), narrowed.build_filter().split(" && ")
    assert set(before) < set(after)
    assert set(after) - set(before) == {"course_code:=CSC109", "week_number:=3"}
    assert scope.narrowed_by("/not a code") is None and scope.narrowed_by("/a||b") is None
