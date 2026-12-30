"""
Topic selection, model-output validation, course content updates and saved scope on the platform API.

Real routes, database, splitting, ingestion and retrieval filters. The search engine is the in-memory index from
test_course_isolation, and the model is scripted, so tests can see exactly which lectures reached the prompt.
"""
import json
import re
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import func, select, update

from app.agents import ai_features, llm_usage, rag_pipeline
from app.agents.ai_features import valid_questions
from app.api.v1 import platform
from app.db.models import (
    Document, DocumentChunk, FlashcardDeck, GenerationStatus, ModuleDocument, PlatformGeneration, PlatformSummary, QuizAttempt,
    StudyRecordScope, UsageCounter, UsageEvent, UsagePolicy,
)
from app.ingestion import ingestor
from app.retrieval import retriever as retrieval
from tests.test_course_isolation import Index
from tests.test_v1_documents import (  # noqa: F401 — pytest fixtures / DB skip
    api_key, auth, client, db, fakes, pytestmark, session_token, sync_engine, upload,
)
from tests.test_v1_usage_policy import _fixed_pass_expiry, _pinned_chat_model, pass_token  # noqa: F401

LONG = " ".join(f"Worked example {i} explains a further case in full detail." for i in range(120))


def lecture(title, word, extra=""):
    return {"title": title, "description": f"This lecture teaches {word} with examples. {extra}".strip()}


COURSE = {"title": "Physics", "description": "An introduction", "sections": [
    {"title": "Mechanics", "lectures": [lecture("Motion", "MOTIONWORD"), lecture("Velocity", "VELOCITYWORD", LONG),
                                        {"title": "Lab visit"}]},
    {"title": "Dynamics", "lectures": [lecture("Forces", "FORCESWORD"), lecture("Practice", "PRACTICEONE")]},
    {"title": "Revision", "lectures": [lecture("Practice", "PRACTICETWO")]},
]}
WORDS = {"MOTIONWORD", "VELOCITYWORD", "FORCESWORD", "PRACTICEONE", "PRACTICETWO"}


def question(i=0, **kw):
    return {"question": f"Question {i}?", "options": [{"id": c, "text": f"{c} {i}"} for c in "wxyz"], "correct_answer": "x",
            "explanation": "Because.", **kw}


class Model:
    def __init__(self):
        self.prompts, self.reply = [], None

    def complete(self, prompt):
        self.prompts.append(prompt)
        if self.reply is not None:
            text = self.reply if isinstance(self.reply, str) else json.dumps(self.reply)
        else:
            n = int((re.search(r"exactly (\d+)", prompt) or [0, 0])[1])
            text = (json.dumps([question(i) for i in range(n)]) if "creating a quiz" in prompt else
                    json.dumps([{"front": f"F{i}", "back": "B"} for i in range(n)]) if "creating flashcards" in prompt else "Answer")
        out = type("Reply", (str,), {})(text)
        out.raw = {"usage": {"prompt_tokens": 1000, "completion_tokens": 100}, "model": "gpt-4.1-mini"}
        return out


@pytest.fixture
def ai(monkeypatch, client, fakes):
    index, model = Index(), Model()
    state = SimpleNamespace(index=index, model=model, embeds=0, fail=False, delete_fails=False)

    class Embed:
        def get_text_embedding(self, text):
            return [0.0]

        def get_text_embedding_batch(self, texts, **kw):
            state.embeds += 1
            if state.fail:
                raise RuntimeError("embedding service unavailable")
            return [[0.0] for _ in texts]

    def upsert(_, docs):
        index.docs = [d for d in index.docs if d["id"] not in {x["id"] for x in docs}] + [{**d, "score": 0.9} for d in docs]

    def drop(_, document_id):
        if state.delete_fails:
            raise RuntimeError("search service unavailable")
        index.docs = [d for d in index.docs if d["document_id"] != document_id]

    monkeypatch.setattr(ingestor, "get_embed_model", Embed)
    monkeypatch.setattr(ingestor, "get_typesense_client", lambda: None)
    monkeypatch.setattr(ingestor, "upsert_chunks", upsert)
    monkeypatch.setattr(platform, "get_ingestor", ingestor.DocumentIngestor)
    monkeypatch.setattr(platform, "delete_document_chunks", drop)
    monkeypatch.setattr(platform, "verify_course_chunks", lambda *a: None)
    monkeypatch.setattr(retrieval, "hybrid_search", index.search)
    monkeypatch.setattr(retrieval, "get_typesense_client", lambda: None)
    for module in (ai_features, rag_pipeline):
        monkeypatch.setattr(module, "get_embed_model", Embed)
        monkeypatch.setattr(module, "get_llm", lambda **kw: model)
    monkeypatch.setattr("app.agents.llm_factory.get_embed_model", Embed)
    monkeypatch.setattr("app.agents.llm_factory.get_llm", lambda **kw: model)
    monkeypatch.setattr(rag_pipeline, "_pipeline", None)
    return state


def token(client, key, course="c1", user="stu"):
    return session_token(client, key, course, user, "student")


def ingest(client, tok, course=COURSE):
    r = client.post("/api/v1/courses/ingest", headers=auth(tok), json=course)
    assert r.status_code == 202, r.text
    return r.json()


def status(client, tok):
    return client.get("/api/v1/courses/status", headers=auth(tok)).json()


TOOLS = {"chat": ("chat", {"message": "Explain this"}), "quiz": ("quiz/generate", {"question_count": 5}),
         "flashcards": ("flashcards/generate", {"max_cards": 5}), "summary": ("summarise", {})}
all_tools = pytest.mark.parametrize("tool", list(TOOLS))


def ask(client, tok, tool, key=None, **extra):
    path, body = TOOLS[tool]
    return client.post(f"/api/v1/{path}", headers={**auth(tok), **({"Idempotency-Key": key} if key else {})}, json={**body, **extra})


def refs(*names):
    return [{"section": n.split("/")[0], **({"lecture": n.split("/")[1]} if "/" in n else {})} for n in names]


def words(prompt):
    return {w for w in WORDS if w in prompt}


# ── Topics ─────────────────────────────────────────────────────────────────

@all_tools
@pytest.mark.parametrize("chosen,expected", [
    (["Mechanics/Velocity"], {"VELOCITYWORD"}),
    (["Mechanics/Motion", "Dynamics/Forces"], {"MOTIONWORD", "FORCESWORD"}),
    (["Dynamics"], {"FORCESWORD", "PRACTICEONE"}),
    (["Revision/Practice"], {"PRACTICETWO"}),                 # same lecture title in two chapters
])
def test_only_selected_topics_reach_the_model(client, api_key, ai, tool, chosen, expected):
    tok = token(client, api_key)
    ingest(client, tok)
    r = ask(client, tok, tool, topics=refs(*chosen), topic=" | ".join(chosen))
    assert r.status_code == 200, r.text
    assert words(ai.model.prompts[-1]) == expected
    assert platform.OVERVIEW not in ai.model.prompts[-1]


@pytest.mark.parametrize("tool", ["quiz", "flashcards", "summary"])
def test_nothing_selected_searches_the_whole_course(client, api_key, ai, tool):
    tok = token(client, api_key)
    ingest(client, tok, {**COURSE, "sections": [{**s, "lectures": [
        {**l, "description": (l.get("description") or "").replace(LONG, "")} for l in s["lectures"]]} for s in COURSE["sections"]]})
    assert ask(client, tok, tool).status_code == 200
    assert words(ai.model.prompts[-1]) == WORDS


def test_every_one_of_many_topics_is_represented(client, api_key, ai):
    lectures = [lecture(f"L{i}", f"UNIQUE{i}X", LONG) for i in range(20)]
    tok = token(client, api_key)
    ingest(client, tok, {"title": "Big", "sections": [{"title": "S", "lectures": lectures}]})
    assert ask(client, tok, "quiz", topics=[{"section": "S", "lecture": f"L{i}"} for i in range(20)]).status_code == 200
    assert all(f"UNIQUE{i}X" in ai.model.prompts[-1] for i in range(20))


@all_tools
def test_topics_never_reach_another_course(client, api_key, ai, tool):
    other = json.loads(json.dumps(COURSE).replace("VELOCITYWORD", "FOREIGNWORD"))
    mine, theirs = token(client, api_key), token(client, api_key, course="c2")
    ingest(client, mine)
    ingest(client, theirs, other)
    ai.index.ignore_filter = True     # even if the search engine returned everything
    r = ask(client, mine, tool, topics=refs("Mechanics/Velocity"))
    assert r.status_code == 200 and words(ai.model.prompts[-1]) == {"VELOCITYWORD"}
    assert "FOREIGNWORD" not in ai.model.prompts[-1] + r.text


@all_tools
def test_topic_without_material_is_refused_before_anything_is_used(client, db, api_key, ai, tool):
    tok = pass_token(client, api_key, course_id="c1")
    ingest(client, tok)
    for chosen, text, names in [(refs("Mechanics/Lab visit"), "No study material yet", ["Lab visit"]),
                                (refs("Mechanics/Velocity", "Mechanics/Lab visit"), "No study material yet", ["Lab visit"]),
                                (refs("Mechanics/Renamed"), "Refresh the page", ["Renamed"])]:
        r = ask(client, tok, tool, key=str(uuid.uuid4()), topics=chosen)
        assert r.status_code == 422 and r.json()["detail"]["code"] == "topic_unavailable"
        assert text in r.json()["detail"]["message"] and r.json()["detail"]["topics"] == names
    assert ai.model.prompts == []
    assert not db.scalars(select(UsageEvent)).all() and not db.scalars(select(PlatformGeneration)).all()
    assert status(client, tok)["unavailable_topics"] == [{"section": "Mechanics", "lecture": "Lab visit"}]


def test_text_only_clients_get_the_lecture_they_name(client, api_key, ai):
    tok = token(client, api_key)
    ingest(client, tok)
    assert ask(client, tok, "summary", topic="Velocity").status_code == 200
    assert words(ai.model.prompts[-1]) == {"VELOCITYWORD"}
    assert ask(client, tok, "summary", topic="speeding up").status_code == 200      # a search phrase, as before
    assert len(words(ai.model.prompts[-1])) > 1


def test_chunks_follow_lecture_boundaries_and_are_labelled(client, db, api_key, ai):
    ingest(client, token(client, api_key))
    chunks = db.scalars(select(DocumentChunk).order_by(DocumentChunk.chunk_index)).all()
    assert all(len(words(c.content)) <= 1 for c in chunks[1:]) and chunks[0].content.startswith(platform.OVERVIEW)
    velocity = [c for c in chunks if (c.chunk_metadata or {}).get("lecture_title") == "Velocity"]
    assert len(velocity) > 1 and all(c.content.startswith("Mechanics › Velocity\n") for c in velocity)
    assert {d["section_title"] for d in ai.index.docs if d["lecture_title"] == "Velocity"} == {"Mechanics"}


# ── Course content updates ─────────────────────────────────────────────────

EDITED = json.loads(json.dumps(COURSE).replace("FORCESWORD", "EDITEDWORD"))


def forces(client, tok, ai):
    r = ask(client, tok, "summary", topics=refs("Dynamics/Forces"))
    assert r.status_code == 200, r.text
    return ai.model.prompts[-1]


def test_edited_lecture_is_reindexed_for_everyone(client, db, api_key, ai):
    a, b = token(client, api_key), token(client, api_key, user="stu2")
    assert ingest(client, a)["status"] == "indexing" and ingest(client, b)["status"] == "ready"
    assert ai.embeds == 1
    assert ingest(client, a, EDITED)["update"] == "indexing"
    for tok in (a, b):
        assert "EDITEDWORD" in forces(client, tok, ai) and "FORCESWORD" not in ai.model.prompts[-1]
        assert status(client, tok)["update"] is None
    assert ai.embeds == 2 and len({d["document_id"] for d in ai.index.docs}) == 1


def test_update_in_progress_serves_only_the_published_version(client, db, api_key, ai, monkeypatch):
    tok = token(client, api_key)
    ingest(client, tok)
    real = platform.index_course_content

    async def crash_after_search_write(*args):
        monkeypatch.setattr(platform, "verify_course_chunks", lambda *a: (_ for _ in ()).throw(RuntimeError("lost")))
        await real(*args)
    monkeypatch.setattr(platform, "index_course_content", crash_after_search_write)
    ingest(client, tok, EDITED)
    assert len({d["document_id"] for d in ai.index.docs}) == 2          # both versions are in the search engine
    assert status(client, tok)["status"] == "ready" and status(client, tok)["update"] == "indexing"
    newcomer = token(client, api_key, user="new")
    assert ingest(client, newcomer, EDITED)["status"] == "ready"
    for t in (tok, newcomer):
        assert "FORCESWORD" in forces(client, t, ai) and "EDITEDWORD" not in ai.model.prompts[-1]
    ask(client, tok, "quiz")
    assert "EDITEDWORD" not in ai.model.prompts[-1]


def test_failed_update_keeps_the_previous_version_and_recovers(client, db, api_key, ai):
    tok = token(client, api_key)
    ingest(client, tok)
    ai.fail = True
    ingest(client, tok, EDITED)
    s = status(client, tok)
    assert (s["status"], s["update"], s["error"]) == ("ready", "failed", None)
    assert "FORCESWORD" in forces(client, tok, ai)
    embeds = ai.embeds
    assert ingest(client, tok, EDITED)["update"] == "failed" and ai.embeds == embeds    # not retried on every page view
    ai.fail = False
    module = db.scalars(select(platform.Module)).one()
    platform._set_claim(module, {**platform._claim(module), "failed_at": 0})
    db.commit()
    ingest(client, tok, EDITED)
    assert "EDITEDWORD" in forces(client, tok, ai) and status(client, tok)["update"] is None


def test_failed_update_that_is_undone_is_forgotten(client, api_key, ai):
    tok = token(client, api_key)
    ingest(client, tok)
    ai.fail = True
    ingest(client, tok, EDITED)
    assert ingest(client, tok)["update"] is None and status(client, tok)["update"] is None


def test_cleanup_failure_after_publishing_is_harmless(client, api_key, ai):
    tok = token(client, api_key)
    ingest(client, tok)
    ai.delete_fails = True
    ingest(client, tok, EDITED)
    assert status(client, tok)["status"] == "ready" and "EDITEDWORD" in forces(client, tok, ai)
    ask(client, tok, "quiz")
    assert "FORCESWORD" not in ai.model.prompts[-1]


def test_first_failure_says_what_to_do(client, api_key, ai):
    tok = token(client, api_key)
    ai.fail = True
    ingest(client, tok)
    s = status(client, tok)
    assert s["status"] == "failed" and s["error_code"] == "index_failed" and "Try again" in s["error"]
    assert ask(client, tok, "quiz").status_code == 409
    ai.fail = False
    ingest(client, tok)
    assert status(client, tok)["status"] == "ready"


NOTHING = [{"title": "S", "lectures": []}, {"title": "S", "lectures": [{"title": "Velocity"}]},
           {"title": "S", "lectures": [{"title": "Velocity and speed", "description": "Velocity and speed"}]},
           {"title": "S", "lectures": [{"title": "V", "description": "<p>https://example.org/video</p>"}]}]


@pytest.mark.parametrize("section", NOTHING)
def test_course_without_study_text_is_not_ready(client, api_key, ai, section):
    tok = token(client, api_key)
    r = ingest(client, tok, {"title": "Physics", "description": "A long and appealing course description.", "sections": [section]})
    assert r["status"] == "failed" and r["error_code"] == "no_content" and ai.embeds == 0
    s = status(client, tok)
    assert s["status"] == "failed" and s["error_code"] == "no_content" and "Add descriptions" in s["error"]
    assert all(ask(client, tok, tool).status_code == 400 for tool in TOOLS)
    assert ingest(client, tok)["status"] == "indexing" and status(client, tok)["status"] == "ready"    # text was added


def test_uploaded_materials_make_a_titles_only_course_usable(client, api_key, ai):
    assert upload(client, api_key, filename="notes.txt", content=b"FORCESWORD is explained in these uploaded notes.").status_code == 202
    tok = token(client, api_key)
    assert ingest(client, tok, {"title": "P", "sections": [NOTHING[1]]})["status"] == "ready"
    assert ask(client, tok, "quiz").status_code == 200 and "FORCESWORD" in ai.model.prompts[-1]


def test_removed_lesson_text_stops_being_served(client, api_key, ai):
    tok = token(client, api_key)
    ingest(client, tok)
    assert ingest(client, tok, {"title": "Physics"})["status"] == "ready"        # no outline sent: nothing is thrown away
    assert ingest(client, tok, {"title": "Physics", "sections": [NOTHING[1]]})["status"] == "failed"
    assert ask(client, tok, "quiz").status_code == 400 and ai.index.docs == []


def test_one_short_lecture_is_enough(client, api_key, ai):
    tok = token(client, api_key)
    ingest(client, tok, {"title": "P", "sections": [{"title": "S", "lectures": [{"title": "L", "description": "Force equals mass times acceleration."}]}]})
    assert status(client, tok)["status"] == "ready"
    assert ask(client, tok, "quiz", topics=refs("S/L")).status_code == 200


def test_index_from_before_lecture_splitting_keeps_working_and_upgrades(client, db, api_key, ai):
    tok = token(client, api_key)
    ingest(client, tok)
    doc = db.scalars(select(Document)).one()
    doc.doc_metadata = {**{k: v for k, v in doc.doc_metadata.items() if k != "topics"},
                        "content_hash": platform.content_hash("old format")}
    db.commit()
    assert ask(client, tok, "quiz").status_code == 200
    assert ask(client, tok, "quiz", topics=refs("Mechanics/Velocity")).status_code == 422     # not silently unscoped
    ingest(client, tok)
    assert ask(client, tok, "quiz", topics=refs("Mechanics/Velocity")).status_code == 200


# ── Model output ───────────────────────────────────────────────────────────

BAD_QUESTIONS = {
    "unknown key": question(1, correct_answer="q"), "word that starts like a key": question(1, correct_answer="xylophone"),
    "no key": question(1, correct_answer=""), "null key": question(1, correct_answer=None),
    "no options": question(1, options=[]), "missing options": question(1, options=None),
    "too few options": question(1, options=["One", "Two"], correct_answer="a"),
    "blank option": question(1, options=["One", "", "Three", "Four"], correct_answer="a"),
    "repeated option": question(1, options=["One", "One", "Three", "Four"], correct_answer="a"),
    "repeated option id": question(1, options=[{"id": "x", "text": t} for t in "abc"]),
    "empty question": question(1, question="  "), "only punctuation": question(1, question="?"),
    "not text": question(1, question={"a": 1}), "options not a list": question(1, options={"a": "One"}),
    "duplicate": question(0, question="  question 0 "), "not an object": "Question?", "a list": [], "null": None,
}


@pytest.mark.parametrize("bad", list(BAD_QUESTIONS))
def test_bad_question_is_dropped_never_guessed(bad):
    kept = valid_questions([question(0), BAD_QUESTIONS[bad], question(2)], "mcq", 10)
    assert [q["question"] for q in kept] == ["Question 0?", "Question 2?"] and [q["position"] for q in kept] == [0, 1]
    assert all(q["correct_answer"] == "x" for q in kept)


@pytest.mark.parametrize("answer,expected", [("B", "b"), ("b)", "b"), ("B. Two", "b"), ("Option b", "b"), ("(b)", "b"), ("Two", "b"), ("two.", "b")])
def test_answer_formats_models_really_use_are_understood(answer, expected):
    [q] = valid_questions([{"question": "Q?", "options": ["One", "Two", "Three", "Four"], "correct_answer": answer}], "mcq", 1)
    assert q["correct_answer"] == expected


def test_other_question_types():
    assert valid_questions([{"question": "Q?", "correct_answer": True}, {"question": "R?", "correct_answer": "True"},
                            {"question": "S?", "correct_answer": "Maybe"}], "true_false", 5)[0]["correct_answer"] == "a"
    assert [q["question"] for q in valid_questions([{"question": "Q?", "correct_answer": "42"}, {"question": "R?"}], "short_answer", 5)] == ["Q?"]
    assert valid_questions({"items": []}, "mcq", 5) == [] and len(valid_questions([question(i) for i in range(9)], "mcq", 5)) == 5


@pytest.mark.parametrize("tool,count_field", [("quiz", "question_count"), ("flashcards", "max_cards")])
@pytest.mark.parametrize("n", [5, 10, 20])
def test_partial_reply_is_saved_with_its_real_count(client, db, api_key, ai, tool, count_field, n):
    tok = token(client, api_key)
    ingest(client, tok)
    good = [question(i) if tool == "quiz" else {"front": f"F{i}", "back": "B"} for i in range(3)]
    ai.model.reply = good + [good[0], {}, "x"]
    r = ask(client, tok, tool, **{count_field: n}).json()
    assert r["count"] == 3 and len(r.get("questions") or r["cards"]) == 3
    assert r["scope"]["requested_count"] == n and r["scope"]["generated_count"] == 3
    ai.model.reply = None
    assert ask(client, tok, tool, **{count_field: n}).json()["count"] == n


def test_reply_cut_off_mid_way_keeps_the_complete_items(client, api_key, ai):
    tok = token(client, api_key)
    ingest(client, tok)
    ai.model.reply = json.dumps([question(i) for i in range(20)])[:1500]
    r = ask(client, tok, "quiz", question_count=20)
    assert r.status_code == 200 and 0 < r.json()["count"] < 20


@pytest.mark.parametrize("tool", ["quiz", "flashcards", "summary"])
@pytest.mark.parametrize("reply", ["[]", "Sorry, I cannot do that.", '["one", "two"]', '{"items": []}', "   "])
def test_unusable_reply_saves_nothing_and_can_be_retried(client, db, api_key, ai, tool, reply):
    if tool == "summary" and reply.strip():
        pytest.skip("any text is a summary")
    tok = pass_token(client, api_key, course_id="c1")
    ingest(client, tok)
    ai.model.reply = reply
    first = str(uuid.uuid4())
    r = ask(client, tok, tool, key=first)
    assert r.status_code == 422 and r.headers["X-Generation-State"] == "rejected" and "nothing was saved" in r.json()["detail"]
    assert not any(db.scalars(select(m)).all() for m in (QuizAttempt, FlashcardDeck, PlatformSummary, StudyRecordScope))
    # The attempt went back to the student; what the model cost stays on the pass budget
    assert db.scalar(select(func.coalesce(func.sum(UsageCounter.used), 0))) == 0
    assert db.scalars(select(UsagePolicy)).one().spent_micro_usd > 0
    assert client.get(f"/api/v1/generations/{tool}", headers=auth(tok)).json()[0]["state"] == "rejected"
    # The old operation can never run again; the same request under a new one can
    replay = ask(client, tok, tool, key=first)
    assert replay.status_code == 409 and replay.json()["detail"]["state"] == "failed" and len(ai.model.prompts) == 1
    ai.model.reply = None
    db.rollback()
    assert ask(client, tok, tool, key=str(uuid.uuid4())).status_code == 200
    assert db.scalar(select(func.sum(UsageCounter.used))) == 1


def test_a_crash_after_the_model_call_still_blocks_repeats(client, api_key, ai, monkeypatch):
    tok = pass_token(client, api_key, course_id="c1")
    ingest(client, tok)

    def crash(**kw):
        raise RuntimeError("unknown outcome")
    with monkeypatch.context() as patch:
        patch.setattr(ai_features, "generate_quiz", crash)
        with pytest.raises(RuntimeError):
            ask(client, tok, "quiz", key=str(uuid.uuid4()))
    assert ask(client, tok, "quiz", key=str(uuid.uuid4())).json()["detail"]["state"] == "uncertain"


# ── Saved scope ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("tool,listing,one", [("quiz", "quiz/history/list", "quiz"), ("flashcards", "flashcards", "flashcards")])
def test_saved_records_keep_what_they_were_made_for(client, db, api_key, ai, tool, listing, one):
    tok = token(client, api_key)
    ingest(client, tok)
    chosen = refs("Mechanics/Motion", "Dynamics/Forces")
    first = ask(client, tok, tool, topic="Mechanics: Motion | Dynamics: Forces", topics=chosen).json()
    whole = ask(client, tok, tool).json()
    again = token(client, api_key)                       # signed in again
    ingest(client, again, EDITED)                        # and the course has moved on
    rows = {r["id"]: r["scope"] for r in client.get(f"/api/v1/{listing}", headers=auth(again)).json()}
    detail = client.get(f"/api/v1/{one}/{first['id']}", headers=auth(again)).json()["scope"]
    assert rows[first["id"]] == detail and detail["topic"] == "Mechanics: Motion | Dynamics: Forces"
    assert detail["topics"] == chosen and detail["course_id"] == "c1" and detail["created_at"]
    assert (detail["requested_count"], detail["generated_count"]) == (5, 5)
    assert rows[whole["id"]]["topic"] is None and rows[whole["id"]]["topics"] == []
    for other in (token(client, api_key, user="other"), token(client, api_key, course="c2")):
        assert client.get(f"/api/v1/{one}/{first['id']}", headers=auth(other)).status_code == 404
    db.execute(StudyRecordScope.__table__.delete())
    db.commit()
    assert client.get(f"/api/v1/{one}/{first['id']}", headers=auth(again)).json()["scope"] is None   # older record: unknown


def test_graded_quiz_and_deleted_deck(client, db, api_key, ai):
    tok = token(client, api_key)
    ingest(client, tok)
    quiz = ask(client, tok, "quiz", topic="Velocity", topics=refs("Mechanics/Velocity")).json()
    r = client.post(f"/api/v1/quiz/{quiz['id']}/submit", headers=auth(tok),
                    json={"answers": [{"question_id": q["id"], "answer": q["options"][0]["id"]} for q in quiz["questions"]]})
    assert r.status_code == 200 and r.json()["scope"]["topic"] == "Velocity"
    deck = ask(client, tok, "flashcards").json()
    assert client.delete(f"/api/v1/flashcards/{deck['id']}", headers=auth(tok)).status_code == 204
    assert [s.kind for s in db.scalars(select(StudyRecordScope))] == ["quiz"]
