"""Assessment rules that do not touch HTTP: topic scope, serialisation (what a student may see when), and result building."""
from __future__ import annotations

from app.gcse_progress import in_tier, topic_status

SCOPES = ("single", "combined", "all")
COUNTS = (5, 10, 15, 20, 25, 30)
LIMITS = (None, 10, 15, 20, 30, 45, 60)
RECOMMEND_BELOW = 80


def resolve_topics(meta: dict, tier: str | None, scope: str, topic_ids: list[str]) -> list[dict]:
    """The topics an assessment covers, from the module's real curriculum and the student's tier. Raises ValueError when invalid."""
    visible = [t for t in sorted(meta.get("topics", []), key=lambda t: t.get("order", 0)) if in_tier(t, tier)]
    by_id = {t["id"]: t for t in visible}
    if scope == "all":
        chosen = visible
    else:
        ids = list(dict.fromkeys(topic_ids))
        if any(i not in by_id for i in ids):
            raise ValueError("One of the chosen topics is not available to you")
        chosen = [by_id[i] for i in ids]
        if scope == "single" and len(chosen) != 1:
            raise ValueError("Choose exactly one topic")
        if scope == "combined" and len(chosen) < 2:
            raise ValueError("Choose at least two topics")
    if not chosen:
        raise ValueError("This module has no topics to assess")
    return [{"id": t["id"], "title": t["title"]} for t in chosen]


def default_title(scope: str, topics: list[dict], subject: str) -> str:
    if scope == "all":
        return f"{subject}: all topics"
    if scope == "single":
        return f"{topics[0]['title']} assessment"
    head = ", ".join(t["title"] for t in topics[:2])
    return f"{head}{' and more' if len(topics) > 2 else ''} assessment"[:255]


def question_view(q, completed: bool) -> dict:
    """What the student sees. Answers, marking guidance, and explanations only appear once the assessment is completed."""
    data = {"id": str(q.id), "position": q.position, "qtype": q.qtype, "topic": q.topic_title, "question": q.question,
            "options": q.options, "max_marks": q.max_marks, "answer": q.answer}
    if completed:
        data.update(correct_answer=q.correct_answer, mark_scheme=q.mark_scheme, explanation=q.explanation,
                    worked_solution=q.worked_solution, marks_awarded=q.marks_awarded, verdict=q.verdict,
                    feedback=q.feedback, marking_method=q.marking_method)
    return data


def summary_view(a, now) -> dict:
    questions = list(a.questions)
    answered = sum(1 for q in questions if (q.answer or "").strip())
    return {
        "id": str(a.id), "module_id": str(a.module_id), "title": a.title, "scope": a.scope, "topics": a.topics, "tier": a.tier,
        "question_types": a.question_types, "question_count": a.question_count, "time_limit_minutes": a.time_limit_minutes,
        "status": a.status, "scheduled_for": a.scheduled_for.isoformat() if a.scheduled_for else None,
        "created_at": a.created_at.isoformat() if a.created_at else None, "started_at": a.started_at.isoformat() if a.started_at else None,
        "deadline_at": a.deadline_at.isoformat() if a.deadline_at else None, "submitted_at": a.submitted_at.isoformat() if a.submitted_at else None,
        "answered": answered, "score": a.score, "marks_awarded": a.marks_awarded, "marks_available": a.marks_available,
        "marking_method": "AI-assisted practice marking" if any(q.qtype != "mcq" for q in questions) else "Automatic",
        "server_now": now.isoformat(),
    }


def detail_view(a, now) -> dict:
    done = a.status == "completed"
    out = summary_view(a, now)
    out["questions"] = [question_view(q, done) for q in a.questions]
    if done:
        out["result"] = a.result
    return out


def build_result(questions: list, tier_topics: list[dict]) -> dict:
    """Counts, per-topic performance and recommended topics, from marked questions. Practice feedback only: no grade."""
    by_topic: dict[str, dict] = {}
    for q in questions:
        t = by_topic.setdefault(q.topic_id or "", {"topic_id": q.topic_id, "topic": q.topic_title, "marks": 0.0, "available": 0})
        t["marks"] += q.marks_awarded or 0
        t["available"] += q.max_marks
    topics = []
    for t in by_topic.values():
        pct = round(100 * t["marks"] / t["available"], 1) if t["available"] else 0.0
        topics.append({**t, "percent": pct, "status": topic_status(pct)})
    weak = sorted((t for t in topics if t["percent"] < RECOMMEND_BELOW), key=lambda t: t["percent"])
    verdicts = [q.verdict for q in questions]
    return {
        "correct": verdicts.count("correct"), "partial": verdicts.count("partial"), "incorrect": verdicts.count("incorrect"),
        "topics": topics, "recommended": [{"topic_id": t["topic_id"], "topic": t["topic"], "percent": t["percent"]} for t in weak],
        "note": "AI-marked practice feedback. It is not a GCSE grade and does not predict one.",
    }
