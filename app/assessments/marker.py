"""
Marking. Multiple choice is marked exactly. Short-answer and exam-style answers are marked by the AI against the stored expected
answer and marking points, with partial marks. This is practice feedback: no GCSE grade, no grade boundary.
"""
from __future__ import annotations

import asyncio
from typing import Any

from app.agents import ai_features
from app.agents.formatting import with_json_rules


def call_json(prompt: str) -> Any:
    return ai_features._call_llm_json(prompt)


def verdict_for(awarded: float, maximum: int) -> str:
    if awarded >= maximum:
        return "correct"
    return "partial" if awarded > 0 else "incorrect"


def mark_mcq(q) -> tuple[float, str]:
    right = (q.answer or "").strip().lower() == (q.correct_answer or "").strip().lower()
    correct_text = next((o["text"] for o in (q.options or []) if o["id"] == q.correct_answer), q.correct_answer)
    return (float(q.max_marks) if right else 0.0), ("Correct." if right else f"The correct answer was {q.correct_answer}) {correct_text}.")


PROMPT = """\
You are marking GCSE practice answers fairly and strictly against the marking guidance. Award whole marks only, from 0 up to each
question's maximum, and award partial marks where some marking points are met. Accept correct alternative wording and methods, and
follow through correct working from an earlier slip. Do not award marks for points that are not in the answer. Give one or two
sentences of feedback to the student that say what earned marks and what was missing. This is practice feedback only: do not give a
GCSE grade.

{items}

Return ONLY a JSON array with one object per question, in order: [{{"marks": 0, "feedback": "..."}}]
"""


def mark_written(questions: list) -> list[tuple[float, str]]:
    """Blocking. One call for all written answers; raises if the model's output cannot be used."""
    items = []
    for n, q in enumerate(questions, 1):
        scheme = "; ".join(f'{p["point"]} ({p["marks"]})' for p in (q.mark_scheme or []))
        items.append(
            f"Question {n} (max {q.max_marks} marks, {q.qtype}): {q.question}\nExpected answer: {q.correct_answer}\n"
            f"Marking points: {scheme}\nStudent answer: {q.answer}"
        )
    raw = call_json(with_json_rules(PROMPT.format(items="\n\n".join(items))))
    if not isinstance(raw, list) or len(raw) != len(questions):
        raise ValueError("The marker returned the wrong number of results")
    out = []
    for q, r in zip(questions, raw):
        marks = max(0, min(int(round(float(r.get("marks", 0)))), q.max_marks))
        out.append((float(marks), str(r.get("feedback", "")).strip() or "Marked against the marking points."))
    return out


async def mark_written_async(questions: list) -> list[tuple[float, str]]:
    return await asyncio.to_thread(mark_written, questions)
