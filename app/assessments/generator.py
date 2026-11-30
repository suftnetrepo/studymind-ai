"""
Generate original GCSE-style practice questions from a module's approved materials.

Questions are written fresh from the module's own content (the reviewed topic notes). They are practice questions, not past
papers, and nothing here claims to reproduce any exam board's papers. `retrieve` and `call_json` are module-level seams so tests
can run without a model.
"""
from __future__ import annotations

import asyncio
from typing import Any

from app.agents import ai_features
from app.agents.formatting import with_json_rules

QTYPES = ("mcq", "short_answer", "exam_style")
MARKS = {"mcq": 1, "short_answer": 2, "exam_style": 4}
BATCH = 5
MAX_BATCHES = 6


def retrieve(query: str, module_id: str, student_id: str) -> str:
    context, _ = ai_features._retrieve_context(query=query, module_id=module_id, student_id=student_id, top_k=12)
    return context


def call_json(prompt: str) -> Any:
    return ai_features._call_llm_json(prompt)


def build_plan(topics: list[dict], types: list[str], count: int) -> list[dict]:
    """Spread `count` questions over the chosen topics and types, round-robin, so every topic and type is used as evenly as possible."""
    return [{"qtype": types[i % len(types)], "topic": topics[i % len(topics)]} for i in range(count)]


PROMPT = """\
You are writing GCSE-style practice questions for a student. Use ONLY the study content below. Write original questions.
Do not copy or imitate any named exam board's past papers.

Write exactly {n} questions, in this order, each with the stated type and topic:
{spec}

Question types:
- mcq: 1 mark. Four options with ids a, b, c, d; exactly one correct. "correct_answer" is the option id.
- short_answer: 2 marks. "correct_answer" is the expected answer. "mark_scheme" lists the marking points, each worth part of the 2 marks.
- exam_style: 4 marks. A structured question needing working or a developed answer. "correct_answer" is the full expected answer.
  "mark_scheme" lists explicit marking points that sum to 4 marks.

For every question also give a short "explanation" of why the answer is right, and for calculations or reasoning questions a
"worked_solution" for calculations and reasoning questions, written as numbered steps in exactly this format, one blank line between steps:

**Step 1: <short title>**
<one sentence saying what this step does>
$$<the formula or working for this step, if there is one>$$

**Step 2: <short title>**
...

Example worked_solution for a different question, "What is the mean of 4, 9 and 14?":
**Step 1: Use the formula for the mean**
The mean is the total divided by how many values there are.
$$\\text{{mean}} = \\frac{{\\text{{total}}}}{{\\text{{number of values}}}}$$

**Step 2: Substitute the values**
The total is $4 + 9 + 14 = 27$ and there are 3 values.
$$\\text{{mean}} = \\frac{{27}}{{3}}$$

**Step 3: Calculate**
$$\\text{{mean}} = \\frac{{27}}{{3}} = 9$$

Use as many steps as the question needs (two to four is typical). A one-step answer is a single "**Step 1: Calculate**". Every step has a title
in the form "**Step N: title**", and the last step ends at the same value as "correct_answer". Inside the JSON string, new lines are written as \\n.

Maths formatting (applies to every field: question, options, answer, marking points, explanation, worked solution):
- Write every symbolic mathematical expression, equation or formula in LaTeX, using $...$ for inline maths and $$...$$ for display maths.
  Write $\\frac{{a}}{{b}}$, never a bare \\frac{{a}}{{b}}. This includes maths inside a sentence or a marking point: put each symbol, fraction
  or calculation that uses a backslash command (\\frac, \\times, \\sqrt, \\div) inside its own $...$, even in the middle of a line of words. Plain arithmetic such as "25 - 12 = 13" may stay as ordinary text.
- Write chemical equations and formulae with \\ce{{...}} inside $...$, for example $\\ce{{2H2 + O2 -> 2H2O}}$.
- Check your LaTeX before you output it. Every \\frac must have exactly two brace groups, {{numerator}}{{denominator}}; every \\sqrt exactly one;
  every {{ has a matching }}; and there must be no stray extra {{...}} groups, for example never \\frac{{200 + 880}}{{1080}}{{100}}.
- Check the arithmetic: the worked solution must end at the same value as "correct_answer" and agree with the marking points.
Every question must be answerable from the content and have an unambiguous answer.

Return ONLY a JSON array of {n} objects:
[{{"question": "...", "options": [{{"id": "a", "text": "..."}}], "correct_answer": "...", "mark_scheme": [{{"point": "Divides: $\\\\frac{{24}}{{8}}$", "marks": 1}}], "explanation": "...", "worked_solution": "**Step 1: Divide**\\nShare 24 equally between 8.\\n$$\\\\frac{{24}}{{8}} = 3$$"}}]
(In JSON a LaTeX backslash is written as two backslashes, as in the example above. Even a single \\times or \\frac in a sentence is wrapped in $...$.)
("options" only for mcq; "mark_scheme" only for short_answer and exam_style.)

Study content:
{context}
"""


def _validate(raw: Any, items: list[dict]) -> list[dict]:
    if not isinstance(raw, list) or len(raw) < len(items):
        raise ValueError("The model returned the wrong number of questions")
    out = []
    for item, q in zip(items, raw):
        qtype, marks = item["qtype"], MARKS[item["qtype"]]
        text = str(q.get("question", "")).strip()
        answer = str(q.get("correct_answer", "")).strip()
        if not text or not answer:
            raise ValueError("A generated question was incomplete")
        options, scheme = None, None
        if qtype == "mcq":
            options = [{"id": str(o.get("id", "")).strip().lower(), "text": str(o.get("text", "")).strip()} for o in (q.get("options") or [])]
            ids = [o["id"] for o in options]
            answer = answer.lower()
            if len(options) != 4 or sorted(ids) != ["a", "b", "c", "d"] or answer not in ids or not all(o["text"] for o in options):
                raise ValueError("A generated multiple-choice question was invalid")
        else:
            scheme = []
            for p in q.get("mark_scheme") or []:
                point = str(p.get("point", "")).strip()
                if point:
                    scheme.append({"point": point, "marks": max(1, int(p.get("marks") or 1))})
            if not scheme:
                raise ValueError("A generated question had no marking guidance")
            total = sum(p["marks"] for p in scheme)
            if total != marks:   # normalise the scheme to the question's marks without inventing points
                if total > marks:
                    kept, run = [], 0
                    for p in scheme:
                        if run + p["marks"] <= marks:
                            kept.append(p); run += p["marks"]
                    scheme = kept or [{"point": scheme[0]["point"], "marks": marks}]
                if sum(p["marks"] for p in scheme) < marks:
                    scheme[-1] = {**scheme[-1], "marks": scheme[-1]["marks"] + marks - sum(p["marks"] for p in scheme)}
        out.append({
            "qtype": qtype, "topic_id": item["topic"]["id"], "topic_title": item["topic"]["title"], "question": text, "options": options,
            "max_marks": marks, "correct_answer": answer, "mark_scheme": scheme,
            "explanation": str(q.get("explanation", "")).strip() or None, "worked_solution": str(q.get("worked_solution", "")).strip() or None,
        })
    return out


def generate_questions(module_id: str, student_id: str, plan: list[dict]) -> list[dict]:
    """Blocking. Raises ValueError when the module has no material or the model's output is unusable."""
    batches = [plan[i:i + BATCH] for i in range(0, len(plan), BATCH)]
    if len(batches) > MAX_BATCHES:
        raise ValueError("Too many questions requested")
    questions: list[dict] = []
    for batch in batches:
        topics = sorted({i["topic"]["title"] for i in batch})
        context = retrieve(", ".join(topics), module_id, student_id)
        if not context:
            raise ValueError("No content found to write questions from. The module needs its study materials first.")
        spec = "\n".join(f'{n}. type={i["qtype"]}, topic="{i["topic"]["title"]}"' for n, i in enumerate(batch, 1))
        prompt = with_json_rules(PROMPT.format(n=len(batch), spec=spec, context=context[:12000]))
        questions.extend(_validate(call_json(prompt), batch))
    return questions


async def generate_questions_async(module_id: str, student_id: str, plan: list[dict]) -> list[dict]:
    return await asyncio.to_thread(generate_questions, module_id, student_id, plan)
