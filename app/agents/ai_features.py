"""
AI Features — Sprint 5.
Quiz generation, flashcard generation, and lecture summarisation.
All use GPT-4o with structured JSON output via the RAG retriever for context.
"""
from __future__ import annotations

import json
import random
import re
import uuid
from functools import lru_cache
from types import SimpleNamespace
from typing import Any

from llama_index.core.schema import QueryBundle

from app.agents.formatting import with_json_rules, with_markdown_rules
from app.agents import llm_usage
from app.agents.llm_factory import get_embed_model, get_llm
from app.config import get_settings
from app.logging_config import get_logger
from app.retrieval.retriever import SearchScope, ScopedHybridRetriever
from app.retrieval.typesense_client import get_typesense_client

log = get_logger(__name__)


class NoMaterialError(ValueError):
    """Nothing to generate from. Raised before the model is called."""


class UnusableReplyError(ValueError):
    """The model replied, but nothing in the reply was good enough to save."""

    def __init__(self, message: str = "The AI reply could not be used, so nothing was saved. Please try again."):
        super().__init__(message)


# ── Context retrieval helper ───────────────────────────────────────────────

def _retrieve_context(
    query: str,
    module_id: str | None   = None,
    week_id: str | None     = None,
    document_id: str | None = None,
    student_id: str         = "",
    top_k: int              = 20,
    chunk_ranges: list[tuple[str, int, int]] | None = None,
    char_budget: int        = 12000,
    document_ids: list[str] | None = None,
) -> tuple[str, int]:
    """
    Retrieve relevant chunks for a module/week/document.
    Returns (context_text, chunk_count).
    For summarisation we use a high top_k to get comprehensive coverage.
    """
    embed_model = get_embed_model()
    if chunk_ranges and len(chunk_ranges) > 1:   # one query, searched once per range: embed it once
        embed_model = SimpleNamespace(get_text_embedding=lru_cache(maxsize=2)(embed_model.get_text_embedding))

    def _search(ranges: list[tuple[str, int, int]], k: int):
        scope = SearchScope(
            student_id=student_id,
            module_id=module_id,
            week_id=week_id,
            current_semester_only=False,  # features should work across semesters
            latest_only=True,
            include_class=True,
            include_personal=True,
            chunk_ranges=ranges,
            document_ids=document_ids,
        )
        retriever = ScopedHybridRetriever(
            embed_model=embed_model,
            scope=scope,
            top_k=k,
            score_threshold=0.0,  # for features, include all content not just top hits
        )
        return retriever.retrieve(QueryBundle(query_str=query))

    def _format(nodes) -> list[str]:
        parts = []
        for nws in nodes:
            meta = nws.node.metadata
            parts.append(f"[{meta.get('filename', 'doc')}, chunk {meta.get('chunk_index', 0)}]\n{nws.node.text}")
        return parts

    if not chunk_ranges:
        nodes_with_score = _search([], top_k)
        return "\n\n".join(_format(nodes_with_score)), len(nodes_with_score)

    # Chosen chapters/sections: search each one on its own so every one is represented, and share the text budget between them.
    per_k      = max(2, top_k // len(chunk_ranges))
    per_chars  = max(300, char_budget // len(chunk_ranges))   # callers cut at the budget, so a larger share would drop the last ones
    blocks, total = [], 0
    for rng in chunk_ranges:
        nodes = _search([rng], per_k)
        total += len(nodes)
        if nodes:
            blocks.append("\n\n".join(_format(nodes))[:per_chars])
    return "\n\n".join(blocks), total


def _with_topic_focus(prompt: str, topic: str | None) -> str:
    """
    Scope a generation prompt to one topic (e.g. a course section or lecture title).
    Retrieval alone can't do this — small courses return all their chunks for any query —
    so the model is told explicitly to stay on topic.
    """
    if not topic or not topic.strip():
        return prompt
    return (
        f'TOPIC FOCUS: Use ONLY the parts of the content below that are about "{topic.strip()}" '
        "(for example the section or lecture with that title and its material). Ignore content "
        "on other topics. If there is little material on this topic, produce fewer items rather "
        "than drifting off-topic.\n\n"
        + prompt
    )


# Difficulty guidance per feature. "normal" leaves the prompt unchanged.
_COMPLEXITY_GUIDANCE: dict[str, dict[str, str]] = {
    "quiz": {
        "simple": "DIFFICULTY: SIMPLE — straightforward recall questions in plain, everyday language. "
                  "Avoid jargon; keep options short; wrong options should be clearly wrong.",
        "expert": "DIFFICULTY: EXPERT — challenging questions that test deeper understanding: application, "
                  "comparison, edge cases and why things work. Use precise technical terminology and "
                  "make the wrong options plausible.",
    },
    "flashcards": {
        "simple": "LEVEL: SIMPLE — explain each back side in plain, everyday language for a beginner, "
                  "one or two short sentences, with an everyday analogy where it helps. Avoid jargon.",
        "expert": "LEVEL: EXPERT — make each back side precise and technical: exact definitions, nuances, "
                  "edge cases and a short example (e.g. code) where relevant.",
    },
    "summary": {
        "simple": "LEVEL: SIMPLE — write for a beginner: plain language, short sentences, everyday "
                  "analogies, and explain any technical term the first time it appears.",
        "expert": "LEVEL: EXPERT — write for an advanced student: technical depth, precise terminology, "
                  "nuances, trade-offs and edge cases.",
    },
}


def _with_complexity(prompt: str, feature: str, complexity: str | None) -> str:
    guidance = _COMPLEXITY_GUIDANCE.get(feature, {}).get(complexity or "normal")
    return f"{guidance}\n\n{prompt}" if guidance else prompt


def _call_llm_json(prompt: str) -> Any:
    """
    Call GPT-4o and parse the JSON response.
    Strips markdown code fences if present.
    """
    llm      = get_llm(single_attempt=True) if llm_usage.single_attempt.get() else get_llm()
    response = llm.complete(prompt)
    llm_usage.report(response)   # no-op unless a usage policy is enforcing
    raw      = str(response).strip()

    # Strip markdown code fences
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        return json.loads(raw)
    except json.JSONDecodeError as e:
        # Most often a long reply cut off at the token limit: keep the complete items, each is validated on its own.
        items = _complete_items(raw)
        log.error("llm_json_parse_error", error=str(e), recovered=len(items))
        if not items:
            raise UnusableReplyError() from e
        return items


def _complete_items(raw: str) -> list:
    """The leading complete objects of a truncated JSON array."""
    items, decoder, pos = [], json.JSONDecoder(), raw.find("[") + 1
    while pos:
        pos += len(raw[pos:]) - len(raw[pos:].lstrip(" \t\r\n,"))
        try:
            item, pos = decoder.raw_decode(raw, pos)
        except json.JSONDecodeError:
            break
        items.append(item)
    return items


def _same(text: str) -> str:
    """Comparison key: ignores case, spacing and closing punctuation."""
    return " ".join(text.casefold().split()).rstrip(" .?!:;")


def _text(value: Any) -> str:
    return str(value).strip() if isinstance(value, (str, int, float)) and not isinstance(value, bool) else ""


# ═══════════════════════════════════════════════════════════════════════════
# Quiz Generator
# ═══════════════════════════════════════════════════════════════════════════

QUIZ_PROMPT = """\
You are an expert educator creating a quiz to test student understanding.

Using ONLY the content provided below, generate exactly {count} {q_type} questions.

Rules:
- Base every question strictly on the provided content — no outside knowledge.
- Each question must have a clear, unambiguous correct answer.
- Explanations must cite which part of the content the answer comes from.
- For MCQ: provide exactly 4 options labelled a, b, c, d.
- For true_false: options are only ["True", "False"].
- For short_answer: no options needed.

Return ONLY a valid JSON array (no markdown, no preamble):
[
  {{
    "question": "...",
    "options": [{{"id": "a", "text": "..."}}, ...],
    "correct_answer": "a",
    "explanation": "...",
    "source_chunk": "brief quote from content that supports the answer"
  }},
  ...
]

Content:
{context}
"""


def generate_quiz(
    module_id: str | None   = None,
    week_id: str | None     = None,
    document_id: str | None = None,
    student_id: str         = "",
    question_count: int     = 10,
    question_type: str      = "mcq",
    title: str              = "Quiz",
    topic: str | None       = None,
    complexity: str         = "normal",
    chunk_ranges: list[tuple[str, int, int]] | None = None,
    document_ids: list[str] | None = None,
) -> list[dict]:
    """
    QUIZ-01/02/03: Generate quiz questions from module/week/document content.
    Returns list of question dicts ready to be stored as QuizQuestion rows.
    """
    query = topic if topic else f"key concepts, definitions, important facts for {question_type} questions"
    context, chunk_count = _retrieve_context(
        query=query,
        module_id=module_id,
        week_id=week_id,
        document_id=document_id,
        student_id=student_id,
        top_k=min(question_count * 3, 30),
        chunk_ranges=chunk_ranges,
        document_ids=document_ids,
    )

    if not context:
        raise NoMaterialError("No content found to generate quiz from. Upload materials first.")

    q_type_label = {
        "mcq":          "multiple-choice (MCQ)",
        "short_answer": "short answer",
        "true_false":   "true/false",
    }.get(question_type, "multiple-choice")

    prompt = _with_topic_focus(QUIZ_PROMPT.format(
        count=question_count,
        q_type=q_type_label,
        context=context[:12000],  # stay within context window
    ), topic)
    prompt = _with_complexity(prompt, "quiz", complexity)
    prompt = with_json_rules(prompt)

    questions_raw = _call_llm_json(prompt)

    questions = valid_questions(questions_raw, question_type, question_count)
    if not questions:
        raise UnusableReplyError()

    if question_type == "mcq":
        balance_option_positions(questions)

    log.info(
        "quiz_generated",
        question_count=len(questions),
        requested=question_count,
        question_type=question_type,
        chunks_used=chunk_count,
    )
    return questions


# Options whose meaning depends on their position or on other options must not be reordered.
_ORDER_DEPENDENT = re.compile(
    r"\b(all|none|both|neither|either|any)\s+of\s+(the\s+)?(above|below|these|those|them|options?|choices?|answers?)\b"
    r"|\b(a|b|c|d)\s+(and|or|&)\s+(a|b|c|d)\b|\babove\b|\bbelow\b|\bprevious\s+(option|answer|choice)",
    re.IGNORECASE,
)
_LETTER_REF = re.compile(r"\b(option|answer|choice)(\s+)\(?([a-d])\)?(?![a-z])", re.IGNORECASE)


def balance_option_positions(questions: list[dict], rng: random.Random | None = None) -> None:
    """
    Models strongly favour putting the correct MCQ answer at b (or c). Spread the correct answer evenly across
    positions without changing any question's content or which option is correct.

    In place. For each question with 3+ options and no order-dependent option ("all of the above", "both a and b"…):
    the correct option is moved to a target position taken from a shuffled, evenly-cycled pool, the distractors are
    shuffled, ids are reassigned a, b, c… in the new order, correct_answer follows the correct option, and any
    "option b"-style references in the explanation are renumbered. Questions that cannot be safely reordered are
    left exactly as generated.
    """
    rng = rng or random.SystemRandom()
    eligible = []
    for q in questions:
        opts = q.get("options")
        if not isinstance(opts, list) or len(opts) < 3 or len(opts) > 8:
            continue
        if not all(isinstance(o, dict) and "id" in o and "text" in o for o in opts):
            continue
        if any(_ORDER_DEPENDENT.search(o["text"]) for o in opts):
            continue
        correct = [i for i, o in enumerate(opts) if o["id"] == q.get("correct_answer")]
        if len(correct) != 1:
            continue
        eligible.append((q, correct[0]))
    if not eligible:
        return

    width = max(len(q["options"]) for q, _ in eligible)
    pool: list[int] = []
    while len(pool) < len(eligible):
        cycle = list(range(width))
        rng.shuffle(cycle)
        pool.extend(cycle)

    ids = "abcdefgh"
    for (q, ci), slot in zip(eligible, pool):
        opts = q["options"]
        target = slot % len(opts)
        correct_opt = opts[ci]
        others = [o for i, o in enumerate(opts) if i != ci]
        rng.shuffle(others)
        new_order = others[:target] + [correct_opt] + others[target:]
        old_to_new = {o["id"]: ids[i] for i, o in enumerate(new_order)}
        q["options"] = [{"id": ids[i], "text": o["text"]} for i, o in enumerate(new_order)]
        q["correct_answer"] = ids[target]
        q["explanation"] = _LETTER_REF.sub(
            lambda m: f"{m.group(1)}{m.group(2)}{old_to_new.get(m.group(3).lower(), m.group(3).lower())}", q.get("explanation", "")
        )


MIN_MCQ_OPTIONS = 3
_ANSWER_LABEL = re.compile(r"^(?:option\s+)?\(?([a-h])(?:[).:\s].*)?$", re.IGNORECASE | re.DOTALL)


def valid_questions(raw: Any, question_type: str, limit: int) -> list[dict]:
    """
    The usable questions in a model reply, ready to store. A question that is empty, repeated, badly structured or without
    an identifiable correct answer is dropped: a wrong answer key is worse for a student than a shorter quiz.
    """
    questions, seen = [], set()
    for q in raw if isinstance(raw, list) else []:
        if len(questions) == limit:
            break
        if not isinstance(q, dict):
            continue
        text = _text(q.get("question"))
        checked = _normalise_options(q.get("options"), _text(q.get("correct_answer")), question_type)
        if not _same(text) or _same(text) in seen or checked is None:
            continue
        seen.add(_same(text))
        questions.append({
            "position":       len(questions),
            "question":       text,
            "options":        checked[0],
            "correct_answer": checked[1],
            "explanation":    _text(q.get("explanation")),
            "source_chunk":   _text(q.get("source_chunk"))[:500],
        })
    if isinstance(raw, list) and len(questions) < min(limit, len(raw)):
        log.warning("quiz_questions_rejected", received=len(raw), kept=len(questions))
    return questions


def _normalise_options(raw_options, raw_correct: str, question_type: str):
    """
    ([{id, text}], correct_answer) with correct_answer one of those ids, whatever shape the model produced (plain strings,
    "A"/"True" answers, missing options for true/false...). None when the options or the answer key cannot be trusted.
    """
    if not raw_correct:
        return None
    if question_type == "short_answer":
        return [], raw_correct
    ids = "abcdefgh"
    if question_type == "true_false":
        options = [{"id": "a", "text": "True"}, {"id": "b", "text": "False"}]
    else:
        if not isinstance(raw_options, list) or not MIN_MCQ_OPTIONS <= len(raw_options) <= len(ids):
            return None
        options = []
        for idx, o in enumerate(raw_options):
            if isinstance(o, dict):
                options.append({"id": (_text(o.get("id")) or ids[idx]).lower(), "text": _text(o.get("text"))})
            else:
                options.append({"id": ids[idx], "text": _text(o)})
        if (not all(o["text"] for o in options) or len({o["id"] for o in options}) < len(options)
                or len({" ".join(o["text"].split()) for o in options}) < len(options)):
            return None

    valid_ids = {o["id"] for o in options}
    if raw_correct.lower() in valid_ids:
        return options, raw_correct.lower()
    by_text = [o["id"] for o in options if " ".join(o["text"].split()) == " ".join(raw_correct.split())]
    by_text = by_text or [o["id"] for o in options if _same(o["text"]) == _same(raw_correct)]
    if len(by_text) == 1:
        return options, by_text[0]
    label = _ANSWER_LABEL.match(raw_correct)
    if label and label[1].lower() in valid_ids:
        return options, label[1].lower()
    return None


def score_quiz(
    questions: list,    # QuizQuestion ORM objects
    answers: dict,      # {question_id_str: student_answer_str}
) -> tuple[float, list]:
    """
    QUIZ-05: Score a submitted quiz.
    Returns (score_percent, updated_questions_with_is_correct).
    """
    correct = 0
    results = []

    for q in questions:
        student_ans = answers.get(str(q.id), "").strip().lower()
        correct_ans = q.correct_answer.strip().lower()

        # For MCQ compare option id; for others compare full text
        is_correct = bool(student_ans) and student_ans == correct_ans

        q.student_answer = answers.get(str(q.id), "")
        q.is_correct     = is_correct
        if is_correct:
            correct += 1
        results.append(q)

    score = round((correct / len(questions)) * 100, 1) if questions else 0.0
    log.info("quiz_scored", correct=correct, total=len(questions), score=score)
    return score, results


# ═══════════════════════════════════════════════════════════════════════════
# Flashcard Generator
# ═══════════════════════════════════════════════════════════════════════════

FLASHCARD_PROMPT = """\
You are an expert educator creating flashcards to help a student memorise key concepts.

Using ONLY the content provided below, extract exactly {count} key term-definition pairs
as flashcards. Focus on: definitions, key concepts, important facts, formulas, names.

Rules:
- Base every card strictly on the provided content.
- Front (term): concise — typically 2-8 words.
- Back (definition): clear and complete — 1-3 sentences.
- source_chunk: a brief phrase from the content proving this fact is there.

Return ONLY a valid JSON array (no markdown, no preamble):
[
  {{
    "front": "term or concept",
    "back": "clear definition or explanation",
    "source_chunk": "brief quote from content"
  }},
  ...
]

Content:
{context}
"""


def generate_flashcards(
    module_id: str | None   = None,
    week_id: str | None     = None,
    document_id: str | None = None,
    student_id: str         = "",
    max_cards: int          = 20,
    topic: str | None       = None,
    complexity: str         = "normal",
    chunk_ranges: list[tuple[str, int, int]] | None = None,
    document_ids: list[str] | None = None,
) -> list[dict]:
    """
    FLASH-01/02: Generate flashcard deck from module/week/document content.
    Returns list of card dicts ready to be stored as Flashcard rows.
    """
    query = topic if topic else "key terms, definitions, important concepts and facts"
    context, chunk_count = _retrieve_context(
        query=query,
        module_id=module_id,
        week_id=week_id,
        document_id=document_id,
        student_id=student_id,
        top_k=min(max_cards * 2, 40),
        chunk_ranges=chunk_ranges,
        document_ids=document_ids,
    )

    if not context:
        raise NoMaterialError("No content found to generate flashcards from. Upload materials first.")

    prompt = _with_topic_focus(FLASHCARD_PROMPT.format(
        count=max_cards,
        context=context[:12000],
    ), topic)
    prompt = _with_complexity(prompt, "flashcards", complexity)
    prompt = with_json_rules(prompt)

    cards_raw = _call_llm_json(prompt)

    cards, seen = [], set()
    for c in cards_raw if isinstance(cards_raw, list) else []:
        if len(cards) == max_cards:
            break
        front, back = (_text(c.get("front")), _text(c.get("back"))) if isinstance(c, dict) else ("", "")
        if not front or not back or _same(front) in seen:
            continue
        seen.add(_same(front))
        cards.append({
            "position":    len(cards),
            "front":       front,
            "back":        back,
            "source_chunk": _text(c.get("source_chunk"))[:300],
            "status":      "new",
        })
    if not cards:
        raise UnusableReplyError()

    log.info(
        "flashcards_generated",
        card_count=len(cards),
        chunks_used=chunk_count,
    )
    return cards


# ═══════════════════════════════════════════════════════════════════════════
# Lecture Summariser
# ═══════════════════════════════════════════════════════════════════════════

SUMMARY_PROMPT = """\
You are an expert study assistant helping a student prepare for their exam.

Summarise the following course content clearly and concisely.

Part 1 - the summary. Use ONLY the content below. Do not add facts, definitions, warnings, comparisons or
predictions of what will be examined that are not stated in the content. Use EXACTLY these Markdown headings:

## Key Concepts
- Bullet list of the most important concepts covered

## Main Arguments / Explanations
- Bullet list of the main arguments, processes, or explanations

## Important Definitions
- Term: definition (one per bullet)

Part 2 - general study advice, kept strictly separate. End with this exact heading and at most 3 bullets:

## General study advice (not from your documents)
- Advice about HOW to study (for example spaced repetition, self-testing, explaining aloud). It must contain no subject
  facts, no claims about the content and no predictions about exam questions.

Use clear, plain language a student would understand. Be comprehensive but not padded.

Content ({scope}):
{context}
"""


def generate_summary(
    module_id: str | None   = None,
    week_id: str | None     = None,
    document_id: str | None = None,
    student_id: str         = "",
    scope: str              = "document",
    topic: str | None       = None,
    complexity: str         = "normal",
    chunk_ranges: list[tuple[str, int, int]] | None = None,
    document_ids: list[str] | None = None,
) -> tuple[str, int]:
    """
    SUM-01/02: Generate a structured Markdown summary.
    Returns (markdown_content, source_doc_count).
    """
    scope_labels = {
        "document": "single document",
        "week":     "weekly lecture materials",
        "module":   "full module",
    }
    query = topic if topic else "key concepts definitions main arguments important facts"
    context, chunk_count = _retrieve_context(
        query=query,
        module_id=module_id,
        week_id=week_id,
        document_id=document_id,
        student_id=student_id,
        top_k=40,   # high top_k — we want comprehensive coverage for summaries
        chunk_ranges=chunk_ranges,
        document_ids=document_ids,
    )

    if not context:
        raise NoMaterialError("No content found to summarise. Upload materials first.")

    prompt  = _with_topic_focus(SUMMARY_PROMPT.format(
        scope=scope_labels.get(scope, scope),
        context=context[:14000],
    ), topic)
    prompt  = _with_complexity(prompt, "summary", complexity)
    prompt = with_markdown_rules(prompt)

    llm     = get_llm(single_attempt=True) if llm_usage.single_attempt.get() else get_llm()
    result  = llm.complete(prompt)
    llm_usage.report(result)   # no-op unless a usage policy is enforcing
    summary = str(result).strip()
    if not summary:
        raise UnusableReplyError()

    log.info(
        "summary_generated",
        scope=scope,
        chunks_used=chunk_count,
        summary_length=len(summary),
    )
    return summary, chunk_count
