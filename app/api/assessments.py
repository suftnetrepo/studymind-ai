"""
GCSE student assessments: create, start, autosave answers, submit and mark, results.

Every route is closed (404) unless GCSE is open to the caller, applies only to GCSE modules, and only ever touches the caller's own
assessments (another student's id is a 404). Answers and marking guidance never leave the server before the assessment is completed.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.modules import _get_accessible_module
from app.assessments import generator, marker, service
from app.auth.dependencies import require_auth
from app.db.engine import get_db
from app.db.models import Assessment, AssessmentQuestion, Module, User
from app.gcse import GCSE_KEY, gcse_open_to, is_gcse_module
from app.logging_config import get_logger
from app.usage.studymind_guard import metered_generation

log = get_logger(__name__)
router = APIRouter(prefix="/api/assessments", tags=["assessments"])
AUTOSAVE_GRACE = timedelta(seconds=60)


class CreateRequest(BaseModel):
    module_id: uuid.UUID
    scope: Literal["single", "combined", "all"]
    topic_ids: list[str] = Field(default_factory=list, max_length=60)
    question_types: list[Literal["mcq", "short_answer", "exam_style"]] = Field(min_length=1, max_length=3)
    question_count: int = 10
    time_limit_minutes: Optional[int] = None
    mode: Literal["now", "later", "scheduled"] = "now"
    scheduled_for: Optional[datetime] = None
    client_request_id: Optional[str] = Field(default=None, max_length=64)


class AnswerRequest(BaseModel):
    answer: str = Field(default="", max_length=8000)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _require_open(user: User) -> None:
    if not gcse_open_to(user):
        raise HTTPException(status_code=404, detail="Not found")


async def _load(db: AsyncSession, assessment_id: uuid.UUID, user: User, lock: bool = False) -> Assessment:
    _require_open(user)
    query = select(Assessment).where(Assessment.id == assessment_id, Assessment.user_id == user.id).options(selectinload(Assessment.questions))
    if lock:
        query = query.with_for_update(of=Assessment)
    a = (await db.execute(query)).scalar_one_or_none()
    if a is None:
        raise HTTPException(status_code=404, detail="Assessment not found")
    return a


def _expired(a: Assessment, now: datetime, grace: timedelta = timedelta(0)) -> bool:
    return bool(a.deadline_at and now > a.deadline_at + grace)


@router.get("")
async def list_assessments(module_id: uuid.UUID, db: AsyncSession = Depends(get_db), current_user: User = Depends(require_auth)):
    _require_open(current_user)
    module = await _get_accessible_module(module_id, current_user, db)
    if not is_gcse_module(module):
        raise HTTPException(status_code=404, detail="Not found")
    rows = (await db.execute(
        select(Assessment).where(Assessment.user_id == current_user.id, Assessment.module_id == module_id)
        .options(selectinload(Assessment.questions)).order_by(Assessment.created_at.desc())
    )).scalars().all()
    now = _now()
    return {"assessments": [service.summary_view(a, now) for a in rows]}


@router.post("", status_code=201)
async def create_assessment(req: CreateRequest, db: AsyncSession = Depends(get_db), current_user: User = Depends(require_auth)):
    _require_open(current_user)
    module: Module = await _get_accessible_module(req.module_id, current_user, db)
    if not is_gcse_module(module):
        raise HTTPException(status_code=404, detail="Not found")
    if req.question_count not in service.COUNTS:
        raise HTTPException(status_code=422, detail="Choose 5, 10, 15, 20, 25 or 30 questions")
    if req.time_limit_minutes not in service.LIMITS:
        raise HTTPException(status_code=422, detail="Choose a listed time limit, or none")
    types = list(dict.fromkeys(req.question_types))
    if len(types) > req.question_count:
        raise HTTPException(status_code=422, detail="Choose fewer question types than questions")
    now = _now()
    if req.mode == "scheduled" and (req.scheduled_for is None or req.scheduled_for <= now):
        raise HTTPException(status_code=422, detail="Pick a time in the future")

    if req.client_request_id:   # a double-clicked or retried create returns the first assessment
        existing = (await db.execute(
            select(Assessment).where(Assessment.user_id == current_user.id, Assessment.client_request_id == req.client_request_id)
            .options(selectinload(Assessment.questions))
        )).scalar_one_or_none()
        if existing:
            return service.detail_view(existing, now)

    meta = module.module_metadata[GCSE_KEY]
    tier = (current_user.learning_profile or {}).get("tier")
    try:
        topics = service.resolve_topics(meta, tier, req.scope, req.topic_ids)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    plan = generator.build_plan(topics, types, req.question_count)

    async with metered_generation(current_user.id, "quiz"):
        try:
            questions = await generator.generate_questions_async(str(module.id), str(current_user.id), plan)
        except ValueError as e:
            if str(e).startswith("No content"):
                raise HTTPException(status_code=422, detail=str(e))
            log.warning("assessment_generation_unusable", error=str(e))
            raise HTTPException(status_code=502, detail="We couldn't write a usable assessment this time. Please try again.")
        except Exception as e:  # provider/search outage: nothing was created and the allowance is refunded
            log.error("assessment_generation_failed", error_type=type(e).__name__, error=str(e))
            raise HTTPException(status_code=503, detail="Assessments are temporarily unavailable. Please try again shortly.")

    status = {"now": "in_progress", "later": "draft", "scheduled": "scheduled"}[req.mode]
    a = Assessment(
        id=uuid.uuid4(), user_id=current_user.id, module_id=module.id, client_request_id=req.client_request_id,
        title=service.default_title(req.scope, topics, meta.get("subject", module.title).title()), scope=req.scope, topics=topics, tier=tier,
        question_types=types, question_count=len(questions), time_limit_minutes=req.time_limit_minutes, status=status,
        scheduled_for=req.scheduled_for if req.mode == "scheduled" else None,
    )
    if status == "in_progress":
        a.started_at = now
        a.deadline_at = now + timedelta(minutes=req.time_limit_minutes) if req.time_limit_minutes else None
    db.add(a)
    for i, q in enumerate(questions):
        db.add(AssessmentQuestion(id=uuid.uuid4(), assessment_id=a.id, position=i, **q))
    try:
        await db.commit()
    except IntegrityError:   # lost a race with an identical request id: return the winner
        await db.rollback()
        a = (await db.execute(select(Assessment).where(Assessment.user_id == current_user.id, Assessment.client_request_id == req.client_request_id))).scalar_one()
    a = await _load(db, a.id, current_user)
    return service.detail_view(a, _now())


@router.get("/{assessment_id}")
async def get_assessment(assessment_id: uuid.UUID, db: AsyncSession = Depends(get_db), current_user: User = Depends(require_auth)):
    return service.detail_view(await _load(db, assessment_id, current_user), _now())


@router.post("/{assessment_id}/start")
async def start_assessment(assessment_id: uuid.UUID, db: AsyncSession = Depends(get_db), current_user: User = Depends(require_auth)):
    a = await _load(db, assessment_id, current_user, lock=True)
    now = _now()
    if a.status in ("draft", "scheduled"):
        a.status, a.started_at, a.scheduled_for = "in_progress", now, None
        a.deadline_at = now + timedelta(minutes=a.time_limit_minutes) if a.time_limit_minutes else None
        await db.commit()
        a = await _load(db, assessment_id, current_user)
    elif a.status == "completed":
        raise HTTPException(status_code=409, detail="This assessment is already completed")
    return service.detail_view(a, now)


@router.put("/{assessment_id}/answers/{question_id}")
async def save_answer(assessment_id: uuid.UUID, question_id: uuid.UUID, body: AnswerRequest,
                      db: AsyncSession = Depends(get_db), current_user: User = Depends(require_auth)):
    a = await _load(db, assessment_id, current_user, lock=True)
    now = _now()
    if a.status != "in_progress":
        raise HTTPException(status_code=409, detail="This assessment is not in progress")
    if _expired(a, now, AUTOSAVE_GRACE):
        raise HTTPException(status_code=409, detail="Time is up. Submit your assessment to see your marks.")
    q = next((q for q in a.questions if q.id == question_id), None)
    if q is None:
        raise HTTPException(status_code=404, detail="Question not found")
    answer = body.answer if q.qtype != "mcq" else body.answer.strip().lower()
    if q.qtype == "mcq" and answer and answer not in {o["id"] for o in (q.options or [])}:
        raise HTTPException(status_code=422, detail="Not one of the options")
    q.answer, q.answered_at = (answer or None), now
    await db.commit()
    return {"saved": True, "answered": sum(1 for x in a.questions if (x.answer or "").strip())}


@router.post("/{assessment_id}/submit")
async def submit_assessment(assessment_id: uuid.UUID, db: AsyncSession = Depends(get_db), current_user: User = Depends(require_auth)):
    a = await _load(db, assessment_id, current_user, lock=True)
    now = _now()
    if a.status == "completed":   # submitting twice is harmless
        return service.detail_view(a, now)
    if a.status != "in_progress":
        raise HTTPException(status_code=409, detail="Start the assessment before submitting it")

    questions = list(a.questions)
    for q in questions:
        if q.qtype == "mcq":
            q.marks_awarded, q.feedback = marker.mark_mcq(q) if (q.answer or "").strip() else (0.0, "No answer given.")
            q.marking_method = "auto"
    written = [q for q in questions if q.qtype != "mcq"]
    blank = [q for q in written if not (q.answer or "").strip()]
    for q in blank:
        q.marks_awarded, q.feedback, q.marking_method = 0.0, "No answer given.", "auto"
    to_mark = [q for q in written if q not in blank]
    if to_mark:
        try:
            results = await marker.mark_written_async(to_mark)
        except Exception as e:   # answers stay saved and the assessment stays in progress, so submitting again retries
            await db.rollback()
            log.error("assessment_marking_failed", error_type=type(e).__name__, error=str(e))
            raise HTTPException(status_code=503, detail="Marking is temporarily unavailable. Your answers are saved: please submit again shortly.")
        for q, (marks, feedback) in zip(to_mark, results):
            q.marks_awarded, q.feedback, q.marking_method = marks, feedback, "ai"
    for q in questions:
        q.verdict = marker.verdict_for(q.marks_awarded or 0, q.max_marks)

    a.marks_awarded = sum(q.marks_awarded or 0 for q in questions)
    a.marks_available = sum(q.max_marks for q in questions)
    a.score = round(100 * a.marks_awarded / a.marks_available, 1) if a.marks_available else 0.0
    a.result = service.build_result(questions, a.topics)
    a.status, a.submitted_at = "completed", now
    await db.commit()
    return service.detail_view(await _load(db, assessment_id, current_user), _now())


@router.delete("/{assessment_id}", status_code=204)
async def delete_assessment(assessment_id: uuid.UUID, db: AsyncSession = Depends(get_db), current_user: User = Depends(require_auth)):
    a = await _load(db, assessment_id, current_user)
    await db.delete(a)
    await db.commit()
