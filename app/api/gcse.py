"""
GCSE learning endpoints: the student's tier, topic progress and revision recommendations.

Everything is computed from existing data (enrolments, the GCSE modules' curriculum, quiz attempts). While GCSE is closed to the
caller these answer 404 like every other GCSE endpoint.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.dependencies import require_auth
from app.db.engine import get_db
from app.db.models import Assessment, Enrolment, Module, QuizAttempt, User
from app.gcse import GCSE_KEY, gcse_open_to, has_gcse_profile, is_published_gcse_module, set_tier
from app.gcse_progress import TIERS, build_subject, recommend

router = APIRouter(prefix="/api/gcse", tags=["gcse"])


class TierRequest(BaseModel):
    tier: str


def _require_open(user: User) -> None:
    if not gcse_open_to(user):
        raise HTTPException(status_code=404, detail="Not found")


@router.get("/overview")
async def overview(db: AsyncSession = Depends(get_db), current_user: User = Depends(require_auth)):
    """The caller's GCSE subjects with per-topic progress, their tier, and what to revise next."""
    _require_open(current_user)
    modules = (await db.execute(
        select(Module).join(Enrolment, Enrolment.module_id == Module.id)
        .where(Enrolment.student_id == current_user.id, Enrolment.status.in_(("active", "archived")), Module.module_metadata.has_key(GCSE_KEY))  # noqa: W601
    )).scalars().all()
    modules = sorted((m for m in modules if is_published_gcse_module(m)), key=lambda m: m.title)
    tier = (current_user.learning_profile or {}).get("tier")

    attempts_by_module: dict = {m.id: [] for m in modules}
    if modules:
        rows = (await db.execute(
            select(QuizAttempt.module_id, QuizAttempt.title, QuizAttempt.score, QuizAttempt.submitted_at)
            .where(QuizAttempt.user_id == current_user.id, QuizAttempt.module_id.in_([m.id for m in modules]), QuizAttempt.score.is_not(None))
            .order_by(QuizAttempt.submitted_at.desc().nullslast())
        )).all()
        for module_id, title, score, at in rows:
            attempts_by_module[module_id].append({"title": title, "score": score, "at": at.isoformat() if at else None})

        # A completed assessment counts per topic exactly like a topic quiz: each topic's percentage is one more scored attempt.
        done = (await db.execute(
            select(Assessment.module_id, Assessment.result, Assessment.submitted_at)
            .where(Assessment.user_id == current_user.id, Assessment.module_id.in_([m.id for m in modules]), Assessment.status == "completed")
        )).all()
        for module_id, result, at in done:
            for t in (result or {}).get("topics", []):
                attempts_by_module[module_id].append({"title": t["topic"], "score": t["percent"], "at": at.isoformat() if at else None})
        for rows_ in attempts_by_module.values():
            rows_.sort(key=lambda a: a["at"] or "", reverse=True)

    subjects = [build_subject(str(m.id), m.title, m.module_metadata[GCSE_KEY], attempts_by_module[m.id], tier) for m in modules]
    return {"tier": tier, "subjects": subjects, "recommendations": recommend(subjects)}


@router.put("/tier")
async def choose_tier(body: TierRequest, db: AsyncSession = Depends(get_db), current_user: User = Depends(require_auth)):
    """Set Foundation or Higher for a GCSE student. Only this endpoint can change the tier (PATCH /me cannot)."""
    _require_open(current_user)
    if not has_gcse_profile(current_user):
        raise HTTPException(status_code=403, detail="Only GCSE students choose a tier")
    if body.tier not in TIERS:
        raise HTTPException(status_code=422, detail="Tier must be 'foundation' or 'higher'")
    set_tier(current_user, body.tier)
    await db.commit()
    return {"learning_profile": current_user.learning_profile}
