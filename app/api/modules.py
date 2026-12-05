"""
Modules, Semesters, Weeks & Enrolment endpoints — Sprint 3.

MOD-01: POST /api/modules                    — create module (lecturer/self-learner)
MOD-02: Semester scoping                     — automatic via semester_id
MOD-03: POST /api/modules/{id}/weeks         — add week/topic
MOD-06: Self-learner creates personal course — same endpoint, access_type=personal
MOD-07: PATCH /api/modules/{id}/status       — active | archived | draft
INST-06: POST /api/modules/{id}/enrol        — student enrols via code or direct
DOC-01-03: POST /api/modules/{id}/documents  — upload with full scoping
DOC-10: DELETE /api/modules/{id}/documents/{doc_id}
DOC-11: GET /api/modules/{id}/documents/{doc_id}/versions
"""
from __future__ import annotations

import asyncio
import secrets
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, select, func
from sqlalchemy.orm import Session
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.activity.tracker import log_activity
from app.auth.dependencies import require_auth, require_lecturer, require_student
from app.config import get_settings
from app.db.engine import get_db
from app.db.models import (
    Document, DocumentChunk, Enrolment, InstitutionCode,
    Module, ModuleDocument, Semester, StudyActivity, User, Week,
)
from app.db.schemas import (
    DocumentUploadResponse, DocumentVersionSchema,
    EnrolRequest, EnrolmentSchema,
    ModuleCreate, ModuleDetailSchema, ModuleDocumentSchema, ModuleOutline, ModuleSchema,
    OutlineDocument, OutlineSection,
    SemesterCreate, SemesterSchema,
    WeekCreate, WeekSchema,
)
from app.ingestion.ingestor import ALLOWED_EXTENSIONS, get_ingestor
from app.ai_errors import AI_UNAVAILABLE, INDEX_UNAVAILABLE_MESSAGE
from app.gcse import assert_gcse_module_visible, gcse_open_to, is_gcse_module, not_gcse_clause
from app.logging_config import get_logger
from app.retrieval.typesense_client import (
    delete_document_chunks, get_typesense_client, mark_chunks_superseded,
)

log      = get_logger(__name__)
router   = APIRouter(prefix="/api", tags=["modules"])
executor = ThreadPoolExecutor(max_workers=4)

MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB — indexing runs synchronously; raise once async


# ═══════════════════════════════════════════════════════════════════════════
# Semesters
# ═══════════════════════════════════════════════════════════════════════════

@router.post("/semesters", response_model=SemesterSchema, status_code=201)
async def create_semester(
    body: SemesterCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_lecturer),
):
    """Create a new semester for the current user's institution."""
    # If marking as current, un-current all others for this institution
    if body.is_current and current_user.institution_id:
        existing = await db.execute(
            select(Semester).where(
                Semester.institution_id == current_user.institution_id,
                Semester.is_current == True,
            )
        )
        for s in existing.scalars().all():
            s.is_current = False

    semester = Semester(
        id=uuid.uuid4(),
        institution_id=current_user.institution_id,
        label=body.label,
        start_date=body.start_date,
        end_date=body.end_date,
        is_current=body.is_current,
    )
    db.add(semester)
    await db.commit()
    await db.refresh(semester)
    log.info("semester_created", label=semester.label)
    return semester


@router.get("/semesters", response_model=list[SemesterSchema])
async def list_semesters(
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    result = await db.execute(
        select(Semester)
        .where(Semester.institution_id == current_user.institution_id)
        .order_by(Semester.created_at.desc())
    )
    return result.scalars().all()


# ═══════════════════════════════════════════════════════════════════════════
# Modules — MOD-01, MOD-06, MOD-07
# ═══════════════════════════════════════════════════════════════════════════

# Unambiguous alphabet (no 0/O, 1/I/L) shared by enrolment codes and auto-generated join codes.
_CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_JOIN_CODE_PREFIX = "CIQ"
_JOIN_CODE_ATTEMPTS = 10


async def _generate_join_code(db: AsyncSession) -> str:
    """Return an unused short join code such as ``CIQ-X7K4``; 500 if no free code is found."""
    for _ in range(_JOIN_CODE_ATTEMPTS):
        code = f"{_JOIN_CODE_PREFIX}-" + "".join(secrets.choice(_CODE_ALPHABET) for _ in range(4))
        taken = (await db.execute(select(Module.id).where(Module.course_code == code).limit(1))).first()
        if taken is None:
            return code
    log.error("join_code_exhausted", attempts=_JOIN_CODE_ATTEMPTS)
    raise HTTPException(status_code=500, detail="Could not generate a join code. Please try again.")


@router.post("/modules", response_model=ModuleSchema, status_code=201)
async def create_module(
    body: ModuleCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """
    MOD-01: Lecturer creates a class module.
    MOD-06: Students (and self-learners) create personal courses (access_type=personal).
    """
    if current_user.role not in {"lecturer", "admin", "student", "self_learner"}:
        raise HTTPException(status_code=403, detail="You cannot create modules.")

    # Students and self-learners can only create personal courses; class modules belong to lecturers
    if current_user.role in {"student", "self_learner"} and body.access_type != "personal":
        raise HTTPException(
            status_code=403,
            detail="Students can only create personal modules (access_type=personal). Class modules are created by lecturers.",
        )

    # Class modules are joined by code, so they always get one. Personal modules can't be joined.
    course_code = body.course_code.upper() if body.course_code else None
    if course_code is None and body.access_type != "personal":
        course_code = await _generate_join_code(db)

    module = Module(
        id=uuid.uuid4(),
        course_code=course_code,
        title=body.title,
        description=body.description,
        owner_id=current_user.id,
        institution_id=current_user.institution_id,
        department_id=body.department_id or current_user.department_id,
        semester_id=body.semester_id,
        access_type=body.access_type,
        status=body.status,
        module_metadata={"emoji": body.emoji} if body.emoji else None,
    )
    db.add(module)
    await db.commit()
    await db.refresh(module)

    schema                = ModuleSchema.model_validate(module)
    schema.document_count = 0
    schema.student_count  = 0
    schema.emoji          = (module.module_metadata or {}).get("emoji")
    schema.system_managed = is_gcse_module(module)
    log.info("module_created", module_id=str(module.id), course_code=module.course_code)
    return schema


@router.get("/modules", response_model=list[ModuleSchema])
async def list_modules(
    status: str | None = None,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """
    Lecturer: returns modules they own.
    Student / self-learner: their own personal modules plus any module they enrolled in.
    """
    if current_user.role in ("lecturer", "admin"):
        query = select(Module).where(Module.owner_id == current_user.id)
    else:  # student / self_learner: own personal modules plus any module they enrolled in
        enrolled = select(Enrolment.module_id).where(
            Enrolment.student_id == current_user.id, Enrolment.status.in_(("active", "archived"))
        )
        query = select(Module).where(
            (Module.owner_id == current_user.id) | (Module.id.in_(enrolled))
        )
        if not gcse_open_to(current_user):
            query = query.where(not_gcse_clause())  # GCSE modules stay hidden while GCSE is closed to this user

    if status:
        query = query.where(Module.status == status)

    result  = await db.execute(query.order_by(Module.updated_at.desc()))
    modules = result.scalars().all()

    # Progress: this user's logged study activity in the module, 10 entries = 100%.
    activity_rows = await db.execute(
        select(StudyActivity.module_id, func.count())
        .where(StudyActivity.user_id == current_user.id, StudyActivity.module_id.is_not(None))
        .group_by(StudyActivity.module_id)
    )
    activity_counts = {r[0]: r[1] for r in activity_rows.all()}

    # A student's own archive flag lives on their enrolment, not on the shared module.
    mine = await db.execute(
        select(Enrolment.module_id, Enrolment.status, Enrolment.enrolled_at).where(Enrolment.student_id == current_user.id)
    )
    mine_rows    = mine.all()
    my_enrolment = {r[0]: r[1] for r in mine_rows}
    my_enrolled_at = {r[0]: r[2] for r in mine_rows}

    out = []
    for m in modules:
        doc_count = (await db.execute(
            select(func.count()).select_from(ModuleDocument)
            .where(ModuleDocument.module_id == m.id, ModuleDocument.is_latest == True)
        )).scalar() or 0
        student_count = (await db.execute(
            select(func.count()).select_from(Enrolment)
            .where(Enrolment.module_id == m.id, Enrolment.status.in_(("active", "archived")))
        )).scalar() or 0
        s                = ModuleSchema.model_validate(m)
        s.document_count = doc_count
        s.student_count  = student_count
        s.emoji          = (m.module_metadata or {}).get("emoji")
        s.system_managed = is_gcse_module(m)
        if m.owner_id != current_user.id:
            s.enrolled_at = my_enrolled_at.get(m.id)
        if m.owner_id != current_user.id and my_enrolment.get(m.id) == "archived":
            s.status = "archived"
        s.progress       = min(100, round(activity_counts.get(m.id, 0) / 10 * 100))
        out.append(s)
    return out


async def _set_archived(module_id: uuid.UUID, archived: bool, user: User, db: AsyncSession) -> dict:
    """Owners archive the module itself; enrolled members archive only their own view of it."""
    module = await _get_module_or_404(module_id, db)
    new_status = "archived" if archived else "active"

    if module.owner_id == user.id:
        module.status = new_status
    else:
        enrol = (await db.execute(
            select(Enrolment).where(Enrolment.student_id == user.id, Enrolment.module_id == module_id)
        )).scalar_one_or_none()
        if not enrol:
            raise HTTPException(status_code=404, detail="Module not found")
        enrol.status = new_status
    await db.commit()
    return {"module_id": str(module_id), "status": new_status}


@router.post("/modules/{module_id}/archive")
async def archive_module(
    module_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    return await _set_archived(module_id, True, current_user, db)


@router.post("/modules/{module_id}/restore")
async def restore_module(
    module_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    return await _set_archived(module_id, False, current_user, db)


@router.get("/modules/{module_id}", response_model=ModuleDetailSchema)
async def get_module(
    module_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    module = await _get_accessible_module(module_id, current_user, db)

    schema          = ModuleDetailSchema.model_validate(module)
    schema.weeks    = [WeekSchema.model_validate(w) for w in module.weeks]
    schema.system_managed = is_gcse_module(module)
    schema.document_count = (await db.execute(
        select(func.count()).select_from(ModuleDocument)
        .where(ModuleDocument.module_id == module_id, ModuleDocument.is_latest == True)
    )).scalar() or 0
    schema.student_count = (await db.execute(
        select(func.count()).select_from(Enrolment)
        .where(Enrolment.module_id == module_id, Enrolment.status.in_(("active", "archived")))
    )).scalar() or 0
    return schema


@router.patch("/modules/{module_id}", response_model=ModuleSchema)
async def update_module(
    module_id: uuid.UUID,
    body: ModuleCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    module = await _get_owned_module(module_id, current_user, db)
    module.title        = body.title
    if body.course_code:
        module.course_code = body.course_code.upper()
    elif body.access_type != "personal":
        # A class module always keeps a join code: a blank field must not erase one that
        # students may already have scanned or printed.
        module.course_code = module.course_code or await _generate_join_code(db)
    else:
        module.course_code = None
    module.description  = body.description
    module.access_type  = body.access_type
    module.status       = body.status
    module.semester_id  = body.semester_id
    await db.commit()
    await db.refresh(module)
    schema = ModuleSchema.model_validate(module)
    schema.document_count = 0
    schema.student_count  = 0
    return schema


@router.patch("/modules/{module_id}/status", response_model=ModuleSchema)
async def update_module_status(
    module_id: uuid.UUID,
    new_status: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """MOD-07: Set module status — active | archived | draft."""
    if new_status not in {"active", "archived", "draft"}:
        raise HTTPException(status_code=422, detail="status must be: active | archived | draft")
    module        = await _get_owned_module(module_id, current_user, db)
    module.status = new_status
    await db.commit()
    await db.refresh(module)
    schema = ModuleSchema.model_validate(module)
    schema.document_count = 0
    schema.student_count  = 0
    return schema


@router.delete("/modules/{module_id}", status_code=204)
async def delete_module(
    module_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """Delete a module and everything in it: documents, search index entries and its chats."""
    module = await _get_owned_module(module_id, current_user, db)

    doc_ids = [
        str(r[0]) for r in (await db.execute(
            select(ModuleDocument.document_id).where(ModuleDocument.module_id == module_id)
        )).all()
    ]

    def _purge():
        client = get_typesense_client()
        for doc_id in doc_ids:
            try:
                delete_document_chunks(client, doc_id)
            except Exception as exc:
                log.warning("module_delete_chunk_purge_failed", document_id=doc_id, error=str(exc))

    await asyncio.get_running_loop().run_in_executor(executor, _purge)

    from sqlalchemy import delete as sa_delete
    from app.db.models import ChatSession
    # Chats would otherwise survive as module-less conversations that still quote the course.
    await db.execute(sa_delete(ChatSession).where(ChatSession.module_id == module_id))
    if doc_ids:
        await db.execute(sa_delete(Document).where(Document.id.in_([uuid.UUID(d) for d in doc_ids])))
    await db.delete(module)
    await db.commit()
    log.info("module_deleted", module_id=str(module_id), documents=len(doc_ids))


# ═══════════════════════════════════════════════════════════════════════════
# Weeks — MOD-03
# ═══════════════════════════════════════════════════════════════════════════

@router.post("/modules/{module_id}/weeks", response_model=WeekSchema, status_code=201)
async def create_week(
    module_id: uuid.UUID,
    body: WeekCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """MOD-03: Add a week / topic to a module."""
    await _get_owned_module(module_id, current_user, db)

    # Check week number not already taken
    existing = await db.execute(
        select(Week).where(Week.module_id == module_id, Week.week_number == body.week_number)
    )
    if existing.scalar_one_or_none():
        raise HTTPException(
            status_code=409,
            detail=f"Week {body.week_number} already exists in this module",
        )

    week = Week(
        id=uuid.uuid4(),
        module_id=module_id,
        week_number=body.week_number,
        title=body.title,
        description=body.description,
    )
    db.add(week)
    await db.commit()
    await db.refresh(week)
    return week


@router.get("/modules/{module_id}/weeks", response_model=list[WeekSchema])
async def list_weeks(
    module_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    await _get_accessible_module(module_id, current_user, db)
    result = await db.execute(
        select(Week).where(Week.module_id == module_id).order_by(Week.week_number)
    )
    return result.scalars().all()


@router.patch("/modules/{module_id}/weeks/{week_id}", response_model=WeekSchema)
async def update_week(
    module_id: uuid.UUID,
    week_id: uuid.UUID,
    body: WeekCreate,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    await _get_owned_module(module_id, current_user, db)
    result = await db.execute(
        select(Week).where(Week.id == week_id, Week.module_id == module_id)
    )
    week = result.scalar_one_or_none()
    if not week:
        raise HTTPException(status_code=404, detail="Week not found")
    week.title       = body.title
    week.description = body.description
    await db.commit()
    await db.refresh(week)
    return week


@router.delete("/modules/{module_id}/weeks/{week_id}", status_code=204)
async def delete_week(
    module_id: uuid.UUID,
    week_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    await _get_owned_module(module_id, current_user, db)
    result = await db.execute(
        select(Week).where(Week.id == week_id, Week.module_id == module_id)
    )
    week = result.scalar_one_or_none()
    if not week:
        raise HTTPException(status_code=404, detail="Week not found")
    await db.delete(week)
    await db.commit()


# ═══════════════════════════════════════════════════════════════════════════
# Enrolment — INST-05, INST-06
# ═══════════════════════════════════════════════════════════════════════════

@router.post("/modules/{module_id}/enrol", response_model=EnrolmentSchema, status_code=201)
async def enrol_in_module(
    module_id: uuid.UUID,
    body: EnrolRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """Student enrols in a module via enrolment code or direct module ID."""
    if current_user.role not in ("student", "self_learner"):
        raise HTTPException(status_code=403, detail="Only students can enrol in modules")

    # Resolve module — either direct or via enrolment code
    if body.enrolment_code:
        code_result = await db.execute(
            select(InstitutionCode).where(
                InstitutionCode.code == body.enrolment_code,
                InstitutionCode.code_type == "module_enrolment",
                InstitutionCode.is_active == True,
            )
        )
        code = code_result.scalar_one_or_none()
        if not code:
            raise HTTPException(status_code=404, detail="Invalid enrolment code")
        if code.expires_at and code.expires_at.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc):
            raise HTTPException(status_code=410, detail="Enrolment code has expired")
        if code.max_uses and code.use_count >= code.max_uses:
            raise HTTPException(status_code=410, detail="Enrolment code has reached its limit")
        # Get module from code metadata
        module_id_from_code = (code.metadata_ or {}).get("module_id")
        if not module_id_from_code:
            raise HTTPException(status_code=422, detail="Code is not linked to a module")
        module_id = uuid.UUID(module_id_from_code)
        code.use_count += 1

    # Check module exists and is enrollable
    module = await _get_module_or_404(module_id, db)
    assert_gcse_module_visible(module, current_user)
    if module.access_type == "personal" and module.owner_id != current_user.id:
        raise HTTPException(status_code=403, detail="Cannot enrol in a personal module")
    if module.status == "draft":
        raise HTTPException(status_code=403, detail="Module is not yet open for enrolment")

    # Check not already enrolled
    existing = await db.execute(
        select(Enrolment).where(
            Enrolment.student_id == current_user.id,
            Enrolment.module_id == module_id,
        )
    )
    if existing.scalar_one_or_none():
        raise HTTPException(status_code=409, detail="Already enrolled in this module")

    enrolment = Enrolment(
        id=uuid.uuid4(),
        student_id=current_user.id,
        module_id=module_id,
        status="active",
    )
    db.add(enrolment)
    await db.commit()
    await db.refresh(enrolment)
    log.info("student_enrolled", student_id=str(current_user.id), module_id=str(module_id))
    return enrolment


class JoinModuleRequest(BaseModel):
    course_id: str = Field(..., min_length=3, max_length=64)


@router.post("/modules/join")
async def join_module_by_course_id(
    body: JoinModuleRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """Join a class via its UUID, course code or issued enrolment code.

    Delegates to the existing enrolment rules so Web and Mobile share access checks.
    """
    if current_user.role not in ("student", "self_learner"):
        raise HTTPException(status_code=403, detail="Only students can enrol in modules")
    identifier = body.course_id.strip()
    if not identifier or not all(c.isalnum() and c.isascii() or c in "_-" for c in identifier):
        raise HTTPException(status_code=422, detail="Invalid Course ID")
    try:
        module_id = uuid.UUID(identifier)
    except ValueError:
        # Course codes are not globally guaranteed unique: fail closed if ambiguous.
        matches = (await db.execute(
            select(Module.id).where(
                Module.course_code == identifier.upper(),
                Module.access_type != "personal",
                Module.status == "active",
            ).limit(2)
        )).scalars().all()
        if len(matches) > 1:
            raise HTTPException(status_code=409, detail="Course code is ambiguous. Ask for the module UUID.")
        if matches:
            module_id = matches[0]
        else:
            code = (await db.execute(select(InstitutionCode).where(
                InstitutionCode.code == identifier,
                InstitutionCode.code_type == "module_enrolment",
                InstitutionCode.is_active == True,
            ))).scalar_one_or_none()
            if not code:
                raise HTTPException(status_code=404, detail="Course ID not found")
            linked = (code.metadata_ or {}).get("module_id")
            if not linked:
                raise HTTPException(status_code=404, detail="Course ID not found")
            try:
                module_id = uuid.UUID(linked)
            except (ValueError, TypeError):
                raise HTTPException(status_code=404, detail="Course ID not found")
            if len(identifier) > 32:
                raise HTTPException(status_code=422, detail="Enrolment code is too long")
            enrolment = await enrol_in_module(
                module_id, EnrolRequest(enrolment_code=identifier), db, current_user
            )
            return {"module_id": str(enrolment.module_id), "enrolment_id": str(enrolment.id)}
    enrolment = await enrol_in_module(module_id, EnrolRequest(), db, current_user)
    return {"module_id": str(enrolment.module_id), "enrolment_id": str(enrolment.id)}


@router.get("/modules/{module_id}/students", response_model=list[dict])
async def list_enrolled_students(
    module_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_lecturer),
):
    """Lecturer views all enrolled students in their module."""
    await _get_owned_module(module_id, current_user, db)
    result = await db.execute(
        select(Enrolment, User)
        .join(User, User.id == Enrolment.student_id)
        .where(Enrolment.module_id == module_id, Enrolment.status.in_(("active", "archived")))
        .order_by(User.full_name)
    )
    return [
        {
            "enrolment_id": str(e.id),
            "student_id":   str(u.id),
            "full_name":    u.full_name,
            "email":        u.email,
            "enrolled_at":  e.enrolled_at.isoformat(),
        }
        for e, u in result.all()
    ]


# ═══════════════════════════════════════════════════════════════════════════
# Enrolment safety: preview, leave, remove
# ═══════════════════════════════════════════════════════════════════════════

@router.get("/modules/join/preview")
async def preview_module(
    course_id: str,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """Return name, lecturer and status of a module before the student commits to joining.

    Accepts a UUID, a course code or an issued enrolment code — the same identifiers
    that /modules/join accepts.  Returns 404 when nothing matches so the UI can tell
    the student the code is wrong before they ever hit the enrol endpoint.
    """
    if current_user.role not in ("student", "self_learner"):
        raise HTTPException(status_code=403, detail="Only students can preview modules")
    identifier = course_id.strip()
    if not identifier:
        raise HTTPException(status_code=422, detail="course_id is required")

    module: Module | None = None

    # Try UUID first
    try:
        module_id = uuid.UUID(identifier)
        module = (await db.execute(
            select(Module).where(Module.id == module_id, Module.access_type != "personal")
        )).scalar_one_or_none()
    except ValueError:
        pass

    # Try course code
    if module is None:
        matches = (await db.execute(
            select(Module).where(
                Module.course_code == identifier.upper(),
                Module.access_type != "personal",
                Module.status == "active",
            ).limit(2)
        )).scalars().all()
        if len(matches) == 1:
            module = matches[0]
        elif len(matches) > 1:
            raise HTTPException(status_code=409, detail="Course code is ambiguous. Ask for the module UUID.")

    # Try enrolment code
    if module is None:
        code = (await db.execute(select(InstitutionCode).where(
            InstitutionCode.code == identifier,
            InstitutionCode.code_type == "module_enrolment",
            InstitutionCode.is_active == True,
        ))).scalar_one_or_none()
        if code:
            linked = (code.metadata_ or {}).get("module_id")
            if linked:
                try:
                    module = (await db.execute(
                        select(Module).where(Module.id == uuid.UUID(linked))
                    )).scalar_one_or_none()
                except (ValueError, TypeError):
                    pass

    if module is None:
        raise HTTPException(status_code=404, detail="Course ID not found")

    # Check if already enrolled
    existing = (await db.execute(
        select(Enrolment).where(
            Enrolment.module_id == module.id,
            Enrolment.student_id == current_user.id,
        )
    )).scalar_one_or_none()

    # Fetch lecturer name
    owner = await db.get(User, module.owner_id)
    lecturer_name = owner.full_name if owner else "Unknown"

    return {
        "module_id":     str(module.id),
        "title":         module.title,
        "description":   module.description,
        "lecturer_name": lecturer_name,
        "status":        module.status,
        "already_enrolled": existing is not None,
    }


@router.delete("/modules/{module_id}/leave", status_code=204)
async def leave_module(
    module_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """Student removes themselves from a module."""
    if current_user.role not in ("student", "self_learner"):
        raise HTTPException(status_code=403, detail="Only students can leave modules")
    enrolment = (await db.execute(
        select(Enrolment).where(
            Enrolment.module_id == module_id,
            Enrolment.student_id == current_user.id,
        )
    )).scalar_one_or_none()
    if not enrolment:
        raise HTTPException(status_code=404, detail="Not enrolled in this module")
    # System-managed modules (the GCSE subjects) are enrolled automatically and cannot be left.
    if is_gcse_module(await _get_module_or_404(module_id, db)):
        raise HTTPException(status_code=403, detail="GCSE subjects are managed by Ciquis and can't be left")
    await db.delete(enrolment)
    await db.commit()
    log.info("student_left_module", student_id=str(current_user.id), module_id=str(module_id))


@router.delete("/modules/{module_id}/students/{student_id}", status_code=204)
async def remove_student(
    module_id: uuid.UUID,
    student_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_lecturer),
):
    """Lecturer removes a student from their module."""
    await _get_owned_module(module_id, current_user, db)
    enrolment = (await db.execute(
        select(Enrolment).where(
            Enrolment.module_id == module_id,
            Enrolment.student_id == student_id,
        )
    )).scalar_one_or_none()
    if not enrolment:
        raise HTTPException(status_code=404, detail="Student is not enrolled in this module")
    await db.delete(enrolment)
    await db.commit()
    log.info("student_removed", lecturer_id=str(current_user.id), student_id=str(student_id), module_id=str(module_id))


# ═══════════════════════════════════════════════════════════════════════════
# Document Upload — DOC-01, DOC-02, DOC-03, DOC-04
# ═══════════════════════════════════════════════════════════════════════════

@router.post("/modules/{module_id}/documents", response_model=DocumentUploadResponse, status_code=201)
async def upload_module_document(
    module_id: uuid.UUID,
    file: UploadFile = File(...),
    week_id: uuid.UUID | None = None,
    visibility: str = "class",
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """
    DOC-01: Lecturer uploads class material.
    DOC-02: Student uploads personal notes (visibility=personal).
    DOC-03: Self-learner uploads to personal course.
    """
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    content = await file.read()
    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File exceeds 50 MB limit")
    if not content:
        raise HTTPException(status_code=422, detail="Uploaded file is empty")

    return await _ingest_module_document(
        module_id, filename=file.filename, ext=ext, content=content,
        visibility=visibility, week_id=week_id, current_user=current_user, db=db,
    )


async def _ingest_module_document(
    module_id: uuid.UUID,
    *,
    filename: str,
    ext: str,
    content: bytes,
    visibility: str,
    week_id: uuid.UUID | None,
    current_user: User,
    db: AsyncSession,
) -> DocumentUploadResponse:
    """Shared by file upload, paste-text and AI-generated study material."""
    module = await _get_accessible_module(module_id, current_user, db)

    # Only the module owner or an administrator may publish class-wide files.
    # This also protects against direct API calls from enrolled self-learners.
    if visibility not in ("class", "personal"):
        raise HTTPException(status_code=422, detail="Invalid document visibility")
    if visibility == "class" and module.owner_id != current_user.id and current_user.role != "admin":
        raise HTTPException(
            status_code=403,
            detail="Only the module owner may publish class materials. Use visibility=personal for personal notes.",
        )

    # Resolve week metadata
    week_number = 0
    week_id_str = ""
    if week_id:
        week_result = await db.execute(
            select(Week).where(Week.id == week_id, Week.module_id == module_id)
        )
        week = week_result.scalar_one_or_none()
        if not week:
            raise HTTPException(status_code=404, detail="Week not found in this module")
        week_number = week.week_number
        week_id_str = str(week_id)

    # Resolve semester metadata
    semester_id_str     = ""
    is_current_semester = True
    if module.semester_id:
        sem_result = await db.execute(select(Semester).where(Semester.id == module.semester_id))
        sem = sem_result.scalar_one_or_none()
        if sem:
            semester_id_str     = str(sem.id)
            is_current_semester = sem.is_current

    # Determine version — MOD-04
    existing_docs = await db.execute(
        select(ModuleDocument)
        .join(Document, Document.id == ModuleDocument.document_id)
        .where(
            ModuleDocument.module_id == module_id,
            Document.filename == filename,
            ModuleDocument.visibility == visibility,
            Document.owner_id == current_user.id,
            ModuleDocument.is_latest == True,
        )
    )
    existing_md = existing_docs.scalar_one_or_none()
    new_version = 1

    if existing_md:
        # MOD-04: New version — mark old as superseded
        new_version          = existing_md.version + 1
        existing_md.is_latest = False
        # Mark old Typesense chunks as superseded
        old_doc_id = str(existing_md.document_id)
        ts_client  = get_typesense_client()
        mark_chunks_superseded(ts_client, old_doc_id, existing_md.version)
        log.info("document_new_version", filename=filename, new_version=new_version)

    # Create Document record
    doc = Document(
        id=uuid.uuid4(),
        owner_id=current_user.id,
        filename=filename,
        file_type=ext.lstrip("."),
        file_size_bytes=len(content),
        visibility=visibility,
        status="pending",
    )
    db.add(doc)
    await db.flush()
    await db.commit()

    doc_id = str(doc.id)

    # Build scoping params for ingestor
    ingest_params = dict(
        module_id=str(module_id),
        course_code=module.course_code or "",
        semester_id=semester_id_str,
        week_id=week_id_str,
        week_number=week_number,
        visibility=visibility,
        owner_id=str(current_user.id) if visibility == "personal" else "",
        doc_version=new_version,
        is_current_semester=is_current_semester,
        institution_id=str(module.institution_id) if module.institution_id else "",
        lecturer_id=str(module.owner_id),
    )

    # Run ingestion in thread pool
    ingestor = get_ingestor()
    settings = get_settings()
    loop     = asyncio.get_running_loop()

    def _run():
        try:
            r = ingestor.ingest(filename, content, doc_id, **ingest_params)
            log.info("ingest_result", filename=filename, status=r["status"], chunks=r["chunk_count"])
            return r
        except Exception as e:
            log.error("ingest_exception", filename=filename, error_type=type(e).__name__, error=str(e))
            raise

    result = await loop.run_in_executor(executor, _run)

    # Persist chunks and update document status
    def _persist(doc_id_str: str, result: dict, new_version: int):
        engine = create_engine(settings.postgres_dsn_sync)
        with Session(engine) as session:
            doc_obj = session.get(Document, uuid.UUID(doc_id_str))
            if not doc_obj:
                return
            for chunk in result["chunks"]:
                session.add(DocumentChunk(
                    id=uuid.uuid4(),
                    document_id=doc_obj.id,
                    typesense_id=chunk["typesense_id"],
                    chunk_index=chunk["chunk_index"],
                    content=chunk["content"],
                    token_count=chunk["token_count"],
                    chunk_metadata=chunk["chunk_metadata"],
                ))
            doc_obj.status      = result["status"]
            doc_obj.chunk_count = result["chunk_count"]
            doc_obj.error_message = (
                (INDEX_UNAVAILABLE_MESSAGE if result.get("error_code") == AI_UNAVAILABLE else "Document indexing failed. Please try again or contact support.")
                if result["status"] == "failed" else None
            )
            if result.get("error_code"):
                # A stable marker the web app can read, so a failed file is not blamed when the AI service was down (new dict: JSONB change).
                doc_obj.doc_metadata = {**(doc_obj.doc_metadata or {}), "index_error": result["error_code"]}
            doc_obj.indexed_at  = result["indexed_at"]
            if result.get("sections"):
                # Detected chapters/sections (see app/ingestion/structure.py). A new dict, so the JSONB change is saved.
                doc_obj.doc_metadata = {**(doc_obj.doc_metadata or {}), "sections": result["sections"]}
            session.commit()
        engine.dispose()

    await loop.run_in_executor(executor, _persist, doc_id, result, new_version)

    # Create ModuleDocument link
    md = ModuleDocument(
        id=uuid.uuid4(),
        module_id=module_id,
        document_id=doc.id,
        week_id=week_id,
        uploaded_by=current_user.id,
        version=new_version,
        is_latest=True,
        visibility=visibility,
    )
    db.add(md)
    await db.commit()
    await log_activity(current_user.id, "document_upload", module_id)

    log.info(
        "module_document_uploaded",
        module_id=str(module_id),
        filename=filename,
        version=new_version,
        status=result["status"],
        chunks=result["chunk_count"],
    )

    return DocumentUploadResponse(
        document_id=doc.id,
        filename=filename,
        status=result["status"],
        message=(
            f"Indexed {result['chunk_count']} chunks from '{filename}' (v{new_version})"
            if result["status"] == "indexed"
            else f"Ingestion failed: {result['error']}"
        ),
        error_code=result.get("error_code"),
    )


class PasteTextRequest(BaseModel):
    title:      str = Field(..., min_length=1, max_length=200)
    content:    str = Field(..., min_length=10, max_length=50000)
    visibility: str = Field(default="class", pattern="^(class|personal)$")


def _safe_stem(title: str) -> str:
    stem = "".join(c if c.isalnum() or c in " -_" else "" for c in title).strip().replace(" ", "_")
    return stem[:80] or "document"


@router.post("/modules/{module_id}/documents/paste", response_model=DocumentUploadResponse, status_code=201)
async def paste_text_document(
    module_id: uuid.UUID,
    req: PasteTextRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """Save pasted text as a .txt document and index it like an upload."""
    return await _ingest_module_document(
        module_id, filename=f"{_safe_stem(req.title)}.txt", ext=".txt",
        content=req.content.encode("utf-8"), visibility=req.visibility,
        week_id=None, current_user=current_user, db=db,
    )


LEVEL_INSTRUCTIONS = {
    "beginner":     "Use simple language, define all terms, include many examples.",
    "intermediate": "Assume basic knowledge. Balance theory with examples.",
    "advanced":     "Use technical terminology. Include edge cases and deeper theory.",
}


class GenerateMaterialRequest(BaseModel):
    topic:      str = Field(..., min_length=3, max_length=500)
    level:      str = Field(default="intermediate", pattern="^(beginner|intermediate|advanced)$")
    visibility: str = Field(default="class", pattern="^(class|personal)$")


@router.post("/modules/{module_id}/documents/generate", response_model=DocumentUploadResponse, status_code=201)
async def generate_study_material(
    module_id: uuid.UUID,
    req: GenerateMaterialRequest,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """Generate a study guide with the LLM, then index it like an upload."""
    await _get_accessible_module(module_id, current_user, db)   # fail fast before paying for a generation

    prompt = f"""Create a comprehensive study guide on: {req.topic}

Level: {req.level}. {LEVEL_INSTRUCTIONS[req.level]}

Use these sections:
# {req.topic}: Study Guide
## Overview
## Key Concepts
## Detailed Explanation
## Examples
## Key Terms & Definitions
## Summary
## Practice Questions (5)

Write at least 800 words. Be thorough, accurate and educational. Write mathematics and science
symbols directly in Unicode (x², H₂O, √, π, →) and never use LaTeX."""

    settings = get_settings()
    try:
        resp = await AsyncOpenAI(api_key=settings.openai_api_key).chat.completions.create(
            model=settings.openai_chat_model,
            max_tokens=4096,
            temperature=0.7,
            messages=[
                {"role": "system", "content": "You are an expert educator creating high-quality study materials."},
                {"role": "user",   "content": prompt},
            ],
        )
    except Exception as exc:
        log.error("generate_material_failed", error=str(exc))
        raise HTTPException(status_code=502, detail="The AI service is unavailable. Try again.")

    content = (resp.choices[0].message.content or "").strip()
    if not content:
        raise HTTPException(status_code=502, detail="The AI returned no content. Try again.")

    return await _ingest_module_document(
        module_id, filename=f"{_safe_stem(req.topic)}_study_guide.txt", ext=".txt",
        content=content.encode("utf-8"), visibility=req.visibility,
        week_id=None, current_user=current_user, db=db,
    )


@router.post("/modules/{module_id}/enrolment-code")
async def create_enrolment_code(
    module_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_lecturer),
):
    """Lecturer mints (or re-reads) the code students use to enrol in this module."""
    module = await _get_owned_module(module_id, current_user, db)
    existing = await db.execute(
        select(InstitutionCode).where(
            InstitutionCode.code_type == "module_enrolment",
            InstitutionCode.is_active == True,
            InstitutionCode.created_by == current_user.id,
            InstitutionCode.metadata_["module_id"].astext == str(module_id),
        ).limit(1)
    )
    code = existing.scalar_one_or_none()
    if code:
        return {"code": code.code, "module_id": str(module_id)}

    if not module.institution_id:
        raise HTTPException(
            status_code=409,
            detail="Join an institution before creating enrolment codes.",
        )
    if module.access_type == "personal":
        module.access_type = "class"          # personal modules can't be enrolled in

    code_str = (module.course_code or "MOD")[:6].upper() + "-" + "".join(secrets.choice(_CODE_ALPHABET) for _ in range(4))
    db.add(InstitutionCode(
        institution_id=module.institution_id, code=code_str, code_type="module_enrolment",
        target_role="student", created_by=current_user.id, metadata_={"module_id": str(module_id)},
    ))
    await db.commit()
    return {"code": code_str, "module_id": str(module_id)}


@router.get("/modules/{module_id}/outline", response_model=ModuleOutline)
async def module_outline(
    module_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """
    Chapters/sections detected in the module's documents when they were uploaded, for picking what Quiz, Flashcards and Summary
    should cover. Same visibility as the document list: class material plus the caller's own personal notes, latest versions only.
    """
    await _get_accessible_module(module_id, current_user, db)
    rows = (await db.execute(
        select(Document.id, Document.filename, Document.doc_metadata)
        .join(ModuleDocument, ModuleDocument.document_id == Document.id)
        .where(ModuleDocument.module_id == module_id, ModuleDocument.is_latest == True, Document.status == "indexed")
        .where(
            (ModuleDocument.visibility == "class") |
            ((ModuleDocument.visibility == "personal") & (Document.owner_id == current_user.id))
        )
        .order_by(ModuleDocument.created_at.asc())
    )).all()
    documents = []
    for doc_id, filename, meta in rows:
        sections = []
        for sec in ((meta or {}).get("sections") or [])[:200]:
            try:
                idx = int(sec["i"])
                sections.append(OutlineSection(ref=f"{doc_id}:{idx}", index=idx, title=str(sec["title"])[:120],
                                               level=min(max(int(sec.get("level") or 1), 1), 3),
                                               page=int(sec["page"]) if sec.get("page") else None))
            except (KeyError, TypeError, ValueError):
                continue
        if sections:
            documents.append(OutlineDocument(document_id=doc_id, filename=filename, sections=sections))
    return ModuleOutline(documents=documents)


@router.get("/modules/{module_id}/documents", response_model=list[ModuleDocumentSchema])
async def list_module_documents(
    module_id: uuid.UUID,
    week_id: uuid.UUID | None = None,
    latest_only: bool = True,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """List documents in a module. Students only see class + their own personal."""
    await _get_accessible_module(module_id, current_user, db)

    query = (
        select(ModuleDocument, Document)
        .join(Document, Document.id == ModuleDocument.document_id)
        .where(ModuleDocument.module_id == module_id)
    )

    if latest_only:
        query = query.where(ModuleDocument.is_latest == True)
    if week_id:
        query = query.where(ModuleDocument.week_id == week_id)

    # Personal notes are private to their uploader, including from lecturers.
    # Administrators are not implicitly granted access to private study notes.
    query = query.where(
        (ModuleDocument.visibility == "class") |
        ((ModuleDocument.visibility == "personal") & (Document.owner_id == current_user.id))
    )

    result = await db.execute(query.order_by(ModuleDocument.created_at.desc()))
    out    = []
    for md, doc in result.all():
        s                   = ModuleDocumentSchema.model_validate(md)
        s.filename          = doc.filename
        s.file_type         = doc.file_type
        s.file_size_bytes   = doc.file_size_bytes
        s.chunk_count       = doc.chunk_count
        s.status            = doc.status
        s.indexed_at        = doc.indexed_at
        s.index_error       = (doc.doc_metadata or {}).get("index_error") if doc.status == "failed" else None
        out.append(s)
    return out


@router.delete("/modules/{module_id}/documents/{document_id}", status_code=204)
async def delete_module_document(
    module_id: uuid.UUID,
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """DOC-10: Delete a document from a module."""
    await _get_accessible_module(module_id, current_user, db)

    result = await db.execute(
        select(ModuleDocument, Document)
        .join(Document, Document.id == ModuleDocument.document_id)
        .where(
            ModuleDocument.module_id == module_id,
            ModuleDocument.document_id == document_id,
        )
    )
    row = result.first()
    if not row:
        raise HTTPException(status_code=404, detail="Document not found in this module")

    md, doc = row

    # Private notes are owned by their uploader, not by the class lecturer.
    # Class documents can be deleted by their uploader or the module owner.
    module = await _get_module_or_404(module_id, db)
    if doc.owner_id != current_user.id and not (
        md.visibility == "class" and (module.owner_id == current_user.id or current_user.role == "admin")
    ):
        raise HTTPException(status_code=403, detail="You can only delete your own personal notes")

    try:
        ts_client = get_typesense_client()
        delete_document_chunks(ts_client, str(document_id))
    except Exception as exc:
        # Chunk cleanup is best-effort: failed/unindexed documents have no chunks,
        # and a Typesense outage should not prevent the user from removing a document.
        log.warning("document_chunk_purge_failed", document_id=str(document_id), error=str(exc))

    await db.delete(md)
    await db.delete(doc)
    await db.commit()
    log.info("module_document_deleted", document_id=str(document_id))


@router.get(
    "/modules/{module_id}/documents/{document_id}/versions",
    response_model=list[DocumentVersionSchema],
)
async def get_document_versions(
    module_id: uuid.UUID,
    document_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    current_user: User = Depends(require_auth),
):
    """DOC-11: Show version history for a document."""
    await _get_accessible_module(module_id, current_user, db)

    # Resolve only a document belonging to this module; never disclose another
    # learner's private note or use its filename to enumerate versions.
    target_result = await db.execute(
        select(ModuleDocument, Document)
        .join(Document, Document.id == ModuleDocument.document_id)
        .where(ModuleDocument.module_id == module_id, Document.id == document_id)
    )
    target = target_result.first()
    if not target:
        raise HTTPException(status_code=404, detail="Document not found")
    target_md, target_doc = target
    if target_md.visibility == "personal" and target_doc.owner_id != current_user.id:
        raise HTTPException(status_code=404, detail="Document not found")

    result = await db.execute(
        select(ModuleDocument, Document)
        .join(Document, Document.id == ModuleDocument.document_id)
        .where(
            ModuleDocument.module_id == module_id,
            Document.filename == target_doc.filename,
            Document.owner_id == target_doc.owner_id,
            ModuleDocument.visibility == target_md.visibility,
        )
        .order_by(ModuleDocument.version.desc())
    )
    versions = []
    for md, doc in result.all():
        versions.append(DocumentVersionSchema(
            version=md.version,
            created_at=md.created_at,
            is_latest=md.is_latest,
            document_id=doc.id,
            filename=doc.filename,
        ))
    return versions


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

async def _get_module_or_404(module_id: uuid.UUID, db: AsyncSession) -> Module:
    result = await db.execute(
        select(Module)
        .options(selectinload(Module.weeks))
        .where(Module.id == module_id)
    )
    module = result.scalar_one_or_none()
    if not module:
        raise HTTPException(status_code=404, detail="Module not found")
    return module


async def _get_owned_module(
    module_id: uuid.UUID, user: User, db: AsyncSession
) -> Module:
    """Module the current user owns — for write operations."""
    module = await _get_module_or_404(module_id, db)
    if module.owner_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="You do not own this module")
    return module


async def _get_accessible_module(
    module_id: uuid.UUID, user: User, db: AsyncSession
) -> Module:
    """Module the current user can read — owner OR enrolled student."""
    module = await _get_module_or_404(module_id, db)
    assert_gcse_module_visible(module, user)

    # Owner always has access
    if module.owner_id == user.id or user.role == "admin":
        return module

    # Institution-wide module
    if module.access_type == "institution" and module.institution_id == user.institution_id:
        return module

    # Students and self-learners can both join class modules.
    if user.role in ("student", "self_learner"):
        enrolment = await db.execute(
            select(Enrolment).where(
                Enrolment.student_id == user.id,
                Enrolment.module_id == module_id,
                Enrolment.status.in_(("active", "archived")),
            )
        )
        if enrolment.scalar_one_or_none():
            return module

    raise HTTPException(status_code=403, detail="You do not have access to this module")
