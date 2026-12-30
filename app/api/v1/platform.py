"""
v1 Platform API — lets external platforms (e.g. Learnify) use StudyMind's AI features.

Auth (see app/auth/api_key_auth.py):
- `Bearer sm_live_...` API key — server-to-server; course_id/user_id come from the request.
- `Bearer st_...` session token — browser-safe, minted via POST /auth/session and pinned to
  one course + user; course_id/user_id in the request are optional and must match if given.

Each (api_key, platform course) has ONE shared StudyMind Module; every platform user of that
course gets a PlatformCourse row (per-user status) pointing at it. Course content and uploaded
materials (see documents.py) are indexed into that module as class material, so tutors'
uploads reach every student and chat/quiz/flashcards/summary reuse the module-scoped pipelines.
"""
from __future__ import annotations

import hashlib
import re
from contextlib import asynccontextmanager
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Literal, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import delete, distinct, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy import update
from starlette.concurrency import run_in_threadpool

from app.auth.api_key_auth import (
    PlatformIdentity, generate_session_token, get_api_key, get_api_key_uncounted, get_platform_identity,
)
from app.db.engine import AsyncSessionLocal, get_db
from app.db.models import (
    DeckCursor, GenerationStatus, PlatformGeneration, UsageEvent, ApiKey, ChatMessage, ChatSession, Document, DocumentChunk, Module, ModuleDocument, PlatformCourse,
    PlatformDocument, PlatformSummary, SessionToken, SessionTokenPolicy, User,
    QuizAttempt, QuizQuestion, FlashcardDeck, Flashcard, StudyRecordScope,
)
from app.ingestion.ingestor import get_ingestor
from app.logging_config import get_logger
from app.retrieval.typesense_client import delete_document_chunks, get_typesense_client, verify_course_chunks
from app.usage import policy as usage

log = get_logger(__name__)

router = APIRouter(prefix="/v1", tags=["Platform API"])

COURSE_CONTENT_FILENAME = "course_content.txt"
CHAT_HISTORY_TURNS      = 10   # previous Q&A pairs sent to the model as context


# ── Request schemas ────────────────────────────────────────────────────────

class LectureData(BaseModel):
    title:         str
    description:   Optional[str] = None
    resource_url:  Optional[str] = None  # e.g. PDF URL from Cloudinary (not fetched yet)
    resource_type: Optional[str] = None  # pdf | video | link


class SectionData(BaseModel):
    title:    str
    lectures: list[LectureData] = []


USER_ROLE_PATTERN  = "^(student|tutor|admin)$"
COMPLEXITY_PATTERN = "^(simple|normal|expert)$"

# course_id / user_id are required with an API key; optional with a session token.
OptionalId = Optional[str]


class UsagePolicyRequest(BaseModel):
    """
    Optional, server-to-server only: marks the session as a usage-limited pass session.
    Limits come from StudyMind's configuration — clients cannot supply them (extra fields rejected).
    """
    model_config = ConfigDict(extra="forbid")

    type:       Literal["learnify_free_course_pass"]
    pass_id:    str = Field(..., min_length=1, max_length=255)
    expires_at: datetime


class CreateSessionRequest(BaseModel):
    course_id:  str = Field(..., min_length=1, max_length=255)
    user_id:    str = Field(..., min_length=1, max_length=255)
    user_role:  str = Field(default="student", pattern=USER_ROLE_PATTERN)
    expires_in: int = Field(default=3600, ge=300, le=86400, description="Seconds (5 min – 24 h)")
    usage_policy: Optional[UsagePolicyRequest] = None   # absent = ordinary, unrestricted session


class IngestCourseRequest(BaseModel):
    course_id:   OptionalId = Field(default=None, max_length=255, description="Platform's course ID")
    user_id:     OptionalId = Field(default=None, max_length=255, description="Platform's user ID")
    user_role:   str = Field(default="student", pattern=USER_ROLE_PATTERN)
    title:       str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    sections:    list[SectionData] = []


class TopicRef(BaseModel):
    """A lecture of the ingested outline, or a whole chapter when `lecture` is omitted. Titles as sent to /courses/ingest."""
    model_config = ConfigDict(extra="forbid")
    section: str = Field(..., max_length=255)
    lecture: Optional[str] = Field(default=None, max_length=255)


# Optional on every AI request. Only the selected lectures are searched; `topic` stays the wording shown to the student.
Topics = Optional[list[TopicRef]]
TOPICS = Field(default=None, max_length=40)


class ChatRequest(BaseModel):
    topics: Topics = TOPICS
    topic: Optional[str] = Field(default=None, max_length=200)
    operation_id: Optional[uuid.UUID] = None
    course_id:  OptionalId = None
    user_id:    OptionalId = None
    message:    str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[uuid.UUID] = None
    complexity: str = Field(default="normal", pattern=COMPLEXITY_PATTERN)


class NewChatRequest(BaseModel):
    course_id: OptionalId = None
    user_id:   OptionalId = None


class PlatformAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_id: uuid.UUID
    answer: str = Field(strict=True, min_length=1, max_length=500)


class QuizSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    answers: list[PlatformAnswer] = Field(min_length=1, max_length=20)


class QuizRequest(BaseModel):
    topics: Topics = TOPICS
    operation_id: Optional[uuid.UUID] = None
    course_id:      OptionalId = None
    user_id:        OptionalId = None
    question_count: int = Field(default=5, ge=1, le=20)
    question_type:  str = Field(default="mcq", pattern="^(mcq|short_answer|true_false)$")
    topic:          Optional[str] = None
    complexity:     str = Field(default="normal", pattern=COMPLEXITY_PATTERN)


class FlashcardsRequest(BaseModel):
    topics: Topics = TOPICS
    operation_id: Optional[uuid.UUID] = None
    course_id: OptionalId = None
    user_id:   OptionalId = None
    max_cards: int = Field(default=20, ge=5, le=50)
    topic:     Optional[str] = None
    complexity: str = Field(default="normal", pattern=COMPLEXITY_PATTERN)


class SummaryRequest(BaseModel):
    topics: Topics = TOPICS
    operation_id: Optional[uuid.UUID] = None
    course_id: OptionalId = None
    user_id:   OptionalId = None
    topic:     Optional[str] = None
    complexity: str = Field(default="normal", pattern=COMPLEXITY_PATTERN)


# ── Helpers ────────────────────────────────────────────────────────────────

def platform_user_email(platform: str, user_id: str) -> str:
    return f"platform_{platform}_{user_id}@studymind.internal"


def build_course_text(req: IngestCourseRequest) -> str:
    """Flatten the platform's course structure into a Markdown-ish text document."""
    parts = [f"Course: {req.title}"]
    if req.description:
        parts.append(f"Description: {req.description}")
    parts.append("")

    for section in req.sections:
        parts.append(f"## {section.title}")
        for lecture in section.lectures:
            parts.append(f"### {lecture.title}")
            if lecture.description:
                parts.append(lecture.description)
            parts.append("")

    return "\n".join(parts)


OVERVIEW = "Course overview"
MIN_LECTURE_WORDS = 4


def has_study_text(lecture: LectureData) -> bool:
    """Whether a lecture has text to teach from. A title, a link or a couple of words is not study material."""
    body  = re.sub(r"<[^>]+>|https?://\S+", " ", lecture.description or "").strip()
    words = re.findall(r"\w+", body)
    return (len(words) >= MIN_LECTURE_WORDS or len("".join(words)) >= 30) and body.casefold() != lecture.title.strip().casefold()


def course_segments(req: IngestCourseRequest) -> list[dict]:
    """One segment per lecture with study text (chunks never cross them), after an overview. [] when there is nothing to teach."""
    lectures = [{"section": s.title.strip(), "title": l.title.strip(), "text": l.description.strip()}
                for s in req.sections for l in s.lectures if has_study_text(l)]
    if not lectures:
        return []
    outline = "\n".join([f"Course: {req.title}", *([f"Description: {req.description}"] if req.description else []),
                         *(f"{s.title}: {', '.join(l.title for l in s.lectures)}" for s in req.sections)])
    return [{"section": "", "title": OVERVIEW, "text": outline}, *lectures]


def course_outline(req: IngestCourseRequest) -> list[dict]:
    return [{"section": s.title.strip(), "lecture": l.title.strip()} for s in req.sections for l in s.lectures]


def _topic_map(outline: list[dict], chunks: list[dict]) -> list[dict]:
    """The outline with each lecture's chunk range in the index ([first, last]), or None where it has no study text."""
    ranges: dict[tuple, list[int]] = {}
    for c in chunks:
        meta = c["chunk_metadata"]
        if meta.get("section_title"):
            key = (meta["section_title"], meta["lecture_title"])
            ranges[key] = [ranges.get(key, [c["chunk_index"]])[0], c["chunk_index"]]
    return [{**t, "chunks": ranges.get((t["section"], t["lecture"]))} for t in outline]


async def _find_platform_course(
    db: AsyncSession, api_key_id: uuid.UUID, course_id: str, user_id: str,
) -> Optional[PlatformCourse]:
    result = await db.execute(
        select(PlatformCourse).where(
            PlatformCourse.api_key_id         == api_key_id,
            PlatformCourse.platform_course_id == course_id,
            PlatformCourse.platform_user_id   == user_id,
        )
    )
    return result.scalar_one_or_none()


@dataclass
class ReadyCourse:
    """What the AI endpoints need: the course and the module to search."""
    platform_course_id: str
    platform_user_id:   str
    module_id:          uuid.UUID
    course_title:       str
    documents:          list[Document] = field(default_factory=list)   # published versions: the only ones searched

    @property
    def document_ids(self) -> list[str]:
        return [str(d.id) for d in self.documents]


async def _published_documents(db: AsyncSession, module_id: uuid.UUID) -> list[Document]:
    """
    The module's current, fully indexed documents. A version still being written is not listed until it is complete, so a
    search never mixes two versions of the same content.
    """
    docs = (await db.execute(
        select(Document)
        .join(ModuleDocument, ModuleDocument.document_id == Document.id)
        .where(ModuleDocument.module_id == module_id, ModuleDocument.is_latest == True,  # noqa: E712
               Document.status == "indexed")
    )).scalars().all()
    # An uploaded file is re-indexed in place, so it is left out while that runs
    replacing = {d.document_id for d in (await db.execute(
        select(PlatformDocument).where(PlatformDocument.module_id == module_id, PlatformDocument.status == "indexing")
    )).scalars().all()}
    return [d for d in docs if d.id not in replacing]


def _course_content(documents: list[Document]) -> Optional[Document]:
    return next((d for d in documents if d.filename == COURSE_CONTENT_FILENAME), None)


def _topic_error(message: str, topics: list[str]) -> HTTPException:
    return HTTPException(422, {"code": "topic_unavailable", "message": message, "topics": topics})


def _topic_ranges(course: ReadyCourse, topic: Optional[str], topics: Topics) -> Optional[list[tuple[str, int, int]]]:
    """
    Chunk ranges of the selected lectures, or None to search the whole course. A selection that cannot be honoured is
    refused here, before anything is reserved or generated: silently answering from other lectures would be wrong.
    """
    content = _course_content(course.documents)
    mapped  = ((content.doc_metadata or {}).get("topics") or []) if content else []

    def matching(ref):
        return [t for t in mapped if t["section"] == ref.section.strip()
                and (ref.lecture is None or t["lecture"] == ref.lecture.strip())]

    if topics:
        chosen, missing = [], []
        for ref in topics:
            found = [t for t in matching(ref) if t["chunks"]]
            chosen += found
            if not found:
                missing.append(ref.lecture or ref.section)
        if missing:
            known = all(matching(ref) for ref in topics) or not content
            raise _topic_error("No study material yet for: " + "; ".join(missing) if known else
                               "The course materials have changed. Refresh the page and choose your topics again.", missing)
    else:
        # Clients that only send text: an exact lecture or chapter title selects it, anything else stays a search phrase
        name   = (topic or "").strip()
        chosen = [t for t in mapped if t["chunks"] and name and name in (t["lecture"], t["section"])]
        if not chosen:
            return None
    return list(dict.fromkeys((str(content.id), *t["chunks"]) for t in chosen))


async def _get_ready_course(
    db: AsyncSession, identity: PlatformIdentity, course_id: OptionalId, user_id: OptionalId,
) -> ReadyCourse:
    """
    A course is ready for AI when this user's course content is indexed, OR when the course has
    at least one indexed uploaded document (platforms may upload materials without ever calling
    /courses/ingest, and students need no PlatformCourse row of their own to use them).
    """
    course_id, user_id = identity.scope(course_id, user_id)
    pc = await _find_platform_course(db, identity.api_key.id, course_id, user_id)
    if pc and pc.status == "ready" and pc.module_id:
        module_id, title = pc.module_id, pc.course_title
    else:
        doc_result = await db.execute(
            select(PlatformDocument)
            .where(
                PlatformDocument.api_key_id         == identity.api_key.id,
                PlatformDocument.platform_course_id == course_id,
                PlatformDocument.status             == "ready",
                PlatformDocument.module_id.is_not(None),
            )
            .limit(1)
        )
        ready_doc = doc_result.scalars().first()
        module_id = ready_doc.module_id if ready_doc else None
        title     = pc.course_title if pc else f"Course {course_id}"
    for candidate in filter(None, dict.fromkeys((module_id, pc.module_id if pc else None))):
        documents = await _published_documents(db, candidate)
        if not _course_content(documents):   # an earlier version keeps serving while (or if) an update is incomplete
            await _require_complete(db, candidate)
        if module_id and documents:
            return ReadyCourse(course_id, user_id, module_id, title, documents)

    raise HTTPException(
        status_code=400,
        detail=(
            f"Course not ready for AI. Status: {pc.status if pc else 'not_found'}. "
            "Call /api/v1/courses/ingest or upload course materials first."
        ),
    )


async def _xact_lock(db: AsyncSession, key: str) -> None:
    """
    Transaction-scoped Postgres advisory lock (released on commit/rollback). Serialises
    concurrent first-time creation of the same course/user — e.g. a panel's parallel initial
    requests — which would otherwise race on unique constraints or split a course across modules.
    """
    await db.execute(text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": key})


async def _shared_module(db: AsyncSession, api_key_id: uuid.UUID, course_id: str) -> Optional[Module]:
    """The course's shared module: the one linked from its earliest PlatformCourse row."""
    result = await db.execute(
        select(Module)
        .join(PlatformCourse, PlatformCourse.module_id == Module.id)
        .where(
            PlatformCourse.api_key_id         == api_key_id,
            PlatformCourse.platform_course_id == course_id,
        )
        .order_by(PlatformCourse.created_at)
        .limit(1)
    )
    return result.scalars().first()


async def _platform_user(db: AsyncSession, platform: str, user_id: str) -> User:
    """Synthetic StudyMind user for a platform user (owns modules/documents; never logs in)."""
    email  = platform_user_email(platform, user_id)
    await _xact_lock(db, f"platform_user:{email}")
    result = await db.execute(select(User).where(User.email == email))
    user   = result.scalar_one_or_none()
    if not user:
        user = User(
            id=uuid.uuid4(),
            email=email,
            full_name=f"{platform} user {user_id}"[:255],
            role="student",
            password_hash="!",  # unusable
            is_active=True,
            is_verified=True,
        )
        db.add(user)
        await db.flush()
    return user


async def get_or_create_module(
    db:          AsyncSession,
    api_key:     ApiKey,
    course_id:   str,
    user_id:     str,
    title:       Optional[str] = None,
    description: Optional[str] = None,
    *, defer_commit: bool = False,
) -> tuple[PlatformCourse, Module]:
    """
    Find or create this user's PlatformCourse and the course's shared Module.
    `title`/`description` update the course metadata when given (course ingest);
    callers without course metadata (document upload) pass None to leave it unchanged.
    """
    # Always lock the course before the user (see _platform_user) — consistent order, no deadlock
    await _xact_lock(db, f"platform_course:{api_key.id}:{course_id}")
    platform_course = await _find_platform_course(db, api_key.id, course_id, user_id)

    module = None
    if platform_course and platform_course.module_id:
        module = await db.get(Module, platform_course.module_id)
    if module is None:
        module = await _shared_module(db, api_key.id, course_id)

    if module is None:
        owner  = await _platform_user(db, api_key.platform, user_id)
        module = Module(
            id=uuid.uuid4(),
            title=title or f"Course {course_id}",
            description=description,
            course_code=f"{api_key.platform[:3]}{course_id[:6]}".upper(),
            owner_id=owner.id,
            access_type="class",
            status="active",
            module_metadata={
                "source":             "platform",
                "platform":           api_key.platform,
                "platform_course_id": course_id,
            },
        )
        db.add(module)
        await db.flush()

    if title is not None:
        module.title       = title
        module.description = description

    if platform_course is None:
        platform_course = PlatformCourse(
            id=uuid.uuid4(),
            api_key_id=api_key.id,
            platform_course_id=course_id,
            platform_user_id=user_id,
            module_id=module.id,
            course_title=title or module.title,
            course_description=description,
            status="pending",
        )
        db.add(platform_course)
    else:
        platform_course.module_id = module.id
        if title is not None:
            platform_course.course_title       = title
            platform_course.course_description = description

    if defer_commit:
        await db.flush()
    else:
        await db.commit()
    return platform_course, module


async def ingest_into_module(
    db:      AsyncSession,
    module:  Module,
    doc:     Document,
    content: bytes,
    version: int,
    segments: Optional[list[dict]] = None,
) -> dict:
    """
    Index `content` as `doc` (class material) in `module`: embeds into Typesense, replaces the
    doc's DocumentChunk rows and updates its status. Typesense chunk ids are
    `{doc.id}__{idx}`, so re-indexing a doc upserts in place; callers remove leftover chunks of
    the previous version afterwards. Caller commits.
    """
    result = await run_in_threadpool(
        get_ingestor().ingest,
        doc.filename,
        content,
        str(doc.id),
        module_id=str(module.id),
        course_code=module.course_code or "",
        visibility="class",
        doc_version=version,
        lecturer_id=str(module.owner_id),
        **({"segments": segments} if segments else {}),
    )

    await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
    for chunk in result["chunks"]:
        db.add(DocumentChunk(
            id=uuid.uuid4(),
            document_id=doc.id,
            typesense_id=chunk["typesense_id"],
            chunk_index=chunk["chunk_index"],
            content=chunk["content"],
            token_count=chunk["token_count"],
            chunk_metadata=chunk["chunk_metadata"],
        ))
    doc.status        = result["status"]
    doc.chunk_count   = result["chunk_count"]
    doc.error_message = result["error"]
    doc.indexed_at    = result["indexed_at"]
    return result


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def course_digest(course_text: str) -> str:
    """Identifies the content AND how it is split: courses indexed before lecture-level splitting are re-indexed once."""
    return content_hash("lecture-segments-v1\n" + course_text)


async def _latest_course_content(db: AsyncSession, module_id: uuid.UUID) -> Optional[tuple[ModuleDocument, Document]]:
    result = await db.execute(
        select(ModuleDocument, Document)
        .join(Document, Document.id == ModuleDocument.document_id)
        .where(
            ModuleDocument.module_id == module_id,
            Document.filename == COURSE_CONTENT_FILENAME,
            ModuleDocument.is_latest == True,  # noqa: E712
        )
        .order_by(ModuleDocument.created_at.desc())
        .limit(1)
    )
    row = result.first()
    return (row[0], row[1]) if row else None


# The existing module is unique per integration/course. Its durable claim stores
# only a digest, a stable document id and a deadline, never the course text.
CLAIM_SECONDS = 120
RETRY_SECONDS = 300   # after a failed update of a course that still has a usable version
NO_CONTENT = "no_content"
COURSE_ERRORS = {
    NO_CONTENT:     "This course has no lesson text to study from yet. Add descriptions to its lessons or upload materials.",
    "index_failed": "The course materials could not be prepared. Try again.",
    "interrupted":  "Preparing the course materials was interrupted. Try again.",
}


def _claim(module):
    return (module.module_metadata or {}).get("course_index", {}) if module else {}


async def _require_complete(db, module_id):
    claim = _claim(await db.get(Module, module_id))
    if claim.get("active") or (claim.get("failed") and claim.get("code") != NO_CONTENT):
        raise HTTPException(409, "Course preparation incomplete")


def _set_claim(module, claim):
    metadata = dict(module.module_metadata or {})
    metadata["course_index"] = claim
    module.module_metadata = metadata


async def _worker_lock(db, module_id):
    # Different from the short registration lock: students can join during embedding.
    return await db.scalar(text("SELECT pg_try_advisory_xact_lock(hashtext(:key))"),
                           {"key": f"course_worker:{module_id}"})


async def _finish(db, module, pc, digest, result):
    await _xact_lock(db, f"platform_course:{pc.api_key_id}:{pc.platform_course_id}")
    await db.refresh(module)
    claim = _claim(module)
    if claim.get("digest") != digest or not claim.get("active"):
        raise RuntimeError("Index claim superseded")
    ready = result["status"] == "indexed"
    _set_claim(module, {**claim, "active": False, "failed": not ready, "code": None if ready else result.get("code", "index_failed"),
                        "failed_at": None if ready else datetime.now(timezone.utc).timestamp()})
    await db.execute(update(PlatformCourse).where(
        PlatformCourse.api_key_id == pc.api_key_id,
        PlatformCourse.platform_course_id == pc.platform_course_id,
        PlatformCourse.module_id == module.id,
        # A failed update leaves students of the published version as they are
        PlatformCourse.status.in_(["indexing", "ready"] if ready else ["indexing"]),
    ).values(status="ready" if ready else "failed",
             indexed_at=datetime.now(timezone.utc) if ready else None,
             chunk_count=result.get("chunk_count", 0) if ready else 0,
             error_message=None if ready else result.get("error", "Indexing interrupted")))
    await db.commit()


async def index_course_content(platform_course_id: uuid.UUID, course_text: str,
                               segments: Optional[list[dict]] = None, outline: Optional[list[dict]] = None) -> None:
    digest = course_digest(course_text)
    async with AsyncSessionLocal() as db:
        pc = await db.get(PlatformCourse, platform_course_id)
        if not pc or not pc.module_id or not await _worker_lock(db, pc.module_id):
            return
        module = await db.get(Module, pc.module_id)
        claim = _claim(module)
        if not claim.get("active") or claim["digest"] != digest:
            return
        # The transaction lock fences live workers even after the queue deadline.
        # A dead connection releases it. Retry reuses the document/chunk IDs.
        prev = await _latest_course_content(db, module.id)
        version = prev[0].version + 1 if prev else 1
        content = course_text.encode("utf-8")
        doc = Document(id=uuid.UUID(claim["document"]), owner_id=module.owner_id,
                       filename=COURSE_CONTENT_FILENAME, file_type="txt",
                       file_size_bytes=len(content), visibility="class", status="pending",
                       doc_metadata={"source": "platform", "platform_course_id": pc.platform_course_id,
                                     "content_hash": digest})
        try:
            db.add(doc)
            await db.flush()
            result = await ingest_into_module(db, module, doc, content, version, segments)
            if result["status"] != "indexed":
                await db.delete(doc)
                await _finish(db, module, pc, digest, result)
                return
            await run_in_threadpool(verify_course_chunks, get_typesense_client(), str(module.id),
                                    str(doc.id), {c["typesense_id"] for c in result["chunks"]})
            db.add(ModuleDocument(id=uuid.uuid4(), module_id=module.id, document_id=doc.id,
                                  uploaded_by=module.owner_id, version=version, is_latest=True,
                                  visibility="class"))
            doc.doc_metadata = {**doc.doc_metadata, "topics": _topic_map(outline or [], result["chunks"])}
            if prev:
                prev[0].is_latest = False
            await _finish(db, module, pc, digest, result)   # commits: every search now uses the new version
            if prev:
                await _drop_chunks(prev[1].id)
        except Exception:
            await db.rollback()
            log.error("platform_course_index_failed", platform_course_id=str(platform_course_id))
            # No ownership after rollback. Only an expired, unlocked claim may
            # be reclaimed by a subsequent status check or ingest request.


async def _drop_chunks(document_id) -> None:
    """Remove a retired version from search. Best effort: retired versions are never searched, whether removed or not."""
    try:
        await run_in_threadpool(delete_document_chunks, get_typesense_client(), str(document_id))
    except Exception as e:
        log.warning("retired_chunks_delete_failed", document_id=str(document_id), error_type=type(e).__name__)


async def _recover_abandoned(db, pc):
    if not pc.module_id:
        return
    module = await db.get(Module, pc.module_id)
    claim = _claim(module)
    if claim.get("active") and claim["until"] <= datetime.now(timezone.utc).timestamp():
        if await _worker_lock(db, module.id):
            await db.refresh(module)
            if _claim(module) == claim:
                await _finish(db, module, pc, claim["digest"], {"status": "failed", "code": "interrupted"})
                await db.refresh(pc)


# ── Platform chat persistence ──────────────────────────────────────────────
# One ChatSession per (platform user, course module), owned by the synthetic platform
# User — the existing chat schema, no platform-specific columns needed.

async def _course_module_ids(
    db: AsyncSession, api_key_id: uuid.UUID, course_id: str, user_id: str,
) -> list[uuid.UUID]:
    """Every module this course's content may live in (normally just the shared one)."""
    ids: list[uuid.UUID] = []
    pc = await _find_platform_course(db, api_key_id, course_id, user_id)
    if pc and pc.module_id:
        ids.append(pc.module_id)
    shared = await _shared_module(db, api_key_id, course_id)
    if shared:
        ids.append(shared.id)
    doc_modules = await db.execute(
        select(PlatformDocument.module_id).where(
            PlatformDocument.api_key_id         == api_key_id,
            PlatformDocument.platform_course_id == course_id,
            PlatformDocument.module_id.is_not(None),
        ).distinct()
    )
    ids.extend(doc_modules.scalars().all())
    return list(dict.fromkeys(ids))


async def _latest_chat_session(
    db: AsyncSession, identity: PlatformIdentity, course_id: str, user_id: str,
    owner_id: uuid.UUID, module_ids: list[uuid.UUID],
) -> Optional[ChatSession]:
    if not module_ids:
        return None
    result = await db.execute(
        _owned_chats(identity, course_id, user_id, owner_id, module_ids)
        .where(
            ChatSession.is_active == True,  # noqa: E712
        )
        .order_by(ChatSession.updated_at.desc())
        .limit(1)
    )
    return result.scalars().first()


async def _get_or_create_chat_session(
    db: AsyncSession, identity: PlatformIdentity, course: ReadyCourse,
) -> ChatSession:
    owner = await _platform_user(db, identity.api_key.platform, course.platform_user_id)
    await _xact_lock(db, f"platform_chat:{owner.id}:{course.module_id}")
    session = await _latest_chat_session(
        db, identity, course.platform_course_id, course.platform_user_id, owner.id, [course.module_id],
    )
    if session is None:
        session = ChatSession(
            id=uuid.uuid4(),
            user_id=owner.id,
            module_id=course.module_id,
            title=f"{course.course_title}"[:255],
            session_metadata={
                "source":             "platform",
                "api_key_id":         str(identity.api_key.id),
                "platform_course_id": course.platform_course_id,
                "platform_user_id":   course.platform_user_id,
            },
        )
        db.add(session)
        await db.flush()
    return session


async def _saved_scope(db, identity, course_id, user_id):
    course_id, user_id = identity.scope(course_id, user_id)
    owner = await db.scalar(select(User.id).where(
        User.email == platform_user_email(identity.api_key.platform, user_id),
    ))
    modules = await _course_module_ids(db, identity.api_key.id, course_id, user_id)
    return course_id, user_id, owner, modules


def _owned_records(model, owner, modules):
    return select(model).where(model.user_id == owner, model.module_id.in_(modules))


def _owned_chats(identity, course_id, user_id, owner, modules):
    return _owned_records(ChatSession, owner, modules).where(
        ChatSession.session_metadata.contains({
            "source": "platform", "api_key_id": str(identity.api_key.id),
            "platform_course_id": course_id, "platform_user_id": user_id,
        }),
    )


async def _record_or_404(db, query):
    record = await db.scalar(query)
    if record is None:
        raise HTTPException(status_code=404, detail="Record not found")
    return record


async def _recent_turns(db: AsyncSession, session_id: uuid.UUID, turns: int) -> list[dict]:
    """The last `turns` Q&A pairs, oldest first — conversation context for the model."""
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(turns * 2)
    )
    return [{"role": m.role, "content": m.content} for m in reversed(result.scalars().all())]


# ── Endpoints ──────────────────────────────────────────────────────────────

@router.post("/auth/session", status_code=201)
async def create_session(
    req:     CreateSessionRequest,
    http_response: Response,
    db:      AsyncSession = Depends(get_db),
    api_key: ApiKey = Depends(get_api_key),  # API key only — session tokens can't mint tokens
):
    """
    Exchange an API key for a short-lived session token scoped to one course + user.
    Call this SERVER-SIDE in the host app and pass only the session token to the browser.
    """
    pc = await _find_platform_course(db, api_key.id, req.course_id, req.user_id)

    policy = None
    if req.usage_policy is not None:   # invalid policies raise — no token is minted
        policy = await usage.attach_policy(
            db, api_key, policy_type=req.usage_policy.type, external_ref=req.usage_policy.pass_id,
            expires_at=req.usage_policy.expires_at, user_id=req.user_id, user_role=req.user_role,
        )

    full_token, token_hash = generate_session_token()
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=req.expires_in)
    if policy is not None and policy.expires_at < expires_at:
        expires_at = policy.expires_at   # a pass token never outlives its pass

    token_id = uuid.uuid4()
    db.add(SessionToken(
        id=token_id,
        token_hash=token_hash,
        api_key_id=api_key.id,
        course_id=req.course_id,
        user_id=req.user_id,
        user_role=req.user_role,
        module_id=pc.module_id if pc else None,
        expires_at=expires_at,
    ))
    if policy is not None:
        await db.flush()
        db.add(SessionTokenPolicy(session_token_id=token_id, policy_id=policy.id))
    await db.commit()

    http_response.headers["X-Generation-Contract"] = "operation-v1"
    http_response.headers["X-Quiz-Contract"] = "server-grade-v1"
    response = {
        "session_token": full_token,
        "expires_in":    req.expires_in,
        "expires_at":    expires_at.isoformat(),
        "course_id":     req.course_id,
        "user_id":       req.user_id,
        "course_status": pc.status if pc else "not_found",
    }
    if policy is not None:   # additive: only pass sessions get these fields
        response["expires_in"]   = max(0, int((expires_at - datetime.now(timezone.utc)).total_seconds()))
        response["usage_policy"] = await usage.policy_status(db, policy, include_budget=False)
    return response


@router.post("/courses/ingest", status_code=202)
async def ingest_course(
    req:              IngestCourseRequest,
    background_tasks: BackgroundTasks,
    db:               AsyncSession = Depends(get_db),
    identity:         PlatformIdentity = Depends(get_platform_identity),
):
    """
    Ingest (or re-ingest) a platform course. Creates a StudyMind module and indexes
    the course content in the background. Poll /api/v1/courses/status for progress.
    With a session token, only the token's own course can be ingested.
    """
    course_id, user_id = identity.scope(req.course_id, req.user_id)
    platform_course, module = await get_or_create_module(
        db, identity.api_key, course_id, user_id, req.title, req.description, defer_commit=True,
    )

    course_text = build_course_text(req)
    segments    = course_segments(req)
    digest      = course_digest(course_text)
    now         = datetime.now(timezone.utc).timestamp()
    documents   = await _published_documents(db, module.id)
    published   = _course_content(documents)

    async def respond(status: str, message: str, update: Optional[str] = None) -> dict:
        platform_course.status        = status
        platform_course.error_message = None
        if status == "ready":
            platform_course.chunk_count = published.chunk_count if published else 0
            platform_course.indexed_at  = (published.indexed_at if published else None) or datetime.now(timezone.utc)
        await db.commit()
        return {"module_id": str(module.id), "course_id": course_id, "status": status, "message": message,
                "update": update, "unavailable_topics": _unavailable(published)}

    claim = _claim(module)
    if claim.get("active"):
        expired = claim["until"] <= now and await _worker_lock(db, module.id)
        if not expired:
            if published:
                return await respond("ready", "Newer course content is being indexed.", "indexing")
            if claim["digest"] != digest:
                raise HTTPException(status_code=409, detail="A different course version is being prepared")
            return await respond("indexing", "Joined course preparation.")
        if claim["digest"] != digest:
            await _finish(db, module, platform_course, claim["digest"], {"status": "failed", "code": "interrupted"})
            if published:
                return await respond("ready", "An interrupted update was cleared. Retry preparation.", "failed")
            raise HTTPException(status_code=409, detail="Previous version expired. Retry preparation.")

    if not segments:
        # Nothing to teach from: never "ready" on titles alone. Uploaded materials still make the course usable.
        if published and not req.sections:
            return await respond("ready", "No outline was sent, so the current materials were kept.")
        _set_claim(module, {"active": False, "failed": True, "code": NO_CONTENT, "digest": digest,
                            "document": str(uuid.uuid4()), "until": now})
        retired, published = published, None
        if retired:   # the lesson text was removed from the course, so stop serving it
            await db.execute(update(ModuleDocument).where(
                ModuleDocument.module_id == module.id, ModuleDocument.document_id == retired.id,
            ).values(is_latest=False))
        usable = any(d is not retired for d in documents)
        await db.execute(update(PlatformCourse).where(
            PlatformCourse.module_id == module.id, PlatformCourse.api_key_id == identity.api_key.id,
            PlatformCourse.platform_course_id == course_id,
        ).values(status="ready" if usable else "failed", chunk_count=0))
        response = await respond("ready" if usable else "failed",
                                 "Uploaded materials only." if usable else COURSE_ERRORS[NO_CONTENT])
        if retired:
            await _drop_chunks(retired.id)
        return {**response, "error_code": None if usable else NO_CONTENT}

    # The module is shared by the whole course: if another user already indexed identical
    # content, this user is ready immediately — no re-embedding
    if published and (published.doc_metadata or {}).get("content_hash") == digest:
        if claim.get("failed"):   # an update failed and was then undone
            _set_claim(module, {**claim, "failed": False, "code": None})
        return await respond("ready", "Course content already indexed.")
    if (published and claim.get("failed") and claim.get("digest") == digest
            and now - (claim.get("failed_at") or 0) < RETRY_SECONDS and claim.get("code") == "index_failed"):
        return await respond("ready", "The latest update could not be indexed yet.", "failed")

    # A failed worker may have written search chunks before rollback.
    # Never remove a committed version here. The registration lock serializes cleanup.
    if claim and claim["digest"] != digest and not await db.get(Document, uuid.UUID(claim["document"])):
        await run_in_threadpool(delete_document_chunks, get_typesense_client(), claim["document"])
    document = str(uuid.uuid4())
    if claim.get("digest") == digest and not await db.get(Document, uuid.UUID(claim["document"])):
        document = claim["document"]
    _set_claim(module, {"active": True, "digest": digest, "document": document,
                        "until": now + CLAIM_SECONDS})
    if published:   # everyone keeps using the published version until the new one is complete
        response = await respond("ready", "Newer course content is being indexed.", "indexing")
    else:
        response = await respond("indexing", "Course content is being indexed. Use /api/v1/courses/status to check.")

    background_tasks.add_task(index_course_content, platform_course.id, course_text, segments, course_outline(req))
    return response


def _unavailable(content: Optional[Document]) -> list[dict]:
    """Lectures a student can see but not select, because they have no study text."""
    return [{"section": t["section"], "lecture": t["lecture"]}
            for t in ((content.doc_metadata or {}).get("topics") or [] if content else []) if not t["chunks"]]


@router.get("/courses/status")
async def get_course_status(
    course_id: OptionalId = None,
    user_id:   OptionalId = None,
    db:        AsyncSession = Depends(get_db),
    identity:  PlatformIdentity = Depends(get_platform_identity),
):
    """Check indexing status of a course."""
    course_id, user_id = identity.scope(course_id, user_id)
    pc = await _find_platform_course(db, identity.api_key.id, course_id, user_id)
    if not pc:
        return {"status": "not_found", "message": "Course not ingested yet"}

    await _recover_abandoned(db, pc)
    claim   = _claim(await db.get(Module, pc.module_id)) if pc.module_id else {}
    content = _course_content(await _published_documents(db, pc.module_id)) if pc.module_id else None
    code    = (claim.get("code") or "index_failed") if pc.status == "failed" else None
    return {
        "status":      pc.status,
        "module_id":   str(pc.module_id) if pc.module_id else None,
        "chunk_count": pc.chunk_count,
        "indexed_at":  pc.indexed_at.isoformat() if pc.indexed_at else None,
        "error":       COURSE_ERRORS[code] if code else None,
        "error_code":  code,
        # Set while the published version keeps serving: newer content is on its way, or could not be indexed
        "update":      ("indexing" if claim.get("active") else "failed" if claim.get("failed") else None) if content else None,
        "unavailable_topics": _unavailable(content),
    }


def _owner_scope(identity, course, user):
    return content_hash(json.dumps([str(identity.api_key.id), course, user]))


def _retryable(status, job, event) -> bool:
    """
    The outcome is known and nothing was saved, so the same request may be sent again under a new operation ID.
    failed: the model was never called. rejected: it replied, but with nothing usable; the attempt went back to the
    student's allowance and its cost stays on the budget.
    """
    if status is None or job.result_id or status.state not in ("failed", "rejected"):
        return False
    return not job.event_id or bool(event and event.status == "released"
                                    and (status.state == "rejected" or event.cost_micro_usd == 0))


@router.get("/generations/{feature}")
async def generation_status(feature: Literal["chat", "quiz", "flashcards", "summary"],
                            course_id: OptionalId = None, user_id: OptionalId = None,
                            record_id: Optional[uuid.UUID] = None,
                            db: AsyncSession = Depends(get_db),
                            identity: PlatformIdentity = Depends(get_platform_identity)):
    course, user = identity.scope(course_id, user_id)
    query = (select(GenerationStatus, PlatformGeneration, UsageEvent)
             .join(PlatformGeneration, GenerationStatus.scope_key == PlatformGeneration.scope_key)
             .outerjoin(UsageEvent, UsageEvent.id == PlatformGeneration.event_id)
             .where(GenerationStatus.owner_scope == _owner_scope(identity, course, user),
                    GenerationStatus.feature == feature))
    if record_id:
        query = query.where((GenerationStatus.conversation_id == record_id) |
                            (PlatformGeneration.result_id == record_id))
    rows = await db.execute(query.order_by(GenerationStatus.created_at.desc()).limit(20))
    results = []
    for status, job, event in rows:
        settled = not job.event_id or (event and event.status == "committed")
        state = "uncertain"
        if job.result_id and settled:
            state = "completed"
        elif _retryable(status, job, event):
            state = status.state
        elif status.state == "processing" and datetime.now(timezone.utc) - status.created_at < timedelta(minutes=3):
            state = "processing"
        results.append({"state": state, "operation_id": status.operation_id,
                        "record_id": job.result_id or status.conversation_id, "created_at": status.created_at})
    return results


@asynccontextmanager
async def _guard(db, identity, feature, course, *, operation, topic=None):
    # Only a proven local initialisation failure BEFORE model/retrieval may be retried.
    scope = operation.scope_key if operation else None
    entered = False
    started = False
    try:
        async with usage.guard(db, identity, feature, course, topic=topic, operation=operation):
            entered = True
            if scope:
                from app.agents.llm_factory import get_llm, get_embed_model
                get_llm(single_attempt=True)
                get_embed_model()
            started = True
            yield
    except Exception as exc:
        from app.agents.ai_features import NoMaterialError, UnusableReplyError
        cause = exc.__cause__
        state = ("rejected" if isinstance(cause, UnusableReplyError) else
                 "failed" if not started or isinstance(cause, NoMaterialError) else "uncertain")
        if scope and entered:
            await db.rollback()
            await db.execute(update(GenerationStatus).where(GenerationStatus.scope_key == scope)
                             .values(state=state))
            await db.commit()
        if isinstance(exc, HTTPException) and state != "uncertain":
            exc.headers = {**(exc.headers or {}), "X-Generation-State": state}
        raise


async def _generation(db, identity, course, feature, req, key):
    if req.operation_id is not None and key != req.operation_id:
        raise HTTPException(409, "Missing or mismatched operation header")
    if key is None:
        return None  # pre-contract integrations
    scope = content_hash(json.dumps([str(identity.api_key.id), course.platform_course_id,
                                     course.platform_user_id, str(key)]))
    payload = req.model_dump(mode="json", exclude={"operation_id"})
    if payload.get("topics") is None:   # keep the fingerprints of requests made before topics existed
        payload.pop("topics", None)
    # Preserve the previous wire fingerprint while storing topics separately.
    if feature == "chat":
        topic = payload.pop("topic", None)
        if topic:
            payload["message"] = f"Topic: {topic}\n{payload['message']}"
    fingerprint = content_hash(json.dumps([feature, payload], sort_keys=True))
    owner = _owner_scope(identity, course.platform_course_id, course.platform_user_id)
    await _xact_lock(db, f"pending:{owner}:{fingerprint}")
    # Held until reserve commits both the fence and event (or an unrestricted fence).
    await _xact_lock(db, "generation:" + scope)
    previous = await db.get(PlatformGeneration, scope)
    if previous is None:
        # Session storage may have been cleared. A fresh UUID alone cannot
        # authorise repeating an unresolved invocation for this same learner.
        pending = await db.execute(
            select(GenerationStatus, PlatformGeneration, UsageEvent)
            .join(PlatformGeneration, GenerationStatus.scope_key == PlatformGeneration.scope_key)
            .outerjoin(UsageEvent, UsageEvent.id == PlatformGeneration.event_id)
            .where(GenerationStatus.owner_scope == owner, GenerationStatus.feature == feature,
                   PlatformGeneration.fingerprint == fingerprint, PlatformGeneration.result_id.is_(None))
        )
        for status, job, event in pending:
            if not _retryable(status, job, event):
                raise HTTPException(409, {"state": "uncertain", "operation_id": str(status.operation_id)})
        return PlatformGeneration(scope_key=scope, fingerprint=fingerprint, feature=feature,
                                  recovery=GenerationStatus(operation_id=key, feature=feature,
                                      owner_scope=owner))
    if previous.fingerprint != fingerprint:
        raise HTTPException(409, "Operation identifier already used for different input")
    event = await db.get(UsageEvent, previous.event_id) if previous.event_id else None
    settled = not previous.event_id or (event and event.status == "committed")
    # Never replay stored content: records might have been deleted or superseded.
    state = "saved" if previous.result_id and settled else "uncertain"
    if _retryable(await db.get(GenerationStatus, scope), previous, event):
        state = "failed"
    raise HTTPException(409, {"state": state, "operation_id": str(key)})


@router.post("/chat")
async def platform_chat(
    req:      ChatRequest,
    idempotency_key: Optional[uuid.UUID] = Header(default=None),
    db:       AsyncSession = Depends(get_db),
    identity: PlatformIdentity = Depends(get_platform_identity),
):
    """
    AI Tutor — answer a question scoped to a platform course. The conversation is stored
    per course + user (see /chat/history), and recent turns are sent as context.
    """
    course  = await _get_ready_course(db, identity, req.course_id, req.user_id)
    ranges  = _topic_ranges(course, req.topic, req.topics)
    selected = None
    if req.session_id is not None:
        scope = await _saved_scope(db, identity, req.course_id, req.user_id)
        selected = await _record_or_404(db, _owned_chats(identity, *scope).where(ChatSession.id == req.session_id))
    # Pass sessions only: reserves today's allowance first; no-op for every other session
    operation = await _generation(db, identity, course, "chat", req, idempotency_key)
    async with _guard(db, identity, "chat", course.platform_course_id, operation=operation):
        session = selected or await _get_or_create_chat_session(db, identity, course)
        history = await _recent_turns(db, session.id, CHAT_HISTORY_TURNS)

        if not history:
            session.title = " ".join(req.message.split())[:90] or course.course_title[:90]
        if operation:
            operation.recovery.conversation_id = session.id
        # Store the scope of the latest turn, including a return to whole-course study.
        if req.topic or (session.session_metadata or {}).get("topic"):
            session.session_metadata = {**(session.session_metadata or {}), "topic": req.topic or None}
        db.add(ChatMessage(session_id=session.id, role="user", content=req.message))
        await db.commit()  # save the question (and release locks) before the slow LLM call

        from app.agents.rag_pipeline import get_pipeline
        result = await run_in_threadpool(
            get_pipeline().query,
            question=f"Topic: {req.topic}\n{req.message}" if req.topic else req.message,
            history=history,
            module_id=str(course.module_id),
            scope_mode="everything",
            complexity=req.complexity,
            # Broad questions about the course/material should still get an answer from its content
            fallback_top_k=4,
            chunk_ranges=ranges,
            document_ids=course.document_ids,
        )

    db.add(ChatMessage(
        session_id=session.id,
        role="assistant",
        content=result["answer"],
        sources=[s.model_dump() for s in result["sources"]],
        latency_ms=result.get("latency_ms"),
        token_count=result.get("token_count"),
    ))
    session.updated_at = datetime.now(timezone.utc)
    if operation is not None:
        operation.result_id = session.id
    await db.commit()

    return {
        "answer":           result["answer"],
        "sources":          result["sources"],
        "no_content_found": result["no_content_found"],
        "session_id":       str(session.id),
    }


@router.post("/chat/new")
async def new_chat_session(
    req:      NewChatRequest,
    db:       AsyncSession = Depends(get_db),
    identity: PlatformIdentity = Depends(get_platform_identity),
):
    """
    Start a fresh conversation: closes (is_active=False) the user's current chat session for
    this course. Messages are kept in the database; the next /chat creates a new session and
    /chat/history returns nothing until then.
    """
    course_id, user_id = identity.scope(req.course_id, req.user_id)
    owner = (await db.execute(
        select(User).where(User.email == platform_user_email(identity.api_key.platform, user_id))
    )).scalar_one_or_none()

    closed = 0
    if owner:
        module_ids = await _course_module_ids(db, identity.api_key.id, course_id, user_id)
        if module_ids:
            result = await db.execute(
                    _owned_chats(identity, course_id, user_id, owner.id, module_ids).where(
                    ChatSession.is_active == True,  # noqa: E712
                )
            )
            for session in result.scalars().all():
                session.is_active = False
                closed += 1
            await db.commit()

    return {"success": True, "closed_sessions": closed, "message": "New chat session started"}


@router.get("/chat/history")
async def get_chat_history(
    course_id: OptionalId = None,
    user_id:   OptionalId = None,
    limit:     int = Query(default=50, ge=1, le=200),
    db:        AsyncSession = Depends(get_db),
    identity:  PlatformIdentity = Depends(get_platform_identity),
):
    """
    The user's saved conversation for a course (latest `limit` messages, oldest first),
    so the panel can restore it after a reload or a new login. Empty if none yet.
    """
    course_id, user_id = identity.scope(course_id, user_id)

    owner = (await db.execute(
        select(User).where(User.email == platform_user_email(identity.api_key.platform, user_id))
    )).scalar_one_or_none()
    session = None
    if owner:
        module_ids = await _course_module_ids(db, identity.api_key.id, course_id, user_id)
        session = await _latest_chat_session(db, identity, course_id, user_id, owner.id, module_ids)
    if session is None:
        return {"session_id": None, "messages": []}

    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session.id)
        .order_by(ChatMessage.created_at.desc())
        .limit(limit)
    )
    messages = list(reversed(result.scalars().all()))
    return {
        "session_id": str(session.id),
        "messages": [{
            "id":        str(m.id),
            "role":      m.role,
            "content":   _display_message(m),
            "sources":   m.sources or [],
            "timestamp": m.created_at.isoformat(),
        } for m in messages],
    }


@router.post("/quiz/generate")
async def platform_generate_quiz(
    req:      QuizRequest,
    origin: Optional[str] = Header(default=None),
    quiz_contract: Optional[str] = Header(default=None, alias="X-Quiz-Contract"),
    idempotency_key: Optional[uuid.UUID] = Header(default=None),
    db:       AsyncSession = Depends(get_db),
    identity: PlatformIdentity = Depends(get_platform_identity),
):
    """Reject cached browser clients before reserving usage. Origin is not authentication."""
    if origin and quiz_contract != "server-grade-v1":
        raise HTTPException(status_code=409, detail="Quiz updated. Refresh the course page to continue.")
    pc = await _get_ready_course(db, identity, req.course_id, req.user_id)

    ranges = _topic_ranges(pc, req.topic, req.topics)
    from app.agents.ai_features import generate_quiz
    operation = await _generation(db, identity, pc, "quiz", req, idempotency_key)
    async with _guard(db, identity, "quiz", pc.platform_course_id, topic=req.topic, operation=operation):
        try:
            questions = await run_in_threadpool(
                generate_quiz,
                module_id=str(pc.module_id),
                question_count=req.question_count,
                question_type=req.question_type,
                title=pc.course_title,
                topic=req.topic,
                complexity=req.complexity,
                chunk_ranges=ranges,
                document_ids=pc.document_ids,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e

    owner = await _platform_user(db, identity.api_key.platform, pc.platform_user_id)
    attempt = QuizAttempt(
        id=uuid.uuid4(), user_id=owner.id, module_id=pc.module_id, title=pc.course_title[:255],
        question_type=req.question_type, question_count=len(questions), status="generated",
        questions=[QuizQuestion(
            position=index, question=q["question"], options=q.get("options", []),
            correct_answer=q["correct_answer"], explanation=q.get("explanation") or "",
        ) for index, q in enumerate(questions, 1)],
    )
    scope = _new_scope("quiz", attempt.id, pc, req, req.question_count, len(questions))
    db.add(attempt)
    db.add(scope)
    await db.flush()
    payload = _quiz_payload(attempt, scope)
    if operation is not None:
        operation.result_id = attempt.id
    await db.commit()
    return {"course_id": pc.platform_course_id, "count": len(questions), **payload}


@router.post("/flashcards/generate")
async def platform_generate_flashcards(
    req:      FlashcardsRequest,
    idempotency_key: Optional[uuid.UUID] = Header(default=None),
    db:       AsyncSession = Depends(get_db),
    identity: PlatformIdentity = Depends(get_platform_identity),
):
    """Generate flashcards for a platform course."""
    pc = await _get_ready_course(db, identity, req.course_id, req.user_id)

    ranges = _topic_ranges(pc, req.topic, req.topics)
    from app.agents.ai_features import generate_flashcards
    operation = await _generation(db, identity, pc, "flashcards", req, idempotency_key)
    async with _guard(db, identity, "flashcards", pc.platform_course_id, topic=req.topic, operation=operation):
        try:
            cards = await run_in_threadpool(
                generate_flashcards,
                module_id=str(pc.module_id),
                max_cards=req.max_cards,
                topic=req.topic,
                complexity=req.complexity,
                chunk_ranges=ranges,
                document_ids=pc.document_ids,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e

    owner = await _platform_user(db, identity.api_key.platform, pc.platform_user_id)
    deck = FlashcardDeck(
        id=uuid.uuid4(), user_id=owner.id, module_id=pc.module_id, title=pc.course_title[:255],
        card_count=len(cards), mastered_count=0,
        cards=[Flashcard(position=index, front=c["front"], back=c["back"], status="new")
               for index, c in enumerate(cards, 1)],
    )
    scope = _new_scope("flashcards", deck.id, pc, req, req.max_cards, len(cards))
    db.add(deck)
    db.add(scope)
    await db.flush()
    payload = _deck_payload(deck, scope)
    if operation is not None:
        operation.result_id = deck.id
    await db.commit()
    return {"course_id": pc.platform_course_id, "count": len(cards), **payload}


@router.post("/summarise")
async def platform_summarise(
    req:      SummaryRequest,
    idempotency_key: Optional[uuid.UUID] = Header(default=None),
    db:       AsyncSession = Depends(get_db),
    identity: PlatformIdentity = Depends(get_platform_identity),
):
    """
    Generate a Markdown summary for a platform course. The latest summary per
    course + user + topic is saved (see GET /summary) and replaced on regeneration.
    """
    pc = await _get_ready_course(db, identity, req.course_id, req.user_id)

    ranges = _topic_ranges(pc, req.topic, req.topics)
    from app.agents.ai_features import generate_summary
    operation = await _generation(db, identity, pc, "summary", req, idempotency_key)
    async with _guard(db, identity, "summary", pc.platform_course_id, topic=req.topic, operation=operation):
        try:
            summary, _chunk_count = await run_in_threadpool(
                generate_summary,
                module_id=str(pc.module_id),
                scope="module",
                topic=req.topic,
                complexity=req.complexity,
                chunk_ranges=ranges,
                document_ids=pc.document_ids,
            )
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e)) from e

    saved = await _save_summary(db, identity, pc, (req.topic or "").strip(), req.complexity, summary, operation)
    return {"course_id": pc.platform_course_id, **_summary_payload(saved)}


async def _save_summary(
    db: AsyncSession, identity: PlatformIdentity, course: ReadyCourse,
    topic: str, complexity: str, content: str, operation=None,
) -> PlatformSummary:
    """Upsert the latest summary for course + user + topic ('' = all content)."""
    api_key_id = identity.api_key.id
    await _xact_lock(db, f"platform_summary:{api_key_id}:{course.platform_course_id}:{course.platform_user_id}:{topic}")
    result = await db.execute(
        select(PlatformSummary).where(
            PlatformSummary.api_key_id == api_key_id,
            PlatformSummary.course_id  == course.platform_course_id,
            PlatformSummary.user_id    == course.platform_user_id,
            PlatformSummary.topic      == topic,
        )
    )
    row = result.scalar_one_or_none()
    now = datetime.now(timezone.utc)
    if row is None:
        row = PlatformSummary(
            id=uuid.uuid4(), api_key_id=api_key_id, course_id=course.platform_course_id,
            user_id=course.platform_user_id, topic=topic,
        )
        db.add(row)
    row.content    = content
    row.complexity = complexity
    row.created_at = now
    if operation is not None:
        operation.result_id = row.id
    await db.commit()
    return row


def _summary_payload(row: Optional[PlatformSummary]) -> dict:
    return {
        **({"id": str(row.id), "content": row.content} if row else {}),
        "summary":    row.content if row else None,
        "topic":      (row.topic or None) if row else None,   # '' → null = all content
        "complexity": row.complexity if row else None,
        "created_at": row.created_at.isoformat() if row and row.created_at else None,
    }


@router.delete("/summary")
async def delete_summary(
    course_id: OptionalId = None,
    user_id:   OptionalId = None,
    topic:     Optional[str] = Query(default=None, description="Omit to delete all of this user's summaries for the course"),
    db:        AsyncSession = Depends(get_db),
    identity:  PlatformIdentity = Depends(get_platform_identity),
):
    """Delete the user's saved summary for `topic` ('' = all content), or all of them."""
    course_id, user_id = identity.scope(course_id, user_id)
    stmt = delete(PlatformSummary).where(
        PlatformSummary.api_key_id == identity.api_key.id,
        PlatformSummary.course_id  == course_id,
        PlatformSummary.user_id    == user_id,
    )
    if topic is not None:
        stmt = stmt.where(PlatformSummary.topic == topic.strip())
    result = await db.execute(stmt)
    await db.commit()
    return {"deleted": result.rowcount or 0}


@router.get("/summary")
async def get_summary(
    course_id: OptionalId = None,
    user_id:   OptionalId = None,
    topic:     Optional[str] = Query(default=None, description="Omit for the most recent summary on any topic"),
    db:        AsyncSession = Depends(get_db),
    identity:  PlatformIdentity = Depends(get_platform_identity),
):
    """
    The user's saved summary for a course: for `topic` if given ('' = all content),
    otherwise the most recent one on any topic. All fields null if there's none.
    """
    course_id, user_id = identity.scope(course_id, user_id)
    query = select(PlatformSummary).where(
        PlatformSummary.api_key_id == identity.api_key.id,
        PlatformSummary.course_id  == course_id,
        PlatformSummary.user_id    == user_id,
    )
    if topic is not None:
        query = query.where(PlatformSummary.topic == topic.strip())
    result = await db.execute(query.order_by(PlatformSummary.created_at.desc()).limit(1))
    return _summary_payload(result.scalars().first())


# ── Usage (self-service) ───────────────────────────────────────────────────

def _new_scope(kind, record_id, course, req, requested, generated) -> StudyRecordScope:
    return StudyRecordScope(
        record_id=record_id, kind=kind, course_id=course.platform_course_id, topic=(req.topic or "").strip() or None,
        topics=[t.model_dump() for t in req.topics or []], requested_count=requested, generated_count=generated,
        created_at=datetime.now(timezone.utc),
    )


async def _scopes(db, ids) -> dict:
    rows = await db.scalars(select(StudyRecordScope).where(StudyRecordScope.record_id.in_(ids)))
    return {row.record_id: row for row in rows}


def _scope_payload(scope) -> Optional[dict]:
    """What the record was generated for. None: it was saved before this was recorded, which is not "the whole course"."""
    return None if scope is None else {
        "course_id": scope.course_id, "topic": scope.topic, "topics": scope.topics,
        "requested_count": scope.requested_count, "generated_count": scope.generated_count,
        "created_at": scope.created_at,
    }


def _quiz_payload(attempt, scope=None):
    submitted = attempt.status == "submitted"
    return {
        "id": attempt.id, "title": attempt.title, "status": attempt.status,
        "created_at": attempt.created_at, "score": attempt.score, "scope": _scope_payload(scope),
        "questions": [{
            "id": q.id, "position": q.position, "question": q.question,
            "options": [{"id": o["id"], "text": o["text"]} for o in (q.options or [])
                        if isinstance(o, dict) and "id" in o and "text" in o],
            **({"draft": q.student_answer} if not submitted and q.student_answer else {}),
            **({"correct_answer": q.correct_answer, "explanation": q.explanation,
                "student_answer": q.student_answer, "is_correct": q.is_correct} if submitted else {}),
        } for q in attempt.questions],
    }


def _deck_payload(deck, scope=None):
    return {
        "id": deck.id, "title": deck.title, "created_at": deck.created_at,
        "card_count": deck.card_count, "scope": _scope_payload(scope),
        "cards": [{"id": c.id, "position": c.position, "front": c.front, "back": c.back, "reviewed": c.status != "new"}
                  for c in deck.cards],
    }


@router.get("/sessions")
async def saved_chats(course_id: OptionalId = None, user_id: OptionalId = None,
                      db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    scope = await _saved_scope(db, identity, course_id, user_id)
    rows = await db.scalars(_owned_chats(identity, *scope).order_by(ChatSession.updated_at.desc(), ChatSession.id))
    return [_chat_metadata(row) for row in rows]


def _display_message(m):
    if m.role == "user" and m.content.startswith("Topic: ") and "\n" in m.content:
        return m.content.split("\n", 1)[1]
    return m.content


def _chat_metadata(row):
    return {"id": row.id, "title": row.title, "created_at": row.created_at, "updated_at": row.updated_at}


@router.get("/sessions/{record_id}")
async def saved_chat(record_id: uuid.UUID, course_id: OptionalId = None, user_id: OptionalId = None,
                     db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    scope = await _saved_scope(db, identity, course_id, user_id)
    row = await _record_or_404(db, _owned_chats(identity, *scope).where(ChatSession.id == record_id))
    messages = await db.scalars(select(ChatMessage).where(ChatMessage.session_id == row.id)
                                .order_by(ChatMessage.created_at, ChatMessage.id))
    return {**_chat_metadata(row), "topic": (row.session_metadata or {}).get("topic"), "messages": [
        {"id": m.id, "role": m.role, "content": _display_message(m), "sources": m.sources or [],
         "created_at": m.created_at} for m in messages
    ]}


@router.delete("/sessions/{record_id}", status_code=204)
async def delete_saved_chat(record_id: uuid.UUID, course_id: OptionalId = None, user_id: OptionalId = None,
                            db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    scope = await _saved_scope(db, identity, course_id, user_id)
    row = await _record_or_404(db, _owned_chats(identity, *scope).where(ChatSession.id == record_id))
    await db.delete(row)
    await db.commit()
    return Response(status_code=204)


async def _study_records(db, identity, course_id, user_id, model):
    _, _, owner, modules = await _saved_scope(db, identity, course_id, user_id)
    return _owned_records(model, owner, modules)


@router.get("/quiz/history/list")
async def quiz_history(course_id: OptionalId = None, user_id: OptionalId = None,
                       db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    query = await _study_records(db, identity, course_id, user_id, QuizAttempt)
    rows = list(await db.scalars(query.order_by(QuizAttempt.created_at.desc(), QuizAttempt.id)))
    scopes = await _scopes(db, [row.id for row in rows])
    return [{"id": row.id, "title": row.title, "status": row.status, "score": row.score,
             "question_count": row.question_count, "created_at": row.created_at,
             "scope": _scope_payload(scopes.get(row.id))} for row in rows]


@router.get("/quiz/{record_id}")
async def quiz_detail(record_id: uuid.UUID, course_id: OptionalId = None, user_id: OptionalId = None,
                      db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    query = await _study_records(db, identity, course_id, user_id, QuizAttempt)
    row = await _record_or_404(db, query.where(QuizAttempt.id == record_id).options(selectinload(QuizAttempt.questions)))
    return _quiz_payload(row, await db.get(StudyRecordScope, row.id))


class DraftAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_id: uuid.UUID
    answer: str = Field(strict=True, max_length=500)


@router.post("/quiz/{record_id}/draft")
async def save_answer(record_id: uuid.UUID, req: DraftAnswer, course_id: OptionalId = None,
                      user_id: OptionalId = None, db: AsyncSession = Depends(get_db),
                      identity: PlatformIdentity = Depends(get_platform_identity)):
    query = await _study_records(db, identity, course_id, user_id, QuizAttempt)
    row = await _record_or_404(db, query.where(QuizAttempt.id == record_id)
                               .options(selectinload(QuizAttempt.questions)).with_for_update())
    if row.status != "generated":
        raise HTTPException(409, "Quiz already submitted")
    question = next((q for q in row.questions if q.id == req.question_id), None)
    if question is None or (req.answer and row.question_type != "short_answer" and
                            not any(isinstance(o, dict) and o.get("id") == req.answer for o in question.options or [])):
        raise HTTPException(422, "Invalid draft answer")
    question.student_answer = req.answer or None
    await db.commit()
    return {"saved": True}


@router.post("/quiz/{record_id}/submit")
async def grade_quiz(record_id: uuid.UUID, req: QuizSubmitRequest, course_id: OptionalId = None,
                     user_id: OptionalId = None, db: AsyncSession = Depends(get_db),
                     identity: PlatformIdentity = Depends(get_platform_identity)):
    from app.agents.ai_features import score_quiz

    query = await _study_records(db, identity, course_id, user_id, QuizAttempt)
    row = await _record_or_404(db, query.where(QuizAttempt.id == record_id)
                               .options(selectinload(QuizAttempt.questions)).with_for_update())
    if row.status != "generated":
        raise HTTPException(status_code=409, detail="Quiz already submitted")
    answers = {str(answer.question_id): answer.answer for answer in req.answers}
    for question in row.questions:
        value = answers.get(str(question.id), "")
        if not value.strip() or any(ord(c) < 32 and c not in "\n\t" for c in value):
            raise HTTPException(status_code=422, detail="Invalid answer")
        if row.question_type != "short_answer":
            choices = {o["id"] for o in (question.options or [])
                       if isinstance(o, dict) and isinstance(o.get("id"), str)}
            if value not in choices:
                raise HTTPException(status_code=422, detail="Choose a listed option")
    if (len(req.answers) != len(row.questions) or
            answers.keys() != {str(q.id) for q in row.questions} or
            any(not value.strip() or len(value) > 500 for value in answers.values())):
        raise HTTPException(status_code=422, detail="Provide one answer per question")
    row.score, _ = score_quiz(row.questions, answers)
    row.status = "submitted"
    row.submitted_at = datetime.now(timezone.utc)
    payload = {"attempt_id": row.id, "score": row.score, "total": len(row.questions),
               "correct": sum(bool(q.is_correct) for q in row.questions),
               "scope": _scope_payload(await db.get(StudyRecordScope, row.id)),
               "questions": _quiz_payload(row)["questions"]}
    await db.commit()
    return payload


@router.get("/flashcards")
async def deck_history(course_id: OptionalId = None, user_id: OptionalId = None,
                       db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    query = await _study_records(db, identity, course_id, user_id, FlashcardDeck)
    rows = list(await db.scalars(query.options(selectinload(FlashcardDeck.cards))
                                  .order_by(FlashcardDeck.created_at.desc(), FlashcardDeck.id)))
    scopes = await _scopes(db, [row.id for row in rows])
    return [_deck_payload(row, scopes.get(row.id)) for row in rows]


@router.get("/flashcards/{record_id}")
async def deck_detail(record_id: uuid.UUID, course_id: OptionalId = None, user_id: OptionalId = None,
                      db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    query = await _study_records(db, identity, course_id, user_id, FlashcardDeck)
    row = await _record_or_404(db, query.where(FlashcardDeck.id == record_id).options(selectinload(FlashcardDeck.cards)))
    cursor = await db.get(DeckCursor, row.id)
    return {**_deck_payload(row, await db.get(StudyRecordScope, row.id)), "index": cursor.position if cursor else 0}


class ReviewCard(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    index: int = Field(ge=0)
    action: Literal["move", "review", "restart"]


@router.post("/flashcards/{record_id}/review")
async def review_card(record_id: uuid.UUID, req: ReviewCard, course_id: OptionalId = None,
                      user_id: OptionalId = None, db: AsyncSession = Depends(get_db),
                      identity: PlatformIdentity = Depends(get_platform_identity)):
    query = await _study_records(db, identity, course_id, user_id, FlashcardDeck)
    deck = await _record_or_404(db, query.where(FlashcardDeck.id == record_id)
                                .options(selectinload(FlashcardDeck.cards)).with_for_update())
    if req.index >= len(deck.cards):
        raise HTTPException(422, "Unknown card")
    if req.action == "restart":
        for card in deck.cards:
            card.status = "new"
        deck.mastered_count = 0
    elif req.action == "review" and deck.cards[req.index].status == "new":
        deck.cards[req.index].status = "learning"
    deck.last_studied_at = datetime.now(timezone.utc)
    await db.merge(DeckCursor(deck_id=deck.id, position=0 if req.action == "restart" else req.index))
    await db.commit()
    return {"saved": True}


@router.delete("/flashcards/{record_id}", status_code=204)
async def delete_deck(record_id: uuid.UUID, course_id: OptionalId = None, user_id: OptionalId = None,
                      db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    query = await _study_records(db, identity, course_id, user_id, FlashcardDeck)
    await db.delete(await _record_or_404(db, query.where(FlashcardDeck.id == record_id)))
    await db.execute(delete(StudyRecordScope).where(StudyRecordScope.record_id == record_id))
    await db.commit()
    return Response(status_code=204)


def _owned_summaries(identity, course_id, user_id):
    course_id, user_id = identity.scope(course_id, user_id)
    return select(PlatformSummary).where(
        PlatformSummary.api_key_id == identity.api_key.id,
        PlatformSummary.course_id == course_id, PlatformSummary.user_id == user_id,
    )


@router.get("/summarise")
async def summary_history(course_id: OptionalId = None, user_id: OptionalId = None,
                          db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    rows = await db.scalars(_owned_summaries(identity, course_id, user_id)
                            .order_by(PlatformSummary.created_at.desc(), PlatformSummary.id))
    return [_summary_payload(row) for row in rows]


@router.get("/summarise/{record_id}")
async def summary_detail(record_id: uuid.UUID, course_id: OptionalId = None, user_id: OptionalId = None,
                         db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    row = await _record_or_404(db, _owned_summaries(identity, course_id, user_id).where(PlatformSummary.id == record_id))
    return _summary_payload(row)


@router.delete("/summarise/{record_id}", status_code=204)
async def delete_saved_summary(record_id: uuid.UUID, course_id: OptionalId = None, user_id: OptionalId = None,
                               db: AsyncSession = Depends(get_db), identity: PlatformIdentity = Depends(get_platform_identity)):
    row = await _record_or_404(db, _owned_summaries(identity, course_id, user_id).where(PlatformSummary.id == record_id))
    await db.delete(row)
    await db.commit()
    return Response(status_code=204)

# Smoke-test/demo courses — excluded from usage stats (list and every count)
TEST_COURSE_ID_PREFIXES = ("test_", "demo_", "probe_", "react_test_")
TEST_COURSE_IDS         = frozenset({"test_course_001", "test_001"})
TEST_COURSE_TITLE_PREFIX = "ZZ "


def _is_test_course(course_id: str, title: Optional[str]) -> bool:
    return (
        course_id.startswith(TEST_COURSE_ID_PREFIXES)
        or course_id in TEST_COURSE_IDS
        or (title or "").startswith(TEST_COURSE_TITLE_PREFIX)
    )


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


@router.get("/usage")
async def get_platform_usage(
    db:      AsyncSession = Depends(get_db),
    api_key: ApiKey = Depends(get_api_key_uncounted),  # reporting usage mustn't add to it
):
    """
    Usage stats for the calling platform API key (no admin token needed).
    Called by the platform (e.g. Edquis) to show AI usage in its own analytics.

    A course is AI-ready through ingested course content (PlatformCourse — one row per
    course *and user*, all sharing the course's module) or through indexed uploads
    (PlatformDocument), so both are merged per platform_course_id. Chat is matched on the
    distinct set of those modules; joining row-by-row would multiply counts per user.
    """
    content_rows = (await db.execute(
        select(
            PlatformCourse.platform_course_id.label("course_id"),
            func.max(PlatformCourse.course_title).label("title"),
            func.bool_or((PlatformCourse.status == "ready") & PlatformCourse.module_id.is_not(None)).label("ready"),
            func.bool_or(PlatformCourse.status.in_(("pending", "indexing"))).label("pending"),
            func.max(PlatformCourse.chunk_count).label("chunks"),
            func.max(PlatformCourse.indexed_at).label("indexed_at"),
        )
        .where(PlatformCourse.api_key_id == api_key.id)
        .group_by(PlatformCourse.platform_course_id)
    )).all()

    doc_rows = (await db.execute(
        select(
            PlatformDocument.platform_course_id.label("course_id"),
            func.count(PlatformDocument.id).filter(PlatformDocument.status == "ready").label("ready_docs"),
            func.bool_or(PlatformDocument.status.in_(("pending", "indexing"))).label("pending"),
            func.coalesce(
                func.sum(PlatformDocument.chunk_count).filter(PlatformDocument.status == "ready"), 0
            ).label("chunks"),
            func.max(PlatformDocument.indexed_at).label("indexed_at"),
        )
        .where(PlatformDocument.api_key_id == api_key.id)
        .group_by(PlatformDocument.platform_course_id)
    )).all()

    merged: dict[str, dict] = {}
    for r in content_rows:
        merged[r.course_id] = {"title": r.title, "ready": bool(r.ready), "pending": bool(r.pending),
                               "chunks": r.chunks or 0, "indexed_at": r.indexed_at}
    for r in doc_rows:
        m = merged.setdefault(r.course_id, {"title": None, "ready": False, "pending": False,
                                            "chunks": 0, "indexed_at": None})
        m["ready"]      = m["ready"] or r.ready_docs > 0
        m["pending"]    = m["pending"] or bool(r.pending)
        m["chunks"]    += int(r.chunks)
        m["indexed_at"] = max(filter(None, (m["indexed_at"], r.indexed_at)), default=None)

    # Test courses are matched on id or title (title needs the merge above), then dropped
    # from the list AND from the document/chat counts below
    excluded = {cid for cid, m in merged.items() if _is_test_course(cid, m["title"])}
    for cid in excluded:
        del merged[cid]

    courses = sorted(
        ({
            "course_id":   course_id,
            "title":       m["title"],   # None when the course only has uploads
            "status":      "ready" if m["ready"] else "pending" if m["pending"] else "failed",
            "chunk_count": m["chunks"],
            "indexed_at":  _iso(m["indexed_at"]),
        } for course_id, m in merged.items()),
        key=lambda c: c["indexed_at"] or "",
        reverse=True,
    )

    real_doc_rows      = [r for r in doc_rows if r.course_id not in excluded]
    documents_uploaded = sum(r.ready_docs for r in real_doc_rows)
    document_chunks    = sum(int(r.chunks) for r in real_doc_rows)

    # Modules of this key's (non-test) courses, from either source
    module_ids = (
        select(PlatformCourse.module_id)
        .where(PlatformCourse.api_key_id == api_key.id, PlatformCourse.module_id.is_not(None),
               PlatformCourse.platform_course_id.not_in(excluded))
        .union(
            select(PlatformDocument.module_id)
            .where(PlatformDocument.api_key_id == api_key.id, PlatformDocument.module_id.is_not(None),
                   PlatformDocument.platform_course_id.not_in(excluded))
        )
        .scalar_subquery()
    )
    total_sessions = await db.scalar(
        select(func.count(ChatSession.id)).where(ChatSession.module_id.in_(module_ids))
    ) or 0
    total_questions = await db.scalar(
        select(func.count(ChatMessage.id))
        .join(ChatSession, ChatMessage.session_id == ChatSession.id)
        .where(ChatSession.module_id.in_(module_ids), ChatMessage.role == "user")
    ) or 0

    return {
        "platform":            api_key.platform,
        "total_requests":      api_key.request_count,
        "last_used_at":        _iso(api_key.last_used_at),
        "courses_indexed":     sum(1 for c in courses if c["status"] == "ready"),
        "documents_uploaded":  documents_uploaded,
        "total_chunks":        document_chunks,
        "total_chat_sessions": total_sessions,
        "total_questions":     total_questions,
        "courses":             courses,
    }
