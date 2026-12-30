"""
ScopedHybridRetriever — Sprint 3 extended retriever.
Builds Typesense filter_by strings from a SearchScope object,
enabling all SRCH-01 through SRCH-10 requirements.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field, replace
from typing import Optional

from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from app.config import get_settings
from app.logging_config import get_logger
from app.retrieval.typesense_client import get_typesense_client, hybrid_search

log = get_logger(__name__)

_SHORTCUT    = re.compile(r"/([A-Za-z0-9][A-Za-z0-9_-]*)(?:/(?:week)?(\d{1,3}))?", re.IGNORECASE | re.ASCII)
_FILTER_SAFE = re.compile(r"[A-Za-z0-9_-]+")   # ids and codes that cannot carry filter syntax


class CourseScopeError(ValueError):
    """Retrieval was asked to run without a valid, authorised course. Never search in this state."""


@dataclass
class SearchScope:
    """
    Defines exactly which documents the retriever searches.
    module_id (or module_ids) is the course the caller was authorised for and is required to search: ScopedHybridRetriever
    refuses a scope without one. Every other field only narrows the search within it.
    """
    # Who is searching
    student_id: Optional[str] = None

    # Module / course scoping
    module_id: Optional[str]    = None
    course_code: Optional[str]  = None   # SRCH-03: /csc109 shortcut; ANDed with the module, never a replacement for it

    # Semester scoping
    semester_id: Optional[str]  = None
    current_semester_only: bool = True   # SRCH-01 default

    # Week scoping
    week_number: Optional[int]  = None   # SRCH-04: /csc109/week3 shortcut
    week_id: Optional[str]      = None

    # Visibility
    include_class: bool    = True    # class materials
    include_personal: bool = True    # student's own notes
    personal_only: bool    = False   # SRCH-09: explicit personal-only mode

    # Version
    latest_only: bool = True   # DOC-04: only is_latest=true by default

    # Multiple module IDs (for "all my modules" search)
    module_ids: list[str] = field(default_factory=list)

    # Restrict to chunk ranges of specific documents: (document_id, first_chunk_index, last_chunk_index).
    # Always ANDed with every other filter above, so it can only narrow a search, never widen it.
    chunk_ranges: list[tuple[str, int, int]] = field(default_factory=list)

    # Restrict to these documents (the published version of a platform course). None = no restriction; [] is refused.
    document_ids: Optional[list[str]] = None

    def build_filter(self) -> str:
        """Build a Typesense filter_by string from the scope."""
        filters: list[str] = []

        # ── Version ─────────────────────────────────────────────────────
        if self.latest_only:
            filters.append("is_latest:=true")

        # ── Semester ────────────────────────────────────────────────────
        if self.current_semester_only and not self.semester_id:
            filters.append("is_current_semester:=true")
        elif self.semester_id:
            filters.append(f"semester_id:={self.semester_id}")

        # ── Course code / module ────────────────────────────────────────
        if self.module_id:
            filters.append(f"module_id:={self.module_id}")
        elif self.module_ids:
            ids_str = ",".join(self.module_ids)
            filters.append(f"module_id:[{ids_str}]")
        if self.course_code:
            filters.append(f"course_code:={self.course_code.upper()}")

        # ── Week ────────────────────────────────────────────────────────
        if self.week_number is not None:
            filters.append(f"week_number:={self.week_number}")
        if self.week_id:
            filters.append(f"week_id:={self.week_id}")

        # ── Visibility / access control ─────────────────────────────────
        # SRCH-08: Personal notes are architecturally isolated
        if self.personal_only and self.student_id:
            filters.append(f"visibility:=personal && owner_id:={self.student_id}")
        elif self.include_class and self.include_personal and self.student_id:
            # Both: class materials OR this student's personal notes
            filters.append(
                f"(visibility:=class || "
                f"(visibility:=personal && owner_id:={self.student_id}))"
            )
        elif self.include_class:
            filters.append("visibility:=class")
        elif self.include_personal and self.student_id:
            filters.append(f"visibility:=personal && owner_id:={self.student_id}")

        if self.document_ids:
            filters.append(f"document_id:[{','.join(self.document_ids)}]")

        if self.chunk_ranges:
            clauses = [f"(document_id:={doc} && chunk_index:[{int(a)}..{int(b)}])" for doc, a, b in self.chunk_ranges]
            filters.append("(" + " || ".join(clauses) + ")")

        return " && ".join(filters) if filters else ""

    def require_course(self) -> None:
        """Fail closed: no search without a course, or with an identifier that could alter the filter."""
        if not (self.module_id or self.module_ids):
            raise CourseScopeError("A course is required to search its materials")
        if self.document_ids is not None and not self.document_ids:
            raise CourseScopeError("This course has no published materials")
        values = [self.module_id, self.course_code, self.semester_id, self.week_id, self.student_id,
                  *self.module_ids, *(self.document_ids or []), *(doc for doc, _, _ in self.chunk_ranges)]
        if any(v and not _FILTER_SAFE.fullmatch(v) for v in values):
            raise CourseScopeError("Invalid course scope")

    def allows(self, hit: dict) -> bool:
        """Whether a search result belongs to the authorised course and is visible to this student."""
        if hit.get("module_id") not in ([self.module_id] if self.module_id else self.module_ids):
            return False
        if self.document_ids is not None and hit.get("document_id") not in self.document_ids:
            return False
        if self.chunk_ranges and not any(hit.get("document_id") == doc and a <= hit.get("chunk_index", -1) <= b
                                         for doc, a, b in self.chunk_ranges):
            return False
        if hit.get("visibility") == "class":
            return self.include_class and not self.personal_only
        return (hit.get("visibility") == "personal" and self.include_personal
                and bool(self.student_id) and hit.get("owner_id") == self.student_id)

    def narrowed_by(self, shortcut: str) -> Optional["SearchScope"]:
        """
        This scope further limited by a /csc109 or /csc109/week3 shortcut, or None if the text is not a shortcut.
        The shortcut is untrusted user text: naming another course matches nothing, it never switches course.
        """
        if not _SHORTCUT.fullmatch(shortcut):
            return None
        parsed = self.from_shortcut(shortcut, self.student_id or "")
        week = parsed.week_number if self.week_number is None else self.week_number
        return replace(self, course_code=self.course_code or parsed.course_code, week_number=week)

    @classmethod
    def from_shortcut(cls, shortcut: str, student_id: str) -> "SearchScope":
        """
        SRCH-03/04: Parse /csc109 or /csc109/week3 shortcuts.
        Returns a SearchScope with course_code (and optionally week_number) set. It holds no authorised course, so it cannot be
        searched with; use narrowed_by() to apply a shortcut to an authorised scope.
        """
        parts = shortcut.lstrip("/").split("/")
        scope = cls(student_id=student_id)

        if len(parts) >= 1:
            scope.course_code = parts[0].upper()
        if len(parts) >= 2:
            week_part = parts[1].lower().replace("week", "").strip()
            try:
                scope.week_number = int(week_part)
            except ValueError:
                pass

        return scope


class ScopedHybridRetriever(BaseRetriever):
    """
    LlamaIndex BaseRetriever backed by Typesense hybrid search.
    Accepts a SearchScope object for full filter control.
    """

    def __init__(
        self,
        embed_model,
        scope: SearchScope | None = None,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> None:
        self._embed_model     = embed_model
        self._client          = get_typesense_client()
        settings              = get_settings()
        self._top_k           = top_k or settings.top_k_retrieval
        self._score_threshold = score_threshold if score_threshold is not None else settings.similarity_threshold
        self._scope           = scope or SearchScope()
        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        query_text = query_bundle.query_str

        scope      = self._scope

        # Optional /course_code/week prefix: may only narrow the authorised scope
        shortcut, _, rest = query_text.partition(" ")
        narrowed = scope.narrowed_by(shortcut) if rest.strip() else None
        if narrowed:
            scope, query_text = narrowed, rest
            log.info("scope_shortcut_parsed", shortcut=shortcut)

        scope.require_course()
        embedding  = self._embed_model.get_text_embedding(query_text)
        filter_by  = scope.build_filter()

        log.info("retrieval_scope", filter=filter_by, query=query_text[:80])

        hits = hybrid_search(
            client=self._client,
            query=query_text,
            embedding=embedding,
            top_k=self._top_k,
            filter_by=filter_by,
        )

        # Do not rely on the search filter alone: anything outside the authorised course is dropped here.
        allowed = [hit for hit in hits if scope.allows(hit)]
        if len(allowed) != len(hits):
            log.error("retrieval_out_of_scope_hits_dropped", dropped=len(hits) - len(allowed), filter=filter_by)

        nodes: list[NodeWithScore] = []
        for hit in allowed:
            score = float(hit.get("score", 0.0))
            if score < self._score_threshold:
                continue

            node = TextNode(
                text=hit["content"],
                id_=hit["id"],
                metadata={
                    "document_id":  hit.get("document_id", ""),
                    "filename":     hit.get("filename", ""),
                    "chunk_index":  hit.get("chunk_index", 0),
                    "token_count":  hit.get("token_count", 0),
                    "module_id":    hit.get("module_id", ""),
                    "course_code":  hit.get("course_code", ""),
                    "week_number":  hit.get("week_number", 0),
                    "visibility":   hit.get("visibility", ""),
                    "doc_version":  hit.get("doc_version", 1),
                },
            )
            nodes.append(NodeWithScore(node=node, score=score))

        log.info(
            "retrieval_complete",
            query=query_text[:80],
            hits_total=len(hits),
            hits_above_threshold=len(nodes),
            filter=filter_by,
        )
        return nodes
