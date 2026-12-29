"""
Typesense integration — Sprint 3 extended schema.
DOC-04: Every chunk tagged with course_code, module_id, semester_id,
        week_number, visibility, owner_id, is_latest, version, is_current_semester.
"""
from __future__ import annotations

import typesense
from typesense.exceptions import ObjectNotFound
from app.config import get_settings
from app.logging_config import get_logger

log = get_logger(__name__)

COLLECTION_NAME = "document_chunks"

# DOC-04: Full extended schema with all scoping fields
COLLECTION_SCHEMA = {
    "name": COLLECTION_NAME,
    "fields": [
        # ── Core ────────────────────────────────────────────────────────
        {"name": "id",                    "type": "string"},
        {"name": "content",               "type": "string"},
        {"name": "embedding",             "type": "float[]", "num_dim": 3072, "index": True},

        # ── Document identity ────────────────────────────────────────────
        {"name": "document_id",           "type": "string", "facet": True},
        {"name": "filename",              "type": "string", "facet": True},
        {"name": "chunk_index",           "type": "int32"},
        {"name": "token_count",           "type": "int32"},

        # ── Module / course scoping ──────────────────────────────────────
        {"name": "module_id",             "type": "string", "facet": True},
        {"name": "course_code",           "type": "string", "facet": True},
        # e.g. "CSC109" — enables /csc109 scope shortcut (SRCH-03)

        # ── Semester scoping ─────────────────────────────────────────────
        {"name": "semester_id",           "type": "string", "facet": True},
        {"name": "is_current_semester",   "type": "bool",   "facet": True},

        # ── Week scoping ─────────────────────────────────────────────────
        {"name": "week_id",               "type": "string", "facet": True, "optional": True},
        {"name": "week_number",           "type": "int32",  "facet": True},

        # ── Access control ───────────────────────────────────────────────
        {"name": "visibility",            "type": "string", "facet": True},
        # class | personal
        {"name": "owner_id",              "type": "string", "facet": True},
        # student UUID for personal notes — SRCH-08 isolation

        # ── Version control ───────────────────────────────────────────────
        {"name": "is_latest",             "type": "bool",   "facet": True},
        {"name": "doc_version",           "type": "int32"},

        # ── Institution scoping ───────────────────────────────────────────
        {"name": "institution_id",        "type": "string", "facet": True, "optional": True},
        {"name": "lecturer_id",           "type": "string", "facet": True},
    ],
    "default_sorting_field": "chunk_index",
}


def get_typesense_client() -> typesense.Client:
    settings = get_settings()
    node = settings.get_typesense_node()

    return typesense.Client({
        "nodes": [node],
        "api_key":                    settings.typesense_api_key,
        "connection_timeout_seconds": 10,
        "num_retries":                3,
        "retry_interval_seconds":     0.1,
    })


def ensure_collection(client: typesense.Client) -> None:
    """Create the collection if it does not exist. Drop and recreate if schema changed."""
    try:
        existing = client.collections[COLLECTION_NAME].retrieve()
        existing_fields = {f["name"] for f in existing.get("fields", [])}
        # Typesense never reports the implicit "id" field back via retrieve(),
        # so it must be excluded here or every startup looks "outdated".
        required_fields = {f["name"] for f in COLLECTION_SCHEMA["fields"] if f["name"] != "id"}

        if not required_fields.issubset(existing_fields):
            log.warning("typesense_schema_outdated", collection=COLLECTION_NAME)
            client.collections[COLLECTION_NAME].delete()
            client.collections.create(COLLECTION_SCHEMA)
            log.info("typesense_collection_recreated", collection=COLLECTION_NAME)
        else:
            log.info("typesense_collection_exists", collection=COLLECTION_NAME)

    except ObjectNotFound:
        client.collections.create(COLLECTION_SCHEMA)
        log.info("typesense_collection_created", collection=COLLECTION_NAME)


def upsert_chunks(client: typesense.Client, chunks: list[dict]) -> None:
    if not chunks:
        return
    result = client.collections[COLLECTION_NAME].documents.import_(
        chunks, {"action": "upsert"}
    )
    errors = [r for r in result if not r.get("success")]
    if errors or len(result) != len(chunks):
        raise RuntimeError("Incomplete search index write")
    log.info("typesense_upsert_ok", count=len(chunks) - len(errors))


def mark_chunks_superseded(
    client: typesense.Client,
    document_id: str,
    old_version: int,
) -> None:
    """MOD-04: Mark old version chunks as not latest when a new version is uploaded."""
    try:
        client.collections[COLLECTION_NAME].documents.delete({
            "filter_by": (
                f"document_id:={document_id} && "
                f"doc_version:={old_version} && "
                f"is_latest:=true"
            )
        })
        log.info("typesense_old_version_removed",
                 document_id=document_id, version=old_version)
    except Exception as exc:
        log.warning("typesense_supersede_error", error=str(exc))


def delete_document_chunks(client: typesense.Client, document_id: str) -> int:
    result = client.collections[COLLECTION_NAME].documents.delete(
        {"filter_by": f"document_id:={document_id}"}
    )
    deleted = result.get("num_deleted", 0)
    log.info("typesense_chunks_deleted", document_id=document_id, count=deleted)
    return deleted


def hybrid_search(
    client: typesense.Client,
    query: str,
    embedding: list[float],
    top_k: int = 6,
    filter_by: str | None = None,
) -> list[dict]:
    """
    Hybrid BM25 + vector search with full scope filter support.
    filter_by supports any combination of the extended schema fields.
    """
    params = {
        "q":              query,
        "query_by":       "content",
        "per_page":       top_k,
        "exclude_fields": "embedding",
    }

    if filter_by:
        params["filter_by"] = filter_by

    import json, urllib.request
    settings = get_settings()
    node = settings.get_typesense_node()
    base_url = f"{node['protocol']}://{node['host']}:{node['port']}"

    # Try hybrid via multi_search POST — avoids URL length limit with 3072-dim vectors
    try:
        embedding_str = ",".join(f"{v:.6f}" for v in embedding)
        # The vector candidate set must be deeper than the page size: a chunk that matches by keyword but is outside the
        # vector top-k has no vector_distance, so it would otherwise have no real similarity to threshold on.
        vector_k = max(top_k, settings.retrieval_vector_k)
        hybrid_params = {**params, "vector_query": f"embedding:([{embedding_str}], k:{vector_k})"}
        payload = json.dumps({"searches": [hybrid_params]}).encode("utf-8")
        url     = f"{base_url}/multi_search?collection={COLLECTION_NAME}"
        req     = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json",
                     "X-TYPESENSE-API-KEY": settings.typesense_api_key},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            hits = data.get("results", [{}])[0].get("hits", [])
            if hits:
                log.info("typesense_hybrid_search_ok", hits=len(hits))
                # Similarity is 1 - cosine distance. A hit with NO vector distance matched by keyword only; its similarity is
                # unknown, so it scores 0.0 and the similarity threshold applies to it (it used to get an invented 0.75,
                # which let any keyword hit bypass the threshold).
                return [{**h["document"], "score": (1 - h["vector_distance"]) if h.get("vector_distance") is not None else 0.0} for h in hits]
    except Exception as exc:
        log.warning("typesense_vector_search_failed", error=str(exc))

    # Fallback: keyword-only BM25
    try:
        result = client.collections[COLLECTION_NAME].documents.search(params)
        hits   = result.get("hits", [])
        log.info("typesense_keyword_search_ok", hits=len(hits))
        return [{**h["document"], "score": 0.75} for h in hits]
    except Exception as exc:
        log.error("typesense_search_failed", error=str(exc))
        return []


def verify_course_chunks(client, module_id, document_id, expected):
    """Read back the actual scoped IDs before publishing a replacement."""
    if not expected:
        raise RuntimeError("Empty course index")
    found = set()
    for page in range(1, (len(expected) + 249) // 250 + 1):
        result = client.collections[COLLECTION_NAME].documents.search({
            "q": "*", "filter_by": f"module_id:={module_id} && document_id:={document_id}",
            "include_fields": "id", "per_page": 250, "page": page,
        })
        if result["found"] != len(expected):
            raise RuntimeError("Incomplete course index")
        found.update(hit["document"]["id"] for hit in result["hits"])
    if found != expected:
        raise RuntimeError("Course index IDs differ")
