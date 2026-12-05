"""
FastAPI application — StudyMind AI.
Sprint 1: Auth & JWT
Sprint 2: Institution & User Management
Sprint 3: Modules, Semesters, Weeks, Document Upload
Sprint 4: Scoped RAG Q&A with Citations
"""
from __future__ import annotations
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from app.agents.llm_factory import configure_llama_settings
from app.api.auth import router as auth_router
from app.api.gcse import router as gcse_router
from app.api.assessments import router as assessments_router
from app.api.entitlements import router as entitlements_router
from app.api.billing import router as billing_router
from app.api.chat import router as chat_router
from app.api.health import router as health_router
from app.api.features import router as features_router
from app.api.institutions import router as inst_router
from app.api.modules import router as modules_router
from app.api.writing import router as writing_router
from app.api.onboarding import router as onboarding_router
from app.api.activity import router as activity_router
from app.api.v1 import admin as v1_admin
from app.api.v1 import documents as v1_documents
from app.api.v1 import platform as v1_platform
from app.api.v1 import usage_policy as v1_usage_policy
from app.api.assignments import router as assignments_router
from app.db.engine import create_all_tables
from app.logging_config import configure_logging, get_logger
from app.retrieval.typesense_client import ensure_collection, get_typesense_client
from app.usage.policy import UsagePolicyError

log = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    log.info("startup_begin", version="1.0.0", sprint="5")

    await create_all_tables()
    log.info("postgres_tables_ready")

    try:
        ts = get_typesense_client()
        ensure_collection(ts)
        log.info("typesense_collection_ready")
    except Exception as e:
        # A Typesense failure at startup means every upload will silently fail.
        # Raise so the container exits and the restart policy surfaces the problem
        # immediately rather than serving a broken indexing pipeline for days.
        log.error("typesense_startup_failed", error=str(e), error_type=type(e).__name__)
        raise RuntimeError(f"Typesense unavailable at startup: {e}") from e

    configure_llama_settings()
    log.info("llm_ready")
    log.info("startup_complete")
    yield
    log.info("shutdown")


def create_app() -> FastAPI:
    app = FastAPI(
        title="StudyMind AI",
        description=(
            "AI-powered study assistant — grounded answers from your own course materials.\n\n"
            "## Authentication\n"
            "All protected endpoints require: `Authorization: Bearer <access_token>`\n\n"
            "## Sprints complete\n"
            "- **Sprint 1** ✅ Auth & JWT\n"
            "- **Sprint 2** ✅ Institution & User Management\n"
            "- **Sprint 3** ✅ Modules, Semesters & Document Upload\n"
            "- **Sprint 4** ✅ Scoped RAG Q&A with Citations\n"
            "- **Sprint 5** — Quiz, Flashcards & Summariser (next)\n"
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    @app.exception_handler(Exception)
    async def provider_unavailable(request, exc):
        """AI provider or search service down: a plain 503 with no provider text. Everything else keeps the default 500."""
        from app.ai_errors import AI_UNAVAILABLE, UNAVAILABLE_MESSAGE, is_provider_error
        if is_provider_error(exc):
            return JSONResponse(status_code=503, content={"detail": UNAVAILABLE_MESSAGE, "code": AI_UNAVAILABLE}, headers={"Retry-After": "60"})
        return PlainTextResponse("Internal Server Error", status_code=500)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["https://learnify-lfhf.onrender.com", "https://studymind-web.onrender.com", "https://dashboard.aismartlearner.com", "https://ciquis.com", "https://www.ciquis.com"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(auth_router)
    app.include_router(gcse_router)
    app.include_router(assessments_router)
    app.include_router(entitlements_router)
    app.include_router(billing_router)
    app.include_router(inst_router)
    app.include_router(modules_router)
    app.include_router(features_router)
    app.include_router(chat_router)
    app.include_router(writing_router)
    app.include_router(onboarding_router)
    app.include_router(activity_router)
    # v1 platform integrations (API-key auth) + key management (admin JWT)
    app.include_router(v1_platform.router, prefix="/api")
    app.include_router(v1_usage_policy.router, prefix="/api")

    @app.exception_handler(UsagePolicyError)
    async def _usage_policy_error(_request, exc: UsagePolicyError):
        # `detail` stays a plain string (shown by SDK clients); `code` is machine-readable
        return JSONResponse(status_code=exc.status_code, headers=exc.headers,
                            content={"detail": exc.message, "code": exc.code, **exc.extra})
    app.include_router(v1_admin.router, prefix="/api")
    app.include_router(v1_documents.router, prefix="/api")
    # NOTE: the legacy unauthenticated /api/documents router is intentionally not mounted; all
    # document access goes through the authenticated /api/modules/{id}/documents endpoints.
    app.include_router(health_router)
    app.include_router(assignments_router)

    return app


app = create_app()
