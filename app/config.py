"""
Central application configuration.
All values sourced from environment / .env file.
Pydantic BaseSettings validates every field at startup.
"""
from functools import lru_cache
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── OpenAI ────────────────────────────────────────────────────────────
    openai_api_key: str = Field(..., description="OpenAI API key")
    openai_chat_model: str = "gpt-4.1-mini"
    openai_embedding_model: str = "text-embedding-3-large"
    openai_embedding_dimension: int = 3072
    # Client retry/timeout bounds. Defaults equal the previous library defaults (no behaviour change);
    # cost-controlled test runs set OPENAI_LLM_MAX_RETRIES / OPENAI_EMBED_MAX_RETRIES to 0 or 1.
    openai_llm_max_retries: int = Field(default=3, ge=0, le=10)
    openai_embed_max_retries: int = Field(default=10, ge=0, le=10)
    openai_timeout_seconds: float = Field(default=60.0, gt=0, le=600)

    # ── PostgreSQL ────────────────────────────────────────────────────────
    # If DATABASE_URL is set (e.g. a managed Postgres like Neon), it takes
    # precedence over the discrete postgres_* fields below.
    database_url: str | None = None
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "studymind"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"

    def _dsn_with_driver(self, driver: str) -> str:
        if self.database_url:
            parts = urlsplit(self.database_url)
            scheme = f"postgresql+{driver}"
            # asyncpg takes SSL via connect_args (see engine.py), not sslmode/
            # channel_binding query params — psycopg2 (sync) handles them fine.
            query = "" if driver == "asyncpg" else parts.query
            return urlunsplit((scheme, parts.netloc, parts.path, query, parts.fragment))
        return (
            f"postgresql+{driver}://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def postgres_dsn(self) -> str:
        return self._dsn_with_driver("asyncpg")

    @property
    def postgres_dsn_sync(self) -> str:
        return self._dsn_with_driver("psycopg2")

    # ── Typesense ─────────────────────────────────────────────────────────
    # If TYPESENSE_URL is set (e.g. a managed instance on Render), it takes
    # precedence over the discrete typesense_* fields below.
    typesense_url: str | None = None
    typesense_host: str = "localhost"
    typesense_port: int = 8108
    typesense_protocol: str = "http"
    typesense_api_key: str = "studymind-typesense-key"

    def get_typesense_node(self) -> dict:
        if self.typesense_url:
            from urllib.parse import urlparse
            parsed = urlparse(self.typesense_url)
            return {
                "host":     parsed.hostname,
                "port":     parsed.port or (443 if parsed.scheme == "https" else 8108),
                "protocol": parsed.scheme or "http",
            }
        return {
            "host":     self.typesense_host,
            "port":     int(self.typesense_port),
            "protocol": self.typesense_protocol,
        }

    # ── Launch gating ─────────────────────────────────────────────────────
    # Comma-separated roles that may self-register. Existing accounts of any role keep working.
    enabled_roles: str = "self_learner"

    # ── CORS ──────────────────────────────────────────────────────────────
    # The browser uploads files straight to this API, so the web app's origin must be allowed. The production origins below are always
    # allowed. CORS_ALLOWED_ORIGINS adds more (comma-separated), for local development and staging, e.g. http://localhost:3000.
    cors_allowed_origins: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        defaults = ["https://learnify-lfhf.onrender.com", "https://studymind-web.onrender.com", "https://dashboard.aismartlearner.com",
                    "https://ciquis.com", "https://www.ciquis.com"]
        extra = [o.strip().rstrip("/") for o in self.cors_allowed_origins.split(",") if o.strip() and o.strip() != "*"]
        return list(dict.fromkeys(defaults + extra))  # de-duplicated, production origins first

    @property
    def enabled_role_list(self) -> list[str]:
        return [r.strip() for r in self.enabled_roles.split(",") if r.strip()]

    # ── GCSE learning pathway ─────────────────────────────────────────────
    # Off by default. While off, GCSE sign-up is refused, GCSE modules are hidden and their
    # endpoints answer 404 for everyone except the module owner, admins and GCSE_INTERNAL_EMAILS
    # (comma-separated accounts allowed to test it before launch).
    gcse_enabled: bool = False
    gcse_internal_emails: str = ""

    @property
    def gcse_internal_email_list(self) -> list[str]:
        return [e.strip().lower() for e in self.gcse_internal_emails.split(",") if e.strip()]

    # ── JWT Auth ──────────────────────────────────────────────────────────
    jwt_secret_key: str = Field(default="change-me-in-production-use-32-char-min")
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 60
    jwt_refresh_token_expire_days: int = 7

    # ── Cloudinary (platform document storage) ───────────────────────────
    cloudinary_cloud_name: str = Field(default="")
    cloudinary_api_key: str = Field(default="")
    cloudinary_api_secret: str = Field(default="")
    cloudinary_folder: str = Field(default="studymind/documents")

    @property
    def cloudinary_configured(self) -> bool:
        return bool(self.cloudinary_cloud_name and self.cloudinary_api_key and self.cloudinary_api_secret)

    # ── App ───────────────────────────────────────────────────────────────
    app_env: str = "development"
    app_log_level: str = "INFO"

    # ── RAG Pipeline ──────────────────────────────────────────────────────
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k_retrieval: int = 6
    # Vector candidate depth for hybrid search (>= top_k). Keeps keyword hits inside the vector result set so they carry a real similarity.
    retrieval_vector_k: int = Field(default=100, ge=1, le=250)
    similarity_threshold: float = 0.25

    # ── Usage policies (opt-in quotas for pass sessions; see app/services/usage_policy.py) ──
    # Only API keys whose `platform` is listed may attach a usage policy to a session token.
    # Sessions without a policy are never limited.
    # Safe rollout: disabled until migrations, concurrency and refund tests pass.
    studymind_quota_enabled: bool = False

    # Web-only Stripe one-time pass. Disabled until staging webhook validation.
    studymind_billing_enabled: bool = False
    studymind_stripe_secret_key: str = ""
    studymind_stripe_webhook_secret: str = ""
    # Stripe API origin. Only the default is accepted in production; a loopback override exists so local tests can use a
    # recording stand-in (tests/fixtures-style) instead of the real API. Anything else makes checkout fail closed.
    studymind_stripe_api_base: str = "https://api.stripe.com"
    # Stripe accounts with Managed Payments enabled require a product tax code on inline prices. Set ONE of these to match the
    # owner's tax decision; both default to "unchanged" (no tax code sent, Managed Payments left to the account default).
    studymind_stripe_tax_code: str = ""
    studymind_stripe_managed_payments: bool = True
    studymind_checkout_success_url: str = ""
    studymind_checkout_cancel_url: str = ""

    # Password recovery remains unavailable until verified SMTP is configured.
    password_recovery_enabled: bool = False
    recovery_smtp_host: str = ""
    recovery_smtp_port: int = 587
    recovery_smtp_username: str = ""
    recovery_smtp_password: str = ""
    recovery_from_email: str = ""
    recovery_public_url: str = ""
    # Transactional email (welcome, password reset). Brevo API preferred (same provider as Learnify); the SMTP settings above are a fallback.
    brevo_api_key: str = ""
    email_from_address: str = ""          # verified sender, e.g. noreply@your-domain; falls back to RECOVERY_FROM_EMAIL
    email_from_name: str = "StudyMind"
    email_welcome_enabled: bool = True
    email_app_url: str = ""               # public Web address used for links in the welcome email, e.g. https://studymind-web.onrender.com
    usage_policy_platforms: str = "learnify"
    usage_policy_timezone: str = "Europe/London"
    # learnify_free_course_pass — frozen onto each policy when it is created
    pass_daily_chat: int = 60
    pass_daily_quiz: int = 5
    pass_daily_flashcards: int = 5
    pass_daily_summary: int = 3
    pass_budget_usd: float = 4.50
    pass_max_days: int = 30

    @property
    def usage_policy_platform_set(self) -> set[str]:
        return {p.strip() for p in self.usage_policy_platforms.split(",") if p.strip()}

    @field_validator("app_env")
    @classmethod
    def validate_env(cls, v: str) -> str:
        allowed = {"development", "staging", "production"}
        if v not in allowed:
            raise ValueError(f"app_env must be one of {allowed}")
        return v

    @property
    def is_production(self) -> bool:
        return self.app_env == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
