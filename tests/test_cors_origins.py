"""CORS origins: the production list is always allowed; CORS_ALLOWED_ORIGINS adds local/staging origins and can never open it to everyone."""
from app.config import Settings

PROD = ["https://learnify-lfhf.onrender.com", "https://studymind-web.onrender.com", "https://dashboard.aismartlearner.com", "https://ciquis.com", "https://www.ciquis.com"]


def settings(extra=""):
    return Settings(openai_api_key="x", jwt_secret_key="y" * 40, cors_allowed_origins=extra)


def test_default_is_exactly_the_production_list():
    assert settings().cors_origin_list == PROD


def test_extra_origins_are_added_after_the_production_ones():
    assert settings("http://localhost:3000, http://127.0.0.1:3100/").cors_origin_list == PROD + ["http://localhost:3000", "http://127.0.0.1:3100"]


def test_a_wildcard_is_ignored_so_credentials_are_never_opened_to_everyone():
    assert "*" not in settings("*, http://localhost:3000").cors_origin_list
    assert settings("*").cors_origin_list == PROD


def test_duplicates_and_blanks_are_dropped():
    assert settings(" , https://ciquis.com, http://localhost:3000, http://localhost:3000").cors_origin_list == PROD + ["http://localhost:3000"]


def test_the_middleware_uses_the_configured_list(monkeypatch):
    # Inject settings into create_app instead of touching the cached get_settings(): clearing that cache would change global state
    # for every test that runs after this one.
    import app.api.main as main
    monkeypatch.setattr(main, "get_settings", lambda: settings("http://localhost:3000"))
    cors = next(m for m in main.create_app().user_middleware if m.cls.__name__ == "CORSMiddleware")
    assert "http://localhost:3000" in cors.kwargs["allow_origins"] and "https://ciquis.com" in cors.kwargs["allow_origins"]
