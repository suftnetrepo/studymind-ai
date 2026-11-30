"""AI provider unavailable: classification, plain 503s, friendly indexing failures, and allowances never consumed by a failed request."""
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import httpx
import openai
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import ai_errors
from app.ai_errors import AI_UNAVAILABLE, INDEX_UNAVAILABLE_MESSAGE, UNAVAILABLE_MESSAGE, is_provider_error

REQ = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
BILLING = "You have no credits remaining. Add credits at https://platform.openai.com/settings/organization/billing/"


def status_error(cls, code):
    return cls(BILLING, response=httpx.Response(code, request=REQ), body={"code": "credit_balance_exhausted"})


# ── Classification ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("exc", [
    status_error(openai.RateLimitError, 429), status_error(openai.AuthenticationError, 401), status_error(openai.PermissionDeniedError, 403),
    status_error(openai.InternalServerError, 500), openai.APIConnectionError(request=REQ), openai.APITimeoutError(request=REQ),
    status_error(openai.APIStatusError, 502), status_error(openai.APIStatusError, 402),
])
def test_provider_failures_are_recognised(exc):
    assert is_provider_error(exc) is True


@pytest.mark.parametrize("exc", [
    status_error(openai.BadRequestError, 400), status_error(openai.NotFoundError, 404), status_error(openai.UnprocessableEntityError, 422),
    ValueError("Extracted text is empty"), KeyError("x"), RuntimeError("boom"), None,
])
def test_request_problems_and_ordinary_bugs_are_not_provider_failures(exc):
    assert is_provider_error(exc) is False


def test_a_wrapped_provider_failure_is_still_recognised():
    try:
        try:
            raise status_error(openai.RateLimitError, 429)
        except openai.RateLimitError as inner:
            raise RuntimeError("retries exhausted") from inner
    except RuntimeError as outer:
        assert is_provider_error(outer) is True


def test_a_very_long_chain_does_not_loop_forever():
    exc = RuntimeError("0")
    cur = exc
    for i in range(50):
        nxt = RuntimeError(str(i)); cur.__cause__ = nxt; cur = nxt
    assert is_provider_error(exc) is False


def test_search_service_outage_counts_too():
    import typesense.exceptions as ts
    for cls in (ts.ServiceUnavailable, ts.Timeout, ts.HTTPStatus0Error, ts.ServerError, ts.RequestUnauthorized):
        assert is_provider_error(cls("x")) is True, cls.__name__            # includes a rejected API key: a student cannot fix it either
    for cls in (ts.ObjectNotFound, ts.RequestMalformed, ts.ObjectUnprocessable):
        assert is_provider_error(cls("x")) is False, cls.__name__


# ── HTTP: a plain 503, never provider text, never 429 ───────────────────────

def client():
    from app.api.main import create_app
    app = create_app()
    r = FastAPI.router if False else None
    @app.get("/_t/provider")
    async def provider():
        raise status_error(openai.RateLimitError, 429)
    @app.get("/_t/bug")
    async def bug():
        raise ValueError("a real bug")
    return TestClient(app, raise_server_exceptions=False)


def test_a_provider_failure_is_a_plain_503_with_no_provider_text():
    r = client().get("/_t/provider")
    assert r.status_code == 503 and r.status_code != 429
    assert r.json() == {"detail": UNAVAILABLE_MESSAGE, "code": AI_UNAVAILABLE}
    assert "credit" not in r.text.lower() and "billing" not in r.text.lower() and "openai" not in r.text.lower()
    assert r.headers.get("retry-after") == "60"


def test_other_errors_keep_the_default_500():
    r = client().get("/_t/bug")
    assert r.status_code == 500 and r.text == "Internal Server Error"


# ── Indexing: the student is not told their file is at fault ─────────────────

def ingestor(embed_error):
    from app.ingestion.ingestor import DocumentIngestor
    ing = DocumentIngestor.__new__(DocumentIngestor)
    ing._embed_model = SimpleNamespace(get_text_embedding_batch=lambda *_a, **_k: (_ for _ in ()).throw(embed_error))
    ing._ts_client = SimpleNamespace()
    return ing


def test_indexing_during_a_provider_outage_reports_the_service_not_the_file():
    r = ingestor(status_error(openai.RateLimitError, 429)).ingest("notes.txt", b"Some real study notes about standard form.", str(uuid4()))
    assert r["status"] == "failed" and r["error_code"] == AI_UNAVAILABLE and r["error"] == INDEX_UNAVAILABLE_MESSAGE
    assert "credit" not in r["error"].lower() and "billing" not in r["error"].lower()


def test_an_ordinary_indexing_failure_is_unchanged():
    r = ingestor(RuntimeError("tokenizer failed")).ingest("notes.txt", b"Some real study notes.", str(uuid4()))
    assert r["status"] == "failed" and r["error_code"] is None and r["error"] == "tokenizer failed"
    empty = ingestor(RuntimeError("x")).ingest("blank.txt", b"   \n", str(uuid4()))
    assert empty["error_code"] is None and "empty" in empty["error"].lower()


# ── Allowances: a failed AI request never costs the student ──────────────────

class Spy:
    def __init__(self):
        self.reserved, self.refunded = [], []


@pytest.fixture
def quota(monkeypatch):
    from app.usage import studymind_guard as g
    spy = Spy()

    @asynccontextmanager
    async def fake_session():
        class S:
            def begin(self):
                @asynccontextmanager
                async def b():
                    yield
                return b()
        yield S()

    async def reserve(_s, user, feature):
        spy.reserved.append(feature); return {"period_start": "2026-12-01"}

    async def refund(_s, user, feature, period):
        spy.refunded.append(feature)

    monkeypatch.setattr(g, "get_settings", lambda: SimpleNamespace(studymind_quota_enabled=True))
    monkeypatch.setattr(g, "AsyncSessionLocal", fake_session)
    monkeypatch.setattr(g, "reserve_feature", reserve)
    monkeypatch.setattr(g, "refund_feature", refund)
    return spy, g


@pytest.mark.asyncio
@pytest.mark.parametrize("feature", ["chat", "quiz", "flashcards", "summary"])
async def test_a_provider_failure_refunds_the_allowance(quota, feature):
    spy, g = quota
    with pytest.raises(openai.RateLimitError):
        async with g.metered_generation(uuid4(), feature):
            raise status_error(openai.RateLimitError, 429)
    assert spy.reserved == [feature] and spy.refunded == [feature]   # reserved up front, handed straight back


@pytest.mark.asyncio
async def test_a_successful_request_keeps_its_charge(quota):
    spy, g = quota
    async with g.metered_generation(uuid4(), "chat"):
        pass
    assert spy.reserved == ["chat"] and spy.refunded == []


@pytest.mark.asyncio
async def test_timeouts_and_connection_errors_are_refunded_too(quota):
    spy, g = quota
    for exc in (openai.APITimeoutError(request=REQ), openai.APIConnectionError(request=REQ)):
        with pytest.raises(type(exc)):
            async with g.metered_generation(uuid4(), "quiz"):
                raise exc
    assert spy.refunded == ["quiz", "quiz"]


def test_uploads_are_not_metered():
    import re
    from pathlib import Path
    src = (Path(__file__).parent.parent / "app" / "api" / "modules.py").read_text()
    assert "metered_generation" not in src      # indexing a file never touches the student's AI allowance
