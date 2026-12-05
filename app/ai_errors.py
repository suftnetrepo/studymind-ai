"""
Telling "the AI provider (or search service) is unavailable" apart from "something is wrong with the request".

Students must never see provider text (billing links, key hints, rate-limit detail), and must never be told their file is at fault
when the service was down. Provider failures answer 503 (never 429: the web app reads 429 as "you used your allowance").
"""
from __future__ import annotations

AI_UNAVAILABLE = "ai_unavailable"
UNAVAILABLE_MESSAGE = "The AI service is temporarily unavailable. Please try again in a few minutes."
INDEX_UNAVAILABLE_MESSAGE = "The AI service was unavailable while indexing this file. Your file is fine: upload it again in a few minutes."

_MAX_CHAIN = 8


def _is_provider(exc: BaseException) -> bool:
    import openai

    if isinstance(exc, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                        openai.AuthenticationError, openai.PermissionDeniedError, openai.InternalServerError)):
        return True
    if isinstance(exc, openai.APIStatusError):
        return exc.status_code >= 500 or exc.status_code in (402, 429)
    try:  # the search service (Typesense) being down or misconfigured is the same kind of failure for a student
        import typesense.exceptions as ts
    except ImportError:
        return False
    return isinstance(exc, (ts.ServiceUnavailable, ts.Timeout, ts.HTTPStatus0Error, ts.ServerError, ts.RequestUnauthorized))


def is_provider_error(exc: BaseException | None) -> bool:
    """True if `exc`, or anything it was raised from, is a provider or search-service availability failure. Bad requests are not."""
    seen = 0
    while exc is not None and seen < _MAX_CHAIN:
        if _is_provider(exc):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False
