"""Canonical entitlements: no client-side activation or unauthenticated reads."""
from types import SimpleNamespace
from unittest.mock import AsyncMock
from unittest.mock import patch
from uuid import uuid4

import pytest

from app.api.entitlements import my_entitlements, router
from app.billing import stripe_checkout


class _Scalars:
    def __init__(self, rows): self.rows = rows
    def scalars(self): return self
    def all(self): return self.rows


@pytest.mark.asyncio
async def test_free_user_entitlement_response():
    db = SimpleNamespace(execute=AsyncMock(return_value=_Scalars([])))
    response = await my_entitlements(db, SimpleNamespace(id=uuid4()))
    assert response["plan"] == "free"
    assert response["features"]["chat"] == {"limit": 10, "used": 0, "remaining": 10}
    assert response["features"]["quiz"]["limit"] == 2
    assert response["allowances"]["chats"] == {"limit": 10, "remaining": 10}
    assert response["allowances"]["quizzes"]["limit"] == 2
    assert response["enforcement_enabled"] is False
    assert db.execute.await_count == 2


def test_entitlement_endpoint_read_only():
    routes = [r for r in router.routes if r.path == "/api/me/entitlements"]
    assert len(routes) == 1
    assert routes[0].methods == {"GET"}


def test_entitlement_schema_is_bound_to_canonical_user():
    from app.db.models import StudyMindEntitlement
    assert "user_id" in StudyMindEntitlement.__table__.columns
    assert "stripe_checkout_session_id" in StudyMindEntitlement.__table__.columns


def test_web_entitlements_alias_is_registered():
    paths = {r.path for r in router.routes}
    assert "/api/auth/me/entitlements" in paths
    assert "/api/me/entitlements" in paths


def _billing(secret, enabled=True):
    return patch.object(stripe_checkout, "get_settings", return_value=SimpleNamespace(
        studymind_billing_enabled=enabled, studymind_stripe_secret_key=secret, studymind_stripe_webhook_secret="whsec_x", app_env="production",
        studymind_checkout_success_url="https://ciquis.com/my-learning/plans?checkout=success",
        studymind_checkout_cancel_url="https://ciquis.com/my-learning/plans?checkout=cancelled"))


async def _entitlement(rows):
    db = SimpleNamespace(execute=AsyncMock(return_value=_Scalars(rows)))
    return await my_entitlements(db, SimpleNamespace(id=uuid4()))


@pytest.mark.asyncio
@pytest.mark.parametrize("secret,test_mode", [("sk_live_abc", False), ("sk_test_abc", True)])
async def test_purchase_available_with_key_mode_reported(secret, test_mode):
    with _billing(secret):
        response = await _entitlement([])
    assert response["purchase_available"] is True
    assert response["test_mode"] is test_mode


@pytest.mark.asyncio
@pytest.mark.parametrize("secret", ["sk_live_abc", "sk_test_abc", ""])
async def test_billing_disabled_is_never_test_mode(secret):
    with _billing(secret, enabled=False):
        response = await _entitlement([])
    assert response["purchase_available"] is False
    assert response["test_mode"] is False


@pytest.mark.asyncio
async def test_plus_response_carries_test_mode_too():
    from datetime import datetime, timedelta, timezone
    now = datetime.now(timezone.utc)
    row = SimpleNamespace(starts_at=now - timedelta(days=1), expires_at=now + timedelta(days=27), feature_limits={"chat": 5})
    db = SimpleNamespace(execute=AsyncMock(side_effect=[_Scalars([row]), _Scalars([])]))
    with _billing("sk_live_abc"):
        response = await my_entitlements(db, SimpleNamespace(id=uuid4()))
    assert response["plan"] == "plus" and response["purchase_available"] is True and response["test_mode"] is False
