"""Stripe mode handling: the key decides the mode, and everything Stripe reports back must be in that same mode."""
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest

from app.billing import stripe_checkout
from app.billing.stripe_lifecycle import payment_reversal_status
from app.billing.stripe_webhook import InvalidStripeWebhook, retrieve_paid_checkout, validate_paid_checkout


def key(value):
    return patch.object(stripe_checkout, "get_settings", return_value=SimpleNamespace(studymind_stripe_secret_key=value))


def session(livemode):
    uid = str(uuid4())
    return {"id": "cs_x", "livemode": livemode, "mode": "payment", "payment_status": "paid", "status": "complete", "currency": "gbp",
            "amount_total": 2000, "client_reference_id": uid, "payment_intent": "pi_1",
            "metadata": {"studymind_user_id": uid, "studymind_product": "plus_28d_v1"}}


def charge(livemode):
    return {"id": "pi_1", "latest_charge": {"livemode": livemode, "payment_intent": "pi_1", "amount": 2000, "amount_refunded": 0, "refunded": False, "disputed": False}}


def test_live_key_means_live_mode_and_test_key_means_test_mode():
    with key("sk_live_abc"):
        assert stripe_checkout.live_mode() is True
    with key("sk_test_abc"):
        assert stripe_checkout.live_mode() is False


def test_live_key_accepts_only_live_sessions():
    with key("sk_live_abc"):
        validate_paid_checkout(session(True))
        with pytest.raises(InvalidStripeWebhook):
            validate_paid_checkout(session(False))


def test_test_key_accepts_only_test_sessions():
    with key("sk_test_abc"):
        validate_paid_checkout(session(False))
        with pytest.raises(InvalidStripeWebhook):
            validate_paid_checkout(session(True))


@pytest.mark.asyncio
@pytest.mark.parametrize("secret,sid", [("sk_live_abc", "cs_test_1"), ("sk_test_abc", "cs_live_1"), ("sk_live_abc", "pi_1")])
async def test_checkout_session_id_must_match_the_key_mode(secret, sid):
    with key(secret), pytest.raises(InvalidStripeWebhook):
        await retrieve_paid_checkout(sid)      # refused before any network call


def test_refund_state_follows_the_same_rule():
    with key("sk_live_abc"):
        assert payment_reversal_status(charge(True)) == "active"
        with pytest.raises(InvalidStripeWebhook):
            payment_reversal_status(charge(False))
    with key("sk_test_abc"):
        assert payment_reversal_status(charge(False)) == "active"
        with pytest.raises(InvalidStripeWebhook):
            payment_reversal_status(charge(True))
