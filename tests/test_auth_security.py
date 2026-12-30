"""Password recovery, login and disclosure rules, exercised through the API against the local test database."""
import re
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select

from app.api import auth as auth_api
from app.auth.security import hash_password, hash_refresh_token, verify_login, verify_password
from app.db.models import MagicToken, PasswordResetToken, User
from tests.test_v1_documents import client, db, pytestmark, sync_engine  # noqa: F401 — fixtures / DB skip

REQUEST, CONFIRM = "/api/auth/password-recovery/request", "/api/auth/password-recovery/confirm"
OLD, NEW = "OldPassword123", "NewPassword456"


@pytest.fixture
def sent(monkeypatch):
    """Recovery switched on, with emails captured instead of sent."""
    out = []

    async def capture(email, name, token):
        out.append((email, token))
        return True

    monkeypatch.setattr(auth_api, "recovery_configured", lambda: True)
    monkeypatch.setattr(auth_api, "send_recovery_email", capture)
    auth_api._RESET_ATTEMPTS.clear()
    yield out
    auth_api._RESET_ATTEMPTS.clear()


@pytest.fixture
def user(db):
    row = User(id=uuid.uuid4(), email="learner@example.com", password_hash=hash_password(OLD), full_name="Learner", role="student")
    db.add(row)
    db.commit()
    return row


def login(client, password, email="learner@example.com"):
    return client.post("/api/auth/login", json={"email": email, "password": password})


def ask(client, email="learner@example.com"):
    auth_api._RESET_ATTEMPTS.clear()     # leaves only the shared per-account limit in play
    return client.post(REQUEST, json={"email": email})


def test_retired_reset_paths_give_nothing_away(client, db, user):
    for path, body in (("request", {"email": user.email}), ("request", {"email": "nobody@example.com"}),
                       ("confirm", {"token": "x" * 43, "new_password": NEW}), ("request", None)):
        r = client.post(f"/api/auth/password-reset/{path}", json=body)
        assert r.status_code == 410 and set(r.json()) == {"detail"}
    assert db.scalars(select(PasswordResetToken)).all() == []
    assert login(client, OLD).status_code == 200


def test_request_never_returns_the_token_and_stores_only_a_hash(client, db, user, sent):
    r = ask(client)
    (email, token), = sent
    assert r.status_code == 202 and email == user.email and token not in r.text
    row = db.scalars(select(PasswordResetToken)).one()
    assert token not in row.token_hash and re.fullmatch(r"[0-9a-f]{64}", row.token_hash)
    assert row.expires_at <= datetime.now(timezone.utc) + timedelta(minutes=30)


def test_request_answers_the_same_for_unknown_and_inactive_accounts(client, db, user, sent):
    known = ask(client)
    unknown = ask(client, "nobody@example.com")
    user.is_active = False
    db.commit()
    inactive = ask(client)
    assert known.status_code == unknown.status_code == inactive.status_code == 202
    assert known.content == unknown.content == inactive.content
    assert len(sent) == 1


def test_a_failed_delivery_is_not_visible_to_the_caller(client, user, sent, monkeypatch):
    async def fail(*_):
        raise RuntimeError("provider down")
    monkeypatch.setattr(auth_api, "send_recovery_email", fail)
    assert ask(client).status_code == 202


def test_reset_changes_the_password_once_and_signs_out_everywhere(client, db, user, sent):
    session = login(client, OLD).json()
    db.add(MagicToken(user_id=user.id, token_hash="m" * 64, expires_at=datetime.now(timezone.utc) + timedelta(minutes=10), used=False))
    db.commit()
    ask(client)
    token = sent[0][1]
    assert client.post(CONFIRM, json={"token": token, "new_password": NEW}).status_code == 204
    assert login(client, OLD).status_code == 401 and login(client, NEW).status_code == 200
    assert client.post("/api/auth/refresh", json={"refresh_token": session["refresh_token"]}).status_code == 401
    assert db.scalars(select(MagicToken)).all() == []
    replay = client.post(CONFIRM, json={"token": token, "new_password": "Attacker789"})
    assert replay.status_code == 400 and login(client, NEW).status_code == 200


def test_expired_unknown_and_foreign_tokens_are_refused_alike(client, db, user, sent):
    ask(client)
    db.scalars(select(PasswordResetToken)).one().expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    # A token issued by the retired endpoint sits in the same table but was hashed as a plain SHA-256.
    legacy = "legacy-token-" + "x" * 40
    db.add(PasswordResetToken(user_id=user.id, token_hash=hash_refresh_token(legacy),
                              expires_at=datetime.now(timezone.utc) + timedelta(hours=1), used=False))
    db.commit()
    answers = [client.post(CONFIRM, json={"token": t, "new_password": NEW}) for t in (sent[0][1], "u" * 64, legacy)]
    assert {r.status_code for r in answers} == {400} and len({r.content for r in answers}) == 1
    assert login(client, OLD).status_code == 200


def test_only_the_newest_link_works(client, user, sent):
    ask(client)
    ask(client)
    old, new = sent[0][1], sent[1][1]
    assert client.post(CONFIRM, json={"token": old, "new_password": NEW}).status_code == 400
    assert client.post(CONFIRM, json={"token": new, "new_password": NEW}).status_code == 204


def test_a_weak_password_does_not_use_up_the_link(client, user, sent):
    ask(client)
    token = sent[0][1]
    for weak in ("short1A", "nouppercase1", "NoDigitsHere"):
        assert client.post(CONFIRM, json={"token": token, "new_password": weak}).status_code == 422
    assert client.post(CONFIRM, json={"token": token, "new_password": NEW}).status_code == 204


def test_links_per_account_are_limited_across_workers_without_saying_so(client, user, sent):
    answers = [ask(client) for _ in range(5)]
    assert len(sent) == 3
    assert {(r.status_code, r.content) for r in answers} == {(202, answers[0].content)}


def test_repeated_requests_from_one_caller_are_throttled(client, sent):
    codes = [client.post(REQUEST, json={"email": "nobody@example.com"}).status_code for _ in range(4)]
    assert codes == [202, 202, 202, 429]


def test_login_treats_unknown_wrong_and_passwordless_accounts_alike(client, db, user):
    db.add(User(id=uuid.uuid4(), email="platform@example.com", password_hash="!", full_name="Platform", role="student"))
    db.commit()
    answers = [login(client, "Wrong12345"), login(client, OLD, "nobody@example.com"), login(client, "!", "platform@example.com")]
    assert {r.status_code for r in answers} == {401} and len({r.content for r in answers}) == 1


def test_password_check_always_does_the_hashing_work(monkeypatch):
    from app.auth import security
    calls = []
    monkeypatch.setattr(security, "verify_password", lambda plain, hashed: calls.append(hashed) or True)
    assert verify_login("x", None) is False and verify_login("x", "!") is False
    assert len(calls) == 2 and all(h.startswith("$2") for h in calls)
    assert verify_password("x", "!") is False


def test_internal_details_are_not_public(client, user):
    assert client.get("/api/stats").status_code in (401, 403)
    token = login(client, OLD).json()["access_token"]
    assert client.get("/api/stats", headers={"Authorization": f"Bearer {token}"}).status_code == 403
    assert client.get("/api/debug/typesense", headers={"Authorization": f"Bearer {token}"}).status_code == 404
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"}).status_code == 200


def test_no_response_schema_or_log_line_carries_a_secret(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    assert not [n for n, s in schemas.items() if {"password_hash", "token_hash", "key_hash", "dev_token"} & set(s.get("properties", {}))]
    from pathlib import Path
    source = "\n".join(p.read_text() for p in Path("app").rglob("*.py"))
    assert "dev_token" not in source and "temp_password_hint" not in source
