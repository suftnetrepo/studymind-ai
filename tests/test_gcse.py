"""GCSE learning pathway: flag, gating, registration, enrolment, profile protection, school-age tutor rules."""
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import FastAPI, HTTPException
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app import gcse
from app.agents.rag_pipeline import build_system_prompt, YOUNG_LEARNER_RULES
from app.api.auth import router
from app.config import Settings
from app.db.engine import get_db
from app.db.schemas import RegisterRequest


def set_flag(monkeypatch, enabled: bool, internal: str = ""):
    monkeypatch.setattr(gcse, "get_settings", lambda: SimpleNamespace(
        gcse_enabled=enabled,
        gcse_internal_email_list=[e.strip().lower() for e in internal.split(",") if e.strip()],
    ))


def module(meta=None, owner=None, status="active", access="class"):
    return SimpleNamespace(id=uuid4(), owner_id=owner or uuid4(), module_metadata=meta, status=status, access_type=access)


def student(email="kid@example.com", role="student", profile=None):
    return SimpleNamespace(id=uuid4(), email=email, role=role, profile=profile,
                           learning_profile={"type": "gcse"} if isinstance((profile or {}).get("gcse"), dict) else None)


GCSE_META = {"gcse": {"published": True, "board": "AQA"}}


# ── Config ──────────────────────────────────────────────────────────────────

def test_flag_is_off_by_default():
    s = Settings(openai_api_key="x", jwt_secret_key="y" * 40)
    assert s.gcse_enabled is False
    assert s.gcse_internal_email_list == []


def test_internal_emails_are_trimmed_and_lowercased():
    s = Settings(openai_api_key="x", jwt_secret_key="y" * 40, gcse_internal_emails=" A@x.com, ,b@Y.com ")
    assert s.gcse_internal_email_list == ["a@x.com", "b@y.com"]


# ── Who may use GCSE ────────────────────────────────────────────────────────

def test_closed_for_ordinary_students(monkeypatch):
    set_flag(monkeypatch, False)
    assert gcse.gcse_open_to(student()) is False


def test_open_to_everyone_when_enabled(monkeypatch):
    set_flag(monkeypatch, True)
    assert gcse.gcse_open_to(student()) is True


def test_open_to_admins_and_internal_accounts_when_disabled(monkeypatch):
    set_flag(monkeypatch, False, internal="Tester@Example.com")
    assert gcse.gcse_open_to(student(role="admin")) is True
    assert gcse.gcse_open_to(student(email="tester@example.com")) is True
    assert gcse.gcse_open_to(email="TESTER@example.com") is True
    assert gcse.gcse_open_to(student(email="other@example.com")) is False


# ── Module visibility ───────────────────────────────────────────────────────

def test_gcse_module_is_hidden_while_closed(monkeypatch):
    set_flag(monkeypatch, False)
    with pytest.raises(HTTPException) as exc:
        gcse.assert_gcse_module_visible(module(GCSE_META), student())
    assert exc.value.status_code == 404  # 404, not 403: existence is not revealed


def test_gcse_module_visible_when_open_or_owner(monkeypatch):
    m = module(GCSE_META)
    set_flag(monkeypatch, True)
    gcse.assert_gcse_module_visible(m, student())
    set_flag(monkeypatch, False)
    owner = SimpleNamespace(id=m.owner_id, email="o@example.com", role="lecturer")
    gcse.assert_gcse_module_visible(m, owner)


def test_ordinary_modules_are_never_affected(monkeypatch):
    set_flag(monkeypatch, False)
    gcse.assert_gcse_module_visible(module(None), student())
    gcse.assert_gcse_module_visible(module({"emoji": "📘"}), student())
    gcse.assert_gcse_module_visible(SimpleNamespace(id=uuid4(), owner_id=uuid4()), student())  # no module_metadata at all


def test_published_means_flagged_active_class_module():
    assert gcse.is_published_gcse_module(module(GCSE_META)) is True
    assert gcse.is_published_gcse_module(module({"gcse": {"published": False}})) is False
    assert gcse.is_published_gcse_module(module(GCSE_META, status="draft")) is False
    assert gcse.is_published_gcse_module(module(GCSE_META, access="personal")) is False
    assert gcse.is_published_gcse_module(module({"emoji": "x"})) is False


# ── Profile protection ──────────────────────────────────────────────────────

def test_user_cannot_add_the_gcse_marker():
    assert gcse.merge_profile_update(None, {"gcse": {"since": "x"}, "bio": "hi"}) == {"bio": "hi"}
    assert gcse.merge_profile_update({"bio": "a"}, {"gcse": {"since": "x"}}) == {}


def test_user_cannot_remove_or_change_the_gcse_marker():
    existing = {"gcse": {"since": "2026-12-01"}, "bio": "a"}
    assert gcse.merge_profile_update(existing, {"bio": "b"}) == {"bio": "b", "gcse": {"since": "2026-12-01"}}
    assert gcse.merge_profile_update(existing, {"gcse": {"since": "forged"}})["gcse"] == {"since": "2026-12-01"}


# ── Tutor prompt ────────────────────────────────────────────────────────────

def test_default_tutor_prompt_is_unchanged_for_everyone_else():
    assert YOUNG_LEARNER_RULES not in build_system_prompt("normal")
    assert build_system_prompt("normal") == build_system_prompt("normal", None)
    assert "GCSE STUDENT" not in build_system_prompt("simple", "something-else")


def test_gcse_modules_get_school_age_rules():
    p = build_system_prompt("normal", "gcse")
    assert "AGED 14 TO 16" in p and "off-topic" in p and "trusted" in p and "official mark" in p


# ── Registration ────────────────────────────────────────────────────────────

class FakeDb:
    def __init__(self):
        self.added = []

    async def execute(self, *_a, **_k):
        return SimpleNamespace(scalar_one_or_none=lambda: None)

    def add(self, obj):
        self.added.append(obj)

    async def commit(self):
        pass

    async def refresh(self, obj):
        obj.created_at = obj.created_at if getattr(obj, "created_at", None) else __import__("datetime").datetime.now()


async def post_register(monkeypatch, payload, enabled, internal="", roles="self_learner"):
    import app.api.auth as auth
    set_flag(monkeypatch, enabled, internal)
    monkeypatch.setattr(auth, "get_settings", lambda: SimpleNamespace(enabled_role_list=roles.split(","), gcse_enabled=enabled))
    enrol = AsyncMock(return_value=2)
    monkeypatch.setattr(auth, "ensure_gcse_enrolments", enrol)
    monkeypatch.setattr(auth, "send_welcome_email", lambda *a, **k: None)
    db = FakeDb()
    app = FastAPI(); app.include_router(router); app.dependency_overrides[get_db] = lambda: db
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        r = await c.post("/api/auth/register", json=payload)
    return r, db, enrol


BODY = {"email": "kid@example.com", "password": "Revise2027x", "full_name": "Sam Student", "role": "student", "learning_profile": "gcse"}


@pytest.mark.asyncio
async def test_gcse_signup_refused_while_disabled(monkeypatch):
    r, db, enrol = await post_register(monkeypatch, BODY, enabled=False)
    assert r.status_code == 403 and db.added == [] and not enrol.await_count


@pytest.mark.asyncio
async def test_gcse_signup_allowed_for_internal_account_while_disabled(monkeypatch):
    r, db, enrol = await post_register(monkeypatch, BODY, enabled=False, internal="kid@example.com")
    assert r.status_code == 201 and enrol.await_count == 1


@pytest.mark.asyncio
async def test_gcse_signup_creates_a_student_with_the_marker_and_enrols(monkeypatch):
    r, db, enrol = await post_register(monkeypatch, BODY, enabled=True)  # student sign-up itself is closed (roles=self_learner)
    assert r.status_code == 201
    user = db.added[0]
    assert user.role == "student" and "gcse" in user.profile and enrol.await_count == 1


@pytest.mark.asyncio
async def test_gcse_signup_must_be_a_student(monkeypatch):
    r, db, _ = await post_register(monkeypatch, {**BODY, "role": "lecturer"}, enabled=True)
    assert r.status_code == 422 and db.added == []


@pytest.mark.asyncio
async def test_plain_student_signup_is_still_gated_by_enabled_roles(monkeypatch):
    plain = {k: v for k, v in BODY.items() if k != "learning_profile"}
    r, db, enrol = await post_register(monkeypatch, plain, enabled=True)  # flag on must not open general student sign-up
    assert r.status_code == 403 and db.added == [] and not enrol.await_count


@pytest.mark.asyncio
async def test_non_gcse_signup_is_unchanged(monkeypatch):
    plain = {k: v for k, v in BODY.items() if k != "learning_profile"}
    r, db, enrol = await post_register(monkeypatch, {**plain, "role": "self_learner"}, enabled=False)
    assert r.status_code == 201 and db.added[0].profile is None and not enrol.await_count


def test_unknown_learning_profile_is_rejected():
    with pytest.raises(ValidationError):
        RegisterRequest(**{**BODY, "learning_profile": "alevel"})


# ── Auto-enrolment ──────────────────────────────────────────────────────────

class EnrolDb:
    def __init__(self, modules, enrolled_ids):
        self._results = [
            SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: modules)),
            SimpleNamespace(all=lambda: [(i,) for i in enrolled_ids]),
        ]
        self.added, self.commits, self.rollbacks = [], 0, 0

    async def execute(self, *_a, **_k):
        return self._results.pop(0)

    def add(self, obj):
        self.added.append(obj)

    @asynccontextmanager
    async def begin_nested(self):
        yield

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1


@pytest.mark.asyncio
async def test_enrols_only_in_published_gcse_modules_not_already_joined(monkeypatch):
    set_flag(monkeypatch, True)
    maths, chem, draft, other = module(GCSE_META), module(GCSE_META), module({"gcse": {"published": False}}), module({"emoji": "x"})
    db = EnrolDb([maths, chem, draft, other], enrolled_ids=[chem.id])
    n = await gcse.ensure_gcse_enrolments(db, student(profile={"gcse": {}}))
    assert n == 1 and [e.module_id for e in db.added] == [maths.id]


@pytest.mark.asyncio
async def test_enrolment_is_idempotent_on_rerun(monkeypatch):
    set_flag(monkeypatch, True)
    maths = module(GCSE_META)
    db = EnrolDb([maths], enrolled_ids=[maths.id])
    assert await gcse.ensure_gcse_enrolments(db, student(profile={"gcse": {}})) == 0 and db.added == []


@pytest.mark.asyncio
async def test_no_enrolment_without_profile_or_while_closed(monkeypatch):
    set_flag(monkeypatch, True)
    db = EnrolDb([module(GCSE_META)], [])
    assert await gcse.ensure_gcse_enrolments(db, student()) == 0 and db.added == []  # no GCSE profile
    set_flag(monkeypatch, False)
    assert await gcse.ensure_gcse_enrolments(db, student(profile={"gcse": {}})) == 0 and db.added == []


@pytest.mark.asyncio
async def test_enrolment_failure_never_raises_and_rolls_back(monkeypatch):
    set_flag(monkeypatch, True)
    db = EnrolDb([], [])
    db.execute = AsyncMock(side_effect=RuntimeError("db down"))
    assert await gcse.ensure_gcse_enrolments(db, student(profile={"gcse": {}})) == 0
    assert db.rollbacks == 1


# ── System-managed modules cannot be left ───────────────────────────────────

class LeaveDb:
    def __init__(self):
        self.enrolment = SimpleNamespace(id=uuid4())
        self.deleted, self.commits = [], 0

    async def execute(self, *_a, **_k):
        return SimpleNamespace(scalar_one_or_none=lambda: self.enrolment)

    async def delete(self, obj):
        self.deleted.append(obj)

    async def commit(self):
        self.commits += 1


@pytest.mark.asyncio
async def test_a_student_cannot_leave_a_gcse_module(monkeypatch):
    from app.api import modules
    m = module(GCSE_META)
    monkeypatch.setattr(modules, "_get_module_or_404", AsyncMock(return_value=m))
    db = LeaveDb()
    with pytest.raises(HTTPException) as exc:
        await modules.leave_module(m.id, db=db, current_user=student())
    assert exc.value.status_code == 403 and "can't be left" in exc.value.detail
    assert db.deleted == [] and db.commits == 0  # nothing was removed


@pytest.mark.asyncio
async def test_leaving_an_ordinary_module_still_works(monkeypatch):
    from app.api import modules
    m = module(None)
    monkeypatch.setattr(modules, "_get_module_or_404", AsyncMock(return_value=m))
    db = LeaveDb()
    await modules.leave_module(m.id, db=db, current_user=student())
    assert db.deleted == [db.enrolment] and db.commits == 1


@pytest.mark.asyncio
async def test_the_restriction_holds_even_while_gcse_is_closed(monkeypatch):
    from app.api import modules
    set_flag(monkeypatch, False)
    m = module(GCSE_META)
    monkeypatch.setattr(modules, "_get_module_or_404", AsyncMock(return_value=m))
    with pytest.raises(HTTPException) as exc:
        await modules.leave_module(m.id, db=LeaveDb(), current_user=student())
    assert exc.value.status_code == 403


def test_module_schema_marks_system_managed_modules():
    from app.db.schemas import ModuleSchema
    assert ModuleSchema.model_fields["system_managed"].default is False


@pytest.mark.asyncio
async def test_the_module_detail_marks_gcse_modules_system_managed(monkeypatch):
    """The module page reads the detail endpoint (not the list), so it must carry the flag that hides the Leave action."""
    from datetime import datetime, timezone
    from app.api import modules
    from app.db.models import Module

    def real_module(meta):
        return Module(id=uuid4(), title="GCSE Mathematics", owner_id=uuid4(), access_type="class", status="active", course_code=None,
                      description=None, module_metadata=meta, created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc))

    class Db:
        async def execute(self, *_a, **_k):
            return SimpleNamespace(scalar=lambda: 3)

    for meta, expected in ((GCSE_META, True), (None, False), ({"emoji": "x"}, False)):
        m = real_module(meta)
        monkeypatch.setattr(modules, "_get_accessible_module", AsyncMock(return_value=m))
        detail = await modules.get_module(m.id, db=Db(), current_user=student())
        assert detail.system_managed is expected, meta
