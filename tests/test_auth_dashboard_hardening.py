"""Tests for authentication resilience, registration validation, session guards, and Dashboard error handling."""

import json
import logging
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import sessionmaker

from app.database.models import Base
from app.repository.user_repository import UserRepository
from app.services.auth_service import MAX_BCRYPT_PASSWORD_BYTES, MIN_PASSWORD_LENGTH, AuthService

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeSessionState(dict):
    """Minimal dict subclass supporting attribute access like Streamlit session_state."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


@pytest.fixture
def isolated_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


# ── 1. Auth DB Error Handling ─────────────────────────────────────────────────

def test_login_db_failure_rolls_back_logs_and_returns_false(caplog):
    mock_db = MagicMock()
    mock_repo = MagicMock()
    mock_repo.get_user_by_email.side_effect = OperationalError(
        "SELECT * FROM users", {}, Exception("database is locked at /secret/interviews.db")
    )
    fake_state = _FakeSessionState()

    @contextmanager
    def _fake_get_db():
        yield mock_db

    with (
        patch("app.services.auth_service.get_db", _fake_get_db),
        patch("app.services.auth_service.UserRepository", return_value=mock_repo),
        patch("app.services.auth_service.st.session_state", fake_state),
        caplog.at_level(logging.ERROR, logger="app.services.auth_service"),
    ):
        ok = AuthService.login("user@example.com", "ValidPass123!")

    assert ok is False
    assert mock_db.rollback.called
    assert "Database error during login" in caplog.text
    assert dict(fake_state) == {}


def test_register_db_failure_rolls_back_logs_and_returns_safe_message(caplog):
    mock_db = MagicMock()
    mock_repo = MagicMock()
    mock_repo.get_user_by_email.return_value = None
    mock_repo.create_user.side_effect = OperationalError(
        "INSERT INTO users", {}, Exception("disk full at /secret/interviews.db")
    )
    fake_state = _FakeSessionState()

    @contextmanager
    def _fake_get_db():
        yield mock_db

    with (
        patch("app.services.auth_service.get_db", _fake_get_db),
        patch("app.services.auth_service.UserRepository", return_value=mock_repo),
        patch("app.services.auth_service.st.session_state", fake_state),
        caplog.at_level(logging.ERROR, logger="app.services.auth_service"),
    ):
        ok, msg = AuthService.register("newuser@example.com", "SuperSecret123!")

    assert ok is False
    assert msg == "Unable to complete registration right now. Please try again later."
    assert "sqlite" not in msg.lower()
    assert "secret" not in msg.lower()
    assert "insert" not in msg.lower()
    assert "SuperSecret123!" not in caplog.text
    assert mock_db.rollback.called
    assert "Database error during registration" in caplog.text
    assert dict(fake_state) == {}


def test_register_concurrent_duplicate_integrity_error_handled_safely(caplog):
    mock_db = MagicMock()
    mock_repo = MagicMock()
    # Simulate race condition: initial lookup returns None, insert hits UNIQUE constraint
    mock_repo.get_user_by_email.return_value = None
    mock_repo.create_user.side_effect = IntegrityError(
        "INSERT INTO users", {}, Exception("UNIQUE constraint failed: users.email")
    )
    fake_state = _FakeSessionState()

    @contextmanager
    def _fake_get_db():
        yield mock_db

    with (
        patch("app.services.auth_service.get_db", _fake_get_db),
        patch("app.services.auth_service.UserRepository", return_value=mock_repo),
        patch("app.services.auth_service.st.session_state", fake_state),
        caplog.at_level(logging.WARNING, logger="app.services.auth_service"),
    ):
        ok, msg = AuthService.register("race@example.com", "ValidPass123!")

    assert ok is False
    assert msg == "Email already exists."
    assert mock_db.rollback.called
    assert "integrity constraint" in caplog.text.lower()
    assert dict(fake_state) == {}


# ── 2. Registration Validation & Legacy Compatibility ─────────────────────────

@pytest.mark.parametrize(
    "bad_email",
    [
        "not-an-email",
        "@example.com",
        "user@",
        "user@domain",
        "user name@example.com",
        f"{'a' * 95}@example.com",
    ],
)
def test_register_rejects_invalid_email_format(bad_email):
    ok, msg = AuthService.register(bad_email, "ValidPass123!")
    assert ok is False
    assert msg == "Please enter a valid email address."


@pytest.mark.parametrize("short_password", ["a", "1234567", "short!"])
def test_register_rejects_passwords_shorter_than_minimum(short_password):
    ok, msg = AuthService.register("valid@example.com", short_password)
    assert ok is False
    assert msg == f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."


def test_register_accepts_min_length_enforces_max_bytes_and_preserves_legacy_login(isolated_db):
    @contextmanager
    def _fake_get_db():
        yield isolated_db

    fake_state = _FakeSessionState()
    with (
        patch("app.services.auth_service.get_db", _fake_get_db),
        patch("app.services.auth_service.st.session_state", fake_state),
    ):
        ok, msg = AuthService.register("exact8@example.com", "12345678")
        assert ok is True and msg == "Registration successful."

        too_long = "A" * (MAX_BCRYPT_PASSWORD_BYTES + 1)
        ok_long, msg_long = AuthService.register("toolong@example.com", too_long)
        assert ok_long is False
        assert "72" in msg_long

        # Legacy account with a 5-char password hash can still log in
        legacy_hash = AuthService.hash_password("oldpw")
        UserRepository(isolated_db).create_user("legacy@example.com", legacy_hash)
        assert AuthService.login("legacy@example.com", "oldpw") is True
        assert fake_state["user_email"] == "legacy@example.com"


# ── 3. Session Validation ─────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "bad_state",
    [
        {"logged_in": True},
        {"logged_in": True, "user_id": 1},
        {"logged_in": True, "user_email": "a@example.com"},
        {"logged_in": True, "user_id": None, "user_email": "a@example.com"},
        {"logged_in": True, "user_id": 0, "user_email": "a@example.com"},
        {"logged_in": True, "user_id": -3, "user_email": "a@example.com"},
        {"logged_in": True, "user_id": True, "user_email": "a@example.com"},
        {"logged_in": True, "user_id": "1", "user_email": "a@example.com"},
        {"logged_in": True, "user_id": 1, "user_email": "   "},
        {"logged_in": "yes", "user_id": 1, "user_email": "a@example.com"},
    ],
)
def test_require_auth_clears_invalid_partial_session_and_stops(bad_state):
    fake_state = _FakeSessionState(**bad_state, private_data="should-be-cleared")
    with (
        patch("app.services.auth_service.st.session_state", fake_state),
        patch("app.services.auth_service.st.warning") as mock_warn,
        patch("app.services.auth_service.st.stop", side_effect=RuntimeError("STOP")) as mock_stop,
    ):
        assert AuthService.has_valid_session() is False
        with pytest.raises(RuntimeError, match="STOP"):
            AuthService.require_auth()

    assert dict(fake_state) == {}
    assert mock_warn.called
    assert mock_stop.called


def test_clear_invalid_auth_state_preserves_unauthenticated_form_keys():
    fake_state = _FakeSessionState(log_email="typing@example.com", log_pass="secret")
    with patch("app.services.auth_service.st.session_state", fake_state):
        AuthService.clear_invalid_auth_state()
    assert fake_state["log_email"] == "typing@example.com"
    assert fake_state["log_pass"] == "secret"


# ── 4. Subprocess-Isolated Dashboard & Main AppTests ──────────────────────────

_SUBPROCESS_SCRIPT = r"""
import json
import sys
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

from app.database.connection import SessionLocal, engine, get_db
from app.repository.interview_repository import InterviewRepository
from app.repository.user_repository import UserRepository
from app.services.auth_service import AuthService

mode = sys.argv[1]

try:
    if mode == "dashboard_db_error":
        # Deliberately do NOT create tables so initial Dashboard DB load fails
        at = AppTest.from_file("app/pages/0_Dashboard.py", default_timeout=25)
        at.session_state["logged_in"] = True
        at.session_state["user_id"] = 1
        at.session_state["user_email"] = "dberr@example.com"
        at.run()
        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "errors": [e.value for e in at.error],
            "markdown": [m.value for m in at.markdown],
        }
    elif mode == "dashboard_pdf_error":
        InterviewRepository.create_tables()
        with get_db() as db:
            user = UserRepository(db).create_user(
                "pdferr@example.com",
                AuthService.hash_password("PdfErrPass123!"),
            )
            InterviewRepository(db).save_interview(
                session_id="pdf-err-session",
                user_id=user.id,
                role="Backend Developer",
                difficulty="Intermediate",
                resume_filename="resume.pdf",
                overall_score=7.5,
                recommendation_status="HIRE",
                questions_data=[
                    {
                        "question": "Explain indexing.",
                        "answer": "B-trees speed up lookups.",
                        "technical_score": 8,
                        "communication_score": 7,
                        "problem_solving": 8,
                        "confidence": 7,
                        "relevance_score": 8,
                        "summary": "Good fundamentals.",
                        "strengths": ["Clear"],
                        "weaknesses": [],
                        "improvements": [],
                    }
                ],
            )
            user_id = user.id

        at = AppTest.from_file("app/pages/0_Dashboard.py", default_timeout=25)
        at.session_state["logged_in"] = True
        at.session_state["user_id"] = user_id
        at.session_state["user_email"] = "pdferr@example.com"
        with patch(
            "app.services.report_service.generate_report",
            side_effect=RuntimeError("INTERNAL_PDF_SECRET=/private/data/interviews.db"),
        ) as mock_gen:
            at.run()
            calls_before_click = mock_gen.call_count
            prep_btn = next(b for b in at.button if "Prepare PDF Report" in b.label)
            prep_btn.click().run()
            calls_after_click = mock_gen.call_count
        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "errors": [e.value for e in at.error],
            "warnings": [w.value for w in at.warning],
            "captions": [c.value for c in at.caption],
            "markdown": [m.value for m in at.markdown],
            "calls_before_click": calls_before_click,
            "calls_after_click": calls_after_click,
        }
    elif mode == "main_partial_session":
        InterviewRepository.create_tables()
        at = AppTest.from_file("main.py", default_timeout=25)
        at.session_state["logged_in"] = True
        at.session_state["private_key"] = "stale"
        at.run()
        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "errors": [e.value for e in at.error],
            "tabs": [t.label for t in at.tabs],
            "has_private_key": "private_key" in at.session_state,
            "logged_in_present": "logged_in" in at.session_state,
        }
    else:
        raise AssertionError(f"Unknown mode: {mode}")

    print("HARDEN_RESULT:" + json.dumps(payload))
finally:
    SessionLocal.remove()
    engine.dispose()
"""


def _run_mode(tmp_path: Path, mode: str) -> tuple[dict, str]:
    db_file = tmp_path / f"{mode}.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["USE_MOCK_DATA"] = "true"
    env["GEMINI_API_KEY"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", _SUBPROCESS_SCRIPT, mode],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("HARDEN_RESULT:"))
    return json.loads(line.removeprefix("HARDEN_RESULT:")), proc.stderr


def test_dashboard_db_load_failure_shows_safe_error_and_stops_onboarding(tmp_path: Path):
    res, stderr = _run_mode(tmp_path, "dashboard_db_error")
    assert res["exceptions"] == []
    assert len(res["errors"]) == 1
    err = res["errors"][0]
    assert "Unable to load your dashboard records right now" in err
    assert "sqlite" not in err.lower()
    assert "no such table" not in err.lower()
    assert "SELECT" not in err
    assert "Dashboard: failed to load candidate records" in stderr

    combined_md = "\n".join(res["markdown"])
    assert "Your Interview Journey Starts Here" not in combined_md
    assert "Interview Readiness Index" not in combined_md


def test_dashboard_pdf_failure_hides_raw_exception_and_logs_server_side(tmp_path: Path):
    res, stderr = _run_mode(tmp_path, "dashboard_pdf_error")
    assert res["exceptions"] == []
    assert res["errors"] == []
    assert res["calls_before_click"] == 0
    assert res["calls_after_click"] == 1
    assert any("Unable to generate the PDF report right now" in w for w in res["warnings"])
    all_ui_text = "\n".join(res["warnings"] + res["captions"] + res["markdown"])
    assert "INTERNAL_PDF_SECRET" not in all_ui_text
    assert "/private/data/interviews.db" not in all_ui_text
    assert "Dashboard: failed to compile PDF report" in stderr


def test_main_partial_session_clears_state_and_renders_login(tmp_path: Path):
    res, _ = _run_mode(tmp_path, "main_partial_session")
    assert res["exceptions"] == []
    assert res["errors"] == []
    assert res["tabs"] == ["Login", "Register"]
    assert res["has_private_key"] is False
    assert res["logged_in_present"] is False
