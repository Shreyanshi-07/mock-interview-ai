"""Security regression tests for Phase 2A remediation.

Covers:
- Task 1: Session isolation on logout and account switching
- Task 2: Repository user_id ownership / IDOR prevention
- Task 3: ReportLab XML escaping and local file inclusion prevention
- Task 4: HTML/XSS escaping helpers and page template checks
- Task 5: bcrypt 72-byte limit, malformed hashes, UTF-8, and email normalization
"""

import io
import logging
import pathlib
from unittest.mock import patch

import bcrypt
import fitz
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.models import Base
from app.repository.interview_repository import InterviewRepository
from app.repository.job_match_repository import JobMatchRepository
from app.repository.resume_repository import ResumeRepository
from app.repository.user_repository import UserRepository
from app.services.auth_service import MAX_BCRYPT_PASSWORD_BYTES, AuthService
from app.services.report_service import generate_report
from app.services.security_utils import escape_html, escape_xml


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
    """Isolated in-memory SQLite DB with two users."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        user_repo = UserRepository(session)
        alice = user_repo.create_user("alice@sec.test", AuthService.hash_password("AlicePass123!"))
        bob = user_repo.create_user("bob@sec.test", AuthService.hash_password("BobPass123!"))
        yield session, alice, bob
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


# ── Task 1: Session Isolation ────────────────────────────────────────────────

def test_logout_clears_all_user_specific_session_state():
    fake_state = _FakeSessionState(
        logged_in=True,
        user_id=1,
        user_email="alice@sec.test",
        questions=["Secret Q1"],
        question_rationales=["Secret rationale"],
        answer_0="Alice private answer",
        feedback_0={"technical_score": 9},
        saved_session_abc=True,
        target_role="Staff Engineer",
        resume_filename="alice_resume.pdf",
        current_analysis={"ats_score": 91},
        current_job_match={"match_percentage": 88},
        current_roadmap={"role": "Staff"},
        recruiter_result={"decision": "Hire"},
        current_star_eval={"overall_score": 8},
        current_star_question="Private STAR Q",
        current_star_answer="Private STAR A",
        star_saved=True,
    )
    with patch("app.services.auth_service.st.session_state", fake_state):
        AuthService.logout()

    assert dict(fake_state) == {}


def test_account_switch_via_login_clears_previous_user_state(isolated_db):
    session, alice, bob = isolated_db
    fake_state = _FakeSessionState(
        logged_in=True,
        user_id=alice.id,
        user_email=alice.email,
        questions=["Alice Q"],
        answer_0="Alice secret answer",
        current_analysis={"ats_score": 95},
        current_job_match={"match_percentage": 90},
        current_star_eval={"overall_score": 9},
        current_roadmap={"role": "Alice Role"},
        recruiter_result={"decision": "Hire"},
    )

    from contextlib import contextmanager

    @contextmanager
    def _fake_get_db():
        yield session

    with (
        patch("app.services.auth_service.st.session_state", fake_state),
        patch("app.services.auth_service.get_db", _fake_get_db),
    ):
        ok = AuthService.login("bob@sec.test", "BobPass123!")

    assert ok is True
    assert fake_state["logged_in"] is True
    assert fake_state["user_id"] == bob.id
    assert fake_state["user_email"] == bob.email
    for leaked_key in (
        "questions",
        "answer_0",
        "current_analysis",
        "current_job_match",
        "current_star_eval",
        "current_roadmap",
        "recruiter_result",
    ):
        assert leaked_key not in fake_state


def test_register_clears_stale_session_state(isolated_db):
    session, _, _ = isolated_db
    fake_state = _FakeSessionState(
        questions=["Old Q"],
        current_analysis={"ats_score": 50},
        current_job_match={"match_percentage": 50},
        current_star_eval={"overall_score": 5},
    )

    from contextlib import contextmanager

    @contextmanager
    def _fake_get_db():
        yield session

    with (
        patch("app.services.auth_service.st.session_state", fake_state),
        patch("app.services.auth_service.get_db", _fake_get_db),
    ):
        ok, msg = AuthService.register("Carol@Sec.Test ", "CarolPass123!")

    assert ok is True
    assert "successful" in msg.lower()
    assert fake_state["user_email"] == "carol@sec.test"
    assert "questions" not in fake_state
    assert "current_analysis" not in fake_state
    assert "current_job_match" not in fake_state
    assert "current_star_eval" not in fake_state


# ── Task 2: Repository Authorization / IDOR Prevention ───────────────────────

def test_interview_repository_blocks_cross_user_access(isolated_db):
    session, alice, bob = isolated_db
    repo = InterviewRepository(session)

    alice_int = repo.save_interview(
        session_id="alice-sess-1",
        user_id=alice.id,
        role="Backend Engineer",
        difficulty="Intermediate",
        resume_filename="alice.pdf",
        overall_score=8.0,
        recommendation_status="HIRE",
        questions_data=[
            {
                "question": "Q1",
                "answer": "A1",
                "technical_score": 8,
                "communication_score": 8,
                "problem_solving": 8,
                "confidence": 8,
                "relevance_score": 8,
                "summary": "S",
                "strengths": ["Good"],
                "weaknesses": [],
                "improvements": [],
            }
        ],
    )
    repo.save_interview(
        session_id="bob-sess-1",
        user_id=bob.id,
        role="Frontend Developer",
        difficulty="Beginner",
        resume_filename="bob.pdf",
        overall_score=6.0,
        recommendation_status="HIRE",
        questions_data=[],
    )

    # Cross-user reads return None
    assert repo.get_interview_by_id(alice_int.id, user_id=bob.id) is None
    assert repo.get_interview_by_session_id("alice-sess-1", user_id=bob.id) is None

    # Cross-user delete fails and preserves Alice's record
    assert repo.delete_interview(alice_int.id, user_id=bob.id) is False
    assert repo.get_interview_by_id(alice_int.id, user_id=alice.id) is not None

    # Roles strictly scoped to user
    assert repo.get_unique_roles(user_id=alice.id) == ["Backend Engineer"]
    assert repo.get_unique_roles(user_id=bob.id) == ["Frontend Developer"]

    # Owner delete succeeds
    assert repo.delete_interview(alice_int.id, user_id=alice.id) is True
    assert repo.get_interview_by_id(alice_int.id, user_id=alice.id) is None


def test_resume_and_job_match_repositories_block_cross_user_get_by_id(isolated_db):
    session, alice, bob = isolated_db
    resume_repo = ResumeRepository(session)
    job_repo = JobMatchRepository(session)

    r_alice = resume_repo.save_analysis(alice.id, "alice.pdf", 90.0, 92.0, "{}")
    j_alice = job_repo.save_analysis(alice.id, "alice.pdf", "SWE", 85.0, "{}")

    assert resume_repo.get_by_id(r_alice.id, user_id=bob.id) is None
    assert resume_repo.get_by_id(r_alice.id, user_id=alice.id) is not None

    assert job_repo.get_by_id(j_alice.id, user_id=bob.id) is None
    assert job_repo.get_by_id(j_alice.id, user_id=alice.id) is not None


# ── Task 3: ReportLab XML & Local File Access Prevention ─────────────────────

def test_escape_xml_escapes_special_characters():
    raw = """<b>hi</b> & "quoted" 'single' <img src="/etc/passwd"/>"""
    escaped = escape_xml(raw)
    assert "<" not in escaped
    assert ">" not in escaped
    assert "&lt;b&gt;" in escaped
    assert "&amp;" in escaped
    assert "&quot;quoted&quot;" in escaped
    assert "&apos;single&apos;" in escaped
    assert escape_xml(None) == ""


@pytest.mark.parametrize(
    "payload",
    [
        "<b>unclosed bold tag",
        "<script>alert(1)</script>",
        "if a < b and c > d & e < f",
        '<img src="nonexistent_file.png"/>',
        '<img src="data/interviews.db"/>',
        '<a href="file:///etc/passwd">click</a>',
    ],
)
def test_generate_report_handles_malicious_xml_and_lfi_payloads(payload):
    feedbacks = [
        {
            "question": f"Explain {payload}",
            "answer": f"My answer uses {payload}",
            "technical_score": 7,
            "communication_score": 7,
            "problem_solving": 7,
            "confidence": 7,
            "relevance_score": 7,
            "summary": f"Summary {payload}",
            "strengths": [f"Strength {payload}"],
            "weaknesses": [f"Weakness {payload}"],
            "improvements": [f"Improvement {payload}"],
        }
    ]
    buf = generate_report(feedbacks, role=f"Engineer {payload}")
    assert isinstance(buf, io.BytesIO)
    pdf_bytes = buf.getvalue()
    assert pdf_bytes.startswith(b"%PDF")

    # Verify literal escaped payload appears as text in rendered PDF (not parsed as XML tag)
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        extracted = "".join(page.get_text() for page in doc)
    assert payload in extracted


# ── Task 4: HTML / XSS Security ──────────────────────────────────────────────

def test_escape_html_escapes_xss_payloads():
    payload = """<script>alert("xss")</script><img src=x onerror='alert(1)'>"""
    escaped = escape_html(payload)
    assert "<script>" not in escaped
    assert "<img" not in escaped
    assert "&lt;script&gt;" in escaped
    assert "&quot;xss&quot;" in escaped
    assert "&#x27;" in escaped
    assert escape_html(None) == ""


def test_pages_escape_user_controlled_html_sinks():
    """Verify known user/LLM-controlled interpolations in pages pass through escape_html."""
    expected_escaped = {
        "app/pages/0_Dashboard.py": [
            "escape_html(user_email)",
            "escape_html(q_eval.question_text)",
            "escape_html(ans_preview)",
            "escape_html(q_eval.summary)",
            "escape_html(s)",
        ],
        "app/pages/1_Mock_Interview.py": [
            "escape_html(questions[curr_idx])",
            "escape_html(rationale_text)",
            'escape_html(fb["interviewer_verdict"])',
            'escape_html(fb["follow_up_question"])',
        ],
        "app/pages/2_Resume_Analyzer.py": [
            "escape_html(item.resume_filename)",
        ],
        "app/pages/3_Job_Match.py": [
            "escape_html(item.job_title)",
            "escape_html(item.resume_filename)",
        ],
        "app/pages/4_Learning_Roadmap.py": [
            'escape_html(roadmap_data.get("role", role))',
            "escape_html(title)",
            "escape_html(priority)",
            "escape_html(item)",
        ],
        "app/pages/5_AI_Recruiter.py": [
            "escape_html(next_round)",
            "escape_html(salary_estimate)",
            "escape_html(recruiter_notes)",
            "escape_html(item)",
        ],
        "app/pages/6_STAR_Coach.py": [
            "escape_html(s_fb)",
            "escape_html(model_rewrite)",
            "escape_html(story.rewritten_star_response)",
        ],
    }
    for rel_path, snippets in expected_escaped.items():
        source = pathlib.Path(rel_path).read_text(encoding="utf-8")
        for snippet in snippets:
            assert snippet in source, f"Missing {snippet} in {rel_path}"


# ── Task 5: bcrypt Security ──────────────────────────────────────────────────

def test_bcrypt_legacy_compatibility():
    pw = "LegacyCompatiblePass!1"
    raw_hash = bcrypt.hashpw(pw.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
    assert AuthService.verify_password(pw, raw_hash) is True
    assert AuthService.verify_password("WrongPassword", raw_hash) is False


def test_bcrypt_over_72_bytes_ascii_and_utf8_handled_safely(isolated_db, caplog):
    session, _, _ = isolated_db
    long_ascii = "A" * (MAX_BCRYPT_PASSWORD_BYTES + 10)
    long_utf8 = "🔑" * 20  # 20 chars, 80 UTF-8 bytes

    with pytest.raises(ValueError, match="72"):
        AuthService.hash_password(long_ascii)
    with pytest.raises(ValueError, match="72"):
        AuthService.hash_password(long_utf8)

    valid_hash = AuthService.hash_password("ValidPass123!")
    assert AuthService.verify_password(long_ascii, valid_hash) is False
    assert AuthService.verify_password(long_utf8, valid_hash) is False

    from contextlib import contextmanager

    @contextmanager
    def _fake_get_db():
        yield session

    fake_state = _FakeSessionState()
    with (
        caplog.at_level(logging.INFO),
        patch("app.services.auth_service.st.session_state", fake_state),
        patch("app.services.auth_service.get_db", _fake_get_db),
    ):
        ok, msg = AuthService.register("long@sec.test", long_ascii)
        assert ok is False
        assert "72" in msg
        assert AuthService.login("long@sec.test", long_ascii) is False

    # Never log passwords
    assert long_ascii not in caplog.text


@pytest.mark.parametrize("bad_hash", ["", "not_a_hash", "$2b$12$short", None])
def test_bcrypt_malformed_hash_does_not_crash(bad_hash, caplog):
    pw = "SuperSecretPassword123!"
    with caplog.at_level(logging.INFO):
        assert AuthService.verify_password(pw, bad_hash) is False
    assert pw not in caplog.text


def test_email_normalization_and_legacy_mixed_case_login(isolated_db):
    session, _, _ = isolated_db
    repo = UserRepository(session)
    legacy_hash = AuthService.hash_password("LegacyMixed123!")
    repo.create_user("MixedCase@Sec.Test", legacy_hash)

    from contextlib import contextmanager

    @contextmanager
    def _fake_get_db():
        yield session

    fake_state = _FakeSessionState()
    with (
        patch("app.services.auth_service.st.session_state", fake_state),
        patch("app.services.auth_service.get_db", _fake_get_db),
    ):
        # Legacy mixed-case email user can still log in with any casing
        assert AuthService.login("mixedcase@sec.test", "LegacyMixed123!") is True
        # Duplicate registration with different casing/whitespace is rejected
        ok, msg = AuthService.register(" ALICE@SEC.TEST ", "AnotherPass123!")
        assert ok is False
        assert "exists" in msg.lower()
