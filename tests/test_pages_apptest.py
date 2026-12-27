"""Isolated page-level Streamlit AppTest suite using a temporary file-backed SQLite DB.

Each test spawns a fresh Python subprocess with ``DATABASE_URL`` pointing at its
own ``tmp_path`` SQLite file *before* any database module or page is imported.
This mirrors real multi-thread Streamlit execution without using ``:memory:``
or altering production database architecture.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

PAGES = [
    "app/pages/0_Dashboard.py",
    "app/pages/1_Mock_Interview.py",
    "app/pages/2_Resume_Analyzer.py",
    "app/pages/3_Job_Match.py",
    "app/pages/4_Learning_Roadmap.py",
    "app/pages/5_AI_Recruiter.py",
    "app/pages/6_STAR_Coach.py",
]

REPO_ROOT = Path(__file__).resolve().parent.parent

_RUNNER_SCRIPT = r"""
import json
import sys
from streamlit.testing.v1 import AppTest

from app.database.connection import SessionLocal, engine, get_db
from app.repository.interview_repository import InterviewRepository
from app.repository.user_repository import UserRepository
from app.services.auth_service import AuthService

mode = sys.argv[1]
target = sys.argv[2]

try:
    user_id = None
    user_email = "apptest@example.com"
    if mode in ("main_unauth", "page_auth"):
        InterviewRepository.create_tables()
        with get_db() as db:
            user = UserRepository(db).create_user(
                user_email,
                AuthService.hash_password("AppTestPass123!"),
            )
            user_id = user.id

    at = AppTest.from_file(target, default_timeout=25)
    if mode in ("page_auth", "page_auth_no_tables"):
        at.session_state["logged_in"] = True
        at.session_state["user_id"] = user_id if user_id is not None else 1
        at.session_state["user_email"] = user_email

    at.run()

    result = {
        "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
        "errors": [e.value for e in at.error],
        "warnings": [w.value for w in at.warning],
        "tabs": [t.label for t in at.tabs],
    }
    print("APPTEST_RESULT:" + json.dumps(result))
finally:
    SessionLocal.remove()
    engine.dispose()
"""


def _run_apptest_subprocess(tmp_path: Path, mode: str, target: str) -> tuple[dict, str]:
    db_file = tmp_path / "apptest.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["USE_MOCK_DATA"] = "true"
    env["GEMINI_API_KEY"] = ""

    proc = subprocess.run(
        [sys.executable, "-c", _RUNNER_SCRIPT, mode, target],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    marker = "APPTEST_RESULT:"
    result_line = next(
        (line for line in proc.stdout.splitlines() if line.startswith(marker)),
        None,
    )
    assert proc.returncode == 0, (
        f"Subprocess failed for {target} (rc={proc.returncode})\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert result_line is not None, (
        f"No APPTEST_RESULT emitted for {target}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    return json.loads(result_line[len(marker):]), proc.stderr


def test_main_entrypoint_renders_auth_ui_without_errors(tmp_path: Path):
    """Verify main.py boots cleanly against an isolated temp SQLite database."""
    result, _ = _run_apptest_subprocess(tmp_path, "main_unauth", "main.py")
    assert result["exceptions"] == []
    assert result["errors"] == []
    assert result["tabs"] == ["Login", "Register"]


@pytest.mark.parametrize("page_path", PAGES)
def test_authenticated_page_renders_without_exceptions_or_errors(
    tmp_path: Path,
    page_path: str,
):
    """Verify each Streamlit page runs cleanly with initialized SQLite tables."""
    result, _ = _run_apptest_subprocess(tmp_path, "page_auth", page_path)
    assert result["exceptions"] == [], f"{page_path} raised exceptions: {result['exceptions']}"
    assert result["errors"] == [], f"{page_path} displayed errors: {result['errors']}"


def test_ai_recruiter_handles_db_error_with_logging_and_safe_message(tmp_path: Path):
    """Verify 5_AI_Recruiter logs SQLAlchemyError and shows a safe warning without leaking internals."""
    result, stderr = _run_apptest_subprocess(
        tmp_path,
        "page_auth_no_tables",
        "app/pages/5_AI_Recruiter.py",
    )
    assert result["exceptions"] == []
    assert result["errors"] == []
    assert len(result["warnings"]) == 1
    warning_text = result["warnings"][0]
    assert "Unable to load past interview scores" in warning_text
    assert "sqlite" not in warning_text.lower()
    assert "no such table" not in warning_text.lower()
    assert "SELECT" not in warning_text
    assert "AI Recruiter: failed to load past interviews" in stderr


_NAV_CLICK_SCRIPT = r"""
import json
import sys
from streamlit.testing.v1 import AppTest

from app.database.connection import SessionLocal, engine, get_db
from app.repository.interview_repository import InterviewRepository
from app.repository.user_repository import UserRepository
from app.services.auth_service import AuthService

button_label = sys.argv[1]
seed_interview = sys.argv[2] == "true"

try:
    InterviewRepository.create_tables()
    with get_db() as db:
        user = UserRepository(db).create_user(
            "nav@example.com",
            AuthService.hash_password("NavPass123!"),
        )
        user_id = user.id
        if seed_interview:
            InterviewRepository(db).save_interview(
                session_id="nav-seed-session",
                user_id=user_id,
                role="Backend Engineer",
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

    at = AppTest.from_file("main.py", default_timeout=25)
    at.session_state["logged_in"] = True
    at.session_state["user_id"] = user_id
    at.session_state["user_email"] = "nav@example.com"
    at.run()

    initial_exceptions = [f"{e.type}: {e.message}" for e in at.exception]
    initial_errors = [e.value for e in at.error]

    target_btn = next((b for b in at.button if b.label == button_label), None)
    if target_btn is None:
        available = [b.label for b in at.button]
        raise AssertionError(f"Button {button_label!r} not found. Available: {available}")

    target_btn.click().run()

    after_exceptions = [f"{e.type}: {e.message}" for e in at.exception]
    after_errors = [e.value for e in at.error]
    rendered_text = "\n".join(
        [m.value for m in at.markdown] + [t.value for t in at.title] + [h.value for h in at.header]
    )
    print(
        "NAV_RESULT:"
        + json.dumps(
            {
                "initial_exceptions": initial_exceptions,
                "initial_errors": initial_errors,
                "after_exceptions": after_exceptions,
                "after_errors": after_errors,
                "rendered_text": rendered_text,
            }
        )
    )
finally:
    SessionLocal.remove()
    engine.dispose()
"""


@pytest.mark.parametrize(
    ("button_label", "seed_interview", "expected_heading"),
    [
        ("🎯 Launch Mock Technical Interview", False, "Technical Mock Interview"),
        ("⭐ Practice Behavioral STAR Coach", False, "Behavioral STAR Coach"),
        ("📄 Analyze Resume with ATS Engine", False, "Resume Analyzer"),
        ("Practice Behavioral STAR Coach ⭐", True, "Behavioral STAR Coach"),
    ],
)
def test_dashboard_navigation_buttons_switch_pages(
    tmp_path: Path,
    button_label: str,
    seed_interview: bool,
    expected_heading: str,
):
    """Click all four Dashboard switch_page buttons via main.py and verify target page renders."""
    db_file = tmp_path / "nav_test.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["USE_MOCK_DATA"] = "true"
    env["GEMINI_API_KEY"] = ""

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _NAV_CLICK_SCRIPT,
            button_label,
            "true" if seed_interview else "false",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    marker = "NAV_RESULT:"
    result_line = next(
        (line for line in proc.stdout.splitlines() if line.startswith(marker)),
        None,
    )
    assert proc.returncode == 0, (
        f"Navigation test failed for {button_label!r} (rc={proc.returncode})\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert result_line is not None, (
        f"No NAV_RESULT emitted for {button_label!r}\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    result = json.loads(result_line[len(marker):])
    assert result["initial_exceptions"] == []
    assert result["initial_errors"] == []
    assert result["after_exceptions"] == [], (
        f"Exceptions after clicking {button_label!r}: {result['after_exceptions']}"
    )
    assert result["after_errors"] == [], (
        f"Errors after clicking {button_label!r}: {result['after_errors']}"
    )
    assert expected_heading in result["rendered_text"], (
        f"Expected {expected_heading!r} after clicking {button_label!r}"
    )


_STAR_ONLY_DASHBOARD_SCRIPT = r"""
import json
from streamlit.testing.v1 import AppTest

from app.database.connection import SessionLocal, engine, get_db
from app.repository.interview_repository import InterviewRepository
from app.repository.star_repository import STARRepository
from app.repository.user_repository import UserRepository
from app.services.auth_service import AuthService

try:
    InterviewRepository.create_tables()
    with get_db() as db:
        user = UserRepository(db).create_user(
            "staronly@example.com",
            AuthService.hash_password("StarOnlyPass123!"),
        )
        user_id = user.id
        STARRepository(db).save_evaluation(
            user_id=user_id,
            question="Tell me about a time you resolved a production outage.",
            candidate_answer="I isolated the pool exhaustion and added backoff retries.",
            evaluation_result={
                "overall_score": 7,
                "situation_score": 8,
                "task_score": 7,
                "action_score": 8,
                "result_score": 4,
            },
        )

    at = AppTest.from_file("main.py", default_timeout=25)
    at.session_state["logged_in"] = True
    at.session_state["user_id"] = user_id
    at.session_state["user_email"] = "staronly@example.com"
    at.run()

    initial_exceptions = [f"{e.type}: {e.message}" for e in at.exception]
    initial_errors = [e.value for e in at.error]
    rendered_text = "\n".join(
        [m.value for m in at.markdown]
        + [i.value for i in at.info]
        + [t.value for t in at.title]
    )
    buttons = [b.label for b in at.button]

    cta = next((b for b in at.button if b.label == "Start First Mock Interview 🎯"), None)
    if cta is None:
        raise AssertionError(f"Expected STAR-only recommendation button. Buttons: {buttons}")

    cta.click().run()
    after_exceptions = [f"{e.type}: {e.message}" for e in at.exception]
    after_errors = [e.value for e in at.error]
    after_text = "\n".join([m.value for m in at.markdown] + [t.value for t in at.title])

    print(
        "STAR_ONLY_RESULT:"
        + json.dumps(
            {
                "initial_exceptions": initial_exceptions,
                "initial_errors": initial_errors,
                "rendered_text": rendered_text,
                "after_exceptions": after_exceptions,
                "after_errors": after_errors,
                "after_text": after_text,
            }
        )
    )
finally:
    SessionLocal.remove()
    engine.dispose()
"""


def test_dashboard_star_only_state_shows_recommendation_without_fake_metrics(tmp_path: Path):
    """Dashboard renders real STAR progress and technical baseline recommendation when interviews=0."""
    db_file = tmp_path / "star_only.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["USE_MOCK_DATA"] = "true"
    env["GEMINI_API_KEY"] = ""

    proc = subprocess.run(
        [sys.executable, "-c", _STAR_ONLY_DASHBOARD_SCRIPT],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    marker = "STAR_ONLY_RESULT:"
    result_line = next(
        (line for line in proc.stdout.splitlines() if line.startswith(marker)),
        None,
    )
    assert proc.returncode == 0, (
        f"STAR-only Dashboard test failed (rc={proc.returncode})\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    assert result_line is not None
    result = json.loads(result_line[len(marker):])

    assert result["initial_exceptions"] == []
    assert result["initial_errors"] == []
    text = result["rendered_text"]
    assert "Technical Screening Baseline" in text
    assert "1 behavioral STAR story" in text
    assert "7.0/10" in text
    assert "Result" in text
    assert "Behavioral STAR Bank" in text
    assert "Complete at least 1 mock interview session" in text
    # Must NOT show fabricated technical analytics when zero interviews exist
    assert "Interview Readiness Index</div>" not in text
    assert "Readiness Calibration Breakdown" not in text
    assert "Core Competency Scorecard" not in text
    assert "Longitudinal Competency Trends" not in text

    assert result["after_exceptions"] == []
    assert result["after_errors"] == []
    assert "Technical Mock Interview" in result["after_text"]
