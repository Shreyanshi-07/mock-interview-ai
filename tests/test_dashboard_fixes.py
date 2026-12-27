"""Regression tests for Dashboard verdict badge colors, lazy PDF generation, and window labels."""

import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from app.services.scoring_service import COLOR_GOOD, COLOR_HOLD, COLOR_LOW, COLOR_STRONG

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dashboard_helpers():
    source = (REPO_ROOT / "app" / "pages" / "0_Dashboard.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    wanted = {"_get_status_badge_color", "_compute_pdf_fingerprint"}
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in wanted)
        or (
            isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id in {"_VERDICT_BADGE_COLORS", "_LEGACY_UNKNOWN_STATUS_COLOR"}
                for t in node.targets
            )
        )
    ]
    mod = ast.Module(body=nodes, type_ignores=[])
    ns = {
        "COLOR_STRONG": COLOR_STRONG,
        "COLOR_GOOD": COLOR_GOOD,
        "COLOR_HOLD": COLOR_HOLD,
        "COLOR_LOW": COLOR_LOW,
        "hashlib": hashlib,
        "json": json,
    }
    exec(compile(mod, "app/pages/0_Dashboard.py", "exec"), ns)
    return ns["_get_status_badge_color"], ns["_compute_pdf_fingerprint"]


def test_status_badge_color_helper_maps_stored_verdicts_and_legacy_fallback():
    get_color, _ = _load_dashboard_helpers()
    assert get_color("STRONG HIRE") == COLOR_STRONG
    assert get_color("strong hire") == COLOR_STRONG
    assert get_color("HIRE") == COLOR_GOOD
    assert get_color("  Hold  ") == COLOR_HOLD
    assert get_color("NO HIRE") == COLOR_LOW
    assert get_color("BORDERLINE LEGACY") == "#64748B"
    assert get_color("") == "#64748B"
    assert get_color(None) == "#64748B"


def test_pdf_fingerprint_invalidates_when_interview_or_feedback_changes():
    _, fingerprint = _load_dashboard_helpers()

    class _FakeInterview:
        id = 7
        role = "Backend Developer"
        overall_score = 8.2
        recommendation_status = "HIRE"
        scoring_version = "v2_5dim"

    fb = [{"question": "Q1", "technical_score": 8.0}]
    base_fp = fingerprint(_FakeInterview(), fb)
    assert base_fp == fingerprint(_FakeInterview(), fb)

    _FakeInterview.recommendation_status = "STRONG HIRE"
    assert fingerprint(_FakeInterview(), fb) != base_fp

    _FakeInterview.recommendation_status = "HIRE"
    assert fingerprint(_FakeInterview(), [{"question": "Q1", "technical_score": 7.0}]) != base_fp


_DASHBOARD_FIXES_SCRIPT = r"""
import json
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

from app.database.connection import SessionLocal, engine, get_db
from app.repository.interview_repository import InterviewRepository
from app.repository.job_match_repository import JobMatchRepository
from app.repository.star_repository import STARRepository
from app.repository.user_repository import UserRepository
from app.services.auth_service import AuthService

try:
    InterviewRepository.create_tables()
    with get_db() as db:
        user = UserRepository(db).create_user(
            "dashfix@example.com",
            AuthService.hash_password("DashFixPass123!"),
        )
        # Deliberately conflicting score (8.2) vs stored status ("HIRE")
        interview_1 = InterviewRepository(db).save_interview(
            session_id="conflict-hire-session",
            user_id=user.id,
            role="Backend Developer",
            difficulty="Intermediate",
            resume_filename="resume.pdf",
            overall_score=8.2,
            recommendation_status="HIRE",
            questions_data=[
                {
                    "question": "Explain MVCC.",
                    "answer": "Readers do not block writers.",
                    "technical_score": 8,
                    "communication_score": 8,
                    "problem_solving": 8,
                    "confidence": 8,
                    "relevance_score": 9,
                    "summary": "Solid.",
                    "strengths": ["Accurate"],
                    "weaknesses": [],
                    "improvements": [],
                }
            ],
        )
        # Deliberately conflicting score (3.5) vs stored status ("STRONG HIRE") + unknown legacy status
        interview_2 = InterviewRepository(db).save_interview(
            session_id="conflict-strong-session",
            user_id=user.id,
            role="Frontend Developer",
            difficulty="Beginner",
            resume_filename="resume2.pdf",
            overall_score=3.5,
            recommendation_status="STRONG HIRE",
            questions_data=[
                {
                    "question": "Explain DOM bubbling.",
                    "answer": "Events bubble up.",
                    "technical_score": 3,
                    "communication_score": 4,
                    "problem_solving": 3,
                    "confidence": 4,
                    "relevance_score": 4,
                    "summary": "Brief.",
                    "strengths": [],
                    "weaknesses": ["Shallow"],
                    "improvements": ["Give examples"],
                }
            ],
        )
        InterviewRepository(db).save_interview(
            session_id="legacy-unknown-session",
            user_id=user.id,
            role="Data Analyst",
            difficulty="Intermediate",
            resume_filename="resume3.pdf",
            overall_score=9.0,
            recommendation_status="LEGACY_CUSTOM",
            questions_data=[
                {
                    "question": "Explain joins.",
                    "answer": "Joins combine tables.",
                    "technical_score": 9,
                    "communication_score": 9,
                    "problem_solving": 9,
                    "confidence": 9,
                    "relevance_score": 9,
                    "summary": "Clear.",
                    "strengths": ["Strong"],
                    "weaknesses": [],
                    "improvements": [],
                }
            ],
        )
        STARRepository(db).save_evaluation(
            user_id=user.id,
            question="Tell me about a conflict.",
            candidate_answer="We aligned on metrics.",
            evaluation_result={
                "overall_score": 8,
                "situation_score": 8,
                "task_score": 8,
                "action_score": 8,
                "result_score": 8,
            },
        )
        JobMatchRepository(db).save_analysis(
            user_id=user.id,
            resume_filename="resume.pdf",
            job_title="Backend Developer",
            match_percentage=78.0,
            analysis_data=json.dumps({"missing_skills": ["Kubernetes"]}),
        )
        user_id = user.id
        i1_id = interview_1.id
        i2_id = interview_2.id

    at = AppTest.from_file("app/pages/0_Dashboard.py", default_timeout=25)
    at.session_state["logged_in"] = True
    at.session_state["user_id"] = user_id
    at.session_state["user_email"] = "dashfix@example.com"

    # Initial load must NOT eagerly call generate_report
    with patch("app.services.report_service.generate_report", side_effect=AssertionError("Eager PDF call!")) as mock_gen:
        at.run()
        initial_calls = mock_gen.call_count

    prep_labels = [b.label for b in at.button if "Prepare PDF Report" in b.label]
    combined_md = "\n".join(m.value for m in at.markdown)
    combined_captions = "\n".join(c.value for c in at.caption)

    # Clicking Prepare PDF Report generates exactly 1 PDF on demand and caches it
    target_prep = next(b for b in at.button if b.key == f"prep_rep_{i1_id}")
    target_prep.click().run()
    has_cached_pdf = f"dashboard_pdf_{i1_id}" in at.session_state
    cached_bytes_len = len(at.session_state[f"dashboard_pdf_{i1_id}"]["data"]) if has_cached_pdf else 0
    cached_starts_pdf = (
        at.session_state[f"dashboard_pdf_{i1_id}"]["data"].startswith(b"%PDF")
        if has_cached_pdf
        else False
    )

    # Subsequent rerun reuses cached PDF without calling generate_report again
    with patch("app.services.report_service.generate_report", side_effect=AssertionError("Cache miss!")) as mock_gen2:
        at.run()
        rerun_calls = mock_gen2.call_count

    # Stale cache entry with wrong fingerprint triggers fresh Prepare button instead of stale download
    at.session_state[f"dashboard_pdf_{i2_id}"] = {"fingerprint": "stale-fp", "data": b"%PDF-stale"}
    at.run()
    i2_still_needs_prep = any(b.key == f"prep_rep_{i2_id}" for b in at.button)

    print("DASHFIX:" + json.dumps({
        "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
        "errors": [e.value for e in at.error],
        "initial_calls": initial_calls,
        "prep_count": len(prep_labels),
        "has_cached_pdf": has_cached_pdf,
        "cached_bytes_len": cached_bytes_len,
        "cached_starts_pdf": cached_starts_pdf,
        "rerun_calls": rerun_calls,
        "i2_still_needs_prep": i2_still_needs_prep,
        "markdown": combined_md,
        "captions": combined_captions,
    }))
finally:
    SessionLocal.remove()
    engine.dispose()
"""


def test_dashboard_verdict_colors_lazy_pdf_cache_and_window_labels(tmp_path: Path):
    db_file = tmp_path / "dashfix.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["USE_MOCK_DATA"] = "true"
    env["GEMINI_API_KEY"] = ""

    proc = subprocess.run(
        [sys.executable, "-c", _DASHBOARD_FIXES_SCRIPT],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("DASHFIX:"))
    res = json.loads(line.removeprefix("DASHFIX:"))

    assert res["exceptions"] == []
    assert res["errors"] == []

    # 1. Conflicting stored statuses dictate badge color (not overall_score)
    md = res["markdown"]
    assert f"color:{COLOR_GOOD};" in md and ">HIRE</span>" in md
    assert f"color:{COLOR_STRONG};" in md and ">STRONG HIRE</span>" in md
    assert "color:#64748B;" in md and ">LEGACY_CUSTOM</span>" in md

    # 2. PDF generation is lazy, cached on demand, and invalidated on stale fingerprint
    assert res["initial_calls"] == 0
    assert res["prep_count"] == 3
    assert res["has_cached_pdf"] is True
    assert res["cached_starts_pdf"] is True
    assert res["cached_bytes_len"] > 100
    assert res["rerun_calls"] == 0
    assert res["i2_still_needs_prep"] is True

    # 3. Aggregation windows are clearly labeled
    caps = res["captions"]
    assert "Last 5 Sessions" in md
    assert "Last 5 Stories" in md
    assert "Weight 20% • Latest" in md
    assert "Average STAR Score (All-Time):" in md
    assert "Latest Job Match:" in md
    assert "Latest session score vs. previous session" in caps
    assert "latest session scorecard" in caps
