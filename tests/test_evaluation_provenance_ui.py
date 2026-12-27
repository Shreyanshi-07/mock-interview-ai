"""Subprocess-isolated AppTest checks for Mock Interview evaluation provenance and retry flow."""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_UI_SCRIPT = r"""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

from app.database.connection import SessionLocal, engine, get_db
from app.database.models import Interview
from app.repository.interview_repository import InterviewRepository
from app.repository.user_repository import UserRepository
from app.services.auth_service import AuthService
from app.services.feedback_service import is_genuine_ai_evaluation
from app.services.scoring_service import (
    compute_dimension_averages,
    compute_overall_score,
    get_hire_verdict,
)


def _load_compute_session_stats(session_state):
    source = Path("app/pages/1_Mock_Interview.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    func_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "compute_session_stats"
    )
    mod = ast.Module(body=[func_node], type_ignores=[])
    namespace = {
        "st": SimpleNamespace(session_state=session_state),
        "is_genuine_ai_evaluation": is_genuine_ai_evaluation,
        "compute_dimension_averages": compute_dimension_averages,
        "compute_overall_score": compute_overall_score,
        "get_hire_verdict": get_hire_verdict,
    }
    exec(compile(mod, "app/pages/1_Mock_Interview.py", "exec"), namespace)
    return namespace["compute_session_stats"]


mode = __import__("sys").argv[1]

try:
    InterviewRepository.create_tables()
    with get_db() as db:
        user = UserRepository(db).create_user(
            "prov@example.com",
            AuthService.hash_password("ProvPass123!"),
        )
        user_id = user.id

    at = AppTest.from_file("app/pages/1_Mock_Interview.py", default_timeout=25)
    at.session_state["logged_in"] = True
    at.session_state["user_id"] = user_id
    at.session_state["user_email"] = "prov@example.com"
    at.session_state["questions"] = ["Explain SQL indexes.", "Explain Redis caching."]
    at.session_state["question_rationales"] = ["R1", "R2"]
    at.session_state["target_role"] = "Backend Engineer"
    at.session_state["target_difficulty"] = "Mid"
    at.session_state["current_question_idx"] = 0
    at.session_state["answer_0"] = "B-tree indexes speed up range and equality queries."

    if mode == "unavailable_and_retry":
        at.run()
        # Trigger offline/unavailable evaluation
        eval_btn = next(b for b in at.button if "Evaluate Response Q1" in b.label)
        eval_btn.click().run()

        fb_after_fail = dict(at.session_state["feedback_0"])
        warnings_after_fail = [w.value for w in at.warning]
        retry_labels_fail = [b.label for b in at.button if "Retry Evaluation Q1" in b.label]
        summary_btn_fail = next(
            b.label for b in at.button if "Assessment Summary" in b.label or "Final Executive" in b.label
        )
        has_fake_score = any("Technical Depth" in m.value for m in at.markdown)
        stats_after_fail = _load_compute_session_stats(at.session_state)()

        # Retry transitions to genuine Gemini evaluation
        genuine = {
            "evaluation_source": "gemini",
            "evaluation_status": "completed",
            "technical_score": 8.0,
            "communication_score": 8.0,
            "problem_solving": 8.0,
            "confidence": 7.0,
            "relevance_score": 9.0,
            "summary": "Accurate explanation of B-tree indexes.",
            "strengths": ["Clear B-tree use case"],
            "weaknesses": [],
            "improvements": ["Mention write amplification"],
            "interviewer_verdict": "Strong core database grasp.",
            "what_was_missing": ["Write amplification trade-off"],
            "better_strategy": "Include read/write trade-offs.",
            "follow_up_question": "When would a hash index outperform a B-tree?",
        }
        with patch("app.services.feedback_service.evaluate_with_gemini", return_value=genuine):
            retry_btn = next(b for b in at.button if "Retry Evaluation Q1" in b.label)
            retry_btn.click().run()

        fb_after_retry = dict(at.session_state["feedback_0"])
        captions_after_retry = [c.value for c in at.caption]
        retry_labels_after_success = [b.label for b in at.button if "Retry Evaluation Q1" in b.label]
        summary_btn_retry = next(
            b.label for b in at.button if "Assessment Summary" in b.label or "Final Executive" in b.label
        )
        has_score_after_retry = any("Technical Depth" in m.value for m in at.markdown)
        stats_after_retry = _load_compute_session_stats(at.session_state)()

        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "fb_after_fail": fb_after_fail,
            "warnings_after_fail": warnings_after_fail,
            "retry_labels_fail": retry_labels_fail,
            "summary_btn_fail": summary_btn_fail,
            "has_fake_score": has_fake_score,
            "stats_after_fail": stats_after_fail,
            "fb_after_retry": fb_after_retry,
            "captions_after_retry": captions_after_retry,
            "retry_labels_after_success": retry_labels_after_success,
            "summary_btn_retry": summary_btn_retry,
            "has_score_after_retry": has_score_after_retry,
            "stats_after_retry": stats_after_retry,
        }
    elif mode == "feedback_rendering":
        at.session_state["feedback_0"] = {
            "evaluation_source": "gemini",
            "evaluation_status": "completed",
            "technical_score": 7.0,
            "communication_score": 8.0,
            "problem_solving": 7.0,
            "confidence": 6.0,
            "relevance_score": 9.0,
            "summary": "Good overview of B-tree indexes.",
            "strengths": ["Clear equality lookup explanation"],
            "weaknesses": ["Missed write amplification cost"],
            "improvements": ["Compare B-tree vs LSM-tree <script>alert(1)</script>"],
            "interviewer_verdict": "Solid grasp of B-tree basics; expand on write costs.",
            "what_was_missing": [],
            "better_strategy": "Compare index structures with concrete workloads.",
            "follow_up_question": "When would a GIN index be preferred?",
        }
        at.run()
        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "markdown": [m.value for m in at.markdown],
            "warnings": [w.value for w in at.warning],
        }
    elif mode == "incomplete_gemini_treated_unavailable":
        at.session_state["feedback_0"] = {
            "evaluation_source": "gemini",
            "evaluation_status": "completed",
            "technical_score": 8.0,
            "communication_score": 8.0,
            "problem_solving": 8.0,
            "confidence": 8.0,
            "relevance_score": 8.0,
            "summary": "Valid summary only.",
            "strengths": ["Clear"],
            "weaknesses": [],
            "improvements": [],
            # Missing interviewer_verdict, what_was_missing, better_strategy, follow_up_question
        }
        at.run()
        pill_0 = next(b.label for b in at.button if b.key == "pill_btn_0")
        pill_1 = next(b.label for b in at.button if b.key == "pill_btn_1")
        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "warnings": [w.value for w in at.warning],
            "has_score_cards": any("Technical Depth" in m.value for m in at.markdown),
            "pill_0": pill_0,
            "pill_1": pill_1,
        }
    else:
        # Summary with 1 genuine Gemini eval (distinct scores) + 1 unavailable eval
        at.session_state["feedback_0"] = {
            "evaluation_source": "gemini",
            "evaluation_status": "completed",
            "technical_score": 8.0,
            "communication_score": 7.0,
            "problem_solving": 9.0,
            "confidence": 6.0,
            "relevance_score": 10.0,
            "summary": "Good summary.",
            "strengths": ["Clear"],
            "weaknesses": [],
            "improvements": [],
            "interviewer_verdict": "Strong overall answer.",
            "what_was_missing": [],
            "better_strategy": "Continue structuring clearly.",
            "follow_up_question": "How would this scale under 10x traffic?",
        }
        at.session_state["feedback_1"] = {
            "evaluation_source": "unavailable",
            "evaluation_status": "unavailable",
            "error_code": "api_error",
            "error_message": "Service error.",
            "technical_score": None,
            "communication_score": None,
            "problem_solving": None,
            "confidence": None,
            "relevance_score": None,
        }
        at.session_state["view_summary"] = True
        at.run()

        computed_stats = _load_compute_session_stats(at.session_state)()

        with get_db() as db:
            saved_count = db.query(Interview).count()

        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "warnings": [w.value for w in at.warning],
            "markdown": [m.value for m in at.markdown],
            "computed_stats": computed_stats,
            "saved_count": saved_count,
        }

    print("PROV_RESULT:" + json.dumps(payload))
finally:
    SessionLocal.remove()
    engine.dispose()
"""


def _run(tmp_path: Path, mode: str) -> dict:
    db_file = tmp_path / f"{mode}.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["USE_MOCK_DATA"] = "true"
    env["GEMINI_API_KEY"] = ""

    proc = subprocess.run(
        [sys.executable, "-c", _UI_SCRIPT, mode],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("PROV_RESULT:"))
    return json.loads(line.removeprefix("PROV_RESULT:"))


def test_mock_interview_unavailable_warning_and_retry_flow(tmp_path: Path):
    res = _run(tmp_path, "unavailable_and_retry")
    assert res["exceptions"] == []

    # Unavailable state checks (encoding-independent)
    assert res["fb_after_fail"]["evaluation_source"] == "unavailable"
    assert res["fb_after_fail"]["evaluation_status"] == "unavailable"
    for key in ("technical_score", "communication_score", "problem_solving", "confidence", "relevance_score"):
        assert res["fb_after_fail"][key] is None
    assert any("Evaluation Unavailable" in w for w in res["warnings_after_fail"])
    assert any("Retry Evaluation Q1" in lbl for lbl in res["retry_labels_fail"])
    assert "(0/2 Evaluated)" in res["summary_btn_fail"]
    assert res["has_fake_score"] is False
    assert res["stats_after_fail"]["evaluated"] == 0
    assert res["stats_after_fail"]["unavailable_count"] == 1
    assert res["stats_after_fail"]["all_genuine"] is False

    # Completed state checks after retry (encoding-independent)
    assert res["fb_after_retry"]["evaluation_source"] == "gemini"
    assert res["fb_after_retry"]["evaluation_status"] == "completed"
    assert res["fb_after_retry"]["technical_score"] == 8.0
    assert res["fb_after_retry"]["relevance_score"] == 9.0
    assert any("Evaluated by Gemini AI" in c for c in res["captions_after_retry"])
    assert res["retry_labels_after_success"] == []
    assert "(1/2 Evaluated)" in res["summary_btn_retry"]
    assert res["has_score_after_retry"] is True
    assert res["stats_after_retry"]["evaluated"] == 1
    assert res["stats_after_retry"]["unavailable_count"] == 0
    assert res["stats_after_retry"]["all_genuine"] is False


def test_mock_interview_summary_excludes_unavailable_from_aggregation_and_persistence(tmp_path: Path):
    res = _run(tmp_path, "summary_excludes_unavailable")
    assert res["exceptions"] == []
    assert any("1 question(s) could not be evaluated by Gemini AI" in w for w in res["warnings"])

    stats = res["computed_stats"]
    assert stats["evaluated"] == 1
    assert stats["unavailable_count"] == 1
    assert stats["all_genuine"] is False
    assert stats["avg_technical"] == 8.0
    assert stats["avg_communication"] == 7.0
    assert stats["avg_problem_solving"] == 9.0
    assert stats["avg_confidence"] == 6.0
    assert stats["avg_relevance"] == 10.0
    assert stats["avg_score"] == 8.0
    assert stats["status"] == "STRONG HIRE"

    combined_md = "\n".join(res["markdown"])
    assert "1 of 2 questions AI-evaluated" in combined_md
    assert ">8.0<" in combined_md
    assert "8.0/10" in combined_md
    assert "7.0/10" in combined_md
    assert "9.0/10" in combined_md
    assert "6.0/10" in combined_md
    assert "10.0/10" in combined_md
    assert "STRONG HIRE" in combined_md
    assert res["saved_count"] == 0


def test_mock_interview_renders_improvements_weaknesses_fallback_and_escapes_html(tmp_path: Path):
    res = _run(tmp_path, "feedback_rendering")
    assert res["exceptions"] == []
    assert not any("Evaluation Unavailable" in w for w in res["warnings"])

    combined_md = "\n".join(res["markdown"])
    # Empty what_was_missing falls back to weaknesses
    assert "Missed write amplification cost" in combined_md
    # improvements field is rendered and HTML-escaped
    assert "Actionable Improvements" in combined_md
    assert "Compare B-tree vs LSM-tree &lt;script&gt;alert(1)&lt;/script&gt;" in combined_md
    assert "<script>alert(1)</script>" not in combined_md
    # Valid verdict renders and generic placeholder text is never rendered
    assert "Solid grasp of B-tree basics; expand on write costs." in combined_md
    assert "Structure with core principles, trade-offs, and real examples." not in combined_md


def test_mock_interview_incomplete_feedback_with_gemini_tag_renders_unavailable(tmp_path: Path):
    res = _run(tmp_path, "incomplete_gemini_treated_unavailable")
    assert res["exceptions"] == []
    assert any("Evaluation Unavailable" in w for w in res["warnings"])
    assert res["has_score_cards"] is False
    # Present non-genuine feedback shows warning icon on stepper pill; unevaluated pill has no icon
    assert res["pill_0"].endswith("Q1") and res["pill_0"].strip() != "Q1"
    assert "\u26a0" in res["pill_0"]
    assert res["pill_1"] == "Q2"
