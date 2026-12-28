"""Tests verifying offline-by-default Gemini isolation and mocked live-client compatibility."""

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from dotenv import load_dotenv

from app.services import feedback_service, llm_service
from app.services.feedback_service import EVALUATION_SOURCE_GEMINI, evaluate_answer
from app.services.llm_service import (
    QUESTION_SOURCE_CURATED_BANK,
    QUESTION_SOURCE_GEMINI,
    generate_interview_questions_with_provenance,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_offline_by_default_blocks_live_gemini_even_with_dotenv_key(tmp_path: Path):
    """A valid-looking key in .env must never cause ordinary tests to initialize or call Gemini."""
    assert os.environ["USE_MOCK_DATA"] == "true"
    assert os.environ["GEMINI_API_KEY"] == ""
    assert llm_service.USE_MOCK_DATA is True
    assert llm_service.client is None
    assert llm_service.is_live_client_ready() is False
    assert feedback_service.is_live_client_ready() is False

    # Simulate loading a .env containing a live API key and USE_MOCK_DATA=false
    fake_env = tmp_path / ".env"
    fake_env.write_text(
        "GEMINI_API_KEY=fake-dotenv-key-long-enough-for-gemini-123456\n"
        "USE_MOCK_DATA=false\n",
        encoding="utf-8",
    )
    load_dotenv(dotenv_path=fake_env, override=False)
    assert os.environ["USE_MOCK_DATA"] == "true"
    assert os.environ["GEMINI_API_KEY"] == ""

    with patch("google.genai.Client") as mock_client_cls:
        reloaded = importlib.reload(llm_service)
        assert mock_client_cls.call_count == 0
        assert reloaded.USE_MOCK_DATA is True
        assert reloaded.client is None
        assert reloaded.is_live_client_ready() is False

    # Ordinary unmocked calls stay strictly on offline paths
    q_list, source = generate_interview_questions_with_provenance(
        role="Backend Developer",
        skills=["Python", "FastAPI", "Redis"],
        difficulty="Advanced",
        resume_text="Senior Engineer building payment systems using Redis and FastAPI.",
        interview_mode="mixed",
    )
    assert source == QUESTION_SOURCE_CURATED_BANK
    assert len(q_list.questions) == 5

    fb = evaluate_answer("What is caching?", "Storing hot reads in memory.", "Backend Developer")
    assert fb["evaluation_source"] == "unavailable"
    assert fb["technical_score"] is None


def test_conftest_overrides_preexisting_live_env_vars_before_import():
    """Importing tests.conftest before llm_service neutralizes pre-set live credentials."""
    env = os.environ.copy()
    env["GEMINI_API_KEY"] = "fake-preexisting-key-long-enough-for-init-123456"
    env["USE_MOCK_DATA"] = "false"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json; "
                "import tests.conftest; "
                "from app.services import feedback_service, llm_service; "
                "print(json.dumps({"
                "'use_mock_data': llm_service.USE_MOCK_DATA, "
                "'llm_client_is_none': llm_service.client is None, "
                "'llm_ready': llm_service.is_live_client_ready(), "
                "'fb_ready': feedback_service.is_live_client_ready()"
                "}))"
            ),
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data == {
        "use_mock_data": True,
        "llm_client_is_none": True,
        "llm_ready": False,
        "fb_ready": False,
    }


def test_explicit_mocked_live_client_still_works_and_restores_offline():
    """Explicit @patch/context-manager live mocks still exercise Gemini code paths cleanly."""
    mock_q_resp = MagicMock()
    mock_q_resp.text = json.dumps(
        {
            "questions": [
                "How did you use Redis in your FastAPI payment service?",
            ],
            "rationales": [
                "Directly references Redis and FastAPI in the uploaded document.",
            ],
            "categories": ["document_grounded"],
        }
    )
    with (
        patch("app.services.llm_service.is_live_client_ready", return_value=True),
        patch("app.services.llm_service.client") as mock_llm_client,
    ):
        mock_llm_client.models.generate_content.return_value = mock_q_resp
        q_list, source = generate_interview_questions_with_provenance(
            role="Backend Developer",
            skills=["FastAPI", "Redis"],
            difficulty="Advanced",
            resume_text="Built payment systems using Redis and FastAPI.",
            interview_mode="mixed",
        )
        assert mock_llm_client.models.generate_content.call_count == 1
        assert source == QUESTION_SOURCE_GEMINI
        assert "Redis" in q_list.questions[0]

    mock_fb_resp = MagicMock()
    mock_fb_resp.text = json.dumps(
        {
            "technical_score": 8,
            "communication_score": 8,
            "problem_solving": 7,
            "confidence": 8,
            "relevance_score": 9,
            "summary": "Solid answer.",
            "strengths": ["Clear explanation."],
            "weaknesses": ["Add edge cases."],
            "improvements": ["Discuss invalidation."],
            "interviewer_verdict": "Strong foundation.",
            "what_was_missing": ["Cache invalidation trade-offs."],
            "better_strategy": "Explain TTL and cache invalidation.",
            "follow_up_question": "How would you prevent cache stampedes?",
        }
    )
    with (
        patch("app.services.feedback_service.is_live_client_ready", return_value=True),
        patch("app.services.feedback_service.client") as mock_fb_client,
    ):
        mock_fb_client.models.generate_content.return_value = mock_fb_resp
        fb = evaluate_answer("What is caching?", "Redis stores hot reads.", "Backend Developer")
        assert mock_fb_client.models.generate_content.call_count == 1
        assert fb["evaluation_source"] == EVALUATION_SOURCE_GEMINI
        assert fb["technical_score"] == 8.0

    # After context managers exit, offline-by-default isolation is intact
    assert llm_service.is_live_client_ready() is False
    assert llm_service.client is None
    assert feedback_service.is_live_client_ready() is False
