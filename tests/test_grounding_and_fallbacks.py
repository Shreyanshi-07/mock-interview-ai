"""Comprehensive verification tests for:
1. Resume text grounding in Gemini prompt
2. LLM fallback resilience across all failure modes (quota limits, API exceptions, malformed output)
3. End-to-end multi-user isolation across all entities and analytics
"""

import logging
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.constants import SCORING_DIMENSIONS
from app.database.models import Base
from app.repository.interview_repository import InterviewRepository
from app.repository.job_match_repository import JobMatchRepository
from app.repository.resume_repository import ResumeRepository
from app.repository.user_repository import UserRepository
from app.services.analytics_service import AnalyticsService
from app.services.feedback_service import evaluate_answer
from app.services.job_match_service import JobMatchService
from app.services.llm_service import generate_interview_questions, generate_with_gemini
from app.services.recruiter_service import RecruiterService
from app.services.resume_analyzer_service import ResumeAnalyzerService
from app.services.roadmap_service import RoadmapService
from app.services.star_coach_service import STARCoachService

# ── 1. Resume Grounding Verification ──────────────────────────────────────────

@patch("app.services.llm_service.is_live_client_ready", return_value=True)
@patch("app.services.llm_service.client")
def test_resume_text_strictly_reaches_gemini_prompt(mock_client, mock_ready):
    """
    CRITICAL PROOF: Verify that specific resume details (project names, tools, claims)
    actually reach the prompt sent to Gemini.
    """
    unique_project_name = "ProjectZeusDistributedLedger"
    unique_tool = "CustomRocksDBEngineV2"
    fake_resume = f"Architected {unique_project_name} implementing {unique_tool} handling 50k TPS."

    mock_response = MagicMock()
    mock_response.text = '{"questions": ["How did ProjectZeus scale?", "Why RocksDB?"], "rationales": ["Targeting resume"]}'
    mock_client.models.generate_content.return_value = mock_response

    generate_with_gemini(
        role="Backend Architect",
        skills=["Rust", "Distributed Systems"],
        difficulty="Advanced",
        resume_text=fake_resume
    )

    # Verify Gemini API was called
    assert mock_client.models.generate_content.called
    call_args = mock_client.models.generate_content.call_args
    prompt_sent = call_args.kwargs.get("contents") or call_args[1].get("contents")

    # Prove unique resume terms are present in the prompt
    assert unique_project_name in prompt_sent
    assert unique_tool in prompt_sent
    assert "<candidate_resume>" in prompt_sent


# ── 2. Fallback Resilience across All Services and Failure Modes ──────────────

class TestLLMFallbacksAndFailureModes:
    """Test all failure modes: missing key, 429 quota limit, API error, malformed JSON, empty input."""

    @patch("app.services.feedback_service.client")
    @patch("app.services.feedback_service.is_live_client_ready", return_value=False)
    @patch("app.services.llm_service.client")
    @patch("app.services.llm_service.is_live_client_ready", return_value=False)
    def test_missing_api_key_or_offline_mode(
        self,
        _mock_llm_ready,
        mock_llm_client,
        _mock_fb_ready,
        mock_fb_client,
    ):
        """When client is in offline/mock mode, all services must use safe offline paths without calling Gemini."""
        # 1. Question Generation
        # Uninformative doc in project_grounded mode must never fall through to curated-bank questions.
        q_sparse = generate_interview_questions("Some resume", "Backend Engineer", ["Python"], "Intermediate")
        assert q_sparse == []

        # General role-based offline fallback still returns 5 curated-bank questions.
        q_general = generate_interview_questions(
            "",
            "Backend Engineer",
            ["Python"],
            "Intermediate",
            interview_mode="general_role_based",
        )
        assert isinstance(q_general, list) and len(q_general) == 5

        # 2. Resume Analyzer
        r = ResumeAnalyzerService.analyze_resume("Python developer with Docker skills.")
        assert isinstance(r, dict) and 0 <= r["ats_score"] <= 100

        # 3. Job Match
        jm = JobMatchService.analyze_match("Python developer", "Backend role requiring Python")
        assert isinstance(jm, dict) and 0 <= jm["match_percentage"] <= 100

        # 4. Roadmap
        rm = RoadmapService.generate_roadmap("Data Scientist", ["SQL"], ["Spark"])
        assert isinstance(rm, dict) and len(rm["weeks"]) == 4

        # 5. Recruiter Simulation
        rec = RecruiterService.simulate_recruiter("QA Engineer", 8.0, 7.5, 8.5, ["Detail oriented"], [])
        assert isinstance(rec, dict) and rec["decision"] in ["Hire", "Maybe", "Reject"]

        # 6. STAR Coach
        star = STARCoachService.evaluate_star("Tell me about a time you led a team.", "I organized the agile sprints...")
        assert isinstance(star, dict) and 0 <= star["overall_score"] <= 10

        # 7. Feedback Evaluation (never fabricates heuristic scores offline)
        fb = evaluate_answer("What is Python?", "A programming language.", "Software Engineer")
        assert isinstance(fb, dict)
        assert fb["evaluation_source"] == "unavailable"
        assert fb["technical_score"] is None

        mock_llm_client.models.generate_content.assert_not_called()
        mock_fb_client.models.generate_content.assert_not_called()

    @patch("app.services.llm_service.is_live_client_ready", return_value=True)
    @patch("app.services.llm_service.client")
    def test_gemini_quota_exhausted_429_recovery(self, mock_client, mock_ready):
        """When Gemini throws 429 ResourceExhausted / RateLimit, fallbacks must take over smoothly."""
        mock_client.models.generate_content.side_effect = Exception("429 ResourceExhausted: Quota exceeded")

        # Resume Analyzer fallback
        r = ResumeAnalyzerService.analyze_resume("Resume content")
        assert isinstance(r, dict) and "ats_score" in r

        # Job Match fallback
        jm = JobMatchService.analyze_match("Resume", "JD")
        assert isinstance(jm, dict) and "match_percentage" in jm

        # Roadmap fallback
        rm = RoadmapService.generate_roadmap("DevOps", [], [])
        assert isinstance(rm, dict) and len(rm["weeks"]) == 4

        # Recruiter fallback
        rec = RecruiterService.simulate_recruiter("SWE", 7.0, 7.0, 7.0, [], [])
        assert isinstance(rec, dict) and "decision" in rec

        # STAR Coach fallback
        star = STARCoachService.evaluate_star("Question", "Answer")
        assert isinstance(star, dict) and "overall_score" in star

    @patch("app.services.llm_service.is_live_client_ready", return_value=True)
    @patch("app.services.llm_service.client")
    def test_gemini_malformed_json_response_recovery(self, mock_client, mock_ready):
        """When Gemini returns broken non-JSON text, fallback must prevent json.loads crashes."""
        mock_response = MagicMock()
        mock_response.text = "Error 500: Internal Model Malformed Syntax Non-JSON <<>>"
        mock_client.models.generate_content.return_value = mock_response

        # Resume Analyzer handles malformed model output via fallback
        r = ResumeAnalyzerService.analyze_resume("Resume content")
        assert isinstance(r, dict) and "ats_score" in r

        # Roadmap handles malformed model output via fallback
        rm = RoadmapService.generate_roadmap("ML Engineer", [], [])
        assert isinstance(rm, dict) and len(rm["weeks"]) == 4

    @patch("app.services.feedback_service.is_live_client_ready", return_value=True)
    @patch("app.services.feedback_service.client")
    def test_feedback_malformed_and_incomplete_gemini_responses_return_unavailable(
        self, mock_client, _mock_ready, caplog
    ):
        """Malformed JSON or missing required dimensions log validation warning and return unavailable."""
        mock_response = MagicMock()
        mock_response.text = '{"technical_score": 8, "communication_score": 7, "summary": "Incomplete"}'
        mock_client.models.generate_content.return_value = mock_response

        with caplog.at_level(logging.WARNING, logger="app.services.feedback_service"):
            result = evaluate_answer("Explain caching.", "Redis caches hot reads.", "Backend Engineer")

        assert "schema/score validation" in caplog.text.lower()
        assert result["evaluation_source"] == "unavailable"
        assert result["error_code"] == "invalid_response"
        for dim in SCORING_DIMENSIONS:
            assert result[dim] is None

        bad_json = MagicMock()
        bad_json.text = "{not valid json"
        mock_client.models.generate_content.return_value = bad_json
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="app.services.feedback_service"):
            bad_result = evaluate_answer("Explain caching.", "Redis caches hot reads.", "Backend Engineer")

        assert "schema/score validation" in caplog.text.lower()
        assert bad_result["evaluation_source"] == "unavailable"
        assert bad_result["error_code"] == "invalid_response"
        for dim in SCORING_DIMENSIONS:
            assert bad_result[dim] is None

    @patch("app.services.llm_service.is_live_client_ready", return_value=True)
    @patch("app.services.llm_service.client")
    def test_star_gemini_conflicting_overall_and_invalid_responses(
        self, mock_client, _mock_ready, caplog
    ):
        """Conflicting Gemini overall_score is ignored; invalid components safely fall back."""
        conflicting_response = MagicMock()
        conflicting_response.text = (
            '{"situation_score": 9, "task_score": 9, "action_score": 9, "result_score": 9, '
            '"overall_score": 1, "situation_feedback": "Good", "task_feedback": "Good", '
            '"action_feedback": "Good", "result_feedback": "Good", "missing_sections": [], '
            '"rewritten_star_response": "**Situation:** ...", "key_improvements": []}'
        )
        mock_client.models.generate_content.return_value = conflicting_response

        result = STARCoachService.evaluate_star("Conflict question", "I resolved it.")
        assert result["overall_score"] == 9
        assert type(result["overall_score"]) is int
        assert result["situation_score"] == 9.0
        assert type(result["situation_score"]) is float

        invalid_response = MagicMock()
        invalid_response.text = (
            '{"situation_score": "9", "task_score": 9, "action_score": 9, "result_score": 9, '
            '"situation_feedback": "Good", "task_feedback": "Good", "action_feedback": "Good", '
            '"result_feedback": "Good", "missing_sections": [], '
            '"rewritten_star_response": "**Situation:** ...", "key_improvements": []}'
        )
        mock_client.models.generate_content.return_value = invalid_response
        with caplog.at_level(logging.WARNING, logger="app.services.llm_service"):
            fallback = STARCoachService.evaluate_star("Conflict question", "I resolved it.")

        assert "failed validation" in caplog.text.lower()
        assert fallback["overall_score"] == 8
        assert type(fallback["situation_score"]) is float

    def test_empty_or_whitespace_inputs_do_not_crash(self):
        """Verify passing empty or whitespace strings handles gracefully across all tools."""
        q = generate_interview_questions("", "Software Engineer", [], "Beginner")
        assert len(q) == 5

        r = ResumeAnalyzerService.analyze_resume("   ")
        assert isinstance(r, dict)

        jm = JobMatchService.analyze_match("   ", "   ")
        assert isinstance(jm, dict)

        rm = RoadmapService.generate_roadmap("", [], [])
        assert isinstance(rm, dict)

        rec = RecruiterService.simulate_recruiter("", 0.0, 0.0, 0.0, [], [])
        assert isinstance(rec, dict)

        star = STARCoachService.evaluate_star("", "")
        assert isinstance(star, dict)


# ── 3. Multi-User Isolation & Security Verification ───────────────────────────

@pytest.fixture
def db_session():
    """Create isolated in-memory test database."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


def test_complete_multi_user_data_and_analytics_isolation(db_session):
    """
    CRITICAL PROOF: Ensure User A and User B have complete isolation across:
    - Interviews
    - Resume Analyses
    - Job Matches
    - Analytics & KPI aggregates
    """
    user_repo = UserRepository(db_session)
    interview_repo = InterviewRepository(db_session)
    resume_repo = ResumeRepository(db_session)
    job_repo = JobMatchRepository(db_session)

    # 1. Create User A and User B
    user_a = user_repo.create_user("user_a@test.com", "hash_a")
    user_b = user_repo.create_user("user_b@test.com", "hash_b")

    # 2. Add Interviews: User A scores 10.0, User B scores 3.0
    interview_repo.save_interview(
        session_id="session-user-a-1",
        user_id=user_a.id,
        role="Principal Engineer",
        difficulty="Advanced",
        resume_filename="user_a_resume.pdf",
        overall_score=10.0,
        recommendation_status="STRONG HIRE",
        questions_data=[{"technical_score": 10, "communication_score": 10, "problem_solving": 10, "confidence": 10, "relevance_score": 10}]
    )

    interview_repo.save_interview(
        session_id="session-user-b-1",
        user_id=user_b.id,
        role="Junior Developer",
        difficulty="Beginner",
        resume_filename="user_b_resume.pdf",
        overall_score=3.0,
        recommendation_status="NO HIRE",
        questions_data=[{"technical_score": 3, "communication_score": 3, "problem_solving": 3, "confidence": 3, "relevance_score": 3}]
    )

    # 3. Add Resumes
    resume_repo.save_analysis(user_a.id, "resume_a.pdf", 95.0, 98.0, '{"data": "A"}')
    resume_repo.save_analysis(user_b.id, "resume_b.pdf", 40.0, 45.0, '{"data": "B"}')

    # 4. Add Job Matches
    job_repo.save_analysis(user_a.id, "resume_a.pdf", "Staff Engineer", 92.0, '{"data": "A"}')
    job_repo.save_analysis(user_b.id, "resume_b.pdf", "Intern", 35.0, '{"data": "B"}')

    # ── VERIFY USER A ISOLATION ──
    user_a_interviews = interview_repo.get_all_interviews(user_id=user_a.id)
    assert len(user_a_interviews) == 1
    assert user_a_interviews[0].session_id == "session-user-a-1"
    assert user_a_interviews[0].overall_score == 10.0

    user_a_resumes = resume_repo.get_all_for_user(user_id=user_a.id)
    assert len(user_a_resumes) == 1
    assert user_a_resumes[0].resume_filename == "resume_a.pdf"
    assert user_a_resumes[0].ats_score == 95.0

    user_a_jobs = job_repo.get_all_for_user(user_id=user_a.id)
    assert len(user_a_jobs) == 1
    assert user_a_jobs[0].job_title == "Staff Engineer"

    # User A Analytics must NOT be polluted by User B's score 3.0
    kpis_a = AnalyticsService.get_kpis(user_a_interviews)
    assert kpis_a["avg_score"] == 10.0
    assert kpis_a["lowest_score"] == 10.0

    # ── VERIFY USER B ISOLATION ──
    user_b_interviews = interview_repo.get_all_interviews(user_id=user_b.id)
    assert len(user_b_interviews) == 1
    assert user_b_interviews[0].session_id == "session-user-b-1"
    assert user_b_interviews[0].overall_score == 3.0

    user_b_resumes = resume_repo.get_all_for_user(user_id=user_b.id)
    assert len(user_b_resumes) == 1
    assert user_b_resumes[0].resume_filename == "resume_b.pdf"
    assert user_b_resumes[0].ats_score == 40.0

    user_b_jobs = job_repo.get_all_for_user(user_id=user_b.id)
    assert len(user_b_jobs) == 1
    assert user_b_jobs[0].job_title == "Intern"

    # User B Analytics must NOT be polluted by User A's score 10.0
    kpis_b = AnalyticsService.get_kpis(user_b_interviews)
    assert kpis_b["avg_score"] == 3.0
    assert kpis_b["highest_score"] == 3.0
