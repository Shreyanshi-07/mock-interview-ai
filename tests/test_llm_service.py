"""Unit and integration tests for the centralized LLM client, schemas, grounding, and mock fallbacks."""

from decimal import Decimal
from unittest.mock import patch

import pytest
from google.genai import _transformers, types
from pydantic import ValidationError

from app.services import feedback_service
from app.services.job_match_service import JobMatchService
from app.services.llm_service import (
    MODEL_ID,
    generate_interview_questions,
    generate_interview_questions_with_metadata,
    get_mock_job_match,
    get_mock_questions,
    get_mock_recruiter_simulation,
    get_mock_resume_analysis,
    get_mock_roadmap,
    get_mock_star_evaluation,
)
from app.services.recruiter_service import RecruiterService
from app.services.resume_analyzer_service import ResumeAnalyzerService
from app.services.roadmap_service import RoadmapService
from app.services.schemas import (
    FeedbackReport,
    JobMatchSchema,
    QuestionList,
    RecruiterSimulationSchema,
    ResumeAnalysisSchema,
    RoadmapSchema,
    STARCoachResponseSchema,
    STARCoachSchema,
)
from app.services.scoring_service import compute_star_overall_score
from app.services.star_coach_service import STARCoachService


def test_get_mock_questions_structure():
    """Verify mock question generation conforms to the 5-question schema."""
    result = get_mock_questions(role="Backend Developer", skills=["Python", "PostgreSQL"], difficulty="Intermediate")
    assert isinstance(result, QuestionList)
    assert len(result.questions) == 5
    assert len(result.rationales) == 5
    assert all(isinstance(q, str) and len(q) > 10 for q in result.questions)


def test_generate_interview_questions_grounding():
    """Verify mixed-mode question generation combines grounded and role questions cleanly."""
    resume_text = "Senior Software Engineer with 5 years experience building payment systems using Redis and FastAPI."
    questions = generate_interview_questions(
        resume_text=resume_text,
        role="Backend Developer",
        skills=["Python", "FastAPI", "Redis"],
        difficulty="Advanced",
        interview_mode="mixed",
    )
    assert isinstance(questions, list)
    assert len(questions) == 5


def test_generate_interview_questions_with_metadata_returns_rationales():
    """Verify mixed-mode question generation returns structured QuestionList with rationales and categories."""
    resume_text = "Full Stack Engineer with React, Node.js, and PostgreSQL background."
    meta = generate_interview_questions_with_metadata(
        role="Full Stack Developer",
        skills=["React", "PostgreSQL"],
        difficulty="Intermediate",
        resume_text=resume_text,
        interview_mode="mixed",
    )
    assert isinstance(meta, QuestionList)
    assert len(meta.questions) == 5
    assert meta.rationales is not None
    assert len(meta.rationales) == 5
    assert meta.categories is not None
    assert "document_grounded" in meta.categories
    assert "general_role_based" in meta.categories


def test_mock_resume_analysis():
    """Verify ATS resume analysis schema structure and score boundaries."""
    analysis = get_mock_resume_analysis()
    assert isinstance(analysis, ResumeAnalysisSchema)
    assert 0 <= analysis.ats_score <= 100
    assert 0 <= analysis.quality_score <= 100
    assert len(analysis.technical_skills) > 0
    assert len(analysis.prioritized_improvements) > 0


def test_mock_job_match():
    """Verify Job Match analysis schema structure."""
    match = get_mock_job_match(role="Senior Backend Engineer")
    assert isinstance(match, JobMatchSchema)
    assert 0 <= match.match_percentage <= 100
    assert 0 <= match.interview_readiness_score <= 100
    assert len(match.missing_skills) > 0


def test_mock_roadmap():
    """Verify 4-week roadmap structure and sequential week ordering."""
    roadmap = get_mock_roadmap(role="Data Engineer")
    assert isinstance(roadmap, RoadmapSchema)
    assert len(roadmap.weeks) == 4
    for idx, week in enumerate(roadmap.weeks, start=1):
        assert week.week == idx
        assert len(week.topics) > 0
        assert len(week.practice_suggestions) > 0
        assert week.priority in ["High", "Medium", "Low"]
        assert week.estimated_hours > 0


def test_mock_recruiter_simulation():
    """Verify Recruiter simulation schema structure."""
    recruiter = get_mock_recruiter_simulation(role="Full Stack Developer")
    assert isinstance(recruiter, RecruiterSimulationSchema)
    assert recruiter.decision in ["Hire", "Maybe", "Reject"]
    assert 0 <= recruiter.confidence <= 100
    assert len(recruiter.strengths) > 0
    assert len(recruiter.recruiter_notes) > 10


def test_mock_star_evaluation():
    """Verify STAR coach scoring keeps Decimal components internally and computes overall_score canonically."""
    star = get_mock_star_evaluation()
    assert isinstance(star, STARCoachSchema)
    for score in [star.situation_score, star.task_score, star.action_score, star.result_score]:
        assert isinstance(score, Decimal)
        assert 0 <= score <= 10
    assert type(star.overall_score) is int
    assert star.overall_score == int(
        compute_star_overall_score(
            star.situation_score,
            star.task_score,
            star.action_score,
            star.result_score,
        )
    )
    assert "Situation:" in star.rewritten_star_response
    assert "Action:" in star.rewritten_star_response
    assert len(star.key_improvements) > 0


def test_gemini_schemas_expose_numeric_type_only():
    """Gemini must receive Type.NUMBER (no anyOf string union) for Decimal score fields."""
    fb_schema = _transformers.t_schema(None, FeedbackReport)
    for field in ("technical_score", "communication_score", "problem_solving", "confidence", "relevance_score"):
        prop = fb_schema.properties[field]
        assert prop.type == types.Type.NUMBER
        assert prop.any_of is None

    star_schema = _transformers.t_schema(None, STARCoachResponseSchema)
    for field in ("situation_score", "task_score", "action_score", "result_score"):
        prop = star_schema.properties[field]
        assert prop.type == types.Type.NUMBER
        assert prop.any_of is None
    assert "overall_score" not in star_schema.properties
    assert "overall_score" not in (star_schema.required or [])


def test_star_schema_computes_overall_deterministically_and_ignores_conflicts():
    """Missing, conflicting, or bogus overall_score must never override Python's formula."""
    base = {
        "situation_score": 8,
        "task_score": 7,
        "action_score": 9,
        "result_score": 8,
        "situation_feedback": "Clear.",
        "task_feedback": "Clear.",
        "action_feedback": "Clear.",
        "result_feedback": "Clear.",
        "missing_sections": [],
        "rewritten_star_response": "**Situation:** ...",
        "key_improvements": ["Quantify impact."],
    }
    expected = int(compute_star_overall_score(8, 7, 9, 8))

    omitted = STARCoachSchema.model_validate(base)
    assert omitted.overall_score == expected
    assert type(omitted.overall_score) is int
    assert isinstance(omitted.situation_score, Decimal)

    conflicting = STARCoachSchema.model_validate({**base, "overall_score": 1})
    assert conflicting.overall_score == expected

    malformed_overall = STARCoachSchema.model_validate({**base, "overall_score": "not-a-number"})
    assert malformed_overall.overall_score == expected


def test_star_schema_clamps_and_quantizes_component_scores():
    """STAR component scores clamp to [0, 10] and quantize to 2 dp before overall calculation."""
    model = STARCoachSchema.model_validate(
        {
            "situation_score": Decimal("7.495"),  # -> 7.50
            "task_score": Decimal("7.495"),       # -> 7.50
            "action_score": Decimal("7.495"),     # -> 7.50
            "result_score": Decimal("7.495"),     # -> 7.50
            "situation_feedback": "Ok",
            "task_feedback": "Ok",
            "action_feedback": "Ok",
            "result_feedback": "Ok",
            "missing_sections": [],
            "rewritten_star_response": "**Situation:** ...",
            "key_improvements": [],
        }
    )
    assert model.situation_score == Decimal("7.50")
    assert model.overall_score == 8

    clamped = STARCoachSchema.model_validate(
        {
            "situation_score": 15,
            "task_score": -4,
            "action_score": 12,
            "result_score": 0,
            "situation_feedback": "Ok",
            "task_feedback": "Ok",
            "action_feedback": "Ok",
            "result_feedback": "Ok",
            "missing_sections": [],
            "rewritten_star_response": "**Situation:** ...",
            "key_improvements": [],
        }
    )
    assert clamped.situation_score == Decimal("10.00")
    assert clamped.task_score == Decimal("0.00")
    assert clamped.action_score == Decimal("10.00")
    assert clamped.result_score == Decimal("0.00")
    # (10 + 0 + 20 + 0) / 6 = 5
    assert clamped.overall_score == 5


@pytest.mark.parametrize("bad_value", [True, False, "8", None, float("nan"), float("inf"), float("-inf")])
def test_star_schema_rejects_invalid_component_scores(bad_value):
    with pytest.raises(ValidationError):
        STARCoachResponseSchema.model_validate(
            {
                "situation_score": bad_value,
                "task_score": 7,
                "action_score": 8,
                "result_score": 8,
                "situation_feedback": "Ok",
                "task_feedback": "Ok",
                "action_feedback": "Ok",
                "result_feedback": "Ok",
                "missing_sections": [],
                "rewritten_star_response": "**Situation:** ...",
                "key_improvements": [],
            }
        )


def test_star_service_returns_float_components_and_int_overall():
    """STARCoachService.evaluate_star() converts component Decimals to float and keeps overall int."""
    response = STARCoachResponseSchema(
        situation_score=Decimal("7.555"),
        task_score=Decimal("6.5"),
        action_score=Decimal("9"),
        result_score=Decimal("8"),
        situation_feedback="Ok",
        task_feedback="Ok",
        action_feedback="Ok",
        result_feedback="Ok",
        missing_sections=[],
        rewritten_star_response="**Situation:** ...",
        key_improvements=["More metrics."],
    )
    with patch("app.services.star_coach_service.generate_structured_data", return_value=response) as mock_gen:
        result = STARCoachService.evaluate_star("Tell me about a challenge.", "I solved it.")

    assert mock_gen.call_args.kwargs["schema_cls"] is STARCoachResponseSchema
    assert "overall score is calculated deterministically" in mock_gen.call_args.kwargs["prompt"]
    for key in ("situation_score", "task_score", "action_score", "result_score"):
        assert type(result[key]) is float
    assert result["situation_score"] == 7.56
    assert type(result["overall_score"]) is int
    assert result["overall_score"] == int(compute_star_overall_score(7.56, 6.5, 9, 8))


def test_auxiliary_services_resilient_to_offline_mode():
    """Verify all auxiliary services execute gracefully without throwing errors in mock/offline mode."""
    # 1. Resume Analyzer
    res_analysis = ResumeAnalyzerService.analyze_resume("Python developer with Docker experience.")
    assert isinstance(res_analysis, dict)
    assert "ats_score" in res_analysis

    # 2. Job Match Service
    job_match = JobMatchService.analyze_match(
        resume_text="Experienced in SQL and Python.",
        job_description="Seeking a Senior Backend Engineer with Kubernetes and Redis."
    )
    assert isinstance(job_match, dict)
    assert "match_percentage" in job_match

    # 3. Roadmap Service
    roadmap = RoadmapService.generate_roadmap(
        role="DevOps Engineer",
        weak_areas=["Kubernetes"],
        job_gaps=["Terraform"]
    )
    assert isinstance(roadmap, dict)
    assert len(roadmap.get("weeks", [])) == 4

    # 4. Recruiter Service
    recruiter = RecruiterService.simulate_recruiter(
        role="Frontend Engineer",
        overall_score=7.5,
        technical=8.0,
        communication=7.0,
        strengths=["Clear React knowledge"],
        weaknesses=["CSS Grid details"]
    )
    assert isinstance(recruiter, dict)
    assert "decision" in recruiter

    # 5. STAR Coach Service
    star = STARCoachService.evaluate_star(
        question="Tell me about a time you solved a difficult bug.",
        answer="I noticed memory leaks in production, analyzed the heap dumps, found cyclic references, and refactored the cache."
    )
    assert isinstance(star, dict)
    assert "overall_score" in star


def test_configured_gemini_model_id():
    """Runtime Gemini model configuration must use gemini-3.5-flash-lite across LLM and feedback services."""
    assert MODEL_ID == "gemini-3.5-flash-lite"
    assert feedback_service.MODEL_ID == "gemini-3.5-flash-lite"
