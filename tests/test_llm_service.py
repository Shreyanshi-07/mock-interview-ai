"""Unit and integration tests for the centralized LLM client, schemas, grounding, and mock fallbacks."""

from app.services.job_match_service import JobMatchService
from app.services.llm_service import (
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
    JobMatchSchema,
    QuestionList,
    RecruiterSimulationSchema,
    ResumeAnalysisSchema,
    RoadmapSchema,
    STARCoachSchema,
)
from app.services.star_coach_service import STARCoachService


def test_get_mock_questions_structure():
    """Verify mock question generation conforms to the 5-question schema."""
    result = get_mock_questions(role="Backend Developer", skills=["Python", "PostgreSQL"], difficulty="Intermediate")
    assert isinstance(result, QuestionList)
    assert len(result.questions) == 5
    assert len(result.rationales) == 5
    assert all(isinstance(q, str) and len(q) > 10 for q in result.questions)


def test_generate_interview_questions_grounding():
    """Verify question generation works cleanly with resume text provided."""
    resume_text = "Senior Software Engineer with 5 years experience building payment systems using Redis and FastAPI."
    questions = generate_interview_questions(
        resume_text=resume_text,
        role="Backend Developer",
        skills=["Python", "FastAPI", "Redis"],
        difficulty="Advanced"
    )
    assert isinstance(questions, list)
    assert len(questions) == 5


def test_generate_interview_questions_with_metadata_returns_rationales():
    """Verify question generation returns structured QuestionList with per-question rationales."""
    resume_text = "Full Stack Engineer with React, Node.js, and PostgreSQL background."
    meta = generate_interview_questions_with_metadata(
        role="Full Stack Developer",
        skills=["React", "PostgreSQL"],
        difficulty="Intermediate",
        resume_text=resume_text
    )
    assert isinstance(meta, QuestionList)
    assert len(meta.questions) == 5
    assert meta.rationales is not None
    assert len(meta.rationales) == 5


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
    """Verify STAR coach scoring and component breakdown."""
    star = get_mock_star_evaluation()
    assert isinstance(star, STARCoachSchema)
    for score in [star.situation_score, star.task_score, star.action_score, star.result_score, star.overall_score]:
        assert 0 <= score <= 10
    assert "Situation:" in star.rewritten_star_response
    assert "Action:" in star.rewritten_star_response
    assert len(star.key_improvements) > 0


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
