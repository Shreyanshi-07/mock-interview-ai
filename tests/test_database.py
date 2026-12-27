import json
from decimal import Decimal

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.constants import SCORING_VERSION_5DIM, SCORING_VERSION_LEGACY_4DIM
from app.database.models import (
    Base,
    FeedbackBullet,
    Interview,
    QuestionEvaluation,
)
from app.repository.interview_repository import InterviewRepository
from app.repository.job_match_repository import JobMatchRepository
from app.repository.resume_repository import ResumeRepository
from app.repository.star_repository import STARRepository
from app.repository.user_repository import UserRepository
from app.services.analytics_service import AnalyticsService


@pytest.fixture
def db_session():
    """Fixture that initializes an in-memory SQLite database and yields a session."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture
def test_user(db_session):
    """Fixture to create a primary test user."""
    user_repo = UserRepository(db_session)
    user = user_repo.create_user(email="alice@example.com", password_hash="hashed_pw_alice")
    return user


@pytest.fixture
def secondary_user(db_session):
    """Fixture to create a second test user for isolation tests."""
    user_repo = UserRepository(db_session)
    user = user_repo.create_user(email="bob@example.com", password_hash="hashed_pw_bob")
    return user


def test_user_repository_crud(db_session):
    """Test user creation and lookup by email or ID."""
    repo = UserRepository(db_session)
    created = repo.create_user("charlie@example.com", "hash_charlie")
    assert created.id is not None
    assert created.email == "charlie@example.com"

    fetched = repo.get_user_by_email("charlie@example.com")
    assert fetched is not None
    assert fetched.id == created.id

    fetched_by_id = repo.get_user_by_id(created.id)
    assert fetched_by_id is not None
    assert fetched_by_id.email == "charlie@example.com"


def test_save_and_retrieve_interview(db_session, test_user):
    """Test saving a complete interview session with questions and bullets, then fetching it."""
    repo = InterviewRepository(db_session)

    mock_questions = [
        {
            "question": "What is Python?",
            "answer": "A programming language.",
            "technical_score": 8,
            "communication_score": 7,
            "problem_solving": 9,
            "confidence": 6,
            "relevance_score": 10,
            "summary": "Good overall explanation.",
            "strengths": ["Clear definition", "Confident tone"],
            "weaknesses": ["Could mention speed"],
            "improvements": ["Mention CPython optimization"]
        },
        {
            "question": "What is SQL?",
            "answer": "A database language.",
            "technical_score": 6,
            "communication_score": 8,
            "problem_solving": 7,
            "confidence": 8,
            "relevance_score": 9,
            "summary": "Understands basics.",
            "strengths": ["Good definitions"],
            "weaknesses": [],
            "improvements": []
        }
    ]

    # Save
    saved_interview = repo.save_interview(
        session_id="test-session-123",
        user_id=test_user.id,
        role="Backend Engineer",
        difficulty="Intermediate",
        resume_filename="my_resume.pdf",
        overall_score=7.4,
        recommendation_status="HIRE",
        questions_data=mock_questions
    )

    assert saved_interview.id is not None
    assert saved_interview.session_id == "test-session-123"
    assert saved_interview.user_id == test_user.id
    assert saved_interview.overall_score == 7.4

    # Assert average snapshot calculations (Technical: (8+6)/2=7.0, Communication: (7+8)/2=7.5, etc.)
    assert saved_interview.avg_technical == 7.0
    assert saved_interview.avg_communication == 7.5
    assert saved_interview.avg_problem_solving == 8.0
    assert saved_interview.avg_confidence == 7.0
    assert saved_interview.avg_relevance == 9.5

    # Retrieve all for user
    interviews = repo.get_all_interviews(user_id=test_user.id)
    assert len(interviews) == 1
    assert interviews[0].session_id == "test-session-123"

    # Retrieve detailed by ID
    detailed = repo.get_interview_by_id(saved_interview.id, user_id=test_user.id)
    assert detailed is not None
    assert len(detailed.questions) == 2

    # Check question index ordering
    q1 = detailed.questions[0]
    assert q1.question_text == "What is Python?"
    assert len(q1.bullets) == 4

    bullets_by_type = {}
    for b in q1.bullets:
        bullets_by_type.setdefault(b.bullet_type, []).append(b.content)

    assert "strength" in bullets_by_type
    assert len(bullets_by_type["strength"]) == 2
    assert "Clear definition" in bullets_by_type["strength"]
    assert "Mention CPython optimization" in bullets_by_type["improvement"]


def test_multi_user_isolation(db_session, test_user, secondary_user):
    """Test that interviews belonging to User A are isolated from User B."""
    repo = InterviewRepository(db_session)

    # Save for test_user
    repo.save_interview(
        session_id="session-user-1",
        user_id=test_user.id,
        role="Frontend Developer",
        difficulty="Beginner",
        resume_filename=None,
        overall_score=8.0,
        recommendation_status="HIRE",
        questions_data=[]
    )

    # Save for secondary_user
    repo.save_interview(
        session_id="session-user-2",
        user_id=secondary_user.id,
        role="DevOps Engineer",
        difficulty="Advanced",
        resume_filename=None,
        overall_score=9.0,
        recommendation_status="STRONG HIRE",
        questions_data=[]
    )

    user1_interviews = repo.get_all_interviews(user_id=test_user.id)
    user2_interviews = repo.get_all_interviews(user_id=secondary_user.id)

    assert len(user1_interviews) == 1
    assert user1_interviews[0].session_id == "session-user-1"
    assert user1_interviews[0].role == "Frontend Developer"

    assert len(user2_interviews) == 1
    assert user2_interviews[0].session_id == "session-user-2"
    assert user2_interviews[0].role == "DevOps Engineer"


def test_cascade_delete(db_session, test_user):
    """Test that deleting an interview cascades and clears associated questions and bullets."""
    repo = InterviewRepository(db_session)

    mock_questions = [
        {
            "question": "Q1",
            "answer": "A1",
            "technical_score": 5,
            "communication_score": 5,
            "problem_solving": 5,
            "confidence": 5,
            "relevance_score": 5,
            "summary": "Summary",
            "strengths": ["Strength"],
            "weaknesses": ["Weakness"],
            "improvements": ["Improvement"]
        }
    ]

    saved = repo.save_interview(
        session_id="session-to-delete",
        user_id=test_user.id,
        role="QA Engineer",
        difficulty="Beginner",
        resume_filename=None,
        overall_score=5.0,
        recommendation_status="HOLD",
        questions_data=mock_questions
    )

    # Check that entries exist in base tables
    assert db_session.query(Interview).count() == 1
    assert db_session.query(QuestionEvaluation).count() == 1
    assert db_session.query(FeedbackBullet).count() == 3

    # Delete
    deleted = repo.delete_interview(saved.id, user_id=test_user.id)
    assert deleted is True

    # Verify counts are 0
    assert db_session.query(Interview).count() == 0
    assert db_session.query(QuestionEvaluation).count() == 0
    assert db_session.query(FeedbackBullet).count() == 0


def test_analytics_computations(db_session, test_user):
    """Test analytics calculations and growth rates using mock database snapshots."""
    repo = InterviewRepository(db_session)

    # Create two interviews: first score low, second score high to verify growth
    repo.save_interview(
        session_id="session-1",
        user_id=test_user.id,
        role="Data Scientist",
        difficulty="Beginner",
        resume_filename=None,
        overall_score=5.0,
        recommendation_status="HOLD",
        questions_data=[
            {
                "question": "Q1", "answer": "A1",
                "technical_score": 4, "communication_score": 6, "problem_solving": 4, "confidence": 6, "relevance_score": 5,
                "summary": "S", "strengths": [], "weaknesses": [], "improvements": []
            }
        ]
    )

    repo.save_interview(
        session_id="session-2",
        user_id=test_user.id,
        role="Data Scientist",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=8.5,
        recommendation_status="STRONG HIRE",
        questions_data=[
            {
                "question": "Q2", "answer": "A2",
                "technical_score": 8, "communication_score": 8, "problem_solving": 9, "confidence": 9, "relevance_score": 9,
                "summary": "S", "strengths": [], "weaknesses": [], "improvements": []
            }
        ]
    )

    interviews = repo.get_all_interviews(user_id=test_user.id)
    assert len(interviews) == 2

    # KPIs (5.0 and 8.5)
    kpis = AnalyticsService.get_kpis(interviews)
    assert kpis["total_completed"] == 2
    assert kpis["avg_score"] == 6.8  # (5.0 + 8.5)/2 = 6.75 -> 6.8
    assert kpis["highest_score"] == 8.5
    assert kpis["lowest_score"] == 5.0

    # Competency Averages
    comp_avgs = AnalyticsService.get_competency_averages(interviews)
    assert comp_avgs["Technical"] == 6.0
    assert comp_avgs["Problem Solving"] == 6.5
    assert comp_avgs["Confidence"] == 7.5

    # Strengths / Weaknesses / Growth
    metrics = AnalyticsService.get_strengths_and_weaknesses(interviews)
    assert metrics["strongest"] in ["Communication", "Confidence"]
    assert metrics["weakest"] == "Technical"

    # Growth metrics:
    # Most improved should be Problem Solving with +5.0
    assert metrics["most_improved"] == "Problem Solving"
    assert metrics["growth_rate"] == 5.0

    # Readiness Assessment: (5.0 + 8.5)/2 = 6.75 -> 67.5 -> ROUND_HALF_UP = 68
    readiness = AnalyticsService.get_readiness_assessment(interviews)
    assert readiness["percentage"] == 68
    assert readiness["tier"] == "Moderate Readiness (Junior Role)"


def test_resume_and_job_match_repositories(db_session, test_user):
    """Test saving and retrieving ATS resume analysis and Job Match analysis."""
    resume_repo = ResumeRepository(db_session)
    job_repo = JobMatchRepository(db_session)

    # Save resume analysis
    r_item = resume_repo.save_analysis(
        user_id=test_user.id,
        resume_filename="resume_v1.pdf",
        ats_score=85.0,
        quality_score=90.0,
        analysis_data='{"strengths": ["Clean layout"]}'
    )
    assert r_item.id is not None
    resumes = resume_repo.get_all_for_user(test_user.id)
    assert len(resumes) == 1
    assert resumes[0].ats_score == 85.0

    # Save job match
    j_item = job_repo.save_analysis(
        user_id=test_user.id,
        resume_filename="resume_v1.pdf",
        job_title="Full Stack Engineer",
        match_percentage=78.5,
        analysis_data='{"missing_skills": ["GraphQL"]}'
    )
    assert j_item.id is not None
    matches = job_repo.get_all_for_user(test_user.id)
    assert len(matches) == 1
    assert matches[0].match_percentage == 78.5


def test_star_repository_crud_and_isolation(db_session, test_user, secondary_user):
    """Test STARRepository CRUD operations and multi-user isolation on STAR Story Bank."""
    star_repo = STARRepository(db_session)

    mock_eval = {
        "situation_score": 8,
        "task_score": 7,
        "action_score": 9,
        "result_score": 9,
        "overall_score": 8,
        "rewritten_star_response": "**Situation:** Prod bug. **Task:** Fix. **Action:** Refactor. **Result:** Fixed.",
        "key_improvements": ["Add metrics"]
    }

    # Save for test_user
    story_a = star_repo.save_evaluation(
        user_id=test_user.id,
        question="Tell me about a time you led a migration.",
        candidate_answer="I managed the migration from monolith to microservices.",
        evaluation_result=mock_eval
    )
    assert story_a.id is not None
    assert story_a.overall_score == 8

    # Save for secondary_user
    story_b = star_repo.save_evaluation(
        user_id=secondary_user.id,
        question="Describe a difficult bug.",
        candidate_answer="I debugged a race condition.",
        evaluation_result=mock_eval
    )
    assert story_b.id is not None

    # Isolation check
    user_a_stories = star_repo.get_all_for_user(test_user.id)
    assert len(user_a_stories) == 1
    assert user_a_stories[0].question == "Tell me about a time you led a migration."

    user_b_stories = star_repo.get_all_for_user(secondary_user.id)
    assert len(user_b_stories) == 1
    assert user_b_stories[0].question == "Describe a difficult bug."

    # Delete check
    del_res = star_repo.delete_evaluation(story_a.id, test_user.id)
    assert del_res is True
    assert len(star_repo.get_all_for_user(test_user.id)) == 0
    # Secondary user story remains intact
    assert len(star_repo.get_all_for_user(secondary_user.id)) == 1


def test_interview_decimal_round_trip_and_canonical_averages(tmp_path):
    """Persist and reload 2-decimal question scores, ROUND_HALF_UP averages, and v2_5dim version."""
    db_file = tmp_path / "decimal_roundtrip.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    try:
        with Session() as db:
            user = UserRepository(db).create_user("dec@example.com", "hash_dec")
            repo = InterviewRepository(db)
            saved = repo.save_interview(
                session_id="dec-sess-1",
                user_id=user.id,
                role="Backend Engineer",
                difficulty="Senior",
                resume_filename="resume.pdf",
                overall_score=7.4,  # Deliberately distinct from mean to prove no overwrite
                recommendation_status="HIRE",
                questions_data=[
                    {
                        "question": "Q1",
                        "answer": "A1",
                        "technical_score": Decimal("7.555"),  # -> 7.56
                        "communication_score": 7.0,
                        "problem_solving": 9.0,
                        "confidence": 6.0,
                        "relevance_score": 10.0,
                        "summary": "S1",
                        "strengths": [],
                        "weaknesses": [],
                        "improvements": [],
                    },
                    {
                        "question": "Q2",
                        "answer": "A2",
                        "technical_score": 8.0,
                        "communication_score": 8.0,
                        "problem_solving": 7.0,
                        "confidence": 8.0,
                        "relevance_score": 9.0,
                        "summary": "S2",
                        "strengths": [],
                        "weaknesses": [],
                        "improvements": [],
                    },
                    {
                        "question": "Q3",
                        "answer": "A3",
                        "technical_score": 6.0,
                        "communication_score": 7.0,
                        "problem_solving": 7.0,
                        "confidence": 7.0,
                        "relevance_score": 9.0,
                        "summary": "S3",
                        "strengths": [],
                        "weaknesses": [],
                        "improvements": [],
                    },
                ],
            )
            saved_id = saved.id
            user_id = user.id

        # Re-open fresh session to confirm actual SQLite persistence (not identity map cache)
        with Session() as db:
            reloaded = InterviewRepository(db).get_interview_by_id(saved_id, user_id=user_id)
            assert reloaded is not None
            assert reloaded.scoring_version == SCORING_VERSION_5DIM
            assert reloaded.overall_score == 7.4
            assert reloaded.recommendation_status == "HIRE"
            # (7.56 + 8.00 + 6.00) / 3 = 7.1866... -> 7.19
            assert reloaded.avg_technical == 7.19
            # (7 + 8 + 7) / 3 = 7.333... -> 7.33
            assert reloaded.avg_communication == 7.33
            # (9 + 7 + 7) / 3 = 7.666... -> 7.67
            assert reloaded.avg_problem_solving == 7.67
            # (6 + 8 + 7) / 3 = 7.00
            assert reloaded.avg_confidence == 7.0
            # (10 + 9 + 9) / 3 = 9.333... -> 9.33
            assert reloaded.avg_relevance == 9.33

            q1 = sorted(reloaded.questions, key=lambda q: q.question_index)[0]
            assert q1.technical_score == 7.56
            assert type(q1.technical_score) is float
            assert q1.relevance_score == 10.0
    finally:
        engine.dispose()


def test_save_interview_version_validation_and_legacy_4_dim_path(db_session, test_user):
    """v2_5dim rejects missing relevance_score; explicit v1_4dim permits legacy 4-dim saves."""
    repo = InterviewRepository(db_session)
    legacy_questions = [
        {
            "question": "Legacy Q",
            "answer": "Legacy A",
            "technical_score": 8.25,
            "communication_score": 7.5,
            "problem_solving": 9.0,
            "confidence": 6.75,
            "summary": "Legacy summary",
        }
    ]

    with pytest.raises(ValueError, match="relevance_score"):
        repo.save_interview(
            session_id="missing-rel-v2",
            user_id=test_user.id,
            role="Backend Engineer",
            difficulty="Mid",
            resume_filename=None,
            overall_score=7.9,
            recommendation_status="HIRE",
            questions_data=legacy_questions,
        )

    legacy_saved = repo.save_interview(
        session_id="explicit-v1-4dim",
        user_id=test_user.id,
        role="Backend Engineer",
        difficulty="Mid",
        resume_filename=None,
        overall_score=7.9,
        recommendation_status="HIRE",
        questions_data=legacy_questions,
        scoring_version=SCORING_VERSION_LEGACY_4DIM,
    )
    assert legacy_saved.scoring_version == SCORING_VERSION_LEGACY_4DIM
    assert legacy_saved.avg_technical == 8.25
    assert legacy_saved.avg_relevance == 0.0
    assert legacy_saved.questions[0].technical_score == 8.25

    with pytest.raises(ValueError, match="scoring_version"):
        repo.save_interview(
            session_id="bad-version",
            user_id=test_user.id,
            role="Backend Engineer",
            difficulty="Mid",
            resume_filename=None,
            overall_score=7.0,
            recommendation_status="HIRE",
            questions_data=[],
            scoring_version="invalid_version",
        )


def test_star_repository_decimal_round_trip_json_safe_and_strict_validation(tmp_path):
    """STARRepository preserves 2-dp component scores, integer overall_score, and Decimal-safe JSON."""
    db_file = tmp_path / "star_roundtrip.db"
    engine = create_engine(f"sqlite:///{db_file.as_posix()}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    try:
        with Session() as db:
            user = UserRepository(db).create_user("star@example.com", "hash_star")
            repo = STARRepository(db)
            payload = {
                "situation_score": Decimal("7.555"),  # -> 7.56
                "task_score": 6.25,
                "action_score": Decimal("8.95"),
                "result_score": 9.1,
                "overall_score": 5,  # Deliberately distinct to prove no silent recomputation
                "rewritten_star_response": "**Situation:** Decimal test.",
                "key_improvements": ["Keep metrics concrete."],
            }
            saved = repo.save_evaluation(
                user_id=user.id,
                question="Tell me about a scaling challenge.",
                candidate_answer="I scaled the service.",
                evaluation_result=payload,
            )
            saved_id = saved.id
            user_id = user.id

            # Missing component score rejected
            for missing_key in ("situation_score", "task_score", "action_score", "result_score", "overall_score"):
                incomplete = {k: v for k, v in payload.items() if k != missing_key}
                with pytest.raises(ValueError, match=missing_key):
                    repo.save_evaluation(user_id, "Q", "A", incomplete)

            # Invalid component and non-integer overall scores rejected
            with pytest.raises(ValueError):
                repo.save_evaluation(user_id, "Q", "A", {**payload, "situation_score": "7.5"})
            with pytest.raises(ValueError):
                repo.save_evaluation(user_id, "Q", "A", {**payload, "overall_score": 7.5})
            with pytest.raises(ValueError):
                repo.save_evaluation(user_id, "Q", "A", {**payload, "overall_score": True})

        with Session() as db:
            reloaded = STARRepository(db).get_by_id(saved_id, user_id=user_id)
            assert reloaded is not None
            assert reloaded.situation_score == 7.56
            assert reloaded.task_score == 6.25
            assert reloaded.action_score == 8.95
            assert reloaded.result_score == 9.1
            for val in (
                reloaded.situation_score,
                reloaded.task_score,
                reloaded.action_score,
                reloaded.result_score,
            ):
                assert type(val) is float
            assert reloaded.overall_score == 5
            assert type(reloaded.overall_score) is int

            parsed_json = json.loads(reloaded.evaluation_data)
            assert parsed_json["situation_score"] == 7.555
            assert parsed_json["action_score"] == 8.95
            assert parsed_json["overall_score"] == 5
    finally:
        engine.dispose()
