"""Comprehensive unit tests for Candidate Intelligence Analytics calculations, readiness scores,
trend filtering, diagnostic weakness detection, and multi-user dashboard isolation.
"""

from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.models import (
    Base,
    Interview,
    STAREvaluation,
)
from app.repository.interview_repository import InterviewRepository
from app.repository.job_match_repository import JobMatchRepository
from app.repository.resume_repository import ResumeRepository
from app.repository.star_repository import STARRepository
from app.repository.user_repository import UserRepository
from app.services.analytics_service import AnalyticsService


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


@pytest.fixture
def test_users(db_session):
    """Create two test users for isolation tests."""
    user_repo = UserRepository(db_session)
    u1 = user_repo.create_user("alice@intel.com", "hash_alice")
    u2 = user_repo.create_user("bob@intel.com", "hash_bob")
    return u1, u2


def test_readiness_calculation_empty_interviews():
    """Verify that zero interviews returns an explicit insufficient data status."""
    res = AnalyticsService.get_overall_interview_readiness(interviews=[])
    assert res["status"] == "insufficient_data"
    assert res["score"] is None
    assert res["delta"] is None
    assert "Complete at least 1" in res["message"]


def test_readiness_calculation_single_and_multi_interview_with_weights(db_session, test_users):
    """Verify composite readiness index weighting across Technical (60%), STAR (20%), and Career (20%)."""
    u1, _ = test_users
    int_repo = InterviewRepository(db_session)
    star_repo = STARRepository(db_session)
    res_repo = ResumeRepository(db_session)
    job_repo = JobMatchRepository(db_session)

    # 1. Technical Interview: score = 8.0/10 -> 80/100
    int_repo.save_interview(
        session_id="s1",
        user_id=u1.id,
        role="Backend Engineer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=8.0,
        recommendation_status="HIRE",
        questions_data=[]
    )

    interviews = int_repo.get_all_interviews(u1.id)

    # Only technical available -> score should be 80
    r_tech_only = AnalyticsService.get_overall_interview_readiness(interviews)
    assert r_tech_only["score"] == 80
    assert r_tech_only["tier"] == "Good Readiness (Mid-Level Tier)"

    # 2. Add STAR evaluation: overall_score = 9/10 -> 90/100
    star_repo.save_evaluation(
        user_id=u1.id,
        question="Q",
        candidate_answer="A",
        evaluation_result={"overall_score": 9, "situation_score": 9, "task_score": 9, "action_score": 9, "result_score": 9}
    )
    stars = star_repo.get_all_for_user(u1.id)

    # 3. Add Career Match: ATS = 90.0, Job Match = 70.0 -> Career avg = 80.0
    res_repo.save_analysis(u1.id, "r.pdf", 90.0, 90.0, "{}")
    job_repo.save_analysis(u1.id, "r.pdf", "SWE", 70.0, "{}")
    resumes = res_repo.get_all_for_user(u1.id)
    jobs = job_repo.get_all_for_user(u1.id)

    # Expected: 0.60 * 80 + 0.20 * 90 + 0.20 * 80 = 48 + 18 + 16 = 82
    r_full = AnalyticsService.get_overall_interview_readiness(
        interviews=interviews,
        star_evals=stars,
        job_matches=jobs,
        resume_analyses=resumes
    )
    assert r_full["score"] == 82
    assert r_full["technical_component"] == 80.0
    assert r_full["star_component"] == 90.0
    assert r_full["career_component"] == 80.0


def test_competency_scorecard_and_trends(db_session, test_users):
    """Verify scorecard computes current score, prior score, trends, and qualitative interpretations."""
    u1, _ = test_users
    int_repo = InterviewRepository(db_session)

    # Interview 1 (older)
    int_repo.save_interview(
        session_id="s1",
        user_id=u1.id,
        role="Backend",
        difficulty="Beginner",
        resume_filename=None,
        overall_score=6.0,
        recommendation_status="HOLD",
        questions_data=[{
            "question": "Q", "answer": "A",
            "technical_score": 6, "communication_score": 6, "problem_solving": 5, "confidence": 6, "relevance_score": 7,
            "summary": "S", "strengths": [], "weaknesses": [], "improvements": []
        }]
    )

    # Interview 2 (newer - improved problem solving to 9)
    int_repo.save_interview(
        session_id="s2",
        user_id=u1.id,
        role="Backend",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=8.5,
        recommendation_status="STRONG HIRE",
        questions_data=[{
            "question": "Q", "answer": "A",
            "technical_score": 8, "communication_score": 8, "problem_solving": 9, "confidence": 8, "relevance_score": 9,
            "summary": "S", "strengths": [], "weaknesses": [], "improvements": []
        }]
    )

    interviews = int_repo.get_all_interviews(u1.id)
    scorecard = AnalyticsService.get_competency_scorecard(interviews)

    assert "Problem Solving" in scorecard
    ps_data = scorecard["Problem Solving"]
    assert ps_data["score"] == 90
    assert ps_data["previous_score"] == 50
    assert ps_data["trend"] == "+40 pts"
    assert ps_data["eval_count"] == 2
    assert "Consistently decomposes complexity" in ps_data["interpretation"]


def test_longitudinal_trends_filtering():
    """Verify time series extraction and date filtering."""
    now = datetime.utcnow()
    i_recent = Interview(
        session_id="r1", user_id=1, timestamp=now - timedelta(days=2),
        role="SWE", difficulty="Mid", overall_score=8.0, recommendation_status="HIRE",
        avg_technical=8.0, avg_communication=8.0, avg_problem_solving=8.0, avg_confidence=8.0, avg_relevance=8.0
    )
    i_old = Interview(
        session_id="o1", user_id=1, timestamp=now - timedelta(days=45),
        role="SWE", difficulty="Mid", overall_score=5.0, recommendation_status="HOLD",
        avg_technical=5.0, avg_communication=5.0, avg_problem_solving=5.0, avg_confidence=5.0, avg_relevance=5.0
    )

    all_data = [i_recent, i_old]

    # 7-day filter should only return recent
    t_7d = AnalyticsService.get_longitudinal_trends(all_data, period_days=7)
    assert len(t_7d) == 1
    assert t_7d[0]["Overall"] == 80.0

    # 90-day filter should return both
    t_90d = AnalyticsService.get_longitudinal_trends(all_data, period_days=90)
    assert len(t_90d) == 2


def test_next_best_practice_recommendations(db_session, test_users):
    """Verify personalized recommendation engine accurately prescribes practice modules."""
    u1, _ = test_users
    int_repo = InterviewRepository(db_session)

    # 1. Zero data -> suggests starting first mock interview
    rec_empty = AnalyticsService.get_next_best_practice_recommendation([])
    assert "Foundational Technical Screening" in rec_empty["focus_title"]

    # 2. Technical interviews exist, but 0 STAR stories -> suggests STAR coach
    int_repo.save_interview(
        session_id="s1", user_id=u1.id, role="SWE", difficulty="Mid", resume_filename=None,
        overall_score=7.0, recommendation_status="HIRE", questions_data=[]
    )
    interviews = int_repo.get_all_interviews(u1.id)
    rec_star = AnalyticsService.get_next_best_practice_recommendation(interviews, star_evals=[])
    assert "Behavioral STAR Calibration" in rec_star["focus_title"]
    assert "6_STAR_Coach.py" in rec_star["target_page"]


def test_next_best_practice_no_interviews_with_one_star_eval(db_session, test_users):
    """Regression: empty interviews with 1 STAR eval must not raise ValueError."""
    u1, _ = test_users
    star_repo = STARRepository(db_session)
    star_repo.save_evaluation(
        user_id=u1.id,
        question="Tell me about a conflict.",
        candidate_answer="I aligned stakeholders around metrics.",
        evaluation_result={
            "overall_score": 7,
            "situation_score": 8,
            "task_score": 7,
            "action_score": 8,
            "result_score": 4,
        },
    )
    stars = star_repo.get_all_for_user(u1.id)

    rec = AnalyticsService.get_next_best_practice_recommendation(interviews=[], star_evals=stars)
    assert rec["focus_title"] == "Technical Screening Baseline"
    assert rec["target_page"] == "1_Mock_Interview.py"
    assert "1 behavioral STAR story" in rec["why"]
    assert "7.0/10" in rec["why"]
    assert any("Result" in item for item in rec["action_items"])


def test_next_best_practice_no_interviews_with_multiple_star_evals_and_job_gaps(
    db_session, test_users
):
    """Regression: empty interviews with multiple STAR evals computes avg & weakest component."""
    u1, _ = test_users
    star_repo = STARRepository(db_session)
    job_repo = JobMatchRepository(db_session)

    star_repo.save_evaluation(
        user_id=u1.id,
        question="Q1",
        candidate_answer="A1",
        evaluation_result={
            "overall_score": 6,
            "situation_score": 8,
            "task_score": 3,
            "action_score": 7,
            "result_score": 6,
        },
    )
    star_repo.save_evaluation(
        user_id=u1.id,
        question="Q2",
        candidate_answer="A2",
        evaluation_result={
            "overall_score": 8,
            "situation_score": 9,
            "task_score": 5,
            "action_score": 9,
            "result_score": 8,
        },
    )
    job_repo.save_analysis(
        user_id=u1.id,
        resume_filename="r.pdf",
        job_title="Backend Engineer",
        match_percentage=72.0,
        analysis_data='{"missing_skills": ["Kubernetes", "Redis"]}',
    )

    stars = star_repo.get_all_for_user(u1.id)
    jobs = job_repo.get_all_for_user(u1.id)

    rec = AnalyticsService.get_next_best_practice_recommendation(
        interviews=[], star_evals=stars, job_matches=jobs
    )
    assert rec["focus_title"] == "Technical Screening Baseline"
    assert rec["target_page"] == "1_Mock_Interview.py"
    assert "2 behavioral STAR stories" in rec["why"]
    assert "7.0/10" in rec["why"]
    assert any("Task" in item for item in rec["action_items"])
    assert any("Kubernetes" in item and "Redis" in item for item in rec["action_items"])


def test_next_best_practice_both_interviews_and_star_evals(db_session, test_users):
    """Normal datasets with both interviews and STAR evals keep competency-based routing."""
    u1, _ = test_users
    int_repo = InterviewRepository(db_session)
    star_repo = STARRepository(db_session)

    int_repo.save_interview(
        session_id="s-both-1",
        user_id=u1.id,
        role="Backend Engineer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=7.2,
        recommendation_status="HIRE",
        questions_data=[
            {
                "question": "Q",
                "answer": "A",
                "technical_score": 8,
                "communication_score": 8,
                "problem_solving": 4,
                "confidence": 8,
                "relevance_score": 8,
                "summary": "S",
                "strengths": [],
                "weaknesses": [],
                "improvements": [],
            }
        ],
    )
    star_repo.save_evaluation(
        user_id=u1.id,
        question="Q",
        candidate_answer="A",
        evaluation_result={
            "overall_score": 8,
            "situation_score": 8,
            "task_score": 8,
            "action_score": 8,
            "result_score": 8,
        },
    )

    rec = AnalyticsService.get_next_best_practice_recommendation(
        interviews=int_repo.get_all_interviews(u1.id),
        star_evals=star_repo.get_all_for_user(u1.id),
    )
    assert rec["focus_title"] == "System Design & Algorithmic Trade-offs"
    assert rec["target_page"] == "1_Mock_Interview.py"
    assert "40/100" in rec["why"]


def test_next_best_practice_incomplete_star_and_malformed_job_match():
    """Incomplete STAR records (None scores) and malformed job match JSON must not crash."""
    incomplete_star = STAREvaluation(
        question="Q",
        candidate_answer="A",
        situation_score=None,
        task_score=None,
        action_score=None,
        result_score=None,
        overall_score=None,
    )

    class _BadJobMatch:
        timestamp = datetime.utcnow()
        analysis_data = "not-valid-json"

    rec = AnalyticsService.get_next_best_practice_recommendation(
        interviews=[],
        star_evals=[incomplete_star],
        job_matches=[_BadJobMatch()],
    )
    assert rec["focus_title"] == "Technical Screening Baseline"
    assert rec["target_page"] == "1_Mock_Interview.py"
    assert "1 behavioral STAR story" in rec["why"]
    assert "/10" not in rec["why"]


def test_next_best_practice_explicit_empty_lists():
    """Passing explicit empty lists for all arguments returns baseline onboarding recommendation."""
    rec = AnalyticsService.get_next_best_practice_recommendation(
        interviews=[], star_evals=[], job_matches=[], resume_analyses=[]
    )
    assert rec["focus_title"] == "Foundational Technical Screening"
    assert rec["target_page"] == "1_Mock_Interview.py"


def test_dashboard_multi_user_isolation(db_session, test_users):
    """Verify complete isolation between User A and User B dashboard analytics."""
    u1, u2 = test_users
    int_repo = InterviewRepository(db_session)

    int_repo.save_interview(
        session_id="u1_s", user_id=u1.id, role="Lead", difficulty="Hard", resume_filename=None,
        overall_score=10.0, recommendation_status="STRONG HIRE", questions_data=[]
    )

    int_repo.save_interview(
        session_id="u2_s", user_id=u2.id, role="Intern", difficulty="Easy", resume_filename=None,
        overall_score=2.0, recommendation_status="NO HIRE", questions_data=[]
    )

    u1_ints = int_repo.get_all_interviews(u1.id)
    u2_ints = int_repo.get_all_interviews(u2.id)

    u1_readiness = AnalyticsService.get_overall_interview_readiness(u1_ints)
    u2_readiness = AnalyticsService.get_overall_interview_readiness(u2_ints)

    assert u1_readiness["score"] == 100
    assert u2_readiness["score"] == 20
    assert u1_readiness["score"] != u2_readiness["score"]


def test_analytics_excludes_v1_4dim_from_relevance_but_includes_null_and_genuine_zero():
    """Exclude only explicit v1_4dim rows from Relevance metrics; keep NULL and genuine v2 zero."""
    now = datetime.utcnow()
    legacy_4dim = Interview(
        session_id="legacy-v1",
        user_id=1,
        timestamp=now - timedelta(days=3),
        role="SWE",
        difficulty="Mid",
        overall_score=7.0,
        recommendation_status="HIRE",
        avg_technical=8.0,
        avg_communication=8.0,
        avg_problem_solving=8.0,
        avg_confidence=8.0,
        avg_relevance=0.0,  # Absent legacy relevance; must be excluded
        scoring_version="v1_4dim",
    )
    unversioned = Interview(
        session_id="unversioned-null",
        user_id=1,
        timestamp=now - timedelta(days=2),
        role="SWE",
        difficulty="Mid",
        overall_score=6.0,
        recommendation_status="HIRE",
        avg_technical=6.0,
        avg_communication=6.0,
        avg_problem_solving=6.0,
        avg_confidence=6.0,
        avg_relevance=8.0,  # NULL version: keep stored value
        scoring_version=None,
    )
    v2_zero = Interview(
        session_id="v2-genuine-zero",
        user_id=1,
        timestamp=now - timedelta(days=1),
        role="SWE",
        difficulty="Mid",
        overall_score=4.8,
        recommendation_status="HOLD",
        avg_technical=6.0,
        avg_communication=6.0,
        avg_problem_solving=6.0,
        avg_confidence=6.0,
        avg_relevance=0.0,  # Genuine v2_5dim zero: MUST be included
        scoring_version="v2_5dim",
    )

    avgs = AnalyticsService.get_competency_averages([legacy_4dim, unversioned, v2_zero])
    # (8.0 + 0.0) / 2 = 4.0 (NOT (0.0 + 8.0 + 0.0) / 3 = 2.7)
    assert avgs["Relevance"] == 4.0

    # Scorecard uses only the 2 non-v1_4dim records for Answer Relevance
    scorecard = AnalyticsService.get_competency_scorecard([legacy_4dim, unversioned, v2_zero])
    assert scorecard["Answer Relevance"]["score"] == 0
    assert scorecard["Answer Relevance"]["previous_score"] == 80
    assert scorecard["Answer Relevance"]["eval_count"] == 2

    # All-legacy dataset omits Answer Relevance from scorecard and sets Relevance=None in trends
    legacy_card = AnalyticsService.get_competency_scorecard([legacy_4dim])
    assert "Answer Relevance" not in legacy_card
    trends = AnalyticsService.get_longitudinal_trends([legacy_4dim, unversioned, v2_zero])
    assert trends[0]["Relevance"] is None
    assert trends[1]["Relevance"] == 80.0
    assert trends[2]["Relevance"] == 0.0


def test_readiness_dynamic_weights_and_round_half_up():
    """Readiness returns accurate dynamic weights matching its formula and uses ROUND_HALF_UP."""
    now = datetime.utcnow()
    i1 = Interview(
        session_id="w1",
        user_id=1,
        timestamp=now,
        role="SWE",
        difficulty="Mid",
        overall_score=6.75,  # 6.75 * 10 = 67.5 -> 68
        recommendation_status="HIRE",
        avg_technical=7.0,
        avg_communication=7.0,
        avg_problem_solving=7.0,
        avg_confidence=6.0,
        avg_relevance=6.75,
        scoring_version="v2_5dim",
    )
    res_only_tech = AnalyticsService.get_overall_interview_readiness([i1])
    assert res_only_tech["score"] == 68
    assert res_only_tech["weights"] == {"technical": 1.0, "star": 0.0, "career": 0.0}

    star = STAREvaluation(
        user_id=1,
        timestamp=now,
        question="Q",
        candidate_answer="A",
        situation_score=8.0,
        task_score=8.0,
        action_score=8.0,
        result_score=8.0,
        overall_score=8,
    )
    res_tech_star = AnalyticsService.get_overall_interview_readiness([i1], star_evals=[star])
    assert res_tech_star["weights"] == {"technical": 0.75, "star": 0.25, "career": 0.0}
