"""Tests for Stage Q1: curated role-aware question bank, cross-session history, and provenance."""

import json
import os
import random
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.constants import DIFFICULTY_LEVELS, INTERVIEW_ROLES
from app.data.question_bank import (
    COMPETENCIES,
    QUESTION_BANK,
    QUESTION_BANK_BY_ID,
    normalize_question_text,
    resolve_difficulty,
    resolve_role,
    select_questions_from_bank,
)
from app.database.models import Base
from app.repository.interview_repository import InterviewRepository
from app.repository.user_repository import UserRepository
from app.services.llm_service import (
    QUESTION_SOURCE_CURATED_BANK,
    QUESTION_SOURCE_GEMINI,
    generate_interview_questions,
    generate_interview_questions_with_metadata,
    generate_interview_questions_with_provenance,
    generate_with_gemini,
    get_mock_questions,
)
from app.services.schemas import QuestionList

REPO_ROOT = Path(__file__).resolve().parent.parent


# ── 1. Question Bank Structure & Coverage ─────────────────────────────────────

def test_question_bank_integrity_and_unique_ids():
    """All bank entries must have unique IDs, canonical labels, and non-blank text/rationales."""
    assert len(QUESTION_BANK) == len(QUESTION_BANK_BY_ID)
    assert len(QUESTION_BANK) >= 5 * len(INTERVIEW_ROLES)

    for q in QUESTION_BANK:
        assert q.id.strip() == q.id and q.id
        assert q.role in INTERVIEW_ROLES
        assert q.difficulty in DIFFICULTY_LEVELS
        assert q.competency in COMPETENCIES
        assert q.text.strip() and len(q.text.strip()) > 20
        assert q.rationale.strip() and len(q.rationale.strip()) > 15


def test_every_role_covers_all_difficulties_and_competencies_without_duplicates():
    """Every INTERVIEW_ROLES entry must cover all 3 difficulties and all 6 competencies uniquely."""
    for role in INTERVIEW_ROLES:
        role_items = [q for q in QUESTION_BANK if q.role == role]
        assert len(role_items) >= 18
        assert {q.difficulty for q in role_items} == set(DIFFICULTY_LEVELS)
        assert {q.competency for q in role_items} == set(COMPETENCIES)

        normalized = [normalize_question_text(q.text) for q in role_items]
        assert len(normalized) == len(set(normalized)), f"Duplicate normalized text in role {role}"


def test_role_and_difficulty_resolution():
    """Aliases and unexpected inputs map cleanly onto canonical roles and difficulties."""
    assert resolve_role("Backend Developer") == "Backend Developer"
    assert resolve_role("Backend Engineer") == "Backend Developer"
    assert resolve_role("Frontend Architect") == "Frontend Developer"
    assert resolve_role("Data Scientist") == "Data Analyst"
    assert resolve_role("Senior ML Engineer") == "AI/ML Engineer"
    assert resolve_role("Staff Engineer") == "Software Engineer"
    assert resolve_role("", skills=["React", "JavaScript"]) == "Frontend Developer"
    assert resolve_difficulty("advanced") == "Advanced"
    assert resolve_difficulty("unknown") == "Intermediate"


# ── 2. Selection Guarantees, Balance, Variation & Deduplication ───────────────

@pytest.mark.parametrize("role", INTERVIEW_ROLES)
@pytest.mark.parametrize("difficulty", DIFFICULTY_LEVELS)
def test_selects_five_unique_competency_balanced_questions(role, difficulty):
    """Every role/difficulty selection returns 5 unique questions across 5 distinct competencies."""
    selected = select_questions_from_bank(
        role=role,
        difficulty=difficulty,
        count=5,
        rng=random.Random(42),
    )
    assert len(selected) == 5
    assert all(q.role == role for q in selected)
    assert len({q.id for q in selected}) == 5
    assert len({normalize_question_text(q.text) for q in selected}) == 5
    assert len({q.competency for q in selected}) == 5


def test_selection_varies_across_sessions_and_excludes_recent_questions():
    """Repeated selections vary and exclude recently asked questions by text and ID."""
    first = select_questions_from_bank(
        role="Backend Developer",
        difficulty="Intermediate",
        count=5,
        rng=random.Random(1),
    )
    first_texts_noisy = [f"  {q.text.upper()}?!  " for q in first]

    second = select_questions_from_bank(
        role="Backend Developer",
        difficulty="Intermediate",
        count=5,
        exclude_questions=first_texts_noisy,
        rng=random.Random(2),
    )
    assert len(second) == 5
    assert {q.id for q in second}.isdisjoint({q.id for q in first})

    # ID-based exclusion also prevents repeats
    third = select_questions_from_bank(
        role="Backend Developer",
        difficulty="Intermediate",
        count=5,
        exclude_question_ids=[q.id for q in first + second],
        rng=random.Random(3),
    )
    assert len(third) == 5
    assert {q.id for q in third}.isdisjoint({q.id for q in first + second})

    # Different seeds on same input produce variation in selection/order
    outcomes = {
        tuple(
            q.id
            for q in select_questions_from_bank(
                role="Software Engineer",
                difficulty="Intermediate",
                count=5,
                rng=random.Random(seed),
            )
        )
        for seed in range(10)
    }
    assert len(outcomes) > 1


def test_relaxing_oldest_exclusions_preserves_five_unique_questions_and_newest_exclusion():
    """When exclusions leave <5 items, oldest exclusions drop first while newest remain excluded."""
    role_items = [q for q in QUESTION_BANK if q.role == "Data Analyst"]
    assert len(role_items) == 18

    # Exclude ALL 18 items, newest first. The newest 10 should remain excluded after relaxation.
    newest_first_texts = [q.text for q in role_items]
    selected = select_questions_from_bank(
        role="Data Analyst",
        difficulty="Intermediate",
        count=5,
        exclude_questions=newest_first_texts,
        rng=random.Random(7),
    )
    assert len(selected) == 5
    assert len({q.id for q in selected}) == 5
    newest_ids = {q.id for q in role_items[:13]}
    assert {q.id for q in selected}.isdisjoint(newest_ids)
    # All 5 must come from the 5 oldest relaxed items
    assert {q.id for q in selected} == {q.id for q in role_items[13:]}


def test_relaxing_exclusions_when_over_excluded_by_ids_returns_five():
    """Over-excluding via IDs still safely returns 5 unique questions."""
    role_items = [q for q in QUESTION_BANK if q.role == "Frontend Developer"]
    selected = select_questions_from_bank(
        role="Frontend Developer",
        difficulty="Beginner",
        count=5,
        exclude_question_ids=[q.id for q in role_items],
        rng=random.Random(11),
    )
    assert len(selected) == 5
    assert len({q.id for q in selected}) == 5


# ── 3. Repository Cross-Session History Isolation ─────────────────────────────

@pytest.fixture
def isolated_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


def _seed_interview(repo, user_id, session_id, role, questions, timestamp):
    interview = repo.save_interview(
        session_id=session_id,
        user_id=user_id,
        role=role,
        difficulty="Intermediate",
        resume_filename="resume.pdf",
        overall_score=8.0,
        recommendation_status="STRONG HIRE",
        questions_data=[
            {
                "question": q_text,
                "answer": "Sample answer.",
                "technical_score": 8.0,
                "communication_score": 8.0,
                "problem_solving": 8.0,
                "confidence": 8.0,
                "relevance_score": 8.0,
                "summary": "Good.",
                "strengths": ["Clear"],
                "weaknesses": [],
                "improvements": [],
            }
            for q_text in questions
        ],
    )
    interview.timestamp = timestamp
    repo.db.commit()
    return interview


def test_recent_question_texts_isolated_by_user_and_role_and_ordered(isolated_session):
    """Question history is strictly filtered by (user_id, role), newest-first, safe when empty."""
    user_repo = UserRepository(isolated_session)
    interview_repo = InterviewRepository(isolated_session)

    user_a = user_repo.create_user("alice@example.com", "hash_a")
    user_b = user_repo.create_user("bob@example.com", "hash_b")

    # Empty history works safely
    assert interview_repo.get_recent_question_texts(user_a.id, "Backend Developer") == []
    assert interview_repo.get_recent_question_texts(user_a.id, "Backend Developer", limit=0) == []

    be_pool = [q.text for q in QUESTION_BANK if q.role == "Backend Developer"]
    fe_pool = [q.text for q in QUESTION_BANK if q.role == "Frontend Developer"]
    base_time = datetime(2026, 1, 1, 12, 0, 0)

    # User A Backend: older session + newer session
    _seed_interview(interview_repo, user_a.id, "a-be-old", "Backend Developer", be_pool[:5], base_time)
    _seed_interview(
        interview_repo,
        user_a.id,
        "a-be-new",
        "Backend Developer",
        be_pool[5:10],
        base_time + timedelta(hours=2),
    )
    # User A Frontend
    _seed_interview(
        interview_repo,
        user_a.id,
        "a-fe-1",
        "Frontend Developer",
        fe_pool[:5],
        base_time + timedelta(hours=3),
    )
    # User B Backend
    _seed_interview(
        interview_repo,
        user_b.id,
        "b-be-1",
        "Backend Developer",
        be_pool[10:15],
        base_time + timedelta(hours=4),
    )

    # Deterministic newest-first ordering for User A + Backend Developer
    a_be_history = interview_repo.get_recent_question_texts(user_a.id, "Backend Developer", limit=30)
    assert a_be_history == be_pool[5:10] + be_pool[:5]

    # Limit is enforced
    assert interview_repo.get_recent_question_texts(user_a.id, "Backend Developer", limit=3) == be_pool[5:8]

    # User A's Backend history does not exclude User A's Frontend selection
    a_fe_history = interview_repo.get_recent_question_texts(user_a.id, "Frontend Developer", limit=30)
    assert a_fe_history == fe_pool[:5]
    a_be_next = select_questions_from_bank(
        role="Backend Developer",
        difficulty="Intermediate",
        exclude_questions=a_be_history,
        rng=random.Random(5),
    )
    assert {q.text for q in a_be_next}.isdisjoint(set(a_be_history))
    assert len(a_be_next) == 5

    # User B's Backend history is completely isolated from User A
    b_be_history = interview_repo.get_recent_question_texts(user_b.id, "Backend Developer", limit=30)
    assert b_be_history == be_pool[10:15]
    b_be_next = select_questions_from_bank(
        role="Backend Developer",
        difficulty="Intermediate",
        exclude_questions=b_be_history,
        rng=random.Random(5),
    )
    assert {q.text for q in b_be_next}.isdisjoint(set(b_be_history))
    # User B can still receive questions that only User A saw
    assert any(q.text in set(a_be_history) for q in b_be_next)


# ── 4. Gemini Integration, Provenance & Backward Compatibility ────────────────

def test_question_provenance_curated_bank_on_offline_and_api_failure():
    """Offline mode and Gemini failures fall back to curated bank with explicit provenance."""
    with patch("app.services.llm_service.is_live_client_ready", return_value=False):
        q_list, source = generate_interview_questions_with_provenance(
            role="Backend Developer",
            skills=["Python"],
            difficulty="Intermediate",
            rng=random.Random(9),
        )
    assert isinstance(q_list, QuestionList)
    assert len(q_list.questions) == 5
    assert source == QUESTION_SOURCE_CURATED_BANK

    with (
        patch("app.services.llm_service.is_live_client_ready", return_value=True),
        patch("app.services.llm_service.client") as mock_client,
    ):
        mock_client.models.generate_content.side_effect = RuntimeError("404 NOT_FOUND")
        q_list_err, source_err = generate_interview_questions_with_provenance(
            role="AI/ML Engineer",
            skills=["Python"],
            difficulty="Advanced",
            rng=random.Random(10),
        )
    assert len(q_list_err.questions) == 5
    assert source_err == QUESTION_SOURCE_CURATED_BANK


def test_question_provenance_gemini_on_valid_response():
    """Valid Gemini QuestionList response returns QUESTION_SOURCE_GEMINI."""
    valid_json = (
        '{"questions": ["Q1?", "Q2?", "Q3?", "Q4?", "Q5?"], '
        '"rationales": ["R1", "R2", "R3", "R4", "R5"]}'
    )
    mock_resp = MagicMock()
    mock_resp.text = valid_json
    with (
        patch("app.services.llm_service.is_live_client_ready", return_value=True),
        patch("app.services.llm_service.client") as mock_client,
    ):
        mock_client.models.generate_content.return_value = mock_resp
        q_list, source = generate_interview_questions_with_provenance(
            role="Software Engineer",
            skills=["Python"],
            difficulty="Beginner",
        )
    assert source == QUESTION_SOURCE_GEMINI
    assert q_list.questions == ["Q1?", "Q2?", "Q3?", "Q4?", "Q5?"]


def test_backward_compatible_question_wrappers():
    """Existing question-generation helpers keep their original return types and behavior."""
    mock_q = get_mock_questions("Backend Developer", ["Python"], "Intermediate")
    assert isinstance(mock_q, QuestionList) and len(mock_q.questions) == 5

    meta_q = generate_interview_questions_with_metadata("Frontend Developer", ["React"], "Beginner")
    assert isinstance(meta_q, QuestionList) and len(meta_q.questions) == 5

    with_gem = generate_with_gemini("Data Analyst", ["SQL"], "Advanced")
    assert isinstance(with_gem, list) and len(with_gem) == 5

    # Uninformative doc in default project_grounded mode must not fall through to curated bank.
    compat_sparse = generate_interview_questions("Resume text", "Software Engineer", ["Git"], "Intermediate")
    assert compat_sparse == []

    # General role-based wrapper still returns 5 curated-bank questions offline.
    compat_role = generate_interview_questions(
        "",
        "Software Engineer",
        ["Git"],
        "Intermediate",
        interview_mode="general_role_based",
    )
    assert isinstance(compat_role, list) and len(compat_role) == 5


# ── 5. UI Provenance Transparency ─────────────────────────────────────────────

_UI_PROVENANCE_SCRIPT = r"""
import json
from streamlit.testing.v1 import AppTest
from app.database.connection import SessionLocal, engine, get_db
from app.repository.interview_repository import InterviewRepository
from app.repository.user_repository import UserRepository
from app.services.auth_service import AuthService

source = __import__("sys").argv[1]
try:
    InterviewRepository.create_tables()
    with get_db() as db:
        user = UserRepository(db).create_user("qprov@example.com", AuthService.hash_password("QProvPass123!"))
        user_id = user.id

    at = AppTest.from_file("app/pages/1_Mock_Interview.py", default_timeout=25)
    at.session_state["logged_in"] = True
    at.session_state["user_id"] = user_id
    at.session_state["user_email"] = "qprov@example.com"
    at.session_state["questions"] = ["Q1?", "Q2?", "Q3?", "Q4?", "Q5?"]
    at.session_state["question_rationales"] = ["R1", "R2", "R3", "R4", "R5"]
    at.session_state["question_source"] = source
    at.session_state["target_role"] = "Backend Developer"
    at.session_state["target_difficulty"] = "Intermediate"
    at.session_state["current_question_idx"] = 0
    at.run()

    print("QPROV:" + json.dumps({
        "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
        "captions": [c.value for c in at.caption],
    }))
finally:
    SessionLocal.remove()
    engine.dispose()
"""


def _run_qprov(tmp_path: Path, source: str) -> dict:
    db_file = tmp_path / f"qprov_{source}.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["USE_MOCK_DATA"] = "true"
    env["GEMINI_API_KEY"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", _UI_PROVENANCE_SCRIPT, source],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("QPROV:"))
    return json.loads(line.removeprefix("QPROV:"))


def test_ui_displays_honest_question_source_provenance(tmp_path: Path):
    """Curated bank fallback must never be labeled as Gemini-generated in the UI."""
    bank_res = _run_qprov(tmp_path, QUESTION_SOURCE_CURATED_BANK)
    assert bank_res["exceptions"] == []
    assert any("Curated Question Bank" in c for c in bank_res["captions"])
    assert not any("Questions generated by Gemini AI" in c for c in bank_res["captions"])

    gemini_res = _run_qprov(tmp_path, QUESTION_SOURCE_GEMINI)
    assert gemini_res["exceptions"] == []
    assert any("Questions generated by Gemini AI" in c for c in gemini_res["captions"])
    assert not any("Curated Question Bank" in c for c in gemini_res["captions"])
