"""Comprehensive tests for Q2 Stage 1: database schema migration & repository foundation."""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.constants import SCORING_VERSION_5DIM, SCORING_VERSION_LEGACY_4DIM
from app.database.migrations import migrate_sqlite_schema
from app.database.models import Base, Interview
from app.repository.interview_repository import InterviewRepository
from app.repository.user_repository import UserRepository
from app.services.scoring_service import compute_overall_score

_Q2_QUESTION_COLS = (
    "question_source",
    "question_category",
    "question_id",
    "competency",
    "difficulty",
    "evaluation_source",
    "evaluation_status",
)


def _create_sqlite_engine_with_fk(db_path: Path):
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    return engine


def _table_info(conn: sqlite3.Connection, table_name: str) -> dict[str, tuple[str, int, object]]:
    """Return {col_name: (type_upper, notnull, default_value)} for ``table_name``."""
    rows = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    return {
        str(row[1]): (str(row[2] or "").upper().replace(" ", ""), int(row[3]), row[4])
        for row in rows
    }


def _create_stage3_pre_q2_db(db_path: Path) -> None:
    """Create a post-Stage-3 (NUMERIC(4,2) + scoring_version) SQLite DB without Q2 columns."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(
            """
            CREATE TABLE users (
                id INTEGER NOT NULL PRIMARY KEY,
                email VARCHAR(100) NOT NULL UNIQUE,
                password_hash VARCHAR(255) NOT NULL,
                created_at DATETIME NOT NULL
            );

            CREATE TABLE interviews (
                id INTEGER NOT NULL PRIMARY KEY,
                session_id VARCHAR(50) NOT NULL UNIQUE,
                user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
                timestamp DATETIME NOT NULL,
                role VARCHAR(100) NOT NULL,
                difficulty VARCHAR(50) NOT NULL,
                resume_filename VARCHAR(255),
                overall_score FLOAT NOT NULL,
                recommendation_status VARCHAR(50) NOT NULL,
                question_count INTEGER NOT NULL,
                avg_technical FLOAT NOT NULL,
                avg_communication FLOAT NOT NULL,
                avg_problem_solving FLOAT NOT NULL,
                avg_confidence FLOAT NOT NULL,
                avg_relevance FLOAT NOT NULL,
                scoring_version VARCHAR(20)
            );
            CREATE INDEX ix_interviews_id ON interviews (id);
            CREATE UNIQUE INDEX ix_interviews_session_id ON interviews (session_id);

            CREATE TABLE question_evaluations (
                id INTEGER NOT NULL PRIMARY KEY,
                interview_id INTEGER NOT NULL REFERENCES interviews (id) ON DELETE CASCADE,
                question_index INTEGER NOT NULL,
                question_text TEXT NOT NULL,
                candidate_answer TEXT NOT NULL,
                technical_score NUMERIC(4, 2) NOT NULL,
                communication_score NUMERIC(4, 2) NOT NULL,
                problem_solving_score NUMERIC(4, 2) NOT NULL,
                confidence_score NUMERIC(4, 2) NOT NULL,
                relevance_score NUMERIC(4, 2) NOT NULL,
                summary TEXT NOT NULL
            );
            CREATE INDEX ix_question_evaluations_id ON question_evaluations (id);

            CREATE TABLE feedback_bullets (
                id INTEGER NOT NULL PRIMARY KEY,
                question_id INTEGER NOT NULL REFERENCES question_evaluations (id) ON DELETE CASCADE,
                bullet_type VARCHAR(20) NOT NULL,
                content TEXT NOT NULL
            );

            CREATE TABLE star_evaluations (
                id INTEGER NOT NULL PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
                timestamp DATETIME NOT NULL,
                question TEXT NOT NULL,
                candidate_answer TEXT NOT NULL,
                situation_score NUMERIC(4, 2) NOT NULL,
                task_score NUMERIC(4, 2) NOT NULL,
                action_score NUMERIC(4, 2) NOT NULL,
                result_score NUMERIC(4, 2) NOT NULL,
                overall_score INTEGER NOT NULL,
                rewritten_star_response TEXT NOT NULL,
                evaluation_data TEXT NOT NULL
            );
            CREATE INDEX ix_star_evaluations_id ON star_evaluations (id);

            INSERT INTO users (id, email, password_hash, created_at)
            VALUES (1, 'stage3@example.com', 'hash_s3', '2026-01-01 10:00:00');

            INSERT INTO interviews (
                id, session_id, user_id, timestamp, role, difficulty, resume_filename,
                overall_score, recommendation_status, question_count,
                avg_technical, avg_communication, avg_problem_solving, avg_confidence,
                avg_relevance, scoring_version
            )
            VALUES (
                20, 'stage3-sess-1', 1, '2026-02-01 12:00:00', 'Backend Developer', 'Intermediate',
                'resume.pdf', 7.5, 'HIRE', 2, 8.0, 7.5, 7.0, 7.0, 8.0, 'v2_5dim'
            );

            INSERT INTO question_evaluations (
                id, interview_id, question_index, question_text, candidate_answer,
                technical_score, communication_score, problem_solving_score,
                confidence_score, relevance_score, summary
            )
            VALUES
                (200, 20, 0, 'Explain indexing', 'B-trees speed up lookups.', 8.0, 7.5, 7.0, 7.0, 8.0, 'Clear.'),
                (201, 20, 1, 'Explain caching', 'Redis holds hot reads.', 8.0, 7.5, 7.0, 7.0, 8.0, 'Good.');

            INSERT INTO feedback_bullets (id, question_id, bullet_type, content)
            VALUES
                (2000, 200, 'strength', 'Accurate B-tree explanation'),
                (2001, 201, 'improvement', 'Cover invalidation strategies');
            """
        )
        conn.commit()
    finally:
        conn.close()


def _create_pre_stage3_legacy_db(db_path: Path) -> None:
    """Create a pre-Stage-3 INTEGER schema with no scoring_version and no Q2 columns."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(
            """
            CREATE TABLE users (
                id INTEGER NOT NULL PRIMARY KEY,
                email VARCHAR(100) NOT NULL UNIQUE,
                password_hash VARCHAR(255) NOT NULL,
                created_at DATETIME NOT NULL
            );

            CREATE TABLE interviews (
                id INTEGER NOT NULL PRIMARY KEY,
                session_id VARCHAR(50) NOT NULL UNIQUE,
                user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
                timestamp DATETIME NOT NULL,
                role VARCHAR(100) NOT NULL,
                difficulty VARCHAR(50) NOT NULL,
                resume_filename VARCHAR(255),
                overall_score FLOAT NOT NULL,
                recommendation_status VARCHAR(50) NOT NULL,
                question_count INTEGER NOT NULL,
                avg_technical FLOAT NOT NULL,
                avg_communication FLOAT NOT NULL,
                avg_problem_solving FLOAT NOT NULL,
                avg_confidence FLOAT NOT NULL,
                avg_relevance FLOAT NOT NULL
            );

            CREATE TABLE question_evaluations (
                id INTEGER NOT NULL PRIMARY KEY,
                interview_id INTEGER NOT NULL REFERENCES interviews (id) ON DELETE CASCADE,
                question_index INTEGER NOT NULL,
                question_text TEXT NOT NULL,
                candidate_answer TEXT NOT NULL,
                technical_score INTEGER NOT NULL,
                communication_score INTEGER NOT NULL,
                problem_solving_score INTEGER NOT NULL,
                confidence_score INTEGER NOT NULL,
                relevance_score INTEGER NOT NULL,
                summary TEXT NOT NULL
            );

            CREATE TABLE feedback_bullets (
                id INTEGER NOT NULL PRIMARY KEY,
                question_id INTEGER NOT NULL REFERENCES question_evaluations (id) ON DELETE CASCADE,
                bullet_type VARCHAR(20) NOT NULL,
                content TEXT NOT NULL
            );

            CREATE TABLE star_evaluations (
                id INTEGER NOT NULL PRIMARY KEY,
                user_id INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
                timestamp DATETIME NOT NULL,
                question TEXT NOT NULL,
                candidate_answer TEXT NOT NULL,
                situation_score INTEGER NOT NULL,
                task_score INTEGER NOT NULL,
                action_score INTEGER NOT NULL,
                result_score INTEGER NOT NULL,
                overall_score INTEGER NOT NULL,
                rewritten_star_response TEXT NOT NULL,
                evaluation_data TEXT NOT NULL
            );

            INSERT INTO users (id, email, password_hash, created_at)
            VALUES (1, 'legacy@example.com', 'hash_l', '2025-01-01 09:00:00');

            INSERT INTO interviews (
                id, session_id, user_id, timestamp, role, difficulty, resume_filename,
                overall_score, recommendation_status, question_count,
                avg_technical, avg_communication, avg_problem_solving, avg_confidence, avg_relevance
            )
            VALUES (
                10, 'legacy-sess-q2', 1, '2025-01-10 10:00:00', 'Software Engineer', 'Intermediate',
                NULL, 7.0, 'HIRE', 1, 7.0, 7.0, 7.0, 7.0, 7.0
            );

            INSERT INTO question_evaluations (
                id, interview_id, question_index, question_text, candidate_answer,
                technical_score, communication_score, problem_solving_score,
                confidence_score, relevance_score, summary
            )
            VALUES (100, 10, 0, 'Legacy Q', 'Legacy A', 7, 7, 7, 7, 7, 'Legacy summary');

            INSERT INTO feedback_bullets (id, question_id, bullet_type, content)
            VALUES (1000, 100, 'strength', 'Clear baseline answer');
            """
        )
        conn.commit()
    finally:
        conn.close()


def _make_q(
    question: str,
    score: float,
    *,
    question_source: str | None = None,
    question_category: str | None = None,
    question_id: str | None = None,
    competency: str | None = None,
    difficulty: str | None = None,
    evaluation_source: str | None = None,
    evaluation_status: str | None = None,
    scores: tuple[float, float, float, float, float] | None = None,
) -> dict:
    tech, comm, prob, conf, rel = scores if scores is not None else (score, score, score, score, score)
    entry: dict = {
        "question": question,
        "answer": f"Answer for {question}",
        "technical_score": tech,
        "communication_score": comm,
        "problem_solving": prob,
        "confidence": conf,
        "relevance_score": rel,
        "summary": f"Summary for {question}",
        "strengths": [],
        "weaknesses": [],
        "improvements": [],
    }
    if question_source is not None:
        entry["question_source"] = question_source
    if question_category is not None:
        entry["question_category"] = question_category
    if question_id is not None:
        entry["question_id"] = question_id
    if competency is not None:
        entry["competency"] = competency
    if difficulty is not None:
        entry["difficulty"] = difficulty
    if evaluation_source is not None:
        entry["evaluation_source"] = evaluation_source
    if evaluation_status is not None:
        entry["evaluation_status"] = evaluation_status
    return entry


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


@pytest.fixture
def users(db_session):
    user_repo = UserRepository(db_session)
    alice = user_repo.create_user("alice_q2@example.com", "hash_alice")
    bob = user_repo.create_user("bob_q2@example.com", "hash_bob")
    return alice, bob


# ── Migration Tests ──────────────────────────────────────────────────────────


def test_fresh_database_has_nullable_q2_columns_and_no_migration_needed(tmp_path: Path):
    db_path = tmp_path / "fresh_q2.db"
    engine = _create_sqlite_engine_with_fk(db_path)
    try:
        Base.metadata.create_all(bind=engine)
        assert migrate_sqlite_schema(engine) is False
    finally:
        engine.dispose()

    conn = sqlite3.connect(str(db_path))
    try:
        i_info = _table_info(conn, "interviews")
        assert "requested_question_count" in i_info
        assert i_info["requested_question_count"][1] == 0  # nullable
        assert i_info["requested_question_count"][2] is None  # no default

        q_info = _table_info(conn, "question_evaluations")
        for col in _Q2_QUESTION_COLS:
            assert col in q_info
            assert q_info[col][1] == 0  # nullable
            assert q_info[col][2] is None  # no default

        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_stage3_to_q2_migration_adds_columns_in_place_without_rebuild(tmp_path: Path):
    db_path = tmp_path / "stage3_to_q2.db"
    _create_stage3_pre_q2_db(db_path)

    engine = _create_sqlite_engine_with_fk(db_path)
    try:
        with (
            patch(
                "app.database.migrations._rebuild_question_evaluations",
                side_effect=AssertionError("Should not rebuild question_evaluations"),
            ),
            patch(
                "app.database.migrations._rebuild_star_evaluations",
                side_effect=AssertionError("Should not rebuild star_evaluations"),
            ),
        ):
            assert migrate_sqlite_schema(engine) is True
        # Repeated execution is a no-op
        assert migrate_sqlite_schema(engine) is False
    finally:
        engine.dispose()

    conn = sqlite3.connect(str(db_path))
    try:
        # Existing interview row preserved verbatim; new column is NULL
        interview_row = conn.execute(
            "SELECT id, question_count, requested_question_count, scoring_version FROM interviews"
        ).fetchone()
        assert interview_row == (20, 2, None, "v2_5dim")

        # Existing question rows preserved verbatim; all 7 Q2 columns stay NULL
        q_rows = conn.execute(
            f"SELECT id, technical_score, {', '.join(_Q2_QUESTION_COLS)} "
            "FROM question_evaluations ORDER BY id"
        ).fetchall()
        assert q_rows == [
            (200, 8, None, None, None, None, None, None, None),
            (201, 8, None, None, None, None, None, None, None),
        ]

        # Bullets and FK integrity preserved
        bullets = conn.execute("SELECT id, question_id FROM feedback_bullets ORDER BY id").fetchall()
        assert bullets == [(2000, 200), (2001, 201)]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_pre_stage3_legacy_db_upgrades_scores_and_adds_null_q2_columns(tmp_path: Path):
    db_path = tmp_path / "legacy_to_q2.db"
    _create_pre_stage3_legacy_db(db_path)

    engine = _create_sqlite_engine_with_fk(db_path)
    try:
        assert migrate_sqlite_schema(engine) is True
        assert migrate_sqlite_schema(engine) is False
        assert migrate_sqlite_schema(engine) is False
    finally:
        engine.dispose()

    conn = sqlite3.connect(str(db_path))
    try:
        i_row = conn.execute(
            "SELECT id, question_count, requested_question_count, scoring_version FROM interviews"
        ).fetchone()
        assert i_row == (10, 1, None, None)

        q_info = _table_info(conn, "question_evaluations")
        assert q_info["technical_score"][0] == "NUMERIC(4,2)"
        for col in _Q2_QUESTION_COLS:
            assert col in q_info

        q_row = conn.execute(
            f"SELECT id, technical_score, summary, {', '.join(_Q2_QUESTION_COLS)} "
            "FROM question_evaluations"
        ).fetchone()
        assert q_row == (100, 7, "Legacy summary", None, None, None, None, None, None, None)
        assert conn.execute("SELECT COUNT(*) FROM feedback_bullets").fetchone()[0] == 1
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_q2_migration_preserves_partial_q2_columns_during_rebuild(tmp_path: Path):
    """If a pre-Stage-3 DB already has one Q2 column, rebuilding keeps its existing values."""
    db_path = tmp_path / "partial_q2.db"
    _create_pre_stage3_legacy_db(db_path)

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute('ALTER TABLE question_evaluations ADD COLUMN "competency" VARCHAR(40)')
        conn.execute("UPDATE question_evaluations SET competency = 'system_design' WHERE id = 100")
        conn.commit()
    finally:
        conn.close()

    engine = _create_sqlite_engine_with_fk(db_path)
    try:
        assert migrate_sqlite_schema(engine) is True
        assert migrate_sqlite_schema(engine) is False
    finally:
        engine.dispose()

    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT id, competency, question_source, evaluation_source FROM question_evaluations"
        ).fetchone()
        assert row == (100, "system_design", None, None)
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


# ── Repository Save / Reload Tests ───────────────────────────────────────────


def test_save_and_reload_full_q2_metadata(db_session, users):
    alice, _bob = users
    repo = InterviewRepository(db_session)

    saved = repo.save_interview(
        session_id="q2-meta-1",
        user_id=alice.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename="alice.pdf",
        overall_score=7.5,
        recommendation_status="HIRE",
        requested_question_count=10,
        questions_data=[
            _make_q(
                "Explain Redis eviction policies.",
                8.0,
                question_source="gemini",
                question_category="document_grounded",
                question_id="be-sys-int-01",
                competency="system_design",
                difficulty="Advanced",
                evaluation_source="gemini",
                evaluation_status="completed",
            ),
            _make_q(
                "How do you prevent SQL injection?",
                7.0,
                question_source="curated_bank",
                question_category="general_role_based",
                question_id="be-sec-int-01",
                competency="security",
                difficulty="Intermediate",
                evaluation_source="gemini",
                evaluation_status="completed",
            ),
        ],
    )

    reloaded = repo.get_interview_by_id(saved.id, user_id=alice.id)
    assert reloaded is not None
    # Actual count remains len(questions_data); requested count stored separately
    assert reloaded.question_count == 2
    assert reloaded.requested_question_count == 10

    q_by_idx = {q.question_index: q for q in reloaded.questions}
    assert q_by_idx[0].question_source == "gemini"
    assert q_by_idx[0].question_category == "document_grounded"
    assert q_by_idx[0].question_id == "be-sys-int-01"
    assert q_by_idx[0].competency == "system_design"
    assert q_by_idx[0].difficulty == "Advanced"
    assert q_by_idx[0].evaluation_source == "gemini"
    assert q_by_idx[0].evaluation_status == "completed"

    assert q_by_idx[1].question_source == "curated_bank"
    assert q_by_idx[1].question_category == "general_role_based"
    assert q_by_idx[1].question_id == "be-sec-int-01"
    assert q_by_idx[1].competency == "security"
    assert q_by_idx[1].difficulty == "Intermediate"
    assert q_by_idx[1].evaluation_source == "gemini"
    assert q_by_idx[1].evaluation_status == "completed"


def test_save_without_optional_metadata_leaves_all_fields_null(db_session, users):
    """Legacy callers omitting Q2 metadata must never be misclassified as genuine Gemini."""
    alice, _bob = users
    repo = InterviewRepository(db_session)

    saved = repo.save_interview(
        session_id="q2-legacy-caller",
        user_id=alice.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=8.0,
        recommendation_status="STRONG HIRE",
        questions_data=[_make_q("Legacy question?", 8.0)],
    )

    reloaded = repo.get_interview_by_id(saved.id, user_id=alice.id)
    assert reloaded is not None
    assert reloaded.question_count == 1
    assert reloaded.requested_question_count is None
    q0 = reloaded.questions[0]
    for col in _Q2_QUESTION_COLS:
        assert getattr(q0, col) is None


@pytest.mark.parametrize("bad_count", [0, -5, True, False, "10"])
def test_save_interview_rejects_invalid_requested_question_count(db_session, users, bad_count):
    alice, _bob = users
    repo = InterviewRepository(db_session)
    with pytest.raises(ValueError, match="requested_question_count"):
        repo.save_interview(
            session_id=f"bad-count-{bad_count!r}",
            user_id=alice.id,
            role="Backend Developer",
            difficulty="Intermediate",
            resume_filename=None,
            overall_score=7.0,
            recommendation_status="HIRE",
            questions_data=[],
            requested_question_count=bad_count,
        )


# ── Recent Question ID Retrieval & Isolation ─────────────────────────────────


def test_get_recent_question_ids_scopes_user_role_and_orders_deterministically(db_session, users):
    alice, bob = users
    repo = InterviewRepository(db_session)
    base_time = datetime(2026, 3, 1, 10, 0, 0)

    older = repo.save_interview(
        session_id="ids-alice-old",
        user_id=alice.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=7.0,
        recommendation_status="HIRE",
        questions_data=[
            _make_q("Old Q1", 7.0, question_id="be-old-1"),
            _make_q("Old Q2 no id", 7.0, question_id=None),
            _make_q("Old Q3 blank id", 7.0, question_id="   "),
            _make_q("Old Q4", 7.0, question_id="be-old-4"),
        ],
    )
    newer = repo.save_interview(
        session_id="ids-alice-new",
        user_id=alice.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=8.0,
        recommendation_status="STRONG HIRE",
        questions_data=[
            _make_q("New Q1", 8.0, question_id="be-new-1"),
            _make_q("New Q2", 8.0, question_id="be-new-2"),
        ],
    )
    other_role = repo.save_interview(
        session_id="ids-alice-fe",
        user_id=alice.id,
        role="Frontend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=8.0,
        recommendation_status="STRONG HIRE",
        questions_data=[_make_q("FE Q1", 8.0, question_id="fe-1")],
    )
    bob_be = repo.save_interview(
        session_id="ids-bob-be",
        user_id=bob.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=9.0,
        recommendation_status="STRONG HIRE",
        questions_data=[_make_q("Bob Q1", 9.0, question_id="bob-be-1")],
    )

    older.timestamp = base_time
    newer.timestamp = base_time + timedelta(days=1)
    other_role.timestamp = base_time + timedelta(days=2)
    bob_be.timestamp = base_time + timedelta(days=3)
    db_session.commit()

    # Newest interview first, question_index ASC within each interview; NULL/blank excluded
    assert repo.get_recent_question_ids(alice.id, "Backend Developer", limit=10) == [
        "be-new-1",
        "be-new-2",
        "be-old-1",
        "be-old-4",
    ]
    assert repo.get_recent_question_ids(alice.id, "Backend Developer", limit=3) == [
        "be-new-1",
        "be-new-2",
        "be-old-1",
    ]
    assert repo.get_recent_question_ids(alice.id, "Backend Developer", limit=0) == []
    assert repo.get_recent_question_ids(alice.id, "Frontend Developer", limit=10) == ["fe-1"]
    assert repo.get_recent_question_ids(bob.id, "Backend Developer", limit=10) == ["bob-be-1"]


# ── Genuine Competency Score Retrieval & Isolation ───────────────────────────


def test_get_recent_competency_scores_filters_genuine_gemini_only(db_session, users):
    alice, bob = users
    repo = InterviewRepository(db_session)
    base_time = datetime(2026, 4, 1, 9, 0, 0)

    # Valid genuine Gemini evaluation with distinct 5-dim scores to verify canonical rounding
    expected_canonical = float(
        compute_overall_score(
            [
                {
                    "technical_score": 8.25,
                    "communication_score": 7.50,
                    "problem_solving": 8.00,
                    "confidence": 6.75,
                    "relevance_score": 9.00,
                }
            ]
        )
    )
    valid_1 = repo.save_interview(
        session_id="comp-valid-1",
        user_id=alice.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=expected_canonical,
        recommendation_status="HIRE",
        questions_data=[
            _make_q(
                "Sys Q1",
                0.0,
                competency="system_design",
                evaluation_source="gemini",
                evaluation_status="completed",
                scores=(8.25, 7.50, 8.00, 6.75, 9.00),
            ),
            # Different competency must be ignored
            _make_q(
                "Sec Q1",
                2.0,
                competency="security",
                evaluation_source="gemini",
                evaluation_status="completed",
            ),
        ],
    )
    # Non-genuine rows that must ALL be excluded
    invalid_sources = repo.save_interview(
        session_id="comp-invalid-sources",
        user_id=alice.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=4.0,
        recommendation_status="HOLD",
        questions_data=[
            _make_q(
                "Heuristic Q",
                1.0,
                competency="system_design",
                evaluation_source="fallback_heuristic",
                evaluation_status="completed",
            ),
            _make_q(
                "Unavailable Q",
                1.5,
                competency="system_design",
                evaluation_source="unavailable",
                evaluation_status="unavailable",
            ),
            _make_q(
                "Incomplete Gemini Q",
                2.5,
                competency="system_design",
                evaluation_source="gemini",
                evaluation_status="unavailable",
            ),
            _make_q(
                "NULL source Q",
                3.0,
                competency="system_design",
                evaluation_source=None,
                evaluation_status="completed",
            ),
            _make_q(
                "NULL status Q",
                3.5,
                competency="system_design",
                evaluation_source="gemini",
                evaluation_status=None,
            ),
            _make_q(
                "NULL competency Q",
                4.0,
                competency=None,
                evaluation_source="gemini",
                evaluation_status="completed",
            ),
        ],
    )
    # Legacy v1_4dim row must be excluded even if tagged gemini/completed
    legacy_v1 = repo.save_interview(
        session_id="comp-legacy-v1",
        user_id=alice.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=2.0,
        recommendation_status="NO HIRE",
        scoring_version=SCORING_VERSION_LEGACY_4DIM,
        questions_data=[
            {
                "question": "Legacy 4dim sys Q",
                "answer": "A",
                "technical_score": 2.0,
                "communication_score": 2.0,
                "problem_solving": 2.0,
                "confidence": 2.0,
                "summary": "Legacy",
                "competency": "system_design",
                "evaluation_source": "gemini",
                "evaluation_status": "completed",
            }
        ],
    )
    # Another role for Alice and another user (Bob) must never leak
    alice_other_role = repo.save_interview(
        session_id="comp-alice-fe",
        user_id=alice.id,
        role="Frontend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=1.0,
        recommendation_status="NO HIRE",
        questions_data=[
            _make_q(
                "FE Sys Q",
                1.0,
                competency="system_design",
                evaluation_source="gemini",
                evaluation_status="completed",
            )
        ],
    )
    bob_be = repo.save_interview(
        session_id="comp-bob-be",
        user_id=bob.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=9.9,
        recommendation_status="STRONG HIRE",
        questions_data=[
            _make_q(
                "Bob Sys Q",
                9.9,
                competency="system_design",
                evaluation_source="gemini",
                evaluation_status="completed",
            )
        ],
    )

    valid_1.timestamp = base_time
    invalid_sources.timestamp = base_time + timedelta(hours=1)
    legacy_v1.timestamp = base_time + timedelta(hours=2)
    alice_other_role.timestamp = base_time + timedelta(hours=3)
    bob_be.timestamp = base_time + timedelta(hours=4)
    db_session.commit()

    assert repo.get_recent_competency_scores(alice.id, "Backend Developer", "system_design", limit=3) == [
        expected_canonical
    ]
    assert repo.get_recent_competency_scores(bob.id, "Backend Developer", "system_design", limit=3) == [9.9]
    assert repo.get_recent_competency_scores(alice.id, "Frontend Developer", "system_design", limit=3) == [1.0]
    assert repo.get_recent_competency_scores(alice.id, "Backend Developer", "debugging_ops", limit=3) == []
    assert repo.get_recent_competency_scores(alice.id, "Backend Developer", "   ", limit=3) == []
    assert repo.get_recent_competency_scores(alice.id, "Backend Developer", "system_design", limit=0) == []


def test_get_recent_competency_scores_rolling_limit_and_deterministic_ordering(db_session, users):
    """Orders newest first by (timestamp DESC, interview.id DESC, question_index DESC) and respects limit."""
    alice, _bob = users
    repo = InterviewRepository(db_session)
    same_ts = datetime(2026, 5, 1, 12, 0, 0)
    older_ts = same_ts - timedelta(days=2)

    oldest = repo.save_interview(
        session_id="ord-oldest",
        user_id=alice.id,
        role="Backend Developer",
        difficulty="Beginner",
        resume_filename=None,
        overall_score=3.0,
        recommendation_status="NO HIRE",
        scoring_version=SCORING_VERSION_5DIM,
        questions_data=[
            _make_q("Q oldest", 3.0, competency="fundamentals", evaluation_source="gemini", evaluation_status="completed"),
        ],
    )
    tie_lower_id = repo.save_interview(
        session_id="ord-tie-low",
        user_id=alice.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=5.0,
        recommendation_status="HOLD",
        questions_data=[
            _make_q("Q low idx0", 5.0, competency="fundamentals", evaluation_source="gemini", evaluation_status="completed"),
            _make_q("Q low idx1", 6.0, competency="fundamentals", evaluation_source="gemini", evaluation_status="completed"),
        ],
    )
    tie_higher_id = repo.save_interview(
        session_id="ord-tie-high",
        user_id=alice.id,
        role="Backend Developer",
        difficulty="Intermediate",
        resume_filename=None,
        overall_score=8.0,
        recommendation_status="STRONG HIRE",
        questions_data=[
            _make_q("Q high idx0", 7.0, competency="fundamentals", evaluation_source="gemini", evaluation_status="completed"),
            _make_q("Q high idx1", 9.0, competency="fundamentals", evaluation_source="gemini", evaluation_status="completed"),
        ],
    )

    oldest.timestamp = older_ts
    tie_lower_id.timestamp = same_ts
    tie_higher_id.timestamp = same_ts
    db_session.commit()
    assert tie_higher_id.id > tie_lower_id.id

    # Rolling window of 3 newest: high idx1 (9.0), high idx0 (7.0), low idx1 (6.0)
    assert repo.get_recent_competency_scores(alice.id, "Backend Developer", "fundamentals", limit=3) == [
        9.0,
        7.0,
        6.0,
    ]
    # Limit 5 returns all in exact deterministic order
    assert repo.get_recent_competency_scores(alice.id, "Backend Developer", "fundamentals", limit=5) == [
        9.0,
        7.0,
        6.0,
        5.0,
        3.0,
    ]
    # Confirm Interview ORM row count matches saved count
    stored = db_session.query(Interview).filter_by(session_id="ord-tie-high").one()
    assert stored.question_count == 2
