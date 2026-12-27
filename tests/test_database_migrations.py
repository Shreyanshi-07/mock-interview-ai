"""Migration and rollback regression tests for Stage 3 SQLite schema precision."""

import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.database.migrations import migrate_sqlite_schema
from app.database.models import Base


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


def _create_legacy_db(db_path: Path) -> None:
    """Create a pre-Stage-3 SQLite schema with INTEGER score columns and no scoring_version."""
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
            CREATE INDEX ix_interviews_id ON interviews (id);
            CREATE UNIQUE INDEX ix_interviews_session_id ON interviews (session_id);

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
                situation_score INTEGER NOT NULL,
                task_score INTEGER NOT NULL,
                action_score INTEGER NOT NULL,
                result_score INTEGER NOT NULL,
                overall_score INTEGER NOT NULL,
                rewritten_star_response TEXT NOT NULL,
                evaluation_data TEXT NOT NULL
            );
            CREATE INDEX ix_star_evaluations_id ON star_evaluations (id);

            INSERT INTO users (id, email, password_hash, created_at)
            VALUES (1, 'legacy@example.com', 'hash_legacy', '2025-01-01 10:00:00');

            INSERT INTO interviews (
                id, session_id, user_id, timestamp, role, difficulty, resume_filename,
                overall_score, recommendation_status, question_count,
                avg_technical, avg_communication, avg_problem_solving, avg_confidence, avg_relevance
            )
            VALUES (
                10, 'legacy-sess-1', 1, '2025-02-03 12:34:56', 'Backend Engineer', 'Senior',
                'legacy_resume.pdf', 7.3, 'HIRE', 2, 8.0, 7.0, 7.0, 7.0, 0.0
            );

            INSERT INTO question_evaluations (
                id, interview_id, question_index, question_text, candidate_answer,
                technical_score, communication_score, problem_solving_score,
                confidence_score, relevance_score, summary
            )
            VALUES
                (100, 10, 0, 'Q1', 'A1', 8, 7, 7, 7, 0, 'Legacy Q1 summary'),
                (101, 10, 1, 'Q2', 'A2', 8, 7, 7, 7, 0, 'Legacy Q2 summary');

            INSERT INTO feedback_bullets (id, question_id, bullet_type, content)
            VALUES
                (1000, 100, 'strength', 'Solid systems knowledge'),
                (1001, 100, 'weakness', 'Missed indexing tradeoffs'),
                (1002, 101, 'improvement', 'Quantify latency numbers');

            INSERT INTO star_evaluations (
                id, user_id, timestamp, question, candidate_answer,
                situation_score, task_score, action_score, result_score,
                overall_score, rewritten_star_response, evaluation_data
            )
            VALUES (
                200, 1, '2025-02-04 09:15:00', 'Legacy behavioral Q', 'Legacy answer',
                8, 7, 9, 8, 8, '**Situation:** Old rewrite', '{"overall_score": 8}'
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def _column_types(conn: sqlite3.Connection, table_name: str) -> dict[str, str]:
    rows = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    return {str(row[1]): str(row[2] or "").upper().replace(" ", "") for row in rows}


def _indexes(conn: sqlite3.Connection, table_name: str) -> set[str]:
    rows = conn.execute(f'PRAGMA index_list("{table_name}")').fetchall()
    return {str(row[1]) for row in rows}


def test_fresh_database_initializes_with_target_column_types(tmp_path: Path):
    """Fresh create_all() + migration creates target NUMERIC(4,2) and scoring_version schema."""
    db_path = tmp_path / "fresh.db"
    engine = _create_sqlite_engine_with_fk(db_path)
    try:
        Base.metadata.create_all(bind=engine)
        changed = migrate_sqlite_schema(engine)
        assert changed is False
    finally:
        engine.dispose()

    conn = sqlite3.connect(str(db_path))
    try:
        i_cols = _column_types(conn, "interviews")
        assert "scoring_version" in i_cols
        assert i_cols["overall_score"] == "FLOAT"

        q_cols = _column_types(conn, "question_evaluations")
        for col in (
            "technical_score",
            "communication_score",
            "problem_solving_score",
            "confidence_score",
            "relevance_score",
        ):
            assert q_cols[col] == "NUMERIC(4,2)"

        s_cols = _column_types(conn, "star_evaluations")
        for col in ("situation_score", "task_score", "action_score", "result_score"):
            assert s_cols[col] == "NUMERIC(4,2)"
        assert s_cols["overall_score"] == "INTEGER"
        assert "scoring_version" not in s_cols
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_legacy_schema_upgrade_preserves_all_rows_bullets_indexes_and_fks(tmp_path: Path):
    """Upgrading a legacy INTEGER schema preserves every row, FK bullet, timestamp, and NULL version."""
    db_path = tmp_path / "legacy.db"
    _create_legacy_db(db_path)

    engine = _create_sqlite_engine_with_fk(db_path)
    try:
        changed = migrate_sqlite_schema(engine)
        assert changed is True

        # Verify ORM reads migrated historical records cleanly without mutating them.
        Session = sessionmaker(bind=engine)
        with Session() as session:
            fk_on = session.connection().exec_driver_sql("PRAGMA foreign_keys").scalar()
            assert fk_on == 1
    finally:
        engine.dispose()

    conn = sqlite3.connect(str(db_path))
    try:
        # Column types upgraded
        q_cols = _column_types(conn, "question_evaluations")
        for col in (
            "technical_score",
            "communication_score",
            "problem_solving_score",
            "confidence_score",
            "relevance_score",
        ):
            assert q_cols[col] == "NUMERIC(4,2)"

        s_cols = _column_types(conn, "star_evaluations")
        for col in ("situation_score", "task_score", "action_score", "result_score"):
            assert s_cols[col] == "NUMERIC(4,2)"
        assert s_cols["overall_score"] == "INTEGER"
        assert "scoring_version" not in s_cols

        # Indexes preserved/recreated
        assert "ix_question_evaluations_id" in _indexes(conn, "question_evaluations")
        assert "ix_star_evaluations_id" in _indexes(conn, "star_evaluations")

        # Historical interview row completely unchanged with NULL scoring_version
        interview_row = conn.execute(
            """
            SELECT id, session_id, user_id, timestamp, role, difficulty, resume_filename,
                   overall_score, recommendation_status, question_count,
                   avg_technical, avg_communication, avg_problem_solving, avg_confidence,
                   avg_relevance, scoring_version
            FROM interviews
            """
        ).fetchone()
        assert interview_row == (
            10,
            "legacy-sess-1",
            1,
            "2025-02-03 12:34:56",
            "Backend Engineer",
            "Senior",
            "legacy_resume.pdf",
            7.3,
            "HIRE",
            2,
            8.0,
            7.0,
            7.0,
            7.0,
            0.0,
            None,
        )

        # Question evaluation IDs and values intact
        q_rows = conn.execute(
            "SELECT id, interview_id, technical_score, relevance_score, summary "
            "FROM question_evaluations ORDER BY id"
        ).fetchall()
        assert q_rows == [
            (100, 10, 8, 0, "Legacy Q1 summary"),
            (101, 10, 8, 0, "Legacy Q2 summary"),
        ]

        # Dependent feedback_bullets rows were NOT cascade-deleted during table rebuild
        bullets = conn.execute(
            "SELECT id, question_id, bullet_type, content FROM feedback_bullets ORDER BY id"
        ).fetchall()
        assert bullets == [
            (1000, 100, "strength", "Solid systems knowledge"),
            (1001, 100, "weakness", "Missed indexing tradeoffs"),
            (1002, 101, "improvement", "Quantify latency numbers"),
        ]

        # Historical STAR evaluation intact
        star_row = conn.execute(
            "SELECT id, user_id, timestamp, situation_score, task_score, action_score, "
            "result_score, overall_score, rewritten_star_response FROM star_evaluations"
        ).fetchone()
        assert star_row == (
            200,
            1,
            "2025-02-04 09:15:00",
            8,
            7,
            9,
            8,
            8,
            "**Situation:** Old rewrite",
        )

        # Foreign-key integrity clean
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_migration_is_idempotent_and_preserves_new_decimal_and_version_values(tmp_path: Path):
    """Running migration repeatedly leaves historical NULL and new v2_5dim/decimal rows untouched."""
    db_path = tmp_path / "idempotent.db"
    _create_legacy_db(db_path)

    engine = _create_sqlite_engine_with_fk(db_path)
    try:
        assert migrate_sqlite_schema(engine) is True
        assert migrate_sqlite_schema(engine) is False

        with engine.begin() as conn:
            conn.exec_driver_sql(
                """
                INSERT INTO interviews (
                    id, session_id, user_id, timestamp, role, difficulty, resume_filename,
                    overall_score, recommendation_status, question_count,
                    avg_technical, avg_communication, avg_problem_solving, avg_confidence,
                    avg_relevance, scoring_version
                )
                VALUES (
                    11, 'v2-sess-1', 1, '2026-01-01 08:00:00', 'Staff Engineer', 'Advanced',
                    NULL, 7.6, 'HIRE', 1, 7.56, 7.5, 8.25, 6.75, 7.95, 'v2_5dim'
                )
                """
            )
            conn.exec_driver_sql(
                """
                INSERT INTO question_evaluations (
                    id, interview_id, question_index, question_text, candidate_answer,
                    technical_score, communication_score, problem_solving_score,
                    confidence_score, relevance_score, summary
                )
                VALUES (102, 11, 0, 'Q3', 'A3', 7.56, 7.50, 8.25, 6.75, 7.95, 'V2 summary')
                """
            )

        assert migrate_sqlite_schema(engine) is False
    finally:
        engine.dispose()

    conn = sqlite3.connect(str(db_path))
    try:
        versions = dict(conn.execute("SELECT id, scoring_version FROM interviews").fetchall())
        assert versions == {10: None, 11: "v2_5dim"}
        q102 = conn.execute(
            "SELECT technical_score, communication_score, problem_solving_score, "
            "confidence_score, relevance_score FROM question_evaluations WHERE id = 102"
        ).fetchone()
        assert q102 == (7.56, 7.5, 8.25, 6.75, 7.95)
        assert conn.execute("SELECT COUNT(*) FROM feedback_bullets").fetchone()[0] == 3
    finally:
        conn.close()


def test_migration_failure_rolls_back_and_restores_foreign_keys(tmp_path: Path):
    """If a migration step fails mid-transaction, original tables, data, and FK pragma remain intact."""
    db_path = tmp_path / "rollback.db"
    _create_legacy_db(db_path)

    engine = _create_sqlite_engine_with_fk(db_path)
    try:
        with (
            patch(
                "app.database.migrations._rebuild_star_evaluations",
                side_effect=RuntimeError("Simulated failure during STAR rebuild"),
            ),
            pytest.raises(RuntimeError, match="Simulated failure"),
        ):
            migrate_sqlite_schema(engine)

        # Foreign-key enforcement must be restored even after failure.
        raw_conn = engine.raw_connection()
        try:
            fk_state = raw_conn.driver_connection.execute("PRAGMA foreign_keys").fetchone()[0]
            assert fk_state == 1
        finally:
            raw_conn.close()
    finally:
        engine.dispose()

    conn = sqlite3.connect(str(db_path))
    try:
        # Entire transaction rolled back: no scoring_version, original INTEGER types, all bullets intact.
        i_cols = _column_types(conn, "interviews")
        assert "scoring_version" not in i_cols

        q_cols = _column_types(conn, "question_evaluations")
        assert q_cols["technical_score"] == "INTEGER"

        s_cols = _column_types(conn, "star_evaluations")
        assert s_cols["situation_score"] == "INTEGER"

        assert conn.execute("SELECT COUNT(*) FROM interviews").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM question_evaluations").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM feedback_bullets").fetchone()[0] == 3
        assert conn.execute("SELECT COUNT(*) FROM star_evaluations").fetchone()[0] == 1
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn.close()


def test_foreign_key_violation_before_commit_rolls_back_and_restores_fks(tmp_path: Path):
    """A real PRAGMA foreign_key_check violation before COMMIT must roll back the entire migration."""
    db_path = tmp_path / "fk_violation.db"
    _create_legacy_db(db_path)

    # Inject an orphaned feedback_bullets row with FKs temporarily off so the
    # pre-COMMIT PRAGMA foreign_key_check genuinely catches a violation.
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA foreign_keys=OFF")
        conn.execute(
            "INSERT INTO feedback_bullets (id, question_id, bullet_type, content) "
            "VALUES (1099, 999999, 'weakness', 'Orphaned bullet')"
        )
        conn.commit()
    finally:
        conn.close()

    engine = _create_sqlite_engine_with_fk(db_path)
    try:
        with pytest.raises(RuntimeError, match="Foreign key integrity check failed"):
            migrate_sqlite_schema(engine)

        # Original foreign-key enforcement and isolation level must be restored.
        raw_conn = engine.raw_connection()
        try:
            fk_state = raw_conn.driver_connection.execute("PRAGMA foreign_keys").fetchone()[0]
            assert fk_state == 1
            assert raw_conn.driver_connection.isolation_level == ""
        finally:
            raw_conn.close()
    finally:
        engine.dispose()

    conn = sqlite3.connect(str(db_path))
    try:
        # Transaction rolled back: original schema and every row remain intact.
        assert "scoring_version" not in _column_types(conn, "interviews")
        assert _column_types(conn, "question_evaluations")["technical_score"] == "INTEGER"
        assert _column_types(conn, "star_evaluations")["situation_score"] == "INTEGER"
        assert conn.execute("SELECT COUNT(*) FROM interviews").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM question_evaluations").fetchone()[0] == 2
        assert conn.execute("SELECT COUNT(*) FROM star_evaluations").fetchone()[0] == 1
        bullet_ids = [
            row[0]
            for row in conn.execute("SELECT id FROM feedback_bullets ORDER BY id").fetchall()
        ]
        assert bullet_ids == [1000, 1001, 1002, 1099]
    finally:
        conn.close()
