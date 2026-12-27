"""Idempotent, foreign-key-safe SQLite schema migrations for canonical scoring precision.

Checks live table definitions via ``PRAGMA table_info(...)`` rather than relying
solely on ``PRAGMA user_version``, so fresh, legacy, and partially initialized
SQLite databases are all handled safely without altering historical values.
"""

import logging
from typing import Any

from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

_QUESTION_SCORE_COLUMNS = (
    "technical_score",
    "communication_score",
    "problem_solving_score",
    "confidence_score",
    "relevance_score",
)

_STAR_SCORE_COLUMNS = (
    "situation_score",
    "task_score",
    "action_score",
    "result_score",
)


def _table_exists(cursor: Any, table_name: str) -> bool:
    row = cursor.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _get_table_info(cursor: Any, table_name: str) -> dict[str, str]:
    rows = cursor.execute(f'PRAGMA table_info("{table_name}")').fetchall()
    return {str(row[1]): str(row[2] or "").upper() for row in rows}


def _is_numeric_4_2(col_type: str) -> bool:
    return col_type.upper().replace(" ", "") == "NUMERIC(4,2)"


def _add_interview_scoring_version(cursor: Any) -> None:
    """Add nullable scoring_version column with no default so existing rows stay NULL."""
    cursor.execute("ALTER TABLE interviews ADD COLUMN scoring_version VARCHAR(20)")


def _rebuild_question_evaluations(cursor: Any) -> None:
    """Rebuild question_evaluations with NUMERIC(4, 2) score columns.

    Must run inside an explicit transaction with ``PRAGMA foreign_keys=OFF`` so
    ``feedback_bullets`` (ON DELETE CASCADE) rows are never deleted on DROP TABLE.
    """
    src_count = cursor.execute("SELECT COUNT(*) FROM question_evaluations").fetchone()[0]

    cursor.execute("DROP TABLE IF EXISTS question_evaluations__new")
    cursor.execute(
        """
        CREATE TABLE question_evaluations__new (
            id INTEGER NOT NULL,
            interview_id INTEGER NOT NULL,
            question_index INTEGER NOT NULL,
            question_text TEXT NOT NULL,
            candidate_answer TEXT NOT NULL,
            technical_score NUMERIC(4, 2) NOT NULL,
            communication_score NUMERIC(4, 2) NOT NULL,
            problem_solving_score NUMERIC(4, 2) NOT NULL,
            confidence_score NUMERIC(4, 2) NOT NULL,
            relevance_score NUMERIC(4, 2) NOT NULL,
            summary TEXT NOT NULL,
            PRIMARY KEY (id),
            FOREIGN KEY(interview_id) REFERENCES interviews (id) ON DELETE CASCADE
        )
        """
    )
    cursor.execute(
        """
        INSERT INTO question_evaluations__new (
            id,
            interview_id,
            question_index,
            question_text,
            candidate_answer,
            technical_score,
            communication_score,
            problem_solving_score,
            confidence_score,
            relevance_score,
            summary
        )
        SELECT
            id,
            interview_id,
            question_index,
            question_text,
            candidate_answer,
            technical_score,
            communication_score,
            problem_solving_score,
            confidence_score,
            relevance_score,
            summary
        FROM question_evaluations
        """
    )
    dst_count = cursor.execute("SELECT COUNT(*) FROM question_evaluations__new").fetchone()[0]
    if dst_count != src_count:
        raise RuntimeError(
            f"Row count mismatch while rebuilding question_evaluations: "
            f"source={src_count}, destination={dst_count}."
        )

    cursor.execute("DROP TABLE question_evaluations")
    cursor.execute("ALTER TABLE question_evaluations__new RENAME TO question_evaluations")
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS ix_question_evaluations_id "
        "ON question_evaluations (id)"
    )


def _rebuild_star_evaluations(cursor: Any) -> None:
    """Rebuild star_evaluations with NUMERIC(4, 2) component score columns.

    Keeps ``overall_score`` as ``INTEGER`` and copies every column verbatim.
    """
    src_count = cursor.execute("SELECT COUNT(*) FROM star_evaluations").fetchone()[0]

    cursor.execute("DROP TABLE IF EXISTS star_evaluations__new")
    cursor.execute(
        """
        CREATE TABLE star_evaluations__new (
            id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            timestamp DATETIME NOT NULL,
            question TEXT NOT NULL,
            candidate_answer TEXT NOT NULL,
            situation_score NUMERIC(4, 2) NOT NULL,
            task_score NUMERIC(4, 2) NOT NULL,
            action_score NUMERIC(4, 2) NOT NULL,
            result_score NUMERIC(4, 2) NOT NULL,
            overall_score INTEGER NOT NULL,
            rewritten_star_response TEXT NOT NULL,
            evaluation_data TEXT NOT NULL,
            PRIMARY KEY (id),
            FOREIGN KEY(user_id) REFERENCES users (id) ON DELETE CASCADE
        )
        """
    )
    cursor.execute(
        """
        INSERT INTO star_evaluations__new (
            id,
            user_id,
            timestamp,
            question,
            candidate_answer,
            situation_score,
            task_score,
            action_score,
            result_score,
            overall_score,
            rewritten_star_response,
            evaluation_data
        )
        SELECT
            id,
            user_id,
            timestamp,
            question,
            candidate_answer,
            situation_score,
            task_score,
            action_score,
            result_score,
            overall_score,
            rewritten_star_response,
            evaluation_data
        FROM star_evaluations
        """
    )
    dst_count = cursor.execute("SELECT COUNT(*) FROM star_evaluations__new").fetchone()[0]
    if dst_count != src_count:
        raise RuntimeError(
            f"Row count mismatch while rebuilding star_evaluations: "
            f"source={src_count}, destination={dst_count}."
        )

    cursor.execute("DROP TABLE star_evaluations")
    cursor.execute("ALTER TABLE star_evaluations__new RENAME TO star_evaluations")
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS ix_star_evaluations_id "
        "ON star_evaluations (id)"
    )


def _needs_migration(cursor: Any) -> tuple[bool, bool, bool]:
    """Inspect live SQLite table schemas and return which steps are required."""
    need_scoring_version = False
    if _table_exists(cursor, "interviews"):
        interviews_info = _get_table_info(cursor, "interviews")
        need_scoring_version = "scoring_version" not in interviews_info

    need_question_rebuild = False
    if _table_exists(cursor, "question_evaluations"):
        q_info = _get_table_info(cursor, "question_evaluations")
        need_question_rebuild = any(
            col in q_info and not _is_numeric_4_2(q_info[col])
            for col in _QUESTION_SCORE_COLUMNS
        )

    need_star_rebuild = False
    if _table_exists(cursor, "star_evaluations"):
        s_info = _get_table_info(cursor, "star_evaluations")
        need_star_rebuild = any(
            col in s_info and not _is_numeric_4_2(s_info[col])
            for col in _STAR_SCORE_COLUMNS
        )

    return need_scoring_version, need_question_rebuild, need_star_rebuild


def migrate_sqlite_schema(engine: Engine) -> bool:
    """Apply idempotent Stage 3 SQLite schema migrations if needed.

    Returns ``True`` if any migration step was applied, or ``False`` if the
    database was already up to date (or is not SQLite).
    """
    if engine.dialect.name != "sqlite":
        return False

    raw_conn = engine.raw_connection()
    driver_conn = raw_conn.driver_connection
    if driver_conn is None:
        raw_conn.close()
        raise RuntimeError("SQLite driver connection unavailable for migration.")

    original_isolation = driver_conn.isolation_level
    cursor = driver_conn.cursor()
    fk_was_on = False
    in_tx = False

    try:
        # Ensure no implicit sqlite3 transaction is active before touching PRAGMA foreign_keys.
        if driver_conn.in_transaction:
            driver_conn.rollback()
        driver_conn.isolation_level = None

        need_scoring_version, need_question_rebuild, need_star_rebuild = _needs_migration(cursor)
        if not (need_scoring_version or need_question_rebuild or need_star_rebuild):
            return False

        fk_row = cursor.execute("PRAGMA foreign_keys").fetchone()
        fk_was_on = bool(fk_row and fk_row[0])

        # Must run outside any active transaction so DROP TABLE does not cascade-delete children.
        cursor.execute("PRAGMA foreign_keys=OFF")
        verify_fk = cursor.execute("PRAGMA foreign_keys").fetchone()
        if not verify_fk or verify_fk[0] != 0:
            raise RuntimeError("Failed to disable SQLite foreign_keys before schema migration.")

        cursor.execute("BEGIN IMMEDIATE")
        in_tx = True

        if need_scoring_version:
            _add_interview_scoring_version(cursor)
        if need_question_rebuild:
            _rebuild_question_evaluations(cursor)
        if need_star_rebuild:
            _rebuild_star_evaluations(cursor)

        # Verify FK integrity before COMMIT so any violation triggers a full rollback.
        violations = cursor.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise RuntimeError(
                f"Foreign key integrity check failed before committing SQLite migration: {violations}"
            )

        cursor.execute("COMMIT")
        in_tx = False
        logger.info(
            "Applied SQLite Stage 3 scoring migration "
            "(scoring_version=%s, question_evaluations=%s, star_evaluations=%s).",
            need_scoring_version,
            need_question_rebuild,
            need_star_rebuild,
        )
        return True
    except Exception:
        if in_tx:
            try:
                cursor.execute("ROLLBACK")
            except Exception:
                logger.exception("Failed to roll back SQLite migration transaction.")
        raise
    finally:
        try:
            if fk_was_on:
                cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            try:
                cursor.close()
            finally:
                driver_conn.isolation_level = original_isolation
                raw_conn.close()
