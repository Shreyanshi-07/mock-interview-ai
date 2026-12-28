from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload, selectinload

from app.constants import SCORING_VERSION_5DIM, SCORING_VERSION_LEGACY_4DIM
from app.database.connection import engine
from app.database.migrations import migrate_sqlite_schema
from app.database.models import Base, FeedbackBullet, Interview, QuestionEvaluation
from app.services.scoring_service import (
    compute_dimension_averages,
    compute_overall_score,
    validate_evaluation_dimensions,
)

# Kept local to avoid importing llm_service/feedback_service (and load_dotenv) from repository layer.
_GENUINE_EVALUATION_SOURCE = "gemini"
_COMPLETED_EVALUATION_STATUS = "completed"


def _optional_text(value: Any) -> str | None:
    """Return stripped non-empty string metadata, or None when omitted/blank."""
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


class InterviewRepository:
    """Repository class implementing the data access layer for Interview entities."""

    def __init__(self, db: Session):
        self.db = db

    @staticmethod
    def create_tables() -> None:
        """Create all database tables and apply idempotent SQLite migrations."""
        Base.metadata.create_all(bind=engine)
        migrate_sqlite_schema(engine)

    def save_interview(
        self,
        session_id: str,
        user_id: int,
        role: str,
        difficulty: str,
        resume_filename: str | None,
        overall_score: float,
        recommendation_status: str,
        questions_data: list[dict[str, Any]],
        scoring_version: str = SCORING_VERSION_5DIM,
        requested_question_count: int | None = None,
    ) -> Interview:
        """Save a completed interview session, question evaluations, and feedback bullets.

        Validates question scores and computes 2-decimal dimension averages using
        ``app.services.scoring_service`` while preserving caller-supplied
        ``overall_score`` and ``recommendation_status`` unchanged.

        Optional Q2 metadata fields (``requested_question_count`` and per-question
        ``question_source``, ``question_category``, ``question_id``, ``competency``,
        ``difficulty``, ``evaluation_source``, ``evaluation_status``) are persisted
        verbatim when provided and stored as ``NULL`` when omitted.
        """
        if scoring_version not in (SCORING_VERSION_5DIM, SCORING_VERSION_LEGACY_4DIM):
            raise ValueError(
                f"Unsupported scoring_version: {scoring_version!r}. "
                f"Expected {SCORING_VERSION_5DIM!r} or {SCORING_VERSION_LEGACY_4DIM!r}."
            )
        if requested_question_count is not None and (
            isinstance(requested_question_count, bool)
            or not isinstance(requested_question_count, int)
            or requested_question_count <= 0
        ):
            raise ValueError(
                f"requested_question_count must be a positive integer or None; "
                f"got {requested_question_count!r}."
            )
        allow_legacy_4_dim = scoring_version == SCORING_VERSION_LEGACY_4DIM

        q_count = len(questions_data)
        validated_questions: list[dict[str, float]] = []
        if q_count > 0:
            dim_averages = compute_dimension_averages(
                questions_data,
                allow_legacy_4_dim=allow_legacy_4_dim,
            )
            avg_tech = float(dim_averages["technical_score"])
            avg_comm = float(dim_averages["communication_score"])
            avg_prob = float(dim_averages["problem_solving"])
            avg_conf = float(dim_averages["confidence"])
            avg_rel = (
                float(dim_averages["relevance_score"])
                if "relevance_score" in dim_averages
                else 0.0
            )
            for q in questions_data:
                validated = validate_evaluation_dimensions(
                    q,
                    allow_legacy_4_dim=allow_legacy_4_dim,
                )
                validated_questions.append(
                    {dim: float(score) for dim, score in validated.items()}
                )
        else:
            avg_tech = avg_comm = avg_prob = avg_conf = avg_rel = 0.0

        # Create Interview record (preserve caller-supplied overall_score/status)
        interview = Interview(
            session_id=session_id,
            user_id=user_id,
            role=role,
            difficulty=difficulty,
            resume_filename=resume_filename,
            overall_score=float(overall_score),
            recommendation_status=recommendation_status,
            question_count=q_count,
            requested_question_count=requested_question_count,
            avg_technical=avg_tech,
            avg_communication=avg_comm,
            avg_problem_solving=avg_prob,
            avg_confidence=avg_conf,
            avg_relevance=avg_rel,
            scoring_version=scoring_version,
        )
        self.db.add(interview)
        self.db.flush()  # Populates interview.id

        # Create QuestionEvaluation and FeedbackBullet records
        for i, q in enumerate(questions_data):
            scores = validated_questions[i]
            q_eval = QuestionEvaluation(
                interview_id=interview.id,
                question_index=i,
                question_text=q.get("question", f"Question {i + 1}"),
                candidate_answer=q.get("answer", ""),
                technical_score=scores["technical_score"],
                communication_score=scores["communication_score"],
                problem_solving_score=scores["problem_solving"],
                confidence_score=scores["confidence"],
                relevance_score=scores.get("relevance_score", 0.0),
                summary=q.get("summary", ""),
                question_source=_optional_text(q.get("question_source")),
                question_category=_optional_text(q.get("question_category")),
                question_id=_optional_text(q.get("question_id")),
                competency=_optional_text(q.get("competency")),
                difficulty=_optional_text(q.get("difficulty")),
                evaluation_source=_optional_text(q.get("evaluation_source")),
                evaluation_status=_optional_text(q.get("evaluation_status")),
            )
            self.db.add(q_eval)
            self.db.flush()  # Populates q_eval.id

            # Add strengths
            for strength in q.get("strengths", []):
                bullet = FeedbackBullet(
                    question_id=q_eval.id,
                    bullet_type="strength",
                    content=strength
                )
                self.db.add(bullet)

            # Add weaknesses
            for weakness in q.get("weaknesses", []):
                bullet = FeedbackBullet(
                    question_id=q_eval.id,
                    bullet_type="weakness",
                    content=weakness
                )
                self.db.add(bullet)

            # Add improvements
            for imp in q.get("improvements", []):
                bullet = FeedbackBullet(
                    question_id=q_eval.id,
                    bullet_type="improvement",
                    content=imp
                )
                self.db.add(bullet)

        self.db.commit()
        return interview

    def get_all_interviews(self, user_id: int) -> list[Interview]:
        """Fetch all interviews sorted by timestamp descending.

        Uses selectinload to eagerly load the questions relationship (and
        bullets nested inside each question) so that the returned Interview
        objects remain fully accessible after the database session is closed.
        This prevents SQLAlchemy DetachedInstanceError on the dashboard.
        """
        stmt = (
            select(Interview)
            .where(Interview.user_id == user_id)
            .order_by(Interview.timestamp.desc())
            .options(
                selectinload(Interview.questions)
                .selectinload(QuestionEvaluation.bullets)
            )
        )
        return list(self.db.scalars(stmt).all())

    def get_interview_by_id(self, interview_id: int, user_id: int) -> Interview | None:
        """Fetch a specific interview with nested details eagerly loaded, scoped to user_id."""
        stmt = (
            select(Interview)
            .where(Interview.id == interview_id, Interview.user_id == user_id)
            .options(
                joinedload(Interview.questions)
                .joinedload(QuestionEvaluation.bullets)
            )
        )
        return self.db.scalars(stmt).first()

    def get_interview_by_session_id(self, session_id: str, user_id: int) -> Interview | None:
        """Fetch an interview by its unique UUID session ID, scoped to user_id."""
        stmt = select(Interview).where(
            Interview.session_id == session_id,
            Interview.user_id == user_id,
        )
        return self.db.scalars(stmt).first()

    def delete_interview(self, interview_id: int, user_id: int) -> bool:
        """Delete an interview by ID if owned by user_id. Cascade constraints clear related rows."""
        stmt = select(Interview).where(
            Interview.id == interview_id,
            Interview.user_id == user_id,
        )
        interview = self.db.scalars(stmt).first()
        if interview:
            self.db.delete(interview)
            self.db.commit()
            return True
        return False

    def get_unique_roles(self, user_id: int) -> list[str]:
        """Return a sorted list of unique roles stored in database for the given user."""
        stmt = (
            select(Interview.role)
            .where(Interview.user_id == user_id)
            .distinct()
            .order_by(Interview.role.asc())
        )
        return list(self.db.scalars(stmt).all())

    def get_recent_question_texts(
        self,
        user_id: int,
        role: str,
        limit: int = 30,
    ) -> list[str]:
        """Return recent persisted question texts strictly scoped to user_id and role.

        Results are ordered deterministically newest-interview first, and by
        ``question_index`` ascending within each interview so callers relaxing
        old exclusions can drop from the tail.
        """
        if limit <= 0:
            return []
        stmt = (
            select(QuestionEvaluation.question_text)
            .join(Interview, QuestionEvaluation.interview_id == Interview.id)
            .where(Interview.user_id == user_id, Interview.role == role)
            .order_by(
                Interview.timestamp.desc(),
                Interview.id.desc(),
                QuestionEvaluation.question_index.asc(),
            )
            .limit(limit)
        )
        return [
            text
            for text in self.db.scalars(stmt).all()
            if isinstance(text, str) and text.strip()
        ]

    def get_recent_question_ids(
        self,
        user_id: int,
        role: str,
        limit: int = 30,
    ) -> list[str]:
        """Return recent non-null persisted question IDs strictly scoped to user_id and role.

        Follows the same deterministic ordering as ``get_recent_question_texts``:
        newest interview first (``timestamp DESC, id DESC``), then ``question_index ASC``.
        """
        if limit <= 0:
            return []
        stmt = (
            select(QuestionEvaluation.question_id)
            .join(Interview, QuestionEvaluation.interview_id == Interview.id)
            .where(
                Interview.user_id == user_id,
                Interview.role == role,
                QuestionEvaluation.question_id.is_not(None),
                QuestionEvaluation.question_id != "",
            )
            .order_by(
                Interview.timestamp.desc(),
                Interview.id.desc(),
                QuestionEvaluation.question_index.asc(),
            )
            .limit(limit)
        )
        return [
            cleaned
            for raw in self.db.scalars(stmt).all()
            if (cleaned := _optional_text(raw)) is not None
        ]

    def get_recent_competency_scores(
        self,
        user_id: int,
        role: str,
        competency: str,
        limit: int = 3,
    ) -> list[float]:
        """Return recent overall scores for genuine Gemini evaluations in one question competency.

        ``competency`` refers to the six question domains (e.g. ``fundamentals``,
        ``system_design``), distinct from the five numeric evaluation dimensions
        used to compute each question's canonical overall score.

        Strictly requires:
        - ``Interview.user_id == user_id`` and ``Interview.role == role``
        - ``QuestionEvaluation.competency == competency``
        - ``QuestionEvaluation.evaluation_source == "gemini"``
        - ``QuestionEvaluation.evaluation_status == "completed"``
        - Non-legacy 5-dimension evaluation rows (excludes ``v1_4dim``)

        Ordered deterministically newest-first by ``(timestamp DESC, interview.id DESC,
        question_index DESC)`` and capped at ``limit``.
        """
        comp = _optional_text(competency)
        if limit <= 0 or comp is None:
            return []

        stmt = (
            select(QuestionEvaluation)
            .join(Interview, QuestionEvaluation.interview_id == Interview.id)
            .where(
                Interview.user_id == user_id,
                Interview.role == role,
                QuestionEvaluation.competency == comp,
                QuestionEvaluation.evaluation_source == _GENUINE_EVALUATION_SOURCE,
                QuestionEvaluation.evaluation_status == _COMPLETED_EVALUATION_STATUS,
                (
                    Interview.scoring_version.is_(None)
                    | (Interview.scoring_version != SCORING_VERSION_LEGACY_4DIM)
                ),
            )
            .order_by(
                Interview.timestamp.desc(),
                Interview.id.desc(),
                QuestionEvaluation.question_index.desc(),
            )
            .limit(limit)
        )

        scores: list[float] = []
        for q_eval in self.db.scalars(stmt).all():
            eval_dims = {
                "technical_score": q_eval.technical_score,
                "communication_score": q_eval.communication_score,
                "problem_solving": q_eval.problem_solving_score,
                "confidence": q_eval.confidence_score,
                "relevance_score": q_eval.relevance_score,
            }
            scores.append(float(compute_overall_score([eval_dims])))
        return scores
