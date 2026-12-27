from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload, selectinload

from app.database.connection import engine
from app.database.models import Base, FeedbackBullet, Interview, QuestionEvaluation


class InterviewRepository:
    """Repository class implementing the data access layer for Interview entities."""

    def __init__(self, db: Session):
        self.db = db

    @staticmethod
    def create_tables() -> None:
        """Create all database tables. Safe to call on application startup."""
        Base.metadata.create_all(bind=engine)

    def save_interview(
        self,
        session_id: str,
        user_id: int,
        role: str,
        difficulty: str,
        resume_filename: str | None,
        overall_score: float,
        recommendation_status: str,
        questions_data: list[dict[str, Any]]
    ) -> Interview:
        """
        Save a completed interview session, its question-level details, and feedback bullets.
        Computes and saves average competency snapshots.
        """
        # Calculate competency averages from question data
        q_count = len(questions_data)
        if q_count > 0:
            avg_tech = sum(q.get("technical_score", 0) for q in questions_data) / q_count
            avg_comm = sum(q.get("communication_score", 0) for q in questions_data) / q_count
            avg_prob = sum(q.get("problem_solving", 0) for q in questions_data) / q_count
            avg_conf = sum(q.get("confidence", 0) for q in questions_data) / q_count
            avg_rel = sum(q.get("relevance_score", 0) for q in questions_data) / q_count
        else:
            avg_tech = avg_comm = avg_prob = avg_conf = avg_rel = 0.0

        # Create Interview record
        interview = Interview(
            session_id=session_id,
            user_id=user_id,
            role=role,
            difficulty=difficulty,
            resume_filename=resume_filename,
            overall_score=overall_score,
            recommendation_status=recommendation_status,
            question_count=q_count,
            avg_technical=round(avg_tech, 2),
            avg_communication=round(avg_comm, 2),
            avg_problem_solving=round(avg_prob, 2),
            avg_confidence=round(avg_conf, 2),
            avg_relevance=round(avg_rel, 2)
        )
        self.db.add(interview)
        self.db.flush()  # Populates interview.id

        # Create QuestionEvaluation and FeedbackBullet records
        for i, q in enumerate(questions_data):
            q_eval = QuestionEvaluation(
                interview_id=interview.id,
                question_index=i,
                question_text=q.get("question", f"Question {i + 1}"),
                candidate_answer=q.get("answer", ""),
                technical_score=q.get("technical_score", 0),
                communication_score=q.get("communication_score", 0),
                problem_solving_score=q.get("problem_solving", 0),
                confidence_score=q.get("confidence", 0),
                relevance_score=q.get("relevance_score", 0),
                summary=q.get("summary", "")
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
