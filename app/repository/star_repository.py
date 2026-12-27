"""Repository layer for persisting and retrieving behavioral STAR coaching sessions."""

import json
from typing import Any

from sqlalchemy.orm import Session

from app.database.models import STAREvaluation


class STARRepository:
    def __init__(self, db: Session):
        self.db = db

    def save_evaluation(
        self,
        user_id: int,
        question: str,
        candidate_answer: str,
        evaluation_result: dict[str, Any]
    ) -> STAREvaluation:
        """Save a new STAR evaluation record for a user."""
        star_record = STAREvaluation(
            user_id=user_id,
            question=question,
            candidate_answer=candidate_answer,
            situation_score=int(evaluation_result.get("situation_score", 0)),
            task_score=int(evaluation_result.get("task_score", 0)),
            action_score=int(evaluation_result.get("action_score", 0)),
            result_score=int(evaluation_result.get("result_score", 0)),
            overall_score=int(evaluation_result.get("overall_score", 0)),
            rewritten_star_response=str(evaluation_result.get("rewritten_star_response", "")),
            evaluation_data=json.dumps(evaluation_result)
        )
        self.db.add(star_record)
        self.db.commit()
        self.db.refresh(star_record)
        return star_record

    def get_all_for_user(self, user_id: int) -> list[STAREvaluation]:
        """Retrieve all saved STAR stories for a user, ordered newest first."""
        return (
            self.db.query(STAREvaluation)
            .filter(STAREvaluation.user_id == user_id)
            .order_by(STAREvaluation.timestamp.desc())
            .all()
        )

    def get_by_id(self, eval_id: int, user_id: int) -> STAREvaluation | None:
        """Retrieve a specific STAR evaluation enforcing user ownership."""
        return (
            self.db.query(STAREvaluation)
            .filter(STAREvaluation.id == eval_id, STAREvaluation.user_id == user_id)
            .first()
        )

    def delete_evaluation(self, eval_id: int, user_id: int) -> bool:
        """Delete a STAR story record for a user."""
        record = self.get_by_id(eval_id, user_id)
        if record:
            self.db.delete(record)
            self.db.commit()
            return True
        return False
