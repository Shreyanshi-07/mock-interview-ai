"""Repository layer for persisting and retrieving behavioral STAR coaching sessions."""

import json
from collections.abc import Mapping
from decimal import Decimal
from typing import Any

from sqlalchemy.orm import Session

from app.database.models import STAREvaluation
from app.services.scoring_service import validate_score

_REQUIRED_STAR_COMPONENTS = (
    "situation_score",
    "task_score",
    "action_score",
    "result_score",
)


def _make_json_safe(value: Any) -> Any:
    """Recursively convert Decimal values to float without mutating input containers."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, Mapping):
        return {str(k): _make_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_make_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_make_json_safe(item) for item in value]
    return value


def _validate_star_overall_score(raw_overall: Any) -> int:
    """Validate a caller-supplied STAR overall score as an integer in [0, 10]."""
    if isinstance(raw_overall, bool):
        raise ValueError("overall_score must be an integer, not bool.")
    if isinstance(raw_overall, int):
        overall_score = raw_overall
    elif isinstance(raw_overall, (float, Decimal)):
        dec_overall = raw_overall if isinstance(raw_overall, Decimal) else Decimal(str(raw_overall))
        if not dec_overall.is_finite() or dec_overall != dec_overall.to_integral_value():
            raise ValueError(f"overall_score must be an integer value; got {raw_overall!r}.")
        overall_score = int(dec_overall)
    else:
        raise ValueError(
            f"overall_score must be an integer; got {type(raw_overall).__name__}."
        )
    if not (0 <= overall_score <= 10):
        raise ValueError(f"overall_score must be between 0 and 10; got {overall_score}.")
    return overall_score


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
        """Save a new STAR evaluation record preserving 2-decimal component scores.

        Validates all four component scores via ``scoring_service.validate_score()``
        and preserves the caller-supplied integer ``overall_score`` unchanged.
        """
        if not isinstance(evaluation_result, Mapping):
            raise ValueError(
                f"evaluation_result must be a mapping; got {type(evaluation_result).__name__}."
            )

        missing = [key for key in _REQUIRED_STAR_COMPONENTS if key not in evaluation_result]
        if missing:
            raise ValueError(f"Missing required STAR component score(s): {', '.join(missing)}.")
        if "overall_score" not in evaluation_result:
            raise ValueError("Missing required STAR field: overall_score.")

        components = {
            key: float(validate_score(evaluation_result[key], field_name=key))
            for key in _REQUIRED_STAR_COMPONENTS
        }
        overall_score = _validate_star_overall_score(evaluation_result["overall_score"])

        star_record = STAREvaluation(
            user_id=user_id,
            question=question,
            candidate_answer=candidate_answer,
            situation_score=components["situation_score"],
            task_score=components["task_score"],
            action_score=components["action_score"],
            result_score=components["result_score"],
            overall_score=overall_score,
            rewritten_star_response=str(evaluation_result.get("rewritten_star_response", "")),
            evaluation_data=json.dumps(_make_json_safe(evaluation_result)),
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
