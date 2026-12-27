"""Service layer for evaluating behavioral interview answers using the STAR framework."""

import logging
from typing import Any

from app.services.llm_service import generate_structured_data, get_mock_star_evaluation
from app.services.schemas import STARCoachSchema

logger = logging.getLogger(__name__)


class STARCoachService:
    @staticmethod
    def evaluate_star(question: str, answer: str) -> dict[str, Any]:
        """
        Critically evaluate a behavioral answer against the STAR method (Situation, Task, Action, Result).
        Scores each component independently, rewrites the response in ideal STAR structure,
        and provides actionable coaching feedback.
        Falls back to a structured evaluation if offline or on API failure.
        """
        clean_q = question.replace("<", "&lt;").replace(">", "&gt;")[:1000]
        clean_a = answer.replace("<", "&lt;").replace(">", "&gt;")[:4000]

        prompt = f"""You are an executive behavioral interview coach specializing in the STAR method (Situation, Task, Action, Result).

Behavioral Question:
{clean_q}

Candidate Response:
<candidate_response>
{clean_a}
</candidate_response>

Evaluation Rubric:
- Score Situation (0-10), Task (0-10), Action (0-10), and Result (0-10) independently.
- Calculate overall_score = round((situation_score + task_score + 2*action_score + 2*result_score) / 6).
- Identify missing sections (scoring <= 3).
- Provide detailed feedback for each of the 4 sections.
- Rewrite the candidate's answer into a polished, high-impact model STAR response with bolded section headers (**Situation:**, **Task:**, **Action:**, **Result:**).
- Provide 3-5 concise, high-signal improvements."""

        system_instruction = "You are a behavioral interview coach. Return a structured STAR assessment strictly matching the schema."

        result: STARCoachSchema = generate_structured_data(
            prompt=prompt,
            schema_cls=STARCoachSchema,
            system_instruction=system_instruction,
            mock_fallback_fn=get_mock_star_evaluation
        )
        return result.model_dump()
