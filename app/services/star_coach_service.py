"""Service layer for evaluating behavioral interview answers using the STAR framework."""

import logging
from typing import Any

from app.services.llm_service import generate_structured_data, get_mock_star_evaluation
from app.services.schemas import STARCoachResponseSchema, STARCoachSchema

logger = logging.getLogger(__name__)


class STARCoachService:
    @staticmethod
    def evaluate_star(question: str, answer: str) -> dict[str, Any]:
        """
        Critically evaluate a behavioral answer against the STAR method (Situation, Task, Action, Result).
        Scores each component independently, computes overall_score deterministically in Python,
        rewrites the response in ideal STAR structure, and provides actionable coaching feedback.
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
- Return only the four component scores; the overall score is calculated deterministically by the application.
- Identify missing sections (scoring <= 3).
- Provide detailed feedback for each of the 4 sections.
- Rewrite the candidate's answer into a polished, high-impact model STAR response with bolded section headers (**Situation:**, **Task:**, **Action:**, **Result:**).
- Provide 3-5 concise, high-signal improvements."""

        system_instruction = "You are a behavioral interview coach. Return a structured STAR assessment strictly matching the schema."

        raw_result: STARCoachResponseSchema = generate_structured_data(
            prompt=prompt,
            schema_cls=STARCoachResponseSchema,
            system_instruction=system_instruction,
            mock_fallback_fn=get_mock_star_evaluation,
        )
        # Re-validate through STARCoachSchema so overall_score is always computed
        # deterministically via scoring_service.compute_star_overall_score().
        canonical = STARCoachSchema.model_validate(raw_result.model_dump())
        output = canonical.model_dump()
        for score_key in ("situation_score", "task_score", "action_score", "result_score"):
            output[score_key] = float(output[score_key])
        output["overall_score"] = int(canonical.overall_score)
        return output
