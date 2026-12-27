"""Service simulating a senior technical recruiter hiring committee decision using Gemini AI."""

import logging
from typing import Any

from app.services.llm_service import (
    generate_structured_data,
    get_mock_recruiter_simulation,
)
from app.services.schemas import RecruiterSimulationSchema

logger = logging.getLogger(__name__)


class RecruiterService:
    @staticmethod
    def simulate_recruiter(
        role: str,
        overall_score: float,
        technical: float,
        communication: float,
        strengths: list[str],
        weaknesses: list[str],
    ) -> dict[str, Any]:
        """
        Simulate an internal hiring committee decision based on candidate performance metrics.
        Falls back to a realistic mock evaluation if offline or on API failure.
        """
        strengths_block = "\n".join(f"  - {s}" for s in strengths) if strengths else "  - None provided"
        weaknesses_block = "\n".join(f"  - {w}" for w in weaknesses) if weaknesses else "  - None provided"

        prompt = f"""You are a senior technical recruiter and hiring bar raiser at a top technology company.
A candidate has completed a technical interview for the role of: {role}.

Candidate Performance Data:
- Role: {role}
- Overall Composite Score: {overall_score:.1f} / 10
- Technical Score: {technical:.1f} / 10
- Communication Score: {communication:.1f} / 10

Observed Strengths:
{strengths_block}

Observed Weaknesses / Improvement Areas:
{weaknesses_block}

Task:
Formulate candid hiring-committee notes and an internal recommendation:
1. Hiring Decision: "Hire", "Maybe", or "Reject"
2. Confidence level (0-100%)
3. Key strengths and concrete concerns
4. Missing skills needed for the level
5. Honest 2-3 sentence recruiter notes for the hiring manager
6. Recommended next round and realistic compensation estimate."""

        system_instruction = "You are an executive hiring bar raiser. Return a structured recruitment decision strictly following the schema."

        def fallback():
            return get_mock_recruiter_simulation(role=role)

        result: RecruiterSimulationSchema = generate_structured_data(
            prompt=prompt,
            schema_cls=RecruiterSimulationSchema,
            system_instruction=system_instruction,
            mock_fallback_fn=fallback
        )
        return result.model_dump()
