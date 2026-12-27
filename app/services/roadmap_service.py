"""Service layer for generating a personalized 4-week study roadmap using Gemini AI."""

import logging
from typing import Any

from app.services.llm_service import generate_structured_data, get_mock_roadmap
from app.services.schemas import RoadmapSchema

logger = logging.getLogger(__name__)


class RoadmapService:
    @staticmethod
    def generate_roadmap(
        role: str,
        weak_areas: list[str],
        job_gaps: list[str],
    ) -> dict[str, Any]:
        """
        Generate a personalized 4-week study roadmap for the target role.
        Falls back to a structured 4-week plan if offline or on API failure.
        """
        weak_areas_str = ", ".join(weak_areas) if weak_areas else "None specified"
        job_gaps_str = ", ".join(job_gaps) if job_gaps else "None specified"

        prompt = f"""You are a principal engineering career coach.
Create a focused, actionable 4-week study roadmap for a candidate targeting the following role:

Target Role: {role}
Weak Areas: {weak_areas_str}
Skill Gaps: {job_gaps_str}

Instructions:
- Provide exactly 4 sequential weeks (Foundations -> System Design -> Microservices/APIs -> Interview Simulation).
- Concrete topics, real public study resources, and practical coding exercises for each week.
- Set priority (High, Medium, Low) and realistic weekly estimated hours."""

        system_instruction = "You are a senior technical career mentor. Return a structured 4-week roadmap adhering strictly to the schema."

        def fallback():
            return get_mock_roadmap(role=role)

        result: RoadmapSchema = generate_structured_data(
            prompt=prompt,
            schema_cls=RoadmapSchema,
            system_instruction=system_instruction,
            mock_fallback_fn=fallback
        )
        return result.model_dump()
