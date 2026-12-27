"""Service layer for matching resumes against job descriptions using Gemini AI."""

import logging
from typing import Any

from app.services.llm_service import generate_structured_data, get_mock_job_match
from app.services.schemas import JobMatchSchema

logger = logging.getLogger(__name__)


class JobMatchService:
    @staticmethod
    def analyze_match(resume_text: str, job_description: str) -> dict[str, Any]:
        """
        Analyze the match between a candidate's resume and a target job description.
        Falls back to deterministic mock evaluation if offline or on API failure.
        """
        clean_jd = job_description.replace("<", "&lt;").replace(">", "&gt;")[:4000]
        clean_resume = resume_text.replace("<", "&lt;").replace(">", "&gt;")[:4000]

        prompt = f"""You are an expert technical recruiter matching a candidate's resume to a target job description.

<job_description>
{clean_jd}
</job_description>

<candidate_resume>
{clean_resume}
</candidate_resume>

Evaluate:
1. Overall match percentage (0-100) based on hard skills, experience level, and domain overlap.
2. Missing skills, keywords, technologies, and certifications required in the JD.
3. Concrete resume improvements to better highlight relevant experience.
4. Interview readiness score (0-100) and prioritized topics to study."""

        system_instruction = "You are a technical recruiting gap analyzer. Return structured comparison data matching the schema."

        def fallback():
            return get_mock_job_match(role="Target Role")

        result: JobMatchSchema = generate_structured_data(
            prompt=prompt,
            schema_cls=JobMatchSchema,
            system_instruction=system_instruction,
            mock_fallback_fn=fallback
        )
        return result.model_dump()
