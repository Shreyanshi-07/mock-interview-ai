"""Service layer for evaluating resumes against ATS benchmarks using Gemini AI."""

import logging
from typing import Any

from app.services.llm_service import generate_structured_data, get_mock_resume_analysis
from app.services.schemas import ResumeAnalysisSchema

logger = logging.getLogger(__name__)


class ResumeAnalyzerService:
    @staticmethod
    def analyze_resume(resume_text: str) -> dict[str, Any]:
        """
        Analyze a candidate's resume and return a structured JSON evaluation.
        Falls back to a high-quality mock evaluation if offline or on API failure.
        """
        sanitized_text = resume_text.replace("<", "&lt;").replace(">", "&gt;")[:4000]

        prompt = f"""You are an expert ATS (Applicant Tracking System) parser and senior technical recruiter.
Analyze the following resume and provide a structured assessment:

<resume_text>
{sanitized_text}
</resume_text>

Evaluate:
1. ATS score (0-100) based on parsing clarity, standard sections, and formatting.
2. Quality score (0-100) based on quantified impact, action verbs, and skill depth.
3. Detected technical and soft skills.
4. Missing skills standard for high-caliber engineering roles.
5. Grammar and formatting observations.
6. Strengths, weaknesses, and concrete rewritten bullet point recommendations."""

        system_instruction = "You are a professional ATS auditing system. Return structured assessment data strictly adhering to the schema."

        result: ResumeAnalysisSchema = generate_structured_data(
            prompt=prompt,
            schema_cls=ResumeAnalysisSchema,
            system_instruction=system_instruction,
            mock_fallback_fn=get_mock_resume_analysis
        )
        return result.model_dump()
