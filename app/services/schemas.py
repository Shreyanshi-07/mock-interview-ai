"""Pydantic schemas for structured Gemini outputs across all AI services."""

from collections.abc import Mapping
from decimal import Decimal
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    Field,
    ValidationInfo,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from app.services.scoring_service import compute_star_overall_score, validate_score

# Keep Decimal as the runtime validated type while exposing a strict numeric
# JSON schema (without anyOf string fallback) to Gemini structured outputs.
CanonicalScore = Annotated[Decimal, WithJsonSchema({"type": "number"})]


class QuestionList(BaseModel):
    """Schema representing generated interview questions tailored to role, skills, and resume."""
    questions: list[str] = Field(
        description="A list of exactly 5 interview questions targeting candidate skills, resume claims, and target role."
    )
    rationales: list[str] | None = Field(
        default=None,
        description="Brief explanation of why each question was selected based on the candidate's resume/skills."
    )


class FeedbackReport(BaseModel):
    """Schema representing structured interview feedback and scores across 5 competencies."""
    technical_score: CanonicalScore = Field(
        description="Score for technical accuracy and depth from 0 to 10."
    )
    communication_score: CanonicalScore = Field(
        description="Score for explanation clarity, structure, and professional language from 0 to 10."
    )
    problem_solving: CanonicalScore = Field(
        description="Score for analytical reasoning, structural explanation, and logic from 0 to 10."
    )
    confidence: CanonicalScore = Field(
        description="Score for candidate confidence and assertiveness from 0 to 10."
    )
    relevance_score: CanonicalScore = Field(
        description="Score for how directly the answer addresses the question asked from 0 to 10. Completely unrelated answers must score 0 to 2."
    )

    @field_validator(
        "technical_score",
        "communication_score",
        "problem_solving",
        "confidence",
        "relevance_score",
        mode="before",
    )
    @classmethod
    def _validate_dimension_score(cls, value: Any, info: ValidationInfo) -> Decimal:
        """Strictly validate, clamp to [0, 10], and quantize to 2 decimal places."""
        return validate_score(value, field_name=info.field_name or "score")
    summary: str = Field(
        description="A concise summary of the candidate's answer, highlighting strengths and improvements."
    )
    strengths: list[str] = Field(
        description="List of positive aspects identified in the candidate's answer (What You Did Well)."
    )
    weaknesses: list[str] = Field(
        description="List of negative aspects, gaps, or security issues in the candidate's answer."
    )
    improvements: list[str] = Field(
        description="List of actionable suggestions for the candidate to improve their answer."
    )
    interviewer_verdict: str | None = Field(
        default="Solid attempt with constructive growth areas.",
        description="A 1-2 sentence candid interviewer verdict summarizing candidate depth and hire signal."
    )
    what_was_missing: list[str] | None = Field(
        default_factory=list,
        description="Key technical details, trade-offs, or edge cases that were missing from the candidate's response."
    )
    better_strategy: str | None = Field(
        default="Structure the answer using an architectural overview followed by specific trade-offs and concrete examples.",
        description="Actionable advice on how to formulate an ideal 10/10 answer for this specific question."
    )
    follow_up_question: str | None = Field(
        default="How would your approach change if data volume or concurrency increased by an order of magnitude?",
        description="A realistic technical drill-down or edge-case follow-up question the interviewer would ask next."
    )


class ResumeAnalysisSchema(BaseModel):
    """Schema representing an ATS resume analysis."""
    ats_score: float = Field(description="ATS compatibility score from 0 to 100.")
    quality_score: float = Field(description="Overall resume quality score from 0 to 100.")
    technical_skills: list[str] = Field(description="Detected technical skills.")
    soft_skills: list[str] = Field(description="Detected soft skills.")
    missing_skills: list[str] = Field(description="Key skills missing for standard technical roles.")
    grammar_issues: list[str] = Field(description="Detected grammatical or clarity issues.")
    formatting_issues: list[str] = Field(description="Detected layout or formatting improvements.")
    strengths: list[str] = Field(description="Highlights of the candidate's experience.")
    weaknesses: list[str] = Field(description="Areas where the resume lacks impact or quantification.")
    prioritized_improvements: list[str] = Field(description="Top prioritized recommendations.")
    rewritten_bullet_suggestions: list[str] = Field(description="Examples of stronger rewritten bullet points.")


class JobMatchSchema(BaseModel):
    """Schema representing a job description vs. resume match analysis."""
    match_percentage: float = Field(description="Job match percentage from 0 to 100.")
    missing_skills: list[str] = Field(description="Skills required by the job but missing on the resume.")
    missing_keywords: list[str] = Field(description="ATS keywords to add.")
    missing_technologies: list[str] = Field(description="Specific tools/tech stacks missing.")
    missing_certifications: list[str] = Field(description="Recommended certifications or qualifications.")
    resume_improvements: list[str] = Field(description="Concrete suggestions to tailor the resume.")
    interview_readiness_score: float = Field(description="Readiness score from 0 to 100.")
    recommended_topics: list[str] = Field(description="Topics the candidate should study before an interview.")


class RoadmapWeekSchema(BaseModel):
    """Schema representing a single week plan in the learning roadmap."""
    week: int = Field(description="Week number (1 to 4).")
    title: str = Field(description="Theme or focus area of the week.")
    topics: list[str] = Field(description="Concrete technical topics to master.")
    resources: list[str] = Field(description="Real, well-known learning resources or references.")
    practice_suggestions: list[str] = Field(description="Hands-on coding challenges or projects.")
    priority: str = Field(description="'High', 'Medium', or 'Low'.")
    estimated_hours: int = Field(description="Estimated study hours for the week.")


class RoadmapSchema(BaseModel):
    """Schema representing a personalized 4-week study roadmap."""
    role: str = Field(description="Target role.")
    weeks: list[RoadmapWeekSchema] = Field(description="List of 4 weekly study plans.")


class RecruiterSimulationSchema(BaseModel):
    """Schema representing a simulated recruiter hiring committee decision."""
    decision: str = Field(description="'Hire', 'Maybe', or 'Reject'.")
    confidence: int = Field(description="Recruiter confidence percentage from 0 to 100.")
    strengths: list[str] = Field(description="Observed candidate strengths.")
    concerns: list[str] = Field(description="Observed candidate concerns or risks.")
    missing_skills: list[str] = Field(description="Skills candidate must develop for the role.")
    recruiter_notes: str = Field(description="Candid 2-3 sentence hiring committee notes.")
    next_round: str = Field(description="Recommended next stage or loop.")
    salary_estimate: str = Field(description="Realistic annual salary range string.")


class STARCoachResponseSchema(BaseModel):
    """Gemini-facing STAR evaluation schema without an LLM-calculated overall score."""
    situation_score: CanonicalScore = Field(description="Situation score from 0 to 10.")
    task_score: CanonicalScore = Field(description="Task score from 0 to 10.")
    action_score: CanonicalScore = Field(description="Action score from 0 to 10.")
    result_score: CanonicalScore = Field(description="Result score from 0 to 10.")
    situation_feedback: str = Field(description="Constructive critique of Situation.")
    task_feedback: str = Field(description="Constructive critique of Task.")
    action_feedback: str = Field(description="Constructive critique of Action.")
    result_feedback: str = Field(description="Constructive critique of Result.")
    missing_sections: list[str] = Field(description="Missing STAR components (scoring < 3).")
    rewritten_star_response: str = Field(description="Polished model STAR rewrite.")
    key_improvements: list[str] = Field(description="3-5 actionable improvement bullets.")

    @field_validator(
        "situation_score",
        "task_score",
        "action_score",
        "result_score",
        mode="before",
    )
    @classmethod
    def _validate_component_score(cls, value: Any, info: ValidationInfo) -> Decimal:
        """Strictly validate, clamp to [0, 10], and quantize to 2 decimal places."""
        return validate_score(value, field_name=info.field_name or "score")


class STARCoachSchema(STARCoachResponseSchema):
    """Canonical STAR evaluation with overall_score computed deterministically in Python."""
    overall_score: int = Field(
        default=0,
        description="Deterministic weighted overall score (0 to 10) computed in Python.",
    )

    @model_validator(mode="before")
    @classmethod
    def _ignore_untrusted_overall_score(cls, data: Any) -> Any:
        """Discard any supplied overall_score so LLM output can never override Python."""
        if isinstance(data, Mapping) and "overall_score" in data:
            cleaned = dict(data)
            cleaned.pop("overall_score", None)
            return cleaned
        return data

    @model_validator(mode="after")
    def _compute_overall_score(self) -> "STARCoachSchema":
        """Compute authoritative integer overall_score using the canonical formula."""
        self.overall_score = int(
            compute_star_overall_score(
                self.situation_score,
                self.task_score,
                self.action_score,
                self.result_score,
            )
        )
        return self
