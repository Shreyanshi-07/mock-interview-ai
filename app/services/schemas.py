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

REQUIRED_FEEDBACK_STRING_FIELDS: tuple[str, ...] = (
    "summary",
    "interviewer_verdict",
    "better_strategy",
    "follow_up_question",
)
REQUIRED_FEEDBACK_LIST_FIELDS: tuple[str, ...] = (
    "strengths",
    "weaknesses",
    "improvements",
    "what_was_missing",
)


def validate_feedback_string(value: Any, *, field_name: str) -> str:
    """Strictly require a non-blank string (not literal 'None') without type coercion."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string; got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must not be blank.")
    if cleaned.lower() == "none":
        raise ValueError(f"{field_name} must not be the literal string 'None'.")
    return cleaned


def validate_feedback_string_list(value: Any, *, field_name: str) -> list[str]:
    """Strictly require a list of non-blank, non-'None' strings without coercion (empty list allowed)."""
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of strings; got {type(value).__name__}.")
    return [validate_feedback_string(item, field_name=f"{field_name}[{idx}]") for idx, item in enumerate(value)]


def validate_feedback_metadata(data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate all required structured feedback text and list fields without defaults or coercion."""
    if not isinstance(data, Mapping):
        raise ValueError(f"Feedback data must be a mapping; got {type(data).__name__}.")
    validated: dict[str, Any] = {}
    for key in REQUIRED_FEEDBACK_STRING_FIELDS:
        if key not in data:
            raise ValueError(f"Missing required feedback field: {key}.")
        validated[key] = validate_feedback_string(data[key], field_name=key)
    for key in REQUIRED_FEEDBACK_LIST_FIELDS:
        if key not in data:
            raise ValueError(f"Missing required feedback field: {key}.")
        validated[key] = validate_feedback_string_list(data[key], field_name=key)
    return validated


class QuestionGenerationResponse(BaseModel):
    """Gemini-facing structured response schema without server-controlled provenance fields."""
    questions: list[str] = Field(
        description="Distinct interview questions matching the requested interview mode and count."
    )
    rationales: list[str] | None = Field(
        default=None,
        description="Brief explanation of why each question was selected based on explicit document content or role criteria."
    )
    categories: list[str] | None = Field(
        default=None,
        description=(
            "Per-question category aligned 1:1 with questions. Must be one of: "
            "'document_grounded', 'hypothetical_extension', 'role_based_extension', "
            "or 'general_role_based'."
        ),
    )
    competencies: list[str] | None = Field(
        default=None,
        description=(
            "Per-question competency domain aligned 1:1 with questions. Must match the "
            "requested slot plan from: 'fundamentals', 'system_design', 'debugging_ops', "
            "'security', 'behavioral_scenario', or 'role_specific'."
        ),
    )
    difficulties: list[str] | None = Field(
        default=None,
        description=(
            "Per-question difficulty aligned 1:1 with questions. Must match the requested "
            "slot plan from: 'Beginner', 'Intermediate', or 'Advanced'."
        ),
    )


class QuestionList(QuestionGenerationResponse):
    """Application-level interview question list with server-assigned provenance metadata."""
    competencies: list[str | None] | None = Field(
        default=None,
        description=(
            "Per-question competency domain aligned 1:1 with questions, or None when "
            "no reliable competency exists (e.g., generic document-grounded fallbacks)."
        ),
    )
    difficulties: list[str | None] | None = Field(
        default=None,
        description=(
            "Per-question difficulty aligned 1:1 with questions, or None when "
            "no reliable difficulty calibration exists (e.g., generic document-grounded fallbacks)."
        ),
    )
    sources: list[str] | None = Field(
        default=None,
        description=(
            "Server-assigned per-question source aligned 1:1 with questions: "
            "'gemini', 'curated_bank', or 'document_grounded_fallback'."
        ),
    )
    question_ids: list[str | None] | None = Field(
        default=None,
        description="Server-assigned stable question bank ID when sourced from curated_bank, else None.",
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
    interviewer_verdict: str = Field(
        description="A 1-2 sentence candid interviewer verdict summarizing candidate depth and hire signal."
    )
    what_was_missing: list[str] = Field(
        description="Key technical details, trade-offs, or edge cases that were missing from the candidate's response."
    )
    better_strategy: str = Field(
        description="Actionable advice on how to formulate an ideal 10/10 answer for this specific question."
    )
    follow_up_question: str = Field(
        description="A realistic technical drill-down or edge-case follow-up question the interviewer would ask next."
    )

    @field_validator(
        "summary",
        "interviewer_verdict",
        "better_strategy",
        "follow_up_question",
        mode="before",
    )
    @classmethod
    def _validate_required_string(cls, value: Any, info: ValidationInfo) -> str:
        """Reject null, non-string, and blank feedback strings."""
        return validate_feedback_string(value, field_name=info.field_name or "field")

    @field_validator(
        "strengths",
        "weaknesses",
        "improvements",
        "what_was_missing",
        mode="before",
    )
    @classmethod
    def _validate_string_list(cls, value: Any, info: ValidationInfo) -> list[str]:
        """Reject null, non-list, and non-string/blank elements while allowing empty lists."""
        return validate_feedback_string_list(value, field_name=info.field_name or "field")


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
