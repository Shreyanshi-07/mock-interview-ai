"""Centralized, resilient LLM service for Gemini AI interactions with fallback mock generators."""

import logging
import os
import random
from collections.abc import Sequence
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

from app.data.question_bank import select_questions_from_bank
from app.services.document_grounding_service import (
    INTERVIEW_MODE_GENERAL_ROLE,
    INTERVIEW_MODE_MIXED,
    INTERVIEW_MODE_PROJECT_GROUNDED,
    QUESTION_CATEGORY_DOCUMENT_GROUNDED,
    QUESTION_CATEGORY_GENERAL_ROLE,
    QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
    QUESTION_CATEGORY_ROLE_EXTENSION,
    build_document_grounded_fallback_items,
    extract_document_context,
    is_role_based_extension,
    validate_question_grounding,
)
from app.services.schemas import (
    JobMatchSchema,
    QuestionList,
    RecruiterSimulationSchema,
    ResumeAnalysisSchema,
    RoadmapSchema,
    RoadmapWeekSchema,
    STARCoachSchema,
)
from app.services.scoring_service import compute_star_overall_score

load_dotenv()
logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

MODEL_ID = "gemini-3.5-flash-lite"
GEMINI_TIMEOUT_MS = 30_000  # 30 seconds (google-genai HttpOptions.timeout is in ms)
QUESTION_SOURCE_GEMINI = "gemini"
QUESTION_SOURCE_CURATED_BANK = "curated_bank"
api_key = os.getenv("GEMINI_API_KEY", "").strip()

# Check if mock mode is explicitly set or if key is missing/placeholder
USE_MOCK_DATA = (
    os.getenv("USE_MOCK_DATA", "False").lower() == "true" or
    not api_key or
    "your_gemini" in api_key.lower() or
    len(api_key) < 20
)

client: genai.Client | None = None

if not USE_MOCK_DATA:
    try:
        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS),
        )
    except Exception as e:
        logger.warning(f"Failed to initialize Gemini Client: {e}. Defaulting to mock mode.")
        USE_MOCK_DATA = True


def _sanitize_prompt_text(value: str | None, *, max_len: int) -> str:
    """Neutralize XML tag breakouts and cap prompt-interpolated field length."""
    if not isinstance(value, str):
        return ""
    return value.replace("<", "&lt;").replace(">", "&gt;")[:max_len]


def is_live_client_ready() -> bool:
    """Return True if a live Gemini client is configured and available."""
    return client is not None and not USE_MOCK_DATA


# ── Structured Fallback Mock Data Providers ───────────────────────────────────

def get_mock_questions(
    role: str,
    skills: list[str],
    difficulty: str,
    *,
    exclude_questions: Sequence[str] | None = None,
    exclude_question_ids: Sequence[str] | None = None,
    rng: random.Random | None = None,
) -> QuestionList:
    """Select five balanced, randomized questions from the curated role-aware bank."""
    selected = select_questions_from_bank(
        role=role,
        difficulty=difficulty,
        skills=skills,
        count=5,
        exclude_questions=exclude_questions,
        exclude_question_ids=exclude_question_ids,
        rng=rng,
    )
    return QuestionList(
        questions=[q.text for q in selected],
        rationales=[q.rationale for q in selected],
        categories=[QUESTION_CATEGORY_GENERAL_ROLE] * len(selected),
    )


def get_mock_resume_analysis() -> ResumeAnalysisSchema:
    """Return deterministic mock ATS resume analysis."""
    return ResumeAnalysisSchema(
        ats_score=84.0,
        quality_score=88.0,
        technical_skills=["Python", "PostgreSQL", "Docker", "FastAPI", "Git", "REST APIs"],
        soft_skills=["Team Collaboration", "System Design", "Agile Development"],
        missing_skills=["Kubernetes", "GraphQL", "Redis Caching", "CI/CD Pipeline Design"],
        grammar_issues=["Minor: ensure consistent past tense across all prior job bullet points."],
        formatting_issues=["Ensure 1-inch margins and standard section headers (Experience, Education, Skills) for ATS parsing."],
        strengths=["Clear technical stack definitions", "Good architectural project descriptions"],
        weaknesses=["Some bullets lack quantifiable metric impact (e.g. % performance increase, scale of users)."],
        prioritized_improvements=[
            "Quantify project achievements with specific latency reductions or user scale numbers.",
            "Add a dedicated Cloud & DevOps section highlighting containerization experience.",
            "Ensure bullet points start with strong action verbs (Architected, Engineered, Optimized)."
        ],
        rewritten_bullet_suggestions=[
            "Before: 'Worked on database queries to make them faster.' -> After: 'Optimized PostgreSQL queries and indexing strategies, reducing median API endpoint latency by 42% for 50k+ daily active users.'"
        ]
    )


def get_mock_job_match(role: str) -> JobMatchSchema:
    """Return deterministic mock Job Match analysis."""
    return JobMatchSchema(
        match_percentage=82.0,
        missing_skills=["Kubernetes", "Kafka", "Prometheus/Grafana"],
        missing_keywords=["High Availability", "Distributed Tracing", "Microservices Architecture"],
        missing_technologies=["Redis", "AWS Lambda", "Terraform"],
        missing_certifications=["AWS Certified Solutions Architect (Recommended, not mandatory)"],
        resume_improvements=[
            "Highlight distributed systems and caching mechanisms in your primary backend project.",
            "Incorporate monitoring and observability metrics in your experience summaries."
        ],
        interview_readiness_score=85.0,
        recommended_topics=[
            "Distributed Caching Strategies (Redis / Memcached)",
            "Event-Driven Architecture with Message Queues",
            "Database Sharding and Replication"
        ]
    )


def get_mock_roadmap(role: str) -> RoadmapSchema:
    """Return deterministic mock 4-week study roadmap."""
    return RoadmapSchema(
        role=role or "Software Engineer",
        weeks=[
            RoadmapWeekSchema(
                week=1,
                title="Data Structures, Algorithms & Concurrency",
                topics=["Hash Tables & Trees", "Graph Traversals (BFS/DFS)", "Thread Safety & Locks"],
                resources=["NeetCode 150", "Grokking the Coding Interview"],
                practice_suggestions=["Solve 10 medium LeetCode problems on Trees & Graphs", "Implement a thread-safe connection pool in Python"],
                priority="High",
                estimated_hours=12
            ),
            RoadmapWeekSchema(
                week=2,
                title="System Design & Scalable Architecture",
                topics=["Database Indexing & Partitioning", "Caching (Cache-Aside, Write-Through)", "Load Balancing & CDNs"],
                resources=["System Design Interview by Alex Xu", "Designing Data-Intensive Applications (DDIA)"],
                practice_suggestions=["Design a URL shortener with rate limiting", "Design a real-time notification system"],
                priority="High",
                estimated_hours=15
            ),
            RoadmapWeekSchema(
                week=3,
                title="Microservices, API Design & Security",
                topics=["REST vs gRPC Tradeoffs", "OAuth2 & JWT Security", "Circuit Breakers & Retries"],
                resources=["Building Microservices by Sam Newman", "OWASP API Top 10"],
                practice_suggestions=["Build a rate-limited REST API in FastAPI with JWT authentication"],
                priority="Medium",
                estimated_hours=10
            ),
            RoadmapWeekSchema(
                week=4,
                title="Behavioral STAR Practice & Mock Screenings",
                topics=["STAR Story Matrix Formulation", "Handling Failure & Conflicts", "Executive Communication"],
                resources=["The STAR Method Guide", "Tech Interview Handbook"],
                practice_suggestions=["Record 5 STAR behavioral answers with timer", "Complete 2 end-to-end mock interview loops"],
                priority="Low",
                estimated_hours=8
            )
        ]
    )


def get_mock_recruiter_simulation(role: str) -> RecruiterSimulationSchema:
    """Return deterministic mock Recruiter simulation result."""
    return RecruiterSimulationSchema(
        decision="Hire",
        confidence=86,
        strengths=["Strong core CS fundamentals", "Clear articulation of trade-offs", "Structured problem-solving approach"],
        concerns=["Could provide deeper examples of production edge-case mitigations"],
        missing_skills=["Advanced Distributed Caching", "Cloud Infrastructure Provisioning"],
        recruiter_notes="Candidate demonstrated solid technical depth and structured communication. Ready for the next technical loop with a recommendation for Senior/Mid tier.",
        next_round="System Design Deep-Dive & Executive Bar Raiser",
        salary_estimate="$125,000 - $155,000 + Equity"
    )


def get_mock_star_evaluation() -> STARCoachSchema:
    """Return deterministic mock STAR Coach assessment."""
    situation_score = 8
    task_score = 7
    action_score = 9
    result_score = 8
    overall_score = int(
        compute_star_overall_score(
            situation_score,
            task_score,
            action_score,
            result_score,
        )
    )
    return STARCoachSchema(
        situation_score=situation_score,
        task_score=task_score,
        action_score=action_score,
        result_score=result_score,
        overall_score=overall_score,
        situation_feedback="Clear context setting with specific constraints and timeline mentioned.",
        task_feedback="Good description of personal ownership vs team responsibility.",
        action_feedback="Excellent technical breakdown of the step-by-step actions taken.",
        result_feedback="Measurable outcomes provided. Adding exact percentage gains would elevate it to 10/10.",
        missing_sections=[],
        rewritten_star_response=(
            "**Situation:** During our Q3 release, our primary payment gateway experienced sudden 35% error spikes under 10k requests/min peak traffic.\n\n"
            "**Task:** As lead backend engineer, I was responsible for diagnosing the bottleneck and restoring 99.99% availability without transactional data loss.\n\n"
            "**Action:** I analyzed distributed APM traces, identified a database connection pool exhaustion issue, implemented an asynchronous Redis queue buffer with exponential backoff retries, and added circuit breaking.\n\n"
            "**Result:** Reduced error rates to 0.01%, processed the backlogged 45,000 transactions with zero data loss, and saved approximately $80,000 in prevented checkout churn."
        ),
        key_improvements=[
            "Lead directly with the business stakes and metric impact.",
            "Clearly distinguish your individual technical contribution from the broader team.",
            "Explicitly quantify the before/after performance improvements."
        ]
    )


# ── Generic Structured Generation Handler ──────────────────────────────────────

def generate_structured_data(
    prompt: str,
    schema_cls: type[T],
    system_instruction: str | None = None,
    mock_fallback_fn = None
) -> T:
    """
    Safely generate structured data using Gemini with fallback to mock data on any failure.
    """
    if is_live_client_ready():
        try:
            config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema_cls,
                system_instruction=system_instruction
            )
            response = client.models.generate_content(
                model=MODEL_ID,
                contents=prompt,
                config=config
            )
            if response.text:
                return schema_cls.model_validate_json(response.text)
        except (ValidationError, ValueError) as exc:
            logger.warning(
                "Gemini structured output failed validation for %s (%s: %s). "
                "Falling back to structured mock data.",
                schema_cls.__name__,
                type(exc).__name__,
                exc,
            )
        except Exception as exc:
            logger.warning(
                "Gemini API/transport error for %s (%s: %s). "
                "Falling back to structured mock data.",
                schema_cls.__name__,
                type(exc).__name__,
                exc,
            )

    if mock_fallback_fn:
        return mock_fallback_fn()
    raise RuntimeError(f"Failed to generate structured data for schema {schema_cls.__name__} and no mock fallback provided.")


# ── Question Generation Implementation ─────────────────────────────────────────

def generate_interview_questions_with_provenance(
    role: str,
    skills: list[str],
    difficulty: str,
    resume_text: str = "",
    *,
    interview_mode: str = INTERVIEW_MODE_PROJECT_GROUNDED,
    exclude_questions: Sequence[str] | None = None,
    exclude_question_ids: Sequence[str] | None = None,
    rng: random.Random | None = None,
) -> tuple[QuestionList, str]:
    """Generate tailored interview questions along with source provenance and categories.

    Returns ``(question_list, source)`` where ``source`` is
    ``QUESTION_SOURCE_GEMINI`` or ``QUESTION_SOURCE_CURATED_BANK``.
    """
    has_document = bool(isinstance(resume_text, str) and resume_text.strip())
    effective_mode = (
        interview_mode
        if has_document
        else INTERVIEW_MODE_GENERAL_ROLE
    )
    clean_resume = _sanitize_prompt_text(resume_text, max_len=6000) if has_document else ""
    clean_role = _sanitize_prompt_text(role, max_len=200) or "Software Engineer"
    clean_difficulty = _sanitize_prompt_text(difficulty, max_len=50) or "Intermediate"
    clean_skills = [
        cleaned
        for s in (skills or [])[:40]
        if (cleaned := _sanitize_prompt_text(s, max_len=80).strip())
    ]

    doc_context = extract_document_context(clean_resume, extra_skills=clean_skills) if has_document else None

    if effective_mode == INTERVIEW_MODE_PROJECT_GROUNDED and doc_context is not None:
        mode_instructions = """INTERVIEW MODE: Project / Document-Grounded ONLY.
- Generate up to 5 distinct questions anchored strictly to explicit facts in the document context below.
- Use category 'document_grounded' for questions testing documented components, design decisions, algorithms, metrics, or limitations.
- Use category 'hypothetical_extension' ONLY for document-only hypothetical extensions building directly on documented features WITHOUT introducing undocumented technologies or protocols from the Target Role (for example, do NOT introduce HTTP, REST APIs, web services, Docker, or Kubernetes unless they appear in the document).
- Rationales MUST cite explicit content from the uploaded document only — never the role profile.
- FORBIDDEN: 'general_role_based', 'role_based_extension', unrelated DSA (BFS, DFS, hash maps, dynamic programming, trees), undocumented technologies presented as existing implementations, or invented AI/ML models/dashboards not explicitly in the document."""
        context_block = f"Structured Document Context:\n{doc_context.to_prompt_summary()}\n"
        rationale_rule = (
            "Each 'rationale' must be a concise 1-sentence reason grounded EXCLUSIVELY "
            "in explicit content from the uploaded document."
        )
        detected_tech_display = (
            ", ".join(doc_context.technologies + doc_context.components)
            if (doc_context.technologies or doc_context.components)
            else "Use only technologies and components explicitly stated in the document"
        )
        role_header = f"Reference Audience Label (do NOT import role-only technologies): {clean_role}"
    elif effective_mode == INTERVIEW_MODE_MIXED and doc_context is not None:
        mode_instructions = f"""INTERVIEW MODE: Mixed (Document + General Role).
- Include a mix of:
  - 'document_grounded': explicit facts from the uploaded document.
  - 'hypothetical_extension': document-only hypothetical extensions using documented concepts.
  - 'role_based_extension': hypothetical questions wrapping or extending a documented concept with a technology/protocol from the {clean_role} role profile not in the document (e.g., HTTP web service wrapper).
  - 'general_role_based': standalone {clean_difficulty} {clean_role} questions.
- Never present an undocumented technology, AI model, or dashboard as an existing project implementation.
- Label each question accurately in 'categories' so document and role provenance stay distinguishable."""
        context_block = f"Structured Document Context:\n{doc_context.to_prompt_summary()}\n"
        rationale_rule = (
            "Each 'rationale' must clearly state whether the question comes from the "
            "uploaded document, the role profile, or both."
        )
        detected_tech_display = (
            ", ".join(doc_context.technologies + doc_context.components)
            if (doc_context.technologies or doc_context.components)
            else (", ".join(clean_skills) if clean_skills else "Use concepts from document and target role")
        )
        role_header = f"Candidate Target Role: {clean_role}"
    else:
        mode_instructions = f"""INTERVIEW MODE: General Role-Based.
- Generate 5 distinct general interview questions for a {clean_difficulty} {clean_role}.
- Label each question as 'general_role_based' in 'categories'. Never misrepresent them as 'document_grounded'."""
        context_block = ""
        rationale_rule = "Each 'rationale' must be a concise 1-sentence reason grounded in the target role criterion."
        detected_tech_display = ", ".join(clean_skills) if clean_skills else "General role competencies"
        role_header = f"Candidate Target Role: {clean_role}"

    prompt = f"""You are a principal technical hiring manager conducting a technical screening interview.

{role_header}
Interview Difficulty: {clean_difficulty}
Explicitly Detected Skills / Components: {detected_tech_display}

{context_block}
Candidate Resume / Project Document Excerpt:
<candidate_resume>
{clean_resume if clean_resume else "No document text provided. Target standard core role competencies."}
</candidate_resume>

{mode_instructions}

OUTPUT REQUIREMENTS:
1. Return 'questions', 'rationales', and 'categories' aligned 1:1 by index.
2. Allowed 'categories' values: 'document_grounded', 'hypothetical_extension', 'role_based_extension', 'general_role_based'.
3. {rationale_rule}
4. Do NOT invent undocumented technologies, AI/ML models, dashboards, metrics, or features as existing implementations."""

    system_instruction = (
        "You are an expert technical interviewer. Stick strictly to explicit document facts "
        "when generating document-grounded questions, clearly frame extensions as hypothetical, "
        "and conform strictly to the JSON schema."
    )

    used_fallback = False

    def fallback() -> QuestionList:
        nonlocal used_fallback
        used_fallback = True
        if effective_mode == INTERVIEW_MODE_PROJECT_GROUNDED and doc_context is not None:
            doc_items = build_document_grounded_fallback_items(
                doc_context,
                count=5,
                exclude_questions=exclude_questions or (),
            )
            if doc_items:
                return QuestionList(
                    questions=[q for q, _, _ in doc_items],
                    rationales=[r for _, r, _ in doc_items],
                    categories=[c for _, _, c in doc_items],
                )
        if effective_mode == INTERVIEW_MODE_MIXED and doc_context is not None:
            doc_items = build_document_grounded_fallback_items(
                doc_context,
                count=3,
                exclude_questions=exclude_questions or (),
            )
            bank_q = get_mock_questions(
                role=role,
                skills=skills,
                difficulty=difficulty,
                exclude_questions=list(exclude_questions or ()) + [q for q, _, _ in doc_items],
                exclude_question_ids=exclude_question_ids,
                rng=rng,
            )
            qs = [q for q, _, _ in doc_items]
            rs = [r for _, r, _ in doc_items]
            cs = [c for _, _, c in doc_items]
            for idx, bq in enumerate(bank_q.questions):
                if len(qs) >= 5:
                    break
                qs.append(bq)
                rs.append(bank_q.rationales[idx] if bank_q.rationales and idx < len(bank_q.rationales) else f"General {clean_role} question.")
                cs.append(QUESTION_CATEGORY_GENERAL_ROLE)
            return QuestionList(questions=qs, rationales=rs, categories=cs)
        return get_mock_questions(
            role=role,
            skills=skills,
            difficulty=difficulty,
            exclude_questions=exclude_questions,
            exclude_question_ids=exclude_question_ids,
            rng=rng,
        )

    result = generate_structured_data(
        prompt=prompt,
        schema_cls=QuestionList,
        system_instruction=system_instruction,
        mock_fallback_fn=fallback
    )

    # Ensure rationales/categories align with questions
    raw_questions = list(result.questions or [])
    raw_rationales = list(result.rationales or [])
    raw_categories = list(result.categories or [])
    default_category = (
        QUESTION_CATEGORY_GENERAL_ROLE
        if effective_mode == INTERVIEW_MODE_GENERAL_ROLE
        else QUESTION_CATEGORY_DOCUMENT_GROUNDED
    )

    # Validate grounding when a document is provided and Gemini returned the items.
    if (
        has_document
        and doc_context is not None
        and not used_fallback
        and effective_mode in (INTERVIEW_MODE_PROJECT_GROUNDED, INTERVIEW_MODE_MIXED)
    ):
        accepted_q: list[str] = []
        accepted_r: list[str] = []
        accepted_c: list[str] = []
        for idx, q_text in enumerate(raw_questions):
            r_text = (
                raw_rationales[idx]
                if idx < len(raw_rationales) and isinstance(raw_rationales[idx], str) and raw_rationales[idx].strip()
                else f"Grounded in uploaded document for {clean_role}."
            )
            cat = raw_categories[idx] if idx < len(raw_categories) else default_category
            # In mixed mode, reclassify hypotheticals that pull undocumented role tech or role rationales
            if (
                effective_mode == INTERVIEW_MODE_MIXED
                and cat == QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION
                and isinstance(q_text, str)
            ):
                is_role_ext, _leaked = is_role_based_extension(
                    q_text,
                    doc_context,
                    rationale=r_text,
                    role_skills=clean_skills,
                )
                if is_role_ext:
                    cat = QUESTION_CATEGORY_ROLE_EXTENSION

            ok, reason = validate_question_grounding(
                q_text,
                cat,
                doc_context,
                interview_mode=effective_mode,
                existing_questions=accepted_q,
                rationale=r_text,
                role_skills=clean_skills,
            )
            if ok:
                accepted_q.append(q_text.strip())
                accepted_r.append(r_text.strip())
                accepted_c.append(cat)
            else:
                logger.warning(
                    "Rejected generated question %d (%s): %s",
                    idx + 1,
                    cat,
                    reason,
                )

        # Backfill rejected slots ONLY with grounded document items (never sacrifice relevance)
        if len(accepted_q) < 5 and effective_mode in (INTERVIEW_MODE_PROJECT_GROUNDED, INTERVIEW_MODE_MIXED):
            needed = 5 - len(accepted_q)
            backfill = build_document_grounded_fallback_items(
                doc_context,
                count=needed,
                exclude_questions=list(exclude_questions or ()) + accepted_q,
            )
            for q_text, r_text, cat in backfill:
                accepted_q.append(q_text)
                accepted_r.append(r_text)
                accepted_c.append(cat)

        result = QuestionList(
            questions=accepted_q[:5],
            rationales=accepted_r[:5],
            categories=accepted_c[:5],
        )
    else:
        # Ensure rationales and categories are aligned for general mode or fallback results
        if len(raw_rationales) < len(raw_questions):
            raw_rationales = [
                f"Assessing {clean_role} competencies and experience claims."
            ] * len(raw_questions)
        if len(raw_categories) < len(raw_questions):
            raw_categories = [default_category] * len(raw_questions)
        result = QuestionList(
            questions=raw_questions[:5],
            rationales=raw_rationales[:5],
            categories=raw_categories[:5],
        )

    source = QUESTION_SOURCE_CURATED_BANK if used_fallback else QUESTION_SOURCE_GEMINI
    return result, source


def generate_interview_questions_with_metadata(
    role: str,
    skills: list[str],
    difficulty: str,
    resume_text: str = "",
    *,
    interview_mode: str = INTERVIEW_MODE_PROJECT_GROUNDED,
    exclude_questions: Sequence[str] | None = None,
    exclude_question_ids: Sequence[str] | None = None,
    rng: random.Random | None = None,
) -> QuestionList:
    """
    Generate tailored interview questions with rationales grounded in candidate resume and skills.
    """
    result, _source = generate_interview_questions_with_provenance(
        role=role,
        skills=skills,
        difficulty=difficulty,
        resume_text=resume_text,
        interview_mode=interview_mode,
        exclude_questions=exclude_questions,
        exclude_question_ids=exclude_question_ids,
        rng=rng,
    )
    return result


def generate_with_gemini(
    role: str,
    skills: list[str],
    difficulty: str,
    resume_text: str = "",
    *,
    interview_mode: str = INTERVIEW_MODE_PROJECT_GROUNDED,
) -> list[str]:
    """
    Generate tailored interview questions list (backward compatibility wrapper).
    """
    q_list = generate_interview_questions_with_metadata(
        role=role,
        skills=skills,
        difficulty=difficulty,
        resume_text=resume_text,
        interview_mode=interview_mode,
    )
    return q_list.questions[:5]


def generate_interview_questions(
    resume_text: str,
    role: str,
    skills: list[str],
    difficulty: str,
    *,
    interview_mode: str = INTERVIEW_MODE_PROJECT_GROUNDED,
) -> list[str]:
    """
    Generate grounded interview questions using Gemini AI or fallback to mock questions.
    """
    return generate_with_gemini(
        role=role,
        skills=skills,
        difficulty=difficulty,
        resume_text=resume_text,
        interview_mode=interview_mode,
    )
