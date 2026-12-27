"""Centralized, resilient LLM service for Gemini AI interactions with fallback mock generators."""

import logging
import os
from typing import TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, ValidationError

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

MODEL_ID = "gemini-2.5-flash"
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
        client = genai.Client(api_key=api_key)
    except Exception as e:
        logger.warning(f"Failed to initialize Gemini Client: {e}. Defaulting to mock mode.")
        USE_MOCK_DATA = True


def is_live_client_ready() -> bool:
    """Return True if a live Gemini client is configured and available."""
    return client is not None and not USE_MOCK_DATA


# ── Structured Fallback Mock Data Providers ───────────────────────────────────

def get_mock_questions(role: str, skills: list[str], difficulty: str) -> QuestionList:
    """Generate deterministic, high-quality mock interview questions based on role and skills."""
    skill_set = {s.lower() for s in skills}
    questions = []
    rationales = []

    if "python" in skill_set or "backend" in role.lower():
        questions.append("Can you explain how Python handles memory management, reference counting, and the role of the GIL in multithreading?")
        rationales.append("Targeting core backend runtime internals and concurrency foundations.")
        questions.append("How do you design a database schema with indexing strategies for high-concurrency read/write operations?")
        rationales.append("Evaluating data modeling depth and performance optimization under scale.")
    elif "react" in skill_set or "frontend" in role.lower():
        questions.append("Explain the virtual DOM diffing algorithm in React and when you would use useMemo vs useCallback.")
        rationales.append("Assessing component rendering optimization and client performance knowledge.")
        questions.append("How do you optimize Core Web Vitals and manage complex client-side state in production?")
        rationales.append("Probing real-world frontend architectural standards and user experience metrics.")
    elif "data" in role.lower() or "machine learning" in skill_set:
        questions.append("How do you handle severe class imbalance in classification models without overfitting?")
        rationales.append("Evaluating statistical validation and loss function customization.")
        questions.append("Explain the difference between bagging and boosting with real-world architectural tradeoffs.")
        rationales.append("Testing ensemble learning and algorithmic selection principles.")
    else:
        questions.append("Walk me through the architecture of the most challenging distributed system you designed.")
        rationales.append("Assessing high-level systems design, boundaries, and trade-off articulation.")
        questions.append("How do you ensure zero-downtime database migrations in a production deployment?")
        rationales.append("Evaluating operational maturity and continuous delivery reliability.")

    questions.append(f"For a {difficulty} {role}, how do you approach debugging intermittent latency spikes in production microservices?")
    rationales.append("Evaluating observability, distributed tracing, and root-cause analysis methodology.")

    questions.append("Describe a situation where you had to refactor a critical legacy component while maintaining continuous delivery.")
    rationales.append("Assessing software maintainability, risk mitigation, and automated regression testing.")

    questions.append("How do you evaluate security vulnerabilities (such as SQL injection, SSRF, or XSS) during peer code reviews?")
    rationales.append("Testing security mindset and defensive engineering best practices.")

    return QuestionList(
        questions=questions[:5],
        rationales=rationales[:5]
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

def generate_interview_questions_with_metadata(
    role: str,
    skills: list[str],
    difficulty: str,
    resume_text: str = ""
) -> QuestionList:
    """
    Generate tailored interview questions with rationales grounded in candidate resume and skills.
    """
    clean_resume = resume_text.replace("<", "&lt;").replace(">", "&gt;")[:2500] if resume_text else ""

    prompt = f"""You are a principal technical hiring manager conducting a technical screening interview.

Candidate Target Role: {role}
Interview Difficulty: {difficulty}
Detected Technical Skills: {', '.join(skills) if skills else 'General Computer Science'}

Candidate Resume Excerpt:
<candidate_resume>
{clean_resume if clean_resume else "No resume text provided. Target standard core role competencies."}
</candidate_resume>

INSTRUCTIONS:
1. Generate exactly 5 distinct, high-signal interview questions:
   - 2 questions must probe specific architecture, tools, or accomplishments mentioned in the candidate's resume/skills.
   - 2 questions must test core technical fundamentals, tradeoffs, and edge-case handling for a {difficulty} {role}.
   - 1 question must be a realistic behavioral or architectural scenario challenge.
2. For each question, provide a concise 1-sentence 'rationale' explaining why this question was selected based on the candidate's resume/skills.
3. Ensure questions are concise, professional, and clear."""

    system_instruction = "You are an expert technical interviewer. Return structured questions with rationales conforming strictly to the schema."

    def fallback():
        return get_mock_questions(role, skills, difficulty)

    result = generate_structured_data(
        prompt=prompt,
        schema_cls=QuestionList,
        system_instruction=system_instruction,
        mock_fallback_fn=fallback
    )

    # Ensure rationales are present
    if not result.rationales or len(result.rationales) < len(result.questions):
        result.rationales = [
            f"Assessing {role} competencies and experience claims."
        ] * len(result.questions)

    return result


def generate_with_gemini(
    role: str,
    skills: list[str],
    difficulty: str,
    resume_text: str = ""
) -> list[str]:
    """
    Generate tailored interview questions list (backward compatibility wrapper).
    """
    q_list = generate_interview_questions_with_metadata(
        role=role,
        skills=skills,
        difficulty=difficulty,
        resume_text=resume_text
    )
    return q_list.questions[:5]


def generate_interview_questions(
    resume_text: str,
    role: str,
    skills: list[str],
    difficulty: str
) -> list[str]:
    """
    Generate grounded interview questions using Gemini AI or fallback to mock questions.
    """
    return generate_with_gemini(
        role=role,
        skills=skills,
        difficulty=difficulty,
        resume_text=resume_text
    )
