"""Curated, role-aware technical interview question bank and balanced selection logic.

Covers all five ``INTERVIEW_ROLES`` across all three ``DIFFICULTY_LEVELS`` and
six distinct engineering competencies (90 unique questions total: 18 per role).
"""

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from app.constants import DIFFICULTY_LEVELS, INTERVIEW_ROLES

COMPETENCIES: tuple[str, ...] = (
    "fundamentals",
    "system_design",
    "debugging_ops",
    "security",
    "behavioral_scenario",
    "role_specific",
)

_DIFFICULTY_FALLBACK_ORDER: dict[str, tuple[str, ...]] = {
    "Beginner": ("Beginner", "Intermediate", "Advanced"),
    "Intermediate": ("Intermediate", "Beginner", "Advanced"),
    "Advanced": ("Advanced", "Intermediate", "Beginner"),
}

_NORMALIZE_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_NORMALIZE_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class BankQuestion:
    """Immutable curated interview question entry."""

    id: str
    role: str
    difficulty: str
    competency: str
    text: str
    rationale: str


def normalize_question_text(text: str) -> str:
    """Normalize question text for case-, punctuation-, and whitespace-insensitive matching."""
    if not isinstance(text, str):
        return ""
    lowered = text.lower()
    stripped = _NORMALIZE_NON_ALNUM_RE.sub(" ", lowered)
    return _NORMALIZE_SPACE_RE.sub(" ", stripped).strip()


def resolve_role(role: str | None, skills: Sequence[str] | None = None) -> str:
    """Map an input role (or alias/skills) onto one of the five canonical ``INTERVIEW_ROLES``."""
    raw = (role or "").strip()
    if raw in INTERVIEW_ROLES:
        return raw

    raw_lower = raw.lower()
    if any(tok in raw_lower for tok in ("front", "ui", "react", "angular", "vue")):
        return "Frontend Developer"
    if any(tok in raw_lower for tok in ("back", "api", "server", "platform")):
        return "Backend Developer"
    if any(tok in raw_lower for tok in ("ai", "ml", "machine learning", "deep learning", "llm", "nlp")):
        return "AI/ML Engineer"
    data_tokens = (
        "data analyst",
        "analytics",
        "bi ",
        "business intelligence",
        "data engineer",
        "data scientist",
        "data",
    )
    if any(tok in raw_lower for tok in data_tokens):
        return "Data Analyst"
    if raw_lower:
        return "Software Engineer"

    skill_text = " ".join(s.lower() for s in (skills or []))
    if any(tok in skill_text for tok in ("tensorflow", "pytorch", "machine learning", "deep learning")):
        return "AI/ML Engineer"
    if any(tok in skill_text for tok in ("pandas", "numpy", "data analysis", "tableau", "power bi")):
        return "Data Analyst"
    if any(tok in skill_text for tok in ("react", "html", "css", "javascript")):
        return "Frontend Developer"
    return "Software Engineer"


def resolve_difficulty(difficulty: str | None) -> str:
    """Normalize a difficulty label to one of the three canonical ``DIFFICULTY_LEVELS``."""
    raw = (difficulty or "").strip().lower()
    for level in DIFFICULTY_LEVELS:
        if raw == level.lower():
            return level
    return "Intermediate"


QUESTION_BANK: tuple[BankQuestion, ...] = (
    # ── Software Engineer (18) ───────────────────────────────────────────────
    BankQuestion(
        id="swe-fund-beg-01",
        role="Software Engineer",
        difficulty="Beginner",
        competency="fundamentals",
        text=(
            "When choosing between an array/list, a hash map, and a linked list, what time-complexity and memory "
            "trade-offs guide your decision?"
        ),
        rationale="Assesses foundational data structure selection and Big-O reasoning.",
    ),
    BankQuestion(
        id="swe-fund-int-01",
        role="Software Engineer",
        difficulty="Intermediate",
        competency="fundamentals",
        text=(
            "How do value semantics differ from reference semantics in memory, and how can accidental aliasing "
            "introduce subtle bugs?"
        ),
        rationale="Tests core memory model understanding and bug prevention.",
    ),
    BankQuestion(
        id="swe-fund-adv-01",
        role="Software Engineer",
        difficulty="Advanced",
        competency="fundamentals",
        text=(
            "Explain how lock-free data structures or compare-and-swap primitives avoid mutex contention, and "
            "describe the ABA problem."
        ),
        rationale="Evaluates advanced concurrency primitives and correctness hazards.",
    ),
    BankQuestion(
        id="swe-sys-beg-01",
        role="Software Engineer",
        difficulty="Beginner",
        competency="system_design",
        text=(
            "How would you design a simple URL shortener service, including the data model and how collisions are "
            "avoided?"
        ),
        rationale="Checks basic service decomposition and identifier generation.",
    ),
    BankQuestion(
        id="swe-sys-int-01",
        role="Software Engineer",
        difficulty="Intermediate",
        competency="system_design",
        text=(
            "Design a notification delivery system that supports email and push channels with retries and user "
            "preferences."
        ),
        rationale="Probes asynchronous architecture, failure handling, and extensibility.",
    ),
    BankQuestion(
        id="swe-sys-adv-01",
        role="Software Engineer",
        difficulty="Advanced",
        competency="system_design",
        text=(
            "How would you architect a distributed rate limiter across multiple regions while balancing accuracy, "
            "latency, and fault tolerance?"
        ),
        rationale="Evaluates distributed state trade-offs at high throughput.",
    ),
    BankQuestion(
        id="swe-dbg-beg-01",
        role="Software Engineer",
        difficulty="Beginner",
        competency="debugging_ops",
        text=(
            "Walk through how you isolate a bug that appears only with certain inputs using logging, unit tests, and "
            "a debugger."
        ),
        rationale="Tests structured root-cause investigation habits.",
    ),
    BankQuestion(
        id="swe-dbg-int-01",
        role="Software Engineer",
        difficulty="Intermediate",
        competency="debugging_ops",
        text=(
            "A production service shows steadily climbing memory usage until it restarts every 12 hours. How would "
            "you diagnose and fix it?"
        ),
        rationale="Assesses leak detection, profiling, and safe remediation.",
    ),
    BankQuestion(
        id="swe-dbg-adv-01",
        role="Software Engineer",
        difficulty="Advanced",
        competency="debugging_ops",
        text=(
            "An intermittent race condition appears only under peak production load. How do you reproduce, observe, "
            "and eliminate it without harming availability?"
        ),
        rationale="Probes concurrency debugging under strict reliability constraints.",
    ),
    BankQuestion(
        id="swe-sec-beg-01",
        role="Software Engineer",
        difficulty="Beginner",
        competency="security",
        text=(
            "Why should secrets like API keys never be hardcoded in source control, and what should you do if one is "
            "accidentally committed?"
        ),
        rationale="Verifies baseline credential hygiene and incident response.",
    ),
    BankQuestion(
        id="swe-sec-int-01",
        role="Software Engineer",
        difficulty="Intermediate",
        competency="security",
        text=(
            "What is the difference between authentication and authorization, and where do broken access-control bugs "
            "typically appear in code reviews?"
        ),
        rationale="Checks practical access-control modeling and review rigor.",
    ),
    BankQuestion(
        id="swe-sec-adv-01",
        role="Software Engineer",
        difficulty="Advanced",
        competency="security",
        text=(
            "How do you run threat modeling for a new external-facing feature, and how do supply-chain dependency "
            "risks factor into your design?"
        ),
        rationale="Tests proactive security engineering across design and build pipelines.",
    ),
    BankQuestion(
        id="swe-beh-beg-01",
        role="Software Engineer",
        difficulty="Beginner",
        competency="behavioral_scenario",
        text=(
            "Tell me about a time you received critical feedback on a pull request. How did you respond and what "
            "changed in your workflow?"
        ),
        rationale="Evaluates coachability and collaborative engineering communication.",
    ),
    BankQuestion(
        id="swe-beh-int-01",
        role="Software Engineer",
        difficulty="Intermediate",
        competency="behavioral_scenario",
        text=(
            "Describe a situation where you had to refactor a critical legacy module while keeping feature delivery "
            "on schedule."
        ),
        rationale="Assesses risk management, incremental delivery, and test safety nets.",
    ),
    BankQuestion(
        id="swe-beh-adv-01",
        role="Software Engineer",
        difficulty="Advanced",
        competency="behavioral_scenario",
        text=(
            "Share an example where engineers strongly disagreed on a technical direction. How did you align "
            "stakeholders and handle the decision afterward?"
        ),
        rationale="Probes technical leadership, influence, and commitment to outcomes.",
    ),
    BankQuestion(
        id="swe-role-beg-01",
        role="Software Engineer",
        difficulty="Beginner",
        competency="role_specific",
        text=(
            "What makes a unit test reliable and maintainable compared to an integration test, and how do you "
            "structure test boundaries?"
        ),
        rationale="Tests practical testing discipline for everyday software delivery.",
    ),
    BankQuestion(
        id="swe-role-int-01",
        role="Software Engineer",
        difficulty="Intermediate",
        competency="role_specific",
        text=(
            "How do you decide when to introduce an abstraction or design pattern versus keeping code straightforward "
            "and duplicated briefly?"
        ),
        rationale="Checks engineering judgment and avoidance of over-engineering.",
    ),
    BankQuestion(
        id="swe-role-adv-01",
        role="Software Engineer",
        difficulty="Advanced",
        competency="role_specific",
        text=(
            "How would you plan a zero-downtime decomposition of a tightly coupled monolith into modular services "
            "with clear ownership boundaries?"
        ),
        rationale="Evaluates architectural evolution and incremental migration strategy.",
    ),
    # ── Frontend Developer (18) ──────────────────────────────────────────────
    BankQuestion(
        id="fe-fund-beg-01",
        role="Frontend Developer",
        difficulty="Beginner",
        competency="fundamentals",
        text="How does event bubbling differ from event capturing in the DOM, and when would you use event delegation?",
        rationale="Checks foundational browser event-handling mechanics.",
    ),
    BankQuestion(
        id="fe-fund-int-01",
        role="Frontend Developer",
        difficulty="Intermediate",
        competency="fundamentals",
        text=(
            "Explain the JavaScript event loop, microtasks, and macrotasks, and how Promise resolution interacts with "
            "UI rendering."
        ),
        rationale="Tests asynchronous execution knowledge critical to responsive UIs.",
    ),
    BankQuestion(
        id="fe-fund-adv-01",
        role="Frontend Developer",
        difficulty="Advanced",
        competency="fundamentals",
        text=(
            "Walk through the browser critical rendering path from HTML/CSS parsing to composite layers, explaining "
            "what triggers layout thrashing."
        ),
        rationale="Evaluates deep rendering performance and browser internals.",
    ),
    BankQuestion(
        id="fe-sys-beg-01",
        role="Frontend Developer",
        difficulty="Beginner",
        competency="system_design",
        text=(
            "How would you structure components and state for a searchable, paginated data table so it stays easy to "
            "extend?"
        ),
        rationale="Assesses component composition and basic state ownership.",
    ),
    BankQuestion(
        id="fe-sys-int-01",
        role="Frontend Developer",
        difficulty="Intermediate",
        competency="system_design",
        text=(
            "Design an autocomplete search input that minimizes API calls, handles out-of-order responses, and "
            "supports keyboard navigation."
        ),
        rationale="Probes debouncing, race-condition handling, and UX completeness.",
    ),
    BankQuestion(
        id="fe-sys-adv-01",
        role="Frontend Developer",
        difficulty="Advanced",
        competency="system_design",
        text=(
            "How would you architect a collaborative rich-text or dashboard web app with optimistic updates, offline "
            "queueing, and conflict resolution?"
        ),
        rationale="Evaluates complex client-side state synchronization architecture.",
    ),
    BankQuestion(
        id="fe-dbg-beg-01",
        role="Frontend Developer",
        difficulty="Beginner",
        competency="debugging_ops",
        text=(
            "A CSS layout breaks only on narrow mobile viewports. How do you diagnose the overflowing element and "
            "verify your fix?"
        ),
        rationale="Tests practical DevTools layout debugging and responsiveness.",
    ),
    BankQuestion(
        id="fe-dbg-int-01",
        role="Frontend Developer",
        difficulty="Intermediate",
        competency="debugging_ops",
        text=(
            "Users report noticeable jank when typing into a form on a complex page. How do you profile and isolate "
            "unnecessary re-renders?"
        ),
        rationale="Checks performance profiling and render optimization discipline.",
    ),
    BankQuestion(
        id="fe-dbg-adv-01",
        role="Frontend Developer",
        difficulty="Advanced",
        competency="debugging_ops",
        text=(
            "Core Web Vitals regressions (LCP and INP) appeared after a major release. How do you collect field "
            "telemetry and trace the regression to specific bundles or scripts?"
        ),
        rationale="Evaluates production observability and real-user performance analysis.",
    ),
    BankQuestion(
        id="fe-sec-beg-01",
        role="Frontend Developer",
        difficulty="Beginner",
        competency="security",
        text=(
            "What is Cross-Site Scripting (XSS), and why is inserting raw HTML strings with user input dangerous even "
            "in modern frameworks?"
        ),
        rationale="Verifies baseline client-side injection awareness.",
    ),
    BankQuestion(
        id="fe-sec-int-01",
        role="Frontend Developer",
        difficulty="Intermediate",
        competency="security",
        text=(
            "Compare storing authentication tokens in HttpOnly cookies versus localStorage with respect to XSS and "
            "CSRF risks."
        ),
        rationale="Tests practical browser security trade-offs for session handling.",
    ),
    BankQuestion(
        id="fe-sec-adv-01",
        role="Frontend Developer",
        difficulty="Advanced",
        competency="security",
        text=(
            "How do you roll out a strict Content Security Policy (CSP) and Subresource Integrity (SRI) on an "
            "existing SPA without breaking third-party scripts?"
        ),
        rationale="Assesses defense-in-depth deployment in complex frontend apps.",
    ),
    BankQuestion(
        id="fe-beh-beg-01",
        role="Frontend Developer",
        difficulty="Beginner",
        competency="behavioral_scenario",
        text=(
            "Tell me about a time you collaborated with a designer to adjust a UI specification because of technical "
            "or accessibility constraints."
        ),
        rationale="Checks cross-functional communication and pragmatic trade-offs.",
    ),
    BankQuestion(
        id="fe-beh-int-01",
        role="Frontend Developer",
        difficulty="Intermediate",
        competency="behavioral_scenario",
        text=(
            "Describe a release where a UI regression slipped into production. How did you communicate impact, roll "
            "back or patch, and prevent recurrence?"
        ),
        rationale="Evaluates incident ownership and frontend quality gates.",
    ),
    BankQuestion(
        id="fe-beh-adv-01",
        role="Frontend Developer",
        difficulty="Advanced",
        competency="behavioral_scenario",
        text=(
            "How have you driven adoption of a shared design system or frontend architecture change across multiple "
            "product teams with competing priorities?"
        ),
        rationale="Probes technical leadership and incremental adoption strategy.",
    ),
    BankQuestion(
        id="fe-role-beg-01",
        role="Frontend Developer",
        difficulty="Beginner",
        competency="role_specific",
        text=(
            "Why do semantic HTML elements, proper form labels, and ARIA attributes matter for accessibility and "
            "keyboard users?"
        ),
        rationale="Tests core web accessibility practices.",
    ),
    BankQuestion(
        id="fe-role-int-01",
        role="Frontend Developer",
        difficulty="Intermediate",
        competency="role_specific",
        text=(
            "How do you choose between local component state, URL state, server-cache libraries, and global client "
            "stores?"
        ),
        rationale="Assesses pragmatic state-management architecture.",
    ),
    BankQuestion(
        id="fe-role-adv-01",
        role="Frontend Developer",
        difficulty="Advanced",
        competency="role_specific",
        text=(
            "Compare CSR, SSR, SSG, and streaming/island architectures in terms of TTFB, SEO, caching complexity, and "
            "hydration cost."
        ),
        rationale="Evaluates senior frontend rendering architecture trade-offs.",
    ),
    # ── Backend Developer (18) ───────────────────────────────────────────────
    BankQuestion(
        id="be-fund-beg-01",
        role="Backend Developer",
        difficulty="Beginner",
        competency="fundamentals",
        text=(
            "Explain the difference between HTTP GET, POST, PUT, PATCH, and DELETE, including which methods are safe "
            "and idempotent."
        ),
        rationale="Checks foundational HTTP and REST API semantics.",
    ),
    BankQuestion(
        id="be-fund-int-01",
        role="Backend Developer",
        difficulty="Intermediate",
        competency="fundamentals",
        text=(
            "How do B-tree database indexes speed up lookups and range scans, and what write-path costs do they "
            "introduce?"
        ),
        rationale="Tests relational indexing mechanics and read/write trade-offs.",
    ),
    BankQuestion(
        id="be-fund-adv-01",
        role="Backend Developer",
        difficulty="Advanced",
        competency="fundamentals",
        text=(
            "Compare PostgreSQL/SQL isolation levels (Read Committed, Repeatable Read, Serializable) and explain how "
            "MVCC prevents readers from blocking writers."
        ),
        rationale="Evaluates deep transaction isolation and concurrency anomalies.",
    ),
    BankQuestion(
        id="be-sys-beg-01",
        role="Backend Developer",
        difficulty="Beginner",
        competency="system_design",
        text=(
            "How would you design a REST API for managing tasks or orders, including validation errors, pagination, "
            "and status codes?"
        ),
        rationale="Assesses clean API contract and resource modeling basics.",
    ),
    BankQuestion(
        id="be-sys-int-01",
        role="Backend Developer",
        difficulty="Intermediate",
        competency="system_design",
        text=(
            "Design an idempotent webhook-processing pipeline backed by a message queue so duplicate deliveries never "
            "double-charge or double-update records."
        ),
        rationale="Probes reliability, idempotency keys, and dead-letter handling.",
    ),
    BankQuestion(
        id="be-sys-adv-01",
        role="Backend Developer",
        difficulty="Advanced",
        competency="system_design",
        text=(
            "Architect a multi-tenant ledger or booking backend that sustains heavy contention on hot keys while "
            "guaranteeing auditability and high availability."
        ),
        rationale="Evaluates consistency, partitioning, and transactional architecture.",
    ),
    BankQuestion(
        id="be-dbg-beg-01",
        role="Backend Developer",
        difficulty="Beginner",
        competency="debugging_ops",
        text=(
            "An API endpoint suddenly starts returning 500 errors after a deployment. What first checks do you run in "
            "logs, health probes, and recent diffs?"
        ),
        rationale="Tests calm, methodical backend triage fundamentals.",
    ),
    BankQuestion(
        id="be-dbg-int-01",
        role="Backend Developer",
        difficulty="Intermediate",
        competency="debugging_ops",
        text=(
            "Your database CPU spikes every hour and API p99 latency doubles. How do you identify N+1 queries, "
            "missing indexes, or connection-pool exhaustion?"
        ),
        rationale="Checks database performance diagnostics and remediation.",
    ),
    BankQuestion(
        id="be-dbg-adv-01",
        role="Backend Developer",
        difficulty="Advanced",
        competency="debugging_ops",
        text=(
            "Explain how cascading failures occur across dependent microservices and how circuit breakers, bulkheads, "
            "and retry budgets contain the blast radius."
        ),
        rationale="Evaluates production resilience under partial dependency outages.",
    ),
    BankQuestion(
        id="be-sec-beg-01",
        role="Backend Developer",
        difficulty="Beginner",
        competency="security",
        text="How do parameterized queries prevent SQL injection, and why is manual string escaping insufficient?",
        rationale="Verifies essential backend query security understanding.",
    ),
    BankQuestion(
        id="be-sec-int-01",
        role="Backend Developer",
        difficulty="Intermediate",
        competency="security",
        text=(
            "How do you defend an endpoint that fetches user-provided URLs against Server-Side Request Forgery "
            "(SSRF), including redirect and DNS-rebinding edge cases?"
        ),
        rationale="Tests realistic backend SSRF mitigation depth.",
    ),
    BankQuestion(
        id="be-sec-adv-01",
        role="Backend Developer",
        difficulty="Advanced",
        competency="security",
        text=(
            "Design a zero-downtime key-rotation and per-tenant authorization architecture for JWTs and API keys "
            "across internal and public services."
        ),
        rationale="Assesses defense-in-depth identity and secret lifecycle management.",
    ),
    BankQuestion(
        id="be-beh-beg-01",
        role="Backend Developer",
        difficulty="Beginner",
        competency="behavioral_scenario",
        text=(
            "Describe a time you uncovered an ambiguous requirement in an API spec before coding it. How did you "
            "clarify and document it?"
        ),
        rationale="Checks proactive communication on service contracts.",
    ),
    BankQuestion(
        id="be-beh-int-01",
        role="Backend Developer",
        difficulty="Intermediate",
        competency="behavioral_scenario",
        text=(
            "Tell me about a backward-compatibility break or bad migration you helped resolve, and what safeguards "
            "you added afterward."
        ),
        rationale="Evaluates ownership and safe schema/API evolution habits.",
    ),
    BankQuestion(
        id="be-beh-adv-01",
        role="Backend Developer",
        difficulty="Advanced",
        competency="behavioral_scenario",
        text=(
            "Share a high-pressure production incident where you balanced restoring service quickly against "
            "preserving forensic data and preventing data corruption."
        ),
        rationale="Probes incident leadership and sound risk judgment.",
    ),
    BankQuestion(
        id="be-role-beg-01",
        role="Backend Developer",
        difficulty="Beginner",
        competency="role_specific",
        text=(
            "What is the difference between synchronous blocking I/O and asynchronous I/O, and when does async "
            "actually improve throughput?"
        ),
        rationale="Tests runtime concurrency intuition for server workloads.",
    ),
    BankQuestion(
        id="be-role-int-01",
        role="Backend Developer",
        difficulty="Intermediate",
        competency="role_specific",
        text=(
            "Compare cache-aside, write-through, and write-behind caching strategies, including how you prevent cache "
            "stampedes and stale reads."
        ),
        rationale="Assesses practical Redis/caching pattern trade-offs.",
    ),
    BankQuestion(
        id="be-role-adv-01",
        role="Backend Developer",
        difficulty="Advanced",
        competency="role_specific",
        text=(
            "Walk through an expand-and-contract workflow for executing zero-downtime schema migrations on a "
            "multi-hundred-million-row table."
        ),
        rationale="Evaluates operational mastery of large-scale relational migrations.",
    ),
    # ── Data Analyst (18) ────────────────────────────────────────────────────
    BankQuestion(
        id="da-fund-beg-01",
        role="Data Analyst",
        difficulty="Beginner",
        competency="fundamentals",
        text=(
            "Explain the difference between INNER JOIN, LEFT JOIN, and FULL OUTER JOIN, and describe how duplicate "
            "keys affect row counts."
        ),
        rationale="Checks core relational SQL reasoning.",
    ),
    BankQuestion(
        id="da-fund-int-01",
        role="Data Analyst",
        difficulty="Intermediate",
        competency="fundamentals",
        text=(
            "How do SQL window functions differ from GROUP BY aggregations? Give a concrete example using ROW_NUMBER, "
            "LAG, or running totals."
        ),
        rationale="Tests analytical SQL fluency beyond basic grouping.",
    ),
    BankQuestion(
        id="da-fund-adv-01",
        role="Data Analyst",
        difficulty="Advanced",
        competency="fundamentals",
        text=(
            "Explain Simpson's paradox and survivorship bias, and give an example of how each can lead to the wrong "
            "business decision."
        ),
        rationale="Evaluates rigorous statistical thinking and causal skepticism.",
    ),
    BankQuestion(
        id="da-sys-beg-01",
        role="Data Analyst",
        difficulty="Beginner",
        competency="system_design",
        text=(
            "How would you structure a raw CSV export of sales transactions into clean summary tables for a monthly "
            "executive dashboard?"
        ),
        rationale="Assesses basic data modeling and KPI preparation.",
    ),
    BankQuestion(
        id="da-sys-int-01",
        role="Data Analyst",
        difficulty="Intermediate",
        competency="system_design",
        text=(
            "Design a star schema (fact and dimension tables) for an e-commerce subscription business, including how "
            "you track plan changes over time."
        ),
        rationale="Probes dimensional modeling and slowly changing dimensions.",
    ),
    BankQuestion(
        id="da-sys-adv-01",
        role="Data Analyst",
        difficulty="Advanced",
        competency="system_design",
        text=(
            "Architect a metrics layer and semantic governance process so Finance, Product, and Marketing stop "
            "reporting conflicting definitions of active users and churn."
        ),
        rationale="Evaluates organizational data modeling and metric consistency.",
    ),
    BankQuestion(
        id="da-dbg-beg-01",
        role="Data Analyst",
        difficulty="Beginner",
        competency="debugging_ops",
        text=(
            "A dashboard suddenly shows a 40% drop in daily sign-ups overnight. What step-by-step checks verify "
            "whether it is a data bug or a real drop?"
        ),
        rationale="Tests structured anomaly validation before raising alarms.",
    ),
    BankQuestion(
        id="da-dbg-int-01",
        role="Data Analyst",
        difficulty="Intermediate",
        competency="debugging_ops",
        text=(
            "Two SQL queries meant to compute monthly revenue disagree by 3%. How do you reconcile the discrepancy "
            "down to the exact rows?"
        ),
        rationale="Checks reconciliation discipline (nulls, joins, timezones, refunds).",
    ),
    BankQuestion(
        id="da-dbg-adv-01",
        role="Data Analyst",
        difficulty="Advanced",
        competency="debugging_ops",
        text=(
            "How would you set up automated data-quality checks (freshness, volume, schema drift, distribution "
            "shifts) to catch silent upstream pipeline corruption?"
        ),
        rationale="Evaluates proactive analytics reliability and monitoring.",
    ),
    BankQuestion(
        id="da-sec-beg-01",
        role="Data Analyst",
        difficulty="Beginner",
        competency="security",
        text=(
            "What counts as personally identifiable information (PII) in analytics tables, and why should analysts "
            "avoid exporting raw customer data into local spreadsheets?"
        ),
        rationale="Verifies essential privacy and data-handling hygiene.",
    ),
    BankQuestion(
        id="da-sec-int-01",
        role="Data Analyst",
        difficulty="Intermediate",
        competency="security",
        text=(
            "How do you design role-based access, row-level security, and anonymization so teams can run self-serve "
            "BI without exposing sensitive fields?"
        ),
        rationale="Tests practical BI security and privacy controls.",
    ),
    BankQuestion(
        id="da-sec-adv-01",
        role="Data Analyst",
        difficulty="Advanced",
        competency="security",
        text=(
            "What are re-identification risks in aggregated dashboards with small cohorts, and how do retention "
            "policies and k-anonymity mitigate compliance exposure?"
        ),
        rationale="Assesses mature data governance and regulatory awareness.",
    ),
    BankQuestion(
        id="da-beh-beg-01",
        role="Data Analyst",
        difficulty="Beginner",
        competency="behavioral_scenario",
        text=(
            "Tell me about a time you explained a complex finding to a non-technical stakeholder. How did you choose "
            "what to show and what to leave out?"
        ),
        rationale="Checks clarity and audience-aware storytelling.",
    ),
    BankQuestion(
        id="da-beh-int-01",
        role="Data Analyst",
        difficulty="Intermediate",
        competency="behavioral_scenario",
        text=(
            "Describe a situation where the data contradicted a stakeholder's strong hypothesis. How did you present "
            "the evidence constructively?"
        ),
        rationale="Evaluates analytical integrity and stakeholder diplomacy.",
    ),
    BankQuestion(
        id="da-beh-adv-01",
        role="Data Analyst",
        difficulty="Advanced",
        competency="behavioral_scenario",
        text=(
            "Share an example where an analysis you led changed a product or revenue roadmap decision. How did you "
            "quantify impact and handle uncertainty?"
        ),
        rationale="Probes strategic influence and decision-science rigor.",
    ),
    BankQuestion(
        id="da-role-beg-01",
        role="Data Analyst",
        difficulty="Beginner",
        competency="role_specific",
        text=(
            "When is the median a better summary statistic than the mean, and how do you handle missing values during "
            "exploratory analysis?"
        ),
        rationale="Tests core descriptive statistics and data-cleaning judgment.",
    ),
    BankQuestion(
        id="da-role-int-01",
        role="Data Analyst",
        difficulty="Intermediate",
        competency="role_specific",
        text=(
            "How do you design and size an A/B test, choose primary and guardrail metrics, and avoid peeking or "
            "multiple-testing pitfalls?"
        ),
        rationale="Assesses practical experimentation rigor.",
    ),
    BankQuestion(
        id="da-role-adv-01",
        role="Data Analyst",
        difficulty="Advanced",
        competency="role_specific",
        text=(
            "When a randomized experiment is impossible, how do you choose between difference-in-differences, "
            "propensity score matching, and regression discontinuity?"
        ),
        rationale="Evaluates senior causal-inference methodology.",
    ),
    # ── AI/ML Engineer (18) ──────────────────────────────────────────────────
    BankQuestion(
        id="ml-fund-beg-01",
        role="AI/ML Engineer",
        difficulty="Beginner",
        competency="fundamentals",
        text=(
            "Explain the bias-variance trade-off and how overfitting and underfitting show up in training versus "
            "validation metrics."
        ),
        rationale="Checks foundational generalization theory.",
    ),
    BankQuestion(
        id="ml-fund-int-01",
        role="AI/ML Engineer",
        difficulty="Intermediate",
        competency="fundamentals",
        text=(
            "Why is accuracy misleading for heavily imbalanced classification tasks, and how do precision, recall, "
            "F1, and PR-AUC guide threshold selection?"
        ),
        rationale="Tests metric selection tied to real error costs.",
    ),
    BankQuestion(
        id="ml-fund-adv-01",
        role="AI/ML Engineer",
        difficulty="Advanced",
        competency="fundamentals",
        text=(
            "Walk through scaled dot-product self-attention in transformers, why scaling by sqrt(d_k) matters, and "
            "how KV caching reduces inference latency."
        ),
        rationale="Evaluates deep modern model architecture fluency.",
    ),
    BankQuestion(
        id="ml-sys-beg-01",
        role="AI/ML Engineer",
        difficulty="Beginner",
        competency="system_design",
        text=(
            "How would you structure an end-to-end training pipeline so preprocessing, train/validation splits, and "
            "saved model artifacts stay reproducible?"
        ),
        rationale="Assesses basic ML engineering reproducibility.",
    ),
    BankQuestion(
        id="ml-sys-int-01",
        role="AI/ML Engineer",
        difficulty="Intermediate",
        competency="system_design",
        text=(
            "Design a Retrieval-Augmented Generation (RAG) pipeline for internal technical docs, covering chunking, "
            "hybrid retrieval, grounding, and evaluation."
        ),
        rationale="Probes practical applied LLM system architecture.",
    ),
    BankQuestion(
        id="ml-sys-adv-01",
        role="AI/ML Engineer",
        difficulty="Advanced",
        competency="system_design",
        text=(
            "Architect a low-latency model-serving platform supporting A/B shadow traffic, dynamic batching, GPU "
            "autoscaling, and safe rollback on quality drops."
        ),
        rationale="Evaluates production ML infrastructure and serving trade-offs.",
    ),
    BankQuestion(
        id="ml-dbg-beg-01",
        role="AI/ML Engineer",
        difficulty="Beginner",
        competency="debugging_ops",
        text=(
            "A model achieves 98% offline validation accuracy but performs poorly in production. What forms of data "
            "leakage or split mistakes do you check first?"
        ),
        rationale="Tests classic ML failure-mode diagnosis.",
    ),
    BankQuestion(
        id="ml-dbg-int-01",
        role="AI/ML Engineer",
        difficulty="Intermediate",
        competency="debugging_ops",
        text=(
            "Training loss explodes to NaN after a few epochs on a neural network. How do you isolate learning rate, "
            "normalization, gradient, or data issues?"
        ),
        rationale="Checks hands-on model-training debugging discipline.",
    ),
    BankQuestion(
        id="ml-dbg-adv-01",
        role="AI/ML Engineer",
        difficulty="Advanced",
        competency="debugging_ops",
        text=(
            "Delayed ground-truth labels mean you cannot measure live accuracy for 30 days. How do you detect data "
            "drift, concept drift, and silent model degradation early?"
        ),
        rationale="Evaluates production ML monitoring under delayed feedback.",
    ),
    BankQuestion(
        id="ml-sec-beg-01",
        role="AI/ML Engineer",
        difficulty="Beginner",
        competency="security",
        text=(
            "What is prompt injection in LLM applications, and why should untrusted user text never be concatenated "
            "directly into privileged system instructions?"
        ),
        rationale="Verifies baseline LLM application security awareness.",
    ),
    BankQuestion(
        id="ml-sec-int-01",
        role="AI/ML Engineer",
        difficulty="Intermediate",
        competency="security",
        text=(
            "How do you prevent PII leakage, unauthorized document retrieval, and unsafe tool invocation in a "
            "multi-tenant RAG or agent system?"
        ),
        rationale="Tests concrete security controls for grounded AI apps.",
    ),
    BankQuestion(
        id="ml-sec-adv-01",
        role="AI/ML Engineer",
        difficulty="Advanced",
        competency="security",
        text=(
            "Discuss data-poisoning, model-extraction, and adversarial-input risks in production ML systems, and "
            "outline practical defenses and red-teaming gates."
        ),
        rationale="Assesses adversarial ML security and lifecycle hardening.",
    ),
    BankQuestion(
        id="ml-beh-beg-01",
        role="AI/ML Engineer",
        difficulty="Beginner",
        competency="behavioral_scenario",
        text=(
            "Tell me about a time a simpler baseline model outperformed or replaced a more complex approach. How did "
            "you decide what to ship?"
        ),
        rationale="Checks pragmatic ML engineering judgment over hype.",
    ),
    BankQuestion(
        id="ml-beh-int-01",
        role="AI/ML Engineer",
        difficulty="Intermediate",
        competency="behavioral_scenario",
        text=(
            "Describe a project where stakeholders wanted guaranteed accuracy from a probabilistic model. How did you "
            "align expectations and define fallback UX?"
        ),
        rationale="Evaluates communication around uncertainty and human-in-the-loop design.",
    ),
    BankQuestion(
        id="ml-beh-adv-01",
        role="AI/ML Engineer",
        difficulty="Advanced",
        competency="behavioral_scenario",
        text=(
            "Share an example where you had to weigh model quality, inference cost, latency, and ethical/fairness "
            "risks before launching to production."
        ),
        rationale="Probes responsible AI leadership and multi-objective trade-offs.",
    ),
    BankQuestion(
        id="ml-role-beg-01",
        role="AI/ML Engineer",
        difficulty="Beginner",
        competency="role_specific",
        text="How do L1 and L2 regularization differ in how they penalize weights and encourage sparsity or stability?",
        rationale="Tests fundamental ML modeling and regularization mechanics.",
    ),
    BankQuestion(
        id="ml-role-int-01",
        role="AI/ML Engineer",
        difficulty="Intermediate",
        competency="role_specific",
        text=(
            "Compare gradient boosting trees, fine-tuning a small transformer, and zero-shot/few-shot LLM prompting "
            "for a tabular versus text problem."
        ),
        rationale="Assesses model-family selection across cost and data regimes.",
    ),
    BankQuestion(
        id="ml-role-adv-01",
        role="AI/ML Engineer",
        difficulty="Advanced",
        competency="role_specific",
        text=(
            "How do you design deterministic offline evaluation harnesses for non-deterministic LLM outputs, covering "
            "schema validity, hallucination, and regression tracking?"
        ),
        rationale="Evaluates modern LLM eval engineering and release gating.",
    ),
)

QUESTION_BANK_BY_ID: dict[str, BankQuestion] = {q.id: q for q in QUESTION_BANK}


def _dedupe_normalized_newest_first(items: Sequence[str] | None) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in items or []:
        norm = normalize_question_text(raw)
        if norm and norm not in seen:
            seen.add(norm)
            ordered.append(norm)
    return ordered


def _dedupe_ids_newest_first(items: Sequence[str] | None) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for raw in items or []:
        if isinstance(raw, str):
            item = raw.strip()
            if item and item not in seen:
                seen.add(item)
                ordered.append(item)
    return ordered


def _filter_with_relaxed_exclusions(
    role_pool: Sequence[BankQuestion],
    *,
    count: int,
    excluded_texts: Sequence[str],
    excluded_ids: Sequence[str],
) -> list[BankQuestion]:
    """Filter out recently asked questions, relaxing the oldest exclusions first if needed."""
    def _apply(active_texts: set[str], active_ids: set[str]) -> list[BankQuestion]:
        return [
            q
            for q in role_pool
            if q.id not in active_ids and normalize_question_text(q.text) not in active_texts
        ]

    # Try full exclusion set first.
    candidates = _apply(set(excluded_texts), set(excluded_ids))
    if len(candidates) >= count:
        return candidates

    # Progressively drop the oldest exclusions (tail of newest-first sequences)
    # until enough unique candidates remain.
    text_list = list(excluded_texts)
    id_list = list(excluded_ids)
    while len(candidates) < count and (text_list or id_list):
        if len(text_list) >= len(id_list) and text_list:
            text_list.pop()
        elif id_list:
            id_list.pop()
        candidates = _apply(set(text_list), set(id_list))

    return candidates if len(candidates) >= count else list(role_pool)


def select_questions_from_bank(
    role: str,
    difficulty: str,
    skills: Sequence[str] | None = None,
    *,
    count: int = 5,
    competency_difficulties: Mapping[str, str] | None = None,
    exclude_questions: Sequence[str] | None = None,
    exclude_question_ids: Sequence[str] | None = None,
    rng: random.Random | None = None,
) -> list[BankQuestion]:
    """Select ``count`` unique, competency-balanced, randomized questions for ``role``.

    - Filters strictly to the resolved canonical role pool.
    - Excludes recently asked questions (newest-first) by normalized text and ID.
    - Relaxes oldest exclusions first if fewer than ``count`` unseen items remain.
    - Prefers per-competency difficulty from ``competency_difficulties`` when
      provided, otherwise falls back to ``difficulty`` and adjacent difficulties.
    - Balances selections across distinct competencies via round-robin passes,
      then shuffles the final order.
    """
    if count <= 0:
        return []

    target_role = resolve_role(role, skills)
    target_difficulty = resolve_difficulty(difficulty)
    base_rank = {
        level: idx
        for idx, level in enumerate(_DIFFICULTY_FALLBACK_ORDER[target_difficulty])
    }
    comp_diff_ranks: dict[str, dict[str, int]] = {}
    for comp, raw_diff in (competency_difficulties or {}).items():
        if comp in COMPETENCIES and isinstance(raw_diff, str):
            resolved = resolve_difficulty(raw_diff)
            comp_diff_ranks[comp] = {
                level: idx
                for idx, level in enumerate(_DIFFICULTY_FALLBACK_ORDER[resolved])
            }

    def _rank_for(q: BankQuestion) -> int:
        return comp_diff_ranks.get(q.competency, base_rank).get(q.difficulty, 99)

    role_pool = [q for q in QUESTION_BANK if q.role == target_role]
    excluded_texts = _dedupe_normalized_newest_first(exclude_questions)
    excluded_ids = _dedupe_ids_newest_first(exclude_question_ids)

    candidates = _filter_with_relaxed_exclusions(
        role_pool,
        count=min(count, len(role_pool)),
        excluded_texts=excluded_texts,
        excluded_ids=excluded_ids,
    )

    chooser = rng if rng is not None else random.SystemRandom()

    # Group eligible questions by competency, randomly ordered within each difficulty tier.
    by_competency: dict[str, list[BankQuestion]] = {}
    for q in candidates:
        by_competency.setdefault(q.competency, []).append(q)

    for comp_items in by_competency.values():
        chooser.shuffle(comp_items)
        comp_items.sort(key=_rank_for)

    # Round-robin across competencies: pick at most one unused question per
    # competency per pass (preferring competencies that still have a question at
    # their target adapted difficulty, then adjacent difficulties) before taking an
    # additional question from any competency.
    selected: list[BankQuestion] = []
    used_ids: set[str] = set()
    used_texts: set[str] = set()

    while len(selected) < count:
        picked_in_pass = False
        pass_competencies = list(by_competency.keys())
        chooser.shuffle(pass_competencies)
        pass_competencies.sort(
            key=lambda comp: (
                0 if (not comp_diff_ranks or comp in comp_diff_ranks) else 1,
                next(
                    (
                        _rank_for(q)
                        for q in by_competency[comp]
                        if q.id not in used_ids and normalize_question_text(q.text) not in used_texts
                    ),
                    999,
                ),
            )
        )
        for comp in pass_competencies:
            if len(selected) >= count:
                break
            for q in by_competency[comp]:
                norm = normalize_question_text(q.text)
                if q.id not in used_ids and norm not in used_texts:
                    selected.append(q)
                    used_ids.add(q.id)
                    used_texts.add(norm)
                    picked_in_pass = True
                    break
        if not picked_in_pass:
            break

    chooser.shuffle(selected)
    return selected
