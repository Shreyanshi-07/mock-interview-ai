"""Structured document context extraction, categorization, and grounding validation.

Keeps question generation anchored strictly to explicit content in an uploaded
resume or project presentation without inferring undocumented technologies.
"""

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

QUESTION_CATEGORY_DOCUMENT_GROUNDED = "document_grounded"
QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION = "hypothetical_extension"
QUESTION_CATEGORY_ROLE_EXTENSION = "role_based_extension"
QUESTION_CATEGORY_GENERAL_ROLE = "general_role_based"

VALID_QUESTION_CATEGORIES: tuple[str, ...] = (
    QUESTION_CATEGORY_DOCUMENT_GROUNDED,
    QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
    QUESTION_CATEGORY_ROLE_EXTENSION,
    QUESTION_CATEGORY_GENERAL_ROLE,
)

CATEGORY_LABELS: dict[str, str] = {
    QUESTION_CATEGORY_DOCUMENT_GROUNDED: "Document-Grounded",
    QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION: "Hypothetical Extension",
    QUESTION_CATEGORY_ROLE_EXTENSION: "Role-Based Hypothetical (Document + Role)",
    QUESTION_CATEGORY_GENERAL_ROLE: "General Role-Based",
}

INTERVIEW_MODE_PROJECT_GROUNDED = "project_grounded"
INTERVIEW_MODE_MIXED = "mixed"
INTERVIEW_MODE_GENERAL_ROLE = "general_role_based"

VALID_INTERVIEW_MODES: tuple[str, ...] = (
    INTERVIEW_MODE_PROJECT_GROUNDED,
    INTERVIEW_MODE_MIXED,
    INTERVIEW_MODE_GENERAL_ROLE,
)

# Explicit terminology catalogs (matched literally with word boundaries; never inferred)
_TECHNOLOGY_TERMS: tuple[str, ...] = (
    "Embedded C", "C++", "Python", "Java", "JavaScript", "TypeScript", "Go", "Rust",
    "SQL", "PostgreSQL", "MySQL", "SQLite", "Redis", "MongoDB", "Kafka", "Docker",
    "Kubernetes", "FastAPI", "Flask", "Django", "React", "Node.js", "Next.js",
    "TensorFlow", "PyTorch", "scikit-learn", "Pandas", "NumPy", "Streamlit",
    "AWS", "Azure", "GCP", "MQTT", "HTTP", "REST", "gRPC", "GraphQL",
    "I2C", "SPI", "UART", "PWM", "ADC", "GPIO", "FreeRTOS", "RTOS", "Arduino IDE",
    "PlatformIO", "Git", "HTML", "CSS",
)

_COMPONENT_TERMS: tuple[str, ...] = (
    "ESP32", "ESP8266", "Arduino", "STM32", "Raspberry Pi", "INA219",
    "MOSFET", "motor driver", "L298N", "H-bridge",
    "water pump", "relay", "limit switch",
    "reference panel", "test panel", "solar panel",
    "current sensor", "voltage sensor", "power sensor", "temperature sensor",
    "dust sensor", "LDR", "servo", "stepper motor", "DC motor", "brush",
    "nozzle", "microcontroller", "LCD", "OLED", "battery", "BMS",
    "power supply", "buck converter", "API gateway", "load balancer",
    "message queue", "cache", "database", "index", "webhook",
)

_EMBEDDED_HINTS: tuple[str, ...] = (
    "esp32", "esp8266", "arduino", "stm32", "embedded c", "ina219", "mosfet",
    "motor driver", "water pump", "limit switch", "solar panel", "microcontroller",
    "i2c", "spi", "uart", "pwm", "adc", "gpio", "freertos", "rtos", "firmware",
)

_ML_HINTS: tuple[str, ...] = (
    "ai model", "ml model", "machine learning", "deep learning", "neural network",
    "tensorflow", "pytorch", "scikit-learn", "trained model", "training dataset",
    "classification model", "regression model", "llm", "transformer", "rag",
)

_DATA_HINTS: tuple[str, ...] = (
    "pandas", "numpy", "data analysis", "sql", "dashboard", "etl",
    "warehouse", "bi ", "a/b test", "cohort", "star schema",
)

_WEB_HINTS: tuple[str, ...] = (
    "react", "fastapi", "flask", "django", "node.js", "rest", "api",
    "graphql", "html", "css", "javascript", "typescript", "next.js",
)

# Risk terms checked for hallucination when NOT explicitly documented
_UNRELATED_DSA_TERMS: tuple[str, ...] = (
    "bfs", "breadth-first search", "breadth first search",
    "dfs", "depth-first search", "depth first search",
    "hash map", "hashmap", "hash table", "hashtable",
    "binary tree", "binary search tree", "red-black tree", "avl tree",
    "trie", "dijkstra", "dynamic programming", "linked list",
    "heapsort", "quicksort", "mergesort", "topological sort",
    "sliding window", "two pointers", "big-o notation",
)

_AI_ML_CLAIM_TERMS: tuple[str, ...] = (
    "ai model", "ml model", "machine learning", "deep learning",
    "neural network", "trained model", "training data", "training dataset",
    "llm", "large language model", "transformer", "random forest",
    "gradient boosting", "cnn", "rnn", "prediction model",
    "object detection", "computer vision", "classifier", "fine-tuning",
)

_INFRA_FEATURE_CLAIM_TERMS: tuple[str, ...] = (
    "kubernetes", "k8s", "docker", "microservice", "microservices",
    "graphql", "redis", "kafka", "elasticsearch", "mongodb",
    "postgresql", "react", "angular", "vue", "terraform",
    "monitoring dashboard", "web dashboard", "cloud dashboard",
    "cloud platform", "mobile app", "graphql api",
)

# Role/service/infrastructure technologies checked against the actual document context
# to detect role-profile leakage inside hypothetical questions.
_ROLE_TECH_EXTENSION_TERMS: tuple[str, ...] = (
    "http", "https", "web service", "web server", "rest api", "restful api",
    "api endpoint", "api gateway", "endpoint", "fastapi", "flask", "django",
    "grpc", "graphql", "websocket", "serverless", "aws lambda", "container",
    "ci/cd", "node.js", "next.js", "typescript", "javascript", "mysql",
    "postgresql", "sqlite", "redis", "mongodb", "kafka", "docker",
    "kubernetes", "k8s", "microservice", "microservices", "react", "angular",
    "vue", "terraform", "elasticsearch", "aws", "azure", "gcp", "mqtt",
    "cloud platform", "mobile app", "monitoring dashboard", "web dashboard",
    "cloud dashboard",
)

_RATIONALE_ROLE_LEAK_RE = re.compile(
    r"("
    r"\bfrom the role\b|"
    r"\brole profile\b|"
    r"\brole criterion\b|"
    r"\brole requirement\b|"
    r"\btarget role\b|"
    r"\bnot necessarily (?:in )?(?:the )?(?:uploaded )?document\b|"
    r"\bnot (?:explicitly )?(?:in|mentioned in|present in) the (?:uploaded )?document\b|"
    r"\bbeyond the (?:uploaded )?document\b|"
    r"\boutside the (?:uploaded )?document\b"
    r")",
    re.IGNORECASE,
)

_HYPOTHETICAL_MARKERS: tuple[str, ...] = (
    "hypothetically",
    "hypothetical",
    "if you were to",
    "if you had to",
    "if you added",
    "if you wanted to add",
    "how would you extend",
    "how would you add",
    "how might you add",
    "future enhancement",
    "future scope",
    "what if you introduced",
    "to extend this",
    "extend your",
    "would you consider adding",
    "how would you redesign",
    "how would you upgrade",
    "how would you scale",
    "how would you evolve",
)

_FACTUAL_PAST_CLAIM_MARKERS: tuple[str, ...] = (
    "how did you train",
    "how was your ai",
    "how does your ai",
    "how did you deploy",
    "how did you build your",
    "walk through the ai model",
    "describe the ai model you",
    "explain your trained",
    "why did you choose kubernetes",
    "why did you use redis",
    "how does your monitoring dashboard",
    "how did you implement the monitoring dashboard",
)

_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "your", "have", "were",
    "what", "when", "where", "which", "while", "would", "could", "should", "into",
    "about", "after", "before", "between", "their", "there", "these", "those",
    "been", "being", "does", "done", "each", "more", "most", "other", "some",
    "such", "than", "then", "them", "they", "very", "will", "how", "why", "who",
    "can", "you", "are", "was", "not", "but", "our", "out", "use", "used", "using",
    "explain", "describe", "discuss", "system", "project", "design", "approach",
    "ensure", "handle", "work", "works", "make", "made", "take", "given",
})

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_SPACE_RE = re.compile(r"\s+")
_REPEATED_FUNC_WORD_RE = re.compile(
    r"\b(the|and|or|of|to|in|is|are|do|does|a|an|for|with)\s+\1\b",
    re.IGNORECASE,
)
_PLACEHOLDER_RE = re.compile(
    r"(\{[a-z0-9_ -]+\}|\[(?:insert|todo|tbd|placeholder)[^\]]*\]|\btodo\b|\btbd\b)",
    re.IGNORECASE,
)
_BROKEN_GAP_RE = re.compile(
    r"\b(?:and|or|between)\s+[,.;:?!]|[,;:]\s*(?:and|or)\s*[,.;:?!]|\b(?:and|or)\s+(?:and|or)\b",
    re.IGNORECASE,
)
_TAUTOLOGY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bhow (?:do|does) ([^?.,;]{2,45}?) and ([^?.,;]{2,45}?) "
        r"(?:interact|communicate|connect|compare|differ|work together)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:role|interaction|relationship|connection|difference)s? "
        r"between ([^?.,;]{2,45}?) and ([^?.,;]{2,45}?)(?=[?.,;:]|\s+(?:in|on|for|during|within|and)\b|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bcompare ([^?.,;]{2,45}?) (?:and|with|vs\.?|versus) "
        r"([^?.,;]{2,45}?)(?=[?.,;:]|\s+(?:in|on|for|during|within|to)\b|$)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:of|for) ([^?.,;]{2,45}?) and ([^?.,;]{2,45}?) in your\b",
        re.IGNORECASE,
    ),
)
_DANGLING_END_WORDS: frozenset[str] = frozenset({
    "and", "or", "but", "the", "a", "an", "of", "between", "such", "their", "your", "its",
})

# Whole-word/phrase keyword groups for deterministic section extraction
_OBJECTIVE_TERMS: tuple[str, ...] = (
    "objective", "goal", "purpose", "problem statement", "aim",
)
_LIMITATION_TERMS: tuple[str, ...] = (
    "limitation", "future scope", "future work", "next step",
    "constraint", "planned", "enhancement", "challenge",
)
_TESTING_TERMS: tuple[str, ...] = (
    "test", "tested", "testing", "result", "metric", "efficiency", "accuracy",
    "voltage", "current", "power", "watt", "percent",
    "output", "performance", "benchmark", "latency",
)
_ALGO_LOGIC_TERMS: tuple[str, ...] = (
    "mode", "threshold", "algorithm", "logic",
    "decision", "compare", "comparison", "trigger", "condition",
    "rule", "control loop", "dry", "wet", "hybrid",
)
_WORKFLOW_TERMS: tuple[str, ...] = (
    "architecture", "workflow", "block diagram", "pipeline", "step", "flow",
)
_IMPLEMENTATION_TERMS: tuple[str, ...] = (
    "implement", "implemented", "implementation", "driver", "pin", "wiring",
    "circuit", "firmware", "code", "module", "switch", "mosfet", "sensor",
)
_TITLE_CONNECTOR_WORDS: frozenset[str] = frozenset({
    "and", "or", "of", "the", "for", "in", "to", "with", "on", "a", "an", "vs",
})
_PROCESS_OPERATOR_RE = re.compile(r"[<>]=?|==|!=|\d+\s*%")
_NUMERIC_VALUE_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_QUOTED_DESCRIPTION_RE = re.compile(
    r"(?:document describes|document states|document mentions|states that)"
    r"\s*:?\s*[\"']([^\"']{2,180})[\"']",
    re.IGNORECASE,
)
_DECISION_LOGIC_CLAIM_RE = re.compile(
    r"("
    r"\bdecision logic\b|"
    r"\bcontrol logic\b|"
    r"\bcontrol loop\b|"
    r"\bbranching logic\b|"
    r"\bedge cases for this behavior\b"
    r")",
    re.IGNORECASE,
)
_INLINE_PROCESS_CUE_RE = re.compile(
    r"("
    r"\b(?:if|when|unless|whenever|depending on|based on|triggers?|switches?|routes?|filters?|computes?|compares?)\b|"
    r"[<>]=?|==|!="
    r")",
    re.IGNORECASE,
)


class DocumentContext(BaseModel):
    """Structured facts extracted strictly from explicit text in an uploaded document."""

    title: str = ""
    objective: str = ""
    domain: str = ""
    technologies: list[str] = Field(default_factory=list)
    components: list[str] = Field(default_factory=list)
    architecture_workflow: list[str] = Field(default_factory=list)
    algorithms_logic: list[str] = Field(default_factory=list)
    implementation_details: list[str] = Field(default_factory=list)
    testing_metrics_results: list[str] = Field(default_factory=list)
    limitations_future_scope: list[str] = Field(default_factory=list)
    raw_excerpt: str = ""

    def all_documented_terms(self) -> set[str]:
        """Return lowercase explicit technologies and hardware/software components."""
        return {
            term.lower()
            for term in (self.technologies + self.components)
            if term and term.strip()
        }

    def anchor_tokens(self) -> set[str]:
        """Return meaningful content tokens extracted from the document for grounding checks."""
        combined = " ".join([
            self.title,
            self.objective,
            " ".join(self.technologies),
            " ".join(self.components),
            " ".join(self.architecture_workflow),
            " ".join(self.algorithms_logic),
            " ".join(self.implementation_details),
            " ".join(self.testing_metrics_results),
            " ".join(self.limitations_future_scope),
            self.raw_excerpt,
        ])
        return _tokenize_content(combined)

    def to_prompt_summary(self) -> str:
        """Render the structured context concisely for LLM prompts without inventing facts."""
        sections = [
            ("Title", self.title),
            ("Objective", self.objective),
            ("Domain", self.domain),
            ("Technologies", ", ".join(self.technologies)),
            ("Hardware / Software Components", ", ".join(self.components)),
            ("Architecture & Workflow", "; ".join(self.architecture_workflow[:6])),
            ("Algorithms & Decision Logic", "; ".join(self.algorithms_logic[:6])),
            ("Implementation Details", "; ".join(self.implementation_details[:6])),
            ("Testing, Metrics & Results", "; ".join(self.testing_metrics_results[:6])),
            ("Limitations & Future Scope", "; ".join(self.limitations_future_scope[:6])),
        ]
        return "\n".join(
            f"- {label}: {value if value else 'Not explicitly stated in document'}"
            for label, value in sections
        )


def _normalize_text(text: str) -> str:
    lowered = text.lower()
    stripped = _NON_ALNUM_RE.sub(" ", lowered)
    return _SPACE_RE.sub(" ", stripped).strip()


def _tokenize_content(text: str) -> set[str]:
    return {
        tok
        for tok in _normalize_text(text).split()
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _contains_term(haystack_lower: str, term: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])"
    return bool(re.search(pattern, haystack_lower))


def _singularize_phrase(phrase: str) -> str:
    """Normalize simple English plural endings on the final word for deduplication."""
    words = _normalize_text(phrase).split()
    while words and words[0] in ("the", "a", "an"):
        words.pop(0)
    if not words:
        return ""
    last = words[-1]
    if len(last) > 4 and last.endswith(("ches", "shes", "xes", "zes")):
        words[-1] = last[:-2]
    elif len(last) > 4 and last.endswith("ies"):
        words[-1] = last[:-3] + "y"
    elif len(last) > 3 and last.endswith("s") and not last.endswith(("ss", "us", "is")):
        words[-1] = last[:-1]
    return " ".join(words)


def _contains_term_or_plural(haystack_lower: str, term: str) -> bool:
    """Match a canonical term or its regular English plural with word boundaries."""
    escaped = re.escape(term.lower())
    pattern = rf"(?<![a-z0-9]){escaped}(?:es|s)?(?![a-z0-9])"
    return bool(re.search(pattern, haystack_lower))


def _contains_any_term(haystack_lower: str, terms: Sequence[str]) -> bool:
    """Return True if any whole word/phrase (or its regular plural) appears in ``haystack_lower``."""
    return any(_contains_term_or_plural(haystack_lower, term) for term in terms)


def _is_bare_heading(line: str) -> bool:
    """Return True if ``line`` looks like a heading or bare label rather than a process description."""
    stripped = line.strip()
    if not stripped or stripped.endswith(":"):
        return True
    # Inspect the body after a short heading prefix like "Slide 4: ..."
    body = stripped
    if ":" in stripped:
        prefix, rest = stripped.split(":", 1)
        if len(prefix.split()) <= 4 and rest.strip():
            body = rest.strip()
    words = [w for w in body.split() if any(ch.isalnum() for ch in w)]
    has_rule_or_number = bool(_PROCESS_OPERATOR_RE.search(body) or _NUMERIC_VALUE_RE.search(body))
    if len(words) < 5 and not has_rule_or_number:
        return True
    # Unpunctuated Title Case / ALL CAPS phrases without operators/metrics are headings
    if not body.endswith((".", "!", "?")) and not _PROCESS_OPERATOR_RE.search(body):
        alpha_words = [
            re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", w)
            for w in words
        ]
        alpha_words = [w for w in alpha_words if w]
        if alpha_words and all(
            w[0].isupper() or w.lower() in _TITLE_CONNECTOR_WORDS
            for w in alpha_words
        ):
            return True
    return False


def _has_documented_process_evidence(doc_context: DocumentContext) -> bool:
    """Return True if ``doc_context`` contains substantive workflow, rule, or decision-logic text."""
    if any(not _is_bare_heading(line) for line in doc_context.algorithms_logic):
        return True
    if any(not _is_bare_heading(line) for line in doc_context.architecture_workflow):
        return True
    for raw_line in doc_context.raw_excerpt.splitlines():
        cleaned_line = raw_line.strip(" \t\u2022-*\u2013\u2014")
        if not cleaned_line or _is_bare_heading(cleaned_line):
            continue
        if _contains_any_term(cleaned_line.lower(), _ALGO_LOGIC_TERMS) or _INLINE_PROCESS_CUE_RE.search(
            cleaned_line
        ):
            return True
    return False


def _match_catalog(text_lower: str, catalog: Sequence[str]) -> list[str]:
    matched: list[str] = []
    seen: set[str] = set()
    for term in catalog:
        canonical = _singularize_phrase(term)
        if canonical and canonical not in seen and _contains_term_or_plural(text_lower, term):
            matched.append(term)
            seen.add(canonical)
    return matched


def _infer_domain(text_lower: str) -> str:
    scores = {
        "Embedded Systems / Hardware": sum(1 for t in _EMBEDDED_HINTS if _contains_term(text_lower, t)),
        "Machine Learning / AI": sum(1 for t in _ML_HINTS if _contains_term(text_lower, t)),
        "Data Analytics": sum(1 for t in _DATA_HINTS if _contains_term(text_lower, t)),
        "Software / Web Engineering": sum(1 for t in _WEB_HINTS if _contains_term(text_lower, t)),
    }
    best_domain, best_score = max(scores.items(), key=lambda pair: pair[1])
    return best_domain if best_score > 0 else ""


def extract_document_context(
    document_text: str,
    *,
    extra_skills: Sequence[str] | None = None,
    max_excerpt_chars: int = 6000,
) -> DocumentContext:
    """Deterministically extract structured project/resume context from explicit text only."""
    cleaned_raw = (document_text or "").replace("\r\n", "\n").strip()
    if not cleaned_raw:
        return DocumentContext()

    text_lower = cleaned_raw.lower()
    lines = [
        line.strip(" \t\u2022-*\u2013\u2014")
        for line in cleaned_raw.splitlines()
        if line.strip(" \t\u2022-*\u2013\u2014")
    ]

    technologies = _match_catalog(text_lower, _TECHNOLOGY_TERMS)
    # Include caller-supplied skills ONLY if they actually appear in document_text.
    seen_tech = {t.lower() for t in technologies}
    for skill in extra_skills or []:
        if isinstance(skill, str):
            s = skill.strip()
            if s and s.lower() not in seen_tech and _contains_term(text_lower, s):
                technologies.append(s)
                seen_tech.add(s.lower())

    components = _match_catalog(text_lower, _COMPONENT_TERMS)
    domain = _infer_domain(text_lower)

    title = lines[0][:160] if lines else ""
    objective = ""
    workflow: list[str] = []
    algorithms: list[str] = []
    implementation: list[str] = []
    testing_results: list[str] = []
    limitations_future: list[str] = []

    for line in lines:
        low = line.lower()
        clipped = line[:220]
        if not objective and _contains_any_term(low, _OBJECTIVE_TERMS):
            objective = clipped
        if _contains_any_term(low, _LIMITATION_TERMS):
            limitations_future.append(clipped)
        elif "%" in low or _contains_any_term(low, _TESTING_TERMS):
            testing_results.append(clipped)
        elif _contains_any_term(low, _ALGO_LOGIC_TERMS):
            if not _is_bare_heading(clipped):
                algorithms.append(clipped)
        elif _contains_any_term(low, _WORKFLOW_TERMS):
            workflow.append(clipped)
        elif _contains_any_term(low, _IMPLEMENTATION_TERMS):
            implementation.append(clipped)

    return DocumentContext(
        title=title,
        objective=objective,
        domain=domain,
        technologies=technologies,
        components=components,
        architecture_workflow=workflow[:8],
        algorithms_logic=algorithms[:8],
        implementation_details=implementation[:8],
        testing_metrics_results=testing_results[:8],
        limitations_future_scope=limitations_future[:8],
        raw_excerpt=cleaned_raw[:max_excerpt_chars],
    )


def _is_hypothetical_question(question: str) -> bool:
    low = question.lower()
    return any(marker in low for marker in _HYPOTHETICAL_MARKERS)


def _has_factual_undocumented_claim(question: str) -> bool:
    low = question.lower()
    return any(marker in low for marker in _FACTUAL_PAST_CLAIM_MARKERS)


def _is_near_duplicate(candidate: str, existing_questions: Sequence[str]) -> bool:
    norm_cand = _normalize_text(candidate)
    cand_tokens = _tokenize_content(candidate)
    for other in existing_questions:
        if _normalize_text(other) == norm_cand:
            return True
        other_tokens = _tokenize_content(other)
        if cand_tokens and other_tokens:
            union = cand_tokens | other_tokens
            if union and (len(cand_tokens & other_tokens) / len(union)) >= 0.75:
                return True
    return False


def _implemented_text_lower(doc_context: DocumentContext) -> str:
    """Return text excluding the limitations/future-scope lines to avoid confusing future ideas with facts."""
    future_set = {line.lower() for line in doc_context.limitations_future_scope}
    raw_lines = [
        line
        for line in doc_context.raw_excerpt.splitlines()
        if line.strip(" \t\u2022-*\u2013\u2014").lower() not in future_set
    ]
    return "\n".join(raw_lines).lower()


def _validate_question_quality(question: str) -> tuple[bool, str]:
    """Reject malformed, placeholder, truncated, or tautological questions without hurting valid prose."""
    if _PLACEHOLDER_RE.search(question):
        return False, "Question contains an unfilled placeholder token."
    if _BROKEN_GAP_RE.search(question):
        return False, "Question contains broken spacing or empty conjunction slot."
    if _REPEATED_FUNC_WORD_RE.search(question):
        return False, "Question contains repeated consecutive words."
    if question.count("(") != question.count(")") or question.count('"') % 2 != 0:
        return False, "Question contains unbalanced parentheses or quotes."
    if question.endswith(("...", ",", ":", ";")):
        return False, "Question appears truncated or incomplete."
    if question[-1] not in ("?", "."):
        return False, "Question lacks proper terminal punctuation."

    body_words = _normalize_text(question).split()
    if len(body_words) < 4:
        return False, "Question is too brief to be a coherent interview question."
    if body_words[-1] in _DANGLING_END_WORDS:
        return False, "Question ends with a dangling word."

    for pattern in _TAUTOLOGY_PATTERNS:
        for match in pattern.finditer(question):
            left = _singularize_phrase(match.group(1))
            right = _singularize_phrase(match.group(2))
            if left and right and left == right:
                return False, f"Tautological self-comparison between equivalent terms: '{left}'."

    return True, "ok"


def _find_undocumented_role_terms(
    question_lower: str,
    doc_lower: str,
    role_skills: Sequence[str] | None = None,
) -> list[str]:
    """Return role/web/infra technologies referenced in ``question_lower`` but absent from ``doc_lower``."""
    check_terms: list[str] = list(_ROLE_TECH_EXTENSION_TERMS)
    seen = {t.lower() for t in check_terms}
    for skill in role_skills or []:
        if isinstance(skill, str):
            s = skill.strip()
            # Skip ultra-short ambiguous tokens (e.g., "C", "R") from substring-free leakage checks
            if len(s) >= 2 and s.lower() not in seen:
                check_terms.append(s)
                seen.add(s.lower())

    undocumented: list[str] = []
    for term in check_terms:
        if _contains_term_or_plural(question_lower, term) and not _contains_term_or_plural(doc_lower, term):
            undocumented.append(term)
    return undocumented


def rationale_leaks_role_source(rationale: str | None) -> bool:
    """Return True if a rationale explicitly attributes content to the role profile instead of the document."""
    if not isinstance(rationale, str) or not rationale.strip():
        return False
    return bool(_RATIONALE_ROLE_LEAK_RE.search(rationale))


def is_role_based_extension(
    question: str,
    doc_context: DocumentContext,
    *,
    rationale: str | None = None,
    role_skills: Sequence[str] | None = None,
) -> tuple[bool, list[str]]:
    """Detect whether a hypothetical question injects undocumented role/infra technologies or role rationale."""
    q_lower = question.lower()
    doc_lower = doc_context.raw_excerpt.lower()
    undocumented = _find_undocumented_role_terms(q_lower, doc_lower, role_skills=role_skills)
    leaks_rationale = rationale_leaks_role_source(rationale)
    return bool(undocumented or leaks_rationale), undocumented


def validate_question_grounding(
    question: str,
    category: str,
    doc_context: DocumentContext,
    *,
    interview_mode: str = INTERVIEW_MODE_PROJECT_GROUNDED,
    existing_questions: Sequence[str] = (),
    rationale: str | None = None,
    role_skills: Sequence[str] | None = None,
) -> tuple[bool, str]:
    """Validate one candidate question against extracted document context, rationale, and mode."""
    if not isinstance(question, str):
        return False, "Question must be a string."
    cleaned = question.strip()
    if len(cleaned) < 15:
        return False, "Question is empty or too short."
    if category not in VALID_QUESTION_CATEGORIES:
        return False, f"Unsupported question category: {category!r}."
    quality_ok, quality_reason = _validate_question_quality(cleaned)
    if not quality_ok:
        return False, quality_reason
    if _is_near_duplicate(cleaned, existing_questions):
        return False, "Duplicate or near-duplicate question."

    if category == QUESTION_CATEGORY_GENERAL_ROLE:
        if interview_mode == INTERVIEW_MODE_PROJECT_GROUNDED:
            return False, "General role-based questions are excluded in project-grounded mode."
        return True, "ok"

    q_lower = cleaned.lower()
    doc_lower = doc_context.raw_excerpt.lower()
    impl_lower = _implemented_text_lower(doc_context)
    is_hypothetical = _is_hypothetical_question(cleaned)

    # Reject unrelated DSA unless explicitly present in the document.
    for dsa_term in _UNRELATED_DSA_TERMS:
        if _contains_term(q_lower, dsa_term) and not _contains_term(doc_lower, dsa_term):
            return False, f"Unrelated DSA concept not in document: {dsa_term}."

    # Require at least one explicit document anchor (component/tech match or >= 2 content tokens).
    doc_terms = doc_context.all_documented_terms()
    has_term_anchor = any(_contains_term(q_lower, term) for term in doc_terms)
    q_tokens = _tokenize_content(cleaned)
    shared_tokens = q_tokens & doc_context.anchor_tokens()
    if not has_term_anchor and len(shared_tokens) < 2:
        return False, "Question does not reference explicit document content."

    if category == QUESTION_CATEGORY_ROLE_EXTENSION:
        if interview_mode == INTERVIEW_MODE_PROJECT_GROUNDED:
            return False, "Role-based hypothetical extensions are excluded in project-grounded mode."
        if not is_hypothetical:
            return False, "Role-based extension question must be explicitly framed as hypothetical."
        return True, "ok"

    if category == QUESTION_CATEGORY_DOCUMENT_GROUNDED:
        if interview_mode == INTERVIEW_MODE_PROJECT_GROUNDED and rationale_leaks_role_source(rationale):
            return False, "Rationale attributes question content to the role profile instead of the document."
        if is_hypothetical and any(
            _contains_term(q_lower, term) and not _contains_term(impl_lower, term)
            for term in (_AI_ML_CLAIM_TERMS + _INFRA_FEATURE_CLAIM_TERMS)
        ):
            return False, "Hypothetical extension about undocumented feature must be labeled hypothetical."
        for claim_term in _AI_ML_CLAIM_TERMS + _INFRA_FEATURE_CLAIM_TERMS:
            if _contains_term(q_lower, claim_term) and not _contains_term(impl_lower, claim_term):
                return False, f"Assumes undocumented technology/feature as implemented: {claim_term}."
        if _has_factual_undocumented_claim(cleaned):
            # Guard against phrasing that presupposes an undocumented feature
            return False, "Question presupposes an undocumented implementation."
        if _DECISION_LOGIC_CLAIM_RE.search(cleaned):
            quoted_match = _QUOTED_DESCRIPTION_RE.search(cleaned)
            if quoted_match and _is_bare_heading(quoted_match.group(1)):
                return (
                    False,
                    "Quoted document excerpt is a heading or label without documented decision logic.",
                )
            if not _has_documented_process_evidence(doc_context):
                return (
                    False,
                    "Document lacks substantive decision-logic or process evidence for this question.",
                )
        return True, "ok"

    # category == QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION (document-only hypothetical)
    if not is_hypothetical:
        return False, "Extension question must be explicitly framed as hypothetical."
    has_role_leak, leaked_terms = is_role_based_extension(
        cleaned,
        doc_context,
        rationale=rationale,
        role_skills=role_skills,
    )
    if has_role_leak:
        if leaked_terms:
            return (
                False,
                "Hypothetical extension introduces undocumented role/infrastructure "
                f"technology ({', '.join(leaked_terms[:3])}); label as role_based_extension.",
            )
        return (
            False,
            "Rationale attributes hypothetical extension to the role profile "
            "instead of the uploaded document; label as role_based_extension.",
        )
    return True, "ok"


def build_document_grounded_fallback_items(
    doc_context: DocumentContext,
    *,
    count: int = 5,
    exclude_questions: Sequence[str] = (),
) -> list[tuple[str, str, str]]:
    """Build honest deterministic questions strictly from extracted document context."""
    candidates: list[tuple[str, str, str]] = []

    # Deduplicate components by canonical singular form so singular/plural variants never pair together
    components: list[str] = []
    seen_comp: set[str] = set()
    for comp in doc_context.components:
        canon = _singularize_phrase(comp)
        if canon and canon not in seen_comp:
            components.append(comp)
            seen_comp.add(canon)
    techs = doc_context.technologies
    primary_anchor = components[0] if components else (techs[0] if techs else "")

    # 1. Core component / hardware-software architecture questions (only genuinely distinct pairs)
    distinct_pairs = [
        (components[i], components[i + 1])
        for i in range(0, len(components) - 1, 2)
        if _singularize_phrase(components[i]) != _singularize_phrase(components[i + 1])
    ]
    if distinct_pairs:
        c1, c2 = distinct_pairs[0]
        candidates.append((
            f"How do {c1} and {c2} interact in your described system, and what interface "
            "or safety constraints govern that connection?",
            f"Directly grounded in documented components: {c1} and {c2}.",
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ))
    if len(distinct_pairs) >= 2:
        c3, c4 = distinct_pairs[1]
        candidates.append((
            f"Explain the role of {c3} and {c4} in your documented design, including "
            "how you verify they behave reliably.",
            f"Directly grounded in documented components: {c3} and {c4}.",
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ))

    # 2. Algorithms / modes / decision logic (only substantive descriptions, never bare headings)
    for algo_line in doc_context.algorithms_logic:
        if not _is_bare_heading(algo_line):
            snippet = algo_line[:140]
            candidates.append((
                f"Your document describes: \"{snippet}\". Walk through the decision logic "
                "and edge cases for this behavior.",
                "Directly grounded in documented control/decision logic.",
                QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            ))
            break

    # 3. Technology choice & implementation details
    if techs:
        tech_label = techs[0]
        candidates.append((
            f"Why is {tech_label} a suitable choice for the implementation described in "
            "your document, and what trade-offs does it introduce?",
            f"Directly grounded in documented technology: {tech_label}.",
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ))

    # 4. Testing, metrics, and results
    if doc_context.testing_metrics_results:
        res_snippet = doc_context.testing_metrics_results[0][:140]
        candidates.append((
            f"Based on your documented testing or metrics (\"{res_snippet}\"), what "
            "measurement errors or test limitations could affect your conclusions?",
            "Directly grounded in documented testing and results.",
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ))

    # 5. Explicitly framed hypothetical extension grounded on a real documented component
    if primary_anchor:
        candidates.append((
            f"Hypothetically, if you were to extend your documented {primary_anchor}-based "
            "design to handle higher scale or harsher operating conditions, what would you "
            "redesign first and why?",
            f"Clearly framed hypothetical extension building on documented {primary_anchor}.",
            QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ))
    if doc_context.limitations_future_scope:
        lim_snippet = doc_context.limitations_future_scope[0][:120]
        candidates.append((
            f"If you were to extend your project to address the future scope noted in your "
            f"document (\"{lim_snippet}\"), how would you validate it safely?",
            "Clearly framed hypothetical extension tied to documented limitations/future scope.",
            QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ))

    selected: list[tuple[str, str, str]] = []
    seen: list[str] = list(exclude_questions)
    for q_text, rationale, category in candidates:
        if len(selected) >= count:
            break
        ok, _ = validate_question_grounding(
            q_text,
            category,
            doc_context,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
            existing_questions=seen,
        )
        if ok:
            selected.append((q_text, rationale, category))
            seen.append(q_text)
    return selected
