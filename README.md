<h1 align="center">Mock Interview AI</h1>

<p align="center">
  <strong>AI-powered interview preparation, multi-dimensional evaluation, and candidate intelligence platform</strong>
</p>

<p align="center">
  <a href="https://github.com/Shreyanshi-07/mock-interview-ai/actions/workflows/ci.yml">
    <img src="https://github.com/Shreyanshi-07/mock-interview-ai/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
  <img src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/coverage-84%25-brightgreen" alt="Coverage">
  <img src="https://img.shields.io/badge/tests-52%20passing-brightgreen" alt="Tests">
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="License">
  <img src="https://img.shields.io/badge/docker-ready-2496ED?logo=docker&logoColor=white" alt="Docker">
  <img src="https://img.shields.io/badge/linting-ruff-261230?logo=ruff&logoColor=white" alt="Ruff">
</p>

---

Mock Interview AI is an end-to-end career preparation system that generates **resume-grounded interview questions**, evaluates candidate answers across **5 scoring dimensions** using structured Gemini LLM outputs, coaches behavioral answers through a **STAR decomposition engine**, and tracks growth over time with a **longitudinal candidate intelligence dashboard**. It runs fully offline with deterministic mock data — no API key required to clone and test.

## 🚀 Live Demo

**[Try Mock Interview AI →](https://mock-interview-ai-mjmd48veraxfue7bh4qivx.streamlit.app/)**

> Register with any email/password to explore all features. No real data is collected.

---

## 📸 Screenshots

<details>
<summary><strong>Click to expand screenshots</strong></summary>

### Login & Authentication
![Login](assets/homepage.png)

### Performance & Readiness Dashboard
*(Dashboard screenshot pending — `assets/dashboard.png` has not been captured yet.)*

### AI Interview Evaluation
![Evaluation Scores](assets/ev1.png)

### Detailed Feedback & Verdicts
![Feedback Detail](assets/ev2.png)

### Competency Breakdown
![Competency](assets/ev3.png)

### PDF Assessment Report
![Report](assets/report1.png)
![Report Detail](assets/report2.png)

</details>

> **📷 Screenshots needed:** Capture updated screenshots of the new Candidate Intelligence Dashboard (readiness score, competency scorecard, Plotly trend charts, strengths/weaknesses diagnostics) and the STAR Coach Story Bank when ready.

---

## ✨ Why This Is Different

This is not an LLM wrapper that sends questions to an API and displays the response. It is a structured AI evaluation system with engineering depth at every layer:

### Resume-Grounded Interviewing
Questions are generated from **extracted resume text** (via PyMuPDF), not generic role prompts. Each question includes a rationale explaining why it was selected based on the candidate's actual experience, skills, and projects.

### Multi-Dimensional Evaluation Engine
Every candidate answer is scored across **5 independent dimensions** — Technical Knowledge, Communication Clarity, Problem Solving, Confidence, and Answer Relevance — with a **relevance penalty** that automatically downgrades off-topic answers regardless of eloquence.

### Interviewer-Style Verdicts
Beyond numerical scores, the system generates an **interviewer verdict** (hiring recommendation), identifies **what was missing** from the answer, suggests a **better strategy** for a 10/10 response, and poses a realistic **follow-up drill-down question**.

### Behavioral STAR Intelligence
Behavioral answers are decomposed into Situation → Task → Action → Result with **per-component weighted scoring** (0–10), an AI-rewritten model response, and a persistent **Story Bank** for archiving polished STAR stories across sessions.

### Candidate Intelligence Dashboard
Historical interview and STAR data are aggregated into a **composite readiness index** (0–100, weighted: 60% Technical + 20% STAR + 20% Career), **6-dimension competency scorecards** with trend deltas, **longitudinal Plotly charts** filterable by time period, automated **strength/weakness diagnostics**, and a prescriptive **"What Should I Practice Next?"** recommendation engine.

### Resilient AI Architecture
All LLM interactions use **Pydantic-validated structured outputs** (`response_schema`). When Gemini is unavailable (offline, quota exhausted, malformed response), the system gracefully degrades to **deterministic mock fallbacks** — ensuring the application remains fully demonstrable and testable without any API key.

### Executive PDF Reporting
Generate downloadable **multi-page PDF assessment reports** via ReportLab containing competency radar charts, per-question score breakdowns, detailed feedback, and hiring recommendations.

---

## 🏗️ Architecture

```text
┌─────────────────────────────────────────────────────────────┐
│                      Streamlit UI Layer                     │
│                                                             │
│  Dashboard │ Mock Interview │ STAR Coach │ Resume Analyzer  │
│  Job Match │ Learning Roadmap │ AI Recruiter Simulation    │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│                     Service Layer                           │
│                                                             │
│  LLM Service ──── Structured Pydantic Outputs (Schemas)    │
│  Feedback Service ── 5-Dimension Evaluation + Verdicts     │
│  Analytics Service ── Readiness Index + Trend Computation  │
│  STAR Coach Service ── Behavioral Decomposition Engine     │
│  Report Service ──── ReportLab PDF Generation              │
│  Auth Service ──── bcrypt Password Hashing                 │
│  Resume / Job Match / Roadmap / Recruiter Services         │
└──────────────────────────┬──────────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
┌───────▼────────┐  ┌──────▼───────┐  ┌───────▼────────┐
│  Google Gemini │  │  SQLAlchemy  │  │   ReportLab    │
│  Structured    │  │  Repository  │  │   PDF Engine   │
│  Output API    │  │  Layer /     │  │   + Matplotlib │
│  + Mock        │  │  SQLite DB   │  │   Radar Charts │
│  Fallbacks     │  │              │  │                │
└────────────────┘  └──────────────┘  └────────────────┘
```

### Key Design Patterns

| Pattern | Implementation | Purpose |
|---|---|---|
| Repository / Service separation | 5 repositories + 14 services | UI never touches SQL directly |
| Structured LLM outputs | Pydantic schemas → `response_schema` | Type-safe AI responses, no string parsing |
| Deterministic fallbacks | Mock data generators per schema | Offline-first testability |
| Multi-tenant isolation | All queries scoped to `user_id` | Users see only their own data |
| Auth guard pattern | `AuthService.require_auth()` on every page | No unauthenticated data access |

---

## 🔬 AI Evaluation Pipeline

How a candidate answer moves through the system:

```text
Candidate Answer
       │
       ▼
Input Sanitization ──── XML-tagged to prevent prompt injection
       │
       ▼
Prompt Construction ──── System instruction + question context + role + difficulty
       │
       ▼
Gemini Structured Output ──── response_schema=FeedbackReport (Pydantic)
       │
       ▼
Score Validation ──── Clamp 0–10, enforce relevance penalty, fill defaults
       │
       ▼
5-Dimension Scoring ──── Technical · Communication · Problem Solving · Confidence · Relevance
       │
       ▼
Rich Feedback ──── Verdict · What Was Missing · Better Strategy · Follow-Up Question
       │
       ▼
Database Persistence ──── Interview → QuestionEvaluation → FeedbackBullet (ORM)
       │
       ▼
Analytics Aggregation ──── Readiness Index · Competency Scorecard · Trend Charts
       │
       ▼
PDF Report Generation ──── Radar chart + per-question breakdown + recommendations
```

**Relevance Penalty:** If the answer is unrelated to the question, `relevance_score`, `technical_score`, and `problem_solving` are all clamped ≤ 2 — regardless of writing quality. This prevents gaming the evaluator with articulate but off-topic responses.

**Fallback Behavior:** If Gemini returns malformed JSON, exceeds quota (HTTP 429), or is unreachable, the system returns a deterministic mock evaluation with baseline scores and diagnostic feedback. The application never crashes due to an external API failure.

---

## ⚙️ Engineering Highlights

| Feature | Problem Solved |
|---|---|
| **Pydantic structured LLM outputs** | Eliminates brittle regex/JSON parsing of free-text AI responses |
| **Centralized LLM abstraction** | Single `generate_structured_output()` function serves all 6 AI tools with retry + fallback |
| **Deterministic offline mode** | Application is fully usable without a Gemini API key — critical for CI, demos, and reviews |
| **Prompt injection defense** | Candidate answers wrapped in `<candidate_response>` XML tags with explicit ignore instructions |
| **Relevance penalty system** | Off-topic answers are mathematically penalized, not just noted in text feedback |
| **Repository/Service separation** | 5 repositories isolate SQL; 14 services own business logic; pages handle only presentation |
| **Multi-tenant user isolation** | Every query is scoped to the authenticated `user_id` — verified by dedicated isolation tests |
| **Longitudinal analytics engine** | Composite readiness index, 6-dimension scorecards with trend deltas, time-filtered Plotly charts |
| **STAR Story Bank** | Persistent behavioral answer archive with per-component scoring and AI-rewritten model responses |
| **ReportLab PDF generation** | Dynamic multi-page PDF reports with radar charts, score tables, and hiring recommendations |
| **Multi-stage Docker build** | Builder installs dependencies; runtime image is non-root `python:3.11-slim-bullseye` |
| **3-job GitHub Actions CI** | Lint (Ruff) → Test (pytest + 80% coverage gate) → Docker Build + Smoke Test |

---

## 🧪 Testing

```text
52 tests passing · 84% coverage · 0 failures
```

| Test Category | What It Verifies |
|---|---|
| **Database & Repository** | CRUD operations, cascade deletes, foreign key constraints |
| **Multi-user isolation** | User A cannot see User B's interviews, STAR stories, or analytics |
| **Feedback evaluation** | Score clamping, relevance penalties, structured output validation |
| **LLM fallback resilience** | Missing API key, HTTP 429 quota errors, malformed JSON recovery |
| **Resume grounding** | Extracted resume text reaches Gemini prompt construction |
| **Analytics computations** | Readiness index formula, competency scorecard deltas, time-period filtering |
| **Dashboard recommendation** | "What Should I Practice Next" engine produces correct diagnostic prescriptions |
| **Page compilation** | All 7 pages parse and compile without import errors |
| **PDF report generation** | ReportLab produces valid multi-page PDF buffers |
| **Resume parsing** | PyMuPDF extracts text from valid and empty PDFs |

### Running Tests

```bash
# Full suite with coverage
pytest tests/ -v --cov=app --cov-fail-under=80

# Quick run
pytest tests/ -q
```

---

## 🔄 CI/CD Pipeline

```text
Push / Pull Request
        │
   ┌────▼─────┐
   │   Lint   │  ruff check . (import order, unused imports, style, bugs)
   └────┬─────┘
        │
   ┌────▼──────┐
   │   Test    │  pytest + coverage ≥ 80% threshold
   │           │  USE_MOCK_DATA=true (no API key required)
   └────┬──────┘
        │
   ┌────▼───────────┐
   │  Docker Build  │  Multi-stage image build
   │  + Smoke Test  │  Container boots → health endpoint responds HTTP 200
   └────────────────┘
```

- **No paid API calls in CI.** Tests run in deterministic mock mode.
- **Coverage gate enforced.** PR fails if coverage drops below 80%.
- **Docker verified in CI.** The container build and health check run on `ubuntu-latest` in GitHub Actions (Docker Desktop is not required locally).

---

## 🐳 Docker

### Quick Start with Docker Compose

```bash
# 1. Configure environment
cp .env.example .env
# Edit .env and set GEMINI_API_KEY (or leave blank for mock mode)

# 2. Build and run
docker compose up --build

# 3. Open http://localhost:8501
```

### Manual Docker Build

```bash
docker build -t mock-interview-ai .
docker run -p 8501:8501 \
  -e USE_MOCK_DATA=true \
  -v mock_data:/app/data \
  mock-interview-ai
```

### Database Persistence

The application uses **SQLite with a named Docker volume** (`mock_interview_data`). This was chosen over PostgreSQL because:

- SQLite is sufficient for a single-instance deployment
- No additional database container to manage
- Zero configuration — works immediately
- The volume survives container rebuilds (`docker compose up --build`)
- Data is only destroyed by explicitly removing the volume (`docker compose down -v`)
- The `DATABASE_URL` environment variable supports PostgreSQL URLs without code changes if multi-instance scaling is needed in the future

### Security

- Runs as **non-root user** (`appuser`, UID 1001)
- **No secrets baked into image layers** — API keys injected at runtime via environment variables
- Minimal `python:3.11-slim-bullseye` base image
- `.dockerignore` excludes `.env`, `venv/`, `data/`, `.git/`, test artifacts

---

## 🛠️ Local Development Setup

### Prerequisites

- Python 3.11+
- pip

### Setup

```bash
# Clone
git clone https://github.com/Shreyanshi-07/mock-interview-ai.git
cd mock-interview-ai

# Create virtual environment
python -m venv venv

# Activate (choose your OS)
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# Install pinned dependencies from lockfiles (reproducible Python 3.11 environment)
pip install -r requirements.lock -r requirements-dev.lock

# To update lockfiles after editing requirements.txt or requirements-dev.txt (requires uv):
# uv pip compile --universal --python-version 3.11 requirements.txt -o requirements.lock
# uv pip compile --universal --python-version 3.11 --constraint requirements.lock requirements-dev.txt -o requirements-dev.lock

# Configure environment
cp .env.example .env
# Edit .env — set GEMINI_API_KEY or leave blank for mock mode

# Run tests
pytest tests/ -v --cov=app

# Run linter
ruff check .

# Start the application
streamlit run main.py
# → Opens at http://localhost:8501
```

### Running in Mock Mode (No API Key)

Set `USE_MOCK_DATA=True` in `.env` or leave `GEMINI_API_KEY` blank. All AI features will use deterministic mock responses — interview questions, evaluations, STAR coaching, resume analysis, job matching, roadmaps, and recruiter simulations all work without external API calls.

---

## 🔐 Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `GEMINI_API_KEY` | No | *(empty)* | Google Gemini API key. If blank, application runs in mock/offline mode with deterministic responses. |
| `DATABASE_URL` | No | `sqlite:///data/interviews.db` | SQLAlchemy connection string. Supports SQLite and PostgreSQL URLs. |
| `USE_MOCK_DATA` | No | `False` | Set to `True` to force offline mode regardless of API key availability. Used in CI. |

---

## 📁 Project Structure

```text
mock-interview-ai/
├── app/
│   ├── database/
│   │   ├── connection.py          # SQLAlchemy engine, session factory, SQLite pragmas
│   │   └── models.py             # ORM models: User, Interview, QuestionEvaluation, STAREvaluation, etc.
│   ├── repository/
│   │   ├── interview_repository.py
│   │   ├── star_repository.py
│   │   ├── resume_repository.py
│   │   ├── job_match_repository.py
│   │   └── user_repository.py
│   ├── services/
│   │   ├── llm_service.py        # Centralized Gemini client + structured output + mock fallbacks
│   │   ├── schemas.py            # Pydantic models for all structured LLM outputs
│   │   ├── feedback_service.py   # 5-dimension evaluation engine + relevance penalty
│   │   ├── analytics_service.py  # Readiness index, scorecards, trends, recommendations
│   │   ├── auth_service.py       # bcrypt authentication + session management
│   │   ├── report_service.py     # ReportLab PDF generation
│   │   ├── chart_service.py      # Matplotlib radar charts
│   │   ├── star_coach_service.py # STAR decomposition + evaluation
│   │   └── ...                   # resume, job_match, roadmap, recruiter, skill services
│   └── pages/
│       ├── 0_Dashboard.py        # Candidate Intelligence Hub
│       ├── 1_Mock_Interview.py   # Single-question stepper wizard
│       ├── 2_Resume_Analyzer.py  # ATS resume scoring
│       ├── 3_Job_Match.py        # Job description gap analysis
│       ├── 4_Learning_Roadmap.py # Personalized study plan
│       ├── 5_AI_Recruiter.py     # Simulated recruiter evaluation
│       └── 6_STAR_Coach.py       # Behavioral STAR coaching + Story Bank
├── tests/
│   ├── test_database.py          # Repository CRUD, cascades, isolation
│   ├── test_dashboard_analytics.py # Readiness formulas, scorecards, recommendations
│   ├── test_feedback_service.py  # Evaluation scoring, clamping, edge cases
│   ├── test_grounding_and_fallbacks.py # LLM fallback, prompt injection, offline mode
│   ├── test_llm_service.py       # Structured output schema validation
│   ├── test_pages_import.py      # Page compilation verification
│   ├── test_reporting_services.py # PDF generation
│   └── test_resume_service.py    # PDF text extraction
├── .github/workflows/ci.yml     # 3-job CI: Lint → Test → Docker Build
├── Dockerfile                    # Multi-stage, non-root, slim-bullseye
├── docker-compose.yml            # SQLite volume + env_file configuration
├── pyproject.toml                # Ruff lint config + pytest settings
├── requirements.txt              # Production direct dependencies (bounded ranges)
├── requirements.lock             # Locked production dependencies (Python 3.11+, universal)
├── requirements-dev.txt          # Test/lint direct dependencies (pytest, ruff)
├── requirements-dev.lock         # Locked test/lint dependencies (constrained by requirements.lock)
├── .env.example                  # Documented environment template
├── .streamlit/config.toml        # Headless server configuration
└── main.py                       # Application entry point + authentication + navigation
```

---

## 🛡️ Security

### Implemented

- **Environment-based secrets** — `GEMINI_API_KEY` loaded from `.env` at runtime; never committed to source or baked into Docker layers
- **No committed credentials** — Secret scan verified across all tracked files; `.gitignore` covers `.env`, `*.db`
- **bcrypt password hashing** — User passwords stored as salted bcrypt hashes, never plaintext
- **User-scoped repository queries** — All database queries filter by authenticated `user_id`
- **Authentication guards** — `AuthService.require_auth()` called on every page before any data access
- **Prompt injection defense** — Candidate answers wrapped in `<candidate_response>` XML tags with explicit system instructions to ignore embedded instructions
- **Input sanitization** — Score values clamped to 0–10 range; string fields populated with safe defaults
- **Non-root Docker container** — Application runs as `appuser` (UID 1001)
- **Mock mode for CI** — No real API calls or credentials required in automated testing

### Future Improvements

- Rate limiting on authentication endpoints
- CSRF protection for form submissions
- Content Security Policy headers
- Session expiration and token rotation
- Input length limits on text areas

---

## 🧠 Key Engineering Decisions

### Why Streamlit?
Streamlit provides rapid prototyping of data-heavy, multi-page applications with built-in state management, file upload handling, and interactive charting — directly appropriate for an AI evaluation platform that needs charts, forms, file uploads, and real-time feedback. For a portfolio project demonstrating AI engineering depth, Streamlit keeps the focus on the intelligence layer rather than frontend framework boilerplate.

### Why SQLite?
SQLite is sufficient for a single-instance deployment. It requires zero configuration, no additional services, and works identically in local development, Docker containers, and CI. The repository layer abstracts the database — swapping to PostgreSQL requires only changing `DATABASE_URL` without any code modifications.

### Why Repository/Service Separation?
The 7 Streamlit pages never execute SQL directly. Repositories own data access (5 files, ~200 lines). Services own business logic (14 files, ~1200 lines). This separation means the analytics engine can be unit-tested against mock data without Streamlit, and the database can be swapped without touching evaluation logic.

### Why Structured LLM Outputs?
Pydantic schemas passed to Gemini's `response_schema` parameter guarantee type-safe, validated JSON responses. This eliminates the fragile regex/string-parsing approach common in LLM integrations and enables compile-time schema validation, IDE autocompletion, and automatic fallback generation from schema defaults.

### Why Deterministic Fallback?
The application must remain demonstrable when Gemini is unavailable — during CI runs, recruiter demos, offline development, or API quota exhaustion. Every AI call has a corresponding mock generator that returns structurally identical data, ensuring 100% feature parity in offline mode.

### Why Not Microservices?
A 7-page Streamlit application with 14 services and 5 repositories is appropriately served by a modular monolith. Introducing API gateways, message queues, or service mesh would add operational complexity without solving any actual scaling problem at this project's usage level.

---

## 🗺️ Roadmap

- [x] Resume-grounded interview question generation
- [x] 5-dimension AI evaluation with relevance penalty
- [x] Interviewer verdicts, follow-up questions, and better-strategy coaching
- [x] Behavioral STAR Coach with per-component scoring
- [x] Persistent STAR Story Bank
- [x] Candidate Intelligence Dashboard (readiness index, scorecards, trends)
- [x] Automated strength/weakness diagnostics
- [x] "What Should I Practice Next?" recommendation engine
- [x] ATS Resume Analyzer
- [x] Job Match & Skill Gap Analyzer
- [x] Personalized Learning Roadmap
- [x] AI Recruiter Simulation
- [x] ReportLab PDF assessment reports
- [x] Multi-tenant authentication (bcrypt)
- [x] Docker containerization (multi-stage, non-root)
- [x] GitHub Actions CI (Ruff + pytest + Docker build)
- [ ] Voice interview mode (Whisper STT + TTS playback)
- [ ] Speech pacing and filler-word analysis
- [ ] Production PostgreSQL deployment
- [ ] Advanced observability and structured logging
- [ ] Configure & verify mypy type checking in CI

---

## ⚠️ Known Limitations

- **Streamlit architecture** — Streamlit's execution model reruns the entire page on each interaction. This works well for the current feature set but would need a framework migration for real-time collaborative features.
- **SQLite single-instance** — Adequate for single-user or demo deployments. Not suitable for concurrent multi-user production without migrating to PostgreSQL.
- **Gemini dependency** — AI quality depends on Gemini model availability and response quality. Mock mode provides feature parity but not AI intelligence.
- **Python 3.11 only** — Tested and verified on Python 3.11. Python 3.12 compatibility has not been validated.
- **Voice mode not implemented** — Audio input/output via Whisper and TTS is planned but not yet built.
- **Docker not verified locally** — Docker build and smoke test run in GitHub Actions CI on `ubuntu-latest`. Local Docker verification was not performed because Docker Desktop was not installed on the development machine.

---

## 💼 Why This Project Matters

This project demonstrates:

| Skill Area | What's Demonstrated |
|---|---|
| **AI Engineering** | Structured LLM integration with Pydantic schemas, prompt engineering, relevance penalties, injection defense |
| **Backend Architecture** | Repository/Service pattern, ORM modeling, multi-tenant isolation, session management |
| **Database Design** | Normalized schema (User → Interview → QuestionEvaluation → FeedbackBullet), cascade operations |
| **Testing & Quality** | 52 tests, 84% coverage, LLM fallback testing, user isolation testing, schema validation |
| **Analytics Engineering** | Composite scoring formulas, longitudinal trend computation, diagnostic recommendation engine |
| **DevOps** | Multi-stage Docker, GitHub Actions CI pipeline, coverage gates, Docker smoke tests |
| **Security** | bcrypt hashing, scoped queries, prompt injection defense, non-root containers, secret management |
| **Product Thinking** | Evaluation methodology design, scoring rubrics, actionable coaching feedback, career intelligence |

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.