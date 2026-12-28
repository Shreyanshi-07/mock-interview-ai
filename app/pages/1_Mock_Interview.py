import streamlit as st

from app.services.auth_service import AuthService

AuthService.require_auth()

import hashlib
import json
import logging
import time
import uuid

from app.constants import (
    DEFAULT_INTERVIEW_LENGTH,
    DIFFICULTY_LEVELS,
    INTERVIEW_LENGTH_OPTIONS,
    INTERVIEW_ROLES,
    SCORING_VERSION_5DIM,
    TIMER_OPTIONS,
)
from app.data.question_bank import COMPETENCIES

# Database components
from app.database.connection import get_db
from app.repository.interview_repository import InterviewRepository
from app.services.adaptive_service import plan_competency_slots
from app.services.chart_service import (
    create_plotly_comparison_bar,
    create_plotly_radar_chart,
)
from app.services.document_grounding_service import (
    CATEGORY_LABELS,
    INTERVIEW_MODE_GENERAL_ROLE,
    INTERVIEW_MODE_MIXED,
    INTERVIEW_MODE_PROJECT_GROUNDED,
    extract_document_context,
)
from app.services.feedback_service import (
    evaluate_answer,
    is_genuine_ai_evaluation,
)
from app.services.llm_service import (
    QUESTION_SOURCE_CURATED_BANK,
    QUESTION_SOURCE_DOCUMENT_FALLBACK,
    QUESTION_SOURCE_GEMINI,
    derive_session_source,
    generate_interview_questions_with_provenance,
    is_live_client_ready,
)

logger = logging.getLogger(__name__)
from app.services.report_service import generate_report
from app.services.resume_service import PDFValidationError, extract_text_from_pdf
from app.services.scoring_service import (
    compute_dimension_averages,
    compute_overall_score,
    get_hire_verdict,
    get_score_color,
)
from app.services.security_utils import escape_html
from app.services.skill_service import extract_skills

# Auto-initialize database tables on app start
InterviewRepository.create_tables()

# ── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Technical Mock Interview",
    page_icon="🎯",
    layout="wide",
)

# ── Design System CSS ────────────────────────────────────────────────────────

DESIGN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg-primary:    #0F172A;
    --bg-card:       #1E293B;
    --bg-card-hover: #334155;
    --accent:        #6366F1;
    --accent-light:  #818CF8;
    --success:       #10B981;
    --warning:       #F59E0B;
    --danger:        #EF4444;
    --rose:          #F43F5E;
    --text-primary:  #F1F5F9;
    --text-muted:    #94A3B8;
    --border-subtle: rgba(255,255,255,0.08);
    --glass-bg:      rgba(30, 41, 59, 0.7);
    --glass-border:  rgba(255,255,255,0.10);
}

/* ── Global ──────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    color: var(--text-primary) !important;
}

.stApp {
    background: linear-gradient(145deg, #0F172A 0%, #1a1f3a 50%, #0F172A 100%) !important;
}

/* ── Sidebar ─────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #0c1222 !important;
    border-right: 1px solid var(--border-subtle) !important;
}

/* ── Glassmorphism Card ──────────────────────────────────────── */
.glass-card {
    background: var(--glass-bg);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 16px;
    transition: all 0.25s ease;
}
.glass-card:hover {
    border-color: rgba(99,102,241,0.3);
    box-shadow: 0 8px 32px rgba(99,102,241,0.08);
}

/* ── Score Card ──────────────────────────────────────────────── */
.score-card {
    background: var(--glass-bg);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    padding: 16px;
    text-align: center;
    transition: all 0.25s ease;
    margin-bottom: 12px;
}
.score-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.25);
    border-color: rgba(99,102,241,0.35);
}
.score-label {
    font-size: 11px;
    font-weight: 700;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 6px;
}
.score-value {
    font-size: 32px;
    font-weight: 800;
    margin-bottom: 8px;
    line-height: 1;
}
.score-bar-track {
    background: rgba(255,255,255,0.06);
    border-radius: 6px;
    height: 6px;
    overflow: hidden;
}
.score-bar-fill {
    height: 100%;
    border-radius: 6px;
    transition: width 0.8s cubic-bezier(0.22, 1, 0.36, 1);
}

/* ── Status Badges ───────────────────────────────────────────── */
.status-badge {
    display: inline-block;
    padding: 8px 24px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 13px;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}
.status-strong-hire { background: #065F46; color: #6EE7B7; border: 1px solid #10B981; }
.status-hire        { background: #1E3A5F; color: #93C5FD; border: 1px solid #6366F1; }
.status-hold        { background: #78350F; color: #FCD34D; border: 1px solid #F59E0B; }
.status-no-hire     { background: #7F1D1D; color: #FCA5A5; border: 1px solid #EF4444; }

/* ── Skill Tag ───────────────────────────────────────────────── */
.skill-tag {
    display: inline-block;
    background: rgba(99,102,241,0.15);
    color: var(--accent-light);
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 600;
    margin: 4px;
    border: 1px solid rgba(99,102,241,0.25);
}

/* ── Hero Titles & Section Headers ───────────────────────────── */
.hero-title {
    font-size: 42px;
    font-weight: 800;
    background: linear-gradient(135deg, #818CF8 0%, #6366F1 40%, #A78BFA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 4px;
    line-height: 1.15;
}
.hero-subtitle {
    font-size: 16px;
    color: var(--text-muted);
    font-weight: 400;
    margin-top: 0;
    margin-bottom: 8px;
}
.section-header {
    font-size: 20px;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 14px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* ── Context & Verdict Banners ─────────────────────────────────── */
.rationale-card {
    background: rgba(99, 102, 241, 0.08);
    border-left: 4px solid var(--accent);
    border-radius: 12px;
    padding: 12px 18px;
    margin-bottom: 18px;
    font-size: 14px;
    color: #C7D2FE;
    line-height: 1.6;
}
.verdict-banner {
    background: rgba(30, 41, 59, 0.85);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-left: 5px solid var(--accent-light);
    border-radius: 12px;
    padding: 16px 20px;
    margin-bottom: 20px;
    font-size: 15px;
    line-height: 1.6;
    color: var(--text-primary);
}

/* ── Feedback Items ──────────────────────────────────────────── */
.feedback-item {
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 8px;
    font-size: 13px;
    line-height: 1.55;
    border-left: 3px solid;
}
.feedback-strength { background: rgba(16,185,129,0.08); border-color: var(--success); color: #A7F3D0; }
.feedback-weakness { background: rgba(244,63,94,0.08); border-color: var(--rose); color: #FECDD3; }
.feedback-improvement { background: rgba(99,102,241,0.08); border-color: var(--accent); color: #C7D2FE; }

/* ── Timer Display ────────────────────────────────────────────── */
.timer-display {
    background: rgba(245,158,11,0.1);
    border: 1px solid rgba(245,158,11,0.25);
    border-radius: 12px;
    padding: 10px 18px;
    text-align: center;
    color: #FCD34D;
    font-size: 20px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
}

/* ── Styled Divider ──────────────────────────────────────────── */
.styled-divider {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--glass-border), transparent);
    margin: 20px 0;
}

/* ── Stepper Indicator ───────────────────────────────────────── */
.stepper-container {
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: rgba(30, 41, 59, 0.5);
    border: 1px solid var(--glass-border);
    border-radius: 14px;
    padding: 14px 20px;
    margin-bottom: 20px;
}
</style>
"""

st.markdown(DESIGN_CSS, unsafe_allow_html=True)

# ── Session State Initialization ─────────────────────────────────────────────

_QUESTION_SOURCE_LABELS = {
    QUESTION_SOURCE_GEMINI: "AI-generated",
    QUESTION_SOURCE_DOCUMENT_FALLBACK: "Document-grounded fallback",
    QUESTION_SOURCE_CURATED_BANK: "Curated question bank",
}

_COMPETENCY_LABELS = {
    "fundamentals": "Fundamentals",
    "system_design": "System Design",
    "debugging_ops": "Debugging & Ops",
    "security": "Security",
    "behavioral_scenario": "Behavioral Scenario",
    "role_specific": "Role-Specific",
}

INIT_DEFAULTS = {
    "questions": None,
    "question_rationales": None,
    "question_categories": None,
    "question_sources": None,
    "question_competencies": None,
    "question_difficulties": None,
    "question_ids": None,
    "question_source": None,
    "requested_question_count": None,
    "partial_generation_notice": None,
    "interview_mode": None,
    "saved_answers": {},
    "evaluated_answers": {},
    "start_time": None,
    "current_question_idx": 0,
    "evaluated_count": 0,
    "view_summary": False,
    "session_id": str(uuid.uuid4())
}

for key, default in INIT_DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ── Helper Functions ─────────────────────────────────────────────────────────

def _clean_feedback_text(value) -> str:
    """Return stripped feedback text, or empty string for missing/blank/literal 'None' values."""
    if not isinstance(value, str):
        return ""
    cleaned = value.strip()
    return "" if cleaned in ("", "None") else cleaned


def _clean_feedback_list(values) -> list[str]:
    """Return non-blank, non-'None' string items from a feedback list."""
    if not isinstance(values, list):
        return []
    return [cleaned for item in values if (cleaned := _clean_feedback_text(item))]


def render_score_card(label: str, score: float):
    """Render a single glassmorphism score card with animated bar."""
    color = get_score_color(score, scale=10, places=2)
    pct = score * 10
    st.markdown(
        f'<div class="score-card">'
        f'<div class="score-label">{label}</div>'
        f'<div class="score-value" style="color: {color};">{score}<span style="font-size:14px;color:var(--text-muted)">/10</span></div>'
        f'<div class="score-bar-track">'
        f'<div class="score-bar-fill" style="width:{pct}%; background: linear-gradient(90deg, {color}, {color}dd);"></div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True
    )


def compute_session_stats():
    """Compute aggregated statistics strictly from genuine, non-stale AI-evaluated questions."""
    questions = st.session_state.questions or []
    saved_map = st.session_state.get("saved_answers")
    eval_map = st.session_state.get("evaluated_answers")
    feedbacks = []
    unavailable_count = 0
    stale_count = 0
    for i in range(len(questions)):
        fk = f"feedback_{i}"
        if fk in st.session_state:
            fb = st.session_state[fk]
            snapshot = str(eval_map[i]) if isinstance(eval_map, dict) and i in eval_map else None
            current_ans = (
                str(saved_map[i])
                if isinstance(saved_map, dict) and i in saved_map
                else str(st.session_state.get(f"answer_{i}", ""))
            )
            if snapshot is not None and current_ans != snapshot:
                stale_count += 1
            elif is_genuine_ai_evaluation(fb):
                feedbacks.append(fb)
            else:
                unavailable_count += 1

    evaluated = len(feedbacks)
    total = len(questions)

    if evaluated == 0:
        return {
            "evaluated": 0,
            "unavailable_count": unavailable_count,
            "stale_count": stale_count,
            "all_genuine": False,
            "total": total,
            "avg_score": 0.0,
            "avg_technical": 0.0,
            "avg_communication": 0.0,
            "avg_problem_solving": 0.0,
            "avg_confidence": 0.0,
            "avg_relevance": 0.0,
            "status": "N/A",
            "status_class": "",
            "feedbacks": [],
        }

    dim_avgs = compute_dimension_averages(feedbacks)
    avg_t = float(dim_avgs["technical_score"])
    avg_c = float(dim_avgs["communication_score"])
    avg_p = float(dim_avgs["problem_solving"])
    avg_conf = float(dim_avgs["confidence"])
    avg_r = float(dim_avgs["relevance_score"])
    avg_score = float(compute_overall_score(feedbacks))

    status = get_hire_verdict(avg_score)
    status_class = {
        "STRONG HIRE": "status-strong-hire",
        "HIRE": "status-hire",
        "HOLD": "status-hold",
        "NO HIRE": "status-no-hire",
    }[status]

    return {
        "evaluated": evaluated,
        "unavailable_count": unavailable_count,
        "stale_count": stale_count,
        "all_genuine": (
            evaluated == total and total > 0 and unavailable_count == 0 and stale_count == 0
        ),
        "total": total,
        "avg_score": avg_score,
        "avg_technical": avg_t,
        "avg_communication": avg_c,
        "avg_problem_solving": avg_p,
        "avg_confidence": avg_conf,
        "avg_relevance": avg_r,
        "status": status,
        "status_class": status_class,
        "feedbacks": feedbacks,
    }


def _compute_summary_pdf_fingerprint(
    session_id: str,
    role: str,
    avg_score: float,
    status: str,
    feedbacks: list[dict],
) -> str:
    """Build a deterministic fingerprint so cached summary PDFs invalidate on data changes."""
    payload = {
        "session_id": session_id,
        "role": role,
        "avg_score": avg_score,
        "status": status,
        "feedbacks": feedbacks,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _get_saved_answer(idx: int) -> str:
    """Return preserved answer text across widget reruns and legacy direct session keys."""
    saved_map = st.session_state.get("saved_answers")
    if isinstance(saved_map, dict) and idx in saved_map:
        return str(saved_map[idx])
    return str(st.session_state.get(f"answer_{idx}", ""))


def _get_evaluated_answer_snapshot(idx: int) -> str | None:
    """Return exact answer text snapshot captured when question ``idx`` was evaluated."""
    eval_map = st.session_state.get("evaluated_answers")
    if isinstance(eval_map, dict) and idx in eval_map:
        return str(eval_map[idx])
    return None


def _is_evaluation_stale(idx: int) -> bool:
    """Return True if an evaluation exists for ``idx`` whose answer snapshot no longer matches."""
    if f"feedback_{idx}" not in st.session_state:
        return False
    snapshot = _get_evaluated_answer_snapshot(idx)
    if snapshot is None:
        return False
    return _get_saved_answer(idx) != snapshot


def _record_evaluation_with_snapshot(
    idx: int,
    answer_text: str,
    evaluation: dict,
) -> None:
    """Store an evaluation together with the exact answer text that was evaluated."""
    if not isinstance(st.session_state.get("saved_answers"), dict):
        st.session_state.saved_answers = {}
    if not isinstance(st.session_state.get("evaluated_answers"), dict):
        st.session_state.evaluated_answers = {}
    st.session_state.saved_answers[idx] = answer_text
    st.session_state.evaluated_answers[idx] = answer_text
    st.session_state[f"feedback_{idx}"] = evaluation


def _persist_current_answer(idx: int) -> None:
    """Persist current widget text into non-widget state so Streamlit doesn't drop it on switch."""
    answer_key = f"answer_{idx}"
    if answer_key in st.session_state:
        if not isinstance(st.session_state.get("saved_answers"), dict):
            st.session_state.saved_answers = {}
        st.session_state.saved_answers[idx] = st.session_state[answer_key]


def _align_optional_list(values, count: int) -> list:
    """Return a list of exactly ``count`` items, padding missing entries with ``None``."""
    raw = list(values) if isinstance(values, list) else []
    aligned = raw[:count]
    if len(aligned) < count:
        aligned.extend([None] * (count - len(aligned)))
    return aligned


def reset_session():
    """Clear all interview session state."""
    keys_to_clear = [k for k in list(st.session_state.keys())
                     if k.startswith(("feedback_", "answer_", "button_", "saved_session_", "eval_in_flight_", "mock_pdf_"))]
    for k in keys_to_clear:
        del st.session_state[k]
    st.session_state.questions = None
    st.session_state.question_rationales = None
    st.session_state.question_categories = None
    st.session_state.question_sources = None
    st.session_state.question_competencies = None
    st.session_state.question_difficulties = None
    st.session_state.question_ids = None
    st.session_state.question_source = None
    st.session_state.requested_question_count = None
    st.session_state.partial_generation_notice = None
    st.session_state.interview_mode = None
    st.session_state.saved_answers = {}
    st.session_state.evaluated_answers = {}
    st.session_state.start_time = None
    st.session_state.current_question_idx = 0
    st.session_state.evaluated_count = 0
    st.session_state.view_summary = False
    st.session_state.session_id = str(uuid.uuid4())


# ── Hero Section ─────────────────────────────────────────────────────────────

st.markdown('<h1 class="hero-title">Technical Mock Interview</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">'
    'Resume-grounded technical screening simulation with step-by-step coaching and instant rubric evaluation'
    '</p>',
    unsafe_allow_html=True
)
st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

if not is_live_client_ready():
    st.warning(
        "⚠️ **Live AI evaluation is unavailable** (Gemini API key is not configured or mock mode is active). "
        "Submitted answers will not receive fabricated scores and will not be saved as AI evaluations."
    )


# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        '<div style="text-align:center;margin-bottom:12px;">'
        '<span style="font-size:32px;">🎯</span>'
        '<h3 style="margin:4px 0 0 0;font-weight:700;">Interview Portal</h3>'
        '<p style="color:var(--text-muted);font-size:12px;margin:0;">Step-by-Step AI Calibration</p>'
        '</div>',
        unsafe_allow_html=True
    )
    st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

    stats = compute_session_stats()
    if stats["total"] > 0:
        st.markdown(f"""
        <div class="glass-card" style="padding:14px; text-align:center;">
            <div style="font-size:11px;color:var(--text-muted);text-transform:uppercase;">Progress</div>
            <div style="font-size:24px;font-weight:800;color:var(--accent-light);margin:4px 0;">{stats["evaluated"]} / {stats["total"]}</div>
            <div style="font-size:12px;color:var(--text-muted);">Questions Evaluated</div>
            <div style="margin-top:8px;"><span class="status-badge {stats['status_class']}">{stats['status']}</span></div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🔄 Start New Session", use_container_width=True):
            reset_session()
            st.rerun()


# ── Setup Panel (When no questions are active) ───────────────────────────────

if not st.session_state.questions:
    st.markdown('<div class="section-header"><span>⚙️</span> Configure Your Interview Loop</div>', unsafe_allow_html=True)

    setup_col1, setup_col2, setup_col3, setup_col4, setup_col5 = st.columns(5)
    with setup_col1:
        role = st.selectbox("🎭 Target Interview Role", INTERVIEW_ROLES)
    with setup_col2:
        difficulty = st.selectbox("📈 Target Level / Difficulty", DIFFICULTY_LEVELS)
    with setup_col3:
        question_count = st.selectbox(
            "🔢 Question Count",
            INTERVIEW_LENGTH_OPTIONS,
            index=INTERVIEW_LENGTH_OPTIONS.index(DEFAULT_INTERVIEW_LENGTH),
        )
    with setup_col4:
        timer_minutes = st.selectbox("⏱️ Session Timer (Minutes)", TIMER_OPTIONS, index=2)
    with setup_col5:
        mode_labels = {
            "Project / Document-Grounded": INTERVIEW_MODE_PROJECT_GROUNDED,
            "Mixed (Document + Role)": INTERVIEW_MODE_MIXED,
            "General Role-Based": INTERVIEW_MODE_GENERAL_ROLE,
        }
        selected_mode_label = st.selectbox("🧭 Question Mode", list(mode_labels.keys()))
        interview_mode = mode_labels[selected_mode_label]

    uploaded_file = st.file_uploader("📄 Upload Your Resume (PDF format)", type=["pdf"])

    if uploaded_file is not None:
        try:
            extracted_text = extract_text_from_pdf(uploaded_file)
            if not extracted_text or len(extracted_text.strip()) < 50:
                st.error("⚠️ Could not extract meaningful text from this PDF. Please upload a standard text-based resume.")
                st.stop()
        except PDFValidationError as exc:
            st.error(f"⚠️ {escape_html(str(exc))}")
            st.stop()
        except Exception:
            logger.exception("Mock Interview: unexpected error parsing uploaded PDF.")
            st.error("⚠️ Could not parse the uploaded PDF. Please upload a valid text-based resume.")
            st.stop()

        skills = extract_skills(extracted_text)
        doc_preview = extract_document_context(extracted_text, extra_skills=skills)

        if doc_preview.technologies or doc_preview.components:
            display_tags = list(dict.fromkeys(doc_preview.technologies + doc_preview.components))
            st.markdown('<div class="section-header"><span>🛠️</span> Detected Technologies & Components</div>', unsafe_allow_html=True)
            skills_html = "".join(f'<span class="skill-tag">{escape_html(s)}</span>' for s in display_tags[:20])
            st.markdown(f'<div style="margin-bottom:16px;">{skills_html}</div>', unsafe_allow_html=True)

        with st.expander("🔍 View Extracted Document Context"):
            if doc_preview.domain:
                st.caption(f"Detected domain: {doc_preview.domain}")
            st.code(extracted_text[:1200] + ("..." if len(extracted_text) > 1200 else ""))

        if st.button("🚀 Generate Resume-Grounded Questions", use_container_width=True, type="primary"):
            with st.spinner("🤖 Analyzing projects, skills, and history to generate adaptive questions..."):
                recent_questions: list[str] = []
                recent_question_ids: list[str] = []
                recent_scores_by_comp: dict[str, list[float]] = {}
                history_limit = max(30, question_count * 3)
                try:
                    with get_db() as db:
                        repo = InterviewRepository(db)
                        recent_questions = repo.get_recent_question_texts(
                            user_id=st.session_state.user_id,
                            role=role,
                            limit=history_limit,
                        )
                        recent_question_ids = repo.get_recent_question_ids(
                            user_id=st.session_state.user_id,
                            role=role,
                            limit=history_limit,
                        )
                        recent_scores_by_comp = {
                            comp: repo.get_recent_competency_scores(
                                user_id=st.session_state.user_id,
                                role=role,
                                competency=comp,
                                limit=3,
                            )
                            for comp in COMPETENCIES
                        }
                except Exception as exc:
                    logger.warning("Could not load adaptive interview history (%s).", type(exc).__name__)
                    st.warning(
                        "⚠️ Could not load your previous interview history for adaptive difficulty "
                        "and repeat prevention. Continuing with your selected difficulty level."
                    )

                slot_plan = plan_competency_slots(
                    question_count=question_count,
                    base_difficulty=difficulty,
                    recent_scores_by_competency=recent_scores_by_comp,
                )

                q_meta, q_source = generate_interview_questions_with_provenance(
                    role=role,
                    skills=skills,
                    difficulty=difficulty,
                    resume_text=extracted_text,
                    interview_mode=interview_mode,
                    question_count=question_count,
                    slot_plan=slot_plan,
                    exclude_questions=recent_questions,
                    exclude_question_ids=recent_question_ids,
                )
                if not q_meta.questions:
                    st.warning(
                        "⚠️ Could not extract enough grounded questions from this document. "
                        "Try uploading a more detailed PDF or switching to Mixed / General Role-Based mode."
                    )
                    st.stop()
                count_q = min(question_count, len(q_meta.questions))
                aligned_sources = _align_optional_list(q_meta.sources, count_q)
                st.session_state.questions = q_meta.questions[:count_q]
                st.session_state.question_rationales = (
                    q_meta.rationales[:count_q]
                    if q_meta.rationales and len(q_meta.rationales) >= count_q
                    else [f"Testing {role} core competency."] * count_q
                )
                st.session_state.question_categories = (
                    q_meta.categories[:count_q]
                    if q_meta.categories and len(q_meta.categories) >= count_q
                    else [interview_mode] * count_q
                )
                st.session_state.question_sources = aligned_sources
                st.session_state.question_competencies = _align_optional_list(q_meta.competencies, count_q)
                st.session_state.question_difficulties = _align_optional_list(q_meta.difficulties, count_q)
                st.session_state.question_ids = _align_optional_list(q_meta.question_ids, count_q)
                st.session_state.question_source = (
                    derive_session_source([s for s in aligned_sources if s]) or q_source
                )
                st.session_state.requested_question_count = question_count
                st.session_state.partial_generation_notice = (
                    f"Generated {count_q} of {question_count} requested questions based on available grounded content."
                    if count_q < question_count
                    else None
                )
                st.session_state.interview_mode = interview_mode
                st.session_state.saved_answers = {}
                st.session_state.evaluated_answers = {}
                st.session_state.start_time = time.time()
                st.session_state.current_question_idx = 0
                st.session_state.target_role = role
                st.session_state.target_difficulty = difficulty
                st.session_state.timer_minutes = timer_minutes
                st.session_state.resume_filename = uploaded_file.name
                st.session_state.view_summary = False
                st.rerun()

else:
    # ── Active Interview Loop (Stepper UX) ───────────────────────────────────
    questions = st.session_state.questions
    rationales = st.session_state.get("question_rationales", [f"Testing {st.session_state.get('target_role', 'Engineering')} competency."] * len(questions))
    total_q = len(questions)
    curr_idx = st.session_state.current_question_idx
    role = st.session_state.get("target_role", "Software Engineer")
    difficulty = st.session_state.get("target_difficulty", "Intermediate")
    timer_minutes = st.session_state.get("timer_minutes", 5)

    # If the user toggled Final Assessment View
    if st.session_state.view_summary:
        st.markdown('<div class="section-header"><span>🏆</span> Executive Interview Assessment Report</div>', unsafe_allow_html=True)

        final_stats = compute_session_stats()
        q_categories_all = _align_optional_list(st.session_state.get("question_categories"), total_q)
        q_sources_all = _align_optional_list(st.session_state.get("question_sources"), total_q)
        q_competencies_all = _align_optional_list(st.session_state.get("question_competencies"), total_q)
        q_difficulties_all = _align_optional_list(st.session_state.get("question_difficulties"), total_q)
        q_ids_all = _align_optional_list(st.session_state.get("question_ids"), total_q)
        evaluated_feedbacks = []
        for i, q in enumerate(questions):
            fk = f"feedback_{i}"
            if (
                fk in st.session_state
                and not _is_evaluation_stale(i)
                and is_genuine_ai_evaluation(st.session_state[fk])
            ):
                fb_data = st.session_state[fk].copy()
                fb_data["question"] = q
                snapshot = _get_evaluated_answer_snapshot(i)
                fb_data["answer"] = snapshot if snapshot is not None else _get_saved_answer(i)
                fb_data["question_source"] = q_sources_all[i]
                fb_data["question_category"] = q_categories_all[i]
                fb_data["question_id"] = q_ids_all[i]
                fb_data["competency"] = q_competencies_all[i]
                fb_data["difficulty"] = q_difficulties_all[i]
                evaluated_feedbacks.append(fb_data)

        if final_stats["stale_count"] > 0:
            st.warning(
                f"⚠️ {final_stats['stale_count']} question(s) were edited after evaluation and "
                "require re-evaluation before this session can be archived. "
                "Return to the question stepper to re-evaluate."
            )

        if final_stats["unavailable_count"] > 0:
            st.warning(
                f"⚠️ {final_stats['unavailable_count']} question(s) could not be evaluated by Gemini AI "
                "and are excluded from scoring, persistence, and PDF reporting. "
                "Return to the question stepper to retry."
            )

        if final_stats["evaluated"] == 0:
            st.info(
                "No genuine AI evaluations are available for this session yet. "
                "Return to the question stepper to evaluate or retry your responses."
            )
            if st.button("⬅ Return to Question Stepper", use_container_width=True):
                st.session_state.view_summary = False
                st.rerun()
        else:
            sum_col1, sum_col2 = st.columns([1, 2])
            req_count = st.session_state.get("requested_question_count")
            summary_count_caption = (
                f"{final_stats['evaluated']} of {total_q} questions AI-evaluated"
                + (f" ({total_q} of {req_count} requested generated)" if req_count and req_count != total_q else "")
            )
            with sum_col1:
                st.markdown(f"""
                <div class="glass-card" style="text-align:center;padding:32px;">
                    <div style="font-size:12px;color:var(--text-muted);text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">Overall Composite Score</div>
                    <div style="font-size:56px;font-weight:900;color:var(--accent-light);line-height:1;">{final_stats['avg_score']}</div>
                    <div style="font-size:14px;color:var(--text-muted);margin-top:4px;">out of 10</div>
                    <div style="margin-top:16px;"><span class="status-badge {final_stats['status_class']}">{final_stats['status']}</span></div>
                    <div style="margin-top:12px;font-size:12px;color:var(--text-muted);">{summary_count_caption}</div>
                </div>
                """, unsafe_allow_html=True)

            with sum_col2:
                dims = [
                    ("Technical Depth", final_stats["avg_technical"]),
                    ("Communication Clarity", final_stats["avg_communication"]),
                    ("Problem Solving & Logic", final_stats["avg_problem_solving"]),
                    ("Confidence & Delivery", final_stats["avg_confidence"]),
                    ("Answer Relevance", final_stats["avg_relevance"]),
                ]
                bars_html = ""
                for dim_label, dim_score in dims:
                    color = get_score_color(dim_score, scale=10, places=2)
                    pct = dim_score * 10
                    bars_html += (
                        f'<div style="margin-bottom:12px;">'
                        f'<div style="display:flex;justify-content:space-between;margin-bottom:4px;">'
                        f'<span style="font-size:13px;font-weight:600;color:var(--text-muted);">{dim_label}</span>'
                        f'<span style="font-size:13px;font-weight:700;color:{color};">{dim_score}/10</span>'
                        f'</div>'
                        f'<div class="score-bar-track" style="height:8px;">'
                        f'<div class="score-bar-fill" style="width:{pct}%;background:linear-gradient(90deg,{color},{color}dd);"></div>'
                        f'</div>'
                        f'</div>'
                    )
                st.markdown(f"""
                <div class="glass-card" style="padding:24px;">
                    <div style="font-size:15px;font-weight:700;margin-bottom:14px;">Competency Breakdown</div>
                    {bars_html}
                </div>
                """, unsafe_allow_html=True)

            if len(evaluated_feedbacks) > 1:
                comp_fig = create_plotly_comparison_bar(evaluated_feedbacks)
                st.plotly_chart(comp_fig, use_container_width=True, key="summary_comp_bar")

            # Save to Database ONLY when every question has a genuine Gemini evaluation
            save_key = f"saved_session_{st.session_state.session_id}"
            if not st.session_state.get(save_key) and final_stats["all_genuine"]:
                try:
                    with get_db() as db:
                        repo = InterviewRepository(db)
                        repo.save_interview(
                            session_id=st.session_state.session_id,
                            user_id=st.session_state.user_id,
                            role=role,
                            difficulty=difficulty,
                            resume_filename=st.session_state.get("resume_filename"),
                            overall_score=final_stats["avg_score"],
                            recommendation_status=final_stats["status"],
                            questions_data=evaluated_feedbacks,
                            scoring_version=SCORING_VERSION_5DIM,
                            requested_question_count=st.session_state.get("requested_question_count"),
                        )
                    st.session_state[save_key] = True
                    st.success("✅ Session archived to your longitudinal career database!")
                except Exception:
                    logger.exception(
                        "Mock Interview: failed to archive session_id=%s",
                        st.session_state.session_id,
                    )
                    st.warning(
                        "Note: Could not archive this interview session right now. "
                        "You can still review your results and download the PDF."
                    )

            # PDF Download (lazy, fingerprint-cached)
            pdf_col1, pdf_col2 = st.columns([1, 1])
            with pdf_col1:
                try:
                    pdf_fp = _compute_summary_pdf_fingerprint(
                        st.session_state.session_id,
                        role,
                        final_stats["avg_score"],
                        final_stats["status"],
                        evaluated_feedbacks,
                    )
                    pdf_cache_key = f"mock_pdf_{st.session_state.session_id}"
                    cached_pdf = st.session_state.get(pdf_cache_key)
                    if cached_pdf and cached_pdf.get("fingerprint") == pdf_fp:
                        st.download_button(
                            label="📥 Download Executive Assessment Report (PDF)",
                            data=cached_pdf["data"],
                            file_name="executive_interview_report.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )
                    elif st.button(
                        "📄 Prepare Executive Assessment Report (PDF)",
                        key=f"prep_mock_pdf_{st.session_state.session_id}",
                        use_container_width=True,
                    ):
                        pdf_buffer = generate_report(
                            evaluated_feedbacks,
                            role,
                            stored_overall_score=final_stats["avg_score"],
                            stored_status=final_stats["status"],
                            scoring_version=SCORING_VERSION_5DIM,
                        )
                        st.session_state[pdf_cache_key] = {
                            "fingerprint": pdf_fp,
                            "data": pdf_buffer.getvalue(),
                        }
                        st.rerun()
                except Exception:
                    logger.exception(
                        "Mock Interview: failed to compile PDF report for session_id=%s",
                        st.session_state.session_id,
                    )
                    st.error("Unable to generate the PDF report right now. Please try again later.")

            with pdf_col2:
                if st.button("⬅ Return to Question Stepper", use_container_width=True):
                    st.session_state.view_summary = False
                    st.rerun()

    else:
        # ── Stepper Header & Pill Navigation ─────────────────────────────────
        partial_notice = st.session_state.get("partial_generation_notice")
        if partial_notice:
            st.info(escape_html(partial_notice))

        step_top_col, timer_col = st.columns([3, 1])
        with step_top_col:
            st.markdown(f"### Question {curr_idx + 1} of {total_q}")
            q_source = st.session_state.get("question_source")
            q_categories = _align_optional_list(st.session_state.get("question_categories"), total_q)
            q_sources = _align_optional_list(st.session_state.get("question_sources"), total_q)
            q_competencies = _align_optional_list(st.session_state.get("question_competencies"), total_q)
            q_difficulties = _align_optional_list(st.session_state.get("question_difficulties"), total_q)
            curr_category = q_categories[curr_idx]
            curr_source = q_sources[curr_idx]
            curr_competency = q_competencies[curr_idx]
            curr_difficulty = q_difficulties[curr_idx]
            category_label = CATEGORY_LABELS.get(curr_category) if curr_category else None
            provenance_parts: list[str] = []
            if curr_source:
                provenance_parts.append(f"Source: {_QUESTION_SOURCE_LABELS.get(curr_source, curr_source)}")
            elif q_source == QUESTION_SOURCE_GEMINI:
                provenance_parts.append("Questions generated by Gemini AI")
            elif q_source == QUESTION_SOURCE_CURATED_BANK:
                provenance_parts.append("Questions selected from Curated Question Bank (Gemini unavailable or invalid output)")
            elif q_source == QUESTION_SOURCE_DOCUMENT_FALLBACK:
                provenance_parts.append("Source: Document-grounded fallback")
            if curr_competency:
                provenance_parts.append(f"Competency: {_COMPETENCY_LABELS.get(curr_competency, curr_competency)}")
            if curr_difficulty:
                provenance_parts.append(f"Difficulty: {curr_difficulty}")
            if category_label:
                provenance_parts.append(f"Category: {category_label}")
            if provenance_parts:
                st.caption(" • ".join(provenance_parts))
        with timer_col:
            if st.session_state.start_time:
                elapsed = time.time() - st.session_state.start_time
                remaining = max(0, timer_minutes * 60 - int(elapsed))
                m, s = remaining // 60, remaining % 60
                icon = "⏳" if remaining > 60 else "🔴"
                st.markdown(f'<div class="timer-display">{icon} {m:02}:{s:02}</div>', unsafe_allow_html=True)

        # Question Stepper Pills (wrapped into rows of at most 5 for 5/10/15 readability)
        pills_per_row = 5
        for row_start in range(0, total_q, pills_per_row):
            row_end = min(total_q, row_start + pills_per_row)
            pill_cols = st.columns(pills_per_row)
            for offset, i in enumerate(range(row_start, row_end)):
                with pill_cols[offset]:
                    fb_item = st.session_state.get(f"feedback_{i}")
                    if _is_evaluation_stale(i):
                        label_icon = "⚠️ "
                    elif is_genuine_ai_evaluation(fb_item):
                        label_icon = "✅ "
                    elif fb_item is not None:
                        label_icon = "⚠️ "
                    else:
                        label_icon = ""
                    btn_type = "primary" if i == curr_idx else "secondary"
                    if st.button(f"{label_icon}Q{i + 1}", key=f"pill_btn_{i}", use_container_width=True, type=btn_type):
                        _persist_current_answer(curr_idx)
                        st.session_state.current_question_idx = i
                        st.rerun()

        # ── Context Rationale Card ───────────────────────────────────────────
        rationale_text = rationales[curr_idx] if curr_idx < len(rationales) else "Core competency evaluation."
        st.markdown(
            f'<div class="rationale-card">'
            f'<strong>🎯 Why this question was chosen:</strong> {escape_html(rationale_text)}'
            f'</div>',
            unsafe_allow_html=True
        )

        # ── Active Question Card ─────────────────────────────────────────────
        st.markdown(
            f'<div class="glass-card" style="border-left: 5px solid var(--accent);">'
            f'<div style="font-size:18px;font-weight:700;line-height:1.6;color:var(--text-primary);">'
            f'{escape_html(questions[curr_idx])}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True
        )

        # ── Candidate Answer Workspace ───────────────────────────────────────
        answer_key = f"answer_{curr_idx}"
        feedback_key = f"feedback_{curr_idx}"
        in_flight_key = f"eval_in_flight_{curr_idx}"
        is_archived = bool(st.session_state.get(f"saved_session_{st.session_state.session_id}"))

        if is_archived:
            st.info(
                "🔒 This interview session has been archived. Answers and evaluations are locked "
                "to stay consistent with your saved dashboard record. Click **Start New Session** "
                "in the sidebar to begin a new interview."
            )

        if answer_key not in st.session_state:
            st.session_state[answer_key] = _get_saved_answer(curr_idx)

        answer = st.text_area(
            f"Your Response for Question {curr_idx + 1}",
            key=answer_key,
            height=160,
            placeholder="Structure your answer clearly: state your approach, trade-offs, and concrete examples...",
            label_visibility="collapsed",
            disabled=is_archived,
            on_change=_persist_current_answer,
            args=(curr_idx,),
        )
        _persist_current_answer(curr_idx)

        word_count = len(answer.strip().split()) if answer.strip() else 0
        char_count = len(answer.strip())

        act_col1, act_col2 = st.columns([2, 1])
        with act_col1:
            st.markdown(f"<span style='color:var(--text-muted);font-size:12px;'>Length: {word_count} words | {char_count} characters</span>", unsafe_allow_html=True)
        with act_col2:
            if st.button(
                f"⚡ Evaluate Response Q{curr_idx + 1}",
                key=f"eval_btn_{curr_idx}",
                use_container_width=True,
                type="primary",
                disabled=is_archived or bool(st.session_state.get(in_flight_key)),
            ):
                if is_archived:
                    st.warning("This session is already archived and cannot be re-evaluated.")
                elif st.session_state.get(in_flight_key):
                    st.info("An evaluation is already in progress for this question.")
                elif answer and answer.strip():
                    st.session_state[in_flight_key] = True
                    answer_snapshot = answer
                    try:
                        with st.spinner("🧠 AI evaluating technical accuracy, clarity, and relevance..."):
                            eval_result = evaluate_answer(
                                question=questions[curr_idx],
                                answer=answer_snapshot,
                                role=role
                            )
                        _record_evaluation_with_snapshot(curr_idx, answer_snapshot, eval_result)
                    finally:
                        st.session_state[in_flight_key] = False
                    st.rerun()
                else:
                    st.warning("Please type your response before requesting an evaluation.")

        # ── Evaluation Results (When available) ──────────────────────────────
        if feedback_key in st.session_state:
            fb = st.session_state[feedback_key]
            st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

            if _is_evaluation_stale(curr_idx):
                st.warning(
                    "⚠️ **Answer edited after evaluation.** This evaluation is outdated and "
                    "will not be archived. Click **Evaluate Response** above to re-evaluate your updated answer."
                )
            elif not is_genuine_ai_evaluation(fb):
                error_msg = fb.get(
                    "error_message",
                    "AI evaluation is unavailable or did not produce a genuine Gemini assessment. "
                    "No numerical score was recorded.",
                )
                st.warning(f"⚠️ **Evaluation Unavailable:** {escape_html(error_msg)}")
                if st.button(
                    f"🔄 Retry Evaluation Q{curr_idx + 1}",
                    key=f"retry_eval_btn_{curr_idx}",
                    use_container_width=True,
                    disabled=is_archived or bool(st.session_state.get(in_flight_key)),
                ):
                    if is_archived:
                        st.warning("This session is already archived and cannot be re-evaluated.")
                    elif st.session_state.get(in_flight_key):
                        st.info("An evaluation is already in progress for this question.")
                    elif answer and answer.strip():
                        st.session_state[in_flight_key] = True
                        answer_snapshot = answer
                        try:
                            with st.spinner("🧠 Retrying Gemini AI evaluation..."):
                                eval_result = evaluate_answer(
                                    question=questions[curr_idx],
                                    answer=answer_snapshot,
                                    role=role
                                )
                            _record_evaluation_with_snapshot(curr_idx, answer_snapshot, eval_result)
                        finally:
                            st.session_state[in_flight_key] = False
                        st.rerun()
                    else:
                        st.warning("Please type your response before retrying evaluation.")
            else:
                st.caption("Evaluated by Gemini AI")
                # Interviewer Verdict Banner
                if _clean_feedback_text(fb.get("interviewer_verdict")):
                    st.markdown(
                        f'<div class="verdict-banner">'
                        f'<strong>⚖️ Interviewer Verdict:</strong> {escape_html(fb["interviewer_verdict"])}'
                        f'</div>',
                        unsafe_allow_html=True
                    )

                # Score Cards Row
                sc1, sc2, sc3, sc4, sc5 = st.columns(5)
                with sc1:
                    render_score_card("Technical Depth", fb["technical_score"])
                with sc2:
                    render_score_card("Communication", fb["communication_score"])
                with sc3:
                    render_score_card("Problem Solving", fb["problem_solving"])
                with sc4:
                    render_score_card("Confidence", fb["confidence"])
                with sc5:
                    render_score_card("Relevance", fb["relevance_score"])

                # Radar Chart + Summary Row
                r_col1, r_col2 = st.columns([1, 1])
                with r_col1:
                    radar_fig = create_plotly_radar_chart(fb)
                    st.plotly_chart(radar_fig, use_container_width=True, key=f"radar_chart_{curr_idx}")
                with r_col2:
                    summary_text = _clean_feedback_text(fb.get("summary"))
                    if summary_text:
                        st.markdown(f"""
                        <div class="glass-card" style="padding:20px; height:100%;">
                            <div style="font-size:12px;font-weight:700;color:var(--accent-light);text-transform:uppercase;margin-bottom:8px;">Evaluation Summary</div>
                            <div style="font-size:14px;line-height:1.7;color:var(--text-primary);">{escape_html(summary_text)}</div>
                        </div>
                        """, unsafe_allow_html=True)

                # Structured Insights: Strengths, Gaps, Strategy, Follow-up, Improvements
                st.markdown("<br>", unsafe_allow_html=True)
                ins_col1, ins_col2, ins_col3 = st.columns(3)

                with ins_col1:
                    st.markdown('<div style="font-size:14px;font-weight:700;color:var(--success);margin-bottom:8px;">💪 What You Did Well</div>', unsafe_allow_html=True)
                    for s in _clean_feedback_list(fb.get("strengths")):
                        st.markdown(f'<div class="feedback-item feedback-strength">{escape_html(s)}</div>', unsafe_allow_html=True)

                with ins_col2:
                    st.markdown('<div style="font-size:14px;font-weight:700;color:var(--rose);margin-bottom:8px;">⚠️ What Was Missing / Gaps</div>', unsafe_allow_html=True)
                    gap_items = _clean_feedback_list(fb.get("what_was_missing")) or _clean_feedback_list(fb.get("weaknesses"))
                    for m in gap_items:
                        st.markdown(f'<div class="feedback-item feedback-weakness">{escape_html(m)}</div>', unsafe_allow_html=True)

                with ins_col3:
                    st.markdown('<div style="font-size:14px;font-weight:700;color:var(--accent-light);margin-bottom:8px;">🚀 Better Answer Strategy</div>', unsafe_allow_html=True)
                    strategy_text = _clean_feedback_text(fb.get("better_strategy"))
                    if strategy_text:
                        st.markdown(f'<div class="feedback-item feedback-improvement">{escape_html(strategy_text)}</div>', unsafe_allow_html=True)
                    if _clean_feedback_text(fb.get("follow_up_question")):
                        st.markdown(f'<div class="feedback-item feedback-improvement"><strong>❓ Follow-Up Drill:</strong> {escape_html(fb["follow_up_question"])}</div>', unsafe_allow_html=True)

                improvement_items = _clean_feedback_list(fb.get("improvements"))
                if improvement_items:
                    st.markdown('<div style="font-size:14px;font-weight:700;color:var(--accent-light);margin-top:12px;margin-bottom:8px;">🔧 Actionable Improvements</div>', unsafe_allow_html=True)
                    for imp in improvement_items:
                        st.markdown(f'<div class="feedback-item feedback-improvement">{escape_html(imp)}</div>', unsafe_allow_html=True)

        # ── Stepper Navigation Buttons ───────────────────────────────────────
        st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)
        nav_prev_col, nav_summary_col, nav_next_col = st.columns([1, 2, 1])

        with nav_prev_col:
            if st.button("⬅ Previous Question", disabled=(curr_idx == 0), use_container_width=True):
                _persist_current_answer(curr_idx)
                st.session_state.current_question_idx = max(0, curr_idx - 1)
                st.rerun()

        with nav_next_col:
            if st.button("Next Question ➡", disabled=(curr_idx == total_q - 1), use_container_width=True):
                _persist_current_answer(curr_idx)
                st.session_state.current_question_idx = min(total_q - 1, curr_idx + 1)
                st.rerun()

        with nav_summary_col:
            stats = compute_session_stats()
            summary_btn_label = "🏆 View Final Executive Assessment" if stats["evaluated"] == total_q else f"📊 View Assessment Summary ({stats['evaluated']}/{total_q} Evaluated)"
            if st.button(summary_btn_label, use_container_width=True, type="primary" if stats["evaluated"] == total_q else "secondary"):
                _persist_current_answer(curr_idx)
                st.session_state.view_summary = True
                st.rerun()
