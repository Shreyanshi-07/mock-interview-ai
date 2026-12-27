import streamlit as st

from app.services.auth_service import AuthService

AuthService.require_auth()

import time
import uuid

from app.constants import (
    DIFFICULTY_LEVELS,
    INTERVIEW_ROLES,
    SCORING_VERSION_5DIM,
    TIMER_OPTIONS,
)

# Database components
from app.database.connection import get_db
from app.repository.interview_repository import InterviewRepository
from app.services.chart_service import (
    create_plotly_comparison_bar,
    create_plotly_radar_chart,
)
from app.services.feedback_service import (
    evaluate_answer,
    is_genuine_ai_evaluation,
)
from app.services.llm_service import (
    generate_interview_questions_with_metadata,
    is_live_client_ready,
)
from app.services.report_service import generate_report
from app.services.resume_service import extract_text_from_pdf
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

INIT_DEFAULTS = {
    "questions": None,
    "question_rationales": None,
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
    """Compute aggregated statistics strictly from genuine AI-evaluated questions."""
    questions = st.session_state.questions or []
    feedbacks = []
    unavailable_count = 0
    for i in range(len(questions)):
        fk = f"feedback_{i}"
        if fk in st.session_state:
            fb = st.session_state[fk]
            if is_genuine_ai_evaluation(fb):
                feedbacks.append(fb)
            else:
                unavailable_count += 1

    evaluated = len(feedbacks)
    total = len(questions)

    if evaluated == 0:
        return {
            "evaluated": 0,
            "unavailable_count": unavailable_count,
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
        "all_genuine": (evaluated == total and total > 0 and unavailable_count == 0),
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


def reset_session():
    """Clear all interview session state."""
    keys_to_clear = [k for k in list(st.session_state.keys())
                     if k.startswith(("feedback_", "answer_", "button_", "saved_session_"))]
    for k in keys_to_clear:
        del st.session_state[k]
    st.session_state.questions = None
    st.session_state.question_rationales = None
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

    setup_col1, setup_col2, setup_col3 = st.columns(3)
    with setup_col1:
        role = st.selectbox("🎭 Target Interview Role", INTERVIEW_ROLES)
    with setup_col2:
        difficulty = st.selectbox("📈 Target Level / Difficulty", DIFFICULTY_LEVELS)
    with setup_col3:
        timer_minutes = st.selectbox("⏱️ Session Timer (Minutes)", TIMER_OPTIONS, index=2)

    uploaded_file = st.file_uploader("📄 Upload Your Resume (PDF format)", type=["pdf"])

    if uploaded_file is not None:
        try:
            extracted_text = extract_text_from_pdf(uploaded_file)
            if not extracted_text or len(extracted_text.strip()) < 50:
                st.error("⚠️ Could not extract meaningful text from this PDF. Please upload a standard text-based resume.")
                st.stop()
        except Exception as e:
            st.error(f"⚠️ Error parsing PDF: {e!s}")
            st.stop()

        skills = extract_skills(extracted_text)

        if skills:
            st.markdown('<div class="section-header"><span>🛠️</span> Detected Candidate Skills</div>', unsafe_allow_html=True)
            skills_html = "".join(f'<span class="skill-tag">{escape_html(s)}</span>' for s in skills)
            st.markdown(f'<div style="margin-bottom:16px;">{skills_html}</div>', unsafe_allow_html=True)

        with st.expander("🔍 View Extracted Resume Context"):
            st.code(extracted_text[:1200] + ("..." if len(extracted_text) > 1200 else ""))

        if st.button("🚀 Generate Resume-Grounded Questions", use_container_width=True, type="primary"):
            with st.spinner("🤖 Analyzing projects, skills, and experience to generate tailored questions..."):
                q_meta = generate_interview_questions_with_metadata(
                    role=role,
                    skills=skills,
                    difficulty=difficulty,
                    resume_text=extracted_text
                )
                st.session_state.questions = q_meta.questions[:5]
                st.session_state.question_rationales = q_meta.rationales[:5] if q_meta.rationales else [f"Testing {role} core competency."] * 5
                st.session_state.start_time = time.time()
                st.session_state.current_question_idx = 0
                st.session_state.target_role = role
                st.session_state.target_difficulty = difficulty
                st.session_state.timer_minutes = timer_minutes
                st.session_state.resume_filename = uploaded_file.name
                st.session_state.view_summary = False
                st.success("✅ 5 tailored interview questions synthesized!")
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
        evaluated_feedbacks = []
        for i, q in enumerate(questions):
            fk = f"feedback_{i}"
            if fk in st.session_state and is_genuine_ai_evaluation(st.session_state[fk]):
                fb_data = st.session_state[fk].copy()
                fb_data["question"] = q
                fb_data["answer"] = st.session_state.get(f"answer_{i}", "")
                evaluated_feedbacks.append(fb_data)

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
            with sum_col1:
                st.markdown(f"""
                <div class="glass-card" style="text-align:center;padding:32px;">
                    <div style="font-size:12px;color:var(--text-muted);text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">Overall Composite Score</div>
                    <div style="font-size:56px;font-weight:900;color:var(--accent-light);line-height:1;">{final_stats['avg_score']}</div>
                    <div style="font-size:14px;color:var(--text-muted);margin-top:4px;">out of 10</div>
                    <div style="margin-top:16px;"><span class="status-badge {final_stats['status_class']}">{final_stats['status']}</span></div>
                    <div style="margin-top:12px;font-size:12px;color:var(--text-muted);">{final_stats['evaluated']} of {total_q} questions AI-evaluated</div>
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
                        )
                    st.session_state[save_key] = True
                    st.success("✅ Session archived to your longitudinal career database!")
                except Exception as e:
                    st.warning(f"Note: Could not archive session: {e}")

            # PDF Download
            pdf_col1, pdf_col2 = st.columns([1, 1])
            with pdf_col1:
                try:
                    pdf_buffer = generate_report(
                        evaluated_feedbacks,
                        role,
                        stored_overall_score=final_stats["avg_score"],
                        stored_status=final_stats["status"],
                        scoring_version=SCORING_VERSION_5DIM,
                    )
                    st.download_button(
                        label="📥 Download Executive Assessment Report (PDF)",
                        data=pdf_buffer.getvalue(),
                        file_name="executive_interview_report.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"Failed to compile PDF: {e}")

            with pdf_col2:
                if st.button("⬅ Return to Question Stepper", use_container_width=True):
                    st.session_state.view_summary = False
                    st.rerun()

    else:
        # ── Stepper Header & Pill Navigation ─────────────────────────────────
        step_top_col, timer_col = st.columns([3, 1])
        with step_top_col:
            st.markdown(f"### Question {curr_idx + 1} of {total_q}")
        with timer_col:
            if st.session_state.start_time:
                elapsed = time.time() - st.session_state.start_time
                remaining = max(0, timer_minutes * 60 - int(elapsed))
                m, s = remaining // 60, remaining % 60
                icon = "⏳" if remaining > 60 else "🔴"
                st.markdown(f'<div class="timer-display">{icon} {m:02}:{s:02}</div>', unsafe_allow_html=True)

        # Question Stepper Pills (1-click direct jumping)
        pill_cols = st.columns(total_q)
        for i in range(total_q):
            with pill_cols[i]:
                fb_item = st.session_state.get(f"feedback_{i}")
                if is_genuine_ai_evaluation(fb_item):
                    label_icon = "✅ "
                elif fb_item is not None:
                    label_icon = "⚠️ "
                else:
                    label_icon = ""
                btn_type = "primary" if i == curr_idx else "secondary"
                if st.button(f"{label_icon}Q{i + 1}", key=f"pill_btn_{i}", use_container_width=True, type=btn_type):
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

        answer = st.text_area(
            f"Your Response for Question {curr_idx + 1}",
            key=answer_key,
            height=160,
            placeholder="Structure your answer clearly: state your approach, trade-offs, and concrete examples...",
            label_visibility="collapsed"
        )

        word_count = len(answer.strip().split()) if answer.strip() else 0
        char_count = len(answer.strip())

        act_col1, act_col2 = st.columns([2, 1])
        with act_col1:
            st.markdown(f"<span style='color:var(--text-muted);font-size:12px;'>Length: {word_count} words | {char_count} characters</span>", unsafe_allow_html=True)
        with act_col2:
            if st.button(f"⚡ Evaluate Response Q{curr_idx + 1}", key=f"eval_btn_{curr_idx}", use_container_width=True, type="primary"):
                if answer and answer.strip():
                    with st.spinner("🧠 AI evaluating technical accuracy, clarity, and relevance..."):
                        st.session_state[feedback_key] = evaluate_answer(
                            question=questions[curr_idx],
                            answer=answer,
                            role=role
                        )
                    st.rerun()
                else:
                    st.warning("Please type your response before requesting an evaluation.")

        # ── Evaluation Results (When available) ──────────────────────────────
        if feedback_key in st.session_state:
            fb = st.session_state[feedback_key]
            st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

            if not is_genuine_ai_evaluation(fb):
                error_msg = fb.get(
                    "error_message",
                    "AI evaluation is unavailable or did not produce a genuine Gemini assessment. "
                    "No numerical score was recorded.",
                )
                st.warning(f"⚠️ **Evaluation Unavailable:** {escape_html(error_msg)}")
                if st.button(f"🔄 Retry Evaluation Q{curr_idx + 1}", key=f"retry_eval_btn_{curr_idx}", use_container_width=True):
                    if answer and answer.strip():
                        with st.spinner("🧠 Retrying Gemini AI evaluation..."):
                            st.session_state[feedback_key] = evaluate_answer(
                                question=questions[curr_idx],
                                answer=answer,
                                role=role
                            )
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
                st.session_state.current_question_idx = max(0, curr_idx - 1)
                st.rerun()

        with nav_next_col:
            if st.button("Next Question ➡", disabled=(curr_idx == total_q - 1), use_container_width=True):
                st.session_state.current_question_idx = min(total_q - 1, curr_idx + 1)
                st.rerun()

        with nav_summary_col:
            stats = compute_session_stats()
            summary_btn_label = "🏆 View Final Executive Assessment" if stats["evaluated"] == total_q else f"📊 View Assessment Summary ({stats['evaluated']}/{total_q} Evaluated)"
            if st.button(summary_btn_label, use_container_width=True, type="primary" if stats["evaluated"] == total_q else "secondary"):
                st.session_state.view_summary = True
                st.rerun()
