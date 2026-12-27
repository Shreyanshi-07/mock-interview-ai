"""
5_AI_Recruiter.py — AI Recruiter Simulation page.

Allows users to enter interview performance data (or auto-populate from past
interview history) and receive a simulated recruiter hiring decision powered
by Google Gemini.
"""

import logging

import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from app.database.connection import get_db
from app.repository.interview_repository import InterviewRepository
from app.services.auth_service import AuthService
from app.services.recruiter_service import RecruiterService
from app.services.security_utils import escape_html

logger = logging.getLogger(__name__)

# ── Auth guard ────────────────────────────────────────────────────────────────
AuthService.require_auth()

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown(
    '<h1 class="hero-title" style="margin-bottom: 12px;">AI Recruiter Simulation</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-subtitle">'
    "Enter your interview scores and let an AI recruiter evaluate your candidacy — "
    "just like behind the scenes at a real company."
    "</p>",
    unsafe_allow_html=True,
)
st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

# ── Pre-fill defaults from interview history ───────────────────────────────────
default_role: str = ""
default_overall: float = 5.0
default_technical: float = 5.0
default_communication: float = 5.0

try:
    with get_db() as db:
        repo = InterviewRepository(db)
        past_interviews = repo.get_all_interviews(user_id=st.session_state.user_id)

    if past_interviews:
        latest = past_interviews[0]  # most recent (already sorted desc)
        default_role = latest.role or ""
        default_overall = round(float(latest.overall_score if latest.overall_score is not None else 5.0), 1)
        default_technical = round(float(latest.avg_technical if latest.avg_technical is not None else 5.0), 1)
        default_communication = round(float(latest.avg_communication if latest.avg_communication is not None else 5.0), 1)

        # Derive aggregated strengths / weaknesses labels from all sessions
        _all_scores = {
            "Technical": sum(i.avg_technical or 0 for i in past_interviews) / len(past_interviews),
            "Communication": sum(i.avg_communication or 0 for i in past_interviews) / len(past_interviews),
            "Problem Solving": sum(i.avg_problem_solving or 0 for i in past_interviews) / len(past_interviews),
            "Confidence": sum(i.avg_confidence or 0 for i in past_interviews) / len(past_interviews),
            "Relevance": sum(i.avg_relevance or 0 for i in past_interviews) / len(past_interviews),
        }
        _sorted = sorted(_all_scores.items(), key=lambda x: x[1], reverse=True)
        _prefill_strengths = [k for k, v in _sorted if v >= 6.5]
        _prefill_weaknesses = [k for k, v in _sorted if v < 5.0]

        st.markdown(
            f"""
            <div class="glass-card" style="padding:14px 20px; margin-bottom:20px;">
                <span style="color:var(--accent-light); font-weight:700;">Auto-filled</span>
                <span style="color:var(--text-muted); font-size:13px;">
                  &nbsp;— scores pre-populated from your {len(past_interviews)} past interview session(s).
                  You can edit any field below.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        _prefill_strengths = []
        _prefill_weaknesses = []

except SQLAlchemyError:
    logger.exception(
        "AI Recruiter: failed to load past interviews for user_id=%s",
        st.session_state.get("user_id"),
    )
    past_interviews = []
    _prefill_strengths = []
    _prefill_weaknesses = []
    st.warning(
        "Unable to load past interview scores right now. You can still enter them manually below."
    )
except (TypeError, ValueError):
    logger.warning(
        "AI Recruiter: invalid interview score data encountered for user_id=%s",
        st.session_state.get("user_id"),
    )
    past_interviews = []
    _prefill_strengths = []
    _prefill_weaknesses = []
    st.warning(
        "Some past interview scores could not be pre-filled. Please enter them manually below."
    )

# ── Input form ────────────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Candidate Information</div>', unsafe_allow_html=True)

with st.form("recruiter_form", clear_on_submit=False):
    role = st.text_input(
        "Target Role",
        value=default_role,
        placeholder="e.g. Senior Software Engineer, Data Scientist…",
    )

    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Performance Scores</div>', unsafe_allow_html=True)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        overall_score = st.slider(
            "Overall Score",
            min_value=0.0,
            max_value=10.0,
            value=default_overall,
            step=0.1,
            help="Composite interview score (0 = poor, 10 = exceptional)",
        )
    with col_b:
        technical_score = st.slider(
            "Technical Score",
            min_value=0.0,
            max_value=10.0,
            value=default_technical,
            step=0.1,
            help="Depth of technical knowledge demonstrated",
        )
    with col_c:
        communication_score = st.slider(
            "Communication Score",
            min_value=0.0,
            max_value=10.0,
            value=default_communication,
            step=0.1,
            help="Clarity, structure, and articulation of answers",
        )

    st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Qualitative Observations</div>', unsafe_allow_html=True)

    col_left, col_right = st.columns(2)
    with col_left:
        strengths_raw = st.text_area(
            "Strengths (one per line)",
            value="\n".join(_prefill_strengths),
            height=130,
            placeholder="Strong Python fundamentals\nClear communication style\nSolid system design thinking",
        )
    with col_right:
        weaknesses_raw = st.text_area(
            "Weaknesses / Gaps (one per line)",
            value="\n".join(_prefill_weaknesses),
            height=130,
            placeholder="Struggles with SQL optimisation\nLimited cloud experience\nNeeds to improve time management",
        )

    st.markdown('<div style="height:4px;"></div>', unsafe_allow_html=True)
    submitted = st.form_submit_button(
        "Simulate Recruiter Decision",
        use_container_width=True,
        type="primary",
    )

# ── Run simulation on submit ───────────────────────────────────────────────────
if submitted:
    if not role.strip():
        st.error("Please enter a target role before running the simulation.")
    else:
        strengths_list = [s.strip() for s in strengths_raw.splitlines() if s.strip()]
        weaknesses_list = [w.strip() for w in weaknesses_raw.splitlines() if w.strip()]

        with st.spinner("Consulting the recruiter panel…"):
            try:
                result = RecruiterService.simulate_recruiter(
                    role=role.strip(),
                    overall_score=overall_score,
                    technical=technical_score,
                    communication=communication_score,
                    strengths=strengths_list,
                    weaknesses=weaknesses_list,
                )
                st.session_state.recruiter_result = result
            except Exception:
                logger.exception(
                    "AI Recruiter: simulation failed for user_id=%s",
                    st.session_state.get("user_id"),
                )
                st.error(
                    "Unable to complete the recruiter simulation right now. Please try again."
                )

# ── Render results ─────────────────────────────────────────────────────────────
if "recruiter_result" in st.session_state:
    res = st.session_state.recruiter_result

    decision: str = res.get("decision", "Maybe")
    confidence: int = int(res.get("confidence", 0))
    next_round: str = res.get("next_round", "—")
    salary_estimate: str = res.get("salary_estimate", "—")
    recruiter_notes: str = res.get("recruiter_notes", "")
    result_strengths = res.get("strengths", [])
    concerns = res.get("concerns", [])
    missing_skills = res.get("missing_skills", [])

    # Decision colour mapping
    _decision_styles: dict[str, dict] = {
        "Hire": {
            "bg": "rgba(34, 197, 94, 0.18)",
            "border": "var(--success)",
            "color": "var(--success)",
            "label": "HIRE",
        },
        "Maybe": {
            "bg": "rgba(245, 158, 11, 0.18)",
            "border": "#F59E0B",
            "color": "#F59E0B",
            "label": "MAYBE",
        },
        "Reject": {
            "bg": "rgba(239, 68, 68, 0.18)",
            "border": "var(--rose)",
            "color": "var(--rose)",
            "label": "REJECT",
        },
    }
    style = _decision_styles.get(decision, _decision_styles["Maybe"])

    st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Recruiter Decision</div>', unsafe_allow_html=True)

    # ── Decision badge + KPI cards ─────────────────────────────────────────
    badge_col, conf_col, round_col, salary_col = st.columns([2, 1, 1, 1])

    with badge_col:
        st.markdown(
            f"""
            <div style="
                background:{style['bg']};
                border:2px solid {style['border']};
                border-radius:16px;
                padding:28px 20px;
                text-align:center;
            ">
                <div style="
                    font-size:42px;
                    font-weight:900;
                    letter-spacing:4px;
                    color:{style['color']};
                    line-height:1;
                ">{style['label']}</div>
                <div style="font-size:13px; color:var(--text-muted); margin-top:8px; text-transform:uppercase; letter-spacing:1px;">
                    Recruiter Decision
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with conf_col:
        st.markdown(
            f"""
            <div class="glass-card" style="text-align:center; padding:28px 12px;">
                <div style="font-size:30px; font-weight:800; color:var(--accent-light);">{confidence}%</div>
                <div style="font-size:11px; color:var(--text-muted); text-transform:uppercase; margin-top:4px;">Confidence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with round_col:
        st.markdown(
            f"""
            <div class="glass-card" style="text-align:center; padding:28px 12px;">
                <div style="font-size:15px; font-weight:700; color:var(--text-primary); line-height:1.3;">{escape_html(next_round)}</div>
                <div style="font-size:11px; color:var(--text-muted); text-transform:uppercase; margin-top:6px;">Next Round</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with salary_col:
        st.markdown(
            f"""
            <div class="glass-card" style="text-align:center; padding:28px 12px;">
                <div style="font-size:15px; font-weight:700; color:var(--success); line-height:1.3;">{escape_html(salary_estimate)}</div>
                <div style="font-size:11px; color:var(--text-muted); text-transform:uppercase; margin-top:6px;">Salary Estimate</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Recruiter notes ────────────────────────────────────────────────────
    st.markdown('<div style="height:16px;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Recruiter Notes</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="glass-card" style="padding:20px 24px; line-height:1.75; font-size:15px; color:var(--text-primary);">
            {escape_html(recruiter_notes)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Strengths / Concerns / Missing Skills ──────────────────────────────
    st.markdown('<div style="height:16px;"></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Detailed Breakdown</div>', unsafe_allow_html=True)

    col_s, col_c, col_m = st.columns(3)

    def _render_list_items(items: list, color: str, icon: str) -> str:
        if not items:
            return '<li style="color:var(--text-muted); font-style:italic;">None identified</li>'
        return "".join(
            f'<li style="color:{color}; margin-bottom:6px;">{icon} {escape_html(item)}</li>'
            for item in items
        )

    with col_s:
        st.markdown(
            f"""
            <div class="glass-card" style="padding:18px 20px;">
                <div style="font-size:13px; font-weight:700; color:var(--success); text-transform:uppercase; margin-bottom:12px; letter-spacing:1px;">Strengths</div>
                <ul style="padding-left:0; list-style:none; margin:0;">
                    {_render_list_items(result_strengths, "var(--success)", "+")}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_c:
        st.markdown(
            f"""
            <div class="glass-card" style="padding:18px 20px;">
                <div style="font-size:13px; font-weight:700; color:var(--rose); text-transform:uppercase; margin-bottom:12px; letter-spacing:1px;">Concerns</div>
                <ul style="padding-left:0; list-style:none; margin:0;">
                    {_render_list_items(concerns, "var(--rose)", "!")}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_m:
        st.markdown(
            f"""
            <div class="glass-card" style="padding:18px 20px;">
                <div style="font-size:13px; font-weight:700; color:#F59E0B; text-transform:uppercase; margin-bottom:12px; letter-spacing:1px;">Missing Skills</div>
                <ul style="padding-left:0; list-style:none; margin:0;">
                    {_render_list_items(missing_skills, "#F59E0B", "~")}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
