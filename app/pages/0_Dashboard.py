import hashlib
import json
import logging

import pandas as pd
import plotly.express as px
import streamlit as st

from app.constants import SCORING_VERSION_LEGACY_4DIM
from app.database.connection import get_db
from app.repository.interview_repository import InterviewRepository
from app.repository.job_match_repository import JobMatchRepository
from app.repository.resume_repository import ResumeRepository
from app.repository.star_repository import STARRepository
from app.services.analytics_service import AnalyticsService
from app.services.auth_service import AuthService
from app.services.report_service import generate_report
from app.services.scoring_service import (
    COLOR_GOOD,
    COLOR_HOLD,
    COLOR_LOW,
    COLOR_STRONG,
)
from app.services.security_utils import escape_html

logger = logging.getLogger(__name__)

_VERDICT_BADGE_COLORS = {
    "STRONG HIRE": COLOR_STRONG,
    "HIRE": COLOR_GOOD,
    "HOLD": COLOR_HOLD,
    "NO HIRE": COLOR_LOW,
}
_LEGACY_UNKNOWN_STATUS_COLOR = "#64748B"


def _get_status_badge_color(recommendation_status: str | None) -> str:
    """Derive badge color from the stored verdict, matching PDF conventions."""
    normalized = (recommendation_status or "").strip().upper()
    return _VERDICT_BADGE_COLORS.get(normalized, _LEGACY_UNKNOWN_STATUS_COLOR)


def _compute_pdf_fingerprint(interview, feedbacks: list[dict]) -> str:
    """Build a deterministic fingerprint so cached PDFs invalidate on any data change."""
    payload = {
        "id": interview.id,
        "role": interview.role,
        "overall_score": interview.overall_score,
        "recommendation_status": interview.recommendation_status,
        "scoring_version": interview.scoring_version,
        "feedbacks": feedbacks,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()

# ── Authentication guard ───────────────────────────────────────────────────────
AuthService.require_auth()

st.set_page_config(
    page_title="Candidate Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
)

# ── Page Header ───────────────────────────────────────────────────────────────
user_email = st.session_state.get("user_email", "Candidate")
st.markdown('<h1 class="hero-title" style="margin-bottom: 4px;">Performance & Readiness Dashboard</h1>', unsafe_allow_html=True)
st.markdown(
    f'<p class="hero-subtitle">Candidate Intelligence Hub for <strong>{escape_html(user_email)}</strong> • Real-time longitudinal readiness, diagnostic growth, and personalized practice coaching</p>',
    unsafe_allow_html=True
)
st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

# ── Fetch User-Scoped Data ───────────────────────────────────────────────────
user_id = st.session_state.user_id

try:
    with get_db() as db:
        interview_repo = InterviewRepository(db)
        star_repo = STARRepository(db)
        resume_repo = ResumeRepository(db)
        job_repo = JobMatchRepository(db)

        all_interviews = interview_repo.get_all_interviews(user_id=user_id)
        all_stars = star_repo.get_all_for_user(user_id=user_id)
        all_resumes = resume_repo.get_all_for_user(user_id=user_id)
        all_jobs = job_repo.get_all_for_user(user_id=user_id)
except Exception:
    logger.exception("Dashboard: failed to load candidate records for user_id=%s", user_id)
    st.error("Unable to load your dashboard records right now. Please refresh and try again.")
    st.stop()

# ── Check Data Presence ───────────────────────────────────────────────────────
has_interviews = len(all_interviews) > 0
has_stars = len(all_stars) > 0
has_resumes = len(all_resumes) > 0
has_jobs = len(all_jobs) > 0

# ── Helper for Readiness Colors (aligned to Analytics 85 / 70 / 50 tiers) ────
def get_readiness_color(score: float) -> str:
    if score >= 85:
        return "#10B981"  # Emerald
    elif score >= 70:
        return "#6366F1"  # Indigo
    elif score >= 50:
        return "#F59E0B"  # Amber
    return "#EF4444"      # Rose

def _render_next_best_practice(rec: dict, button_key: str) -> None:
    """Render the personalized 'What Should I Practice Next?' recommendation card."""
    st.markdown(f"""
    <div class="glass-card" style="border: 1px solid rgba(99, 102, 241, 0.4); border-left: 6px solid var(--accent); padding:24px;">
        <div style="display:flex; align-items:center; gap:8px; margin-bottom:8px;">
            <span style="font-size:24px;">🎯</span>
            <div style="font-size:18px; font-weight:800; color:var(--text-primary);">YOUR NEXT BEST PRACTICE: {escape_html(rec['focus_title'])}</div>
        </div>
        <p style="font-size:14px; color:#C7D2FE; margin-bottom:14px; line-height:1.6;">
            <strong>Diagnostic Rationale:</strong> {escape_html(rec['why'])}
        </p>
        <div style="font-size:13px; font-weight:700; color:var(--text-muted); text-transform:uppercase; margin-bottom:8px;">Recommended Next Steps:</div>
    """, unsafe_allow_html=True)

    for item in rec["action_items"]:
        st.markdown(f"<div style='font-size:13px; color:var(--text-primary); margin-bottom:4px;'>→ {escape_html(item)}</div>", unsafe_allow_html=True)

    st.markdown("</div>", unsafe_allow_html=True)

    rec_btn_col1, _ = st.columns([1, 2])
    with rec_btn_col1:
        if st.button(rec["button_label"], key=button_key, use_container_width=True, type="primary"):
            st.switch_page(f"app/pages/{rec['target_page']}")


def _render_star_summary_card(star_evals: list) -> None:
    """Render the Behavioral STAR Bank summary card from real saved evaluations."""
    star_sum = AnalyticsService.get_star_summary(star_evals)
    if star_sum["count"] > 0:
        story_label = "story" if star_sum["count"] == 1 else "stories"
        st.markdown(f"""
        <div class="glass-card" style="padding:20px;">
            <div style="font-size:13px; font-weight:700; color:var(--accent-light); text-transform:uppercase; margin-bottom:12px;">Behavioral STAR Bank</div>
            <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                <span style="color:var(--text-muted);">Average STAR Score (All-Time):</span>
                <strong>{star_sum['avg_score']}/10</strong>
            </div>
            <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                <span style="color:var(--text-muted);">Stories Saved:</span>
                <strong>{star_sum['count']} {story_label}</strong>
            </div>
            <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                <span style="color:var(--text-muted);">Strongest Component:</span>
                <strong style="color:var(--success);">{escape_html(star_sum['strongest'])}</strong>
            </div>
            <div style="display:flex; justify-content:space-between;">
                <span style="color:var(--text-muted);">Focus Component:</span>
                <strong style="color:var(--rose);">{escape_html(star_sum['weakest'])}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="glass-card" style="padding:20px;">
            <div style="font-size:13px; font-weight:700; color:var(--accent-light); text-transform:uppercase; margin-bottom:8px;">Behavioral STAR Bank</div>
            <p style="font-size:13px; color:var(--text-muted);">No STAR stories saved yet. Practice structured answers to build your interview story bank.</p>
        </div>
        """, unsafe_allow_html=True)


# ── 1. OVERALL INTERVIEW READINESS HERO ────────────────────────────────────────
readiness_data = AnalyticsService.get_overall_interview_readiness(
    interviews=all_interviews,
    star_evals=all_stars,
    job_matches=all_jobs,
    resume_analyses=all_resumes
)

if not has_interviews and not has_stars:
    # ── ONBOARDING EMPTY STATE (NO INTERVIEWS, NO STAR STORIES) ──────────────
    st.markdown("""
    <div class="glass-card" style="text-align:center; padding:40px 24px; border: 1px dashed rgba(99, 102, 241, 0.4);">
        <span style="font-size:48px;">🚀</span>
        <h2 style="font-size:24px; font-weight:800; margin:12px 0 6px 0;">Your Interview Journey Starts Here</h2>
        <p style="color:var(--text-muted); max-width:600px; margin:0 auto 20px auto; font-size:14px; line-height:1.6;">
            Complete your first resume-grounded mock interview or behavioral STAR session to establish your performance baseline and unlock personalized readiness analytics.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col_cta1, col_cta2, col_cta3 = st.columns(3)
    with col_cta1:
        if st.button("🎯 Launch Mock Technical Interview", use_container_width=True, type="primary"):
            st.switch_page("app/pages/1_Mock_Interview.py")
    with col_cta2:
        if st.button("⭐ Practice Behavioral STAR Coach", use_container_width=True):
            st.switch_page("app/pages/6_STAR_Coach.py")
    with col_cta3:
        if st.button("📄 Analyze Resume with ATS Engine", use_container_width=True):
            st.switch_page("app/pages/2_Resume_Analyzer.py")

elif not has_interviews and has_stars:
    # ── STAR-ONLY STATE (REAL STAR PROGRESS + TECHNICAL BASELINE CTA) ────────
    st.info(escape_html(readiness_data["message"]))

    rec = AnalyticsService.get_next_best_practice_recommendation(
        interviews=all_interviews,
        star_evals=all_stars,
        job_matches=all_jobs,
        resume_analyses=all_resumes,
    )
    _render_next_best_practice(rec, button_key="next_best_practice_star_only_btn")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header"><span>⭐</span> Behavioral Progress So Far</div>', unsafe_allow_html=True)
    star_only_col, _ = st.columns(2)
    with star_only_col:
        _render_star_summary_card(all_stars)

else:
    # ── READINESS HERO BANNER ─────────────────────────────────────────────────
    r_score = readiness_data["score"]
    r_color = get_readiness_color(r_score)
    r_tier = readiness_data["tier"]
    r_delta_label = readiness_data["delta_label"]

    r_col1, r_col2 = st.columns([1, 2])
    with r_col1:
        st.markdown(f"""
        <div class="glass-card" style="text-align:center; padding:28px 20px; border-left: 5px solid {r_color};">
            <div style="font-size:12px; font-weight:700; color:var(--text-muted); text-transform:uppercase; letter-spacing:1px; margin-bottom:6px;">Interview Readiness Index</div>
            <div style="font-size:11px; color:var(--text-muted); margin-bottom:8px;">Last 5 Sessions</div>
            <div style="font-size:56px; font-weight:900; color:{r_color}; line-height:1;">{r_score}<span style="font-size:18px; color:var(--text-muted);">/100</span></div>
            <div style="margin-top:10px;">
                <span class="status-badge" style="background:{r_color}22; color:{r_color}; border:1px solid {r_color}; font-size:11px; padding:4px 14px;">{escape_html(r_tier)}</span>
            </div>
            <div style="font-size:13px; color:var(--text-muted); margin-top:12px;">
                📈 <strong>{escape_html(r_delta_label)}</strong>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with r_col2:
        tech_comp = readiness_data.get("technical_component", 0)
        star_comp = readiness_data.get("star_component")
        career_comp = readiness_data.get("career_component")

        weights = readiness_data.get("weights", {"technical": 0.60, "star": 0.20, "career": 0.20})
        tech_weight_pct = int(weights.get("technical", 0) * 100)
        star_weight_pct = int(weights.get("star", 0) * 100)
        career_weight_pct = int(weights.get("career", 0) * 100)

        tech_bar_color = get_readiness_color(tech_comp)
        star_val = star_comp if star_comp is not None else 0
        star_bar_color = get_readiness_color(star_val)
        star_label = f"{star_comp}/100" if star_comp is not None else "Not Calibrated Yet"
        career_val = career_comp if career_comp is not None else 0
        career_bar_color = get_readiness_color(career_val)
        career_label = f"{career_comp}/100" if career_comp is not None else "Not Calibrated Yet"

        calibration_html = ""
        calibration_html += '<div class=\"glass-card\" style=\"padding:22px;\">'
        calibration_html += '<div style=\"font-size:14px; font-weight:700; color:var(--text-primary); margin-bottom:14px;\">Readiness Calibration Breakdown</div>'
        calibration_html += '<div style=\"margin-bottom:12px;\">'
        calibration_html += '<div style=\"display:flex; justify-content:space-between; font-size:13px; font-weight:600; margin-bottom:4px;\">'
        calibration_html += f'<span style=\"color:var(--text-muted);">Technical Screening Calibration (Weight {tech_weight_pct}% • Last 5 Sessions)</span>'
        calibration_html += f'<span style=\"color:{tech_bar_color};">{tech_comp}/100</span>'
        calibration_html += '</div>'
        calibration_html += '<div class=\"score-bar-track\" style=\"height:6px;\">'
        calibration_html += f'<div class=\"score-bar-fill\" style=\"width:{tech_comp}%; background:linear-gradient(90deg, {tech_bar_color}, {tech_bar_color}dd);\"></div>'
        calibration_html += '</div></div>'
        calibration_html += '<div style=\"margin-bottom:12px;\">'
        calibration_html += '<div style=\"display:flex; justify-content:space-between; font-size:13px; font-weight:600; margin-bottom:4px;\">'
        calibration_html += f'<span style=\"color:var(--text-muted);">Behavioral STAR Mastery (Weight {star_weight_pct}% • Last 5 Stories)</span>'
        calibration_html += f'<span style=\"color:{star_bar_color};">{star_label}</span>'
        calibration_html += '</div>'
        calibration_html += '<div class=\"score-bar-track\" style=\"height:6px;\">'
        calibration_html += f'<div class=\"score-bar-fill\" style=\"width:{star_val}%; background:linear-gradient(90deg, #6366F1, #818CF8);\"></div>'
        calibration_html += '</div></div>'
        calibration_html += '<div>'
        calibration_html += '<div style=\"display:flex; justify-content:space-between; font-size:13px; font-weight:600; margin-bottom:4px;\">'
        calibration_html += f'<span style=\"color:var(--text-muted);">Resume ATS &amp; Job Match Alignment (Weight {career_weight_pct}% • Latest)</span>'
        calibration_html += f'<span style=\"color:{career_bar_color};">{career_label}</span>'
        calibration_html += '</div>'
        calibration_html += '<div class=\"score-bar-track\" style=\"height:6px;\">'
        calibration_html += f'<div class=\"score-bar-fill\" style=\"width:{career_val}%; background:linear-gradient(90deg, #10B981, #34D399);\"></div>'
        calibration_html += '</div></div>'
        calibration_html += '</div>'
        st.markdown(calibration_html, unsafe_allow_html=True)

    # ── 2. COMPETENCY SCORECARD ───────────────────────────────────────────────
    st.markdown('<div class="section-header"><span>🏆</span> Core Competency Scorecard</div>', unsafe_allow_html=True)
    st.caption("Latest session score vs. previous session (Behavioral / STAR reflects latest saved story).")
    scorecard = AnalyticsService.get_competency_scorecard(all_interviews, all_stars)

    sc_cols = st.columns(len(scorecard))
    for idx, (dim_name, dim_info) in enumerate(scorecard.items()):
        c_score = dim_info["score"]
        c_color = get_readiness_color(c_score)
        with sc_cols[idx]:
            st.markdown(f"""
            <div class="glass-card" style="padding:16px; text-align:center; height:100%;">
                <div style="font-size:11px; font-weight:700; color:var(--text-muted); text-transform:uppercase; margin-bottom:6px; letter-spacing:0.5px;">{escape_html(dim_name)}</div>
                <div style="font-size:32px; font-weight:900; color:{c_color}; line-height:1;">{c_score}<span style="font-size:13px; color:var(--text-muted);">/100</span></div>
                <div style="font-size:11px; color:var(--accent-light); margin:6px 0; font-weight:600;">{escape_html(dim_info['trend'])}</div>
                <div style="font-size:11px; color:var(--text-muted); line-height:1.4;">{escape_html(dim_info['interpretation'])}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── 3. PERFORMANCE OVER TIME (PLOTLY LINE CHART WITH PERIOD FILTER) ───────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header"><span>📈</span> Longitudinal Competency Trends</div>', unsafe_allow_html=True)

    tab_7d, tab_30d, tab_90d, tab_all = st.tabs(["7 Days", "30 Days", "90 Days", "All Time"])
    period_map = [(tab_7d, 7), (tab_30d, 30), (tab_90d, 90), (tab_all, None)]

    for tab_obj, days in period_map:
        with tab_obj:
            trend_data = AnalyticsService.get_longitudinal_trends(all_interviews, all_stars, period_days=days)
            if not trend_data:
                st.info("No interviews completed within this time filter.")
            else:
                df_trend = pd.DataFrame(trend_data)
                fig = px.line(
                    df_trend,
                    x="Date",
                    y=["Overall", "Technical", "Problem Solving", "Communication", "Confidence", "Relevance"],
                    markers=True,
                    color_discrete_map={
                        "Overall": "#818CF8",
                        "Technical": "#10B981",
                        "Problem Solving": "#F59E0B",
                        "Communication": "#38BDF8",
                        "Confidence": "#F43F5E",
                        "Relevance": "#A78BFA",
                    }
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#F1F5F9"),
                    xaxis=dict(showgrid=False, title=None),
                    yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.08)", range=[0, 100], title="Competency Score (0-100)"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    margin=dict(l=10, r=10, t=20, b=10),
                    height=280
                )
                st.plotly_chart(fig, use_container_width=True, key=f"trend_chart_{days}")

    # ── 4. STRENGTHS & WEAKNESSES DIAGNOSTICS (2 COLUMNS) ─────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.caption("Strengths and priority areas reflect your latest session scorecard.")
    sw_data = AnalyticsService.get_identified_strengths_and_weaknesses(all_interviews, all_stars)

    col_str, col_weak = st.columns(2)
    with col_str:
        st.markdown('<div class="section-header" style="color:var(--success);"><span>💪</span> Validated Strengths</div>', unsafe_allow_html=True)
        if sw_data["strengths"]:
            for s in sw_data["strengths"]:
                st.markdown(f"""
                <div class="feedback-item feedback-strength" style="padding:14px; margin-bottom:10px;">
                    <div style="display:flex; justify-content:space-between; font-weight:700; font-size:14px; margin-bottom:4px;">
                        <span>✓ {escape_html(s['competency'])}</span>
                        <span>{s['score']}/100</span>
                    </div>
                    <div style="font-size:13px; opacity:0.9;">{escape_html(s['insight'])}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Complete more interview sessions to highlight verified strengths.")

    with col_weak:
        st.markdown('<div class="section-header" style="color:var(--rose);"><span>⚠️</span> Priority Areas to Improve</div>', unsafe_allow_html=True)
        if sw_data["weaknesses"]:
            for w in sw_data["weaknesses"]:
                st.markdown(f"""
                <div class="feedback-item feedback-weakness" style="padding:14px; margin-bottom:10px;">
                    <div style="display:flex; justify-content:space-between; font-weight:700; font-size:14px; margin-bottom:4px;">
                        <span>⚠ {escape_html(w['competency'])}</span>
                        <span>{w['score']}/100</span>
                    </div>
                    <div style="font-size:13px; opacity:0.9; margin-bottom:6px;">{escape_html(w['insight'])}</div>
                    <div style="font-size:12px; font-weight:600; color:#FECDD3;">Recommended: {escape_html(w['recommendation'])}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No critical weaknesses identified.")

    # ── 5. "WHAT SHOULD I PRACTICE NEXT?" RECOMMENDATION ──────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    rec = AnalyticsService.get_next_best_practice_recommendation(
        interviews=all_interviews,
        star_evals=all_stars,
        job_matches=all_jobs,
        resume_analyses=all_resumes
    )
    _render_next_best_practice(rec, button_key="next_best_practice_btn")

    # ── 6. CAREER & BEHAVIORAL READINESS INTEGRATION ──────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header"><span>💼</span> Career & Behavioral Readiness</div>', unsafe_allow_html=True)

    c_col1, c_col2 = st.columns(2)
    with c_col1:
        _render_star_summary_card(all_stars)

    with c_col2:
        career_sum = AnalyticsService.get_career_readiness_summary(all_resumes, all_jobs)
        ats = career_sum["ats_score"]
        jm = career_sum["job_match_percentage"]
        skills = career_sum["missing_skills"]

        if ats is not None or jm is not None:
            st.markdown(f"""
            <div class="glass-card" style="padding:20px;">
                <div style="font-size:13px; font-weight:700; color:var(--success); text-transform:uppercase; margin-bottom:12px;">Resume & Job Alignment</div>
                <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                    <span style="color:var(--text-muted);">Latest Resume ATS Score:</span>
                    <strong>{f"{ats:.0f}/100" if ats is not None else "N/A"}</strong>
                </div>
                <div style="display:flex; justify-content:space-between; margin-bottom:8px;">
                    <span style="color:var(--text-muted);">Latest Job Match:</span>
                    <strong>{f"{jm:.0f}%" if jm is not None else "N/A"}</strong>
                </div>
                <div style="margin-top:8px;">
                    <span style="color:var(--text-muted); font-size:12px;">Top Priority Skill Gaps:</span>
                    <div style="margin-top:4px;">
                        {' '.join(f'<span class="skill-tag" style="font-size:11px; padding:3px 8px;">{escape_html(s)}</span>' for s in skills) if skills else '<span style="color:var(--text-muted); font-size:12px;">None identified</span>'}
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="glass-card" style="padding:20px;">
                <div style="font-size:13px; font-weight:700; color:var(--success); text-transform:uppercase; margin-bottom:8px;">Resume & Job Alignment</div>
                <p style="font-size:13px; color:var(--text-muted);">Run the ATS Resume Analyzer or Job Match tool to benchmark your profile against real job descriptions.</p>
            </div>
            """, unsafe_allow_html=True)

    # ── 7. DETAILED INTERACTIVE SESSION HISTORY & REPORT RE-DOWNLOAD ──────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header"><span>📜</span> Historical Interview Sessions & Drill-Down</div>', unsafe_allow_html=True)

    for interview in all_interviews:
        try:
            date_str = interview.timestamp.strftime("%b %d, %Y • %H:%M")
            status_color = _get_status_badge_color(interview.recommendation_status)
            is_legacy_4_dim = interview.scoring_version == SCORING_VERSION_LEGACY_4DIM

            with st.expander(f"🎯 {interview.role} ({interview.difficulty}) — Score: {interview.overall_score}/10 — {date_str}"):
                h_col1, h_col2, h_col3 = st.columns([1, 1, 1])
                with h_col1:
                    st.markdown(f"**Recommendation:** <span class='status-badge' style='background:{status_color}22;color:{status_color};border:1px solid {status_color};font-size:11px;padding:3px 10px;'>{escape_html(interview.recommendation_status)}</span>", unsafe_allow_html=True)
                with h_col2:
                    st.markdown(f"**Resume Used:** {interview.resume_filename or 'None (Standard Role)'}")
                with h_col3:
                    st.markdown(f"**Session ID:** `{interview.session_id[:8]}...`")
                    if getattr(interview, "requested_question_count", None) is not None:
                        st.caption(
                            f"Questions: {interview.question_count} saved / "
                            f"{interview.requested_question_count} requested"
                        )

                # Detailed Questions Drill-down
                questions = interview.questions or []
                if questions:
                    source_labels = {
                        "gemini": "AI-generated",
                        "document_grounded_fallback": "Document-grounded fallback",
                        "curated_bank": "Curated question bank",
                    }
                    comp_labels = {
                        "fundamentals": "Fundamentals",
                        "system_design": "System Design",
                        "debugging_ops": "Debugging & Ops",
                        "security": "Security",
                        "behavioral_scenario": "Behavioral Scenario",
                        "role_specific": "Role-Specific",
                    }
                    st.markdown("#### Question Evaluations:")
                    for q_idx, q_eval in enumerate(questions, start=1):
                        ans_preview = q_eval.candidate_answer[:200] + ("..." if len(q_eval.candidate_answer) > 200 else "")
                        relevance_display = (
                            "N/A (Legacy 4-dim)"
                            if is_legacy_4_dim
                            else f"{q_eval.relevance_score}/10"
                        )
                        meta_parts = []
                        q_src = getattr(q_eval, "question_source", None)
                        if q_src:
                            meta_parts.append(f"Source: {escape_html(source_labels.get(q_src, q_src))}")
                        q_comp = getattr(q_eval, "competency", None)
                        if q_comp:
                            meta_parts.append(f"Competency: {escape_html(comp_labels.get(q_comp, q_comp))}")
                        q_diff = getattr(q_eval, "difficulty", None)
                        if q_diff:
                            meta_parts.append(f"Difficulty: {escape_html(q_diff)}")
                        meta_html = (
                            f'<div style="font-size:11px; color:var(--text-muted); margin-bottom:6px;">'
                            f'{" • ".join(meta_parts)}</div>'
                            if meta_parts
                            else ""
                        )
                        st.markdown(f"""
                        <div class="glass-card" style="padding:14px; margin-bottom:10px;">
                            <div style="font-weight:700; font-size:14px; color:var(--text-primary); margin-bottom:4px;">Q{q_idx}: {escape_html(q_eval.question_text)}</div>
                            {meta_html}
                            <div style="font-size:12px; color:var(--text-muted); margin-bottom:8px;"><strong>Answer:</strong> {escape_html(ans_preview)}</div>
                            <div style="display:flex; gap:12px; flex-wrap:wrap; font-size:12px; margin-bottom:6px;">
                                <span>Technical: <strong>{q_eval.technical_score}/10</strong></span>
                                <span>Communication: <strong>{q_eval.communication_score}/10</strong></span>
                                <span>Problem Solving: <strong>{q_eval.problem_solving_score}/10</strong></span>
                                <span>Confidence: <strong>{q_eval.confidence_score}/10</strong></span>
                                <span>Relevance: <strong>{relevance_display}</strong></span>
                            </div>
                            <div style="font-size:12px; color:var(--accent-light);"><strong>Summary:</strong> {escape_html(q_eval.summary)}</div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.info("No individual question evaluations recorded for this session.")

                # Re-generate & Download PDF Report
                try:
                    feedbacks_reconstructed = []
                    for q in questions:
                        fb_entry = {
                            "question": q.question_text,
                            "answer": q.candidate_answer,
                            "technical_score": q.technical_score,
                            "communication_score": q.communication_score,
                            "problem_solving": q.problem_solving_score,
                            "confidence": q.confidence_score,
                            "summary": q.summary,
                            "strengths": [b.content for b in (q.bullets or []) if b.bullet_type == "strength"],
                            "weaknesses": [b.content for b in (q.bullets or []) if b.bullet_type == "weakness"],
                            "improvements": [b.content for b in (q.bullets or []) if b.bullet_type == "improvement"]
                        }
                        if not is_legacy_4_dim:
                            fb_entry["relevance_score"] = q.relevance_score
                        feedbacks_reconstructed.append(fb_entry)

                    if feedbacks_reconstructed:
                        fingerprint = _compute_pdf_fingerprint(interview, feedbacks_reconstructed)
                        pdf_cache_key = f"dashboard_pdf_{interview.id}"
                        cached_pdf = st.session_state.get(pdf_cache_key)
                        if cached_pdf and cached_pdf.get("fingerprint") == fingerprint:
                            st.download_button(
                                label=f"📥 Download PDF Report ({interview.role} - {interview.session_id[:6]})",
                                data=cached_pdf["data"],
                                file_name=f"report_{interview.session_id[:8]}.pdf",
                                mime="application/pdf",
                                key=f"dl_rep_{interview.id}",
                            )
                        elif st.button(
                            f"📄 Prepare PDF Report ({interview.role} - {interview.session_id[:6]})",
                            key=f"prep_rep_{interview.id}",
                        ):
                            pdf_buf = generate_report(
                                feedbacks_reconstructed,
                                interview.role,
                                stored_overall_score=interview.overall_score,
                                stored_status=interview.recommendation_status,
                                scoring_version=interview.scoring_version,
                            )
                            pdf_bytes = pdf_buf.getvalue()
                            st.session_state[pdf_cache_key] = {
                                "fingerprint": fingerprint,
                                "data": pdf_bytes,
                            }
                            st.rerun()
                except Exception:
                    logger.exception(
                        "Dashboard: failed to compile PDF report for interview_id=%s",
                        getattr(interview, "id", "?"),
                    )
                    st.warning("Unable to generate the PDF report right now. Please try again later.")

        except Exception:
            logger.exception(
                "Dashboard: failed to render historical interview record id=%s",
                getattr(interview, "id", "?"),
            )
            st.warning(
                "Unable to load historical interview details for one session. "
                "Please refresh and try again."
            )
