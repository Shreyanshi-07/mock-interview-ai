
import plotly.graph_objects as go
import streamlit as st

from app.database.connection import get_db
from app.repository.star_repository import STARRepository
from app.services.auth_service import AuthService
from app.services.scoring_service import get_score_color
from app.services.security_utils import escape_html
from app.services.star_coach_service import STARCoachService

# ── Authentication guard ───────────────────────────────────────────────────────
AuthService.require_auth()

st.set_page_config(
    page_title="Behavioral STAR Coach",
    page_icon="⭐",
    layout="wide",
)

# ── Curated Behavioral Questions ──────────────────────────────────────────────
STAR_QUESTION_CATEGORIES = {
    "🔥 FAANG Top Hits": [
        "Tell me about a time you had a technical disagreement with a team member. How did you resolve it?",
        "Describe a time a project was falling behind schedule. What actions did you take to deliver?",
        "Tell me about a complex project that failed or had a major outage. What did you learn and how did you recover?",
        "Describe a situation where you had to make a high-stakes technical decision with incomplete information.",
        "Tell me about a time you mentored a junior engineer or improved team engineering standards."
    ],
    "🤝 Collaboration & Conflict": [
        "Tell me about a time you had to push back on unrealistic product requirements.",
        "Describe a time you worked with a difficult stakeholder or cross-functional partner.",
        "Tell me about a time you received critical feedback. How did you handle and apply it?"
    ],
    "🚀 Ownership & Innovation": [
        "Describe an initiative you drove from inception to launch that significantly improved system performance or business revenue.",
        "Tell me about a time you simplified a complex system or eliminated technical debt."
    ]
}

# ── Page Header ───────────────────────────────────────────────────────────────
st.markdown('<h1 class="hero-title" style="margin-bottom: 8px;">Behavioral STAR Coach</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">'
    'Master the Situation, Task, Action, Result framework. Receive section-by-section scoring, '
    'critical gap identification, a fully rewritten model response, and archive your stories to your personal Story Bank.'
    '</p>',
    unsafe_allow_html=True
)
st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

# ── Tab Navigation ────────────────────────────────────────────────────────────
tab_coach, tab_bank = st.tabs(["⭐ Interactive STAR Coach", "📚 My STAR Story Bank"])

# ── TAB 1: INTERACTIVE STAR COACH ─────────────────────────────────────────────
with tab_coach:
    st.markdown('<div class="section-header"><span>🎯</span> Select or Enter Behavioral Question</div>', unsafe_allow_html=True)

    mode_col1, mode_col2 = st.columns([1, 2])
    with mode_col1:
        question_category = st.selectbox("Category", list(STAR_QUESTION_CATEGORIES.keys()) + ["✍️ Custom Question"])

    with mode_col2:
        if question_category != "✍️ Custom Question":
            selected_question = st.selectbox("Preset Question", STAR_QUESTION_CATEGORIES[question_category])
        else:
            selected_question = st.text_input("Enter Custom Question", placeholder="e.g. Tell me about a time you improved latency...")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-header"><span>📝</span> Your Behavioral Response</div>', unsafe_allow_html=True)

    candidate_answer = st.text_area(
        "Candidate Response",
        height=220,
        placeholder=(
            "Write your complete story here. Tip: Focus on the S-T-A-R framework:\n"
            "• Situation: What was the context, problem, and scale?\n"
            "• Task: What was your specific personal responsibility?\n"
            "• Action: What concrete technical or leadership steps did YOU take?\n"
            "• Result: What was the measurable business or technical outcome (metrics, latency, revenue)?"
        ),
        label_visibility="collapsed"
    )

    word_count = len(candidate_answer.strip().split()) if candidate_answer.strip() else 0
    char_count = len(candidate_answer.strip())

    action_col1, action_col2 = st.columns([2, 1])
    with action_col1:
        st.markdown(f"<span style='color:var(--text-muted);font-size:12px;'>Length: {word_count} words | {char_count} characters</span>", unsafe_allow_html=True)
    with action_col2:
        eval_button = st.button("⚡ Evaluate with STAR Engine", use_container_width=True, type="primary")

    if eval_button:
        if not selected_question or not selected_question.strip():
            st.warning("Please specify a behavioral interview question.")
        elif not candidate_answer or not candidate_answer.strip():
            st.warning("Please write your answer before requesting an evaluation.")
        else:
            with st.spinner("🧠 AI decomposing answer across Situation, Task, Action, and Result dimensions..."):
                try:
                    eval_result = STARCoachService.evaluate_star(
                        question=selected_question.strip(),
                        answer=candidate_answer.strip()
                    )
                    st.session_state.current_star_eval = eval_result
                    st.session_state.current_star_question = selected_question.strip()
                    st.session_state.current_star_answer = candidate_answer.strip()
                    st.session_state.star_saved = False
                    st.success("✅ STAR evaluation complete!")
                except Exception as exc:
                    st.error(f"Evaluation failed: {exc}")

    # ── Evaluation Display ────────────────────────────────────────────────────
    if "current_star_eval" in st.session_state and st.session_state.current_star_eval:
        res = st.session_state.current_star_eval
        st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

        # ── 4 Component Cards ────────────────────────────────────────────────
        st.markdown('<div class="section-header"><span>📊</span> STAR Dimension Scores</div>', unsafe_allow_html=True)
        s_col, t_col, a_col, r_col = st.columns(4)

        def _get_component_color(score: float) -> str:
            return get_score_color(score, scale=10, places=2)

        def _get_overall_color(score: float) -> str:
            return get_score_color(score, scale=10, places=0)

        components = [
            (s_col, "Situation", res.get("situation_score", 0)),
            (t_col, "Task", res.get("task_score", 0)),
            (a_col, "Action (Weight 2x)", res.get("action_score", 0)),
            (r_col, "Result (Weight 2x)", res.get("result_score", 0)),
        ]

        for col, title, score in components:
            c = _get_component_color(score)
            pct = score * 10
            with col:
                st.markdown(f"""
                <div class="glass-card" style="text-align:center;padding:18px;">
                    <div style="font-size:11px;font-weight:700;color:var(--text-muted);text-transform:uppercase;letter-spacing:1px;margin-bottom:6px;">{title}</div>
                    <div style="font-size:36px;font-weight:900;color:{c};line-height:1;">{score}<span style="font-size:14px;color:var(--text-muted)">/10</span></div>
                    <div class="score-bar-track" style="margin-top:10px;">
                        <div class="score-bar-fill" style="width:{pct}%;background:linear-gradient(90deg,{c},{c}dd);"></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # ── Overall Score & Radial Chart Row ─────────────────────────────────
        chart_col1, chart_col2 = st.columns([1, 2])
        overall_score = res.get("overall_score", 0)
        overall_color = _get_overall_color(overall_score)

        with chart_col1:
            st.markdown(f"""
            <div class="glass-card" style="text-align:center;padding:32px;border:1px solid {overall_color}55;">
                <div style="font-size:12px;font-weight:700;color:var(--text-muted);text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;">Composite STAR Score</div>
                <div style="font-size:56px;font-weight:900;color:{overall_color};line-height:1;">{overall_score}</div>
                <div style="font-size:14px;color:var(--text-muted);margin-top:4px;">out of 10</div>
                <div style="margin-top:16px;">
                    <span class="status-badge" style="background:{overall_color}22;color:{overall_color};border:1px solid {overall_color};">
                        {'EXEMPLARY' if overall_score >= 8 else 'COMPETENT' if overall_score >= 6 else 'NEEDS STRUCTURE'}
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with chart_col2:
            fig = go.Figure(go.Scatterpolar(
                r=[res.get("situation_score", 0), res.get("task_score", 0), res.get("action_score", 0), res.get("result_score", 0), res.get("situation_score", 0)],
                theta=["Situation", "Task", "Action", "Result", "Situation"],
                fill='toself',
                fillcolor='rgba(99, 102, 241, 0.25)',
                line=dict(color='#818CF8', width=2),
                marker=dict(size=6, color='#6366F1')
            ))
            fig.update_layout(
                polar=dict(
                    bgcolor='rgba(30, 41, 59, 0.4)',
                    radialaxis=dict(visible=True, range=[0, 10], color='#94A3B8', gridcolor='rgba(255,255,255,0.08)'),
                    angularaxis=dict(color='#F1F5F9', gridcolor='rgba(255,255,255,0.08)')
                ),
                paper_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=40, r=40, t=30, b=30),
                height=220,
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True, key="star_radar_chart")

        # ── Section Feedback Breakdown ───────────────────────────────────────
        st.markdown('<div class="section-header"><span>🔍</span> Detailed Section Feedback</div>', unsafe_allow_html=True)
        fb_c1, fb_c2 = st.columns(2)

        sections = [
            ("Situation", res.get("situation_feedback", ""), res.get("situation_score", 0)),
            ("Task", res.get("task_feedback", ""), res.get("task_score", 0)),
            ("Action", res.get("action_feedback", ""), res.get("action_score", 0)),
            ("Result", res.get("result_feedback", ""), res.get("result_score", 0)),
        ]

        for idx, (s_title, s_fb, s_score) in enumerate(sections):
            col_target = fb_c1 if idx % 2 == 0 else fb_c2
            sc = _get_component_color(s_score)
            with col_target:
                st.markdown(f"""
                <div class="glass-card" style="border-left: 4px solid {sc};padding:18px;margin-bottom:12px;">
                    <div style="font-size:13px;font-weight:700;color:{sc};text-transform:uppercase;margin-bottom:6px;">{escape_html(s_title)} Feedback</div>
                    <div style="font-size:14px;color:var(--text-primary);line-height:1.6;">{escape_html(s_fb)}</div>
                </div>
                """, unsafe_allow_html=True)

        # ── Missing Components Alert ─────────────────────────────────────────
        missing_sections = res.get("missing_sections", [])
        if missing_sections:
            st.warning(f"⚠️ **Missing STAR Components Detected:** Your response scored low on: **{', '.join(missing_sections)}**. Be sure to explicitly quantify actions and outcomes.")

        # ── Rewritten Model Response & Save ───────────────────────────────────
        st.markdown('<div class="section-header"><span>🏆</span> Polished Model STAR Rewrite</div>', unsafe_allow_html=True)
        model_rewrite = res.get("rewritten_star_response", "")

        st.markdown(f"""
        <div class="glass-card" style="border-left: 5px solid var(--accent-light);padding:24px;">
            <div style="font-size:12px;font-weight:700;color:var(--accent-light);text-transform:uppercase;margin-bottom:12px;">Executive Model Answer</div>
            <div style="font-size:14px;color:var(--text-primary);line-height:1.8;white-space:pre-wrap;">{escape_html(model_rewrite)}</div>
        </div>
        """, unsafe_allow_html=True)

        # Save to Story Bank Action
        save_col1, save_col2 = st.columns([1, 1])
        with save_col1:
            if not st.session_state.get("star_saved", False):
                if st.button("💾 Save to My STAR Story Bank", use_container_width=True, type="primary"):
                    try:
                        with get_db() as db:
                            repo = STARRepository(db)
                            repo.save_evaluation(
                                user_id=st.session_state.user_id,
                                question=st.session_state.current_star_question,
                                candidate_answer=st.session_state.current_star_answer,
                                evaluation_result=res
                            )
                        st.session_state.star_saved = True
                        st.success("✅ Saved to your personal STAR Story Bank!")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to save STAR story: {e}")
            else:
                st.info("✅ Archived in your STAR Story Bank!")

        with save_col2:
            st.download_button(
                label="📥 Export Model STAR Story (Markdown)",
                data=f"# Behavioral Interview Story\n\n**Question:** {st.session_state.current_star_question}\n\n**Score:** {overall_score}/10\n\n## Model Answer\n{model_rewrite}",
                file_name="star_story.md",
                mime="text/markdown",
                use_container_width=True
            )

# ── TAB 2: MY STAR STORY BANK ─────────────────────────────────────────────────
with tab_bank:
    st.markdown('<div class="section-header"><span>📚</span> My Saved Behavioral Story Bank</div>', unsafe_allow_html=True)
    st.markdown('<p style="color:var(--text-muted);font-size:13px;">Review and copy your polished, high-scoring STAR stories prior to behavioral loops.</p>', unsafe_allow_html=True)

    try:
        with get_db() as db:
            repo = STARRepository(db)
            saved_stories = repo.get_all_for_user(st.session_state.user_id)
    except Exception as e:
        saved_stories = []
        st.error(f"Could not load story bank: {e}")

    if not saved_stories:
        st.info("💡 You have not saved any STAR stories yet. Complete an evaluation in the **Interactive STAR Coach** tab and click **Save to My STAR Story Bank**.")
    else:
        st.markdown(f"**Total Stories Archived:** {len(saved_stories)}")
        for story in saved_stories:
            score_color = get_score_color(story.overall_score, scale=10, places=0)
            date_str = story.timestamp.strftime("%b %d, %Y")

            with st.expander(f"⭐ [{story.overall_score}/10] {story.question[:80]}... — ({date_str})"):
                st.markdown(f"**Full Question:** {story.question}")
                st.markdown(f"**Overall Score:** <span style='color:{score_color};font-weight:700;'>{story.overall_score}/10</span> (S: {story.situation_score}/10 | T: {story.task_score}/10 | A: {story.action_score}/10 | R: {story.result_score}/10)", unsafe_allow_html=True)

                st.markdown("#### 🎯 Model STAR Rewrite:")
                st.markdown(f"""
                <div class="glass-card" style="padding:16px;border-left:4px solid var(--accent-light);">
                    <div style="font-size:13px;line-height:1.7;white-space:pre-wrap;">{escape_html(story.rewritten_star_response)}</div>
                </div>
                """, unsafe_allow_html=True)

                del_col, copy_col = st.columns([1, 1])
                with del_col:
                    if st.button("🗑️ Delete Story", key=f"del_star_{story.id}"):
                        with get_db() as db:
                            repo = STARRepository(db)
                            repo.delete_evaluation(story.id, st.session_state.user_id)
                        st.success("Deleted from story bank.")
                        st.rerun()
                with copy_col:
                    st.download_button(
                        label="📥 Download Story (.md)",
                        data=f"# {story.question}\n\n{story.rewritten_star_response}",
                        file_name=f"star_story_{story.id}.md",
                        key=f"dl_star_{story.id}"
                    )
