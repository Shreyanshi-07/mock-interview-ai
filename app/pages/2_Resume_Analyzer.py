import json

import streamlit as st

from app.database.connection import get_db
from app.repository.resume_repository import ResumeRepository
from app.services.auth_service import AuthService
from app.services.resume_analyzer_service import ResumeAnalyzerService
from app.services.resume_service import extract_text_from_pdf
from app.services.security_utils import escape_html

AuthService.require_auth()

st.markdown('<h1 class="hero-title" style="margin-bottom: 24px;">Resume Analyzer</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-subtitle">Upload your resume to get an AI-powered ATS and Quality score.</p>', unsafe_allow_html=True)
st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

uploaded_file = st.file_uploader("📄 Upload your resume (PDF only)", type=["pdf"], key="resume_upload")

if uploaded_file is not None:
    if st.button("🚀 Analyze Resume", use_container_width=True):
        try:
            extracted_text = extract_text_from_pdf(uploaded_file)
            if not extracted_text or len(extracted_text.strip()) < 50:
                st.error("⚠️ Could not extract meaningful text from the PDF.")
                st.stop()

            with st.spinner("🤖 Analyzing your resume..."):
                analysis_result = ResumeAnalyzerService.analyze_resume(extracted_text)

                # Save to database
                with get_db() as db:
                    repo = ResumeRepository(db)
                    repo.save_analysis(
                        user_id=st.session_state.user_id,
                        resume_filename=uploaded_file.name,
                        ats_score=analysis_result.get("ats_score", 0),
                        quality_score=analysis_result.get("quality_score", 0),
                        analysis_data=json.dumps(analysis_result)
                    )
                st.session_state.current_analysis = analysis_result
                st.success("Analysis complete and saved to history!")
        except Exception as e:
            st.error(f"⚠️ Error analyzing resume: {e!s}")

# Display current analysis
if "current_analysis" in st.session_state:
    result = st.session_state.current_analysis

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="glass-card" style="text-align:center;">
            <div style="font-size:32px;font-weight:800;color:var(--accent-light);">{result.get("ats_score", 0)}/100</div>
            <div style="font-size:12px;color:var(--text-muted);text-transform:uppercase;">ATS Score</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="glass-card" style="text-align:center;">
            <div style="font-size:32px;font-weight:800;color:var(--success);">{result.get("quality_score", 0)}/100</div>
            <div style="font-size:12px;color:var(--text-muted);text-transform:uppercase;">Quality Score</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Skills Assessment</div>', unsafe_allow_html=True)
    st.markdown(f"**Technical Skills:** {', '.join(result.get('technical_skills', []))}")
    st.markdown(f"**Soft Skills:** {', '.join(result.get('soft_skills', []))}")
    st.markdown(f"<span style='color:var(--rose)'>**Missing Skills:** {escape_html(', '.join(str(s) for s in result.get('missing_skills', [])))}</span>", unsafe_allow_html=True)

    st.markdown('<div class="section-header">Feedback</div>', unsafe_allow_html=True)
    st.markdown("**Strengths:**")
    for item in result.get('strengths', []):
        st.markdown(f"- {item}")

    st.markdown("**Weaknesses & Improvements:**")
    for item in result.get('weaknesses', []):
        st.markdown(f"- {item}")

    st.markdown("**Rewritten Bullet Suggestions:**")
    for item in result.get('rewritten_bullet_suggestions', []):
        st.markdown(f"- {item}")

st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)
st.markdown('<div class="section-header">Analysis History</div>', unsafe_allow_html=True)
try:
    with get_db() as db:
        repo = ResumeRepository(db)
        history = repo.get_all_for_user(st.session_state.user_id)
        if not history:
            st.info("No past analyses found.")
        else:
            for item in history:
                st.markdown(f"""
                <div class="glass-card" style="padding:16px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <div>
                            <div style="font-size:16px;font-weight:700;">{escape_html(item.resume_filename)}</div>
                            <div style="font-size:13px;color:var(--text-muted);">{item.timestamp.strftime("%Y-%m-%d %H:%M")}</div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:14px;font-weight:800;color:var(--accent-light);">ATS: {item.ats_score}</div>
                            <div style="font-size:14px;font-weight:800;color:var(--success);">Quality: {item.quality_score}</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
except Exception as e:
    st.error(f"Error loading history: {e}")
