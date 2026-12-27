import json

import streamlit as st

from app.database.connection import get_db
from app.repository.job_match_repository import JobMatchRepository
from app.services.auth_service import AuthService
from app.services.job_match_service import JobMatchService
from app.services.resume_service import extract_text_from_pdf
from app.services.security_utils import escape_html

AuthService.require_auth()

st.markdown('<h1 class="hero-title" style="margin-bottom: 24px;">Job Match Analyzer</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-subtitle">Upload your resume and paste a Job Description to see how well you match.</p>', unsafe_allow_html=True)
st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    uploaded_file = st.file_uploader("📄 Upload your resume (PDF only)", type=["pdf"], key="job_match_upload")
with col2:
    job_title = st.text_input("Job Title")
    job_description = st.text_area("Paste Job Description Here", height=150)

if uploaded_file is not None and job_title and job_description:
    if st.button("🚀 Analyze Match", use_container_width=True):
        try:
            extracted_text = extract_text_from_pdf(uploaded_file)
            if not extracted_text or len(extracted_text.strip()) < 50:
                st.error("⚠️ Could not extract meaningful text from the PDF.")
                st.stop()

            with st.spinner("🤖 Analyzing match..."):
                match_result = JobMatchService.analyze_match(extracted_text, job_description)

                # Save to database
                with get_db() as db:
                    repo = JobMatchRepository(db)
                    repo.save_analysis(
                        user_id=st.session_state.user_id,
                        resume_filename=uploaded_file.name,
                        job_title=job_title,
                        match_percentage=match_result.get("match_percentage", 0),
                        analysis_data=json.dumps(match_result)
                    )
                st.session_state.current_job_match = match_result
                st.success("Match analysis complete and saved to history!")
        except Exception as e:
            st.error(f"⚠️ Error analyzing match: {e!s}")

# Display current analysis
if "current_job_match" in st.session_state:
    result = st.session_state.current_job_match

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="glass-card" style="text-align:center;">
            <div style="font-size:32px;font-weight:800;color:var(--accent-light);">{result.get("match_percentage", 0)}%</div>
            <div style="font-size:12px;color:var(--text-muted);text-transform:uppercase;">Overall Match</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="glass-card" style="text-align:center;">
            <div style="font-size:32px;font-weight:800;color:var(--success);">{result.get("interview_readiness_score", 0)}/100</div>
            <div style="font-size:12px;color:var(--text-muted);text-transform:uppercase;">Interview Readiness Score</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Gap Analysis</div>', unsafe_allow_html=True)
    st.markdown(f"<span style='color:var(--rose)'>**Missing Skills:** {escape_html(', '.join(str(s) for s in result.get('missing_skills', [])))}</span>", unsafe_allow_html=True)
    st.markdown(f"<span style='color:var(--rose)'>**Missing Keywords:** {escape_html(', '.join(str(s) for s in result.get('missing_keywords', [])))}</span>", unsafe_allow_html=True)
    st.markdown(f"<span style='color:var(--rose)'>**Missing Technologies:** {escape_html(', '.join(str(s) for s in result.get('missing_technologies', [])))}</span>", unsafe_allow_html=True)
    st.markdown(f"<span style='color:var(--rose)'>**Missing Certifications:** {escape_html(', '.join(str(s) for s in result.get('missing_certifications', [])))}</span>", unsafe_allow_html=True)

    st.markdown('<div class="section-header">Actionable Advice</div>', unsafe_allow_html=True)
    st.markdown("**Resume Improvements:**")
    for item in result.get('resume_improvements', []):
        st.markdown(f"- {item}")

    st.markdown("**Recommended Topics to Study:**")
    for item in result.get('recommended_topics', []):
        st.markdown(f"- {item}")

st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)
st.markdown('<div class="section-header">Analysis History</div>', unsafe_allow_html=True)
try:
    with get_db() as db:
        repo = JobMatchRepository(db)
        history = repo.get_all_for_user(st.session_state.user_id)
        if not history:
            st.info("No past job matches found.")
        else:
            for item in history:
                st.markdown(f"""
                <div class="glass-card" style="padding:16px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <div>
                            <div style="font-size:16px;font-weight:700;">{escape_html(item.job_title)}</div>
                            <div style="font-size:13px;color:var(--text-muted);">{item.timestamp.strftime("%Y-%m-%d %H:%M")} | Resume: {escape_html(item.resume_filename)}</div>
                        </div>
                        <div style="text-align:right;">
                            <div style="font-size:24px;font-weight:800;color:var(--accent-light);">{item.match_percentage}%</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
except Exception as e:
    st.error(f"Error loading history: {e}")
