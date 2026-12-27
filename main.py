import streamlit as st

from app.repository.interview_repository import InterviewRepository
from app.services.auth_service import AuthService

# Auto-initialize database tables on app start
InterviewRepository.create_tables()

st.set_page_config(
    page_title="AI Career Coach",
    page_icon="🎯",
    layout="wide",
)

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

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    color: var(--text-primary) !important;
}

.stApp {
    background: linear-gradient(145deg, #0F172A 0%, #1a1f3a 50%, #0F172A 100%) !important;
}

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
</style>
"""

st.markdown(DESIGN_CSS, unsafe_allow_html=True)

if not AuthService.has_valid_session():
    AuthService.clear_invalid_auth_state()
    st.markdown('<h1 style="text-align: center; color: var(--accent-light); margin-top: 50px;">AI Career Coach SaaS</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: var(--text-muted); margin-bottom: 40px;">Welcome back. Please log in or register.</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        with st.container():
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            tab1, tab2 = st.tabs(["Login", "Register"])

            with tab1:
                login_email = st.text_input("Email", key="log_email")
                login_password = st.text_input("Password", type="password", key="log_pass")
                if st.button("Log In", use_container_width=True):
                    if AuthService.login(login_email, login_password):
                        st.rerun()
                    else:
                        st.error("Invalid email or password.")

            with tab2:
                reg_email = st.text_input("Email", key="reg_email")
                reg_password = st.text_input("Password", type="password", key="reg_pass")
                if st.button("Register", use_container_width=True):
                    if not reg_email or not reg_password:
                        st.error("Please fill in all fields.")
                    else:
                        success, msg = AuthService.register(reg_email, reg_password)
                        if success:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)
            st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

# --- Auth Guard Passed ---

pg = st.navigation({
    "Interview Practice": [
        st.Page("app/pages/0_Dashboard.py", title="Performance Dashboard", icon="📊"),
        st.Page("app/pages/1_Mock_Interview.py", title="Technical Mock Interview", icon="🎯"),
        st.Page("app/pages/6_STAR_Coach.py", title="Behavioral STAR Coach", icon="⭐"),
    ],
    "Career Suite": [
        st.Page("app/pages/2_Resume_Analyzer.py", title="ATS Resume Analyzer", icon="📄"),
        st.Page("app/pages/3_Job_Match.py", title="Job Match & Gap Analyzer", icon="🔍"),
        st.Page("app/pages/4_Learning_Roadmap.py", title="Personalized Study Roadmap", icon="🗺️"),
        st.Page("app/pages/5_AI_Recruiter.py", title="AI Recruiter Simulation", icon="🤖"),
    ]
})

with st.sidebar:
    st.markdown(f"**Logged in as:** {st.session_state.user_email}")
    if st.button("Log Out"):
        AuthService.logout()
        st.rerun()

pg.run()
