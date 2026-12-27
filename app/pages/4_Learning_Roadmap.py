"""
4_Learning_Roadmap.py
---------------------
Streamlit page that lets authenticated users generate a personalised
AI-powered 4-week learning roadmap based on their target role, weak areas,
and skill gaps.
"""

import streamlit as st

from app.services.auth_service import AuthService
from app.services.roadmap_service import RoadmapService
from app.services.security_utils import escape_html

# ---------------------------------------------------------------------------
# Auth guard – must be the very first call on the page
# ---------------------------------------------------------------------------
AuthService.require_auth()

# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------
st.markdown(
    '<h1 class="hero-title" style="margin-bottom: 24px;">Learning Roadmap</h1>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="hero-subtitle">'
    "Generate a personalised 4-week study plan tailored to your target role, "
    "weak areas, and current skill gaps."
    "</p>",
    unsafe_allow_html=True,
)
st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Input form
# ---------------------------------------------------------------------------
WEAK_AREA_OPTIONS: list[str] = [
    "Technical Knowledge",
    "Communication",
    "Problem Solving",
    "Confidence",
    "System Design",
    "Algorithms",
    "Data Structures",
]

col_left, col_right = st.columns(2)

with col_left:
    role = st.text_input(
        "Target Role",
        placeholder="e.g. Senior Software Engineer, Data Scientist",
        key="roadmap_role",
    )
    weak_areas: list[str] = st.multiselect(
        "Weak Areas",
        options=WEAK_AREA_OPTIONS,
        default=[],
        help="Select the areas you most want to strengthen.",
        key="roadmap_weak_areas",
    )

with col_right:
    gaps_raw = st.text_input(
        "Skill Gaps (comma-separated)",
        placeholder="e.g. Kubernetes, GraphQL, System Design",
        help="List technologies or skills you are missing for this role.",
        key="roadmap_gaps",
    )

job_gaps: list[str] = [g.strip() for g in gaps_raw.split(",") if g.strip()] if gaps_raw else []

st.markdown("<br>", unsafe_allow_html=True)
generate_btn = st.button(
    "Generate Roadmap",
    use_container_width=True,
    key="roadmap_generate_btn",
)

# ---------------------------------------------------------------------------
# Generation logic
# ---------------------------------------------------------------------------
if generate_btn:
    if not role.strip():
        st.error("Please enter a target role before generating a roadmap.")
    else:
        with st.spinner("Building your personalised roadmap..."):
            try:
                roadmap = RoadmapService.generate_roadmap(
                    role=role.strip(),
                    weak_areas=weak_areas,
                    job_gaps=job_gaps,
                )
                st.session_state.current_roadmap = roadmap
                st.success("Your roadmap is ready!")
            except Exception as exc:
                st.error(f"Failed to generate roadmap: {exc}")

# ---------------------------------------------------------------------------
# Roadmap rendering
# ---------------------------------------------------------------------------
if "current_roadmap" in st.session_state:
    roadmap_data: dict = st.session_state.current_roadmap

    st.markdown('<hr class="styled-divider">', unsafe_allow_html=True)
    st.markdown(
        f'<div class="section-header">4-Week Roadmap &mdash; {escape_html(roadmap_data.get("role", role))}</div>',
        unsafe_allow_html=True,
    )

    # Priority colour mapping
    PRIORITY_COLOURS: dict[str, str] = {
        "High":   "var(--rose)",
        "Medium": "var(--warning)",
        "Low":    "var(--success)",
    }

    weeks: list[dict] = roadmap_data.get("weeks", [])

    for week_data in weeks:
        week_num: int       = week_data.get("week", 0)
        title: str          = week_data.get("title", "")
        topics: list[str]   = week_data.get("topics", [])
        resources: list[str]= week_data.get("resources", [])
        practice: list[str] = week_data.get("practice_suggestions", [])
        priority: str       = week_data.get("priority", "Medium")
        hours: int          = week_data.get("estimated_hours", 0)

        priority_colour = PRIORITY_COLOURS.get(priority, "var(--warning)")

        # Build bullet list HTML helpers
        def _bullet_list(items: list[str], colour: str = "var(--text-primary)") -> str:
            """Render a list of strings as styled HTML bullet points."""
            if not items:
                return "<p style='color:var(--text-muted);font-size:13px;'>None provided.</p>"
            rows = "".join(
                f"<li style='margin-bottom:6px;color:{colour};font-size:14px;'>{escape_html(item)}</li>"
                for item in items
            )
            return f"<ul style='padding-left:20px;margin:0;'>{rows}</ul>"

        st.markdown(
            f"""
            <div class="glass-card">

              <!-- Week header row -->
              <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:16px;">
                <div>
                  <div style="font-size:12px;color:var(--text-muted);
                              text-transform:uppercase;letter-spacing:1px;margin-bottom:4px;">
                    Week {week_num}
                  </div>
                  <div style="font-size:20px;font-weight:700;color:var(--text-primary);">
                    {escape_html(title)}
                  </div>
                </div>
                <div style="display:flex;flex-direction:column;align-items:flex-end;gap:8px;">
                  <span style="
                    background:rgba(0,0,0,0.25);
                    border:1px solid {priority_colour};
                    color:{priority_colour};
                    font-size:11px;
                    font-weight:700;
                    padding:3px 10px;
                    border-radius:20px;
                    text-transform:uppercase;
                    letter-spacing:0.5px;">
                    {escape_html(priority)} Priority
                  </span>
                  <span style="font-size:12px;color:var(--text-muted);">
                    ~{hours} hrs
                  </span>
                </div>
              </div>

              <!-- Topics -->
              <div style="margin-bottom:14px;">
                <div style="font-size:13px;font-weight:600;color:var(--accent-light);
                            text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px;">
                  Topics
                </div>
                {_bullet_list(topics, "var(--text-primary)")}
              </div>

              <!-- Resources -->
              <div style="margin-bottom:14px;">
                <div style="font-size:13px;font-weight:600;color:var(--accent-light);
                            text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px;">
                  Resources
                </div>
                {_bullet_list(resources, "var(--accent-light)")}
              </div>

              <!-- Practice Suggestions -->
              <div>
                <div style="font-size:13px;font-weight:600;color:var(--accent-light);
                            text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px;">
                  Practice Suggestions
                </div>
                {_bullet_list(practice, "var(--success)")}
              </div>

            </div>
            """,
            unsafe_allow_html=True,
        )
