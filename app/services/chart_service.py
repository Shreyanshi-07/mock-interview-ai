import io
from typing import Any

import numpy as np
import plotly.graph_objects as go
from matplotlib.figure import Figure

# ---------------------------------------------------------------------------
# Matplotlib-based charts (used by PDF report service – DO NOT MODIFY)
# ---------------------------------------------------------------------------

def create_radar_chart(
    feedback: dict[str, Any]
) -> Figure:
    labels = [
        "Technical",
        "Communication",
        "Problem Solving",
        "Confidence"
    ]
    scores = [
        feedback["technical_score"],
        feedback["communication_score"],
        feedback["problem_solving"],
        feedback["confidence"]
    ]
    scores += scores[:1]
    angles = np.linspace(
        0,
        2 * np.pi,
        len(labels),
        endpoint=False
    ).tolist()
    angles += angles[:1]

    # Redesigned premium styling for Matplotlib figure
    fig = Figure(figsize=(5, 5), facecolor="#F8FAFC")
    ax = fig.add_subplot(111, polar=True, facecolor="#FFFFFF")

    # Plot line & fill
    ax.plot(angles, scores, color="#4F46E5", linewidth=2.5, linestyle="solid")
    ax.fill(angles, scores, color="#6366F1", alpha=0.20)

    # Configure grids and spines
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10, fontweight="bold", color="#1E293B")

    # Customize gridlines
    ax.grid(color="#E2E8F0", linestyle="--", linewidth=0.8)
    ax.spines["polar"].set_color("#CBD5E1")
    ax.spines["polar"].set_linewidth(1.0)

    # Customize radial ticks
    ax.set_ylim(0, 10)
    ax.set_rgrids([2, 4, 6, 8, 10], angle=45, color="#64748B", size=8)  # type: ignore[attr-defined]

    return fig


def save_radar_chart(
    feedback: dict[str, Any]
) -> io.BytesIO:
    fig = create_radar_chart(feedback)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    buffer.seek(0)
    fig.clear()
    return buffer


# ---------------------------------------------------------------------------
# Plotly-based interactive charts (used by Streamlit UI)
# ---------------------------------------------------------------------------

_DARK_BG = "#0F172A"
_INDIGO = "#6366F1"
_INDIGO_FILL = "rgba(99, 102, 241, 0.30)"
_GRID_COLOR = "rgba(255, 255, 255, 0.15)"
_WHITE = "#FFFFFF"
_WHITE_DIM = "rgba(255, 255, 255, 0.65)"


def create_plotly_radar_chart(feedback: dict[str, Any]) -> go.Figure:
    """Create a dark-themed interactive Plotly radar chart.

    Renders the four interview dimensions (Technical, Communication,
    Problem Solving, Confidence) as a filled spider/radar chart with an
    indigo accent on a dark background.  Designed to be displayed inside
    a Streamlit app via ``st.plotly_chart``.

    Parameters
    ----------
    feedback : Dict[str, Any]
        A dictionary containing at minimum the keys
        ``technical_score``, ``communication_score``,
        ``problem_solving``, and ``confidence`` with numeric values
        (0-10 scale).

    Returns
    -------
    go.Figure
        A Plotly Figure object ready for rendering.
    """

    categories = [
        "Technical",
        "Communication",
        "Problem Solving",
        "Confidence",
    ]
    scores = [
        feedback["technical_score"],
        feedback["communication_score"],
        feedback["problem_solving"],
        feedback["confidence"],
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Scatterpolar(
            r=scores + scores[:1],
            theta=categories + categories[:1],
            fill="toself",
            fillcolor=_INDIGO_FILL,
            line=dict(color=_INDIGO, width=2.5),
            marker=dict(size=7, color=_INDIGO),
            hovertemplate=(
                "<b>%{theta}</b><br>"
                "Score: %{r:.1f}/10"
                "<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        polar=dict(
            bgcolor=_DARK_BG,
            radialaxis=dict(
                visible=True,
                range=[0, 10],
                tickvals=[2, 4, 6, 8, 10],
                tickfont=dict(color=_WHITE_DIM, size=10),
                gridcolor=_GRID_COLOR,
                linecolor=_GRID_COLOR,
            ),
            angularaxis=dict(
                tickfont=dict(color=_WHITE, size=13, family="Inter, sans-serif"),
                gridcolor=_GRID_COLOR,
                linecolor=_GRID_COLOR,
            ),
        ),
        paper_bgcolor=_DARK_BG,
        plot_bgcolor=_DARK_BG,
        showlegend=False,
        margin=dict(l=60, r=60, t=30, b=30),
        height=420,
    )

    return fig


def create_plotly_comparison_bar(feedbacks: list[dict[str, Any]]) -> go.Figure:
    """Create a grouped bar chart comparing scores across questions.

    Each question produces a cluster of four bars — one per evaluation
    dimension — making it easy to spot relative strengths and weaknesses
    across the interview.

    Parameters
    ----------
    feedbacks : List[Dict[str, Any]]
        A list of feedback dictionaries.  Each dict must contain
        ``technical_score``, ``communication_score``,
        ``problem_solving``, and ``confidence``.  An optional
        ``question`` key is used for x-axis labels; if absent, questions
        are numbered sequentially (Q1, Q2, …).

    Returns
    -------
    go.Figure
        A Plotly Figure object ready for rendering.
    """

    dimensions = [
        ("Technical", "technical_score", "#6366F1"),
        ("Communication", "communication_score", "#10B981"),
        ("Problem Solving", "problem_solving", "#F59E0B"),
        ("Confidence", "confidence", "#F43F5E"),
    ]

    question_labels = [
        fb.get("question", f"Q{i + 1}")
        for i, fb in enumerate(feedbacks)
    ]
    # Truncate long question text for neat axis labels
    question_labels = [
        (q[:28] + "…") if len(q) > 30 else q
        for q in question_labels
    ]

    fig = go.Figure()

    for dim_name, key, color in dimensions:
        values = [fb.get(key, 0) for fb in feedbacks]
        fig.add_trace(
            go.Bar(
                name=dim_name,
                x=question_labels,
                y=values,
                marker=dict(
                    color=color,
                    cornerradius=4,
                ),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    f"{dim_name}: " + "%{y:.1f}/10"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="group",
        bargap=0.25,
        bargroupgap=0.08,
        paper_bgcolor=_DARK_BG,
        plot_bgcolor=_DARK_BG,
        font=dict(family="Inter, sans-serif", color=_WHITE),
        xaxis=dict(
            tickfont=dict(color=_WHITE_DIM, size=11),
            showgrid=False,
            linecolor=_GRID_COLOR,
        ),
        yaxis=dict(
            range=[0, 10.5],
            tickvals=[0, 2, 4, 6, 8, 10],
            tickfont=dict(color=_WHITE_DIM, size=11),
            gridcolor=_GRID_COLOR,
            linecolor=_GRID_COLOR,
            title=dict(text="Score", font=dict(color=_WHITE_DIM, size=12)),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            font=dict(color=_WHITE, size=12),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=50, r=20, t=50, b=40),
        height=400,
    )

    return fig
