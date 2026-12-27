"""Tests for reporting and chart services."""

import io

import fitz
import pytest
from matplotlib.figure import Figure

from app.constants import SCORING_VERSION_LEGACY_4DIM
from app.services.chart_service import (
    create_plotly_comparison_bar,
    create_plotly_radar_chart,
    create_radar_chart,
    save_radar_chart,
)
from app.services.report_service import generate_report


def test_create_radar_chart():
    """Test explicit legacy 4-dim radar chart renders 4 labels without inventing Relevance."""
    mock_feedback = {
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6
    }
    with pytest.raises(ValueError, match="relevance_score"):
        create_radar_chart(mock_feedback)

    fig = create_radar_chart(mock_feedback, allow_legacy_4_dim=True)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    labels = [tick.get_text() for tick in fig.axes[0].get_xticklabels()]
    assert labels == ["Technical", "Communication", "Problem Solving", "Confidence"]
    fig.clear()


def test_save_radar_chart_in_memory():
    """Test that save_radar_chart returns a valid PNG bytes stream for explicit legacy 4-dim input."""
    mock_feedback = {
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6
    }
    buffer = save_radar_chart(mock_feedback, allow_legacy_4_dim=True)
    assert isinstance(buffer, io.BytesIO)
    # Check that PNG magic bytes are present
    png_data = buffer.getvalue()
    assert png_data.startswith(b"\x89PNG\r\n\x1a\n")


def test_generate_report_single_feedback():
    """Test PDF generation with explicit legacy 4-dim feedback dictionary."""
    mock_feedback = {
        "question": "What is Python?",
        "answer": "A programming language.",
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6,
        "summary": "Good overall explanation.",
        "strengths": ["Clear definition"],
        "weaknesses": ["Could add more examples"],
        "improvements": ["Give code samples"]
    }

    with pytest.raises(ValueError, match="relevance_score"):
        generate_report(mock_feedback, role="Software Engineer")

    pdf_buffer = generate_report(
        mock_feedback,
        role="Software Engineer",
        scoring_version=SCORING_VERSION_LEGACY_4DIM,
    )
    assert isinstance(pdf_buffer, io.BytesIO)

    # Check PDF magic header and legacy Relevance note
    pdf_data = pdf_buffer.getvalue()
    assert pdf_data.startswith(b"%PDF")
    with fitz.open(stream=pdf_data, filetype="pdf") as doc:
        text = "".join(page.get_text() for page in doc)
    assert "N/A (Legacy 4-dim)" in text
    assert "Gemini AI API (gemini-3.5-flash-lite)" in text
    assert "gemini-2.5-flash" not in text


def test_generate_report_multiple_feedbacks():
    """Test PDF generation with multiple explicit legacy 4-dim feedback dictionaries."""
    mock_feedbacks = [
        {
            "question": "What is Python?",
            "answer": "A programming language.",
            "technical_score": 8,
            "communication_score": 7,
            "problem_solving": 9,
            "confidence": 6,
            "summary": "Good overall explanation.",
            "strengths": ["Clear definition"],
            "weaknesses": ["Could add more examples"],
            "improvements": ["Give code samples"]
        },
        {
            "question": "What is SQL?",
            "answer": "A query language.",
            "technical_score": 6,
            "communication_score": 8,
            "problem_solving": 7,
            "confidence": 8,
            "summary": "Understands joins well.",
            "strengths": ["Understands basic joins"],
            "weaknesses": ["Lacks index details"],
            "improvements": ["Explain indexes"]
        }
    ]

    pdf_buffer = generate_report(
        mock_feedbacks,
        role="Backend Developer",
        scoring_version=SCORING_VERSION_LEGACY_4DIM,
    )
    assert isinstance(pdf_buffer, io.BytesIO)

    # Check PDF magic header
    pdf_data = pdf_buffer.getvalue()
    assert pdf_data.startswith(b"%PDF")


def test_five_dimension_charts_include_relevance_and_two_decimal_tooltips():
    """All three chart builders plot 5 dimensions and show 2-decimal precision in Plotly tooltips."""
    fb = {
        "question": "Explain distributed caching.",
        "technical_score": 7.56,
        "communication_score": 8.25,
        "problem_solving": 6.75,
        "confidence": 7.1,
        "relevance_score": 9.33,
    }
    mpl_fig = create_radar_chart(fb)
    mpl_labels = [tick.get_text() for tick in mpl_fig.axes[0].get_xticklabels()]
    assert mpl_labels == ["Technical", "Communication", "Problem Solving", "Confidence", "Relevance"]
    mpl_fig.clear()

    plotly_radar = create_plotly_radar_chart(fb)
    trace = plotly_radar.data[0]
    assert list(trace.theta) == [
        "Technical",
        "Communication",
        "Problem Solving",
        "Confidence",
        "Relevance",
        "Technical",
    ]
    assert list(trace.r) == [7.56, 8.25, 6.75, 7.1, 9.33, 7.56]
    assert ":.2f" in trace.hovertemplate

    bar_fig = create_plotly_comparison_bar([fb])
    assert [t.name for t in bar_fig.data] == [
        "Technical",
        "Communication",
        "Problem Solving",
        "Confidence",
        "Relevance",
    ]
    assert all(":.2f" in t.hovertemplate for t in bar_fig.data)
    assert list(bar_fig.data[4].y) == [9.33]
