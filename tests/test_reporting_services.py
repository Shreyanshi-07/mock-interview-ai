"""Tests for reporting and chart services."""

import io

from matplotlib.figure import Figure

from app.services.chart_service import create_radar_chart, save_radar_chart
from app.services.report_service import generate_report


def test_create_radar_chart():
    """Test that create_radar_chart returns a Figure object with correct structure."""
    mock_feedback = {
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6
    }
    fig = create_radar_chart(mock_feedback)
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1
    fig.clear()


def test_save_radar_chart_in_memory():
    """Test that save_radar_chart returns a valid PNG bytes stream."""
    mock_feedback = {
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6
    }
    buffer = save_radar_chart(mock_feedback)
    assert isinstance(buffer, io.BytesIO)
    # Check that PNG magic bytes are present
    png_data = buffer.getvalue()
    assert png_data.startswith(b"\x89PNG\r\n\x1a\n")


def test_generate_report_single_feedback():
    """Test PDF generation with a single feedback dictionary."""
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

    pdf_buffer = generate_report(mock_feedback, role="Software Engineer")
    assert isinstance(pdf_buffer, io.BytesIO)

    # Check PDF magic header
    pdf_data = pdf_buffer.getvalue()
    assert pdf_data.startswith(b"%PDF")


def test_generate_report_multiple_feedbacks():
    """Test PDF generation with multiple feedback dictionaries (aggregation)."""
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

    pdf_buffer = generate_report(mock_feedbacks, role="Backend Developer")
    assert isinstance(pdf_buffer, io.BytesIO)

    # Check PDF magic header
    pdf_data = pdf_buffer.getvalue()
    assert pdf_data.startswith(b"%PDF")
