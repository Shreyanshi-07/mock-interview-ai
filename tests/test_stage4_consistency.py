"""Stage 4 regression tests for PDF reports, charts, Dashboard, Mock Interview, STAR, and AI Recruiter."""

from pathlib import Path

import fitz
import pytest

from app.constants import SCORING_VERSION_5DIM, SCORING_VERSION_LEGACY_4DIM
from app.services.chart_service import (
    create_plotly_comparison_bar,
    create_plotly_radar_chart,
)
from app.services.report_service import generate_report
from app.services.scoring_service import COLOR_GOOD, COLOR_HOLD, COLOR_STRONG, get_score_color

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_pdf_text(buf) -> str:
    with fitz.open(stream=buf.getvalue(), filetype="pdf") as doc:
        return "".join(page.get_text() for page in doc)


@pytest.mark.parametrize(
    ("score", "expected_verdict"),
    [
        (8.0, "STRONG HIRE"),
        (7.95, "STRONG HIRE"),  # rounds to 8.0
        (6.0, "HIRE"),
        (4.0, "HOLD"),
        (3.94, "NO HIRE"),
    ],
)
def test_report_uses_canonical_five_dim_overall_and_verdict_boundaries(score, expected_verdict):
    fb = {
        "question": "Explain consistency.",
        "answer": "Consistency guarantees reads reflect writes.",
        "technical_score": score,
        "communication_score": score,
        "problem_solving": score,
        "confidence": score,
        "relevance_score": score,
        "summary": "Summary.",
        "strengths": ["Clear"],
        "weaknesses": [],
        "improvements": [],
    }
    text = _extract_pdf_text(
        generate_report([fb], role="Backend Engineer", scoring_version=SCORING_VERSION_5DIM)
    )
    assert expected_verdict in text
    assert "Relevance" in text


def test_report_preserves_stored_historical_score_and_status_and_relevance_coaching():
    """Stored overrides prevent verdict drift; Relevance is included in grid and coaching."""
    fb = {
        "question": "Describe sharding.",
        "answer": "Split rows by shard key.",
        "technical_score": 9.0,
        "communication_score": 9.0,
        "problem_solving": 9.0,
        "confidence": 9.0,
        "relevance_score": 2.0,  # Lowest dim -> should trigger Relevance Focus coaching
        "summary": "Drifted slightly off topic.",
        "strengths": ["Strong fundamentals"],
        "weaknesses": ["Off topic"],
        "improvements": ["Answer directly"],
    }
    text = _extract_pdf_text(
        generate_report(
            [fb],
            role="Backend Engineer",
            stored_overall_score=5.4,
            stored_status="LEGACY HOLD",
            scoring_version=SCORING_VERSION_5DIM,
        )
    )
    assert "5.4/10" in text
    assert "LEGACY HOLD" in text
    assert "Key Area Focus: Relevance Focus" in text
    assert "2.00/10" in text
    assert "Historical recommendation status preserved" in text


def test_report_conflicting_stored_status_overrides_color_and_readiness_label():
    """Score 8.2 with historical stored_status='HIRE' must consistently render HIRE (indigo, PREPARED)."""
    fb = {
        "question": "Design a queue.",
        "answer": "Use durable partitioned logs.",
        "technical_score": 8.2,
        "communication_score": 8.2,
        "problem_solving": 8.2,
        "confidence": 8.2,
        "relevance_score": 8.2,
        "summary": "Strong design.",
        "strengths": ["Clear architecture"],
        "weaknesses": [],
        "improvements": [],
    }
    pdf_buf = generate_report(
        [fb],
        role="Backend Engineer",
        stored_overall_score=8.2,
        stored_status="HIRE",
        scoring_version=SCORING_VERSION_5DIM,
    )
    pdf_bytes = pdf_buf.getvalue()
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        text = "".join(page.get_text() for page in doc)
        cover_spans = [
            span
            for block in doc[0].get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for span in line.get("spans", [])
        ]

    assert "8.2/10" in text
    assert "HIRE" in text
    assert "STRONG HIRE" not in text
    assert "HIGHLY PREPARED" not in text
    assert "READINESS STATUS: \xa0 PREPARED" in text or "PREPARED" in text

    hire_spans = [s for s in cover_spans if s["text"].strip() == "HIRE"]
    assert hire_spans, "Expected HIRE verdict span on cover page"
    # #6366F1 == 0x6366F1 (COLOR_GOOD / HIRE), never #10B981 (COLOR_STRONG / STRONG HIRE)
    assert hire_spans[0]["color"] == int(COLOR_GOOD.lstrip("#"), 16)
    assert hire_spans[0]["color"] != int(COLOR_STRONG.lstrip("#"), 16)


def test_report_escapes_xml_in_non_canonical_stored_status():
    """Custom stored_status values containing XML/HTML must remain escaped everywhere."""
    fb = {
        "question": "Q",
        "answer": "A",
        "technical_score": 7,
        "communication_score": 7,
        "problem_solving": 7,
        "confidence": 7,
        "relevance_score": 7,
        "summary": "S",
        "strengths": [],
        "weaknesses": [],
        "improvements": [],
    }
    payload = "<script>alert(1)</script>"
    text = _extract_pdf_text(
        generate_report(
            [fb],
            role="SWE",
            stored_overall_score=7.0,
            stored_status=payload,
            scoring_version=SCORING_VERSION_5DIM,
        )
    )
    assert payload in text


def test_report_rejects_invalid_scoring_version_and_missing_relevance():
    fb_4dim = {
        "question": "Q",
        "answer": "A",
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6,
    }
    with pytest.raises(ValueError, match="scoring_version"):
        generate_report([fb_4dim], role="SWE", scoring_version="bad_ver")
    with pytest.raises(ValueError, match="relevance_score"):
        generate_report([fb_4dim], role="SWE")


def test_charts_reject_missing_relevance_without_legacy_flag():
    fb_4dim = {
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6,
    }
    with pytest.raises(ValueError, match="relevance_score"):
        create_plotly_radar_chart(fb_4dim)
    with pytest.raises(ValueError, match="relevance_score"):
        create_plotly_comparison_bar([fb_4dim])

    radar = create_plotly_radar_chart(fb_4dim, allow_legacy_4_dim=True)
    assert "Relevance" not in list(radar.data[0].theta)
    bar = create_plotly_comparison_bar([fb_4dim], allow_legacy_4_dim=True)
    assert "Relevance" not in [t.name for t in bar.data]


def test_ui_pages_enforce_stage4_consistency_contracts():
    """Verify Dashboard, Mock Interview, STAR Coach, and AI Recruiter source contracts."""
    dashboard = (REPO_ROOT / "app/pages/0_Dashboard.py").read_text(encoding="utf-8")
    assert 'y=["Overall", "Technical", "Problem Solving", "Communication", "Confidence", "Relevance"]' in dashboard
    assert "Confidence: <strong>{q_eval.confidence_score}/10</strong>" in dashboard
    assert "N/A (Legacy 4-dim)" in dashboard
    assert "get_canonical_score_color(interview.overall_score, scale=10, places=1)" in dashboard
    assert "stored_overall_score=interview.overall_score" in dashboard
    assert "stored_status=interview.recommendation_status" in dashboard
    assert "scoring_version=interview.scoring_version" in dashboard
    assert "def get_readiness_color" in dashboard
    assert "if score >= 85:" in dashboard
    assert "elif score >= 70:" in dashboard
    assert "elif score >= 50:" in dashboard
    assert "Weight {tech_weight_pct}%" in dashboard

    mock_page = (REPO_ROOT / "app/pages/1_Mock_Interview.py").read_text(encoding="utf-8")
    assert "def get_score_color" not in mock_page
    assert "get_score_color(int(" not in mock_page
    assert "get_score_color(dim_score, scale=10, places=2)" in mock_page
    assert "stored_overall_score=final_stats[\"avg_score\"]" in mock_page
    assert "stored_status=final_stats[\"status\"]" in mock_page
    assert "scoring_version=SCORING_VERSION_5DIM" in mock_page

    star_page = (REPO_ROOT / "app/pages/6_STAR_Coach.py").read_text(encoding="utf-8")
    assert "elif score >= 5:" not in star_page
    assert "def _get_component_color(score: float) -> str:" in star_page
    assert "return get_score_color(score, scale=10, places=2)" in star_page
    assert "def _get_overall_color(score: float) -> str:" in star_page
    assert "return get_score_color(score, scale=10, places=0)" in star_page
    assert "c = _get_component_color(score)" in star_page
    assert "sc = _get_component_color(s_score)" in star_page
    assert "overall_color = _get_overall_color(overall_score)" in star_page
    assert "get_score_color(story.overall_score, scale=10, places=0)" in star_page

    recruiter_page = (REPO_ROOT / "app/pages/5_AI_Recruiter.py").read_text(encoding="utf-8")
    assert "latest.overall_score if latest.overall_score is not None else 5.0" in recruiter_page
    assert "latest.avg_technical if latest.avg_technical is not None else 5.0" in recruiter_page
    assert "latest.avg_communication if latest.avg_communication is not None else 5.0" in recruiter_page


def test_canonical_color_boundaries_used_by_mock_interview_and_dashboard():
    # Individual dim 7.95 stays GOOD (#6366F1) at 2-dp precision (not truncated or 1-dp rounded)
    assert get_score_color(7.95, scale=10, places=2) == COLOR_GOOD
    # STAR component 7.56 stays GOOD (#6366F1) at places=2, NOT STRONG (#10B981) from places=0
    assert get_score_color(7.56, scale=10, places=2) == COLOR_GOOD
    assert get_score_color(7.56, scale=10, places=2) != COLOR_STRONG
    # Overall STAR score integer 8 stays STRONG (#10B981) at places=0
    assert get_score_color(8, scale=10, places=0) == COLOR_STRONG
    # Overall score 5.0 is HOLD (#F59E0B), never red
    assert get_score_color(5.0, scale=10, places=1) == COLOR_HOLD


def test_legacy_constant_value():
    assert SCORING_VERSION_LEGACY_4DIM == "v1_4dim"
