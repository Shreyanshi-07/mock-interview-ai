"""Tests for structured document context extraction, grounding validation, and category provenance."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from app.services.document_grounding_service import (
    INTERVIEW_MODE_GENERAL_ROLE,
    INTERVIEW_MODE_MIXED,
    INTERVIEW_MODE_PROJECT_GROUNDED,
    QUESTION_CATEGORY_DOCUMENT_GROUNDED,
    QUESTION_CATEGORY_GENERAL_ROLE,
    QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
    QUESTION_CATEGORY_ROLE_EXTENSION,
    build_document_grounded_fallback_items,
    extract_document_context,
    validate_question_grounding,
)
from app.services.llm_service import (
    QUESTION_SOURCE_CURATED_BANK,
    QUESTION_SOURCE_GEMINI,
    generate_interview_questions_with_provenance,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

SOLAR_PRESENTATION_TEXT = """
Slide 1: Adaptive Hybrid Dry-Wet Solar Panel Cleaning System with Performance Monitoring
Objective: Automatically clean dust from solar panels by comparing a test panel against a clean reference panel.

Slide 2: Hardware Components
- ESP32 microcontroller programmed in Embedded C
- INA219 current sensor and voltage sensor for power measurement
- Motor drivers controlling the cleaning carriage DC motor
- MOSFET-controlled water pump for wet cleaning
- Limit switches at both ends of the rail to stop carriage travel

Slide 3: System Architecture and Workflow
1. Read voltage and current from the reference panel and test panel using INA219 sensors over I2C.
2. Compute relative power drop between test panel and reference panel.
3. Trigger the appropriate cleaning mode based on measured threshold drop.

Slide 4: Three Cleaning Modes & Control Logic
- Mode 1 (Dry Mode): Light dust threshold triggers dry brush sweep across the panel.
- Mode 2 (Wet Mode): Heavy dust threshold activates the MOSFET-controlled water pump and wiper.
- Mode 3 (Hybrid Mode): Sequential dry sweep followed by wet cleaning when dry cleaning does not restore power output.

Slide 5: Firmware Implementation Details
- Embedded C control loop on ESP32 reading limit switches for safe carriage reversal.
- PWM control through motor drivers for smooth carriage speed.

Slide 6: Testing, Metrics & Results
- Tested under simulated sand and dust conditions on a prototype rig.
- Measured voltage, current, and power output recovery of 18% after Hybrid Mode compared to uncleaned test panel.

Slide 7: Limitations
- Prototype tested on a single small solar panel indoors.
- Water tank refill is manual and battery power budget is not yet optimized.

Slide 8: Future Scope
- Weather-aware scheduling and automated water-level alerts.
"""


def test_extract_document_context_captures_solar_facts_without_inventing_ai():
    ctx = extract_document_context(SOLAR_PRESENTATION_TEXT)
    assert "Solar Panel Cleaning" in ctx.title
    assert "Objective:" in ctx.objective
    assert ctx.domain == "Embedded Systems / Hardware"
    assert "Embedded C" in ctx.technologies
    assert "I2C" in ctx.technologies
    assert "PWM" in ctx.technologies
    for comp in ("ESP32", "INA219", "MOSFET", "water pump", "reference panel", "test panel"):
        assert any(comp.lower() == c.lower() for c in ctx.components), f"Missing {comp}"
    assert any("limit switch" in c.lower() for c in ctx.components)
    assert any("motor driver" in c.lower() for c in ctx.components)
    assert len(ctx.algorithms_logic) >= 1
    assert len(ctx.testing_metrics_results) >= 1
    assert len(ctx.limitations_future_scope) >= 1

    all_terms = ctx.all_documented_terms()
    assert "tensorflow" not in all_terms
    assert "pytorch" not in all_terms
    assert "kubernetes" not in all_terms
    assert "machine learning" not in all_terms


def test_relevant_solar_questions_are_accepted():
    ctx = extract_document_context(SOLAR_PRESENTATION_TEXT)
    good_questions = [
        "How does the ESP32 use the INA219 readings to decide between the three cleaning modes?",
        "Why did you use limit switches at both ends of the rail to control the cleaning carriage?",
        "How does the MOSFET-controlled water pump interact with the motor drivers during Wet Mode?",
        "Explain how comparing the test panel against the reference panel handles changing sunlight.",
    ]
    for q in good_questions:
        ok, reason = validate_question_grounding(
            q,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            ctx,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        )
        assert ok is True, f"Should accept '{q}', rejected: {reason}"


def test_rejects_unrelated_dsa_and_invented_ai_or_dashboard_claims():
    ctx = extract_document_context(SOLAR_PRESENTATION_TEXT)

    bad_cases = [
        "How would you implement BFS and DFS traversal on your ESP32?",
        "Explain how a hash map handles collisions in O(1) average time.",
        "How did you train your AI model to choose among the three cleaning modes?",
        "What neural network architecture powers your solar panel classification?",
        "How does your monitoring dashboard display real-time ESP32 telemetry?",
        "Why did you deploy this project on Kubernetes?",
    ]
    for q in bad_cases:
        ok, _reason = validate_question_grounding(
            q,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            ctx,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        )
        assert ok is False, f"Should reject ungrounded question: {q}"


def test_hypothetical_extension_rules_for_ai_and_documented_features():
    ctx = extract_document_context(SOLAR_PRESENTATION_TEXT)

    # Explicitly hypothetical AI extension anchored to documented components -> ACCEPTED
    hyp_ai = (
        "Hypothetically, if you were to add an AI model to your ESP32 solar panel "
        "cleaning system, how would you compare it against the reference panel comparison?"
    )
    ok_ext, reason_ext = validate_question_grounding(
        hyp_ai,
        QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_ext is True, reason_ext

    # Same question mislabeled as document_grounded -> REJECTED
    ok_mislabeled, _ = validate_question_grounding(
        hyp_ai,
        QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_mislabeled is False

    # Extension label without hypothetical phrasing -> REJECTED
    ok_not_hyp, _ = validate_question_grounding(
        "How does your ESP32 trigger the water pump during Wet Mode?",
        QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_not_hyp is False

    # Hypothetical extension with NO document anchor -> REJECTED
    ok_unanchored, _ = validate_question_grounding(
        "Hypothetically, if you were to add a GraphQL API, how would you version it?",
        QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_unanchored is False


def test_general_role_questions_only_allowed_in_appropriate_modes():
    ctx = extract_document_context(SOLAR_PRESENTATION_TEXT)
    general_q = "How do you design a distributed rate limiter across multiple regions?"

    ok_proj, _ = validate_question_grounding(
        general_q,
        QUESTION_CATEGORY_GENERAL_ROLE,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_proj is False

    ok_mixed, _ = validate_question_grounding(
        general_q,
        QUESTION_CATEGORY_GENERAL_ROLE,
        ctx,
        interview_mode=INTERVIEW_MODE_MIXED,
    )
    assert ok_mixed is True

    ok_gen, _ = validate_question_grounding(
        general_q,
        QUESTION_CATEGORY_GENERAL_ROLE,
        ctx,
        interview_mode=INTERVIEW_MODE_GENERAL_ROLE,
    )
    assert ok_gen is True


def test_rejects_duplicate_near_duplicate_and_malformed_questions():
    ctx = extract_document_context(SOLAR_PRESENTATION_TEXT)
    first = "How does the ESP32 read the INA219 sensor over I2C to detect dust?"
    ok_dup, _ = validate_question_grounding(
        first,
        QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ctx,
        existing_questions=[first],
    )
    assert ok_dup is False

    near_dup = "How does the ESP32 read the INA219 sensor over I2C to detect dust levels?"
    ok_near, _ = validate_question_grounding(
        near_dup,
        QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ctx,
        existing_questions=[first],
    )
    assert ok_near is False

    for bad in ("", "   ", "Short?", None):
        ok_bad, _ = validate_question_grounding(
            bad,  # type: ignore[arg-type]
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            ctx,
        )
        assert ok_bad is False


def test_llm_filters_hallucinated_gemini_output_and_backfills_only_grounded():
    mixed_gemini = {
        "questions": [
            "Walk through how the three cleaning modes (Dry, Wet, Hybrid) work on your ESP32.",
            "How did you train your AI model to predict dust on the solar panels?",
            "Explain BFS and DFS graph traversals.",
            "How does a hash map work under heavy collisions?",
            "Walk through how the three cleaning modes (Dry, Wet, Hybrid) work on your ESP32.",
        ],
        "rationales": [
            "Explicitly documented three cleaning modes.",
            "Invented AI claim.",
            "Unrelated DSA.",
            "Unrelated DSA.",
            "Duplicate.",
        ],
        "categories": [
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            QUESTION_CATEGORY_GENERAL_ROLE,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ],
    }
    mock_resp = MagicMock()
    mock_resp.text = json.dumps(mixed_gemini)
    with (
        patch("app.services.llm_service.is_live_client_ready", return_value=True),
        patch("app.services.llm_service.client") as mock_client,
    ):
        mock_client.models.generate_content.return_value = mock_resp
        q_list, source = generate_interview_questions_with_provenance(
            role="Software Engineer",
            skills=[],
            difficulty="Intermediate",
            resume_text=SOLAR_PRESENTATION_TEXT,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        )

    assert source == QUESTION_SOURCE_GEMINI
    assert len(q_list.questions) == 5
    assert q_list.categories is not None and len(q_list.categories) == 5
    assert QUESTION_CATEGORY_GENERAL_ROLE not in q_list.categories
    joined = " ".join(q_list.questions).lower()
    assert "bfs" not in joined
    assert "hash map" not in joined
    assert "train your ai model" not in joined
    assert "three cleaning modes" in joined
    # Ensure prompt never pushed "General Computer Science"
    sent_prompt = mock_client.models.generate_content.call_args.kwargs["contents"]
    assert "General Computer Science" not in sent_prompt
    assert "ESP32" in sent_prompt and "INA219" in sent_prompt


def test_offline_project_grounded_fallback_uses_solar_context_not_generic_dsa():
    with patch("app.services.llm_service.is_live_client_ready", return_value=False):
        q_list, source = generate_interview_questions_with_provenance(
            role="Software Engineer",
            skills=[],
            difficulty="Intermediate",
            resume_text=SOLAR_PRESENTATION_TEXT,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        )
    assert source == QUESTION_SOURCE_CURATED_BANK
    assert len(q_list.questions) == 5
    assert all(
        c in (QUESTION_CATEGORY_DOCUMENT_GROUNDED, QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION)
        for c in (q_list.categories or [])
    )
    joined = " ".join(q_list.questions).lower()
    assert "bfs" not in joined
    assert "hash map" not in joined
    assert "url shortener" not in joined
    assert any(term in joined for term in ("esp32", "ina219", "mosfet", "embedded c"))


def test_document_grounded_fallback_does_not_pad_with_irrelevant_items():
    tiny_ctx = extract_document_context("Built a small ESP32 LED blinker.")
    items = build_document_grounded_fallback_items(tiny_ctx, count=5)
    assert 1 <= len(items) < 5
    assert all(cat in (QUESTION_CATEGORY_DOCUMENT_GROUNDED, QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION) for _, _, cat in items)


# ── UI Category Provenance Display ────────────────────────────────────────────

_UI_CAT_SCRIPT = r"""
import json
from streamlit.testing.v1 import AppTest
from app.database.connection import SessionLocal, engine, get_db
from app.repository.interview_repository import InterviewRepository
from app.repository.user_repository import UserRepository
from app.services.auth_service import AuthService

try:
    InterviewRepository.create_tables()
    with get_db() as db:
        user = UserRepository(db).create_user("catui@example.com", AuthService.hash_password("CatUiPass123!"))
        user_id = user.id

    at = AppTest.from_file("app/pages/1_Mock_Interview.py", default_timeout=25)
    at.session_state["logged_in"] = True
    at.session_state["user_id"] = user_id
    at.session_state["user_email"] = "catui@example.com"
    at.session_state["questions"] = [
        "How does ESP32 read INA219?",
        "Hypothetically, if you were to add an AI model to ESP32, how would you evaluate it?",
        "How do you design a REST API?",
        "Hypothetically, wrap your classification model in an HTTP web service.",
    ]
    at.session_state["question_rationales"] = ["R1", "R2", "R3", "R4"]
    at.session_state["question_categories"] = [
        "document_grounded",
        "hypothetical_extension",
        "general_role_based",
        "role_based_extension",
    ]
    at.session_state["question_source"] = "gemini"
    at.session_state["target_role"] = "Software Engineer"
    at.session_state["target_difficulty"] = "Intermediate"

    captions = {}
    for idx in (0, 1, 2, 3):
        at.session_state["current_question_idx"] = idx
        at.run()
        captions[str(idx)] = [c.value for c in at.caption]

    print("CATUI:" + json.dumps({
        "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
        "captions": captions,
    }))
finally:
    SessionLocal.remove()
    engine.dispose()
"""


def test_ui_displays_distinct_category_labels(tmp_path: Path):
    db_file = tmp_path / "catui.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["USE_MOCK_DATA"] = "true"
    env["GEMINI_API_KEY"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", _UI_CAT_SCRIPT],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("CATUI:"))
    res = json.loads(line.removeprefix("CATUI:"))

    assert res["exceptions"] == []
    assert any("Category: Document-Grounded" in c for c in res["captions"]["0"])
    assert any("Category: Hypothetical Extension" in c for c in res["captions"]["1"])
    assert not any("Category: Document-Grounded" in c for c in res["captions"]["1"])
    assert any("Category: General Role-Based" in c for c in res["captions"]["2"])
    assert any("Category: Role-Based Hypothetical (Document + Role)" in c for c in res["captions"]["3"])


# ── Live Air-Water Harvester PDF Regression Tests ────────────────────────────

AIR_WATER_SOLAR_DOC = """
Self-cleaning solution for solar panels.
Dust accumulation significantly reduces the performance of photovoltaic panels.
Dry cleaning methods like brushing can scratch the glass surface and degrade solar panel efficiency.
The proposed air-water harvester system operates in three modes depending on the amount of dust on the solar panel surface.
Maximum power consumption and water production capacity per day are specified for the air-water harvester.
Multiple solar panels are monitored alongside the primary solar panel.
"""


def test_live_five_questions_accept_valid_four_and_reject_solar_panel_tautology():
    ctx = extract_document_context(AIR_WATER_SOLAR_DOC)

    # Components must NOT contain duplicate singular + plural entries
    assert ctx.components == ["solar panel"]

    # Questions 1-3: valid document-grounded
    q1 = (
        "According to the document, what factor affects the performance of photovoltaic "
        "panels, and why are dry cleaning methods like brushing problematic?"
    )
    q2 = (
        "How many different modes is the air-water harvester designed to operate in "
        "depending on the amount of dust on the solar panel surface?"
    )
    q3 = (
        "What is the maximum power consumption and water production capacity per day "
        "stated for the proposed air-water harvester system?"
    )
    for q in (q1, q2, q3):
        ok, reason = validate_question_grounding(
            q,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            ctx,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        )
        assert ok is True, f"Valid grounded question rejected: {q!r} ({reason})"

    # Question 4: valid hypothetical extension
    q4 = (
        "Hypothetically, if you were to redesign the air-water harvester to operate in "
        "more than three modes based on dust levels, how would you approach updating "
        "the system logic?"
    )
    ok_q4, reason_q4 = validate_question_grounding(
        q4,
        QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_q4 is True, f"Valid hypothetical extension rejected: {reason_q4}"

    # Question 5: malformed singular/plural tautology -> MUST BE REJECTED
    q5 = (
        "How do solar panel and solar panels interact in your described system, and "
        "what interface or safety constraints govern that connection?"
    )
    ok_q5, reason_q5 = validate_question_grounding(
        q5,
        QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_q5 is False
    assert "tautological" in reason_q5.lower()


def test_component_deduplication_and_malformed_question_rejection():
    dup_doc = (
        "System uses a solar panel and solar panels, a limit switch and limit switches, "
        "plus a motor driver and motor drivers with an ESP32."
    )
    ctx = extract_document_context(dup_doc)
    assert ctx.components.count("solar panel") == 1
    assert "solar panels" not in ctx.components
    assert "limit switches" not in ctx.components
    assert "motor drivers" not in ctx.components

    # Fallback items must never emit singular/plural self-interaction questions
    fallback_items = build_document_grounded_fallback_items(ctx, count=5)
    for q_text, _, _ in fallback_items:
        assert "solar panel and solar panels" not in q_text.lower()
        assert "limit switch and limit switches" not in q_text.lower()
        assert "motor driver and motor drivers" not in q_text.lower()

    malformed = [
        "Explain the role of motor driver and motor drivers in your documented design?",
        "Compare the limit switch and limit switches in your system?",
        "How does the ESP32 and {component} communicate safely?",
        "How does the ESP32 handle the the sensor readings?",
        "How does the ESP32 read INA219 data and?",
        "How does the ESP32 read INA219 data...",
        "How does the ESP32 read (unclosed parenthesis?",
        "How does the ESP32 read INA219, and , ?",
    ]
    for q in malformed:
        ok, _ = validate_question_grounding(
            q,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            ctx,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        )
        assert ok is False, f"Malformed question should be rejected: {q!r}"


def test_valid_factual_conceptual_comparative_and_hypothetical_questions_preserved():
    ctx = extract_document_context(SOLAR_PRESENTATION_TEXT)
    valid_cases = [
        (
            "What voltage/current sensor is used to monitor the reference panel and test panel?",
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ),
        (
            "Compare the test panel and reference panel approach against a fixed timer schedule.",
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ),
        (
            "Why does Dry Mode run before Wet Mode in Hybrid Mode according to the control logic?",
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ),
        (
            "How does the ESP32 rely on limit switches to prevent over-travel over I2C?",
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ),
        (
            "Hypothetically, if you were to upgrade the ESP32 prototype for outdoor rain "
            "resistance, what electrical protections would you add to the MOSFET pump stage?",
            QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ),
    ]
    for q, cat in valid_cases:
        ok, reason = validate_question_grounding(
            q,
            cat,
            ctx,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        )
        assert ok is True, f"Valid question rejected: {q!r} ({reason})"


def test_gemini_returns_fewer_than_five_valid_and_does_not_pad_with_tautology_or_generic():
    live_gemini = {
        "questions": [
            (
                "According to the document, what factor affects the performance of photovoltaic "
                "panels, and why are dry cleaning methods like brushing problematic?"
            ),
            (
                "How many different modes is the air-water harvester designed to operate in "
                "depending on the amount of dust on the solar panel surface?"
            ),
            (
                "What is the maximum power consumption and water production capacity per day "
                "stated for the proposed air-water harvester system?"
            ),
            (
                "Hypothetically, if you were to redesign the air-water harvester to operate in "
                "more than three modes based on dust levels, how would you approach updating "
                "the system logic?"
            ),
            (
                "How do solar panel and solar panels interact in your described system, and "
                "what interface or safety constraints govern that connection?"
            ),
        ],
        "rationales": ["R1", "R2", "R3", "R4", "R5"],
        "categories": [
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ],
    }
    mock_resp = MagicMock()
    mock_resp.text = json.dumps(live_gemini)
    with (
        patch("app.services.llm_service.is_live_client_ready", return_value=True),
        patch("app.services.llm_service.client") as mock_client,
    ):
        mock_client.models.generate_content.return_value = mock_resp
        q_list, source = generate_interview_questions_with_provenance(
            role="Software Engineer",
            skills=[],
            difficulty="Intermediate",
            resume_text=AIR_WATER_SOLAR_DOC,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        )

    assert source == QUESTION_SOURCE_GEMINI
    joined = " ".join(q_list.questions).lower()
    assert "solar panel and solar panels" not in joined
    assert "bfs" not in joined
    assert "hash map" not in joined
    assert "url shortener" not in joined
    assert QUESTION_CATEGORY_GENERAL_ROLE not in (q_list.categories or [])
    # All returned items must remain strictly grounded (never padded with unrelated bank items)
    assert len(q_list.questions) <= 5
    assert q_list.questions[0].startswith("According to the document")
    assert q_list.categories[3] == QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION


# ── Skin Cancer PDF Source-Separation Regression Tests ───────────────────────

SKIN_CANCER_DOC = """
Skin Cancer Detection Using Deep Learning
Objective: Classify dermoscopy skin lesion images into benign and malignant classes using a CNN classification model.
Dataset: HAM10000 dermoscopy images split into train, validation, and test sets.
Training: PyTorch implementation with image augmentation and cross-entropy loss.
Results: Achieved 91% validation accuracy, 0.89 recall on malignant lesions, and confusion matrix evaluation.
Limitations: Dataset class imbalance across rare lesion categories and lighting variation across clinics.
"""


def test_http_wrapper_rejected_in_project_grounded_and_labeled_role_extension_in_mixed():
    ctx = extract_document_context(SKIN_CANCER_DOC)
    assert "HTTP" not in ctx.technologies

    http_q = (
        "Hypothetically, if you were to design a web service wrapper around your "
        "classification model, how would you handle incoming requests using HTTP?"
    )
    role_rationale = "HTTP comes from the role profile, not necessarily the uploaded document."

    # Rejected in strict project_grounded mode (even as hypothetical_extension or role_based_extension)
    ok_hyp, reason_hyp = validate_question_grounding(
        http_q,
        QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        rationale=role_rationale,
    )
    assert ok_hyp is False
    assert "role_based_extension" in reason_hyp

    ok_role_ext_proj, _ = validate_question_grounding(
        http_q,
        QUESTION_CATEGORY_ROLE_EXTENSION,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        rationale=role_rationale,
    )
    assert ok_role_ext_proj is False

    # Accepted explicitly as role_based_extension in mixed mode
    ok_role_ext_mixed, reason_mixed = validate_question_grounding(
        http_q,
        QUESTION_CATEGORY_ROLE_EXTENSION,
        ctx,
        interview_mode=INTERVIEW_MODE_MIXED,
        rationale=role_rationale,
    )
    assert ok_role_ext_mixed is True, reason_mixed

    # Via llm_service in mixed mode, mislabeled hypothetical_extension is reclassified to role_based_extension
    doc_hyp_q = (
        "Hypothetically, if you were to extend your classification model to support "
        "additional lesion classes, how would class imbalance affect recall?"
    )
    mock_resp = MagicMock()
    mock_resp.text = json.dumps({
        "questions": [
            "How did you handle class imbalance across the HAM10000 skin lesion images?",
            doc_hyp_q,
            http_q,
        ],
        "rationales": [
            "Explicitly documented limitation in the uploaded PDF.",
            "Document-only extension of the documented classification model.",
            role_rationale,
        ],
        "categories": [
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
            QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,  # intentionally mislabeled
        ],
    })
    with (
        patch("app.services.llm_service.is_live_client_ready", return_value=True),
        patch("app.services.llm_service.client") as mock_client,
    ):
        mock_client.models.generate_content.return_value = mock_resp
        q_list, source = generate_interview_questions_with_provenance(
            role="Backend Developer",
            skills=["FastAPI", "HTTP"],
            difficulty="Intermediate",
            resume_text=SKIN_CANCER_DOC,
            interview_mode=INTERVIEW_MODE_MIXED,
        )

    assert source == QUESTION_SOURCE_GEMINI
    assert q_list.categories[0] == QUESTION_CATEGORY_DOCUMENT_GROUNDED
    assert q_list.categories[1] == QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION
    assert q_list.categories[2] == QUESTION_CATEGORY_ROLE_EXTENSION


def test_document_only_hypothetical_lesion_classes_accepted_and_prompt_blocks_role_leak():
    ctx = extract_document_context(SKIN_CANCER_DOC)
    doc_hyp_q = (
        "Hypothetically, if you were to extend your classification model to additional "
        "lesion classes beyond benign and malignant, how would you evaluate recall?"
    )
    ok, reason = validate_question_grounding(
        doc_hyp_q,
        QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        rationale="Builds directly on the documented classification model and recall metric.",
        role_skills=["FastAPI", "Kubernetes", "HTTP"],
    )
    assert ok is True, reason

    # Rationale leakage alone is rejected in project_grounded mode
    ok_leak, _ = validate_question_grounding(
        doc_hyp_q,
        QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        rationale="Evaluates backend skills from the role profile, not the document.",
    )
    assert ok_leak is False

    # Verify prompt in project_grounded mode does not leak role skills or authorize role rationales
    mock_resp = MagicMock()
    mock_resp.text = json.dumps({
        "questions": [doc_hyp_q],
        "rationales": ["Builds directly on the documented classification model and recall metric."],
        "categories": [QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION],
    })
    with (
        patch("app.services.llm_service.is_live_client_ready", return_value=True),
        patch("app.services.llm_service.client") as mock_client,
    ):
        mock_client.models.generate_content.return_value = mock_resp
        generate_interview_questions_with_provenance(
            role="Backend Developer",
            skills=["Kubernetes", "GraphQL"],
            difficulty="Intermediate",
            resume_text=SKIN_CANCER_DOC,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        )
    sent_prompt = mock_client.models.generate_content.call_args.kwargs["contents"]
    assert "or role criterion" not in sent_prompt
    assert "grounded EXCLUSIVELY in explicit content from the uploaded document" in sent_prompt
    assert "Explicitly Detected Skills / Components: PyTorch" in sent_prompt
    assert "GraphQL" not in sent_prompt


def test_http_questions_remain_valid_when_http_is_documented():
    http_doc = """
    Patient Triage REST Service
    Objective: Expose a classification model over HTTP endpoints built with FastAPI.
    Implementation: Clients send JSON payloads over HTTP POST and receive prediction confidence.
    Testing: Verified p95 latency and status code handling across HTTP requests.
    """
    ctx = extract_document_context(http_doc)
    assert "HTTP" in ctx.technologies

    q_doc = "How does your classification model handle malformed JSON payloads received over HTTP POST?"
    ok_doc, reason_doc = validate_question_grounding(
        q_doc,
        QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_doc is True, reason_doc

    q_hyp = (
        "Hypothetically, if you were to extend your HTTP service to support batch "
        "classification requests, how would you bound payload sizes?"
    )
    ok_hyp, reason_hyp = validate_question_grounding(
        q_hyp,
        QUESTION_CATEGORY_HYPOTHETICAL_EXTENSION,
        ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_hyp is True, reason_hyp


# ── Learning Models Bare-Heading / Substring Regression Tests ────────────────

SKIN_CANCER_HEADING_DOC = """
Skin Cancer Detection
Learning Models
Objective: Classify dermoscopy skin lesion images into benign and malignant classes using a CNN classification model.
Dataset: HAM10000 dermoscopy images split into train, validation, and test sets.
Training: PyTorch implementation with image augmentation and cross-entropy loss.
Results: Achieved 91% validation accuracy, 0.89 recall on malignant lesions, and confusion matrix evaluation.
"""


def test_learning_models_heading_not_extracted_as_algorithms_logic():
    ctx = extract_document_context(SKIN_CANCER_HEADING_DOC)
    assert ctx.algorithms_logic == []

    # Even headings containing actual logic keywords are not substantive process evidence
    heading_only_doc = "Decision Logic\nControl Modes:\nThree Cleaning Modes & Control Logic\n"
    heading_ctx = extract_document_context(heading_only_doc)
    assert heading_ctx.algorithms_logic == []

    # Fallback must never emit decision-logic prompts for bare headings
    fallback_items = build_document_grounded_fallback_items(ctx, count=5)
    for q_text, _, _ in fallback_items:
        assert "learning models" not in q_text.lower()
        assert "decision logic" not in q_text.lower()

    # Even with a manually populated bare heading, fallback skips it
    ctx.algorithms_logic = ["Learning Models"]
    forced_fallback = build_document_grounded_fallback_items(ctx, count=5)
    for q_text, _, _ in forced_fallback:
        assert "learning models" not in q_text.lower()


def test_decision_logic_question_on_bare_heading_rejected_even_in_mixed_backfill():
    ctx = extract_document_context(SKIN_CANCER_HEADING_DOC)

    for quote_char in ('"', "'"):
        bad_q = (
            f"Your document describes: {quote_char}Learning Models{quote_char}. "
            "Walk through the decision logic and edge cases for this behavior."
        )
        ok, reason = validate_question_grounding(
            bad_q,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            ctx,
            interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
        )
        assert ok is False
        assert "heading" in reason.lower() or "process" in reason.lower()

    # Also rejected when the document HAS another real process statement elsewhere
    solar_with_heading = extract_document_context("Learning Models\n" + SOLAR_PRESENTATION_TEXT)
    ok_mixed_doc, _ = validate_question_grounding(
        'Your document describes: "Learning Models". '
        "Walk through the decision logic and edge cases for this behavior.",
        QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        solar_with_heading,
        interview_mode=INTERVIEW_MODE_MIXED,
    )
    assert ok_mixed_doc is False

    # Generic decision-logic question without any process evidence in doc -> rejected
    ok_unbacked, _ = validate_question_grounding(
        "Walk through the decision logic and edge cases for the Learning Models.",
        QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ctx,
        interview_mode=INTERVIEW_MODE_MIXED,
    )
    assert ok_unbacked is False

    # Mixed-mode backfill when Gemini returns 4 valid + 1 rejected never emits "Learning Models" Q5
    mock_resp = MagicMock()
    mock_resp.text = json.dumps({
        "questions": [
            "How did you split the HAM10000 dermoscopy dataset for training and evaluation?",
            "Why did you use cross-entropy loss with image augmentation in PyTorch?",
            "How do you interpret the 0.89 recall on malignant lesions in this dataset?",
            "How do you design a resilient REST API rate limiter?",
            "Explain BFS and DFS graph traversals.",  # rejected -> triggers backfill
        ],
        "rationales": [
            "From uploaded document dataset section.",
            "From uploaded document training section.",
            "From uploaded document results section.",
            "Standalone Backend Developer role question.",
            "Unrelated DSA.",
        ],
        "categories": [
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
            QUESTION_CATEGORY_GENERAL_ROLE,
            QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        ],
    })
    with (
        patch("app.services.llm_service.is_live_client_ready", return_value=True),
        patch("app.services.llm_service.client") as mock_client,
    ):
        mock_client.models.generate_content.return_value = mock_resp
        q_list, source = generate_interview_questions_with_provenance(
            role="Backend Developer",
            skills=["Python", "FastAPI"],
            difficulty="Intermediate",
            resume_text=SKIN_CANCER_HEADING_DOC,
            interview_mode=INTERVIEW_MODE_MIXED,
        )

    assert source == QUESTION_SOURCE_GEMINI
    assert all("learning models" not in q.lower() for q in q_list.questions)


def test_legitimate_decision_logic_questions_remain_accepted():
    # 1. Substantive quoted rule from SOLAR_PRESENTATION_TEXT
    solar_ctx = extract_document_context(SOLAR_PRESENTATION_TEXT)
    assert any("Mode 1" in line for line in solar_ctx.algorithms_logic)
    assert not any(
        line.strip().lower().endswith("three cleaning modes & control logic")
        for line in solar_ctx.algorithms_logic
    )
    ok_solar, reason_solar = validate_question_grounding(
        'Your document describes: "Mode 1 (Dry Mode): Light dust threshold triggers '
        'dry brush sweep across the panel.". Walk through the decision logic and edge '
        "cases for this behavior.",
        QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        solar_ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_solar is True, reason_solar

    # 2. Concise threshold rule without the word "mode" or "algorithm"
    rule_doc = (
        "Triage Classifier\n"
        "Predictions with probability >= 0.5 are flagged as malignant lesions.\n"
    )
    rule_ctx = extract_document_context(rule_doc)
    ok_rule, reason_rule = validate_question_grounding(
        "Walk through the decision logic for flagging malignant lesions at the 0.5 probability cutoff.",
        QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        rule_ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_rule is True, reason_rule

    # 3. Normal non-decision-logic question quoting a dataset name remains accepted
    skin_ctx = extract_document_context(SKIN_CANCER_HEADING_DOC)
    ok_ds, reason_ds = validate_question_grounding(
        'Your document mentions "HAM10000". Why is that dermoscopy dataset suitable here?',
        QUESTION_CATEGORY_DOCUMENT_GROUNDED,
        skin_ctx,
        interview_mode=INTERVIEW_MODE_PROJECT_GROUNDED,
    )
    assert ok_ds is True, reason_ds
