"""End-to-end AppTest & integration tests for Q2 Stage 4 (Mock Interview & Dashboard)."""

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_STAGE4_SCRIPT = r"""
import io
import json
import sys
import time
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.database.connection import SessionLocal, engine, get_db
from app.repository.interview_repository import InterviewRepository
from app.repository.user_repository import UserRepository
from app.services.auth_service import AuthService
from app.services.schemas import QuestionList

mode = sys.argv[1]


def _seed_users():
    InterviewRepository.create_tables()
    with get_db() as db:
        repo = UserRepository(db)
        alice = repo.create_user("alice_s4@example.com", AuthService.hash_password("Stage4Pass123!"))
        bob = repo.create_user("bob_s4@example.com", AuthService.hash_password("Stage4Pass123!"))
        return alice.id, bob.id


try:
    alice_id, bob_id = _seed_users()

    if mode == "setup_and_adaptive":
        # Seed 3 genuine Gemini fundamentals evals (avg 9.0 -> Advanced) and
        # 2 genuine security evals (< 3 -> retain Intermediate) for Alice,
        # plus 1 legacy NULL-source row and 3 low fundamentals evals for Bob.
        with get_db() as db:
            irepo = InterviewRepository(db)
            irepo.save_interview(
                session_id="s4-alice-hist-1",
                user_id=alice_id,
                role="Backend Developer",
                difficulty="Intermediate",
                resume_filename="alice.pdf",
                overall_score=9.0,
                recommendation_status="STRONG HIRE",
                questions_data=[
                    {
                        "question": "Old Alice Q1?",
                        "answer": "A1",
                        "technical_score": 9.0, "communication_score": 9.0,
                        "problem_solving": 9.0, "confidence": 9.0, "relevance_score": 9.0,
                        "summary": "Great",
                        "question_source": "curated_bank",
                        "question_id": "be-fund-int-01",
                        "competency": "fundamentals",
                        "difficulty": "Intermediate",
                        "evaluation_source": "gemini",
                        "evaluation_status": "completed",
                    },
                    {
                        "question": "Old Alice Q2?",
                        "answer": "A2",
                        "technical_score": 9.0, "communication_score": 9.0,
                        "problem_solving": 9.0, "confidence": 9.0, "relevance_score": 9.0,
                        "summary": "Great",
                        "question_source": "gemini",
                        "competency": "fundamentals",
                        "difficulty": "Intermediate",
                        "evaluation_source": "gemini",
                        "evaluation_status": "completed",
                    },
                    {
                        "question": "Old Alice Q3?",
                        "answer": "A3",
                        "technical_score": 9.0, "communication_score": 9.0,
                        "problem_solving": 9.0, "confidence": 9.0, "relevance_score": 9.0,
                        "summary": "Great",
                        "question_source": "gemini",
                        "competency": "fundamentals",
                        "difficulty": "Intermediate",
                        "evaluation_source": "gemini",
                        "evaluation_status": "completed",
                    },
                    {
                        "question": "Old Alice Sec1?",
                        "answer": "A",
                        "technical_score": 2.0, "communication_score": 2.0,
                        "problem_solving": 2.0, "confidence": 2.0, "relevance_score": 2.0,
                        "summary": "Weak",
                        "competency": "security",
                        "evaluation_source": "gemini",
                        "evaluation_status": "completed",
                    },
                    {
                        "question": "Old Alice Sec2?",
                        "answer": "A",
                        "technical_score": 2.0, "communication_score": 2.0,
                        "problem_solving": 2.0, "confidence": 2.0, "relevance_score": 2.0,
                        "summary": "Weak",
                        "competency": "security",
                        "evaluation_source": "gemini",
                        "evaluation_status": "completed",
                    },
                    # Legacy NULL-source row must NOT count as 3rd security eval
                    {
                        "question": "Legacy Sec3?",
                        "answer": "A",
                        "technical_score": 1.0, "communication_score": 1.0,
                        "problem_solving": 1.0, "confidence": 1.0, "relevance_score": 1.0,
                        "summary": "Legacy",
                        "competency": "security",
                    },
                ],
            )
            irepo.save_interview(
                session_id="s4-bob-hist-1",
                user_id=bob_id,
                role="Backend Developer",
                difficulty="Intermediate",
                resume_filename="bob.pdf",
                overall_score=1.0,
                recommendation_status="NO HIRE",
                questions_data=[
                    {
                        "question": f"Bob Q{i}?",
                        "answer": "A",
                        "technical_score": 1.0, "communication_score": 1.0,
                        "problem_solving": 1.0, "confidence": 1.0, "relevance_score": 1.0,
                        "summary": "Low",
                        "question_id": f"bob-id-{i}",
                        "competency": "fundamentals",
                        "evaluation_source": "gemini",
                        "evaluation_status": "completed",
                    }
                    for i in range(3)
                ],
            )

        at = AppTest.from_file("app/pages/1_Mock_Interview.py", default_timeout=25)
        at.session_state["logged_in"] = True
        at.session_state["user_id"] = alice_id
        at.session_state["user_email"] = "alice_s4@example.com"
        at.run()

        # Verify Question Count selector defaults to 10 with [5, 10, 15]
        count_box = next(sb for sb in at.selectbox if "Question Count" in sb.label)
        setup_options = list(count_box.options)
        setup_default = count_box.value

        # Select Backend Developer + Intermediate + count 10 + General mode
        role_box = next(sb for sb in at.selectbox if "Target Interview Role" in sb.label)
        diff_box = next(sb for sb in at.selectbox if "Difficulty" in sb.label)
        role_box.set_value("Backend Developer")
        diff_box.set_value("Intermediate")
        count_box.set_value(10)

        captured = {}

        def _fake_generate(**kwargs):
            captured["question_count"] = kwargs["question_count"]
            captured["slot_plan"] = [
                (s.competency, s.difficulty) for s in kwargs["slot_plan"]
            ]
            captured["exclude_questions"] = kwargs["exclude_questions"]
            captured["exclude_question_ids"] = kwargs["exclude_question_ids"]
            # Return partial result (3 of 10) across mixed sources to verify honest display
            return (
                QuestionList(
                    questions=["Gen Q1?", "Doc Fallback Q2?", "Bank Q3?"],
                    rationales=["R1", "R2", "R3"],
                    categories=["document_grounded", "document_grounded", "general_role_based"],
                    sources=["gemini", "document_grounded_fallback", "curated_bank"],
                    competencies=["fundamentals", "system_design", "security"],
                    difficulties=["Advanced", "Intermediate", "Intermediate"],
                    question_ids=[None, None, "be-sec-int-01"],
                ),
                "gemini",
            )

        with (
            patch(
                "app.services.resume_service.extract_text_from_pdf",
                return_value="Senior Backend Developer building FastAPI and Redis payment microservices with PostgreSQL.",
            ),
            patch(
                "app.services.llm_service.generate_interview_questions_with_provenance",
                side_effect=_fake_generate,
            ),
        ):
            # Trigger setup with uploaded file via mocked uploader widget
            fake_pdf = io.BytesIO(b"%PDF-1.4 fake content")
            fake_pdf.name = "alice.pdf"
            with patch("streamlit.file_uploader", return_value=fake_pdf):
                at.run()
                gen_btn = next(b for b in at.button if "Generate Resume-Grounded" in b.label)
                gen_btn.click().run()

        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "setup_options": setup_options,
            "setup_default": setup_default,
            "captured": captured,
            "session_len": len(at.session_state["questions"]),
            "requested_count": at.session_state["requested_question_count"],
            "sources": at.session_state["question_sources"],
            "competencies": at.session_state["question_competencies"],
            "difficulties": at.session_state["question_difficulties"],
            "question_ids": at.session_state["question_ids"],
            "session_source": at.session_state["question_source"],
            "infos": [i.value for i in at.info],
            "captions": [c.value for c in at.caption],
        }

    elif mode == "stepper_15_and_answers":
        at = AppTest.from_file("app/pages/1_Mock_Interview.py", default_timeout=25)
        at.session_state["logged_in"] = True
        at.session_state["user_id"] = alice_id
        at.session_state["user_email"] = "alice_s4@example.com"
        at.session_state["questions"] = [f"Question {i + 1}?" for i in range(15)]
        at.session_state["question_rationales"] = [f"Rationale {i + 1}" for i in range(15)]
        at.session_state["question_categories"] = ["general_role_based"] * 15
        at.session_state["question_sources"] = (
            ["gemini"] * 5 + ["document_grounded_fallback"] * 5 + ["curated_bank"] * 5
        )
        at.session_state["question_competencies"] = ["fundamentals"] * 15
        at.session_state["question_difficulties"] = ["Advanced"] * 15
        at.session_state["question_ids"] = [None] * 10 + [f"id-{i}" for i in range(5)]
        at.session_state["question_source"] = "mixed"
        at.session_state["requested_question_count"] = 15
        at.session_state["target_role"] = "Backend Developer"
        at.session_state["target_difficulty"] = "Intermediate"
        at.session_state["timer_minutes"] = 10
        at.session_state["start_time"] = time.time()
        at.session_state["current_question_idx"] = 0
        at.run()

        caption_q1 = [c.value for c in at.caption]
        at.text_area[0].set_value("My preserved Q1 answer.").run()
        next(b for b in at.button if b.label.strip() == "Q15").click().run()
        caption_q15 = [c.value for c in at.caption]
        at.text_area[0].set_value("My preserved Q15 answer.").run()
        next(b for b in at.button if b.label.strip() == "Q6").click().run()
        caption_q6 = [c.value for c in at.caption]
        next(b for b in at.button if b.label.strip() == "Q1").click().run()

        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "pill_labels": [b.label.strip() for b in at.button if b.label.strip().startswith("Q") and b.label.strip()[1:].isdigit()],
            "q1_answer": at.session_state["answer_0"],
            "q15_answer": at.session_state["saved_answers"][14],
            "caption_q1": caption_q1,
            "caption_q6": caption_q6,
            "caption_q15": caption_q15,
            "has_timer": any("timer-display" in m.value for m in at.markdown),
        }

    elif mode == "missing_optional_metadata":
        at = AppTest.from_file("app/pages/1_Mock_Interview.py", default_timeout=25)
        at.session_state["logged_in"] = True
        at.session_state["user_id"] = alice_id
        at.session_state["user_email"] = "alice_s4@example.com"
        at.session_state["questions"] = ["Legacy Q1?", "Legacy Q2?"]
        at.session_state["question_rationales"] = ["R1", "R2"]
        at.session_state["target_role"] = "Backend Developer"
        at.session_state["target_difficulty"] = "Intermediate"
        at.session_state["current_question_idx"] = 0
        at.run()
        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "headers": [m.value for m in at.markdown if "Question 1 of 2" in m.value],
        }

    elif mode == "archive_and_dashboard":
        def _genuine_fb(score: float):
            return {
                "evaluation_source": "gemini",
                "evaluation_status": "completed",
                "technical_score": score,
                "communication_score": score,
                "problem_solving": score,
                "confidence": score,
                "relevance_score": score,
                "summary": "Good answer.",
                "strengths": ["Clear"],
                "weaknesses": ["Minor gap"],
                "improvements": ["Add metrics"],
                "interviewer_verdict": "Solid.",
                "what_was_missing": ["Edge cases"],
                "better_strategy": "Use examples.",
                "follow_up_question": "What about scale?",
            }

        at = AppTest.from_file("app/pages/1_Mock_Interview.py", default_timeout=25)
        at.session_state["logged_in"] = True
        at.session_state["user_id"] = alice_id
        at.session_state["user_email"] = "alice_s4@example.com"
        at.session_state["questions"] = ["Q1 Gemini?", "Q2 Bank?"]
        at.session_state["question_rationales"] = ["R1", "R2"]
        at.session_state["question_categories"] = ["document_grounded", "general_role_based"]
        at.session_state["question_sources"] = ["gemini", "curated_bank"]
        at.session_state["question_competencies"] = ["system_design", "security"]
        at.session_state["question_difficulties"] = ["Advanced", "Intermediate"]
        at.session_state["question_ids"] = [None, "be-sec-int-01"]
        at.session_state["question_source"] = "mixed"
        at.session_state["requested_question_count"] = 10
        at.session_state["target_role"] = "Backend Developer"
        at.session_state["target_difficulty"] = "Intermediate"
        at.session_state["answer_0"] = "Ans 1"
        at.session_state["answer_1"] = "Ans 2"
        at.session_state["feedback_0"] = _genuine_fb(8.0)
        at.session_state["feedback_1"] = _genuine_fb(7.0)
        at.session_state["view_summary"] = True
        at.run()
        # Re-run summary to prove idempotency
        at.run()

        # Also seed one legacy NULL-metadata interview for Alice
        with get_db() as db:
            irepo = InterviewRepository(db)
            irepo.save_interview(
                session_id="s4-legacy-row",
                user_id=alice_id,
                role="Software Engineer",
                difficulty="Beginner",
                resume_filename=None,
                overall_score=6.0,
                recommendation_status="HIRE",
                questions_data=[
                    {
                        "question": "Legacy Null Meta Q?",
                        "answer": "Old ans",
                        "technical_score": 6.0, "communication_score": 6.0,
                        "problem_solving": 6.0, "confidence": 6.0, "relevance_score": 6.0,
                        "summary": "Legacy summary",
                    }
                ],
            )
            all_rows = irepo.get_all_interviews(alice_id)
            new_row = next(r for r in all_rows if r.role == "Backend Developer")
            saved_info = {
                "count_rows": len(all_rows),
                "question_count": new_row.question_count,
                "requested_question_count": new_row.requested_question_count,
                "q_meta": sorted(
                    [
                        (
                            q.question_index,
                            q.question_source,
                            q.question_category,
                            q.question_id,
                            q.competency,
                            q.difficulty,
                            q.evaluation_source,
                            q.evaluation_status,
                        )
                        for q in new_row.questions
                    ]
                ),
            }

        dash = AppTest.from_file("app/pages/0_Dashboard.py", default_timeout=25)
        dash.session_state["logged_in"] = True
        dash.session_state["user_id"] = alice_id
        dash.session_state["user_email"] = "alice_s4@example.com"
        dash.run()

        dash_html = "\n".join(m.value for m in dash.markdown)
        dash_captions = [c.value for c in dash.caption]

        payload = {
            "mock_exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "dash_exceptions": [f"{e.type}: {e.message}" for e in dash.exception],
            "summary_html": "\n".join(m.value for m in at.markdown),
            "saved_info": saved_info,
            "dash_html": dash_html,
            "dash_captions": dash_captions,
        }
    elif mode == "answer_snapshot_and_retry":
        def _genuine_fb(score: float):
            return {
                "evaluation_source": "gemini",
                "evaluation_status": "completed",
                "technical_score": score,
                "communication_score": score,
                "problem_solving": score,
                "confidence": score,
                "relevance_score": score,
                "summary": f"Score {score}",
                "strengths": ["Clear"],
                "weaknesses": ["Minor gap"],
                "improvements": ["Add metrics"],
                "interviewer_verdict": "Solid.",
                "what_was_missing": ["Edge cases"],
                "better_strategy": "Use examples.",
                "follow_up_question": "What about scale?",
            }

        at = AppTest.from_file("app/pages/1_Mock_Interview.py", default_timeout=25)
        at.session_state["logged_in"] = True
        at.session_state["user_id"] = alice_id
        at.session_state["user_email"] = "alice_s4@example.com"
        at.session_state["questions"] = ["Snapshot Q1?", "Snapshot Q2?"]
        at.session_state["question_rationales"] = ["R1", "R2"]
        at.session_state["question_categories"] = ["general_role_based", "general_role_based"]
        at.session_state["question_sources"] = ["curated_bank", "curated_bank"]
        at.session_state["question_competencies"] = ["fundamentals", "security"]
        at.session_state["question_difficulties"] = ["Intermediate", "Intermediate"]
        at.session_state["question_ids"] = ["id-1", "id-2"]
        at.session_state["requested_question_count"] = 2
        at.session_state["target_role"] = "Backend Developer"
        at.session_state["target_difficulty"] = "Intermediate"
        at.session_state["current_question_idx"] = 0
        at.run()

        # 1. Evaluate Q1 with Answer A (score 8.0) and Q2 with Answer Q2 (unavailable first, then retry after edit)
        at.text_area[0].set_value("Answer A").run()
        with patch("app.services.feedback_service.evaluate_answer", return_value=_genuine_fb(8.0)):
            next(b for b in at.button if "Evaluate Response Q1" in b.label).click().run()

        next(b for b in at.button if b.label.strip() == "Q2").click().run()
        at.text_area[0].set_value("Q2 draft 1").run()
        unavailable_fb = {
            "evaluation_source": "unavailable",
            "evaluation_status": "unavailable",
            "error_code": "api_error",
            "error_message": "Temporary outage",
            "technical_score": None,
            "communication_score": None,
            "problem_solving": None,
            "confidence": None,
            "relevance_score": None,
        }
        with patch("app.services.feedback_service.evaluate_answer", return_value=unavailable_fb):
            next(b for b in at.button if "Evaluate Response Q2" in b.label).click().run()

        # Edit Q2 and re-evaluate via primary button (since editing makes unavailable eval stale)
        at.text_area[0].set_value("Q2 final answer").run()
        with patch("app.services.feedback_service.evaluate_answer", return_value=_genuine_fb(7.0)):
            next(b for b in at.button if "Evaluate Response Q2" in b.label).click().run()

        # 2. Switch back to Q1 and edit Answer A -> Answer B (stale!)
        next(b for b in at.button if b.label.strip().endswith("Q1")).click().run()
        at.text_area[0].set_value("Answer B").run()
        stale_warnings_q1 = [w.value for w in at.warning]

        # Attempt to view summary while Q1 is stale -> must NOT archive!
        next(b for b in at.button if "Assessment Summary" in b.label or "Final Executive" in b.label).click().run()
        summary_warnings_stale = [w.value for w in at.warning]
        with get_db() as db:
            rows_while_stale = len(InterviewRepository(db).get_all_interviews(alice_id))

        # Return to stepper, re-evaluate Q1 with Answer B (score 6.0), and archive
        next(b for b in at.button if "Return to Question Stepper" in b.label).click().run()
        with patch("app.services.feedback_service.evaluate_answer", return_value=_genuine_fb(6.0)):
            next(b for b in at.button if "Evaluate Response Q1" in b.label).click().run()
        next(b for b in at.button if "Final Executive" in b.label).click().run()

        with get_db() as db:
            saved_rows = InterviewRepository(db).get_all_interviews(alice_id)
            archived_pairs = (
                sorted((q.question_index, q.candidate_answer, q.technical_score) for q in saved_rows[0].questions)
                if saved_rows
                else []
            )

        payload = {
            "exceptions": [f"{e.type}: {e.message}" for e in at.exception],
            "stale_warnings_q1": stale_warnings_q1,
            "summary_warnings_stale": summary_warnings_stale,
            "rows_while_stale": rows_while_stale,
            "saved_count": len(saved_rows),
            "archived_pairs": archived_pairs,
        }
    else:
        raise AssertionError(f"Unknown mode: {mode}")

    print("S4:" + json.dumps(payload))
finally:
    SessionLocal.remove()
    engine.dispose()
"""


def _run_stage4(tmp_path: Path, mode: str) -> dict:
    db_file = tmp_path / f"s4_{mode}.db"
    env = os.environ.copy()
    env["DATABASE_URL"] = f"sqlite:///{db_file.as_posix()}"
    env["USE_MOCK_DATA"] = "true"
    env["GEMINI_API_KEY"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", _STAGE4_SCRIPT, mode],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("S4:"))
    return json.loads(line.removeprefix("S4:"))


def test_stage4_setup_adaptive_history_and_partial_generation(tmp_path: Path):
    res = _run_stage4(tmp_path, "setup_and_adaptive")
    assert res["exceptions"] == []
    assert [int(opt) for opt in res["setup_options"]] == [5, 10, 15]
    assert res["setup_default"] == 10

    captured = res["captured"]
    assert captured["question_count"] == 10
    assert len(captured["slot_plan"]) == 10
    slot_map = {}
    for comp, diff in captured["slot_plan"]:
        slot_map.setdefault(comp, set()).add(diff)
    # 3 genuine Alice fundamentals evals (avg 9.0) -> Advanced
    assert slot_map["fundamentals"] == {"Advanced"}
    # Only 2 genuine Alice security evals (legacy NULL ignored) -> Intermediate
    assert slot_map["security"] == {"Intermediate"}

    # User isolation: Bob's IDs and questions never enter Alice's exclusions
    assert "be-fund-int-01" in captured["exclude_question_ids"]
    assert all("bob" not in qid for qid in captured["exclude_question_ids"])
    assert "Old Alice Q1?" in captured["exclude_questions"]
    assert all("Bob" not in q for q in captured["exclude_questions"])

    # Aligned metadata stored for partial result (3 of 10)
    assert res["session_len"] == 3
    assert res["requested_count"] == 10
    assert res["sources"] == ["gemini", "document_grounded_fallback", "curated_bank"]
    assert res["competencies"] == ["fundamentals", "system_design", "security"]
    assert res["difficulties"] == ["Advanced", "Intermediate", "Intermediate"]
    assert res["question_ids"] == [None, None, "be-sec-int-01"]
    assert res["session_source"] == "mixed"
    assert any("3 of 10" in msg for msg in res["infos"])
    assert any("Source: AI-generated" in c for c in res["captions"])
    assert any("Competency: Fundamentals" in c for c in res["captions"])
    assert any("Difficulty: Advanced" in c for c in res["captions"])


def test_stage4_stepper_15_questions_preserves_answers_and_per_question_sources(tmp_path: Path):
    res = _run_stage4(tmp_path, "stepper_15_and_answers")
    assert res["exceptions"] == []
    assert len(res["pill_labels"]) == 15
    assert res["q1_answer"] == "My preserved Q1 answer."
    assert res["q15_answer"] == "My preserved Q15 answer."
    assert res["has_timer"] is True
    assert any("Source: AI-generated" in c for c in res["caption_q1"])
    assert any("Source: Document-grounded fallback" in c for c in res["caption_q6"])
    assert any("Source: Curated question bank" in c for c in res["caption_q15"])


def test_stage4_missing_optional_metadata_renders_cleanly(tmp_path: Path):
    res = _run_stage4(tmp_path, "missing_optional_metadata")
    assert res["exceptions"] == []
    assert res["headers"]


def test_stage4_archive_persistence_idempotency_and_dashboard_compatibility(tmp_path: Path):
    res = _run_stage4(tmp_path, "archive_and_dashboard")
    assert res["mock_exceptions"] == []
    assert res["dash_exceptions"] == []

    saved = res["saved_info"]
    # 1 archived Q2 session (not duplicated on rerun!) + 1 legacy session = 2
    assert saved["count_rows"] == 2
    assert saved["question_count"] == 2
    assert saved["requested_question_count"] == 10
    assert saved["q_meta"] == [
        [0, "gemini", "document_grounded", None, "system_design", "Advanced", "gemini", "completed"],
        [1, "curated_bank", "general_role_based", "be-sec-int-01", "security", "Intermediate", "gemini", "completed"],
    ]

    # Dashboard displays new Q2 metadata without fabricating anything for legacy row
    assert "2 of 10 requested generated" in res["summary_html"]
    html = res["dash_html"]
    assert "Source: AI-generated" in html
    assert "Source: Curated question bank" in html
    assert "Competency: System Design" in html
    assert "Competency: Security" in html
    assert "Difficulty: Advanced" in html
    assert "2 saved / 10 requested" in "\n".join(res["dash_captions"])
    # Legacy row still appears cleanly and only 2 Source: metadata rows exist (for the 2 Q2 questions)
    assert "Legacy Null Meta Q?" in html
    assert html.count("Source:") == 2


def test_stage4_answer_snapshot_invalidates_stale_eval_and_blocks_archive(tmp_path: Path):
    res = _run_stage4(tmp_path, "answer_snapshot_and_retry")
    assert res["exceptions"] == []
    assert any("Answer edited after evaluation" in w for w in res["stale_warnings_q1"])
    assert any("edited after evaluation" in w for w in res["summary_warnings_stale"])
    assert res["rows_while_stale"] == 0
    assert res["saved_count"] == 1
    assert res["archived_pairs"] == [
        [0, "Answer B", 6.0],
        [1, "Q2 final answer", 7.0],
    ]
