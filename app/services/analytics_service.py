"""Comprehensive candidate intelligence analytics service for computing longitudinal performance,
competency scorecards, readiness indices, weakness diagnostics, and personalized practice recommendations.
"""

import json
from datetime import datetime, timedelta
from typing import Any

from app.constants import SCORING_VERSION_LEGACY_4DIM
from app.database.models import (
    Interview,
    JobMatchAnalysis,
    ResumeAnalysis,
    STAREvaluation,
)
from app.services.scoring_service import round_half_up


def _round1(value: float) -> float:
    return float(round_half_up(value, 1))


def _round_int(value: float) -> int:
    return int(round_half_up(value, 0))


def _has_relevance_dimension(interview: Interview) -> bool:
    """Exclude only explicitly tagged v1_4dim records; include v2_5dim and NULL-version rows."""
    return getattr(interview, "scoring_version", None) != SCORING_VERSION_LEGACY_4DIM


class AnalyticsService:
    """Service layer for aggregating and computing intelligence metrics across candidate activities."""

    # ── 1. Basic KPIs ─────────────────────────────────────────────────────────

    @staticmethod
    def get_kpis(interviews: list[Interview]) -> dict[str, Any]:
        """Compute core Key Performance Indicators from historical interviews."""
        total = len(interviews)
        if total == 0:
            return {
                "total_completed": 0,
                "avg_score": 0.0,
                "highest_score": 0.0,
                "lowest_score": 0.0,
            }

        scores = [i.overall_score for i in interviews]
        return {
            "total_completed": total,
            "avg_score": _round1(sum(scores) / total),
            "highest_score": max(scores),
            "lowest_score": min(scores),
        }

    # ── 2. Competency Averages & Legacy Helpers (for Backward Compatibility) ───

    @staticmethod
    def get_competency_averages(interviews: list[Interview]) -> dict[str, float]:
        """Compute the average scores across the 5 competencies for all interviews (0-10 scale)."""
        total = len(interviews)
        if total == 0:
            return {
                "Technical": 0.0,
                "Communication": 0.0,
                "Problem Solving": 0.0,
                "Confidence": 0.0,
                "Relevance": 0.0
            }

        rel_interviews = [i for i in interviews if _has_relevance_dimension(i)]
        avg_relevance = (
            _round1(sum(i.avg_relevance for i in rel_interviews) / len(rel_interviews))
            if rel_interviews
            else 0.0
        )

        return {
            "Technical": _round1(sum(i.avg_technical for i in interviews) / total),
            "Communication": _round1(sum(i.avg_communication for i in interviews) / total),
            "Problem Solving": _round1(sum(i.avg_problem_solving for i in interviews) / total),
            "Confidence": _round1(sum(i.avg_confidence for i in interviews) / total),
            "Relevance": avg_relevance,
        }

    @staticmethod
    def get_strengths_and_weaknesses(interviews: list[Interview]) -> dict[str, Any]:
        """Determine strongest, weakest, and most improved competency areas."""
        if not interviews:
            return {
                "strongest": "N/A",
                "weakest": "N/A",
                "most_improved": "N/A",
                "growth_rate": 0.0
            }

        sorted_interviews = sorted(interviews, key=lambda x: x.timestamp)
        averages = AnalyticsService.get_competency_averages(interviews)
        comparable_averages = (
            averages
            if any(_has_relevance_dimension(i) for i in interviews)
            else {k: v for k, v in averages.items() if k != "Relevance"}
        )
        strongest = max(comparable_averages, key=comparable_averages.get)
        weakest = min(comparable_averages, key=comparable_averages.get)

        most_improved = "Needs multiple sessions"
        max_growth = 0.0

        if len(sorted_interviews) >= 2:
            first = sorted_interviews[0]
            last = sorted_interviews[-1]

            competencies = [
                ("Technical", first.avg_technical, last.avg_technical),
                ("Communication", first.avg_communication, last.avg_communication),
                ("Problem Solving", first.avg_problem_solving, last.avg_problem_solving),
                ("Confidence", first.avg_confidence, last.avg_confidence),
            ]
            if _has_relevance_dimension(first) and _has_relevance_dimension(last):
                competencies.append(("Relevance", first.avg_relevance, last.avg_relevance))

            improvements = {}
            for name, start_val, end_val in competencies:
                improvements[name] = end_val - start_val

            best_comp = max(improvements, key=improvements.get)
            if improvements[best_comp] > 0:
                most_improved = best_comp
                max_growth = _round1(improvements[best_comp])
            else:
                most_improved = "None (stable performance)"
                max_growth = 0.0

        return {
            "strongest": strongest,
            "weakest": weakest,
            "most_improved": most_improved,
            "growth_rate": max_growth
        }

    @staticmethod
    def get_readiness_assessment(interviews: list[Interview]) -> dict[str, Any]:
        """Assess role-readiness level based on the average score of the last 3 interviews."""
        if not interviews:
            return {"percentage": 0, "tier": "N/A", "description": "No data available."}

        newest = sorted(interviews, key=lambda x: x.timestamp, reverse=True)[:3]
        recent_avg = sum(i.overall_score for i in newest) / len(newest)
        readiness_pct = _round_int(recent_avg * 10)

        if readiness_pct >= 85:
            tier = "High Readiness (Senior Role)"
            desc = "Excellent technical depth and communication. Ready for senior-level interviews and immediate deployment."
        elif readiness_pct >= 70:
            tier = "Good Readiness (Mid-level Role)"
            desc = "Strong fundamentals. Ready for standard engineering roles. Focused practice on edge cases recommended."
        elif readiness_pct >= 50:
            tier = "Moderate Readiness (Junior Role)"
            desc = "Solid basic coding skills. Ready for junior developer roles. Needs guided coaching on system design."
        else:
            tier = "Needs Core Practice"
            desc = "Technical or communication gaps identified. Recommended to practice algorithmic structures and try again."

        return {
            "percentage": readiness_pct,
            "tier": tier,
            "description": desc,
            "hiring_probability": max(0, readiness_pct - 4),
            "suggested_companies": ["Google", "Meta", "Stripe"] if readiness_pct >= 85 else ["Mid-tier Tech", "Startups"],
            "estimated_difficulty": "Hard" if readiness_pct >= 80 else "Medium",
            "study_plan": "Focus on System Design and advanced edge cases." if readiness_pct >= 80 else "Focus on Core Data Structures and Algorithms."
        }

    # ── 3. Overall Interview Readiness Index ────────────────────────────────────

    @staticmethod
    def get_overall_interview_readiness(
        interviews: list[Interview],
        star_evals: list[STAREvaluation] | None = None,
        job_matches: list[JobMatchAnalysis] | None = None,
        resume_analyses: list[ResumeAnalysis] | None = None
    ) -> dict[str, Any]:
        """
        Calculate composite Interview Readiness Score (0 to 100) and 30-day delta.
        Formula:
          - If 0 interviews: Returns insufficient data status.
          - All three available: Technical 60%, Behavioral STAR 20%, Career 20%.
          - Technical + one secondary component: Technical 75%, secondary 25%.
          - Technical only: Technical 100%.
        """
        star_evals = star_evals or []
        job_matches = job_matches or []
        resume_analyses = resume_analyses or []

        if not interviews:
            return {
                "status": "insufficient_data",
                "score": None,
                "delta": None,
                "delta_label": "No sessions completed",
                "tier": "Uncalibrated",
                "message": "Complete at least 1 mock interview session to calculate your Interview Readiness Index."
            }

        # 1. Technical component (scaled to 0-100)
        sorted_interviews = sorted(interviews, key=lambda x: x.timestamp, reverse=True)
        recent_interviews = sorted_interviews[:5]
        tech_score_100 = (sum(i.overall_score for i in recent_interviews) / len(recent_interviews)) * 10.0

        # 2. Behavioral component
        star_score_100 = None
        if star_evals:
            recent_stars = sorted(star_evals, key=lambda x: x.timestamp, reverse=True)[:5]
            star_score_100 = (sum(s.overall_score for s in recent_stars) / len(recent_stars)) * 10.0

        # 3. Career alignment component
        career_score_100 = None
        career_items = []
        if resume_analyses:
            career_items.append(sorted(resume_analyses, key=lambda x: x.timestamp, reverse=True)[0].ats_score)
        if job_matches:
            career_items.append(sorted(job_matches, key=lambda x: x.timestamp, reverse=True)[0].match_percentage)
        if career_items:
            career_score_100 = sum(career_items) / len(career_items)

        # Weighted calculation
        if star_score_100 is not None and career_score_100 is not None:
            weights = {"technical": 0.60, "star": 0.20, "career": 0.20}
            composite = (0.60 * tech_score_100) + (0.20 * star_score_100) + (0.20 * career_score_100)
        elif star_score_100 is not None:
            weights = {"technical": 0.75, "star": 0.25, "career": 0.0}
            composite = (0.75 * tech_score_100) + (0.25 * star_score_100)
        elif career_score_100 is not None:
            weights = {"technical": 0.75, "star": 0.0, "career": 0.25}
            composite = (0.75 * tech_score_100) + (0.25 * career_score_100)
        else:
            weights = {"technical": 1.0, "star": 0.0, "career": 0.0}
            composite = tech_score_100

        final_score = _round_int(max(0, min(100, composite)))

        # Calculate 30-day delta
        now = datetime.utcnow()
        thirty_days_ago = now - timedelta(days=30)
        sixty_days_ago = now - timedelta(days=60)

        current_period_interviews = [i for i in interviews if i.timestamp >= thirty_days_ago]
        prior_period_interviews = [i for i in interviews if sixty_days_ago <= i.timestamp < thirty_days_ago]

        delta_val = None
        delta_label = "Baseline established"
        if prior_period_interviews and current_period_interviews:
            curr_avg = (sum(i.overall_score for i in current_period_interviews) / len(current_period_interviews)) * 10.0
            prior_avg = (sum(i.overall_score for i in prior_period_interviews) / len(prior_period_interviews)) * 10.0
            diff = _round_int(curr_avg - prior_avg)
            delta_val = diff
            delta_label = f"{'+' if diff >= 0 else ''}{diff}% vs prior 30 days"
        elif len(sorted_interviews) >= 2:
            first_score = sorted_interviews[-1].overall_score * 10.0
            latest_score = sorted_interviews[0].overall_score * 10.0
            diff = _round_int(latest_score - first_score)
            delta_val = diff
            delta_label = f"{'+' if diff >= 0 else ''}{diff}% since first session"

        # Tier & Signal
        if final_score >= 85:
            tier = "High Readiness (Senior / Staff Tier)"
        elif final_score >= 70:
            tier = "Good Readiness (Mid-Level Tier)"
        elif final_score >= 50:
            tier = "Moderate Readiness (Junior / Associate Tier)"
        else:
            tier = "Needs Foundational Practice"

        return {
            "status": "ready",
            "score": final_score,
            "delta": delta_val,
            "delta_label": delta_label,
            "tier": tier,
            "weights": weights,
            "technical_component": _round1(tech_score_100),
            "star_component": _round1(star_score_100) if star_score_100 is not None else None,
            "career_component": _round1(career_score_100) if career_score_100 is not None else None,
        }

    # ── 4. Competency Scorecard ────────────────────────────────────────────────

    @staticmethod
    def get_competency_scorecard(
        interviews: list[Interview],
        star_evals: list[STAREvaluation] | None = None
    ) -> dict[str, dict[str, Any]]:
        """
        Generate detailed scorecard across 6 major dimensions with current score,
        previous score, trend, evaluation count, and qualitative diagnostic interpretations.
        """
        star_evals = star_evals or []
        card = {}

        if not interviews:
            return {}

        sorted_interviews = sorted(interviews, key=lambda x: x.timestamp, reverse=True)
        total_evals = len(sorted_interviews)

        latest = sorted_interviews[0]
        prev = sorted_interviews[1] if total_evals > 1 else None

        dimensions = [
            ("Technical Knowledge", "avg_technical", [
                (85, "Strong mastery of core concepts, architecture, and framework mechanics."),
                (70, "Solid technical fundamentals; focus on deeper system edge cases and scalability."),
                (0, "Identified gaps in core architecture and runtime internals. Practice foundational concepts.")
            ]),
            ("Communication Clarity", "avg_communication", [
                (85, "Structured, articulate, and concise delivery using professional terminology."),
                (70, "Clear explanations; could be more concise and lead directly with high-level summaries."),
                (0, "Explanations tend to wander. Practice structured delivery: Context -> Mechanism -> Outcome.")
            ]),
            ("Problem Solving", "avg_problem_solving", [
                (85, "Consistently decomposes complexity and articulates trade-offs."),
                (70, "Identifies valid solutions, but rarely explores alternative trade-offs or limits."),
                (0, "Tends to jump to conclusions without outlining problem constraints or edge cases.")
            ]),
            ("Confidence & Delivery", "avg_confidence", [
                (85, "Decisive, authoritative, and demonstrates high technical ownership."),
                (70, "Generally confident with occasional hesitation on complex edge cases."),
                (0, "Uncertain delivery or self-doubt detected. Practice mock drills under time pressure.")
            ]),
            ("Answer Relevance", "avg_relevance", [
                (85, "Directly and comprehensively addresses the specific interview prompt."),
                (70, "Mostly relevant with minor digressions into tangential topics."),
                (0, "Frequently answers off-topic. Focus strictly on the primary question before expanding.")
            ]),
        ]

        for label, attr, rubric in dimensions:
            if attr == "avg_relevance":
                dim_interviews = [i for i in sorted_interviews if _has_relevance_dimension(i)]
                if not dim_interviews:
                    continue
                dim_latest = dim_interviews[0]
                dim_prev = dim_interviews[1] if len(dim_interviews) > 1 else None
                eval_count = len(dim_interviews)
            else:
                dim_latest = latest
                dim_prev = prev
                eval_count = total_evals

            current_val = _round_int(getattr(dim_latest, attr) * 10)
            prev_val = _round_int(getattr(dim_prev, attr) * 10) if dim_prev else None

            trend_str = "First evaluation"
            if prev_val is not None:
                diff = current_val - prev_val
                trend_str = f"{'+' if diff >= 0 else ''}{diff} pts"

            interpretation = rubric[-1][1]
            for threshold, desc in rubric:
                if current_val >= threshold:
                    interpretation = desc
                    break

            card[label] = {
                "score": current_val,
                "previous_score": prev_val,
                "trend": trend_str,
                "eval_count": eval_count,
                "interpretation": interpretation
            }

        if star_evals:
            sorted_stars = sorted(star_evals, key=lambda x: x.timestamp, reverse=True)
            star_latest = sorted_stars[0]
            star_prev = sorted_stars[1] if len(sorted_stars) > 1 else None

            curr_star = _round_int(star_latest.overall_score * 10)
            prev_star = _round_int(star_prev.overall_score * 10) if star_prev else None

            trend_star = "First evaluation"
            if prev_star is not None:
                diff = curr_star - prev_star
                trend_star = f"{'+' if diff >= 0 else ''}{diff} pts"

            interp = (
                "Exemplary STAR story structure with quantified business outcomes." if curr_star >= 80
                else "Good narrative flow; could quantify measurable technical results more explicitly." if curr_star >= 60
                else "Needs stronger S-T-A-R separation and measurable business metrics."
            )

            card["Behavioral / STAR"] = {
                "score": curr_star,
                "previous_score": prev_star,
                "trend": trend_star,
                "eval_count": len(sorted_stars),
                "interpretation": interp
            }

        return card

    # ── 5. Longitudinal Performance Trends ─────────────────────────────────────

    @staticmethod
    def get_longitudinal_trends(
        interviews: list[Interview],
        star_evals: list[STAREvaluation] | None = None,
        period_days: int | None = None
    ) -> list[dict[str, Any]]:
        """Generate chronological time-series data for Plotly charting, filterable by period."""
        if not interviews:
            return []

        cutoff = None
        if period_days is not None:
            cutoff = datetime.utcnow() - timedelta(days=period_days)

        filtered = [i for i in interviews if (cutoff is None or i.timestamp >= cutoff)]
        sorted_data = sorted(filtered, key=lambda x: x.timestamp)

        time_series = []
        for item in sorted_data:
            time_series.append({
                "Date": item.timestamp.strftime("%b %d, %Y %H:%M"),
                "Overall": _round1(item.overall_score * 10.0),
                "Technical": _round1(item.avg_technical * 10.0),
                "Communication": _round1(item.avg_communication * 10.0),
                "Problem Solving": _round1(item.avg_problem_solving * 10.0),
                "Confidence": _round1(item.avg_confidence * 10.0),
                "Relevance": (
                    _round1(item.avg_relevance * 10.0)
                    if _has_relevance_dimension(item)
                    else None
                ),
                "Role": item.role,
                "Difficulty": item.difficulty
            })

        return time_series

    # ── 6. Strengths & Weaknesses Diagnostics ─────────────────────────────────

    @staticmethod
    def get_identified_strengths_and_weaknesses(
        interviews: list[Interview],
        star_evals: list[STAREvaluation] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        """Identify top validated candidate strengths vs critical improvement areas."""
        if not interviews:
            return {"strengths": [], "weaknesses": []}

        scorecard = AnalyticsService.get_competency_scorecard(interviews, star_evals)
        sorted_comps = sorted(scorecard.items(), key=lambda x: x[1]["score"], reverse=True)

        strengths = []
        for name, data in sorted_comps[:3]:
            if data["score"] >= 65:
                strengths.append({
                    "competency": name,
                    "score": data["score"],
                    "trend": data["trend"],
                    "insight": data["interpretation"]
                })

        weaknesses = []
        for name, data in sorted_comps[::-1][:2]:
            weaknesses.append({
                "competency": name,
                "score": data["score"],
                "trend": data["trend"],
                "insight": data["interpretation"],
                "recommendation": f"Practice focused questions specifically targeting {name} trade-offs and edge cases."
            })

        return {
            "strengths": strengths,
            "weaknesses": weaknesses
        }

    # ── 7. "What Should I Practice Next?" Recommendation ──────────────────────

    @staticmethod
    def get_next_best_practice_recommendation(
        interviews: list[Interview],
        star_evals: list[STAREvaluation] | None = None,
        job_matches: list[JobMatchAnalysis] | None = None,
        resume_analyses: list[ResumeAnalysis] | None = None
    ) -> dict[str, Any]:
        """Generate personalized practice recommendations based on lowest competencies and skill gaps."""
        if not interviews and not star_evals:
            return {
                "focus_title": "Foundational Technical Screening",
                "why": "You have not completed any mock sessions yet. Establish your baseline profile.",
                "action_items": [
                    "Complete 1 Technical Mock Interview targeting your desired role.",
                    "Upload your resume to extract grounded questions.",
                    "Review initial competency breakdown."
                ],
                "target_page": "1_Mock_Interview.py",
                "button_label": "Start First Mock Interview 🎯"
            }

        scorecard = AnalyticsService.get_competency_scorecard(interviews, star_evals)

        if not star_evals and interviews:
            return {
                "focus_title": "Behavioral STAR Calibration",
                "why": "You have completed technical interviews, but have zero behavioral STAR stories in your bank.",
                "action_items": [
                    "Practice 1 STAR story on Leadership or Conflict Resolution.",
                    "Ensure you explicitly quantify the Result metrics (e.g. % latency, $ saved).",
                    "Archive the polished model rewrite to your Story Bank."
                ],
                "target_page": "6_STAR_Coach.py",
                "button_label": "Practice Behavioral STAR Coach ⭐"
            }

        missing_skills_preview = []
        if job_matches:
            sorted_jobs = sorted(
                job_matches,
                key=lambda x: getattr(x, "timestamp", None) or datetime.min,
                reverse=True,
            )
            try:
                latest_jm_data = json.loads(sorted_jobs[0].analysis_data)
                if isinstance(latest_jm_data, dict):
                    missing_skills_preview = latest_jm_data.get("missing_skills", []) or []
            except (json.JSONDecodeError, TypeError, AttributeError):
                pass

        if not interviews and star_evals:
            star_count = len(star_evals)
            story_word = "story" if star_count == 1 else "stories"
            scored_stars = [
                s for s in star_evals if getattr(s, "overall_score", None) is not None
            ]
            if scored_stars:
                avg_star = _round1(sum(s.overall_score for s in scored_stars) / len(scored_stars))
                why_msg = (
                    f"You have saved {star_count} behavioral STAR {story_word} "
                    f"(avg {avg_star}/10), but have not completed a technical mock interview yet."
                )
            else:
                why_msg = (
                    f"You have saved {star_count} behavioral STAR {story_word}, "
                    f"but have not completed a technical mock interview yet."
                )

            component_attrs = [
                ("Situation", "situation_score"),
                ("Task", "task_score"),
                ("Action", "action_score"),
                ("Result", "result_score"),
            ]
            component_avgs = {}
            for label, attr in component_attrs:
                vals = [getattr(s, attr) for s in star_evals if getattr(s, attr, None) is not None]
                if vals:
                    component_avgs[label] = sum(vals) / len(vals)

            action_items = [
                "Complete 1 Technical Mock Interview targeting your desired role.",
                "Upload your resume to generate grounded technical questions.",
            ]
            if component_avgs:
                weakest_star_comp = min(component_avgs, key=component_avgs.get)
                action_items.append(
                    f"Continue strengthening your weakest STAR component ({weakest_star_comp}) while building your technical baseline."
                )
            if missing_skills_preview:
                action_items.append(
                    f"Target key job-match skill gaps: {', '.join(missing_skills_preview[:2])}."
                )

            return {
                "focus_title": "Technical Screening Baseline",
                "why": why_msg,
                "action_items": action_items,
                "target_page": "1_Mock_Interview.py",
                "button_label": "Start First Mock Interview 🎯"
            }

        lowest_comp = min(scorecard.items(), key=lambda x: x[1]["score"])
        comp_name, comp_data = lowest_comp
        latest_interview = max(
            interviews,
            key=lambda x: getattr(x, "timestamp", None) or datetime.min,
        )

        if comp_name == "Problem Solving":
            return {
                "focus_title": "System Design & Algorithmic Trade-offs",
                "why": f"Your Problem Solving competency is currently at {comp_data['score']}/100. Evaluators noted a lack of explicit trade-off discussions.",
                "action_items": [
                    "Complete 3 Advanced Technical Questions.",
                    "State system limits, memory vs CPU tradeoffs, and alternative approaches before coding.",
                    f"Incorporate missing skills: {', '.join(missing_skills_preview[:2]) if missing_skills_preview else 'Caching & Concurrency'}."
                ],
                "target_page": "1_Mock_Interview.py",
                "button_label": "Practice Problem Solving 🎯"
            }
        elif comp_name == "Technical Knowledge":
            return {
                "focus_title": "Core Architecture & Runtime Deep-Dive",
                "why": f"Technical Knowledge is currently calibrated at {comp_data['score']}/100.",
                "action_items": [
                    "Review 4-Week Study Roadmap for targeted modules.",
                    "Practice explaining underlying runtime mechanisms (e.g. memory management, indexing, locks).",
                    "Run ATS Resume Analyzer to identify missing domain keywords."
                ],
                "target_page": "4_Learning_Roadmap.py",
                "button_label": "View Study Roadmap 🗺️"
            }
        elif comp_name == "Behavioral / STAR":
            return {
                "focus_title": "STAR Outcome & Impact Quantification",
                "why": f"Behavioral score is at {comp_data['score']}/100. Evaluators indicated answers need stronger outcome metrics.",
                "action_items": [
                    "Select a FAANG preset question in STAR Coach.",
                    "Ensure your Action section clearly outlines your individual technical contribution.",
                    "Save 2 high-impact stories to your Story Bank."
                ],
                "target_page": "6_STAR_Coach.py",
                "button_label": "Polish STAR Stories ⭐"
            }
        else:
            return {
                "focus_title": "End-to-End Mock Interview Simulation",
                "why": f"Enhance delivery consistency across your target {latest_interview.role if latest_interview.role else 'Engineering'} role.",
                "action_items": [
                    "Complete a timed 5-question mock loop.",
                    "Review interviewer verdicts and follow-up drills.",
                    "Download and inspect the executive PDF evaluation report."
                ],
                "target_page": "1_Mock_Interview.py",
                "button_label": "Launch Mock Interview 🎯"
            }

    # ── 8. STAR & Career Summaries ─────────────────────────────────────────────

    @staticmethod
    def get_star_summary(star_evals: list[STAREvaluation]) -> dict[str, Any]:
        """Summarize behavioral STAR metrics and component balance."""
        if not star_evals:
            return {"count": 0, "avg_score": 0.0, "strongest": "N/A", "weakest": "N/A"}

        total = len(star_evals)
        avg_s = sum(s.situation_score for s in star_evals) / total
        avg_t = sum(s.task_score for s in star_evals) / total
        avg_a = sum(s.action_score for s in star_evals) / total
        avg_r = sum(s.result_score for s in star_evals) / total
        avg_overall = sum(s.overall_score for s in star_evals) / total

        comps = {"Situation": avg_s, "Task": avg_t, "Action": avg_a, "Result": avg_r}

        return {
            "count": total,
            "avg_score": _round1(avg_overall),
            "avg_situation": _round1(avg_s),
            "avg_task": _round1(avg_t),
            "avg_action": _round1(avg_a),
            "avg_result": _round1(avg_r),
            "strongest": max(comps, key=comps.get),
            "weakest": min(comps, key=comps.get)
        }

    @staticmethod
    def get_career_readiness_summary(
        resume_analyses: list[ResumeAnalysis],
        job_matches: list[JobMatchAnalysis]
    ) -> dict[str, Any]:
        """Summarize ATS resume score and Job Match skill gaps."""
        latest_ats = None
        if resume_analyses:
            sorted_resumes = sorted(resume_analyses, key=lambda x: x.timestamp, reverse=True)
            latest_ats = sorted_resumes[0].ats_score

        latest_match = None
        missing_skills = []
        if job_matches:
            sorted_jobs = sorted(job_matches, key=lambda x: x.timestamp, reverse=True)
            latest_match = sorted_jobs[0].match_percentage
            try:
                data = json.loads(sorted_jobs[0].analysis_data)
                missing_skills = data.get("missing_skills", [])
            except Exception:
                pass

        return {
            "ats_score": latest_ats,
            "job_match_percentage": latest_match,
            "missing_skills": missing_skills[:6]
        }
