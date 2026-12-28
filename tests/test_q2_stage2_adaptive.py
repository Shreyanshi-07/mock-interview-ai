"""Comprehensive tests for Q2 Stage 2: pure adaptive difficulty, slot planner, and bank balancing."""

import ast
import random
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from app.constants import (
    DEFAULT_INTERVIEW_LENGTH,
    DIFFICULTY_LEVELS,
    INTERVIEW_LENGTH_OPTIONS,
    INTERVIEW_ROLES,
)
from app.data.question_bank import (
    COMPETENCIES,
    QUESTION_BANK,
    normalize_question_text,
    select_questions_from_bank,
)
from app.services.adaptive_service import (
    CompetencySlot,
    adapt_difficulties_by_competency,
    compute_adapted_difficulty,
    plan_competency_slots,
    validate_difficulty,
    validate_question_count,
)

# ── Constants & Purity Tests ────────────────────────────────────────────────


def test_interview_length_constants():
    assert INTERVIEW_LENGTH_OPTIONS == [5, 10, 15]
    assert DEFAULT_INTERVIEW_LENGTH == 10
    assert DEFAULT_INTERVIEW_LENGTH in INTERVIEW_LENGTH_OPTIONS


def test_adaptive_service_is_pure_without_db_llm_or_ui_imports():
    src = Path("app/services/adaptive_service.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])
    forbidden = {"sqlalchemy", "streamlit", "google", "dotenv", "sqlite3"}
    assert imported_roots.isdisjoint(forbidden)


# ── Adaptive Difficulty Tests ────────────────────────────────────────────────


@pytest.mark.parametrize("base", DIFFICULTY_LEVELS)
@pytest.mark.parametrize("scores", [None, [], [10.0], [1.0, 2.0]])
def test_fewer_than_three_evaluations_retains_base_difficulty(base, scores):
    assert compute_adapted_difficulty(base, scores) == base


@pytest.mark.parametrize(
    ("base", "scores", "expected"),
    [
        # Below 5.0 -> step down (floored at Beginner)
        ("Beginner", [0.0, 0.0, 0.0], "Beginner"),
        ("Intermediate", [4.99, 4.99, 4.99], "Beginner"),
        ("Intermediate", [4.99, 5.0, 5.0], "Beginner"),  # 14.99/3 < 5.0
        ("Advanced", [2.0, 3.0, 4.0], "Intermediate"),
        # [5.0, 8.0) -> hold
        ("Beginner", [5.0, 5.0, 5.0], "Beginner"),
        ("Intermediate", [5.0, 5.0, 5.0], "Intermediate"),
        ("Advanced", [5.0, 5.0, 5.0], "Advanced"),
        ("Intermediate", [7.99, 7.99, 7.99], "Intermediate"),
        ("Intermediate", [8.0, 8.0, 7.99], "Intermediate"),  # 23.99/3 < 8.0
        # >= 8.0 -> step up (capped at Advanced)
        ("Beginner", [8.0, 8.0, 8.0], "Intermediate"),
        ("Intermediate", [7.0, 8.0, 9.0], "Advanced"),
        ("Intermediate", [10.0, 10.0, 10.0], "Advanced"),
        ("Advanced", [10.0, 10.0, 10.0], "Advanced"),
        # Rolling window uses only the first (newest) 3 scores
        ("Intermediate", [9.0, 8.5, 8.0, 1.0, 1.0], "Advanced"),
        ("Intermediate", [2.0, 3.0, 4.0, 10.0, 10.0], "Beginner"),
        # Accepts Decimal and int inputs seamlessly
        ("Intermediate", [Decimal("8"), 8, Decimal("8.00")], "Advanced"),
    ],
)
def test_compute_adapted_difficulty_thresholds_and_boundaries(base, scores, expected):
    assert compute_adapted_difficulty(base, scores) == expected


@pytest.mark.parametrize("bad_diff", ["", "   ", "Senior", "Expert", None, 123])
def test_validate_difficulty_rejects_invalid_values(bad_diff):
    with pytest.raises(ValueError):
        validate_difficulty(bad_diff)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "bad_scores",
    [
        [None, 5.0, 5.0],
        ["8", 8.0, 8.0],
        [True, 8.0, 8.0],
        [False, 8.0, 8.0],
        [float("nan"), 5.0, 5.0],
        [float("inf"), 5.0, 5.0],
        "999",
    ],
)
def test_compute_adapted_difficulty_rejects_invalid_scores(bad_scores):
    with pytest.raises(ValueError):
        compute_adapted_difficulty("Intermediate", bad_scores)  # type: ignore[arg-type]


def test_independent_adaptation_across_competencies():
    result = adapt_difficulties_by_competency(
        base_difficulty="Intermediate",
        recent_scores_by_competency={
            "fundamentals": [9.0, 8.5, 8.0],      # avg 8.5 -> Advanced
            "system_design": [2.0, 3.0, 4.0],     # avg 3.0 -> Beginner
            "debugging_ops": [6.0, 7.0, 6.5],     # avg 6.5 -> Intermediate
            "security": [9.5, 9.5],               # < 3 evals -> Intermediate
            # behavioral_scenario & role_specific absent -> Intermediate
        },
    )
    assert result == {
        "fundamentals": "Advanced",
        "system_design": "Beginner",
        "debugging_ops": "Intermediate",
        "security": "Intermediate",
        "behavioral_scenario": "Intermediate",
        "role_specific": "Intermediate",
    }


# ── Competency Slot Planner Tests ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("count", "expected_sorted_counts", "expected_unique_comps"),
    [
        (5, [1, 1, 1, 1, 1], 5),
        (10, [1, 1, 2, 2, 2, 2], 6),
        (15, [2, 2, 2, 3, 3, 3], 6),
    ],
)
def test_plan_competency_slots_balanced_distribution(count, expected_sorted_counts, expected_unique_comps):
    slots = plan_competency_slots(
        question_count=count,
        base_difficulty="Intermediate",
        recent_scores_by_competency={
            "fundamentals": [9.0, 9.0, 9.0],
            "security": [3.0, 3.0, 3.0],
        },
        seed=42,
    )
    assert len(slots) == count
    assert [s.slot_index for s in slots] == list(range(count))
    assert all(isinstance(s, CompetencySlot) for s in slots)
    assert all(s.competency in COMPETENCIES for s in slots)
    assert all(s.difficulty in DIFFICULTY_LEVELS for s in slots)

    counts = Counter(s.competency for s in slots)
    assert len(counts) == expected_unique_comps
    assert sorted(counts.values()) == expected_sorted_counts

    # Adapted difficulties propagate to every slot for that competency
    for slot in slots:
        if slot.competency == "fundamentals":
            assert slot.difficulty == "Advanced"
        elif slot.competency == "security":
            assert slot.difficulty == "Beginner"
        else:
            assert slot.difficulty == "Intermediate"


def test_plan_competency_slots_reproducibility_and_seed_variation():
    s1 = plan_competency_slots(10, "Intermediate", seed=123)
    s2 = plan_competency_slots(10, "Intermediate", seed=123)
    assert s1 == s2

    orders = {
        tuple(s.competency for s in plan_competency_slots(10, "Intermediate", seed=seed))
        for seed in range(12)
    }
    assert len(orders) > 1

    # Balance holds for every seed, and no consecutive duplicate across pass boundary
    for order in orders:
        assert sorted(Counter(order).values()) == [1, 1, 2, 2, 2, 2]
        assert all(order[i] != order[i + 1] for i in range(len(order) - 1))

    # Explicit ordering is honored deterministically
    custom_order = list(reversed(COMPETENCIES))
    explicit = plan_competency_slots(10, "Beginner", competency_order=custom_order)
    assert [s.competency for s in explicit[:6]] == custom_order
    assert [s.competency for s in explicit[6:]] == custom_order[:4]


@pytest.mark.parametrize("bad_count", [0, -10, 4, 6, 12, 20, True, False, "10", 10.0])
def test_plan_competency_slots_rejects_invalid_counts(bad_count):
    with pytest.raises(ValueError, match="question_count"):
        validate_question_count(bad_count)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="question_count"):
        plan_competency_slots(bad_count, "Intermediate")  # type: ignore[arg-type]


def test_plan_competency_slots_supports_explicit_difficulty_overrides():
    slots = plan_competency_slots(
        10,
        "Intermediate",
        competency_difficulties={"debugging_ops": "Advanced"},
        seed=7,
    )
    dbg_slots = [s for s in slots if s.competency == "debugging_ops"]
    assert dbg_slots
    assert all(s.difficulty == "Advanced" for s in dbg_slots)


# ── Curated Question Bank Round-Robin Balancing Tests ───────────────────────


@pytest.mark.parametrize("role", INTERVIEW_ROLES)
@pytest.mark.parametrize(
    ("count", "expected_sorted_counts"),
    [
        (5, [1, 1, 1, 1, 1]),
        (10, [1, 1, 2, 2, 2, 2]),
        (15, [2, 2, 2, 3, 3, 3]),
    ],
)
def test_question_bank_round_robin_balancing_across_lengths(role, count, expected_sorted_counts):
    selected = select_questions_from_bank(
        role=role,
        difficulty="Intermediate",
        count=count,
        rng=random.Random(99),
    )
    assert len(selected) == count
    assert all(q.role == role for q in selected)
    assert len({q.id for q in selected}) == count
    assert len({normalize_question_text(q.text) for q in selected}) == count
    assert sorted(Counter(q.competency for q in selected).values()) == expected_sorted_counts


def test_question_bank_default_count_remains_five():
    selected = select_questions_from_bank(
        role="Backend Developer",
        difficulty="Intermediate",
        rng=random.Random(5),
    )
    assert len(selected) == 5
    assert len({q.competency for q in selected}) == 5


def test_question_bank_relaxation_works_for_length_10_and_15():
    role_items = [q for q in QUESTION_BANK if q.role == "Software Engineer"]
    all_ids = [q.id for q in role_items]

    sel_10 = select_questions_from_bank(
        role="Software Engineer",
        difficulty="Advanced",
        count=10,
        exclude_question_ids=all_ids,
        rng=random.Random(3),
    )
    assert len(sel_10) == 10
    assert len({q.id for q in sel_10}) == 10
    # The newest 8 IDs remain excluded when relaxing for 10 items from an 18-item pool
    assert {q.id for q in sel_10}.isdisjoint(set(all_ids[:8]))

    sel_15 = select_questions_from_bank(
        role="Software Engineer",
        difficulty="Beginner",
        count=15,
        exclude_question_ids=all_ids,
        rng=random.Random(4),
    )
    assert len(sel_15) == 15
    assert len({q.id for q in sel_15}) == 15
    # The newest 3 IDs remain excluded when relaxing for 15 items from an 18-item pool
    assert {q.id for q in sel_15}.isdisjoint(set(all_ids[:3]))
