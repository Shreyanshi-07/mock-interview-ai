"""Comprehensive unit tests for the canonical Decimal scoring service (Phase 3B Stage 1)."""

from decimal import Decimal

import pytest

from app.constants import (
    LEGACY_SCORING_DIMENSIONS,
    MAX_SCORE,
    MIN_SCORE,
    SCORING_DIMENSIONS,
)
from app.services.scoring_service import (
    COLOR_GOOD,
    COLOR_HOLD,
    COLOR_LOW,
    COLOR_STRONG,
    compute_dimension_averages,
    compute_overall_score,
    compute_star_overall_score,
    get_hire_verdict,
    get_score_color,
    round_half_up,
    validate_evaluation_dimensions,
    validate_score,
)


def test_canonical_constants_include_all_five_dimensions():
    assert list(SCORING_DIMENSIONS) == [
        "technical_score",
        "communication_score",
        "problem_solving",
        "confidence",
        "relevance_score",
    ]
    assert list(LEGACY_SCORING_DIMENSIONS) == [
        "technical_score",
        "communication_score",
        "problem_solving",
        "confidence",
    ]
    assert MIN_SCORE == 0
    assert MAX_SCORE == 10


# ── Decimal precision & ROUND_HALF_UP ────────────────────────────────────────

@pytest.mark.parametrize(
    ("raw", "places", "expected"),
    [
        (7.555, 2, Decimal("7.56")),
        (7.5, 2, Decimal("7.50")),
        (Decimal("7.95"), 1, Decimal("8.0")),
        (Decimal("6.5"), 0, Decimal("7")),
        (Decimal("2.5"), 0, Decimal("3")),
        (7, 2, Decimal("7.00")),
        (Decimal("0.005"), 2, Decimal("0.01")),
    ],
)
def test_round_half_up_exact_boundaries(raw, places, expected):
    result = round_half_up(raw, places)
    assert isinstance(result, Decimal)
    assert result == expected
    assert str(result) == str(expected)


def test_validate_score_precision_and_clamping():
    assert validate_score(7.555) == Decimal("7.56")
    assert str(validate_score(7.555)) == "7.56"
    assert validate_score(7.5) == Decimal("7.50")
    assert str(validate_score(7.5)) == "7.50"
    assert validate_score(8) == Decimal("8.00")
    assert str(validate_score(8)) == "8.00"
    assert validate_score(Decimal("9.124")) == Decimal("9.12")
    assert validate_score(Decimal("7.949")) == Decimal("7.95")
    assert validate_score(15) == Decimal("10.00")
    assert validate_score(10.001) == Decimal("10.00")
    assert validate_score(-3) == Decimal("0.00")
    assert validate_score(Decimal("-0.5")) == Decimal("0.00")


@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        "8",
        "7.5",
        "invalid",
        "",
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        [8],
        {"score": 8},
        object(),
    ],
)
def test_validate_score_rejects_invalid_inputs(bad_value):
    with pytest.raises(ValueError):
        validate_score(bad_value)


def test_round_half_up_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        round_half_up(True, 2)
    with pytest.raises(ValueError):
        round_half_up("7.5", 2)
    with pytest.raises(ValueError):
        round_half_up(float("nan"), 2)
    with pytest.raises(ValueError):
        round_half_up(7.5, -1)
    with pytest.raises(ValueError):
        round_half_up(7.5, True)


# ── Single evaluation validation & legacy compatibility ──────────────────────

def test_validate_evaluation_dimensions_five_dims():
    data = {
        "technical_score": 8,
        "communication_score": 7.5,
        "problem_solving": Decimal("7.555"),
        "confidence": 6,
        "relevance_score": 9,
    }
    validated = validate_evaluation_dimensions(data)
    assert validated == {
        "technical_score": Decimal("8.00"),
        "communication_score": Decimal("7.50"),
        "problem_solving": Decimal("7.56"),
        "confidence": Decimal("6.00"),
        "relevance_score": Decimal("9.00"),
    }
    assert all(isinstance(v, Decimal) for v in validated.values())


def test_validate_evaluation_dimensions_rejects_missing_relevance_by_default():
    legacy = {
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6,
    }
    with pytest.raises(ValueError, match="relevance_score"):
        validate_evaluation_dimensions(legacy)


def test_validate_evaluation_dimensions_supports_explicit_legacy_4_dim():
    legacy = {
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6,
    }
    validated = validate_evaluation_dimensions(legacy, allow_legacy_4_dim=True)
    assert "relevance_score" not in validated
    assert validated == {
        "technical_score": Decimal("8.00"),
        "communication_score": Decimal("7.00"),
        "problem_solving": Decimal("9.00"),
        "confidence": Decimal("6.00"),
    }


def test_explicit_zero_relevance_is_preserved_never_treated_as_missing():
    data = {
        "technical_score": 10,
        "communication_score": 10,
        "problem_solving": 10,
        "confidence": 10,
        "relevance_score": 0,
    }
    validated = validate_evaluation_dimensions(data, allow_legacy_4_dim=True)
    assert validated["relevance_score"] == Decimal("0.00")

    # Equal-weight 5-dim average: 40 / 5 = 8.0 (NOT 40 / 4 = 10.0)
    assert compute_overall_score([data], allow_legacy_4_dim=True) == Decimal("8.0")
    assert compute_dimension_averages([data], allow_legacy_4_dim=True)["relevance_score"] == Decimal("0.00")


def test_explicit_none_relevance_is_rejected_even_in_legacy_mode():
    data = {
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6,
        "relevance_score": None,
    }
    with pytest.raises(ValueError, match="relevance_score"):
        validate_evaluation_dimensions(data, allow_legacy_4_dim=True)


def test_validate_evaluation_dimensions_rejects_non_mapping():
    with pytest.raises(ValueError, match="mapping"):
        validate_evaluation_dimensions([8, 7, 6, 5, 4])  # type: ignore[arg-type]


# ── Averages, canonical 2-dp propagation & overall score ─────────────────────

def test_dimension_averages_two_decimal_precision():
    evals = [
        {
            "technical_score": 8,
            "communication_score": 7,
            "problem_solving": 9,
            "confidence": 6,
            "relevance_score": 10,
        },
        {
            "technical_score": 6,
            "communication_score": 8,
            "problem_solving": 7,
            "confidence": 8,
            "relevance_score": 9,
        },
        {
            "technical_score": 7,
            "communication_score": 7,
            "problem_solving": 7,
            "confidence": 7,
            "relevance_score": 9,
        },
    ]
    avgs = compute_dimension_averages(evals)
    assert avgs == {
        "technical_score": Decimal("7.00"),
        "communication_score": Decimal("7.33"),
        "problem_solving": Decimal("7.67"),
        "confidence": Decimal("7.00"),
        "relevance_score": Decimal("9.33"),
    }


def test_overall_score_uses_canonical_two_decimal_individual_scores():
    # Raw input 7.949 -> canonical 2-dp individual score 7.95.
    # Five canonical scores of 7.95 -> mean 7.95 -> ROUND_HALF_UP 1dp = 8.0 -> STRONG HIRE.
    raw_eval = {
        "technical_score": Decimal("7.949"),
        "communication_score": Decimal("7.949"),
        "problem_solving": Decimal("7.949"),
        "confidence": Decimal("7.949"),
        "relevance_score": Decimal("7.949"),
    }
    validated = validate_evaluation_dimensions(raw_eval)
    assert all(v == Decimal("7.95") for v in validated.values())

    overall_from_raw = compute_overall_score([raw_eval])
    overall_from_canonical = compute_overall_score([validated])
    assert overall_from_raw == Decimal("8.0")
    assert str(overall_from_raw) == "8.0"
    assert overall_from_raw == overall_from_canonical
    assert get_hire_verdict(overall_from_raw) == "STRONG HIRE"

    # Dimension averages also match canonical 2-dp individual scores exactly.
    avgs = compute_dimension_averages([raw_eval])
    assert all(v == Decimal("7.95") for v in avgs.values())


def test_overall_score_avoids_rounding_dimension_averages_first():
    # 3 questions with canonical scores:
    # tech: 7, 7, 8 -> exact avg 22/3 (2dp: 7.33)
    # comm: 7, 7, 8 -> exact avg 22/3 (2dp: 7.33)
    # prob: 7, 7, 8 -> exact avg 22/3 (2dp: 7.33)
    # conf: 8, 8, 8 -> exact avg 8.00
    # rel:  8, 8, 8 -> exact avg 8.00
    # Directly from canonical individual values: (22+22+22+24+24) / 15 = 114 / 15 = 7.60 -> 7.6
    # Verify exact match with 7.95 case where rounded dim averages would differ:
    # 3 questions:
    # dim A: 8.00, 8.00, 7.84 -> 23.84/3 = 7.9466... (2dp: 7.95)
    # Other 4 dims identical -> exact mean of canonical individual scores = 7.9466... -> 7.9 (NOT 8.0!)
    evals = [
        {d: Decimal("8.00") for d in SCORING_DIMENSIONS},
        {d: Decimal("8.00") for d in SCORING_DIMENSIONS},
        {d: Decimal("7.84") for d in SCORING_DIMENSIONS},
    ]
    dim_avgs = compute_dimension_averages(evals)
    assert all(v == Decimal("7.95") for v in dim_avgs.values())
    assert compute_overall_score(evals) == Decimal("7.9")
    assert get_hire_verdict(compute_overall_score(evals)) == "HIRE"


def test_overall_score_legacy_4_dim_excludes_absent_relevance():
    legacy = [
        {
            "technical_score": 8,
            "communication_score": 7,
            "problem_solving": 9,
            "confidence": 6,
        }
    ]
    assert compute_overall_score(legacy, allow_legacy_4_dim=True) == Decimal("7.5")
    avgs = compute_dimension_averages(legacy, allow_legacy_4_dim=True)
    assert "relevance_score" not in avgs


@pytest.mark.parametrize("order", ["legacy_first", "five_dim_first"])
def test_mixed_4_dim_and_5_dim_collections_are_rejected(order):
    legacy_eval = {
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6,
    }
    five_dim_eval = {
        "technical_score": 8,
        "communication_score": 7,
        "problem_solving": 9,
        "confidence": 6,
        "relevance_score": 0,  # explicit 0 is a valid 5-dim score
    }
    mixed = [legacy_eval, five_dim_eval] if order == "legacy_first" else [five_dim_eval, legacy_eval]

    with pytest.raises(ValueError, match="Mixed legacy 4-dimension and 5-dimension"):
        compute_dimension_averages(mixed, allow_legacy_4_dim=True)

    with pytest.raises(ValueError, match="Mixed legacy 4-dimension and 5-dimension"):
        compute_overall_score(mixed, allow_legacy_4_dim=True)


def test_overall_score_and_averages_reject_empty_sequence():
    with pytest.raises(ValueError, match="empty"):
        compute_overall_score([])
    with pytest.raises(ValueError, match="empty"):
        compute_dimension_averages([])


# ── Verdict & precision-aware color thresholds ───────────────────────────────

@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (Decimal("10.0"), "STRONG HIRE"),
        (Decimal("8.0"), "STRONG HIRE"),
        (Decimal("7.95"), "STRONG HIRE"),  # rounds to 8.0 first
        (Decimal("7.94"), "HIRE"),         # rounds to 7.9 first
        (Decimal("6.0"), "HIRE"),
        (Decimal("5.95"), "HIRE"),         # rounds to 6.0 first
        (Decimal("5.94"), "HOLD"),         # rounds to 5.9 first
        (Decimal("4.0"), "HOLD"),
        (Decimal("3.95"), "HOLD"),         # rounds to 4.0 first
        (Decimal("3.94"), "NO HIRE"),      # rounds to 3.9 first
        (Decimal("0.0"), "NO HIRE"),
        (15, "STRONG HIRE"),               # clamped to 10.0
        (-2, "NO HIRE"),                   # clamped to 0.0
    ],
)
def test_hire_verdict_boundaries(score, expected):
    assert get_hire_verdict(score) == expected


@pytest.mark.parametrize(
    ("score", "scale", "places", "expected"),
    [
        # 2-decimal individual dimension scores (0-10)
        (Decimal("7.95"), 10, 2, COLOR_GOOD),
        (Decimal("8.00"), 10, 2, COLOR_STRONG),
        (Decimal("5.95"), 10, 2, COLOR_HOLD),
        (Decimal("6.00"), 10, 2, COLOR_GOOD),
        (Decimal("3.95"), 10, 2, COLOR_LOW),
        (Decimal("4.00"), 10, 2, COLOR_HOLD),
        # 1-decimal overall interview scores (0-10)
        (Decimal("7.95"), 10, 1, COLOR_STRONG),
        (Decimal("7.94"), 10, 1, COLOR_GOOD),
        (Decimal("5.95"), 10, 1, COLOR_GOOD),
        (Decimal("5.94"), 10, 1, COLOR_HOLD),
        (Decimal("3.95"), 10, 1, COLOR_HOLD),
        (Decimal("3.94"), 10, 1, COLOR_LOW),
        # Integer STAR scores (0-10)
        (Decimal("7.5"), 10, 0, COLOR_STRONG),
        (Decimal("7.4"), 10, 0, COLOR_GOOD),
        (Decimal("5.5"), 10, 0, COLOR_GOOD),
        (Decimal("5.4"), 10, 0, COLOR_HOLD),
        (Decimal("3.5"), 10, 0, COLOR_HOLD),
        (Decimal("3.4"), 10, 0, COLOR_LOW),
        # Integer Dashboard readiness percentages (0-100)
        (Decimal("79.5"), 100, 0, COLOR_STRONG),
        (Decimal("79.4"), 100, 0, COLOR_GOOD),
        (Decimal("59.5"), 100, 0, COLOR_GOOD),
        (Decimal("59.4"), 100, 0, COLOR_HOLD),
        (Decimal("39.5"), 100, 0, COLOR_HOLD),
        (Decimal("39.4"), 100, 0, COLOR_LOW),
        # Clamping on both scales
        (15, 10, 1, COLOR_STRONG),
        (-2, 10, 1, COLOR_LOW),
        (120, 100, 0, COLOR_STRONG),
        (-10, 100, 0, COLOR_LOW),
    ],
)
def test_score_color_precision_aware_boundaries(score, scale, places, expected):
    assert get_score_color(score, scale=scale, places=places) == expected


def test_score_color_default_places_matches_hire_verdict():
    for score in [Decimal("7.95"), Decimal("5.95"), Decimal("3.95")]:
        verdict = get_hire_verdict(score)
        color = get_score_color(score)  # default scale=10, places=1
        expected_color = {
            "STRONG HIRE": COLOR_STRONG,
            "HIRE": COLOR_GOOD,
            "HOLD": COLOR_HOLD,
            "NO HIRE": COLOR_LOW,
        }[verdict]
        assert color == expected_color


def test_score_color_rejects_invalid_scale_places_and_value():
    with pytest.raises(ValueError, match="scale"):
        get_score_color(5, scale=50)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="places"):
        get_score_color(5, places=-1)
    with pytest.raises(ValueError, match="places"):
        get_score_color(5, places=True)
    with pytest.raises(ValueError):
        get_score_color(True)
    with pytest.raises(ValueError):
        get_score_color("8")


# ── STAR deterministic scoring ───────────────────────────────────────────────

@pytest.mark.parametrize(
    ("s", "t", "a", "r", "expected"),
    [
        (8, 7, 9, 8, Decimal("8")),        # 49/6 = 8.166... -> 8
        (10, 10, 10, 10, Decimal("10")),
        (0, 0, 0, 0, Decimal("0")),
        (6, 6, 7, 7, Decimal("7")),        # 40/6 = 6.666... -> 7
        (3, 3, 9, 9, Decimal("7")),        # 42/6 = 7
        (9, 9, 3, 3, Decimal("5")),        # 30/6 = 5
        (7, 8, 7, 8, Decimal("8")),        # 45/6 = 7.5 -> ROUND_HALF_UP = 8
        (15, 15, 15, 15, Decimal("10")),   # clamped
        (-5, -5, -5, -5, Decimal("0")),    # clamped
        # Canonical 2-dp input rounding propagates before weighted mean:
        # 7.495 -> 7.50 each -> weighted mean 7.50 -> ROUND_HALF_UP = 8
        (Decimal("7.495"), Decimal("7.495"), Decimal("7.495"), Decimal("7.495"), Decimal("8")),
    ],
)
def test_compute_star_overall_score_deterministic(s, t, a, r, expected):
    result = compute_star_overall_score(s, t, a, r)
    assert isinstance(result, Decimal)
    assert result == expected
    assert str(result) == str(expected)


@pytest.mark.parametrize(
    "args",
    [
        (True, 7, 8, 8),
        (8, "7", 8, 8),
        (8, 7, None, 8),
        (8, 7, 8, float("nan")),
        (8, 7, 8, float("inf")),
        (8, 7, 8, Decimal("-Infinity")),
    ],
)
def test_compute_star_overall_score_rejects_invalid_inputs(args):
    with pytest.raises(ValueError):
        compute_star_overall_score(*args)
