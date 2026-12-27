"""Canonical Decimal-based scoring, verdict, and threshold service.

Pure-Python module independent of database models and UI frameworks.
Uses ``decimal.Decimal`` with ``ROUND_HALF_UP`` throughout - never Python's
built-in ``round()`` - to prevent binary floating-point rounding drift.

Precision contract:
- Raw finite numeric inputs (int, float, Decimal) are clamped to [0, 10] and
  quantized to 2 decimal places as canonical individual scores.
- Dimension averages are computed from those canonical 2-decimal scores and
  quantized to 2 decimal places.
- Overall interview score is computed from those same canonical 2-decimal
  individual scores (without intermediate rounding of dimension averages) and
  quantized once to 1 decimal place.
- STAR overall score is computed from canonical 2-decimal S/T/A/R scores using
  ``(S + T + 2*A + 2*R) / 6`` and quantized to a whole-number Decimal (0-10).
"""

from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

from app.constants import LEGACY_SCORING_DIMENSIONS, SCORING_DIMENSIONS

ScoreInput = int | float | Decimal

MIN_SCORE = Decimal("0")
MAX_SCORE = Decimal("10")
_TWO_DP = Decimal("0.01")
_ONE_DP = Decimal("0.1")
_WHOLE = Decimal("1")

# Canonical hire-verdict thresholds (0-10 scale)
VERDICT_STRONG_HIRE_THRESHOLD = Decimal("8.0")
VERDICT_HIRE_THRESHOLD = Decimal("6.0")
VERDICT_HOLD_THRESHOLD = Decimal("4.0")

# Canonical score colors aligned to the same thresholds
COLOR_STRONG = "#10B981"  # >= 8.0 (or >= 80)
COLOR_GOOD = "#6366F1"    # >= 6.0 (or >= 60)
COLOR_HOLD = "#F59E0B"    # >= 4.0 (or >= 40)
COLOR_LOW = "#EF4444"     # <  4.0 (or <  40)

_STAR_WEIGHT_SITUATION = Decimal("1")
_STAR_WEIGHT_TASK = Decimal("1")
_STAR_WEIGHT_ACTION = Decimal("2")
_STAR_WEIGHT_RESULT = Decimal("2")
_STAR_WEIGHT_TOTAL = Decimal("6")


def _to_clamped_decimal(
    value: Any,
    *,
    field_name: str = "score",
    scale: Literal[10, 100] = 10,
) -> Decimal:
    """Strictly convert int/float/Decimal to a finite Decimal clamped to [0, scale].

    Rejects booleans, strings (including numeric strings), None, NaN, Infinity,
    lists, dicts, and any other unsupported type.
    """
    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a finite number, not bool.")
    if not isinstance(value, (int, float, Decimal)):
        raise ValueError(
            f"{field_name} must be int, float, or Decimal; got {type(value).__name__}."
        )

    decimal_value = value if isinstance(value, Decimal) else Decimal(str(value))
    if not decimal_value.is_finite():
        raise ValueError(f"{field_name} must be finite; got {value!r}.")

    upper = Decimal(scale)
    if decimal_value < MIN_SCORE:
        return MIN_SCORE
    if decimal_value > upper:
        return upper
    return decimal_value


def round_half_up(value: ScoreInput, places: int = 2) -> Decimal:
    """Quantize a finite numeric value using ``Decimal`` ``ROUND_HALF_UP``.

    Args:
        value: Finite ``int``, ``float``, or ``Decimal`` value.
        places: Non-negative number of decimal places (0, 1, 2, ...).

    Returns:
        Quantized ``Decimal``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        raise ValueError(f"value must be int, float, or Decimal; got {type(value).__name__}.")
    if isinstance(places, bool) or not isinstance(places, int) or places < 0:
        raise ValueError(f"places must be a non-negative int; got {places!r}.")

    decimal_value = value if isinstance(value, Decimal) else Decimal(str(value))
    if not decimal_value.is_finite():
        raise ValueError(f"value must be finite; got {value!r}.")

    quantizer = _WHOLE if places == 0 else Decimal(1).scaleb(-places)
    return decimal_value.quantize(quantizer, rounding=ROUND_HALF_UP)


def validate_score(value: Any, *, field_name: str = "score") -> Decimal:
    """Validate, clamp to [0, 10], and quantize an individual score to 2 decimal places."""
    clamped = _to_clamped_decimal(value, field_name=field_name, scale=10)
    return clamped.quantize(_TWO_DP, rounding=ROUND_HALF_UP)


def validate_evaluation_dimensions(
    evaluation: Mapping[str, Any],
    *,
    allow_legacy_4_dim: bool = False,
) -> dict[str, Decimal]:
    """Validate a single evaluation mapping and return canonical 2-decimal ``Decimal`` scores.

    Args:
        evaluation: Mapping containing dimension score keys.
        allow_legacy_4_dim: Explicitly allow legacy 4-dimension evaluations when
            the ``relevance_score`` key is absent. Never inferred from ``0``.

    Returns:
        Dictionary mapping each validated dimension name to a canonical ``Decimal``
        quantized to 2 decimal places (``0.00``-``10.00``).
    """
    if not isinstance(evaluation, Mapping):
        raise ValueError(f"evaluation must be a mapping; got {type(evaluation).__name__}.")

    if allow_legacy_4_dim and "relevance_score" not in evaluation:
        expected_dims: Sequence[str] = LEGACY_SCORING_DIMENSIONS
    else:
        expected_dims = SCORING_DIMENSIONS

    missing = [dim for dim in expected_dims if dim not in evaluation]
    if missing:
        raise ValueError(f"Missing required scoring dimension(s): {', '.join(missing)}.")

    return {dim: validate_score(evaluation[dim], field_name=dim) for dim in expected_dims}


def _validate_uniform_evaluations(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    allow_legacy_4_dim: bool = False,
) -> tuple[tuple[str, ...], list[dict[str, Decimal]]]:
    """Validate all evaluations and enforce one uniform dimension set across the collection."""
    if not evaluations:
        raise ValueError("evaluations must not be empty.")

    validated_list: list[dict[str, Decimal]] = []
    dimension_set: tuple[str, ...] | None = None

    for evaluation in evaluations:
        validated = validate_evaluation_dimensions(
            evaluation,
            allow_legacy_4_dim=allow_legacy_4_dim,
        )
        current_set = tuple(validated.keys())
        if dimension_set is None:
            dimension_set = current_set
        elif current_set != dimension_set:
            raise ValueError(
                "Mixed legacy 4-dimension and 5-dimension evaluations are not allowed "
                "within the same collection."
            )
        validated_list.append(validated)

    assert dimension_set is not None  # Guaranteed because evaluations is non-empty
    return dimension_set, validated_list


def compute_dimension_averages(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    allow_legacy_4_dim: bool = False,
) -> dict[str, Decimal]:
    """Compute per-dimension arithmetic means from canonical 2-decimal scores (2 decimal places).

    Requires every evaluation in ``evaluations`` to share the same dimension set
    (all 4-dim legacy when ``allow_legacy_4_dim=True`` and ``relevance_score`` is
    absent, or all 5-dim). Mixed collections raise ``ValueError``.
    """
    dimension_set, validated_list = _validate_uniform_evaluations(
        evaluations,
        allow_legacy_4_dim=allow_legacy_4_dim,
    )

    count = Decimal(len(validated_list))
    averages: dict[str, Decimal] = {}
    for dim in dimension_set:
        total = sum((item[dim] for item in validated_list), Decimal("0"))
        averages[dim] = (total / count).quantize(_TWO_DP, rounding=ROUND_HALF_UP)

    return averages


def compute_overall_score(
    evaluations: Sequence[Mapping[str, Any]],
    *,
    allow_legacy_4_dim: bool = False,
) -> Decimal:
    """Compute equal-weight overall score from canonical 2-decimal scores (1 decimal place).

    Requires every evaluation in ``evaluations`` to share the same dimension set
    (all 4-dim legacy or all 5-dim). Sums canonical 2-decimal individual scores
    directly (without rounding dimension averages first) and quantizes **once**
    to 1 decimal place using ``ROUND_HALF_UP``.
    """
    dimension_set, validated_list = _validate_uniform_evaluations(
        evaluations,
        allow_legacy_4_dim=allow_legacy_4_dim,
    )

    total = Decimal("0")
    for item in validated_list:
        for dim in dimension_set:
            total += item[dim]

    count = Decimal(len(validated_list) * len(dimension_set))
    return (total / count).quantize(_ONE_DP, rounding=ROUND_HALF_UP)


def get_hire_verdict(overall_score: ScoreInput) -> str:
    """Return the canonical hire verdict for an overall score (0-10 scale).

    Quantizes the score to 1 decimal place (``ROUND_HALF_UP``) before applying
    thresholds so verdict classification always matches the displayed score.
    """
    score = _to_clamped_decimal(overall_score, field_name="overall_score", scale=10).quantize(
        _ONE_DP, rounding=ROUND_HALF_UP
    )
    if score >= VERDICT_STRONG_HIRE_THRESHOLD:
        return "STRONG HIRE"
    if score >= VERDICT_HIRE_THRESHOLD:
        return "HIRE"
    if score >= VERDICT_HOLD_THRESHOLD:
        return "HOLD"
    return "NO HIRE"


def get_score_color(
    score: ScoreInput,
    *,
    scale: Literal[10, 100] = 10,
    places: int = 1,
) -> str:
    """Return the canonical hex color for a score using explicit display precision.

    Args:
        score: Finite ``int``, ``float``, or ``Decimal`` score.
        scale: Score scale (``10`` or ``100``).
        places: Decimal places to quantize to on the native ``scale`` before
            applying thresholds (default ``1``, matching overall interview score):
            - Individual dimensions (0-10): ``scale=10, places=2``
            - Overall interview score (0-10): ``scale=10, places=1``
            - STAR score (0-10): ``scale=10, places=0``
            - Dashboard readiness percentage (0-100): ``scale=100, places=0``
    """
    if scale not in (10, 100):
        raise ValueError(f"scale must be 10 or 100; got {scale!r}.")
    if isinstance(places, bool) or not isinstance(places, int) or places < 0:
        raise ValueError(f"places must be a non-negative int; got {places!r}.")

    clamped = _to_clamped_decimal(score, field_name="score", scale=scale)
    quantizer = _WHOLE if places == 0 else Decimal(1).scaleb(-places)
    display_score = clamped.quantize(quantizer, rounding=ROUND_HALF_UP)

    factor = Decimal("10") if scale == 100 else Decimal("1")
    if display_score >= VERDICT_STRONG_HIRE_THRESHOLD * factor:
        return COLOR_STRONG
    if display_score >= VERDICT_HIRE_THRESHOLD * factor:
        return COLOR_GOOD
    if display_score >= VERDICT_HOLD_THRESHOLD * factor:
        return COLOR_HOLD
    return COLOR_LOW


def compute_star_overall_score(
    situation_score: ScoreInput,
    task_score: ScoreInput,
    action_score: ScoreInput,
    result_score: ScoreInput,
) -> Decimal:
    """Compute the deterministic weighted STAR overall score in [0, 10].

    Validates each component as a canonical 2-decimal score in [0, 10], then
    applies ``(S + T + 2*A + 2*R) / 6`` and quantizes to a whole-number
    ``Decimal`` (``0``-``10``) using ``ROUND_HALF_UP``.
    """
    s = validate_score(situation_score, field_name="situation_score")
    t = validate_score(task_score, field_name="task_score")
    a = validate_score(action_score, field_name="action_score")
    r = validate_score(result_score, field_name="result_score")

    weighted = (
        _STAR_WEIGHT_SITUATION * s
        + _STAR_WEIGHT_TASK * t
        + _STAR_WEIGHT_ACTION * a
        + _STAR_WEIGHT_RESULT * r
    ) / _STAR_WEIGHT_TOTAL
    return weighted.quantize(_WHOLE, rounding=ROUND_HALF_UP)
