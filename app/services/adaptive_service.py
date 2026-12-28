"""Pure adaptive difficulty and competency-slot planning helpers.

This module has zero side effects: it never accesses the database, never calls
Gemini, and never reads Streamlit session state. Callers must supply already
filtered genuine Gemini evaluation scores ordered newest-first.

Terminology note: ``competency`` refers to the six interview question domains in
``app.data.question_bank.COMPETENCIES`` (e.g., ``fundamentals``, ``system_design``),
which are distinct from the five numeric evaluation scoring dimensions.
"""

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from app.constants import DIFFICULTY_LEVELS, INTERVIEW_LENGTH_OPTIONS
from app.data.question_bank import COMPETENCIES
from app.services.scoring_service import ScoreInput, validate_score

MIN_EVALUATIONS_FOR_ADAPTATION = 3
ADAPT_UP_THRESHOLD = Decimal("8.0")
ADAPT_HOLD_THRESHOLD = Decimal("5.0")


@dataclass(frozen=True)
class CompetencySlot:
    """One planned interview question slot with assigned competency and difficulty."""

    slot_index: int
    competency: str
    difficulty: str


def validate_difficulty(difficulty: str) -> str:
    """Validate and normalize a difficulty label against ``DIFFICULTY_LEVELS``."""
    if not isinstance(difficulty, str):
        raise ValueError(f"difficulty must be a string; got {type(difficulty).__name__}.")
    raw = difficulty.strip().lower()
    for level in DIFFICULTY_LEVELS:
        if raw == level.lower():
            return level
    raise ValueError(
        f"Unsupported difficulty: {difficulty!r}. Expected one of {DIFFICULTY_LEVELS}."
    )


def validate_question_count(question_count: int) -> int:
    """Validate requested interview length against ``INTERVIEW_LENGTH_OPTIONS``."""
    if (
        isinstance(question_count, bool)
        or not isinstance(question_count, int)
        or question_count not in INTERVIEW_LENGTH_OPTIONS
    ):
        raise ValueError(
            f"Unsupported question_count: {question_count!r}. "
            f"Expected one of {INTERVIEW_LENGTH_OPTIONS}."
        )
    return question_count


def _validate_recent_scores(
    recent_scores: Sequence[ScoreInput] | None,
) -> list[Decimal]:
    """Validate a sequence of genuine evaluation scores as canonical 2-decimal Decimals."""
    if recent_scores is None:
        return []
    if isinstance(recent_scores, (str, bytes)) or not isinstance(recent_scores, Sequence):
        raise ValueError(
            f"recent_scores must be a sequence of numbers or None; "
            f"got {type(recent_scores).__name__}."
        )
    return [
        validate_score(score, field_name=f"recent_scores[{idx}]")
        for idx, score in enumerate(recent_scores)
    ]


def compute_adapted_difficulty(
    base_difficulty: str,
    recent_scores: Sequence[ScoreInput] | None = None,
    *,
    min_evaluations: int = MIN_EVALUATIONS_FOR_ADAPTATION,
) -> str:
    """Compute adapted difficulty for one question competency from genuine scores.

    Rules (using the newest ``min_evaluations`` scores):
    - Fewer than ``min_evaluations`` genuine evaluations: retain ``base_difficulty``.
    - Mean ``>= 8.0``: increase by one difficulty level (capped at ``Advanced``).
    - ``5.0 <= mean < 8.0``: maintain ``base_difficulty``.
    - Mean ``< 5.0``: decrease by one difficulty level (floored at ``Beginner``).

    Thresholds are checked via exact ``Decimal`` multiplication (``total`` vs
    ``threshold * count``) to avoid repeating-decimal rounding artifacts near
    boundaries such as ``7.99`` vs ``8.0``.
    """
    canonical_base = validate_difficulty(base_difficulty)
    if isinstance(min_evaluations, bool) or not isinstance(min_evaluations, int) or min_evaluations <= 0:
        raise ValueError(
            f"min_evaluations must be a positive integer; got {min_evaluations!r}."
        )

    validated = _validate_recent_scores(recent_scores)
    if len(validated) < min_evaluations:
        return canonical_base

    window = validated[:min_evaluations]
    count_dec = Decimal(len(window))
    total = sum(window, Decimal("0"))

    base_idx = DIFFICULTY_LEVELS.index(canonical_base)
    if total >= ADAPT_UP_THRESHOLD * count_dec:
        return DIFFICULTY_LEVELS[min(base_idx + 1, len(DIFFICULTY_LEVELS) - 1)]
    if total >= ADAPT_HOLD_THRESHOLD * count_dec:
        return canonical_base
    return DIFFICULTY_LEVELS[max(base_idx - 1, 0)]


def adapt_difficulties_by_competency(
    base_difficulty: str,
    recent_scores_by_competency: Mapping[str, Sequence[ScoreInput]] | None = None,
    *,
    competencies: Sequence[str] = COMPETENCIES,
    min_evaluations: int = MIN_EVALUATIONS_FOR_ADAPTATION,
) -> dict[str, str]:
    """Compute independent adapted difficulties for each question competency."""
    canonical_base = validate_difficulty(base_difficulty)
    comp_list = _validate_competencies(competencies)
    scores_map = recent_scores_by_competency if recent_scores_by_competency is not None else {}
    if not isinstance(scores_map, Mapping):
        raise ValueError(
            f"recent_scores_by_competency must be a mapping or None; "
            f"got {type(scores_map).__name__}."
        )

    return {
        comp: compute_adapted_difficulty(
            canonical_base,
            scores_map.get(comp),
            min_evaluations=min_evaluations,
        )
        for comp in comp_list
    }


def _validate_competencies(competencies: Sequence[str]) -> list[str]:
    if isinstance(competencies, (str, bytes)) or not isinstance(competencies, Sequence):
        raise ValueError(
            f"competencies must be a non-empty sequence of strings; "
            f"got {type(competencies).__name__}."
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for idx, comp in enumerate(competencies):
        if not isinstance(comp, str) or not comp.strip():
            raise ValueError(f"competencies[{idx}] must be a non-blank string.")
        norm = comp.strip()
        if norm in seen:
            raise ValueError(f"Duplicate competency in competencies: {norm!r}.")
        seen.add(norm)
        cleaned.append(norm)
    if not cleaned:
        raise ValueError("competencies must not be empty.")
    return cleaned


def plan_competency_slots(
    question_count: int,
    base_difficulty: str,
    *,
    recent_scores_by_competency: Mapping[str, Sequence[ScoreInput]] | None = None,
    competency_difficulties: Mapping[str, str] | None = None,
    seed: int | None = None,
    competency_order: Sequence[str] | None = None,
    competencies: Sequence[str] = COMPETENCIES,
    min_evaluations: int = MIN_EVALUATIONS_FOR_ADAPTATION,
) -> list[CompetencySlot]:
    """Build a balanced round-robin plan of ``(slot_index, competency, difficulty)``.

    Distributes ``question_count`` (``5``, ``10``, or ``15``) as evenly as possible
    across ``competencies`` (6 by default):
    - ``5``: 5 distinct competencies (1 each).
    - ``10``: all 6 competencies (four get 2, two get 1).
    - ``15``: all 6 competencies (three get 3, three get 2).

    Pass ``seed`` or an explicit ``competency_order`` for deterministic
    reproducibility; when neither is supplied, ``SystemRandom`` shuffles each
    round-robin pass so no competency is systematically favored.
    """
    validated_count = validate_question_count(question_count)
    canonical_base = validate_difficulty(base_difficulty)
    comp_list = _validate_competencies(competencies)

    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError(f"seed must be an int or None; got {type(seed).__name__}.")

    difficulty_map = adapt_difficulties_by_competency(
        canonical_base,
        recent_scores_by_competency,
        competencies=comp_list,
        min_evaluations=min_evaluations,
    )
    if competency_difficulties is not None:
        if not isinstance(competency_difficulties, Mapping):
            raise ValueError(
                f"competency_difficulties must be a mapping or None; "
                f"got {type(competency_difficulties).__name__}."
            )
        for comp, diff in competency_difficulties.items():
            if comp in difficulty_map:
                difficulty_map[comp] = validate_difficulty(diff)

    explicit_order: list[str] | None = None
    if competency_order is not None:
        explicit_order = _validate_competencies(competency_order)
        if set(explicit_order) != set(comp_list):
            raise ValueError(
                "competency_order must contain the exact same competencies as competencies."
            )

    chooser = random.Random(seed) if seed is not None else random.SystemRandom()

    planned_competencies: list[str] = []
    while len(planned_competencies) < validated_count:
        if explicit_order is not None:
            pass_order = list(explicit_order)
        else:
            pass_order = list(comp_list)
            chooser.shuffle(pass_order)
            # Avoid immediate consecutive repeat across round-robin pass boundaries.
            if (
                planned_competencies
                and len(pass_order) > 1
                and pass_order[0] == planned_competencies[-1]
            ):
                pass_order[0], pass_order[1] = pass_order[1], pass_order[0]

        for comp in pass_order:
            if len(planned_competencies) >= validated_count:
                break
            planned_competencies.append(comp)

    return [
        CompetencySlot(
            slot_index=idx,
            competency=comp,
            difficulty=difficulty_map[comp],
        )
        for idx, comp in enumerate(planned_competencies)
    ]
