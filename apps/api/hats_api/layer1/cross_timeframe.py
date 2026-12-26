"""Hierarchical, freshness-aware Layer 1 cross-timeframe assessment."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from types import MappingProxyType

from hats_api.layer1.contracts import (
    AssessmentAvailability,
    CrossTimeframeAssessment,
    CrossTimeframeRelationship,
    DimensionAssessment,
    DisagreementSeverity,
    Layer1Assessment,
    Layer1Timeframe,
    MarketDimension,
)


class CrossTimeframeEngineError(ValueError):
    """Raised when cross-timeframe inputs or policy violate the alignment contract."""


@dataclass(frozen=True, slots=True)
class CrossTimeframePolicy:
    """Empirically selected freshness limits and evaluation cadence.

    No age thresholds are hard-coded. Callers must supply a maximum reference
    age for each analytical timeframe and the cadence of cross-timeframe
    evaluations so that disagreement persistence can be counted safely.
    """

    max_reference_age: Mapping[Layer1Timeframe, timedelta]
    evaluation_interval: timedelta

    def __post_init__(self) -> None:
        ages = dict(self.max_reference_age)
        expected = set(Layer1Timeframe)
        if set(ages) != expected:
            raise CrossTimeframeEngineError(
                "max_reference_age must define Macro, Intermediate, and Micro"
            )
        if any(
            not isinstance(age, timedelta) or age < timedelta(0)
            for age in ages.values()
        ):
            raise CrossTimeframeEngineError(
                "reference-age limits must be non-negative timedeltas"
            )
        if (
            not isinstance(self.evaluation_interval, timedelta)
            or self.evaluation_interval <= timedelta(0)
        ):
            raise CrossTimeframeEngineError(
                "evaluation_interval must be a positive timedelta"
            )
        object.__setattr__(self, "max_reference_age", MappingProxyType(ages))


@dataclass(frozen=True, slots=True)
class CrossTimeframeHistoryEntry:
    """One prior completed cross-timeframe result for a single symbol/dimension."""

    symbol: str
    reference_time_utc: datetime
    assessment: CrossTimeframeAssessment

    def __post_init__(self) -> None:
        normalized_symbol = _normalize_symbol(self.symbol)
        reference = _utc(self.reference_time_utc, "history reference time")
        if not isinstance(self.assessment, CrossTimeframeAssessment):
            raise CrossTimeframeEngineError(
                "history assessment must be CrossTimeframeAssessment"
            )
        object.__setattr__(self, "symbol", normalized_symbol)
        object.__setattr__(self, "reference_time_utc", reference)


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise CrossTimeframeEngineError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _normalize_symbol(value: str) -> str:
    if not isinstance(value, str):
        raise CrossTimeframeEngineError("symbol must be a string")
    symbol = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9._-]{3,20}", symbol):
        raise CrossTimeframeEngineError("symbol must be a normalized instrument identifier")
    return symbol


def _select_latest_eligible(
    assessments: Sequence[Layer1Assessment],
    *,
    symbol: str,
    dimension: MarketDimension,
    timeframe: Layer1Timeframe,
    target_reference_time: datetime,
    evaluation_time: datetime,
    max_reference_age: timedelta,
) -> tuple[Layer1Assessment, DimensionAssessment] | None:
    eligible: list[tuple[Layer1Assessment, DimensionAssessment]] = []
    for assessment in assessments:
        if not isinstance(assessment, Layer1Assessment):
            raise CrossTimeframeEngineError(
                "assessments must contain only Layer1Assessment instances"
            )
        if assessment.symbol != symbol:
            continue
        if assessment.availability is AssessmentAvailability.UNAVAILABLE:
            continue
        if assessment.reference_time_utc > target_reference_time:
            continue
        if target_reference_time - assessment.reference_time_utc > max_reference_age:
            continue
        if assessment.available_at_utc > evaluation_time:
            continue

        dimension_result = next(
            (
                item for item in assessment.dimensions
                if item.dimension is dimension and item.timeframe is timeframe
            ),
            None,
        )
        if dimension_result is None or dimension_result.published_class is None:
            continue
        eligible.append((assessment, dimension_result))

    if not eligible:
        return None
    return max(
        eligible,
        key=lambda item: (
            item[0].reference_time_utc,
            item[0].available_at_utc,
            item[0].assessment_id,
        ),
    )


def _relationship_and_severity(
    macro_class,
    intermediate_class,
    micro_class,
) -> tuple[CrossTimeframeRelationship, DisagreementSeverity]:
    if macro_class == intermediate_class == micro_class:
        return (
            CrossTimeframeRelationship.ALIGNED,
            DisagreementSeverity.LOW,
        )
    if macro_class == intermediate_class:
        return (
            CrossTimeframeRelationship.PARTIALLY_ALIGNED,
            DisagreementSeverity.MODERATE,
        )
    if macro_class == micro_class:
        return (
            CrossTimeframeRelationship.PARTIALLY_ALIGNED,
            DisagreementSeverity.HIGH,
        )
    if intermediate_class == micro_class:
        return (
            CrossTimeframeRelationship.CONFLICTING,
            DisagreementSeverity.HIGH,
        )
    return (
        CrossTimeframeRelationship.CONFLICTING,
        DisagreementSeverity.CRITICAL,
    )


def _validate_history(
    history: Sequence[CrossTimeframeHistoryEntry],
    *,
    symbol: str,
    dimension: MarketDimension,
    target_reference_time: datetime,
) -> tuple[CrossTimeframeHistoryEntry, ...]:
    ordered = tuple(history)
    previous: datetime | None = None
    for entry in ordered:
        if not isinstance(entry, CrossTimeframeHistoryEntry):
            raise CrossTimeframeEngineError(
                "history must contain only CrossTimeframeHistoryEntry instances"
            )
        if entry.symbol != symbol:
            raise CrossTimeframeEngineError("history symbol does not match current assessment")
        if entry.assessment.dimension is not dimension:
            raise CrossTimeframeEngineError(
                "history dimension does not match current assessment"
            )
        if entry.reference_time_utc >= target_reference_time:
            raise CrossTimeframeEngineError(
                "history reference times must precede the current reference time"
            )
        if previous is not None and entry.reference_time_utc <= previous:
            raise CrossTimeframeEngineError(
                "history reference times must be strictly increasing"
            )
        previous = entry.reference_time_utc
    return ordered


def _disagreement_persistence(
    relationship: CrossTimeframeRelationship,
    history: Sequence[CrossTimeframeHistoryEntry],
    *,
    target_reference_time: datetime,
    evaluation_interval: timedelta,
) -> int:
    if relationship in {
        CrossTimeframeRelationship.ALIGNED,
        CrossTimeframeRelationship.INSUFFICIENT_DATA,
    }:
        return 0

    persistence = 1
    expected_time = target_reference_time - evaluation_interval
    for entry in reversed(history):
        if entry.reference_time_utc != expected_time:
            break
        if entry.assessment.relationship in {
            CrossTimeframeRelationship.ALIGNED,
            CrossTimeframeRelationship.INSUFFICIENT_DATA,
        }:
            break
        persistence += 1
        expected_time -= evaluation_interval
    return persistence


def calculate_cross_timeframe_assessment(
    *,
    symbol: str,
    dimension: MarketDimension,
    target_reference_time_utc: datetime,
    evaluation_time_utc: datetime,
    assessments: Sequence[Layer1Assessment],
    policy: CrossTimeframePolicy,
    history: Sequence[CrossTimeframeHistoryEntry] = (),
) -> CrossTimeframeAssessment:
    """Compare the latest eligible Macro/Intermediate/Micro outputs.

    Eligibility is checked before recency selection. Future-reference,
    unavailable, unpublished, stale, and not-yet-available assessments are
    ignored; no interpolation, forward-fill, backdating, or majority-vote class
    is produced. Macro establishes broad context, Intermediate challenges or
    supports it, and Micro is treated as a short-horizon warning.
    """
    normalized_symbol = _normalize_symbol(symbol)
    if not isinstance(dimension, MarketDimension):
        raise CrossTimeframeEngineError("dimension must be a MarketDimension")
    if not isinstance(policy, CrossTimeframePolicy):
        raise CrossTimeframeEngineError("policy must be a CrossTimeframePolicy")

    target_reference = _utc(target_reference_time_utc, "target reference time")
    evaluation_time = _utc(evaluation_time_utc, "evaluation time")
    if target_reference > evaluation_time:
        raise CrossTimeframeEngineError(
            "target reference time cannot be after evaluation time"
        )

    ordered_history = _validate_history(
        history,
        symbol=normalized_symbol,
        dimension=dimension,
        target_reference_time=target_reference,
    )

    selected = {
        timeframe: _select_latest_eligible(
            assessments,
            symbol=normalized_symbol,
            dimension=dimension,
            timeframe=timeframe,
            target_reference_time=target_reference,
            evaluation_time=evaluation_time,
            max_reference_age=policy.max_reference_age[timeframe],
        )
        for timeframe in Layer1Timeframe
    }

    macro = selected[Layer1Timeframe.MACRO]
    intermediate = selected[Layer1Timeframe.INTERMEDIATE]
    micro = selected[Layer1Timeframe.MICRO]

    assessment_ids = {
        timeframe: selected_item[0].assessment_id if selected_item else None
        for timeframe, selected_item in selected.items()
    }

    if macro is None or intermediate is None or micro is None:
        return CrossTimeframeAssessment(
            dimension=dimension,
            relationship=CrossTimeframeRelationship.INSUFFICIENT_DATA,
            severity=None,
            macro_assessment_id=assessment_ids[Layer1Timeframe.MACRO],
            intermediate_assessment_id=assessment_ids[Layer1Timeframe.INTERMEDIATE],
            micro_assessment_id=assessment_ids[Layer1Timeframe.MICRO],
            disagreement_persistence_bars=0,
        )

    relationship, severity = _relationship_and_severity(
        macro[1].published_class,
        intermediate[1].published_class,
        micro[1].published_class,
    )
    persistence = _disagreement_persistence(
        relationship,
        ordered_history,
        target_reference_time=target_reference,
        evaluation_interval=policy.evaluation_interval,
    )
    return CrossTimeframeAssessment(
        dimension=dimension,
        relationship=relationship,
        severity=severity,
        macro_assessment_id=assessment_ids[Layer1Timeframe.MACRO],
        intermediate_assessment_id=assessment_ids[Layer1Timeframe.INTERMEDIATE],
        micro_assessment_id=assessment_ids[Layer1Timeframe.MICRO],
        disagreement_persistence_bars=persistence,
    )
