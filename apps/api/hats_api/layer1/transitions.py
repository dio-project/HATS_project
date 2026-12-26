"""Deterministic transition events derived from immutable Layer 1 assessments."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum

from hats_api.layer1.contracts import (
    CrossTimeframeAssessment,
    CrossTimeframeRelationship,
    DimensionAssessment,
    DimensionClass,
    DisagreementSeverity,
    Layer1Assessment,
    Layer1Timeframe,
    MarketDimension,
)


class Layer1TransitionError(ValueError):
    """Raised when assessment history is invalid for live transition propagation."""


class Layer1TransitionType(StrEnum):
    CLASSIFIED = "classified"
    CLASS_CHANGED = "class_changed"
    ABSTAINED = "abstained"
    CROSS_TIMEFRAME_INITIALIZED = "cross_timeframe_initialized"
    CROSS_TIMEFRAME_RECOVERED = "cross_timeframe_recovered"
    CROSS_TIMEFRAME_INSUFFICIENT = "cross_timeframe_insufficient"
    CROSS_TIMEFRAME_RELATIONSHIP_CHANGED = "cross_timeframe_relationship_changed"
    CROSS_TIMEFRAME_SEVERITY_CHANGED = "cross_timeframe_severity_changed"
    DISAGREEMENT_PERSISTENCE_CHANGED = "disagreement_persistence_changed"


@dataclass(frozen=True, slots=True)
class Layer1TransitionEvent:
    """Immutable transition event with deterministic idempotency key."""

    event_id: str
    symbol: str
    event_type: Layer1TransitionType
    dimension: MarketDimension
    timeframe: Layer1Timeframe | None
    previous_assessment_id: str
    current_assessment_id: str
    reference_time_utc: datetime
    available_at_utc: datetime
    previous_candidate_class: DimensionClass | None = None
    current_candidate_class: DimensionClass | None = None
    previous_published_class: DimensionClass | None = None
    current_published_class: DimensionClass | None = None
    previous_relationship: CrossTimeframeRelationship | None = None
    current_relationship: CrossTimeframeRelationship | None = None
    previous_severity: DisagreementSeverity | None = None
    current_severity: DisagreementSeverity | None = None
    disagreement_persistence_bars: int | None = None
    cross_timeframe_source_ids: tuple[str | None, str | None, str | None] | None = None

    def __post_init__(self) -> None:
        if not self.event_id or not self.symbol:
            raise Layer1TransitionError("event ID and symbol must be non-empty")
        if not isinstance(self.event_type, Layer1TransitionType):
            raise Layer1TransitionError("event_type must be a Layer1TransitionType")
        if not isinstance(self.dimension, MarketDimension):
            raise Layer1TransitionError("dimension must be a MarketDimension")
        if self.timeframe is not None and not isinstance(self.timeframe, Layer1Timeframe):
            raise Layer1TransitionError("timeframe must be a Layer1Timeframe or None")
        for field in ("reference_time_utc", "available_at_utc"):
            value = getattr(self, field)
            if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
                raise Layer1TransitionError(f"{field} must be timezone-aware")
            object.__setattr__(self, field, value.astimezone(UTC))
        if self.available_at_utc < self.reference_time_utc:
            raise Layer1TransitionError("event availability cannot precede its reference time")


def _dimension_map(
    assessment: Layer1Assessment,
) -> dict[tuple[MarketDimension, Layer1Timeframe], DimensionAssessment]:
    return {
        (item.dimension, item.timeframe): item
        for item in assessment.dimensions
    }


def _cross_timeframe_map(
    assessment: Layer1Assessment,
) -> dict[MarketDimension, CrossTimeframeAssessment]:
    return {item.dimension: item for item in assessment.cross_timeframe}


def _event_id(
    assessment_id: str,
    event_type: Layer1TransitionType,
    dimension: MarketDimension,
    timeframe: Layer1Timeframe | None,
) -> str:
    timeframe_key = timeframe.value if timeframe is not None else "cross"
    return f"{assessment_id}:{event_type.value}:{dimension.value}:{timeframe_key}"


def _dimension_transition(
    previous: DimensionAssessment | None,
    current: DimensionAssessment,
) -> Layer1TransitionType | None:
    previous_class = previous.published_class if previous is not None else None
    current_class = current.published_class
    if previous_class is None and current_class is not None:
        return Layer1TransitionType.CLASSIFIED
    if previous_class is not None and current_class is None:
        return Layer1TransitionType.ABSTAINED
    if previous_class is not None and current_class is not None and previous_class != current_class:
        return Layer1TransitionType.CLASS_CHANGED
    return None


def _cross_transition(
    previous: CrossTimeframeAssessment | None,
    current: CrossTimeframeAssessment,
) -> Layer1TransitionType | None:
    if previous is None:
        if current.relationship is not CrossTimeframeRelationship.INSUFFICIENT_DATA:
            return Layer1TransitionType.CROSS_TIMEFRAME_INITIALIZED
        return None
    previous_relationship = previous.relationship
    current_relationship = current.relationship
    if (
        previous_relationship is CrossTimeframeRelationship.INSUFFICIENT_DATA
        and current_relationship is not CrossTimeframeRelationship.INSUFFICIENT_DATA
    ):
        return Layer1TransitionType.CROSS_TIMEFRAME_RECOVERED
    if (
        previous_relationship is not CrossTimeframeRelationship.INSUFFICIENT_DATA
        and current_relationship is CrossTimeframeRelationship.INSUFFICIENT_DATA
    ):
        return Layer1TransitionType.CROSS_TIMEFRAME_INSUFFICIENT
    if previous_relationship != current_relationship:
        return Layer1TransitionType.CROSS_TIMEFRAME_RELATIONSHIP_CHANGED
    if previous.severity != current.severity:
        return Layer1TransitionType.CROSS_TIMEFRAME_SEVERITY_CHANGED
    if (
        previous.disagreement_persistence_bars
        != current.disagreement_persistence_bars
    ):
        return Layer1TransitionType.DISAGREEMENT_PERSISTENCE_CHANGED
    return None


def propagate_layer1_transitions(
    previous: Layer1Assessment,
    current: Layer1Assessment,
) -> tuple[Layer1TransitionEvent, ...]:
    """Emit only published-class and cross-timeframe state transitions.

    Candidate-only changes do not generate events. Missing current dimension
    outputs are not treated as abstentions; an explicit DimensionAssessment
    with no published class is required to emit an ABSTAINED event.
    """
    if not isinstance(previous, Layer1Assessment) or not isinstance(
        current, Layer1Assessment
    ):
        raise Layer1TransitionError(
            "previous and current must be Layer1Assessment instances"
        )
    if previous.symbol != current.symbol:
        raise Layer1TransitionError("assessment symbols must match")
    if current.reference_time_utc <= previous.reference_time_utc:
        raise Layer1TransitionError("current reference time must follow previous reference time")
    if current.available_at_utc < previous.available_at_utc:
        raise Layer1TransitionError(
            "current assessment availability cannot precede previous availability"
        )

    previous_dimensions = _dimension_map(previous)
    current_dimensions = _dimension_map(current)
    events: list[Layer1TransitionEvent] = []

    for key in sorted(
        current_dimensions,
        key=lambda item: (item[0].value, item[1].value),
    ):
        current_result = current_dimensions[key]
        previous_result = previous_dimensions.get(key)
        transition = _dimension_transition(previous_result, current_result)
        if transition is None:
            continue
        dimension, timeframe = key
        events.append(
            Layer1TransitionEvent(
                event_id=_event_id(
                    current.assessment_id,
                    transition,
                    dimension,
                    timeframe,
                ),
                symbol=current.symbol,
                event_type=transition,
                dimension=dimension,
                timeframe=timeframe,
                previous_assessment_id=previous.assessment_id,
                current_assessment_id=current.assessment_id,
                reference_time_utc=current.reference_time_utc,
                available_at_utc=current.available_at_utc,
                previous_candidate_class=(
                    previous_result.candidate_class if previous_result else None
                ),
                current_candidate_class=current_result.candidate_class,
                previous_published_class=(
                    previous_result.published_class if previous_result else None
                ),
                current_published_class=current_result.published_class,
            )
        )

    previous_cross = _cross_timeframe_map(previous)
    current_cross = _cross_timeframe_map(current)
    for dimension in sorted(current_cross, key=lambda item: item.value):
        current_result = current_cross[dimension]
        previous_result = previous_cross.get(dimension)
        transition = _cross_transition(previous_result, current_result)
        if transition is None:
            continue
        events.append(
            Layer1TransitionEvent(
                event_id=_event_id(
                    current.assessment_id,
                    transition,
                    dimension,
                    None,
                ),
                symbol=current.symbol,
                event_type=transition,
                dimension=dimension,
                timeframe=None,
                previous_assessment_id=previous.assessment_id,
                current_assessment_id=current.assessment_id,
                reference_time_utc=current.reference_time_utc,
                available_at_utc=current.available_at_utc,
                previous_relationship=(
                    previous_result.relationship if previous_result else None
                ),
                current_relationship=current_result.relationship,
                previous_severity=(
                    previous_result.severity if previous_result else None
                ),
                current_severity=current_result.severity,
                disagreement_persistence_bars=(
                    current_result.disagreement_persistence_bars
                ),
                cross_timeframe_source_ids=(
                    current_result.macro_assessment_id,
                    current_result.intermediate_assessment_id,
                    current_result.micro_assessment_id,
                ),
            )
        )

    return tuple(events)
