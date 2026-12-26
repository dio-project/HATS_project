from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import (
    AssessmentAvailability,
    CrossTimeframeAssessment,
    CrossTimeframeRelationship,
    DimensionAssessment,
    DirectionClass,
    DisagreementSeverity,
    Layer1Assessment,
    Layer1Timeframe,
    MarketDimension,
)
from hats_api.layer1.transitions import (
    Layer1TransitionError,
    Layer1TransitionType,
    propagate_layer1_transitions,
)

START = datetime(2026, 1, 1, tzinfo=UTC)
DIMENSION = MarketDimension.DIRECTION
TIMEFRAME = Layer1Timeframe.MICRO


def dimension_result(
    *,
    candidate=DirectionClass.BULLISH,
    published=DirectionClass.BULLISH,
    probabilities=None,
    abstention_reasons=(),
):
    values = probabilities or {
        "bullish": Decimal("0.8"),
        "bearish": Decimal("0.1"),
        "neutral": Decimal("0.1"),
    }
    ordered = sorted(values.values(), reverse=True)
    return DimensionAssessment(
        dimension=DIMENSION,
        timeframe=TIMEFRAME,
        candidate_class=candidate,
        published_class=published,
        class_probabilities=values,
        confidence=ordered[0],
        candidate_margin=ordered[0] - ordered[1],
        abstention_reasons=abstention_reasons,
    )


def cross_result(
    relationship=CrossTimeframeRelationship.ALIGNED,
    severity=DisagreementSeverity.LOW,
    persistence=0,
):
    return CrossTimeframeAssessment(
        dimension=DIMENSION,
        relationship=relationship,
        severity=severity,
        macro_assessment_id="macro-source",
        intermediate_assessment_id="intermediate-source",
        micro_assessment_id="micro-source",
        disagreement_persistence_bars=persistence,
    )


def assessment(
    assessment_id,
    reference_time,
    *,
    dimensions=(),
    cross_timeframe=(),
    symbol="EURUSD",
    available_at=None,
):
    available = (
        reference_time + timedelta(seconds=5)
        if available_at is None
        else available_at
    )
    return Layer1Assessment(
        assessment_id=assessment_id,
        symbol=symbol,
        reference_time_utc=reference_time,
        available_at_utc=available,
        feature_set_version="feature-set-v1",
        model_bundle_version="bundle-v1",
        availability=(
            AssessmentAvailability.DEGRADED
            if dimensions or cross_timeframe
            else AssessmentAvailability.UNAVAILABLE
        ),
        dimensions=tuple(dimensions),
        cross_timeframe=tuple(cross_timeframe),
    )


def test_newly_published_dimension_emits_classified_event():
    previous = assessment("assessment-001", START)
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        dimensions=(dimension_result(),),
    )
    events = propagate_layer1_transitions(previous, current)

    assert len(events) == 1
    event = events[0]
    assert event.event_type is Layer1TransitionType.CLASSIFIED
    assert event.previous_published_class is None
    assert event.current_published_class is DirectionClass.BULLISH
    assert event.timeframe is TIMEFRAME
    assert event.event_id == "assessment-002:classified:direction:micro"


def test_published_class_change_emits_class_changed_event():
    previous = assessment(
        "assessment-001",
        START,
        dimensions=(dimension_result(),),
    )
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        dimensions=(
            dimension_result(
                candidate=DirectionClass.BEARISH,
                published=DirectionClass.BEARISH,
                probabilities={
                    "bullish": Decimal("0.1"),
                    "bearish": Decimal("0.8"),
                    "neutral": Decimal("0.1"),
                },
            ),
        ),
    )
    events = propagate_layer1_transitions(previous, current)
    assert len(events) == 1
    assert events[0].event_type is Layer1TransitionType.CLASS_CHANGED
    assert events[0].previous_published_class is DirectionClass.BULLISH
    assert events[0].current_published_class is DirectionClass.BEARISH


def test_explicit_abstention_emits_abstained_event():
    previous = assessment(
        "assessment-001",
        START,
        dimensions=(dimension_result(),),
    )
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        dimensions=(
            dimension_result(
                candidate=DirectionClass.BULLISH,
                published=None,
                abstention_reasons=("low_confidence",),
            ),
        ),
    )
    events = propagate_layer1_transitions(previous, current)
    assert len(events) == 1
    assert events[0].event_type is Layer1TransitionType.ABSTAINED
    assert events[0].current_published_class is None


def test_candidate_only_change_does_not_emit_published_transition():
    previous = assessment(
        "assessment-001",
        START,
        dimensions=(dimension_result(),),
    )
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        dimensions=(
            dimension_result(
                candidate=DirectionClass.BEARISH,
                published=DirectionClass.BULLISH,
                probabilities={
                    "bullish": Decimal("0.3"),
                    "bearish": Decimal("0.6"),
                    "neutral": Decimal("0.1"),
                },
            ),
        ),
    )
    assert propagate_layer1_transitions(previous, current) == ()


def test_missing_current_dimension_is_not_misinterpreted_as_abstention():
    previous = assessment(
        "assessment-001",
        START,
        dimensions=(dimension_result(),),
    )
    current = assessment("assessment-002", START + timedelta(hours=1))
    assert propagate_layer1_transitions(previous, current) == ()


def test_cross_timeframe_relationship_change_emits_provenance_event():
    previous = assessment(
        "assessment-001",
        START,
        cross_timeframe=(cross_result(),),
    )
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        cross_timeframe=(
            cross_result(
                CrossTimeframeRelationship.CONFLICTING,
                DisagreementSeverity.HIGH,
                2,
            ),
        ),
    )
    events = propagate_layer1_transitions(previous, current)
    assert len(events) == 1
    event = events[0]
    assert event.event_type is Layer1TransitionType.CROSS_TIMEFRAME_RELATIONSHIP_CHANGED
    assert event.timeframe is None
    assert event.previous_relationship is CrossTimeframeRelationship.ALIGNED
    assert event.current_relationship is CrossTimeframeRelationship.CONFLICTING
    assert event.cross_timeframe_source_ids == (
        "macro-source",
        "intermediate-source",
        "micro-source",
    )


def test_cross_timeframe_initialization_recovery_and_insufficient_transitions():
    initial = assessment(
        "assessment-001",
        START,
        cross_timeframe=(
            cross_result(CrossTimeframeRelationship.PARTIALLY_ALIGNED, DisagreementSeverity.MODERATE),
        ),
    )
    empty = assessment("assessment-000", START - timedelta(hours=1))
    initialized = propagate_layer1_transitions(empty, initial)
    assert initialized[0].event_type is Layer1TransitionType.CROSS_TIMEFRAME_INITIALIZED

    insufficient = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        cross_timeframe=(
            cross_result(CrossTimeframeRelationship.INSUFFICIENT_DATA, None),
        ),
    )
    lost = propagate_layer1_transitions(initial, insufficient)
    assert lost[0].event_type is Layer1TransitionType.CROSS_TIMEFRAME_INSUFFICIENT

    recovered = assessment(
        "assessment-003",
        START + timedelta(hours=2),
        cross_timeframe=(cross_result(),),
    )
    restored = propagate_layer1_transitions(insufficient, recovered)
    assert restored[0].event_type is Layer1TransitionType.CROSS_TIMEFRAME_RECOVERED


def test_cross_timeframe_severity_and_persistence_changes_are_distinct():
    previous = assessment(
        "assessment-001",
        START,
        cross_timeframe=(
            cross_result(
                CrossTimeframeRelationship.PARTIALLY_ALIGNED,
                DisagreementSeverity.MODERATE,
                1,
            ),
        ),
    )
    severity_changed = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        cross_timeframe=(
            cross_result(
                CrossTimeframeRelationship.PARTIALLY_ALIGNED,
                DisagreementSeverity.HIGH,
                1,
            ),
        ),
    )
    persistence_changed = assessment(
        "assessment-003",
        START + timedelta(hours=2),
        cross_timeframe=(
            cross_result(
                CrossTimeframeRelationship.PARTIALLY_ALIGNED,
                DisagreementSeverity.HIGH,
                2,
            ),
        ),
    )
    first = propagate_layer1_transitions(previous, severity_changed)
    second = propagate_layer1_transitions(severity_changed, persistence_changed)
    assert first[0].event_type is Layer1TransitionType.CROSS_TIMEFRAME_SEVERITY_CHANGED
    assert second[0].event_type is Layer1TransitionType.DISAGREEMENT_PERSISTENCE_CHANGED
    assert second[0].disagreement_persistence_bars == 2


def test_transition_event_ids_are_deterministic_for_idempotent_replay():
    previous = assessment("assessment-001", START)
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        dimensions=(dimension_result(),),
    )
    first = propagate_layer1_transitions(previous, current)
    replay = propagate_layer1_transitions(previous, current)
    assert first == replay
    assert first[0].event_id == replay[0].event_id


def test_transition_propagation_rejects_symbol_or_reference_order_mismatch():
    previous = assessment("assessment-001", START)
    wrong_symbol = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        symbol="GBPUSD",
    )
    with pytest.raises(Layer1TransitionError, match="symbols must match"):
        propagate_layer1_transitions(previous, wrong_symbol)

    out_of_order = assessment("assessment-003", START)
    with pytest.raises(Layer1TransitionError, match="must follow"):
        propagate_layer1_transitions(previous, out_of_order)


def test_transition_propagation_rejects_non_monotonic_availability():
    previous = assessment(
        "assessment-001",
        START,
        available_at=START + timedelta(minutes=10),
    )
    current = assessment(
        "assessment-002",
        START + timedelta(minutes=1),
        available_at=START + timedelta(minutes=2),
    )
    with pytest.raises(Layer1TransitionError, match="availability cannot precede"):
        propagate_layer1_transitions(previous, current)
