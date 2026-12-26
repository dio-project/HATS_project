from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import (
    AssessmentAvailability,
    DimensionAssessment,
    DirectionClass,
    Layer1Assessment,
    Layer1Timeframe,
    MarketDimension,
)
from hats_api.layer1.persistence import (
    Layer1AssessmentNotFound,
    Layer1AssessmentStore,
    Layer1PersistenceConflict,
    Layer1PersistenceError,
)
from hats_api.layer1.transitions import (
    Layer1TransitionEvent,
    Layer1TransitionType,
    propagate_layer1_transitions,
)
from hats_api.storage import ConfigStore

START = datetime(2026, 1, 1, tzinfo=UTC)
DIMENSION = MarketDimension.DIRECTION
TIMEFRAME = Layer1Timeframe.MICRO


@pytest.fixture
def assessment_store():
    config_store = ConfigStore("sqlite:///:memory:")
    config_store.initialize()
    store = Layer1AssessmentStore(config_store)
    yield store
    config_store.engine.dispose()


def dimension_result(
    *,
    candidate=DirectionClass.BULLISH,
    published=DirectionClass.BULLISH,
):
    probabilities = (
        {
            "bullish": Decimal("0.8"),
            "bearish": Decimal("0.1"),
            "neutral": Decimal("0.1"),
        }
        if candidate is DirectionClass.BULLISH
        else {
            "bullish": Decimal("0.1"),
            "bearish": Decimal("0.8"),
            "neutral": Decimal("0.1"),
        }
    )
    return DimensionAssessment(
        dimension=DIMENSION,
        timeframe=TIMEFRAME,
        candidate_class=candidate,
        published_class=published,
        class_probabilities=probabilities,
        confidence=Decimal("0.8"),
        candidate_margin=Decimal("0.7"),
        abstention_reasons=("low_confidence",) if published is None else (),
    )


def assessment(
    assessment_id,
    reference_time,
    *,
    published=DirectionClass.BULLISH,
    symbol="EURUSD",
    availability=AssessmentAvailability.DEGRADED,
    available_at=None,
):
    dimensions = (
        (
            dimension_result(
                candidate=published or DirectionClass.BULLISH,
                published=published,
            ),
        )
        if availability is not AssessmentAvailability.UNAVAILABLE
        else ()
    )
    return Layer1Assessment(
        assessment_id=assessment_id,
        symbol=symbol,
        reference_time_utc=reference_time,
        available_at_utc=(
            reference_time + timedelta(seconds=5)
            if available_at is None
            else available_at
        ),
        feature_set_version="feature-set-v1",
        model_bundle_version="bundle-v1",
        availability=availability,
        dimensions=dimensions,
    )


def test_assessment_persistence_is_idempotent_and_immutable(assessment_store):
    value = assessment("assessment-001", START)
    assert assessment_store.persist_assessment(value) == "stored"
    assert assessment_store.persist_assessment(value) == "existing"
    assert assessment_store.get_assessment(value.assessment_id) == value

    conflicting = assessment(
        "assessment-001",
        START,
        published=DirectionClass.BEARISH,
    )
    with pytest.raises(Layer1PersistenceConflict, match="different payload"):
        assessment_store.persist_assessment(conflicting)


def test_transition_events_are_persisted_atomically_and_idempotently(assessment_store):
    previous = assessment("assessment-001", START)
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        published=DirectionClass.BEARISH,
    )
    assessment_store.persist_assessment(previous)
    events = propagate_layer1_transitions(previous, current)

    first = assessment_store.persist_assessment_with_events(current, events)
    second = assessment_store.persist_assessment_with_events(current, events)
    assert first.assessment_status == "stored"
    assert first.events_stored == 1
    assert first.events_existing == 0
    assert second.assessment_status == "existing"
    assert second.events_stored == 0
    assert second.events_existing == 1

    stored_events = assessment_store.get_transition_events(symbol="EURUSD")
    assert len(stored_events) == 1
    assert stored_events[0]["event_type"] == "class_changed"
    assert stored_events[0]["previous_assessment_id"] == previous.assessment_id
    assert assessment_store.get_assessment(current.assessment_id) == current


def test_event_persistence_requires_both_assessments(assessment_store):
    previous = assessment("assessment-001", START)
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        published=DirectionClass.BEARISH,
    )
    events = propagate_layer1_transitions(previous, current)

    with pytest.raises(Layer1AssessmentNotFound, match="missing assessment"):
        assessment_store.persist_assessment_with_events(current, events)
    assert assessment_store.get_assessment(current.assessment_id) is None


def test_transition_event_identity_must_match_current_assessment(assessment_store):
    previous = assessment("assessment-001", START)
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        published=DirectionClass.BEARISH,
    )
    assessment_store.persist_assessment(previous)
    events = propagate_layer1_transitions(previous, current)
    wrong_event = Layer1TransitionEvent(
        event_id="other-event-id",
        symbol=events[0].symbol,
        event_type=events[0].event_type,
        dimension=events[0].dimension,
        timeframe=events[0].timeframe,
        previous_assessment_id=events[0].previous_assessment_id,
        current_assessment_id="other-assessment",
        reference_time_utc=events[0].reference_time_utc,
        available_at_utc=events[0].available_at_utc,
        previous_published_class=events[0].previous_published_class,
        current_published_class=events[0].current_published_class,
    )
    with pytest.raises(Layer1PersistenceError, match="must reference"):
        assessment_store.persist_assessment_with_events(current, (wrong_event,))


def test_event_id_payload_conflict_is_rejected(assessment_store):
    previous = assessment("assessment-001", START)
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        published=DirectionClass.BEARISH,
    )
    assessment_store.persist_assessment(previous)
    assessment_store.persist_assessment(current)
    event = propagate_layer1_transitions(previous, current)[0]
    assessment_store.persist_transition_events((event,))

    conflicting_event = Layer1TransitionEvent(
        event_id=event.event_id,
        symbol=event.symbol,
        event_type=Layer1TransitionType.ABSTAINED,
        dimension=event.dimension,
        timeframe=event.timeframe,
        previous_assessment_id=event.previous_assessment_id,
        current_assessment_id=event.current_assessment_id,
        reference_time_utc=event.reference_time_utc,
        available_at_utc=event.available_at_utc,
        previous_published_class=event.previous_published_class,
        current_published_class=None,
    )
    with pytest.raises(Layer1PersistenceConflict, match="different payload"):
        assessment_store.persist_transition_events((conflicting_event,))


def test_eligible_assessment_query_filters_future_stale_unavailable_and_unavailable_records(
    assessment_store,
):
    target = START + timedelta(hours=3)
    evaluation = target + timedelta(seconds=10)
    eligible = assessment(
        "eligible",
        START + timedelta(hours=2),
    )
    stale = assessment(
        "stale",
        START,
    )
    future = assessment(
        "future",
        target + timedelta(hours=1),
    )
    unavailable = assessment(
        "unavailable",
        START + timedelta(hours=2, minutes=30),
        availability=AssessmentAvailability.UNAVAILABLE,
    )
    not_yet_available = assessment(
        "not-yet-available",
        START + timedelta(hours=2, minutes=45),
        available_at=evaluation + timedelta(seconds=1),
    )
    for item in (eligible, stale, future, unavailable, not_yet_available):
        assessment_store.persist_assessment(item)

    results = assessment_store.get_assessments(
        symbol="eurusd",
        target_reference_time_utc=target,
        evaluation_time_utc=evaluation,
        max_reference_age=timedelta(hours=2),
    )
    assert [item.assessment_id for item in results] == ["eligible"]


def test_assessment_history_is_returned_in_chronological_order(assessment_store):
    older = assessment("assessment-001", START)
    newer = assessment("assessment-002", START + timedelta(hours=1))
    assessment_store.persist_assessment(newer)
    assessment_store.persist_assessment(older)

    history = assessment_store.get_assessment_history(symbol="EURUSD")
    assert [item.assessment_id for item in history] == [
        "assessment-001",
        "assessment-002",
    ]


def test_event_query_supports_exclusive_reference_time_cursor(assessment_store):
    previous = assessment("assessment-001", START)
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        published=DirectionClass.BEARISH,
    )
    assessment_store.persist_assessment(previous)
    assessment_store.persist_assessment_with_events(
        current,
        propagate_layer1_transitions(previous, current),
    )
    assert assessment_store.get_transition_events(
        symbol="EURUSD",
        after_reference_time_utc=current.reference_time_utc,
    ) == ()


def test_assessment_query_rejects_invalid_temporal_bounds_and_limits(assessment_store):
    with pytest.raises(ValueError, match="cannot be after"):
        assessment_store.get_assessments(
            symbol="EURUSD",
            target_reference_time_utc=START + timedelta(hours=1),
            evaluation_time_utc=START,
            max_reference_age=timedelta(hours=1),
        )
    with pytest.raises(ValueError, match="non-negative"):
        assessment_store.get_assessments(
            symbol="EURUSD",
            target_reference_time_utc=START,
            evaluation_time_utc=START,
            max_reference_age=timedelta(seconds=-1),
        )
    with pytest.raises(ValueError, match="between 1 and 10000"):
        assessment_store.get_assessment_history(symbol="EURUSD", limit=0)



def test_duplicate_events_in_one_batch_are_idempotently_collapsed(assessment_store):
    previous = assessment("assessment-001", START)
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        published=DirectionClass.BEARISH,
    )
    assessment_store.persist_assessment(previous)
    assessment_store.persist_assessment(current)
    event = propagate_layer1_transitions(previous, current)[0]

    stored, existing = assessment_store.persist_transition_events((event, event))
    assert stored == 1
    assert existing == 1
    assert len(assessment_store.get_transition_events(symbol="EURUSD")) == 1


def test_conflicting_duplicate_events_in_one_batch_roll_back_atomically(assessment_store):
    previous = assessment("assessment-001", START)
    current = assessment(
        "assessment-002",
        START + timedelta(hours=1),
        published=DirectionClass.BEARISH,
    )
    assessment_store.persist_assessment(previous)
    assessment_store.persist_assessment(current)
    event = propagate_layer1_transitions(previous, current)[0]
    conflicting_event = Layer1TransitionEvent(
        event_id=event.event_id,
        symbol=event.symbol,
        event_type=Layer1TransitionType.ABSTAINED,
        dimension=event.dimension,
        timeframe=event.timeframe,
        previous_assessment_id=event.previous_assessment_id,
        current_assessment_id=event.current_assessment_id,
        reference_time_utc=event.reference_time_utc,
        available_at_utc=event.available_at_utc,
        previous_published_class=event.previous_published_class,
        current_published_class=None,
    )
    with pytest.raises(Layer1PersistenceConflict, match="duplicated with a different payload"):
        assessment_store.persist_transition_events((event, conflicting_event))
    assert assessment_store.get_transition_events(symbol="EURUSD") == []
