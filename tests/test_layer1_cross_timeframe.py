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
    TrendStrengthClass,
)
from hats_api.layer1.cross_timeframe import (
    CrossTimeframeEngineError,
    CrossTimeframeHistoryEntry,
    CrossTimeframePolicy,
    calculate_cross_timeframe_assessment,
)

START = datetime(2026, 1, 1, tzinfo=UTC)
DIMENSION = MarketDimension.DIRECTION
INTERVAL = timedelta(hours=1)


def make_policy():
    return CrossTimeframePolicy(
        max_reference_age={
            Layer1Timeframe.MACRO: timedelta(days=3),
            Layer1Timeframe.INTERMEDIATE: timedelta(days=1),
            Layer1Timeframe.MICRO: timedelta(hours=2),
        },
        evaluation_interval=INTERVAL,
    )


def make_assessment(
    assessment_id,
    timeframe,
    market_class=DirectionClass.BULLISH,
    *,
    reference_time=None,
    available_at=None,
    symbol="EURUSD",
    dimension=DIMENSION,
    availability=AssessmentAvailability.DEGRADED,
):
    reference = START + timedelta(hours=10) if reference_time is None else reference_time
    available = reference if available_at is None else available_at
    dimension_result = DimensionAssessment(
        dimension=dimension,
        timeframe=timeframe,
        candidate_class=market_class,
        published_class=market_class,
        class_probabilities={market_class.value: Decimal(1)},
        confidence=Decimal(1),
    )
    return Layer1Assessment(
        assessment_id=assessment_id,
        symbol=symbol,
        reference_time_utc=reference,
        available_at_utc=available,
        feature_set_version="candidate-1",
        model_bundle_version="bundle-1",
        availability=availability,
        dimensions=(
            () if availability is AssessmentAvailability.UNAVAILABLE
            else (dimension_result,)
        ),
    )


def make_inputs(classes=None, *, target=None, evaluation=None):
    target_time = START + timedelta(hours=10) if target is None else target
    eval_time = target_time + timedelta(minutes=5) if evaluation is None else evaluation
    class_values = classes or (
        DirectionClass.BULLISH,
        DirectionClass.BULLISH,
        DirectionClass.BULLISH,
    )
    references = (
        target_time - timedelta(days=2),
        target_time - timedelta(hours=4),
        target_time - timedelta(hours=1),
    )
    assessments = tuple(
        make_assessment(
            f"{timeframe.value}-assessment",
            timeframe,
            market_class,
            reference_time=reference,
        )
        for timeframe, market_class, reference in zip(
            Layer1Timeframe, class_values, references, strict=True
        )
    )
    return target_time, eval_time, assessments


def calculate(assessments, *, history=(), target=None, evaluation=None, policy=None):
    target_time = START + timedelta(hours=10) if target is None else target
    eval_time = target_time + timedelta(minutes=5) if evaluation is None else evaluation
    return calculate_cross_timeframe_assessment(
        symbol="eurusd",
        dimension=DIMENSION,
        target_reference_time_utc=target_time,
        evaluation_time_utc=eval_time,
        assessments=assessments,
        policy=make_policy() if policy is None else policy,
        history=history,
    )


def test_all_three_timeframes_aligned_produce_low_severity_alignment():
    target, evaluation, assessments = make_inputs()
    result = calculate(assessments, target=target, evaluation=evaluation)

    assert result.relationship is CrossTimeframeRelationship.ALIGNED
    assert result.severity is DisagreementSeverity.LOW
    assert result.macro_assessment_id == "macro-assessment"
    assert result.intermediate_assessment_id == "intermediate-assessment"
    assert result.micro_assessment_id == "micro-assessment"
    assert result.disagreement_persistence_bars == 0


@pytest.mark.parametrize(
    ("classes", "relationship", "severity"),
    [
        (
            (DirectionClass.BULLISH, DirectionClass.BULLISH, DirectionClass.BEARISH),
            CrossTimeframeRelationship.PARTIALLY_ALIGNED,
            DisagreementSeverity.MODERATE,
        ),
        (
            (DirectionClass.BULLISH, DirectionClass.BEARISH, DirectionClass.BULLISH),
            CrossTimeframeRelationship.PARTIALLY_ALIGNED,
            DisagreementSeverity.HIGH,
        ),
        (
            (DirectionClass.BEARISH, DirectionClass.BULLISH, DirectionClass.BULLISH),
            CrossTimeframeRelationship.CONFLICTING,
            DisagreementSeverity.HIGH,
        ),
        (
            (DirectionClass.BULLISH, DirectionClass.BEARISH, DirectionClass.NEUTRAL),
            CrossTimeframeRelationship.CONFLICTING,
            DisagreementSeverity.CRITICAL,
        ),
    ],
)
def test_hierarchical_disagreement_matrix(classes, relationship, severity):
    target, evaluation, assessments = make_inputs(classes)
    result = calculate(assessments, target=target, evaluation=evaluation)
    assert result.relationship is relationship
    assert result.severity is severity


def test_missing_timeframe_is_insufficient_without_fabricated_severity():
    target, evaluation, assessments = make_inputs()
    result = calculate(assessments[:2], target=target, evaluation=evaluation)

    assert result.relationship is CrossTimeframeRelationship.INSUFFICIENT_DATA
    assert result.severity is None
    assert result.micro_assessment_id is None


def test_latest_eligible_assessment_is_selected_not_latest_stored():
    target, evaluation, current = make_inputs()
    macro_old = make_assessment(
        "macro-old",
        Layer1Timeframe.MACRO,
        reference_time=target - timedelta(days=2),
    )
    macro_latest_eligible = make_assessment(
        "macro-latest-eligible",
        Layer1Timeframe.MACRO,
        reference_time=target - timedelta(days=1),
    )
    macro_stale = make_assessment(
        "macro-stale",
        Layer1Timeframe.MACRO,
        reference_time=target - timedelta(days=4),
    )
    macro_future = make_assessment(
        "macro-future",
        Layer1Timeframe.MACRO,
        reference_time=target + timedelta(minutes=1),
    )
    macro_not_available = make_assessment(
        "macro-not-available",
        Layer1Timeframe.MACRO,
        reference_time=target,
        available_at=evaluation + timedelta(seconds=1),
    )
    result = calculate(
        (*current, macro_old, macro_latest_eligible, macro_stale, macro_future, macro_not_available),
        target=target,
        evaluation=evaluation,
    )
    assert result.macro_assessment_id == "macro-latest-eligible"


def test_unavailable_assessments_and_abstained_dimension_outputs_are_ignored():
    target, evaluation, current = make_inputs()
    unavailable = make_assessment(
        "macro-unavailable",
        Layer1Timeframe.MACRO,
        availability=AssessmentAvailability.UNAVAILABLE,
    )
    abstained = Layer1Assessment(
        assessment_id="macro-abstained",
        symbol="EURUSD",
        reference_time_utc=target,
        available_at_utc=target,
        feature_set_version="candidate-1",
        model_bundle_version="bundle-1",
        availability=AssessmentAvailability.DEGRADED,
        dimensions=(
            DimensionAssessment(
                dimension=DIMENSION,
                timeframe=Layer1Timeframe.MACRO,
                abstention_reasons=("low_confidence",),
            ),
        ),
    )
    result = calculate(
        (*current[1:], unavailable, abstained),
        target=target,
        evaluation=evaluation,
    )
    assert result.relationship is CrossTimeframeRelationship.INSUFFICIENT_DATA


def test_symbol_and_dimension_mismatches_are_not_cross_joined():
    target, evaluation, current = make_inputs()
    wrong_symbol = make_assessment(
        "wrong-symbol",
        Layer1Timeframe.MACRO,
        symbol="GBPUSD",
    )
    wrong_dimension = make_assessment(
        "wrong-dimension",
        Layer1Timeframe.MACRO,
        dimension=MarketDimension.TREND_STRENGTH,
        market_class=TrendStrengthClass.STRONG,
    )
    result = calculate(
        (*current[1:], wrong_symbol, wrong_dimension),
        target=target,
        evaluation=evaluation,
    )
    assert result.relationship is CrossTimeframeRelationship.INSUFFICIENT_DATA


def test_non_aligned_relationship_persistence_counts_consecutive_evaluations():
    target, evaluation, assessments = make_inputs(
        (DirectionClass.BULLISH, DirectionClass.BULLISH, DirectionClass.BEARISH)
    )
    previous = CrossTimeframeAssessment(
        dimension=DIMENSION,
        relationship=CrossTimeframeRelationship.CONFLICTING,
        severity=DisagreementSeverity.HIGH,
    )
    history = (
        CrossTimeframeHistoryEntry("EURUSD", target - 2 * INTERVAL, previous),
        CrossTimeframeHistoryEntry("EURUSD", target - INTERVAL, previous),
    )
    result = calculate(
        assessments,
        target=target,
        evaluation=evaluation,
        history=history,
    )
    assert result.disagreement_persistence_bars == 3


def test_disagreement_persistence_resets_after_aligned_history_or_a_gap():
    target, evaluation, assessments = make_inputs(
        (DirectionClass.BULLISH, DirectionClass.BULLISH, DirectionClass.BEARISH)
    )
    aligned = CrossTimeframeAssessment(
        dimension=DIMENSION,
        relationship=CrossTimeframeRelationship.ALIGNED,
        severity=DisagreementSeverity.LOW,
    )
    prior_disagreement = CrossTimeframeAssessment(
        dimension=DIMENSION,
        relationship=CrossTimeframeRelationship.PARTIALLY_ALIGNED,
        severity=DisagreementSeverity.MODERATE,
    )
    aligned_history = (
        CrossTimeframeHistoryEntry("EURUSD", target - INTERVAL, aligned),
    )
    gap_history = (
        CrossTimeframeHistoryEntry("EURUSD", target - 2 * INTERVAL, prior_disagreement),
    )
    assert calculate(
        assessments, target=target, evaluation=evaluation, history=aligned_history
    ).disagreement_persistence_bars == 1
    assert calculate(
        assessments, target=target, evaluation=evaluation, history=gap_history
    ).disagreement_persistence_bars == 1


def test_insufficient_current_data_resets_disagreement_persistence():
    target, evaluation, assessments = make_inputs()
    prior = CrossTimeframeAssessment(
        dimension=DIMENSION,
        relationship=CrossTimeframeRelationship.CONFLICTING,
        severity=DisagreementSeverity.CRITICAL,
        disagreement_persistence_bars=5,
    )
    history = (
        CrossTimeframeHistoryEntry("EURUSD", target - INTERVAL, prior),
    )
    result = calculate(
        assessments[:2],
        target=target,
        evaluation=evaluation,
        history=history,
    )
    assert result.relationship is CrossTimeframeRelationship.INSUFFICIENT_DATA
    assert result.disagreement_persistence_bars == 0


def test_history_must_be_ordered_and_match_symbol_and_dimension():
    target, evaluation, assessments = make_inputs()
    prior = CrossTimeframeAssessment(
        dimension=DIMENSION,
        relationship=CrossTimeframeRelationship.CONFLICTING,
        severity=DisagreementSeverity.HIGH,
    )
    entries = (
        CrossTimeframeHistoryEntry("EURUSD", target - INTERVAL, prior),
        CrossTimeframeHistoryEntry("EURUSD", target - 2 * INTERVAL, prior),
    )
    with pytest.raises(CrossTimeframeEngineError, match="strictly increasing"):
        calculate(assessments, target=target, evaluation=evaluation, history=entries)

    wrong_symbol = (
        CrossTimeframeHistoryEntry("GBPUSD", target - INTERVAL, prior),
    )
    with pytest.raises(CrossTimeframeEngineError, match="symbol does not match"):
        calculate(assessments, target=target, evaluation=evaluation, history=wrong_symbol)


def test_target_reference_cannot_be_after_evaluation_time():
    target, _, assessments = make_inputs()
    with pytest.raises(CrossTimeframeEngineError, match="after evaluation"):
        calculate(
            assessments,
            target=target,
            evaluation=target - timedelta(seconds=1),
        )


def test_policy_requires_all_timeframe_freshness_limits_and_positive_cadence():
    with pytest.raises(CrossTimeframeEngineError, match="must define"):
        CrossTimeframePolicy(
            max_reference_age={Layer1Timeframe.MACRO: timedelta(days=1)},
            evaluation_interval=INTERVAL,
        )
    with pytest.raises(CrossTimeframeEngineError, match="positive timedelta"):
        CrossTimeframePolicy(
            max_reference_age={
                timeframe: timedelta(hours=1) for timeframe in Layer1Timeframe
            },
            evaluation_interval=timedelta(0),
        )


def test_stale_intermediate_assessment_is_not_forward_filled():
    target, evaluation, current = make_inputs()
    stale = make_assessment(
        "stale-intermediate",
        Layer1Timeframe.INTERMEDIATE,
        reference_time=target - timedelta(days=2),
    )
    result = calculate(
        (current[0], current[2], stale),
        target=target,
        evaluation=evaluation,
    )
    assert result.relationship is CrossTimeframeRelationship.INSUFFICIENT_DATA
    assert result.intermediate_assessment_id is None
