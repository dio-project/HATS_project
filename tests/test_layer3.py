from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import (
    AssessmentAvailability,
    DimensionAssessment,
    DirectionClass,
    EnvironmentalStabilityClass,
    FeatureEligibility,
    Layer1Assessment,
    Layer1Timeframe,
    MarketDimension,
    MarketStructureClass,
    ModelFamily,
    TrendStrengthClass,
    VolatilityConditionClass,
    VolatilityDynamicsClass,
)
from hats_api.layer1.market_primitives import MidpointOHLC
from hats_api.layer2.contracts import (
    Layer2PhaseDecision,
    MarketPhase,
    PhaseDecisionStatus,
)
from hats_api.layer3.cancellation import evaluate_proposal_cancellation
from hats_api.layer3.contracts import (
    Layer3CancelReason,
    Layer3CancellationPolicy,
    Layer3CancellationStatus,
    Layer3DecisionPolicy,
    Layer3DecisionStatus,
    Layer3EntryContext,
    Layer3InstrumentSpec,
    Layer3ModelState,
    Layer3Prediction,
    Layer3QuoteSnapshot,
    Layer3Side,
)
from hats_api.layer3.decision import build_layer3_decision
from hats_api.layer3.features import build_layer3_feature_vector
from hats_api.layer3.inference import infer_layer3_proposal
from hats_api.layer3.manifest import (
    Layer3ModelCompatibilityError,
    Layer3ModelManifest,
)

START = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
CLASSES = {
    MarketDimension.DIRECTION: DirectionClass,
    MarketDimension.TREND_STRENGTH: TrendStrengthClass,
    MarketDimension.VOLATILITY_CONDITION: VolatilityConditionClass,
    MarketDimension.VOLATILITY_DYNAMICS: VolatilityDynamicsClass,
    MarketDimension.MARKET_STRUCTURE: MarketStructureClass,
    MarketDimension.ENVIRONMENTAL_STABILITY: EnvironmentalStabilityClass,
}
SELECTED = {
    MarketDimension.DIRECTION: DirectionClass.BULLISH,
    MarketDimension.TREND_STRENGTH: TrendStrengthClass.STRONG,
    MarketDimension.VOLATILITY_CONDITION: VolatilityConditionClass.NORMAL,
    MarketDimension.VOLATILITY_DYNAMICS: VolatilityDynamicsClass.STABLE,
    MarketDimension.MARKET_STRUCTURE: MarketStructureClass.TRENDING,
    MarketDimension.ENVIRONMENTAL_STABILITY: EnvironmentalStabilityClass.STABLE,
}


def make_assessment(*, intermediate_direction=None):
    selected = dict(SELECTED)
    if intermediate_direction is not None:
        selected[MarketDimension.DIRECTION] = intermediate_direction
    dimensions = tuple(
        DimensionAssessment(
            dimension=dimension,
            timeframe=timeframe,
            candidate_class=selected[dimension],
            published_class=selected[dimension],
            class_probabilities={
                item.value: Decimal(1) if item is selected[dimension] else Decimal(0)
                for item in CLASSES[dimension]
            },
            confidence=Decimal(1),
            normalized_entropy=Decimal(0),
            model_disagreement=Decimal(0),
            candidate_margin=Decimal(1),
            input_quality=FeatureEligibility.ELIGIBLE,
        )
        for timeframe in Layer1Timeframe
        for dimension in MarketDimension
    )
    return Layer1Assessment(
        assessment_id="l1-layer3-assessment",
        symbol="EURUSD",
        reference_time_utc=START,
        available_at_utc=START + timedelta(seconds=2),
        feature_set_version="l1-feature-set-v1",
        model_bundle_version="l1-bundle-v1",
        availability=AssessmentAvailability.FULL,
        dimensions=dimensions,
    )


def make_context(
    *,
    phase=MarketPhase.TREND_PULLBACK,
    intermediate_direction=DirectionClass.BULLISH,
    now_offset=10,
    quote_offset=6,
    bid="1.1000",
    ask="1.1002",
    quote_source="provider-a",
    session_close_offset=21600,
):
    assessment = make_assessment(intermediate_direction=intermediate_direction)
    phase_decision = Layer2PhaseDecision(
        decision_id="b" * 64,
        symbol="EURUSD",
        source_assessment_id=assessment.assessment_id,
        feature_vector_id="c" * 64,
        reference_time_utc=START,
        available_at_utc=START + timedelta(seconds=5),
        model_id="layer2-phase",
        model_version="v1",
        artifact_sha256="d" * 64,
        candidate_phase=phase,
        published_phase=phase,
        status=PhaseDecisionStatus.PUBLISHED,
        confidence=Decimal("0.85"),
        margin=Decimal("0.70"),
        normalized_entropy=Decimal("0.25"),
        model_disagreement=Decimal("0.05"),
        reasons=(),
    )
    return Layer3EntryContext(
        assessment=assessment,
        phase_decision=phase_decision,
        quote=Layer3QuoteSnapshot(
            symbol="EURUSD",
            source=quote_source,
            timestamp_utc=START + timedelta(seconds=quote_offset),
            bid=Decimal(bid),
            ask=Decimal(ask),
        ),
        candle=MidpointOHLC(
            open_time_utc=START - timedelta(hours=1),
            close_time_utc=START,
            open=Decimal("1.1000"),
            high=Decimal("1.1010"),
            low=Decimal("1.0990"),
            close=Decimal("1.1005"),
            observation_count=60,
        ),
        instrument=Layer3InstrumentSpec(
            symbol="EURUSD",
            tick_size=Decimal("0.0001"),
        ),
        atr_at_reference=Decimal("0.0010"),
        now_utc=START + timedelta(seconds=now_offset),
        session_close_utc=START + timedelta(seconds=session_close_offset),
    )


def make_policy():
    return Layer3DecisionPolicy(
        minimum_side_probability=Decimal("0.65"),
        minimum_side_margin=Decimal("0.20"),
        minimum_expected_net_edge_atr=Decimal("0.30"),
        minimum_fill_probability=Decimal("0.50"),
        minimum_signal_strength=Decimal("0.60"),
        maximum_model_disagreement=Decimal("0.20"),
        maximum_spread_ticks=Decimal("3"),
        maximum_quote_age_seconds=15,
        maximum_limit_offset_ticks=5,
        maximum_order_lifetime_seconds=900,
    )


def make_prediction(features, **overrides):
    values = {
        "symbol": features.symbol,
        "source_assessment_id": features.source_assessment_id,
        "layer2_decision_id": features.layer2_decision_id,
        "feature_vector_id": features.vector_id,
        "reference_time_utc": features.reference_time_utc,
        "available_at_utc": features.available_at_utc + timedelta(seconds=1),
        "model_family": ModelFamily.LIGHTGBM,
        "model_id": "layer3-entry",
        "model_version": "v1",
        "artifact_sha256": "a" * 64,
        "calibration_version": "cal-v1",
        "cost_model_version": "cost-v1",
        "side_probabilities": {
            Layer3Side.BUY: Decimal("0.85"),
            Layer3Side.SELL: Decimal("0.05"),
            Layer3Side.ABSTAIN: Decimal("0.10"),
        },
        "limit_offset_ticks": 2,
        "expected_net_edge_atr": Decimal("0.50"),
        "estimated_fill_probability": Decimal("0.70"),
        "signal_strength": Decimal("0.80"),
        "model_disagreement": Decimal("0.05"),
        "model_healthy": True,
        "distribution_shift_detected": False,
    }
    values.update(overrides)
    return Layer3Prediction(**values)


def make_cancellation_policy():
    return Layer3CancellationPolicy(
        maximum_quote_age_seconds=15,
        maximum_spread_ticks=Decimal(3),
        minimum_signal_strength=Decimal("0.50"),
        maximum_distance_from_limit_ticks=Decimal(5),
    )


def test_layer3_feature_vector_has_84_causal_features():
    context = make_context()
    features = build_layer3_feature_vector(context)

    assert len(features.values) == 84
    assert features.schema_version == "layer3-entry-v1"
    assert features.layer1_feature_set_version == "l1-feature-set-v1"
    assert features.values["l2.phase.trend_pullback"] == Decimal(1)
    assert features.values["market.spread_ticks"] == Decimal(2)
    assert features.values["candle.range_atr"] == Decimal(2)


def test_layer3_builds_passive_buy_limit_for_trend_pullback():
    context = make_context()
    features = build_layer3_feature_vector(context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=context,
        policy=make_policy(),
    )

    assert decision.status is Layer3DecisionStatus.PROPOSED
    assert decision.proposal is not None
    assert decision.proposal.side is Layer3Side.BUY
    assert decision.proposal.limit_price == Decimal("1.0998")
    assert decision.proposal.limit_price < context.quote.bid
    assert decision.proposal.expires_at_utc <= context.session_close_utc


def test_layer3_trend_pullback_rejects_side_against_intermediate_direction():
    context = make_context()
    features = build_layer3_feature_vector(context)
    prediction = make_prediction(
        features,
        side_probabilities={
            Layer3Side.BUY: Decimal("0.05"),
            Layer3Side.SELL: Decimal("0.85"),
            Layer3Side.ABSTAIN: Decimal("0.10"),
        },
    )
    decision = build_layer3_decision(
        prediction,
        features=features,
        context=context,
        policy=make_policy(),
    )

    assert decision.status is Layer3DecisionStatus.ABSTAINED
    assert "side_conflicts_with_intermediate_trend" in decision.reasons


def test_layer3_range_rotation_allows_mean_reversion_sell():
    context = make_context(phase=MarketPhase.RANGE_ROTATION)
    features = build_layer3_feature_vector(context)
    prediction = make_prediction(
        features,
        side_probabilities={
            Layer3Side.BUY: Decimal("0.05"),
            Layer3Side.SELL: Decimal("0.85"),
            Layer3Side.ABSTAIN: Decimal("0.10"),
        },
    )
    decision = build_layer3_decision(
        prediction,
        features=features,
        context=context,
        policy=make_policy(),
    )

    assert decision.status is Layer3DecisionStatus.PROPOSED
    assert decision.proposal.side is Layer3Side.SELL
    assert decision.proposal.limit_price > context.quote.ask


def test_layer3_abstains_in_impulse_breakout_and_reversal_phases():
    for phase in (
        MarketPhase.TREND_IMPULSE,
        MarketPhase.BREAKOUT_TRANSITION,
        MarketPhase.REVERSAL_TRANSITION,
        MarketPhase.UNRESOLVED,
    ):
        context = make_context(phase=phase)
        features = build_layer3_feature_vector(context)
        decision = build_layer3_decision(
            make_prediction(features),
            features=features,
            context=context,
            policy=make_policy(),
        )
        assert decision.status is Layer3DecisionStatus.ABSTAINED
        assert "phase_not_eligible_for_limit_entry" in decision.reasons


def test_layer3_abstains_on_low_edge_and_wide_spread():
    context = make_context(ask="1.1005")
    features = build_layer3_feature_vector(context)
    prediction = make_prediction(
        features,
        expected_net_edge_atr=Decimal("0.10"),
    )
    decision = build_layer3_decision(
        prediction,
        features=features,
        context=context,
        policy=make_policy(),
    )

    assert decision.status is Layer3DecisionStatus.ABSTAINED
    assert "net_edge_below_minimum" in decision.reasons
    assert "spread_exceeds_maximum" in decision.reasons


def test_layer3_abstains_on_stale_quote_and_stale_hour_context():
    stale_quote_context = make_context(now_offset=40, quote_offset=6)
    features = build_layer3_feature_vector(stale_quote_context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=stale_quote_context,
        policy=make_policy(),
    )
    assert "quote_stale" in decision.reasons

    stale_context = make_context(now_offset=3601, quote_offset=3600)
    stale_features = build_layer3_feature_vector(stale_context)
    stale_decision = build_layer3_decision(
        make_prediction(stale_features),
        features=stale_features,
        context=stale_context,
        policy=make_policy(),
    )
    assert "layer1_layer2_context_stale" in stale_decision.reasons


def test_layer3_rejects_prediction_provenance_mismatch():
    context = make_context()
    features = build_layer3_feature_vector(context)
    prediction = make_prediction(features).model_copy(
        update={"layer2_decision_id": "e" * 64}
    )
    with pytest.raises(ValueError, match="provenance"):
        build_layer3_decision(
            prediction,
            features=features,
            context=context,
            policy=make_policy(),
        )


def test_layer3_cancellation_keeps_healthy_working_proposal():
    context = make_context()
    features = build_layer3_feature_vector(context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=context,
        policy=make_policy(),
    )
    cancellation = evaluate_proposal_cancellation(
        decision.proposal,
        current_context=context,
        current_signal_strength=Decimal("0.80"),
        policy=make_cancellation_policy(),
    )

    assert cancellation.status is Layer3CancellationStatus.KEEP_WORKING
    assert cancellation.reasons == ()


def test_layer3_cancellation_cancels_on_signal_decay_and_phase_change():
    context = make_context()
    features = build_layer3_feature_vector(context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=context,
        policy=make_policy(),
    )
    changed_context = make_context(phase=MarketPhase.RANGE_ROTATION)
    cancellation = evaluate_proposal_cancellation(
        decision.proposal,
        current_context=changed_context,
        current_signal_strength=Decimal("0.20"),
        policy=make_cancellation_policy(),
    )

    assert cancellation.status is Layer3CancellationStatus.CANCEL_REMAINDER
    assert Layer3CancelReason.PHASE_CHANGED in cancellation.reasons
    assert Layer3CancelReason.SIGNAL_DECAYED in cancellation.reasons


def test_layer3_cancellation_cancels_on_expiry_and_session_change():
    context = make_context()
    features = build_layer3_feature_vector(context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=context,
        policy=make_policy(),
    )
    later = make_context(
        now_offset=1000,
        quote_offset=999,
        session_close_offset=20000,
    )
    cancellation = evaluate_proposal_cancellation(
        decision.proposal,
        current_context=later,
        current_signal_strength=Decimal("0.80"),
        policy=make_cancellation_policy(),
    )

    assert cancellation.status is Layer3CancellationStatus.CANCEL_REMAINDER
    assert Layer3CancelReason.EXPIRED in cancellation.reasons
    assert Layer3CancelReason.SESSION_CLOSE_CHANGED in cancellation.reasons


def make_model_manifest(**overrides):
    values = {
        "model_family": ModelFamily.LIGHTGBM,
        "model_id": "layer3-entry",
        "model_version": "v1",
        "artifact_sha256": "a" * 64,
        "feature_schema_version": "layer3-entry-v1",
        "feature_count": 84,
        "layer1_feature_set_version": "l1-feature-set-v1",
        "label_method": "execution-outcome",
        "label_version": "v1",
        "calibration_version": "cal-v1",
        "cost_model_version": "cost-v1",
        "training_data_digest": "1" * 64,
        "validation_data_digest": "2" * 64,
        "test_data_digest": "3" * 64,
        "evaluation_report_digest": "4" * 64,
        "training_sample_count": 1000,
        "validation_sample_count": 200,
        "test_sample_count": 200,
        "training_end_time_utc": START + timedelta(days=1),
        "validation_start_time_utc": START + timedelta(days=2),
        "validation_end_time_utc": START + timedelta(days=3),
        "test_start_time_utc": START + timedelta(days=4),
        "test_end_time_utc": START + timedelta(days=5),
        "trained_at_utc": START + timedelta(days=6),
        "state": Layer3ModelState.APPROVED,
        "approved_at_utc": START + timedelta(days=7),
        "classes": tuple(Layer3Side),
    }
    values.update(overrides)
    return Layer3ModelManifest(**values)


class FakeLayer3Predictor:
    def __init__(self, manifest):
        self.manifest = manifest

    def predict(self, features):
        return make_prediction(features)


def test_layer3_inference_requires_approved_compatible_model():
    context = make_context()
    decision = infer_layer3_proposal(
        context,
        predictor=FakeLayer3Predictor(make_model_manifest()),
        policy=make_policy(),
    )

    assert decision.status is Layer3DecisionStatus.PROPOSED


def test_layer3_inference_rejects_candidate_and_feature_set_mismatch():
    context = make_context()
    candidate = make_model_manifest(
        state=Layer3ModelState.CANDIDATE,
        approved_at_utc=None,
    )
    with pytest.raises(Layer3ModelCompatibilityError, match="not enabled"):
        infer_layer3_proposal(
            context,
            predictor=FakeLayer3Predictor(candidate),
            policy=make_policy(),
        )

    mismatch = make_model_manifest(layer1_feature_set_version="other")
    with pytest.raises(Layer3ModelCompatibilityError, match="feature-set version"):
        infer_layer3_proposal(
            context,
            predictor=FakeLayer3Predictor(mismatch),
            policy=make_policy(),
        )
