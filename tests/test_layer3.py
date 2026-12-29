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
from hats_api.layer1.persistence import Layer1AssessmentStore
from hats_api.layer2.contracts import (
    Layer2DecisionPolicy,
    Layer2PhasePrediction,
    MarketPhase,
)
from hats_api.layer2.decision import decide_market_phase
from hats_api.layer2.feature_persistence import Layer2FeatureVectorStore
from hats_api.layer2.features import build_layer2_feature_vector
from hats_api.layer2.persistence import Layer2PhaseStore
from hats_api.layer3.cancellation import evaluate_proposal_cancellation
from hats_api.layer3.contracts import (
    Layer3CancellationPolicy,
    Layer3CancellationStatus,
    Layer3CancelReason,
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
from hats_api.layer3.feature_persistence import Layer3FeatureVectorStore
from hats_api.layer3.dataset import (
    Layer3DatasetError,
    Layer3SplitPolicy,
    split_layer3_dataset,
)
from hats_api.layer3.features import Layer3FeatureError, build_layer3_feature_vector
from hats_api.layer3.training_data import (
    Layer3ActionOutcome,
    Layer3LabelPolicy,
    Layer3TrainingDataError,
    build_layer3_training_sample,
)
from hats_api.layer3.inference import infer_layer3_proposal
from hats_api.layer3.manifest import (
    Layer3ModelCompatibilityError,
    Layer3ModelManifest,
)
from hats_api.layer3.orchestration import Layer3InferenceService
from hats_api.layer3.persistence import (
    Layer3DecisionRecord,
    Layer3DecisionStore,
    Layer3PersistenceConflict,
    Layer3SourceNotFound,
)
from hats_api.layer4.intraday_close import (
    AccountStateStatus,
    TradingSessionWindow,
)
from hats_api.layer4.orchestration import Layer4RiskService
from hats_api.layer4.persistence import Layer4RiskStore
from hats_api.layer4.risk import (
    Layer4AccountSnapshot,
    Layer4Authorization,
    Layer4InstrumentSpec,
    Layer4MarketSnapshot,
    Layer4RiskPolicy,
)
from hats_api.oms.lifecycle import (
    BrokerOrderSnapshot,
    BrokerOrderState,
    OrderExecution,
    OrderExecutionState,
    OrderFill,
    OrderLifecycleConflict,
    OrderLifecycleError,
    OrderReconciliationRequired,
    acknowledge_cancel,
    apply_fill,
    create_authorized_execution,
    mark_submitted,
    mark_unknown,
    mark_working,
    reconcile_order,
    request_cancel,
)
from hats_api.oms.persistence import (
    OMSOrderExecutionStore,
    OMSOrderStoreConflict,
)
from hats_api.storage import ConfigStore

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


def make_assessment(*, intermediate_direction=None, reference_time_utc=START):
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
        assessment_id=(
            "l1-layer3-assessment"
            if reference_time_utc == START
            else f"l1-layer3-assessment-{reference_time_utc.isoformat()}"
        ),
        symbol="EURUSD",
        reference_time_utc=reference_time_utc,
        available_at_utc=reference_time_utc + timedelta(seconds=2),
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
    reference_offset_hours=0,
):
    reference_time = START + timedelta(hours=reference_offset_hours)
    assessment = make_assessment(
        intermediate_direction=intermediate_direction,
        reference_time_utc=reference_time,
    )
    layer2_features = build_layer2_feature_vector(assessment)
    secondary_phase = next(item for item in MarketPhase if item is not phase)
    probabilities = {
        item: (
            Decimal("0.85")
            if item is phase
            else Decimal("0.15")
            if item is secondary_phase
            else Decimal(0)
        )
        for item in MarketPhase
    }
    phase_prediction = Layer2PhasePrediction(
        symbol=assessment.symbol,
        source_assessment_id=assessment.assessment_id,
        feature_vector_id=layer2_features.vector_id,
        reference_time_utc=assessment.reference_time_utc,
        available_at_utc=reference_time + timedelta(seconds=5),
        model_family=ModelFamily.LIGHTGBM,
        model_id="layer2-phase",
        model_version="v1",
        artifact_sha256="d" * 64,
        calibration_version="cal-v1",
        probabilities=probabilities,
        model_disagreement=Decimal("0.05"),
        model_healthy=True,
        distribution_shift_detected=False,
    )
    layer2_policy = Layer2DecisionPolicy(
        entry_min_confidence=Decimal("0.65"),
        exit_min_confidence=Decimal("0.45"),
        entry_min_margin=Decimal("0.25"),
        exit_min_margin=Decimal("-0.05"),
        entry_max_entropy=Decimal("0.90"),
        exit_max_entropy=Decimal("0.95"),
        max_model_disagreement=Decimal("0.20"),
    )
    phase_decision = decide_market_phase(
        phase_prediction,
        features=layer2_features,
        policy=layer2_policy,
    )
    return Layer3EntryContext(
        assessment=assessment,
        phase_decision=phase_decision,
        quote=Layer3QuoteSnapshot(
            symbol="EURUSD",
            source=quote_source,
            timestamp_utc=reference_time + timedelta(seconds=quote_offset),
            bid=Decimal(bid),
            ask=Decimal(ask),
        ),
        candle=MidpointOHLC(
            open_time_utc=reference_time - timedelta(hours=1),
            close_time_utc=reference_time,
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
        now_utc=reference_time + timedelta(seconds=now_offset),
        session_close_utc=reference_time + timedelta(seconds=session_close_offset),
    )



def persist_layer2_context(config, context):
    Layer1AssessmentStore(config).persist_assessment(context.assessment)
    Layer2FeatureVectorStore(config).persist(
        build_layer2_feature_vector(context.assessment)
    )
    Layer2PhaseStore(config).persist(context.phase_decision)


def make_policy():
    return Layer3DecisionPolicy(
        minimum_side_probability=Decimal("0.65"),
        minimum_side_margin=Decimal("0.20"),
        minimum_expected_net_edge_atr=Decimal("0.30"),
        minimum_fill_probability=Decimal("0.50"),
        minimum_signal_strength=Decimal("0.60"),
        maximum_model_disagreement=Decimal("0.20"),
        maximum_spread_ticks=Decimal(3),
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



def make_authorization(
    *,
    proposal_id="a" * 64,
    limit_price=Decimal("1.1000"),
    quantity=Decimal(100),
    created_at=START,
    expires_at=START + timedelta(hours=1),
    session_close=START + timedelta(hours=2),
):
    return Layer4Authorization.create(
        proposal_id=proposal_id,
        account_snapshot_id="account-snapshot-oms",
        policy_version="risk-policy-test-v1",
        risk_evidence_digest="f" * 64,
        symbol="EURUSD",
        side=Layer3Side.BUY,
        account_currency="USD",
        authorized_quote_source="provider-a",
        authorized_quote_time_utc=created_at - timedelta(seconds=1),
        authorized_bid=Decimal("1.0999"),
        authorized_ask=Decimal("1.1001"),
        quote_to_account_rate=Decimal(1),
        conversion_rate_as_of_utc=created_at - timedelta(seconds=1),
        contract_size=Decimal(100000),
        margin_rate=Decimal("0.02"),
        limit_price=limit_price,
        tick_size=Decimal("0.0001"),
        quantity=quantity,
        stop_loss_price=limit_price - Decimal("0.0010"),
        take_profit_price=limit_price + Decimal("0.0020"),
        risk_amount_account=quantity * Decimal("0.0010") * Decimal(100000),
        notional_amount_account=quantity * limit_price * Decimal(100000),
        margin_required_account=(
            quantity * limit_price * Decimal(100000) * Decimal("0.02")
        ),
        max_slippage_ticks=2,
        created_at_utc=created_at,
        expires_at_utc=expires_at,
        session_close_utc=session_close,
    )


def make_order_execution():
    authorization = make_authorization()
    return create_authorized_execution(
        authorization,
        now_utc=START + timedelta(seconds=1),
    )


def make_fill(fill_id, quantity, price, seconds):
    return OrderFill(
        fill_id=fill_id,
        quantity=Decimal(quantity),
        price=Decimal(price),
        filled_at_utc=START + timedelta(seconds=seconds),
    )


def test_oms_tracks_partial_fills_and_weighted_average_price():
    order = mark_submitted(
        make_order_execution(),
        broker_order_id="broker-001",
        now_utc=START + timedelta(seconds=1),
    )
    order = mark_working(order, now_utc=START + timedelta(seconds=2))
    first_fill = make_fill("fill-1", "40", "1.0999", 3)
    order = apply_fill(
        order,
        first_fill,
        received_at_utc=START + timedelta(seconds=4),
    )

    assert order.state is OrderExecutionState.PARTIALLY_FILLED
    assert order.filled_quantity == Decimal(40)
    assert order.remaining_quantity == Decimal(60)
    assert order.average_fill_price == Decimal("1.0999")
    assert apply_fill(
        order,
        first_fill,
        received_at_utc=START + timedelta(seconds=5),
    ) == order

    second_fill = make_fill("fill-2", "60", "1.1000", 6)
    order = apply_fill(
        order,
        second_fill,
        received_at_utc=START + timedelta(seconds=7),
    )
    assert order.state is OrderExecutionState.FILLED
    assert order.filled_quantity == Decimal(100)
    assert order.remaining_quantity == Decimal(0)
    assert order.average_fill_price == Decimal("1.09996")


def test_oms_rejects_overfill_and_fill_id_payload_conflict():
    order = mark_working(
        mark_submitted(
            make_order_execution(),
            broker_order_id="broker-002",
            now_utc=START + timedelta(seconds=1),
        ),
        now_utc=START + timedelta(seconds=2),
    )
    fill = make_fill("fill-1", "40", "1.0999", 3)
    order = apply_fill(order, fill, received_at_utc=START + timedelta(seconds=4))

    with pytest.raises(OrderLifecycleConflict, match="reused"):
        apply_fill(
            order,
            make_fill("fill-1", "41", "1.0999", 3),
            received_at_utc=START + timedelta(seconds=4),
        )
    with pytest.raises(OrderLifecycleError, match="exceed authorized"):
        apply_fill(
            order,
            make_fill("fill-2", "61", "1.0999", 5),
            received_at_utc=START + timedelta(seconds=6),
        )


def test_oms_cancel_race_preserves_partial_fills_and_cancels_remainder():
    order = mark_working(
        mark_submitted(
            make_order_execution(),
            broker_order_id="broker-003",
            now_utc=START + timedelta(seconds=1),
        ),
        now_utc=START + timedelta(seconds=2),
    )
    order = request_cancel(order, now_utc=START + timedelta(seconds=3))
    assert order.state is OrderExecutionState.CANCEL_PENDING
    assert request_cancel(order, now_utc=START + timedelta(seconds=4)) == order

    order = apply_fill(
        order,
        make_fill("fill-1", "25", "1.0999", 5),
        received_at_utc=START + timedelta(seconds=6),
    )
    assert order.state is OrderExecutionState.CANCEL_PENDING
    order = acknowledge_cancel(order, now_utc=START + timedelta(seconds=7))

    assert order.state is OrderExecutionState.CANCELLED
    assert order.filled_quantity == Decimal(25)
    assert order.remaining_quantity == Decimal(75)
    assert acknowledge_cancel(order, now_utc=START + timedelta(seconds=8)) == order


def test_oms_full_fill_during_cancel_wins_cancel_race():
    order = mark_working(
        mark_submitted(
            make_order_execution(),
            broker_order_id="broker-004",
            now_utc=START + timedelta(seconds=1),
        ),
        now_utc=START + timedelta(seconds=2),
    )
    order = request_cancel(order, now_utc=START + timedelta(seconds=3))
    order = apply_fill(
        order,
        make_fill("fill-1", "100", "1.0999", 4),
        received_at_utc=START + timedelta(seconds=5),
    )

    assert order.state is OrderExecutionState.FILLED
    with pytest.raises(OrderLifecycleError, match="CANCEL_PENDING"):
        acknowledge_cancel(order, now_utc=START + timedelta(seconds=6))


def test_oms_unknown_state_requires_broker_reconciliation():
    order = mark_working(
        mark_submitted(
            make_order_execution(),
            broker_order_id="broker-005",
            now_utc=START + timedelta(seconds=1),
        ),
        now_utc=START + timedelta(seconds=2),
    )
    order = mark_unknown(order, now_utc=START + timedelta(seconds=3))
    order = apply_fill(
        order,
        make_fill("fill-1", "40", "1.0999", 4),
        received_at_utc=START + timedelta(seconds=5),
    )
    assert order.state is OrderExecutionState.UNKNOWN

    with pytest.raises(OrderReconciliationRequired, match="cumulative fill quantity"):
        reconcile_order(
            order,
            BrokerOrderSnapshot(
                broker_order_id="broker-005",
                state=BrokerOrderState.PARTIALLY_FILLED,
                cumulative_filled_quantity=Decimal(50),
                average_fill_price=Decimal("1.0999"),
                observed_at_utc=START + timedelta(seconds=6),
            ),
        )

    reconciled = reconcile_order(
        order,
        BrokerOrderSnapshot(
            broker_order_id="broker-005",
            state=BrokerOrderState.PARTIALLY_FILLED,
            cumulative_filled_quantity=Decimal(40),
            average_fill_price=Decimal("1.0999"),
            observed_at_utc=START + timedelta(seconds=6),
        ),
    )
    assert reconciled.state is OrderExecutionState.PARTIALLY_FILLED
    assert reconciled.filled_quantity == Decimal(40)


def test_oms_rejects_worse_than_limit_fill_and_stale_reconciliation():
    order = mark_working(
        mark_submitted(
            make_order_execution(),
            broker_order_id="broker-006",
            now_utc=START + timedelta(seconds=1),
        ),
        now_utc=START + timedelta(seconds=2),
    )
    with pytest.raises(ValueError, match="limit order fill"):
        make_fill("bad-fill", "10", "1.1001", 3).model_copy(
            update={"price": Decimal("1.1001")}
        )
        apply_fill(
            order,
            OrderFill(
                fill_id="bad-fill",
                quantity=Decimal(10),
                price=Decimal("1.1001"),
                filled_at_utc=START + timedelta(seconds=3),
            ),
            received_at_utc=START + timedelta(seconds=4),
        )
    with pytest.raises(OrderLifecycleConflict, match="stale broker snapshot"):
        reconcile_order(
            order,
            BrokerOrderSnapshot(
                broker_order_id="broker-006",
                state=BrokerOrderState.WORKING,
                cumulative_filled_quantity=Decimal(0),
                average_fill_price=None,
                observed_at_utc=START + timedelta(seconds=1),
            ),
        )



def test_layer3_decision_store_persists_proposals_with_layer1_layer2_lineage():
    context = make_context()
    features = build_layer3_feature_vector(context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=context,
        policy=make_policy(),
    )
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        persist_layer2_context(config, context)
        feature_store = Layer3FeatureVectorStore(config)
        assert feature_store.persist(features) == "stored"
        assert feature_store.persist(features) == "existing"
        assert feature_store.get(features.vector_id) == features
        assert feature_store.get_history(symbol="eurusd") == [features]
        store = Layer3DecisionStore(config)

        assert store.persist(decision) == "stored"
        assert store.persist(decision) == "existing"
        assert store.get(decision.decision_id) == decision
        assert store.get_proposal(decision.proposal.proposal_id) == decision
        assert store.get_history(symbol="eurusd") == [decision]

        with config.session() as session:
            record = session.get(Layer3DecisionRecord, decision.decision_id)
            record.payload_digest = "f" * 64
        with pytest.raises(Layer3PersistenceConflict, match="different payload"):
            store.persist(decision)
    finally:
        config.engine.dispose()


def test_layer3_decision_store_rejects_missing_layer2_source():
    context = make_context()
    features = build_layer3_feature_vector(context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=context,
        policy=make_policy(),
    )
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        Layer1AssessmentStore(config).persist_assessment(context.assessment)
        store = Layer3DecisionStore(config)
        with pytest.raises(Layer3SourceNotFound):
            store.persist(decision)
    finally:
        config.engine.dispose()



def test_layer3_features_reject_abstained_layer2_decision():
    context = make_context(phase=MarketPhase.UNRESOLVED)
    with pytest.raises(Layer3FeatureError, match="published Layer 2 phase"):
        build_layer3_feature_vector(context)



def test_oms_event_store_persists_monotonic_append_only_snapshots():
    context = make_context()
    features = build_layer3_feature_vector(context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=context,
        policy=make_policy(),
    )
    proposal = decision.proposal
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        persist_layer2_context(config, context)
        Layer3FeatureVectorStore(config).persist(features)
        Layer3DecisionStore(config).persist(decision)
        risk_store = Layer4RiskStore(config)
        risk_service = Layer4RiskService(
            policy=Layer4RiskPolicy(
                policy_version="risk-policy-v1",
                max_daily_trades=10,
                max_daily_loss_fraction=Decimal("0.05"),
                max_risk_per_trade_fraction=Decimal("0.01"),
                max_total_open_risk_fraction=Decimal("0.03"),
                max_single_order_notional_fraction=Decimal("0.50"),
                max_total_leverage=Decimal(5),
                minimum_free_margin_fraction=Decimal("0.10"),
                max_open_positions=5,
                max_pending_entry_orders=3,
                max_spread_ticks=Decimal(3),
                max_quote_age_seconds=15,
                max_account_age_seconds=30,
                max_slippage_ticks=2,
                minimum_expected_net_edge_atr=Decimal("0.20"),
                stop_loss_atr_multiple=Decimal("1.50"),
                reward_to_risk=Decimal("1.50"),
            ),
            store=risk_store,
        )
        risk_now = proposal.created_at_utc + timedelta(seconds=2)
        account = Layer4AccountSnapshot(
            account_snapshot_id="account-snapshot-oms",
            account_currency="USD",
            status=AccountStateStatus.RECONCILED,
            as_of_utc=risk_now - timedelta(seconds=1),
            equity=Decimal(100000),
            free_margin=Decimal(90000),
            daily_start_equity=Decimal(100000),
            daily_peak_equity=Decimal(100000),
            daily_realized_pnl=Decimal(0),
            daily_unrealized_pnl=Decimal(0),
            daily_trade_count=2,
            open_risk_amount=Decimal(500),
            open_notional_amount=Decimal(20000),
        )
        market = Layer4MarketSnapshot(
            instrument=Layer4InstrumentSpec(
                symbol=proposal.symbol,
                tick_size=proposal.tick_size,
                contract_size=Decimal(100000),
                quantity_step=Decimal("0.01"),
                minimum_quantity=Decimal("0.01"),
                quote_to_account_rate=Decimal(1),
                margin_rate=Decimal("0.02"),
                conversion_rate_as_of_utc=risk_now - timedelta(seconds=1),
            ),
            quote=context.quote,
            atr=Decimal("0.0010"),
            session=TradingSessionWindow(
                symbol=proposal.symbol,
                session_id="oms-test-session",
                schedule_version="broker-calendar-v1",
                session_open_utc=proposal.reference_time_utc - timedelta(hours=4),
                session_close_utc=proposal.session_close_utc,
            ),
        )
        risk_result = risk_service.evaluate(
            proposal,
            account=account,
            market=market,
            now_utc=risk_now,
        )
        assert risk_result.persistence_status == "stored"
        assert risk_result.decision.authorization is not None
        authorization = risk_result.decision.authorization
        assert risk_store.get_authorization(authorization.authorization_id) == authorization
        assert risk_store.get_decision(risk_result.decision.decision_id) == risk_result.decision
        store = OMSOrderExecutionStore(config)
        order = create_authorized_execution(
            authorization,
            now_utc=authorization.created_at_utc + timedelta(seconds=1),
        )
        order_start = order.created_at_utc
        mismatched_authorization = order.model_copy(
            update={"authorized_quantity": order.authorized_quantity / Decimal(2)}
        )
        with pytest.raises(
            OMSOrderStoreConflict,
            match="does not match its persisted Layer 4 authorization",
        ):
            store.append(mismatched_authorization)
        assert store.append(order) == "stored"
        assert store.append(order) == "existing"

        submitted = mark_submitted(
            order,
            broker_order_id="broker-store-001",
            now_utc=order_start + timedelta(seconds=1),
        )
        assert store.append(submitted) == "stored"
        working = mark_working(submitted, now_utc=order_start + timedelta(seconds=2))
        assert store.append(working) == "stored"
        partial = apply_fill(
            working,
            make_fill(
                "fill-store-1",
                format(authorization.quantity / Decimal(2), "f"),
                "1.0998",
                14,
            ),
            received_at_utc=order_start + timedelta(seconds=4),
        )
        assert store.append(partial) == "stored"

        assert store.get_latest(authorization_id=authorization.authorization_id) == partial
        assert store.get_latest_by_proposal(proposal_id=proposal.proposal_id) == partial
        assert [item.state for item in store.get_history(
            authorization_id=authorization.authorization_id
        )] == [
            OrderExecutionState.AUTHORIZED,
            OrderExecutionState.SUBMITTED,
            OrderExecutionState.WORKING,
            OrderExecutionState.PARTIALLY_FILLED,
        ]

        changed_values = partial.model_dump()
        changed_values["authorized_quantity"] = Decimal(101)
        changed = OrderExecution(**changed_values)
        with pytest.raises(OMSOrderStoreConflict, match="immutable"):
            store.append(changed)

        invalid_state_values = partial.model_dump()
        invalid_state_values["state"] = OrderExecutionState.CANCELLED
        invalid_state = OrderExecution(**invalid_state_values)
        with pytest.raises(OMSOrderStoreConflict, match="invalid OMS state"):
            store.append(invalid_state)
    finally:
        config.engine.dispose()



def test_layer3_cancels_working_proposal_when_layer2_abstains():
    context = make_context()
    features = build_layer3_feature_vector(context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=context,
        policy=make_policy(),
    )
    unresolved_context = make_context(
        phase=MarketPhase.UNRESOLVED,
        now_offset=20,
        quote_offset=19,
    )
    cancellation = evaluate_proposal_cancellation(
        decision.proposal,
        current_context=unresolved_context,
        current_signal_strength=Decimal("0.80"),
        policy=make_cancellation_policy(),
    )

    assert cancellation.status is Layer3CancellationStatus.CANCEL_REMAINDER
    assert Layer3CancelReason.PHASE_CHANGED in cancellation.reasons



def test_layer3_shadow_model_can_only_emit_non_executable_abstention():
    context = make_context()
    shadow_manifest = make_model_manifest(
        state=Layer3ModelState.SHADOW,
        approved_at_utc=None,
    )
    decision = infer_layer3_proposal(
        context,
        predictor=FakeLayer3Predictor(shadow_manifest),
        policy=make_policy(),
        allow_shadow=True,
    )

    assert decision.status is Layer3DecisionStatus.ABSTAINED
    assert decision.proposal is None
    assert "shadow_model_non_executable" in decision.reasons



def test_layer3_cancels_trend_pullback_when_intermediate_direction_reverses():
    context = make_context()
    features = build_layer3_feature_vector(context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=context,
        policy=make_policy(),
    )
    reversed_context = make_context(
        intermediate_direction=DirectionClass.BEARISH,
        now_offset=20,
        quote_offset=19,
    )
    cancellation = evaluate_proposal_cancellation(
        decision.proposal,
        current_context=reversed_context,
        current_signal_strength=Decimal("0.80"),
        policy=make_cancellation_policy(),
    )

    assert cancellation.status is Layer3CancellationStatus.CANCEL_REMAINDER
    assert Layer3CancelReason.TREND_DIRECTION_CHANGED in cancellation.reasons



def test_layer3_inference_service_persists_features_before_decisions():
    context = make_context()
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        persist_layer2_context(config, context)
        service = Layer3InferenceService(
            predictor=FakeLayer3Predictor(make_model_manifest()),
            policy=make_policy(),
            feature_store=Layer3FeatureVectorStore(config),
            decision_store=Layer3DecisionStore(config),
        )

        first = service.process(context)
        second = service.process(context)

        assert first.decision.status is Layer3DecisionStatus.PROPOSED
        assert first.feature_persistence_status == "stored"
        assert first.decision_persistence_status == "stored"
        assert second.feature_persistence_status == "existing"
        assert second.decision_persistence_status == "existing"
        assert first.features == second.features
        assert first.decision == second.decision
    finally:
        config.engine.dispose()



def test_oms_rejects_execution_without_persisted_layer4_authorization():
    context = make_context()
    features = build_layer3_feature_vector(context)
    decision = build_layer3_decision(
        make_prediction(features),
        features=features,
        context=context,
        policy=make_policy(),
    )
    proposal = decision.proposal
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        persist_layer2_context(config, context)
        Layer3FeatureVectorStore(config).persist(features)
        Layer3DecisionStore(config).persist(decision)
        authorization = make_authorization(
            proposal_id=proposal.proposal_id,
            limit_price=proposal.limit_price,
            created_at=proposal.created_at_utc + timedelta(seconds=1),
            expires_at=proposal.expires_at_utc,
            session_close=proposal.session_close_utc,
        )
        order = create_authorized_execution(
            authorization,
            now_utc=authorization.created_at_utc + timedelta(seconds=1),
        )

        with pytest.raises(OMSOrderStoreConflict, match="Layer 4 authorization"):
            OMSOrderExecutionStore(config).append(order)
    finally:
        config.engine.dispose()



def make_layer3_training_sample(index, target_side, policy):
    context = make_context(reference_offset_hours=index)
    features = build_layer3_feature_vector(context)
    if target_side is Layer3Side.BUY:
        outcomes = (
            Layer3ActionOutcome(
                side=Layer3Side.BUY,
                limit_offset_ticks=0,
                filled=True,
                realized_net_edge_atr=Decimal("0.25"),
            ),
            Layer3ActionOutcome(
                side=Layer3Side.SELL,
                limit_offset_ticks=0,
                filled=False,
            ),
        )
    elif target_side is Layer3Side.SELL:
        outcomes = (
            Layer3ActionOutcome(
                side=Layer3Side.BUY,
                limit_offset_ticks=0,
                filled=False,
            ),
            Layer3ActionOutcome(
                side=Layer3Side.SELL,
                limit_offset_ticks=0,
                filled=True,
                realized_net_edge_atr=Decimal("0.25"),
            ),
        )
    else:
        outcomes = (
            Layer3ActionOutcome(
                side=Layer3Side.BUY,
                limit_offset_ticks=0,
                filled=True,
                realized_net_edge_atr=Decimal("0.05"),
            ),
            Layer3ActionOutcome(
                side=Layer3Side.SELL,
                limit_offset_ticks=0,
                filled=True,
                realized_net_edge_atr=Decimal("0.04"),
            ),
        )
    return build_layer3_training_sample(
        features,
        action_outcomes=outcomes,
        target_end_time_utc=features.reference_time_utc + timedelta(minutes=30),
        session_schedule_version="test-session-calendar-v1",
        cost_model_version="broker-cost-v1",
        execution_source="broker-execution",
        label_method="causal-action-outcome-v1",
        label_version="v1",
        policy=policy,
    )


def test_layer3_training_label_selects_best_profitable_action_and_is_canonical():
    policy = Layer3LabelPolicy(
        version="v1",
        maximum_limit_offset_ticks=0,
        maximum_order_lifetime_seconds=3600,
        minimum_net_edge_atr=Decimal("0.10"),
    )
    context = make_context()
    features = build_layer3_feature_vector(context)
    outcomes = (
        Layer3ActionOutcome(
            side=Layer3Side.BUY,
            limit_offset_ticks=0,
            filled=True,
            realized_net_edge_atr=Decimal("0.25"),
        ),
        Layer3ActionOutcome(
            side=Layer3Side.SELL,
            limit_offset_ticks=0,
            filled=True,
            realized_net_edge_atr=Decimal("0.15"),
        ),
    )
    sample = build_layer3_training_sample(
        features,
        action_outcomes=outcomes,
        target_end_time_utc=features.reference_time_utc + timedelta(minutes=30),
        session_schedule_version="test-session-calendar-v1",
        cost_model_version="broker-cost-v1",
        execution_source="broker-execution",
        label_method="causal-action-outcome-v1",
        label_version="v1",
        policy=policy,
    )
    reversed_sample = build_layer3_training_sample(
        features,
        action_outcomes=tuple(reversed(outcomes)),
        target_end_time_utc=features.reference_time_utc + timedelta(minutes=30),
        session_schedule_version="test-session-calendar-v1",
        cost_model_version="broker-cost-v1",
        execution_source="broker-execution",
        label_method="causal-action-outcome-v1",
        label_version="v1",
        policy=policy,
    )

    assert sample.label.side is Layer3Side.BUY
    assert sample.label.label_id == reversed_sample.label.label_id
    assert sample.label.action_outcomes == reversed_sample.label.action_outcomes


def test_layer3_training_label_abstains_without_positive_net_edge():
    policy = Layer3LabelPolicy(
        version="v1",
        maximum_limit_offset_ticks=0,
        maximum_order_lifetime_seconds=3600,
        minimum_net_edge_atr=Decimal("0.10"),
    )

    sample = make_layer3_training_sample(0, Layer3Side.ABSTAIN, policy)

    assert sample.label.side is Layer3Side.ABSTAIN


def test_layer3_training_label_rejects_incomplete_action_grid():
    policy = Layer3LabelPolicy(
        version="v1",
        maximum_limit_offset_ticks=1,
        maximum_order_lifetime_seconds=3600,
        minimum_net_edge_atr=Decimal("0.10"),
    )
    context = make_context()
    features = build_layer3_feature_vector(context)
    incomplete = (
        Layer3ActionOutcome(
            side=Layer3Side.BUY,
            limit_offset_ticks=0,
            filled=False,
        ),
    )

    with pytest.raises(Layer3TrainingDataError, match="every BUY/SELL offset"):
        build_layer3_training_sample(
            features,
            action_outcomes=incomplete,
            target_end_time_utc=features.reference_time_utc + timedelta(minutes=30),
            session_schedule_version="test-session-calendar-v1",
            cost_model_version="broker-cost-v1",
            execution_source="broker-execution",
            label_method="causal-action-outcome-v1",
            label_version="v1",
            policy=policy,
        )


def test_layer3_dataset_split_is_chronological_and_purged():
    label_policy = Layer3LabelPolicy(
        version="v1",
        maximum_limit_offset_ticks=0,
        maximum_order_lifetime_seconds=3600,
        minimum_net_edge_atr=Decimal("0.10"),
    )
    samples = tuple(
        make_layer3_training_sample(index, side, label_policy)
        for index, side in enumerate(
            (Layer3Side.BUY, Layer3Side.SELL, Layer3Side.ABSTAIN) * 10
        )
    )
    split_policy = Layer3SplitPolicy(
        validation_fraction=Decimal("0.20"),
        test_fraction=Decimal("0.20"),
        minimum_train_samples_per_side=1,
        minimum_validation_samples_per_side=1,
        minimum_test_samples_per_side=1,
        minimum_filled_action_outcomes=1,
        minimum_unfilled_action_outcomes=1,
    )

    split = split_layer3_dataset(samples, policy=split_policy)

    assert split.train[-1].label.target_end_time_utc < split.validation[0].label.reference_time_utc
    assert split.validation[-1].label.target_end_time_utc < split.test[0].label.reference_time_utc
    assert split.symbol == "EURUSD"
    assert len(split.train) == 18
    assert len(split.validation) == 6
    assert len(split.test) == 6
