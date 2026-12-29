import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.features import FeatureSnapshot
from hats_api.inference import validate_model_input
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
    TrendStrengthClass,
    VolatilityConditionClass,
)
from hats_api.layer2.classification import PhaseDecisionPolicy, classify_phase
from hats_api.layer2.contracts import MarketPhase, PhaseDirection
from hats_api.layer2.model_contract import PHASE_FEATURES, build_phase_model_contract
from hats_api.layer3.contracts import EntrySide, Layer3EntryModelOutput
from hats_api.layer3.inference import (
    Layer3InferenceError,
    Layer3InferenceService,
    Layer3ProposalPolicy,
    Layer3Quote,
)
from hats_api.layer3.lifecycle import (
    ExecutionFill,
    Layer3LifecycleError,
    OrderCancellationReason,
    OrderLifecycle,
    OrderLifecycleStatus,
    evaluate_pending_order_cancellation,
)
from hats_api.layer3.model_contract import ENTRY_FEATURES, build_layer3_model_contract

REFERENCE = datetime(2026, 1, 5, 9, tzinfo=UTC)
NOW = REFERENCE + timedelta(minutes=1)
SYMBOL = "EURUSD"
SOURCE = "layer3-test-feed"
ARTIFACT = "e" * 64


class FakeEntryModel:
    model_id = "entry-model"
    model_version = "1.0.0"
    artifact_sha256 = "f" * 64
    approved = True

    def __init__(self, output=None):
        self.output = output or Layer3EntryModelOutput(
            limit_offset_atr=Decimal("0.25"),
            stop_distance_atr=Decimal("1.0"),
            target_distance_atr=Decimal("2.0"),
            expected_fill_probability=Decimal("0.75"),
            expected_net_r=Decimal("0.25"),
            order_ttl_seconds=3600,
            signal_half_life_seconds=1800,
        )

    def predict_entry(self, features):
        assert set(features) == set(ENTRY_FEATURES)
        return self.output


def make_layer1(reference=REFERENCE):
    selections = {
        MarketDimension.DIRECTION: (DirectionClass.BULLISH, DirectionClass),
        MarketDimension.MARKET_STRUCTURE: (MarketStructureClass.TRENDING, MarketStructureClass),
        MarketDimension.TREND_STRENGTH: (TrendStrengthClass.MODERATE, TrendStrengthClass),
        MarketDimension.VOLATILITY_CONDITION: (VolatilityConditionClass.NORMAL, VolatilityConditionClass),
        MarketDimension.ENVIRONMENTAL_STABILITY: (EnvironmentalStabilityClass.STABLE, EnvironmentalStabilityClass),
    }
    dimensions = []
    for dimension, (selected, enum_type) in selections.items():
        remainder = Decimal("0.10")
        probabilities = {item.value: remainder for item in enum_type}
        confidence = Decimal(1) - remainder * Decimal(len(probabilities) - 1)
        probabilities[selected.value] = confidence
        dimensions.append(
            DimensionAssessment(
                dimension=dimension,
                timeframe=Layer1Timeframe.MICRO,
                candidate_class=selected,
                published_class=selected,
                class_probabilities=probabilities,
                confidence=confidence,
                candidate_margin=confidence - remainder,
                input_quality=FeatureEligibility.ELIGIBLE,
            )
        )
    return Layer1Assessment(
        assessment_id=f"layer1-{reference.isoformat()}",
        symbol=SYMBOL,
        source=SOURCE,
        reference_time_utc=reference,
        available_at_utc=reference + timedelta(seconds=10),
        feature_set_version="layer1-candidate-v1",
        model_bundle_version="layer1-bundle-1",
        availability=AssessmentAvailability.DEGRADED,
        dimensions=tuple(dimensions),
    )


def snapshot_for(layer: str):
    names = PHASE_FEATURES if layer == "layer2_phase" else ENTRY_FEATURES
    layer_view = {name: "0.1" for name in names}
    if "atr_14" in layer_view:
        layer_view["atr_14"] = "0.00100"
    features = {"atr_14": "0.00100", "range_position_20": "0.50"}
    layer_views = {layer: layer_view}
    serialized = json.dumps(
        {"features": features, "layer_views": layer_views},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return FeatureSnapshot(
        feature_set_version="core-v1",
        symbol=SYMBOL,
        timeframe="1h",
        source=SOURCE,
        candle_open_time_utc=REFERENCE - timedelta(hours=1),
        candle_close_time_utc=REFERENCE,
        input_window_start_utc=REFERENCE - timedelta(hours=50),
        input_digest="a" * 64,
        feature_digest=hashlib.sha256(serialized.encode()).hexdigest(),
        computed_at_utc=REFERENCE + timedelta(seconds=20),
        input_count=50,
        features=features,
        layer_views=layer_views,
    )


def make_phase(layer1, now=NOW, no_trade=False):
    snapshot = snapshot_for("layer2_phase")
    contract = build_phase_model_contract(
        model_id="phase-model",
        model_version="1.0.0",
        maximum_snapshot_age_seconds=3600,
    )
    model_input = validate_model_input(snapshot, contract, now=now)
    selected = MarketPhase.NO_TRADE if no_trade else MarketPhase.TREND_CONTINUATION
    probabilities = {
        phase.value: Decimal("0.05") for phase in MarketPhase
    }
    probabilities[selected.value] = Decimal("0.80")
    return classify_phase(
        model_input,
        probabilities=probabilities,
        layer1_assessment=layer1,
        model_artifact_sha256=ARTIFACT,
        policy=PhaseDecisionPolicy(
            minimum_confidence=Decimal("0.60"),
            minimum_margin=Decimal("0.15"),
            maximum_normalized_entropy=Decimal("0.80"),
        ),
        available_at_utc=now,
    )


def model_input(now=NOW):
    snapshot = snapshot_for("layer3_entry")
    contract = build_layer3_model_contract(
        model_id="entry-model",
        model_version="1.0.0",
        maximum_snapshot_age_seconds=3600,
    )
    return validate_model_input(snapshot, contract, now=now)


def policy():
    return Layer3ProposalPolicy(
        minimum_expected_fill_probability=Decimal("0.50"),
        minimum_expected_net_r=Decimal("0.10"),
        minimum_reward_risk_ratio=Decimal("1.50"),
        maximum_limit_offset_atr=Decimal("0.75"),
        maximum_order_ttl_seconds=7200,
        maximum_signal_half_life_seconds=3600,
        maximum_quote_age_seconds=5,
        maximum_signal_age_seconds=3600,
        session_close_buffer_seconds=900,
        maximum_quote_drift_atr=Decimal("1.0"),
        minimum_remaining_signal_strength=Decimal("0.25"),
    )


def quote(now=NOW):
    return Layer3Quote(
        symbol=SYMBOL,
        source=SOURCE,
        bid=Decimal("1.10000"),
        ask=Decimal("1.10020"),
        available_at_utc=now - timedelta(seconds=1),
    )


def build_proposal():
    layer1 = make_layer1()
    phase = make_phase(layer1)
    service = Layer3InferenceService(FakeEntryModel(), policy())
    outcome = service.propose(
        model_input(),
        layer1,
        phase,
        quote(),
        tick_size=Decimal("0.00001"),
        session_close_at_utc=NOW + timedelta(hours=6),
        now_utc=NOW,
    )
    assert outcome.proposal is not None
    return outcome.proposal, phase, service


def test_layer3_builds_passive_intraday_limit_proposal_without_quantity():
    proposal, _, _ = build_proposal()

    assert proposal.side is EntrySide.BUY
    assert proposal.direction is PhaseDirection.BULLISH
    assert proposal.phase is MarketPhase.TREND_CONTINUATION
    assert proposal.limit_price == Decimal("1.09985")
    assert proposal.expires_at_utc < proposal.session_close_at_utc
    assert not hasattr(proposal, "quantity")
    assert proposal.expected_net_r > 0
    repeated = build_proposal()[0]
    assert repeated.proposal_id == proposal.proposal_id


def test_layer3_never_proposes_for_no_trade_or_abstained_phase():
    layer1 = make_layer1()
    phase = make_phase(layer1, no_trade=True)
    service = Layer3InferenceService(FakeEntryModel(), policy())
    outcome = service.propose(
        model_input(),
        layer1,
        phase,
        quote(),
        tick_size=Decimal("0.00001"),
        session_close_at_utc=NOW + timedelta(hours=6),
        now_utc=NOW,
    )
    assert outcome.proposal is None
    assert outcome.rejection_reason == "layer2_no_trade_phase"


def test_layer3_rejects_stale_quote_and_insufficient_session_time():
    layer1 = make_layer1()
    phase = make_phase(layer1)
    service = Layer3InferenceService(FakeEntryModel(), policy())
    stale = service.propose(
        model_input(),
        layer1,
        phase,
        quote(NOW - timedelta(seconds=10)),
        tick_size=Decimal("0.00001"),
        session_close_at_utc=NOW + timedelta(hours=6),
        now_utc=NOW,
    )
    assert stale.rejection_reason == "quote_stale"

    close = service.propose(
        model_input(),
        layer1,
        phase,
        quote(),
        tick_size=Decimal("0.00001"),
        session_close_at_utc=NOW + timedelta(minutes=10),
        now_utc=NOW,
    )
    assert close.rejection_reason == "insufficient_time_before_session_close"


def test_layer3_rejects_unapproved_adapter_and_source_mismatch():
    class CandidateModel(FakeEntryModel):
        approved = False

    with pytest.raises(Layer3InferenceError, match="not approved"):
        Layer3InferenceService(CandidateModel(), policy())

    layer1 = make_layer1()
    phase = make_phase(layer1)
    service = Layer3InferenceService(FakeEntryModel(), policy())
    bad_quote = Layer3Quote(
        symbol=SYMBOL,
        source="other-feed",
        bid=Decimal("1.10000"),
        ask=Decimal("1.10020"),
        available_at_utc=NOW - timedelta(seconds=1),
    )
    with pytest.raises(Layer3InferenceError, match="quote identity"):
        service.propose(
            model_input(),
            layer1,
            phase,
            bad_quote,
            tick_size=Decimal("0.00001"),
            session_close_at_utc=NOW + timedelta(hours=6),
            now_utc=NOW,
        )


def test_layer3_rejects_model_outputs_below_economic_policy():
    output = Layer3EntryModelOutput(
        limit_offset_atr=Decimal("0.25"),
        stop_distance_atr=Decimal("1.0"),
        target_distance_atr=Decimal("1.0"),
        expected_fill_probability=Decimal("0.20"),
        expected_net_r=Decimal("0.02"),
        order_ttl_seconds=3600,
        signal_half_life_seconds=1800,
    )
    layer1 = make_layer1()
    phase = make_phase(layer1)
    service = Layer3InferenceService(FakeEntryModel(output), policy())
    outcome = service.propose(
        model_input(),
        layer1,
        phase,
        quote(),
        tick_size=Decimal("0.00001"),
        session_close_at_utc=NOW + timedelta(hours=6),
        now_utc=NOW,
    )
    assert outcome.proposal is None
    assert outcome.rejection_reason == "expected_fill_probability_below_policy"



def test_partial_fill_aggregate_is_idempotent_and_quantity_bounded():
    proposal, _, _ = build_proposal()
    order = OrderLifecycle.submitted(
        client_order_id="client-1",
        proposal=proposal,
        authorized_quantity=Decimal("2.0"),
        risk_authorization_id="risk-auth-1",
        risk_authorization_sha256="a" * 64,
        submitted_at_utc=NOW,
    )
    first_fill = ExecutionFill(
        execution_id="exec-1",
        quantity=Decimal("0.5"),
        price=Decimal("1.09985"),
        executed_at_utc=NOW + timedelta(seconds=1),
    )
    partial = order.apply_fill(first_fill)
    assert partial.status is OrderLifecycleStatus.PARTIALLY_FILLED
    assert partial.filled_quantity == Decimal("0.5")
    assert partial.apply_fill(first_fill) is partial
    assert partial.mark_submitted(
        submitted_at_utc=NOW + timedelta(seconds=3)
    ) is partial

    completed = partial.apply_fill(
        ExecutionFill(
            execution_id="exec-2",
            quantity=Decimal("1.5"),
            price=Decimal("1.09995"),
            executed_at_utc=NOW + timedelta(seconds=2),
        )
    )
    assert completed.status is OrderLifecycleStatus.FILLED
    assert completed.filled_quantity == Decimal("2.0")
    assert completed.average_fill_price == Decimal("1.099925")

    with pytest.raises(Layer3LifecycleError, match="overfill"):
        order.apply_fill(
            ExecutionFill(
                execution_id="exec-overfill",
                quantity=Decimal("2.1"),
                price=Decimal("1.09985"),
                executed_at_utc=NOW + timedelta(seconds=1),
            )
        )


def test_cancel_request_allows_racing_partial_fill_until_confirmation():
    proposal, _, _ = build_proposal()
    order = OrderLifecycle.submitted(
        client_order_id="client-2",
        proposal=proposal,
        authorized_quantity=Decimal("1.0"),
        risk_authorization_id="risk-auth-2",
        risk_authorization_sha256="b" * 64,
        submitted_at_utc=NOW,
    )
    partial = order.apply_fill(
        ExecutionFill(
            execution_id="exec-3",
            quantity=Decimal("0.4"),
            price=Decimal("1.09985"),
            executed_at_utc=NOW + timedelta(seconds=1),
        )
    )
    cancelling = partial.request_cancel(requested_at_utc=NOW + timedelta(seconds=2))
    raced_fill = cancelling.apply_fill(
        ExecutionFill(
            execution_id="exec-4",
            quantity=Decimal("0.2"),
            price=Decimal("1.09990"),
            executed_at_utc=NOW + timedelta(seconds=3),
        )
    )
    assert raced_fill.status is OrderLifecycleStatus.CANCEL_REQUESTED
    cancelled = raced_fill.confirm_cancel(confirmed_at_utc=NOW + timedelta(seconds=4))
    assert cancelled.status is OrderLifecycleStatus.CANCELLED
    assert cancelled.filled_quantity == Decimal("0.6")


def test_late_fill_after_cancel_ack_is_reconciled_by_execution_time():
    proposal, _, _ = build_proposal()
    order = OrderLifecycle.submitted(
        client_order_id="client-late-fill",
        proposal=proposal,
        authorized_quantity=Decimal("1.0"),
        risk_authorization_id="risk-auth-late-fill",
        risk_authorization_sha256="c" * 64,
        submitted_at_utc=NOW,
    )
    submitted = order.mark_submitted(submitted_at_utc=NOW + timedelta(seconds=1))
    cancelling = submitted.request_cancel(
        requested_at_utc=NOW + timedelta(seconds=2)
    )
    cancelled = cancelling.confirm_cancel(
        confirmed_at_utc=NOW + timedelta(seconds=5)
    )
    delayed_fill = ExecutionFill(
        execution_id="exec-delayed",
        quantity=Decimal("0.4"),
        price=Decimal("1.09985"),
        executed_at_utc=NOW + timedelta(seconds=4),
    )
    reconciled = cancelled.apply_fill(delayed_fill)
    assert reconciled.status is OrderLifecycleStatus.CANCELLED
    assert reconciled.filled_quantity == Decimal("0.4")
    assert reconciled.updated_at_utc == NOW + timedelta(seconds=5)

    impossible_fill = ExecutionFill(
        execution_id="exec-after-cancel",
        quantity=Decimal("0.1"),
        price=Decimal("1.09985"),
        executed_at_utc=NOW + timedelta(seconds=6),
    )
    with pytest.raises(Layer3LifecycleError, match="later than"):
        reconciled.apply_fill(impossible_fill)


def test_signal_decay_and_price_drift_cancel_pending_order():
    proposal, phase, _ = build_proposal()
    decay_policy = replace(policy(), maximum_signal_age_seconds=7200)
    decay_time = NOW + timedelta(seconds=3599)
    decay_quote = quote(decay_time)
    reason = evaluate_pending_order_cancellation(
        proposal,
        now_utc=decay_time,
        current_quote=decay_quote,
        current_phase=phase,
        policy=decay_policy,
    )
    assert reason is OrderCancellationReason.SIGNAL_DECAYED

    drift_quote = Layer3Quote(
        symbol=SYMBOL,
        source=SOURCE,
        bid=Decimal("1.10120"),
        ask=Decimal("1.10140"),
        available_at_utc=NOW + timedelta(seconds=1),
    )
    assert proposal.reference_mid_price == Decimal("1.10010")
    assert proposal.atr == Decimal("0.00100")
    assert (
        abs(
            (drift_quote.bid + drift_quote.ask) / Decimal(2)
            - proposal.reference_mid_price
        )
        / proposal.atr
    ) > policy().maximum_quote_drift_atr
    drift = evaluate_pending_order_cancellation(
        proposal,
        now_utc=NOW + timedelta(seconds=2),
        current_quote=drift_quote,
        current_phase=phase,
        policy=policy(),
    )
    assert drift is OrderCancellationReason.PRICE_DRIFT


def test_new_no_trade_phase_invalidates_pending_entry():
    proposal, phase, _ = build_proposal()
    invalidated_phase = phase.model_copy(
        update={
            "reference_time_utc": REFERENCE + timedelta(hours=1),
            "candidate_phase": MarketPhase.NO_TRADE,
            "published_phase": MarketPhase.NO_TRADE,
        }
    )
    reason = evaluate_pending_order_cancellation(
        proposal,
        now_utc=NOW + timedelta(seconds=5),
        current_quote=quote(NOW + timedelta(seconds=5)),
        current_phase=invalidated_phase,
        policy=policy(),
    )
    assert reason is OrderCancellationReason.PHASE_INVALIDATED
