"""Layer 3 proposal construction; no quantity, protective orders, or broker actions."""
from __future__ import annotations

import hashlib
import json
from datetime import timedelta
from decimal import Decimal

from hats_api.layer1.contracts import DirectionClass, Layer1Timeframe, MarketDimension
from hats_api.layer2.contracts import MarketPhase, PhaseDecisionStatus
from hats_api.layer3.contracts import (
    Layer3Decision,
    Layer3DecisionPolicy,
    Layer3DecisionStatus,
    Layer3EntryContext,
    Layer3FeatureVector,
    Layer3OrderProposal,
    Layer3Prediction,
    Layer3Side,
)


class Layer3DecisionError(ValueError):
    """Prediction provenance or execution context is inconsistent."""


_ELIGIBLE_PHASES = {MarketPhase.TREND_PULLBACK, MarketPhase.RANGE_ROTATION}


def build_layer3_decision(
    prediction: Layer3Prediction,
    *,
    features: Layer3FeatureVector,
    context: Layer3EntryContext,
    policy: Layer3DecisionPolicy,
) -> Layer3Decision:
    """Create a passive limit proposal only for validated tactical contexts.

    Trend pullbacks must trade in the Intermediate Layer 1 direction. Range
    rotations may trade either side. Impulses, breakouts, reversals and
    unresolved phases abstain until a dedicated, validated retest model exists.
    """
    if not isinstance(prediction, Layer3Prediction):
        raise TypeError("prediction must be a Layer3Prediction")
    if not isinstance(features, Layer3FeatureVector):
        raise TypeError("features must be a Layer3FeatureVector")
    if not isinstance(context, Layer3EntryContext):
        raise TypeError("context must be a Layer3EntryContext")
    if not isinstance(policy, Layer3DecisionPolicy):
        raise TypeError("policy must be a Layer3DecisionPolicy")

    if (
        prediction.symbol != features.symbol
        or prediction.source_assessment_id != features.source_assessment_id
        or prediction.layer2_decision_id != features.layer2_decision_id
        or prediction.feature_vector_id != features.vector_id
        or prediction.reference_time_utc != features.reference_time_utc
    ):
        raise Layer3DecisionError("prediction provenance does not match feature vector")
    if prediction.available_at_utc < features.available_at_utc:
        raise Layer3DecisionError("prediction cannot predate feature availability")
    if (
        context.phase_decision.decision_id != prediction.layer2_decision_id
        or context.assessment.assessment_id != prediction.source_assessment_id
    ):
        raise Layer3DecisionError("prediction provenance does not match Layer 1/2 context")

    reasons: list[str] = []
    phase = context.phase_decision.published_phase
    if (
        context.phase_decision.status is not PhaseDecisionStatus.PUBLISHED
        or phase is None
    ):
        raise Layer3DecisionError("Layer 3 proposal decisions require a published Layer 2 phase")
    intermediate_direction = next(
        item.published_class
        for item in context.assessment.dimensions
        if item.dimension is MarketDimension.DIRECTION
        and item.timeframe is Layer1Timeframe.INTERMEDIATE
    )
    if phase not in _ELIGIBLE_PHASES:
        reasons.append("phase_not_eligible_for_limit_entry")
    if not prediction.model_healthy:
        reasons.append("model_unhealthy")
    if prediction.distribution_shift_detected:
        reasons.append("distribution_shift_detected")
    if prediction.model_disagreement > policy.maximum_model_disagreement:
        reasons.append("model_disagreement_exceeded")
    if prediction.available_at_utc >= context.session_close_utc:
        reasons.append("prediction_after_session_close")
    if prediction.available_at_utc - prediction.reference_time_utc >= timedelta(hours=1):
        reasons.append("layer1_layer2_context_stale")

    side = max(Layer3Side, key=lambda item: prediction.side_probabilities[item])
    if side is Layer3Side.ABSTAIN:
        reasons.append("model_abstained")
    else:
        other_probability = max(
            probability
            for candidate, probability in prediction.side_probabilities.items()
            if candidate is not side
        )
        side_probability = prediction.side_probabilities[side]
        if side_probability < policy.minimum_side_probability:
            reasons.append("low_side_probability")
        if side_probability - other_probability < policy.minimum_side_margin:
            reasons.append("ambiguous_side")
        if phase is MarketPhase.TREND_PULLBACK:
            expected_side = (
                Layer3Side.BUY
                if intermediate_direction is DirectionClass.BULLISH
                else Layer3Side.SELL
                if intermediate_direction is DirectionClass.BEARISH
                else Layer3Side.ABSTAIN
            )
            if side is not expected_side:
                reasons.append("side_conflicts_with_intermediate_trend")

    if prediction.expected_net_edge_atr < policy.minimum_expected_net_edge_atr:
        reasons.append("net_edge_below_minimum")
    if prediction.estimated_fill_probability < policy.minimum_fill_probability:
        reasons.append("fill_probability_below_minimum")
    if prediction.signal_strength < policy.minimum_signal_strength:
        reasons.append("signal_strength_below_minimum")
    spread_ticks = context.quote.spread / context.instrument.tick_size
    if spread_ticks > policy.maximum_spread_ticks:
        reasons.append("spread_exceeds_maximum")
    quote_age = prediction.available_at_utc - context.quote.timestamp_utc
    quote_age_seconds = (
        Decimal(quote_age.days * 86400)
        + Decimal(quote_age.seconds)
        + Decimal(quote_age.microseconds) / Decimal(1_000_000)
    )
    if quote_age_seconds > policy.maximum_quote_age_seconds:
        reasons.append("quote_stale")
    if prediction.limit_offset_ticks > policy.maximum_limit_offset_ticks:
        reasons.append("limit_offset_exceeds_maximum")

    proposal = None
    if not reasons and side in (Layer3Side.BUY, Layer3Side.SELL):
        limit_price = (
            context.quote.bid - Decimal(prediction.limit_offset_ticks) * context.instrument.tick_size
            if side is Layer3Side.BUY
            else context.quote.ask + Decimal(prediction.limit_offset_ticks) * context.instrument.tick_size
        )
        if limit_price <= 0:
            reasons.append("invalid_limit_price")
        else:
            expiry = min(
                prediction.available_at_utc + timedelta(
                    seconds=policy.maximum_order_lifetime_seconds
                ),
                context.session_close_utc,
            )
            proposal_identity = {
                "symbol": prediction.symbol,
                "source_assessment_id": prediction.source_assessment_id,
                "layer1_feature_set_version": context.assessment.feature_set_version,
                "layer1_model_bundle_version": context.assessment.model_bundle_version,
                "intermediate_direction": intermediate_direction.value,
                "layer2_decision_id": prediction.layer2_decision_id,
                "layer2_model_id": context.phase_decision.model_id,
                "layer2_model_version": context.phase_decision.model_version,
                "layer2_artifact_sha256": context.phase_decision.artifact_sha256,
                "feature_vector_id": prediction.feature_vector_id,
                "model_id": prediction.model_id,
                "model_version": prediction.model_version,
                "artifact_sha256": prediction.artifact_sha256,
                "side": side.value,
                "phase": phase.value,
                "limit_price": format(limit_price, "f"),
                "tick_size": format(context.instrument.tick_size, "f"),
                "limit_offset_ticks": prediction.limit_offset_ticks,
                "quote_source": context.quote.source,
                "quote_time_utc": context.quote.timestamp_utc.isoformat(),
                "session_close_utc": context.session_close_utc.isoformat(),
                "calibration_version": prediction.calibration_version,
                "cost_model_version": prediction.cost_model_version,
                "expected_net_edge_atr": format(prediction.expected_net_edge_atr, "f"),
                "estimated_fill_probability": format(
                    prediction.estimated_fill_probability, "f"
                ),
                "signal_strength": format(prediction.signal_strength, "f"),
                "created_at_utc": prediction.available_at_utc.isoformat(),
                "expires_at_utc": expiry.isoformat(),
            }
            proposal_id = hashlib.sha256(
                json.dumps(proposal_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            proposal = Layer3OrderProposal(
                proposal_id=proposal_id,
                symbol=prediction.symbol,
                side=side,
                phase=phase,
                limit_price=limit_price,
                tick_size=context.instrument.tick_size,
                limit_offset_ticks=prediction.limit_offset_ticks,
                created_at_utc=prediction.available_at_utc,
                expires_at_utc=expiry,
                session_close_utc=context.session_close_utc,
                reference_time_utc=prediction.reference_time_utc,
                quote_time_utc=context.quote.timestamp_utc,
                quote_source=context.quote.source,
                source_assessment_id=prediction.source_assessment_id,
                layer1_feature_set_version=context.assessment.feature_set_version,
                layer1_model_bundle_version=context.assessment.model_bundle_version,
                intermediate_direction=intermediate_direction,
                layer2_decision_id=prediction.layer2_decision_id,
                layer2_model_id=context.phase_decision.model_id,
                layer2_model_version=context.phase_decision.model_version,
                layer2_artifact_sha256=context.phase_decision.artifact_sha256,
                feature_vector_id=prediction.feature_vector_id,
                model_id=prediction.model_id,
                model_version=prediction.model_version,
                artifact_sha256=prediction.artifact_sha256,
                calibration_version=prediction.calibration_version,
                cost_model_version=prediction.cost_model_version,
                expected_net_edge_atr=prediction.expected_net_edge_atr,
                estimated_fill_probability=prediction.estimated_fill_probability,
                signal_strength=prediction.signal_strength,
            )

    status = (
        Layer3DecisionStatus.PROPOSED
        if proposal is not None
        else Layer3DecisionStatus.ABSTAINED
    )
    decision_identity = {
        "source_assessment_id": prediction.source_assessment_id,
        "layer2_decision_id": prediction.layer2_decision_id,
        "feature_vector_id": prediction.feature_vector_id,
        "model_id": prediction.model_id,
        "model_version": prediction.model_version,
        "artifact_sha256": prediction.artifact_sha256,
        "calibration_version": prediction.calibration_version,
        "cost_model_version": prediction.cost_model_version,
        "available_at_utc": prediction.available_at_utc.isoformat(),
        "proposal_id": proposal.proposal_id if proposal is not None else None,
        "reasons": reasons,
    }
    decision_id = hashlib.sha256(
        json.dumps(decision_identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return Layer3Decision(
        decision_id=decision_id,
        symbol=prediction.symbol,
        source_assessment_id=prediction.source_assessment_id,
        layer2_decision_id=prediction.layer2_decision_id,
        feature_vector_id=prediction.feature_vector_id,
        model_id=prediction.model_id,
        model_version=prediction.model_version,
        artifact_sha256=prediction.artifact_sha256,
        calibration_version=prediction.calibration_version,
        cost_model_version=prediction.cost_model_version,
        reference_time_utc=prediction.reference_time_utc,
        available_at_utc=prediction.available_at_utc,
        status=status,
        proposal=proposal,
        reasons=tuple(dict.fromkeys(reasons)),
    )
