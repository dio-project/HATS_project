"""Deterministic cancellation recommendations for working Layer 3 proposals."""
from __future__ import annotations

from decimal import Decimal

from hats_api.layer1.contracts import Layer1Timeframe, MarketDimension
from hats_api.layer2.contracts import PhaseDecisionStatus
from hats_api.layer2.contracts import MarketPhase
from hats_api.layer3.contracts import (
    Layer3CancellationDecision,
    Layer3CancellationPolicy,
    Layer3CancellationStatus,
    Layer3CancelReason,
    Layer3EntryContext,
    Layer3OrderProposal,
)


def evaluate_proposal_cancellation(
    proposal: Layer3OrderProposal,
    *,
    current_context: Layer3EntryContext,
    current_signal_strength: Decimal,
    policy: Layer3CancellationPolicy,
) -> Layer3CancellationDecision:
    """Decide whether an OMS should cancel the unfilled remainder of an order."""
    if not isinstance(proposal, Layer3OrderProposal):
        raise TypeError("proposal must be a Layer3OrderProposal")
    if not isinstance(current_context, Layer3EntryContext):
        raise TypeError("current_context must be a Layer3EntryContext")
    if not isinstance(policy, Layer3CancellationPolicy):
        raise TypeError("policy must be a Layer3CancellationPolicy")
    if isinstance(current_signal_strength, (bool, float)) or not isinstance(
        current_signal_strength, Decimal
    ):
        raise TypeError("current_signal_strength must be Decimal")
    if not current_signal_strength.is_finite() or not Decimal(0) <= current_signal_strength <= Decimal(1):
        raise ValueError("current_signal_strength must be within [0, 1]")

    reasons: list[Layer3CancelReason] = []
    now = current_context.now_utc
    quote = current_context.quote
    if proposal.symbol != current_context.assessment.symbol:
        reasons.append(Layer3CancelReason.CONTEXT_CHANGED)
    if current_context.instrument.tick_size != proposal.tick_size:
        reasons.append(Layer3CancelReason.INSTRUMENT_SPEC_CHANGED)
    if (
        current_context.assessment.feature_set_version
        != proposal.layer1_feature_set_version
    ):
        reasons.append(Layer3CancelReason.FEATURE_SET_CHANGED)
    if (
        current_context.assessment.model_bundle_version
        != proposal.layer1_model_bundle_version
        or current_context.phase_decision.model_id != proposal.layer2_model_id
        or current_context.phase_decision.model_version != proposal.layer2_model_version
        or current_context.phase_decision.artifact_sha256 != proposal.layer2_artifact_sha256
    ):
        reasons.append(Layer3CancelReason.MODEL_VERSION_CHANGED)
    if proposal.phase is MarketPhase.TREND_PULLBACK:
        current_direction = next(
            item.published_class
            for item in current_context.assessment.dimensions
            if item.dimension is MarketDimension.DIRECTION
            and item.timeframe is Layer1Timeframe.INTERMEDIATE
        )
        if current_direction is not proposal.intermediate_direction:
            reasons.append(Layer3CancelReason.TREND_DIRECTION_CHANGED)
    if current_context.session_close_utc != proposal.session_close_utc:
        reasons.append(Layer3CancelReason.SESSION_CLOSE_CHANGED)
    if now >= proposal.expires_at_utc:
        reasons.append(Layer3CancelReason.EXPIRED)
    if policy.cancel_at_session_close and now >= current_context.session_close_utc:
        reasons.append(Layer3CancelReason.SESSION_CLOSED)
    if (
        current_context.phase_decision.status is not PhaseDecisionStatus.PUBLISHED
        or current_context.phase_decision.published_phase is None
        or (
            policy.cancel_if_phase_changes
            and current_context.phase_decision.published_phase is not proposal.phase
        )
    ):
        reasons.append(Layer3CancelReason.PHASE_CHANGED)
    if current_signal_strength < policy.minimum_signal_strength:
        reasons.append(Layer3CancelReason.SIGNAL_DECAYED)
    if quote.timestamp_utc < proposal.quote_time_utc:
        reasons.append(Layer3CancelReason.QUOTE_ORDER_VIOLATION)
    if quote.source != proposal.quote_source:
        reasons.append(Layer3CancelReason.QUOTE_SOURCE_CHANGED)

    quote_age = now - quote.timestamp_utc
    quote_age_seconds = (
        Decimal(quote_age.days * 86400)
        + Decimal(quote_age.seconds)
        + Decimal(quote_age.microseconds) / Decimal(1_000_000)
    )
    if quote_age_seconds > policy.maximum_quote_age_seconds:
        reasons.append(Layer3CancelReason.QUOTE_STALE)
    spread_ticks = quote.spread / current_context.instrument.tick_size
    if spread_ticks > policy.maximum_spread_ticks:
        reasons.append(Layer3CancelReason.SPREAD_WIDENED)
    distance_ticks = abs(quote.midpoint - proposal.limit_price) / proposal.tick_size
    if distance_ticks > policy.maximum_distance_from_limit_ticks:
        reasons.append(Layer3CancelReason.PRICE_MOVED)

    unique_reasons = tuple(dict.fromkeys(reasons))
    return Layer3CancellationDecision(
        status=(
            Layer3CancellationStatus.CANCEL_REMAINDER
            if unique_reasons
            else Layer3CancellationStatus.KEEP_WORKING
        ),
        reasons=unique_reasons,
        evaluated_at_utc=now,
    )
