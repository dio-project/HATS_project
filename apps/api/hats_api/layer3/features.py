"""Causal Layer 3 features combining Layer 1/2 context and live quote state."""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal

from hats_api.layer1.contracts import Layer1Assessment
from hats_api.layer2.contracts import Layer2PhaseDecision, PhaseDecisionStatus
from hats_api.layer2.features import build_layer2_feature_vector
from hats_api.layer3.contracts import Layer3EntryContext, Layer3FeatureVector

_PHASES = (
    "trend_impulse",
    "trend_pullback",
    "range_rotation",
    "breakout_transition",
    "reversal_transition",
    "unresolved",
)


class Layer3FeatureError(ValueError):
    """Layer 3 input context cannot be converted into model features."""


def build_layer3_feature_vector(
    context: Layer3EntryContext,
) -> Layer3FeatureVector:
    """Build 84 deterministic features without future data or risk-layer inputs."""
    if not isinstance(context, Layer3EntryContext):
        raise TypeError("context must be a Layer3EntryContext")
    if not isinstance(context.assessment, Layer1Assessment):
        raise Layer3FeatureError("context assessment must be a Layer1Assessment")
    if not isinstance(context.phase_decision, Layer2PhaseDecision):
        raise Layer3FeatureError("context phase decision must be a Layer2PhaseDecision")
    if (
        context.phase_decision.status is not PhaseDecisionStatus.PUBLISHED
        or context.phase_decision.published_phase is None
    ):
        raise Layer3FeatureError("Layer 3 features require a published Layer 2 phase")

    layer2_features = build_layer2_feature_vector(context.assessment)
    values = dict(layer2_features.values)
    phase = context.phase_decision.published_phase
    for phase_name in _PHASES:
        values[f"l2.phase.{phase_name}"] = (
            Decimal(1) if phase.value == phase_name else Decimal(0)
        )
    values.update(
        {
            "l2.confidence": context.phase_decision.confidence,
            "l2.margin": context.phase_decision.margin,
            "l2.entropy": context.phase_decision.normalized_entropy,
            "l2.model_disagreement": context.phase_decision.model_disagreement,
        }
    )

    quote = context.quote
    candle = context.candle
    instrument = context.instrument
    atr = context.atr_at_reference
    midpoint = quote.midpoint
    candle_range = candle.high - candle.low
    seconds_to_close = (
        Decimal((context.session_close_utc - context.now_utc).days * 86400)
        + Decimal((context.session_close_utc - context.now_utc).seconds)
        + Decimal((context.session_close_utc - context.now_utc).microseconds) / Decimal(1_000_000)
    )
    quote_age = context.now_utc - quote.timestamp_utc
    quote_delay = quote.timestamp_utc - candle.close_time_utc
    values.update(
        {
            "market.spread_ticks": quote.spread / instrument.tick_size,
            "market.quote_age_seconds": (
                Decimal(quote_age.days * 86400)
                + Decimal(quote_age.seconds)
                + Decimal(quote_age.microseconds) / Decimal(1_000_000)
            ),
            "market.quote_delay_seconds": (
                Decimal(quote_delay.days * 86400)
                + Decimal(quote_delay.seconds)
                + Decimal(quote_delay.microseconds) / Decimal(1_000_000)
            ),
            "market.mid_vs_candle_close_atr": (midpoint - candle.close) / atr,
            "candle.body_atr": (candle.close - candle.open) / atr,
            "candle.range_atr": candle_range / atr,
            "candle.upper_wick_atr": (
                candle.high - max(candle.open, candle.close)
            ) / atr,
            "candle.lower_wick_atr": (
                min(candle.open, candle.close) - candle.low
            ) / atr,
            "candle.close_location": (
                (candle.close - candle.low) / candle_range
                if candle_range > 0
                else Decimal("0.5")
            ),
            "instrument.tick_size_atr": instrument.tick_size / atr,
            "session.seconds_to_close": seconds_to_close,
        }
    )
    if len(values) != 84:
        raise Layer3FeatureError("Layer 3 v1 feature schema must contain exactly 84 values")

    canonical = json.dumps(
        {
            "schema_version": "layer3-entry-v1",
            "symbol": context.assessment.symbol,
            "source_assessment_id": context.assessment.assessment_id,
            "layer1_feature_set_version": context.assessment.feature_set_version,
            "layer2_decision_id": context.phase_decision.decision_id,
            "reference_time_utc": context.assessment.reference_time_utc.isoformat(),
            "available_at_utc": context.now_utc.isoformat(),
            "quote_source": quote.source,
            "quote_time_utc": quote.timestamp_utc.isoformat(),
            "session_close_utc": context.session_close_utc.isoformat(),
            "values": {key: format(value, "f") for key, value in sorted(values.items())},
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    vector_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return Layer3FeatureVector(
        vector_id=vector_id,
        symbol=context.assessment.symbol,
        source_assessment_id=context.assessment.assessment_id,
        layer1_feature_set_version=context.assessment.feature_set_version,
        layer2_decision_id=context.phase_decision.decision_id,
        reference_time_utc=context.assessment.reference_time_utc,
        available_at_utc=context.now_utc,
        quote_source=quote.source,
        quote_time_utc=quote.timestamp_utc,
        session_close_utc=context.session_close_utc,
        values=values,
    )
