"""Calibrated Layer 2 phase publication policy with conservative abstention."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, localcontext

from hats_api.inference import ValidatedModelInput
from hats_api.layer1.contracts import (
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
from hats_api.layer2.contracts import (
    Layer2PhasePrediction,
    MarketPhase,
    PhaseDirection,
    PhasePublicationStatus,
)
from hats_api.layer2.model_contract import PHASE_FEATURES


class PhaseClassificationError(ValueError):
    """Raised when phase probabilities or publication policy are invalid."""


_PHASE_ORDER = tuple(item.value for item in MarketPhase)
_DIRECTION_MAP = {
    DirectionClass.BULLISH: PhaseDirection.BULLISH,
    DirectionClass.BEARISH: PhaseDirection.BEARISH,
    DirectionClass.NEUTRAL: PhaseDirection.NEUTRAL,
}


def _unit_interval(value: Decimal, name: str) -> Decimal:
    if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
        raise PhaseClassificationError(f"{name} must be Decimal")
    if not value.is_finite() or not Decimal(0) <= value <= Decimal(1):
        raise PhaseClassificationError(f"{name} must be finite and within [0, 1]")
    return value


@dataclass(frozen=True, slots=True)
class PhaseDecisionPolicy:
    """Thresholds selected by chronological, cost-aware validation.

    The policy deliberately has no default thresholds: a model is not eligible
    for publication until its thresholds have been selected on out-of-sample
    data using net trading utility rather than classification accuracy alone.
    """

    minimum_confidence: Decimal
    minimum_margin: Decimal
    maximum_normalized_entropy: Decimal

    def __post_init__(self) -> None:
        _unit_interval(self.minimum_confidence, "minimum_confidence")
        _unit_interval(self.minimum_margin, "minimum_margin")
        _unit_interval(
            self.maximum_normalized_entropy,
            "maximum_normalized_entropy",
        )


def normalized_entropy(probabilities: Mapping[str, Decimal]) -> Decimal:
    """Return Shannon entropy normalized to [0, 1] for five classes."""
    if set(probabilities) != set(_PHASE_ORDER):
        raise PhaseClassificationError("all five phase probabilities are required")
    values = tuple(probabilities.values())
    if any(
        isinstance(value, (bool, float))
        or not isinstance(value, Decimal)
        or not value.is_finite()
        or not Decimal(0) <= value <= Decimal(1)
        for value in values
    ):
        raise PhaseClassificationError("entropy inputs must be finite Decimal probabilities")
    if abs(sum(values, Decimal(0)) - Decimal(1)) > Decimal("0.000001"):
        raise PhaseClassificationError("entropy probabilities must sum to one")
    with localcontext() as context:
        context.prec = 28
        entropy = Decimal(0)
        for probability in probabilities.values():
            if probability > 0:
                entropy -= probability * probability.ln()
        return entropy / Decimal(len(probabilities)).ln()


def classify_phase(
    model_input: ValidatedModelInput,
    *,
    probabilities: Mapping[str, Decimal],
    layer1_assessment: Layer1Assessment,
    model_artifact_sha256: str,
    policy: PhaseDecisionPolicy,
    available_at_utc: datetime | None = None,
) -> Layer2PhasePrediction:
    """Publish a phase only when calibrated output clears validated gates.

    NO_TRADE is a first-class supervised outcome and is published whenever it
    is the model's most likely class. Uncertain or directionally unsupported
    predictions abstain; abstention is never interpreted as permission to trade.
    """
    if not isinstance(model_input, ValidatedModelInput):
        raise PhaseClassificationError("model_input must be ValidatedModelInput")
    if model_input.layer != "layer2_phase":
        raise PhaseClassificationError("model input must use the Layer 2 projection")
    if model_input.timeframe != "1h":
        raise PhaseClassificationError("Layer 2 requires completed 1H feature snapshots")
    if set(model_input.features) != set(PHASE_FEATURES):
        raise PhaseClassificationError("model input does not match the canonical Layer 2 feature schema")
    if not isinstance(layer1_assessment, Layer1Assessment):
        raise PhaseClassificationError("layer1_assessment must be Layer1Assessment")
    if (
        layer1_assessment.symbol != model_input.symbol.strip().upper()
        or layer1_assessment.source != model_input.source
        or layer1_assessment.reference_time_utc
        != model_input.candle_close_time_utc.astimezone(UTC)
    ):
        raise PhaseClassificationError(
            "Layer 1 assessment must match the Layer 2 symbol, source, and reference timestamp"
        )
    if not isinstance(policy, PhaseDecisionPolicy):
        raise PhaseClassificationError("policy must be PhaseDecisionPolicy")

    values = dict(probabilities)
    if set(values) != set(_PHASE_ORDER):
        raise PhaseClassificationError("probabilities must contain all five phase classes")
    for label, probability in values.items():
        _unit_interval(probability, f"probability[{label}]")
    if abs(sum(values.values(), Decimal(0)) - Decimal(1)) > Decimal("0.000001"):
        raise PhaseClassificationError("phase probabilities must sum to one")

    candidate_label = max(
        _PHASE_ORDER,
        key=lambda label: values[label],
    )
    candidate = MarketPhase(candidate_label)
    ordered = sorted(values.values(), reverse=True)
    confidence = ordered[0]
    margin = ordered[0] - ordered[1]
    entropy = normalized_entropy(values)
    micro_dimensions = {
        item.dimension: item
        for item in layer1_assessment.dimensions
        if item.timeframe is Layer1Timeframe.MICRO
    }

    def eligible_class(dimension: MarketDimension, expected_type):
        assessment = micro_dimensions.get(dimension)
        if (
            assessment is None
            or assessment.input_quality is not FeatureEligibility.ELIGIBLE
            or not isinstance(assessment.published_class, expected_type)
        ):
            return None
        return assessment.published_class

    direction_class = eligible_class(MarketDimension.DIRECTION, DirectionClass)
    structure_class = eligible_class(
        MarketDimension.MARKET_STRUCTURE, MarketStructureClass
    )
    trend_strength_class = eligible_class(
        MarketDimension.TREND_STRENGTH, TrendStrengthClass
    )
    volatility_class = eligible_class(
        MarketDimension.VOLATILITY_CONDITION, VolatilityConditionClass
    )
    stability_class = eligible_class(
        MarketDimension.ENVIRONMENTAL_STABILITY, EnvironmentalStabilityClass
    )
    phase_direction = _DIRECTION_MAP[direction_class or DirectionClass.NEUTRAL]

    now = available_at_utc or datetime.now(UTC)
    if now.tzinfo is None or now.utcoffset() is None:
        raise PhaseClassificationError("available_at_utc must be timezone-aware")
    now = now.astimezone(UTC)
    if now < model_input.candle_close_time_utc.astimezone(UTC):
        raise PhaseClassificationError("phase output cannot precede its feature reference time")
    if layer1_assessment.available_at_utc > now:
        raise PhaseClassificationError(
            "Layer 1 assessment is not yet available at the phase evaluation time"
        )

    reasons: list[str] = []
    if candidate is not MarketPhase.NO_TRADE:
        if confidence < policy.minimum_confidence:
            reasons.append("below_minimum_confidence")
        if margin < policy.minimum_margin:
            reasons.append("below_minimum_margin")
        if entropy > policy.maximum_normalized_entropy:
            reasons.append("above_maximum_entropy")
        if phase_direction is PhaseDirection.NEUTRAL:
            reasons.append("directional_layer1_context_unavailable")
        if structure_class is None:
            reasons.append("layer1_market_structure_unavailable")
        if volatility_class is None:
            reasons.append("layer1_volatility_context_unavailable")
        if stability_class is None:
            reasons.append("layer1_stability_context_unavailable")
        if stability_class in {
            EnvironmentalStabilityClass.DETERIORATING,
            EnvironmentalStabilityClass.UNSTABLE,
        }:
            reasons.append("layer1_environmental_instability")
        if volatility_class is VolatilityConditionClass.EXTREME:
            reasons.append("layer1_extreme_volatility")
        if (
            stability_class is EnvironmentalStabilityClass.TRANSITIONING
            and candidate is not MarketPhase.BREAKOUT
        ):
            reasons.append("layer1_environment_transition_requires_breakout_phase")
        if candidate in {
            MarketPhase.TREND_CONTINUATION,
            MarketPhase.TREND_PULLBACK,
        }:
            if structure_class is not MarketStructureClass.TRENDING:
                reasons.append("layer1_market_structure_mismatch")
            if trend_strength_class not in {
                TrendStrengthClass.STRONG,
                TrendStrengthClass.MODERATE,
            }:
                reasons.append("layer1_trend_strength_insufficient")
        elif candidate is MarketPhase.RANGE_ROTATION:
            if structure_class is not MarketStructureClass.RANGING:
                reasons.append("layer1_market_structure_mismatch")
            if volatility_class is VolatilityConditionClass.HIGH:
                reasons.append("layer1_range_rotation_high_volatility")
        elif (
            candidate is MarketPhase.BREAKOUT
            and structure_class is not MarketStructureClass.TRANSITIONAL
        ):
            reasons.append("layer1_market_structure_mismatch")

    status = (
        PhasePublicationStatus.ABSTAINED
        if reasons
        else PhasePublicationStatus.PUBLISHED
    )
    published = None if reasons else candidate
    return Layer2PhasePrediction(
        symbol=model_input.symbol,
        source=model_input.source,
        timeframe="1h",
        reference_time_utc=model_input.candle_close_time_utc,
        available_at_utc=now,
        feature_set_version=model_input.feature_set_version,
        feature_schema_version=model_input.feature_schema_version,
        feature_digest=model_input.feature_digest,
        model_id=model_input.model_id,
        model_version=model_input.model_version,
        model_artifact_sha256=model_artifact_sha256,
        direction=phase_direction,
        candidate_phase=candidate,
        published_phase=published,
        probabilities=values,
        confidence=confidence,
        margin=margin,
        normalized_entropy=entropy,
        publication_status=status,
        abstention_reasons=tuple(reasons),
    )
