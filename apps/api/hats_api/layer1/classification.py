"""Dimension-level publication policy with explicit abstention and hysteresis."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
from types import MappingProxyType

from hats_api.layer1.contracts import (
    AssessmentAvailability,
    DimensionAssessment,
    DimensionClass,
    DirectionClass,
    EnvironmentalStabilityClass,
    FeatureEligibility,
    MarketDimension,
    MarketStructureClass,
    TrendStrengthClass,
    VolatilityConditionClass,
    VolatilityDynamicsClass,
)
from hats_api.layer1.ensemble import EnsemblePrediction


class ClassificationError(ValueError):
    """Raised when classification policy or decision inputs are invalid."""


_DIMENSION_CLASSES = {
    MarketDimension.DIRECTION: DirectionClass,
    MarketDimension.TREND_STRENGTH: TrendStrengthClass,
    MarketDimension.VOLATILITY_CONDITION: VolatilityConditionClass,
    MarketDimension.VOLATILITY_DYNAMICS: VolatilityDynamicsClass,
    MarketDimension.MARKET_STRUCTURE: MarketStructureClass,
    MarketDimension.ENVIRONMENTAL_STABILITY: EnvironmentalStabilityClass,
}


def _require_decimal(value: Decimal, field: str) -> Decimal:
    if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
        raise ClassificationError(f"{field} must be Decimal")
    if not value.is_finite():
        raise ClassificationError(f"{field} must be finite")
    return value


def _validate_unit_interval(value: Decimal, field: str) -> Decimal:
    result = _require_decimal(value, field)
    if not Decimal(0) <= result <= Decimal(1):
        raise ClassificationError(f"{field} must be within [0, 1]")
    return result


@dataclass(frozen=True, slots=True)
class ClassificationThresholds:
    """Entry/exit boundaries for one independent dimension target."""

    entry_min_confidence: Decimal
    exit_min_confidence: Decimal
    entry_min_margin: Decimal
    exit_min_margin: Decimal
    entry_max_entropy: Decimal
    exit_max_entropy: Decimal
    max_model_disagreement: Decimal

    def __post_init__(self) -> None:
        entry_confidence = _validate_unit_interval(
            self.entry_min_confidence, "entry_min_confidence"
        )
        exit_confidence = _validate_unit_interval(
            self.exit_min_confidence, "exit_min_confidence"
        )
        entry_margin = _validate_unit_interval(
            self.entry_min_margin, "entry_min_margin"
        )
        exit_margin = _require_decimal(self.exit_min_margin, "exit_min_margin")
        if not Decimal(-1) <= exit_margin <= Decimal(1):
            raise ClassificationError("exit_min_margin must be within [-1, 1]")
        entry_entropy = _validate_unit_interval(
            self.entry_max_entropy, "entry_max_entropy"
        )
        exit_entropy = _validate_unit_interval(
            self.exit_max_entropy, "exit_max_entropy"
        )
        _validate_unit_interval(
            self.max_model_disagreement, "max_model_disagreement"
        )
        if entry_confidence < exit_confidence:
            raise ClassificationError(
                "entry confidence threshold must be at least the exit threshold"
            )
        if entry_margin < exit_margin:
            raise ClassificationError(
                "entry margin threshold must be at least the exit threshold"
            )
        if entry_entropy > exit_entropy:
            raise ClassificationError(
                "entry entropy threshold must be no greater than the exit threshold"
            )


@dataclass(frozen=True, slots=True)
class ClassificationPolicy:
    """Explicit per-dimension boundaries; no unvalidated numeric defaults."""

    thresholds_by_dimension: Mapping[MarketDimension, ClassificationThresholds]
    allow_degraded_input: bool = False
    allow_degraded_ensemble: bool = False

    def __post_init__(self) -> None:
        thresholds = dict(self.thresholds_by_dimension)
        if set(thresholds) != set(MarketDimension):
            raise ClassificationError(
                "classification thresholds must cover all six dimensions"
            )
        if any(
            not isinstance(item, ClassificationThresholds)
            for item in thresholds.values()
        ):
            raise ClassificationError(
                "each dimension requires ClassificationThresholds"
            )
        if not isinstance(self.allow_degraded_input, bool):
            raise ClassificationError("allow_degraded_input must be boolean")
        if not isinstance(self.allow_degraded_ensemble, bool):
            raise ClassificationError("allow_degraded_ensemble must be boolean")
        object.__setattr__(
            self,
            "thresholds_by_dimension",
            MappingProxyType(thresholds),
        )


def _normalized_entropy(probabilities: Mapping[str, Decimal]) -> Decimal:
    with localcontext() as context:
        context.prec = 28
        entropy = Decimal(0)
        for probability in probabilities.values():
            if probability > 0:
                entropy -= probability * probability.ln()
        normalized = entropy / Decimal(len(probabilities)).ln()
        return min(Decimal(1), max(Decimal(0), normalized))


def _entry_failures(
    confidence: Decimal,
    margin: Decimal,
    entropy: Decimal,
    thresholds: ClassificationThresholds,
) -> tuple[str, ...]:
    failures: list[str] = []
    if confidence < thresholds.entry_min_confidence:
        failures.append("low_confidence")
    if margin < thresholds.entry_min_margin:
        failures.append("low_margin")
    if entropy > thresholds.entry_max_entropy:
        failures.append("high_entropy")
    return tuple(failures)


def _previous_class_holds(
    previous_class: DimensionClass,
    probabilities: Mapping[str, Decimal],
    entropy: Decimal,
    thresholds: ClassificationThresholds,
) -> bool:
    previous_probability = probabilities[previous_class.value]
    other_maximum = max(
        probability
        for label, probability in probabilities.items()
        if label != previous_class.value
    )
    previous_margin = previous_probability - other_maximum
    return (
        previous_probability >= thresholds.exit_min_confidence
        and previous_margin >= thresholds.exit_min_margin
        and entropy <= thresholds.exit_max_entropy
    )


def _abstained(
    ensemble: EnsemblePrediction,
    input_quality: FeatureEligibility,
    reasons: tuple[str, ...],
) -> DimensionAssessment:
    return DimensionAssessment(
        dimension=ensemble.dimension,
        timeframe=ensemble.timeframe,
        input_quality=input_quality,
        abstention_reasons=tuple(dict.fromkeys(reasons)),
    )


def classify_dimension(
    ensemble: EnsemblePrediction,
    *,
    input_quality: FeatureEligibility,
    policy: ClassificationPolicy,
    previous_published_class: DimensionClass | None = None,
) -> DimensionAssessment:
    """Select a candidate class, apply abstention gates, then publish with hysteresis.

    The function consumes only calibrated ensemble probabilities. It never
    trains models, changes Layer 4 risk policy, or authorizes a trade.
    """
    if not isinstance(ensemble, EnsemblePrediction):
        raise ClassificationError("ensemble must be an EnsemblePrediction")
    if not isinstance(input_quality, FeatureEligibility):
        raise ClassificationError("input_quality must be a FeatureEligibility")
    if not isinstance(policy, ClassificationPolicy):
        raise ClassificationError("policy must be a ClassificationPolicy")

    dimension = ensemble.dimension
    class_enum = _DIMENSION_CLASSES[dimension]
    if previous_published_class is not None and not isinstance(
        previous_published_class, class_enum
    ):
        raise ClassificationError(
            "previous published class does not match the selected dimension"
        )
    thresholds = policy.thresholds_by_dimension[dimension]

    if input_quality not in {
        FeatureEligibility.ELIGIBLE,
        FeatureEligibility.DEGRADED,
    }:
        return _abstained(
            ensemble,
            input_quality,
            (f"input_quality_{input_quality.value}",),
        )

    if ensemble.availability is AssessmentAvailability.UNAVAILABLE:
        return _abstained(
            ensemble,
            input_quality,
            ("ensemble_unavailable", *ensemble.abstention_reasons),
        )

    probabilities = dict(ensemble.probabilities)
    classes = tuple(class_enum)
    candidate_class = max(
        classes,
        key=lambda item: probabilities[item.value],
    )
    ordered_probabilities = sorted(probabilities.values(), reverse=True)
    confidence = ordered_probabilities[0]
    candidate_margin = ordered_probabilities[0] - ordered_probabilities[1]
    entropy = _normalized_entropy(probabilities)
    disagreement = ensemble.model_disagreement
    if disagreement is None:
        raise ClassificationError("available ensemble is missing model disagreement")

    hard_abstentions: list[str] = []
    if input_quality is FeatureEligibility.DEGRADED and not policy.allow_degraded_input:
        hard_abstentions.append("degraded_input")
    if (
        ensemble.availability is AssessmentAvailability.DEGRADED
        and not policy.allow_degraded_ensemble
    ):
        hard_abstentions.append("degraded_ensemble")
    if disagreement > thresholds.max_model_disagreement:
        hard_abstentions.append("high_model_disagreement")
    if candidate_margin == 0:
        hard_abstentions.append("ambiguous_top_class")
    if hard_abstentions:
        return DimensionAssessment(
            dimension=dimension,
            timeframe=ensemble.timeframe,
            candidate_class=candidate_class,
            published_class=None,
            class_probabilities=probabilities,
            confidence=confidence,
            normalized_entropy=entropy,
            model_disagreement=disagreement,
            candidate_margin=candidate_margin,
            input_quality=input_quality,
            abstention_reasons=tuple(hard_abstentions),
        )

    entry_failures = _entry_failures(
        confidence,
        candidate_margin,
        entropy,
        thresholds,
    )
    published_class: DimensionClass | None = None
    abstention_reasons: tuple[str, ...] = ()

    if previous_published_class is None:
        if entry_failures:
            abstention_reasons = entry_failures
        else:
            published_class = candidate_class
    elif candidate_class is previous_published_class:
        if _previous_class_holds(
            previous_published_class,
            probabilities,
            entropy,
            thresholds,
        ):
            published_class = previous_published_class
        else:
            abstention_reasons = ("previous_class_exit_threshold_failed",)
    elif not entry_failures:
        published_class = candidate_class
    elif _previous_class_holds(
        previous_published_class,
        probabilities,
        entropy,
        thresholds,
    ):
        published_class = previous_published_class
    else:
        abstention_reasons = (
            *entry_failures,
            "previous_class_exit_threshold_failed",
        )

    return DimensionAssessment(
        dimension=dimension,
        timeframe=ensemble.timeframe,
        candidate_class=candidate_class,
        published_class=published_class,
        class_probabilities=probabilities,
        confidence=confidence,
        normalized_entropy=entropy,
        model_disagreement=disagreement,
        candidate_margin=candidate_margin,
        input_quality=input_quality,
        abstention_reasons=abstention_reasons,
    )
