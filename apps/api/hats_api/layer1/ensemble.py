"""Calibrated probability ensembling with explicit model-subset validation."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
from enum import StrEnum
from types import MappingProxyType

from hats_api.layer1.contracts import (
    AssessmentAvailability,
    Layer1Timeframe,
    MarketDimension,
    ModelFamily,
)


class EnsembleError(ValueError):
    """Raised when model predictions or ensemble policy violate their contract."""


class CalibrationStatus(StrEnum):
    CALIBRATED = "calibrated"
    UNCALIBRATED = "uncalibrated"
    FAILED = "failed"


DIMENSION_CLASS_LABELS: Mapping[MarketDimension, tuple[str, ...]] = MappingProxyType({
    MarketDimension.DIRECTION: ("bullish", "bearish", "neutral"),
    MarketDimension.TREND_STRENGTH: ("strong", "moderate", "weak", "absent"),
    MarketDimension.VOLATILITY_CONDITION: ("low", "normal", "high", "extreme"),
    MarketDimension.VOLATILITY_DYNAMICS: ("expanding", "stable", "contracting"),
    MarketDimension.MARKET_STRUCTURE: ("trending", "ranging", "transitional"),
    MarketDimension.ENVIRONMENTAL_STABILITY: (
        "stable",
        "deteriorating",
        "unstable",
        "transitioning",
    ),
})
_ALL_MODEL_FAMILIES = frozenset(ModelFamily)
_PROBABILITY_TOLERANCE = Decimal("0.000001")


@dataclass(frozen=True, slots=True)
class ModelPrediction:
    """One estimator's calibrated probability output for one target task."""

    model_family: ModelFamily
    model_id: str
    dimension: MarketDimension
    timeframe: Layer1Timeframe
    probabilities: Mapping[str, Decimal] | None
    calibration_status: CalibrationStatus
    calibration_version: str | None
    model_healthy: bool = True
    distribution_shift_detected: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model_family, ModelFamily):
            raise EnsembleError("model_family must be a ModelFamily")
        if not isinstance(self.dimension, MarketDimension):
            raise EnsembleError("dimension must be a MarketDimension")
        if not isinstance(self.timeframe, Layer1Timeframe):
            raise EnsembleError("timeframe must be a Layer1Timeframe")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise EnsembleError("model_id must be a non-empty string")
        object.__setattr__(self, "model_id", self.model_id.strip())
        if not isinstance(self.calibration_status, CalibrationStatus):
            raise EnsembleError("calibration_status must be a CalibrationStatus")
        if not isinstance(self.model_healthy, bool):
            raise EnsembleError("model_healthy must be boolean")
        if not isinstance(self.distribution_shift_detected, bool):
            raise EnsembleError("distribution_shift_detected must be boolean")
        if self.calibration_status is CalibrationStatus.CALIBRATED:
            if not isinstance(self.calibration_version, str) or not self.calibration_version.strip():
                raise EnsembleError("calibrated outputs require a calibration version")
            object.__setattr__(self, "calibration_version", self.calibration_version.strip())

        if self.probabilities is None:
            if (
                self.model_healthy
                and self.calibration_status is CalibrationStatus.CALIBRATED
                and not self.distribution_shift_detected
            ):
                raise EnsembleError("healthy calibrated model output requires probabilities")
            return

        expected = set(DIMENSION_CLASS_LABELS[self.dimension])
        values = dict(self.probabilities)
        if set(values) != expected:
            raise EnsembleError("model probabilities must contain every target class exactly")
        for label, probability in values.items():
            if isinstance(probability, (bool, float)) or not isinstance(probability, Decimal):
                raise EnsembleError(f"probability for {label} must be Decimal")
            if not probability.is_finite() or not Decimal(0) <= probability <= Decimal(1):
                raise EnsembleError("model probabilities must be finite and within [0, 1]")
        if abs(sum(values.values(), Decimal(0)) - Decimal(1)) > _PROBABILITY_TOLERANCE:
            raise EnsembleError("model probabilities must sum to one")
        object.__setattr__(self, "probabilities", MappingProxyType(values))


@dataclass(frozen=True, slots=True)
class EnsemblePolicy:
    """Exact weights for validated model-family subsets; no implicit redistribution."""

    weights_by_member_set: Mapping[
        frozenset[ModelFamily], Mapping[ModelFamily, Decimal]
    ]

    def __post_init__(self) -> None:
        configured: dict[frozenset[ModelFamily], Mapping[ModelFamily, Decimal]] = {}
        for raw_members, raw_weights in self.weights_by_member_set.items():
            members = frozenset(raw_members)
            weights = dict(raw_weights)
            if len(members) not in (2, 3) or not members <= _ALL_MODEL_FAMILIES:
                raise EnsembleError("ensemble subsets must contain two or three known families")
            if set(weights) != set(members):
                raise EnsembleError("weights must be declared for the exact configured subset")
            for family, weight in weights.items():
                if isinstance(weight, (bool, float)) or not isinstance(weight, Decimal):
                    raise EnsembleError(f"weight for {family.value} must be Decimal")
                if not weight.is_finite() or weight <= 0:
                    raise EnsembleError("ensemble weights must be finite and positive")
            if abs(sum(weights.values(), Decimal(0)) - Decimal(1)) > _PROBABILITY_TOLERANCE:
                raise EnsembleError("each configured model subset must have weights summing to one")
            if members in configured:
                raise EnsembleError("duplicate ensemble member subset")
            configured[members] = MappingProxyType(weights)
        object.__setattr__(
            self,
            "weights_by_member_set",
            MappingProxyType(configured),
        )


@dataclass(frozen=True, slots=True)
class EnsemblePrediction:
    """Immutable weighted probability distribution and ensemble provenance."""

    dimension: MarketDimension
    timeframe: Layer1Timeframe
    availability: AssessmentAvailability
    probabilities: Mapping[str, Decimal]
    model_disagreement: Decimal | None
    source_model_ids: tuple[str, ...]
    source_model_families: tuple[ModelFamily, ...]
    calibration_versions: tuple[str, ...]
    abstention_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.dimension, MarketDimension):
            raise EnsembleError("dimension must be a MarketDimension")
        if not isinstance(self.timeframe, Layer1Timeframe):
            raise EnsembleError("timeframe must be a Layer1Timeframe")
        if not isinstance(self.availability, AssessmentAvailability):
            raise EnsembleError("availability must be an AssessmentAvailability")

        model_ids = tuple(self.source_model_ids)
        model_families = tuple(self.source_model_families)
        calibration_versions = tuple(self.calibration_versions)
        reasons = tuple(self.abstention_reasons)
        object.__setattr__(self, "source_model_ids", model_ids)
        object.__setattr__(self, "source_model_families", model_families)
        object.__setattr__(self, "calibration_versions", calibration_versions)
        object.__setattr__(self, "abstention_reasons", reasons)

        if len(model_ids) != len(model_families) or len(model_ids) != len(calibration_versions):
            raise EnsembleError("model provenance sequences must have equal lengths")
        if len(model_ids) != len(set(model_ids)) or any(not item for item in model_ids):
            raise EnsembleError("source model IDs must be unique and non-empty")
        if len(model_families) != len(set(model_families)):
            raise EnsembleError("source model families must be unique")
        if any(not isinstance(item, ModelFamily) for item in model_families):
            raise EnsembleError("source model families must be ModelFamily values")
        if len(reasons) != len(set(reasons)):
            raise EnsembleError("abstention reasons must be unique")

        values = dict(self.probabilities)
        if self.availability is AssessmentAvailability.UNAVAILABLE:
            if values or self.model_disagreement is not None:
                raise EnsembleError("unavailable ensemble cannot publish probabilities")
        else:
            if set(values) != set(DIMENSION_CLASS_LABELS[self.dimension]):
                raise EnsembleError("available ensemble must publish every target class")
            for label, probability in values.items():
                if not isinstance(probability, Decimal) or not probability.is_finite():
                    raise EnsembleError(f"ensemble probability for {label} must be finite Decimal")
                if not Decimal(0) <= probability <= Decimal(1):
                    raise EnsembleError("ensemble probabilities must be within [0, 1]")
            if abs(sum(values.values(), Decimal(0)) - Decimal(1)) > _PROBABILITY_TOLERANCE:
                raise EnsembleError("ensemble probabilities must sum to one")
            if (
                not isinstance(self.model_disagreement, Decimal)
                or not self.model_disagreement.is_finite()
            ):
                raise EnsembleError("available ensemble requires finite model disagreement")
            if not Decimal(0) <= self.model_disagreement <= Decimal(1):
                raise EnsembleError("model disagreement must be within [0, 1]")
            if len(model_ids) != (
                3 if self.availability is AssessmentAvailability.FULL else 2
            ):
                raise EnsembleError("ensemble availability does not match model count")
            if any(not version for version in calibration_versions):
                raise EnsembleError("available ensemble requires calibration provenance")
        object.__setattr__(self, "probabilities", MappingProxyType(values))


def equal_weight_ensemble_policy(
    *,
    validated_pairs: Sequence[frozenset[ModelFamily]] = (),
) -> EnsemblePolicy:
    """Create an equal-weight baseline; two-model pairs are included only if declared."""
    weights: dict[frozenset[ModelFamily], Mapping[ModelFamily, Decimal]] = {
        _ALL_MODEL_FAMILIES: {
            family: Decimal(1) / Decimal(3) for family in _ALL_MODEL_FAMILIES
        }
    }
    for pair in validated_pairs:
        members = frozenset(pair)
        if len(members) != 2:
            raise EnsembleError("each validated pair must contain exactly two model families")
        weights[members] = {family: Decimal(1) / Decimal(2) for family in members}
    return EnsemblePolicy(weights)


def _entropy(probabilities: Mapping[str, Decimal]) -> Decimal:
    entropy = Decimal(0)
    for probability in probabilities.values():
        if probability > 0:
            entropy -= probability * probability.ln()
    return entropy


def _weighted_probability_ensemble(
    predictions: Sequence[ModelPrediction],
    weights: Mapping[ModelFamily, Decimal],
    labels: tuple[str, ...],
) -> dict[str, Decimal]:
    probabilities = {
        label: sum(
            (
                weights[prediction.model_family] * prediction.probabilities[label]
                for prediction in predictions
            ),
            Decimal(0),
        )
        for label in labels
    }
    residual = Decimal(1) - sum(probabilities.values(), Decimal(0))
    if residual:
        largest_label = max(labels, key=probabilities.__getitem__)
        probabilities[largest_label] += residual
    return probabilities


def _normalized_jensen_shannon_divergence(
    predictions: Sequence[ModelPrediction],
    weights: Mapping[ModelFamily, Decimal],
    ensemble: Mapping[str, Decimal],
) -> Decimal:
    if all(
        prediction.probabilities == predictions[0].probabilities
        for prediction in predictions[1:]
    ):
        return Decimal(0)
    class_count = len(ensemble)
    mixture_entropy = _entropy(ensemble)
    weighted_entropy = sum(
        (
            weights[prediction.model_family] * _entropy(prediction.probabilities)
            for prediction in predictions
        ),
        Decimal(0),
    )
    divergence = (mixture_entropy - weighted_entropy) / Decimal(class_count).ln()
    if abs(divergence) < Decimal("1e-24"):
        return Decimal(0)
    return min(Decimal(1), max(Decimal(0), divergence))


def _unavailable(
    dimension: MarketDimension,
    timeframe: Layer1Timeframe,
    predictions: Sequence[ModelPrediction],
    reasons: Sequence[str],
) -> EnsemblePrediction:
    ordered = tuple(sorted(predictions, key=lambda item: item.model_family.value))
    return EnsemblePrediction(
        dimension=dimension,
        timeframe=timeframe,
        availability=AssessmentAvailability.UNAVAILABLE,
        probabilities={},
        model_disagreement=None,
        source_model_ids=tuple(item.model_id for item in ordered),
        source_model_families=tuple(item.model_family for item in ordered),
        calibration_versions=tuple(
            item.calibration_version or "" for item in ordered
        ),
        abstention_reasons=tuple(dict.fromkeys(reasons)),
    )


def calculate_probability_ensemble(
    predictions: Sequence[ModelPrediction],
    *,
    dimension: MarketDimension,
    timeframe: Layer1Timeframe,
    policy: EnsemblePolicy,
) -> EnsemblePrediction:
    """Aggregate calibrated model probabilities using an explicitly validated subset.

    CatBoost, LightGBM, and Ridge are treated as peer estimators only after
    calibration. Raw Ridge scores are not accepted. A two-model result is
    DEGRADED only when that exact family pair has separately configured
    weights; no surviving weights are silently renormalized.
    """
    if not isinstance(dimension, MarketDimension):
        raise EnsembleError("dimension must be a MarketDimension")
    if not isinstance(timeframe, Layer1Timeframe):
        raise EnsembleError("timeframe must be a Layer1Timeframe")
    if not isinstance(policy, EnsemblePolicy):
        raise EnsembleError("policy must be an EnsemblePolicy")

    supplied = tuple(predictions)
    if any(not isinstance(item, ModelPrediction) for item in supplied):
        raise EnsembleError("predictions must contain only ModelPrediction instances")
    if any(item.dimension is not dimension or item.timeframe is not timeframe for item in supplied):
        raise EnsembleError("all model outputs must target the same dimension and timeframe")
    families = tuple(item.model_family for item in supplied)
    if len(families) != len(set(families)):
        raise EnsembleError("at most one output per model family is permitted")

    valid: list[ModelPrediction] = []
    reasons: list[str] = []
    for prediction in supplied:
        family = prediction.model_family.value
        if not prediction.model_healthy:
            reasons.append(f"model_unhealthy:{family}")
        if prediction.calibration_status is not CalibrationStatus.CALIBRATED:
            reasons.append(f"calibration_not_valid:{family}")
        if prediction.distribution_shift_detected:
            reasons.append(f"distribution_shift:{family}")
        if (
            prediction.model_healthy
            and prediction.calibration_status is CalibrationStatus.CALIBRATED
            and not prediction.distribution_shift_detected
            and prediction.probabilities is not None
        ):
            valid.append(prediction)

    if len(valid) < 2:
        reasons.append("insufficient_healthy_calibrated_models")
        return _unavailable(dimension, timeframe, valid, reasons)

    ordered = tuple(sorted(valid, key=lambda item: item.model_family.value))
    member_set = frozenset(item.model_family for item in ordered)
    weights = policy.weights_by_member_set.get(member_set)
    if weights is None:
        reasons.append("model_subset_not_validated")
        return _unavailable(dimension, timeframe, ordered, reasons)

    labels = DIMENSION_CLASS_LABELS[dimension]
    try:
        with localcontext() as context:
            context.prec = 28
            probabilities = _weighted_probability_ensemble(ordered, weights, labels)
            disagreement = _normalized_jensen_shannon_divergence(
                ordered,
                weights,
                probabilities,
            )
    except (DecimalException, ZeroDivisionError) as exc:
        raise EnsembleError("probability aggregation failed") from exc

    return EnsemblePrediction(
        dimension=dimension,
        timeframe=timeframe,
        availability=(
            AssessmentAvailability.FULL
            if len(ordered) == 3
            else AssessmentAvailability.DEGRADED
        ),
        probabilities=probabilities,
        model_disagreement=disagreement,
        source_model_ids=tuple(item.model_id for item in ordered),
        source_model_families=tuple(item.model_family for item in ordered),
        calibration_versions=tuple(item.calibration_version or "" for item in ordered),
        abstention_reasons=tuple(dict.fromkeys(reasons)),
    )
