"""Typed, immutable domain contracts for Layer 1 environment assessment.

These contracts describe data and model outputs only. They do not authorize
orders, enforce risk limits, or contain broker/execution behaviour.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Layer1Timeframe(StrEnum):
    MACRO = "macro"
    INTERMEDIATE = "intermediate"
    MICRO = "micro"


class MarketDimension(StrEnum):
    DIRECTION = "direction"
    TREND_STRENGTH = "trend_strength"
    VOLATILITY_CONDITION = "volatility_condition"
    VOLATILITY_DYNAMICS = "volatility_dynamics"
    MARKET_STRUCTURE = "market_structure"
    ENVIRONMENTAL_STABILITY = "environmental_stability"


class DirectionClass(StrEnum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class TrendStrengthClass(StrEnum):
    STRONG = "strong"
    MODERATE = "moderate"
    WEAK = "weak"
    ABSENT = "absent"


class VolatilityConditionClass(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    EXTREME = "extreme"


class VolatilityDynamicsClass(StrEnum):
    EXPANDING = "expanding"
    STABLE = "stable"
    CONTRACTING = "contracting"


class MarketStructureClass(StrEnum):
    TRENDING = "trending"
    RANGING = "ranging"
    TRANSITIONAL = "transitional"


class EnvironmentalStabilityClass(StrEnum):
    STABLE = "stable"
    DETERIORATING = "deteriorating"
    UNSTABLE = "unstable"
    TRANSITIONING = "transitioning"


DimensionClass = (
    DirectionClass
    | TrendStrengthClass
    | VolatilityConditionClass
    | VolatilityDynamicsClass
    | MarketStructureClass
    | EnvironmentalStabilityClass
)

_DIMENSION_CLASSES: dict[MarketDimension, type[StrEnum]] = {
    MarketDimension.DIRECTION: DirectionClass,
    MarketDimension.TREND_STRENGTH: TrendStrengthClass,
    MarketDimension.VOLATILITY_CONDITION: VolatilityConditionClass,
    MarketDimension.VOLATILITY_DYNAMICS: VolatilityDynamicsClass,
    MarketDimension.MARKET_STRUCTURE: MarketStructureClass,
    MarketDimension.ENVIRONMENTAL_STABILITY: EnvironmentalStabilityClass,
}


class FeatureEligibility(StrEnum):
    ELIGIBLE = "eligible"
    DEGRADED = "degraded"
    INSUFFICIENT_DATA = "insufficient_data"
    INVALID_INPUT = "invalid_input"
    NOT_APPLICABLE = "not_applicable"


class MissingReason(StrEnum):
    MISSING = "missing"
    STALE = "stale"
    INVALID = "invalid"
    INSUFFICIENT_HISTORY = "insufficient_history"
    MISALIGNED = "misaligned"
    REFERENCE_UNAVAILABLE = "reference_unavailable"
    NOT_COMPUTED = "not_computed"
    NOT_APPLICABLE = "not_applicable"


class AssessmentAvailability(StrEnum):
    FULL = "full"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


class CrossTimeframeRelationship(StrEnum):
    ALIGNED = "aligned"
    PARTIALLY_ALIGNED = "partially_aligned"
    CONFLICTING = "conflicting"
    INSUFFICIENT_DATA = "insufficient_data"


class DisagreementSeverity(StrEnum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class ModelFamily(StrEnum):
    CATBOOST = "catboost"
    LIGHTGBM = "lightgbm"
    RIDGE = "ridge"


def _normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return value.astimezone(UTC)


class ImmutableContract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class FeatureValue(ImmutableContract):
    """One versioned feature value with explicit eligibility semantics."""

    feature_id: str = Field(min_length=1, max_length=160)
    feature_version: str = Field(min_length=1, max_length=40)
    value: Decimal | None
    eligibility: FeatureEligibility
    missing_reason: MissingReason | None = None

    @field_validator("value")
    @classmethod
    def validate_finite_value(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and not value.is_finite():
            raise ValueError("feature value must be finite")
        return value

    @model_validator(mode="after")
    def validate_eligibility_contract(self) -> FeatureValue:
        value_is_usable = self.eligibility in {
            FeatureEligibility.ELIGIBLE,
            FeatureEligibility.DEGRADED,
        }
        if value_is_usable and self.value is None:
            raise ValueError("eligible or degraded feature values must be present")
        if not value_is_usable and self.value is not None:
            raise ValueError("ineligible feature values must not contain a numeric value")
        if self.value is None and self.missing_reason is None:
            raise ValueError("missing feature values require an explicit missing reason")
        if self.value is not None and self.missing_reason is not None:
            raise ValueError("present feature values must not have a missing reason")
        if (
            self.eligibility is FeatureEligibility.NOT_APPLICABLE
            and self.missing_reason is not MissingReason.NOT_APPLICABLE
        ):
            raise ValueError("not_applicable eligibility requires not_applicable reason")
        return self


class ModelArtifactReference(ImmutableContract):
    """Exact model artifact identity used to produce an assessment."""

    family: ModelFamily
    model_id: str = Field(min_length=1, max_length=100)
    model_version: str = Field(min_length=1, max_length=100)
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class DimensionAssessment(ImmutableContract):
    """Classification result for one dimension and one Layer 1 timeframe."""

    dimension: MarketDimension
    timeframe: Layer1Timeframe
    candidate_class: DimensionClass | None = None
    published_class: DimensionClass | None = None
    class_probabilities: dict[str, Decimal] = Field(default_factory=dict)
    confidence: Decimal | None = Field(default=None, ge=0, le=1)
    normalized_entropy: Decimal | None = Field(default=None, ge=0, le=1)
    model_disagreement: Decimal | None = Field(default=None, ge=0, le=1)
    candidate_margin: Decimal | None = Field(default=None, ge=0, le=1)
    input_quality: FeatureEligibility = FeatureEligibility.ELIGIBLE
    abstention_reasons: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def coerce_classification_for_dimension(cls, value):
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        try:
            dimension = MarketDimension(data["dimension"])
        except (KeyError, TypeError, ValueError):
            return data
        expected_class = _DIMENSION_CLASSES[dimension]
        for field_name in ("candidate_class", "published_class"):
            classification = data.get(field_name)
            if classification is None or isinstance(classification, expected_class):
                continue
            raw_value = (
                classification.value
                if isinstance(classification, StrEnum)
                else classification
            )
            try:
                data[field_name] = expected_class(raw_value)
            except (TypeError, ValueError):
                continue
        return data

    @field_validator("class_probabilities")
    @classmethod
    def validate_probabilities(
        cls, values: dict[str, Decimal]
    ) -> dict[str, Decimal]:
        for label, probability in values.items():
            if not label:
                raise ValueError("probability class labels must not be empty")
            if not probability.is_finite() or not Decimal(0) <= probability <= Decimal(1):
                raise ValueError("class probabilities must be finite and within [0, 1]")
        if values and abs(sum(values.values(), Decimal(0)) - Decimal(1)) > Decimal("0.000001"):
            raise ValueError("class probabilities must sum to 1")
        return values

    @model_validator(mode="after")
    def validate_dimension_classification(self) -> DimensionAssessment:
        expected_class = _DIMENSION_CLASSES[self.dimension]
        allowed_labels = {item.value for item in expected_class}
        if any(label not in allowed_labels for label in self.class_probabilities):
            raise ValueError("probability labels do not belong to the selected dimension")
        for classification in (self.candidate_class, self.published_class):
            if classification is not None and not isinstance(classification, expected_class):
                raise ValueError("classification type does not match selected dimension")
        if self.class_probabilities:
            ordered_probabilities = sorted(
                self.class_probabilities.values(),
                reverse=True,
            )
            maximum = ordered_probabilities[0]
            if self.candidate_class is None:
                raise ValueError("probability output requires a candidate class")
            if self.class_probabilities[self.candidate_class.value] != maximum:
                raise ValueError("candidate class must have the maximum probability")
            if self.confidence != maximum:
                raise ValueError("confidence must equal the maximum class probability")
            if self.candidate_margin is not None:
                if len(ordered_probabilities) < 2:
                    raise ValueError("candidate margin requires at least two classes")
                expected_margin = ordered_probabilities[0] - ordered_probabilities[1]
                if abs(self.candidate_margin - expected_margin) > Decimal("0.000001"):
                    raise ValueError("candidate margin must match the top-two probability gap")
        elif (
            self.candidate_class is not None
            or self.confidence is not None
            or self.candidate_margin is not None
        ):
            raise ValueError("candidate class, confidence, and margin require class probabilities")
        if self.candidate_class is None and not self.abstention_reasons:
            raise ValueError("abstained classifications require an explicit reason")
        if len(self.abstention_reasons) != len(set(self.abstention_reasons)):
            raise ValueError("abstention reasons must be unique")
        return self


class CrossTimeframeAssessment(ImmutableContract):
    """Relationship between Macro, Intermediate, and Micro assessments."""

    dimension: MarketDimension
    relationship: CrossTimeframeRelationship
    severity: DisagreementSeverity | None = None
    macro_assessment_id: str | None = None
    intermediate_assessment_id: str | None = None
    micro_assessment_id: str | None = None
    disagreement_persistence_bars: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def validate_relationship_severity(self) -> CrossTimeframeAssessment:
        if self.relationship is CrossTimeframeRelationship.INSUFFICIENT_DATA:
            if self.severity is not None:
                raise ValueError("insufficient data must not be assigned disagreement severity")
        elif self.severity is None:
            raise ValueError("assessable relationships require disagreement severity")
        return self


class Layer1Assessment(ImmutableContract):
    """Immutable, provenance-carrying Layer 1 assessment envelope."""

    schema_version: Literal[1] = 1
    assessment_id: str = Field(min_length=1, max_length=160)
    symbol: str = Field(min_length=1, max_length=20)
    reference_time_utc: datetime
    available_at_utc: datetime
    feature_set_version: str = Field(min_length=1, max_length=40)
    model_bundle_version: str = Field(min_length=1, max_length=100)
    availability: AssessmentAvailability
    dimensions: tuple[DimensionAssessment, ...] = ()
    cross_timeframe: tuple[CrossTimeframeAssessment, ...] = ()
    model_artifacts: tuple[ModelArtifactReference, ...] = ()

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized):
            raise ValueError("symbol must be a normalized instrument identifier")
        return normalized

    @field_validator("reference_time_utc", "available_at_utc")
    @classmethod
    def normalize_timestamps(cls, value: datetime) -> datetime:
        return _normalize_utc(value)

    @model_validator(mode="after")
    def validate_assessment_identity(self) -> Layer1Assessment:
        if self.available_at_utc < self.reference_time_utc:
            raise ValueError("assessment cannot be available before its reference time")
        dimension_keys = [
            (item.dimension, item.timeframe) for item in self.dimensions
        ]
        if len(dimension_keys) != len(set(dimension_keys)):
            raise ValueError("assessment contains duplicate dimension/timeframe results")
        cross_dimensions = [item.dimension for item in self.cross_timeframe]
        if len(cross_dimensions) != len(set(cross_dimensions)):
            raise ValueError("assessment contains duplicate cross-timeframe dimensions")
        if self.availability is AssessmentAvailability.UNAVAILABLE and self.dimensions:
            raise ValueError("unavailable assessment must not publish dimension results")
        if self.availability is AssessmentAvailability.FULL:
            expected = {
                (dimension, timeframe)
                for dimension in MarketDimension
                for timeframe in Layer1Timeframe
            }
            if set(dimension_keys) != expected:
                raise ValueError("full assessment requires all six dimensions on all timeframes")
        return self
