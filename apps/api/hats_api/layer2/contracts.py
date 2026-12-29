"""Typed Layer 2 phase, inference, and supervised-label contracts.

Layer 2 identifies market phase from validated Layer 1 assessments. It never
creates orders, applies risk limits, or authorizes execution.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hats_api.layer1.contracts import (
    DirectionClass,
    EnvironmentalStabilityClass,
    MarketDimension,
    MarketStructureClass,
    ModelFamily,
    TrendStrengthClass,
    VolatilityConditionClass,
    VolatilityDynamicsClass,
)


class MarketPhase(StrEnum):
    TREND_IMPULSE = "trend_impulse"
    TREND_PULLBACK = "trend_pullback"
    RANGE_ROTATION = "range_rotation"
    BREAKOUT_TRANSITION = "breakout_transition"
    REVERSAL_TRANSITION = "reversal_transition"
    UNRESOLVED = "unresolved"


class PhaseDecisionStatus(StrEnum):
    PUBLISHED = "published"
    ABSTAINED = "abstained"


_LAYER1_PHASE_FEATURE_CLASSES = {
    MarketDimension.DIRECTION: tuple(DirectionClass),
    MarketDimension.TREND_STRENGTH: tuple(TrendStrengthClass),
    MarketDimension.VOLATILITY_CONDITION: tuple(VolatilityConditionClass),
    MarketDimension.VOLATILITY_DYNAMICS: tuple(VolatilityDynamicsClass),
    MarketDimension.MARKET_STRUCTURE: tuple(MarketStructureClass),
    MarketDimension.ENVIRONMENTAL_STABILITY: tuple(EnvironmentalStabilityClass),
}


class ImmutableLayer2Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _symbol(value: str) -> str:
    normalized = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized):
        raise ValueError("symbol must be a normalized instrument identifier")
    return normalized


class Layer2FeatureVector(ImmutableLayer2Model):
    """Causal, normalized projection of one complete Layer 1 assessment."""

    vector_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    schema_version: str = Field(min_length=1, max_length=40)
    symbol: str = Field(min_length=3, max_length=20)
    source_assessment_id: str = Field(min_length=1, max_length=160)
    reference_time_utc: datetime
    available_at_utc: datetime
    layer1_feature_set_version: str = Field(min_length=1, max_length=40)
    values: Mapping[str, Decimal]

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, value: str) -> str:
        return _symbol(value)

    @field_validator("reference_time_utc", "available_at_utc")
    @classmethod
    def validate_timestamps(cls, value: datetime) -> datetime:
        return _utc(value, "timestamp")

    @field_validator("values", mode="before")
    @classmethod
    def validate_values(cls, values: Mapping[str, Decimal]) -> Mapping[str, Decimal]:
        if not isinstance(values, Mapping):
            raise ValueError("feature values must be a mapping")  # noqa: TRY004
        copied = dict(values)
        if not copied:
            raise ValueError("feature vector must not be empty")
        for key, value in tuple(copied.items()):
            if not isinstance(key, str) or not key:
                raise ValueError("feature identifiers must be non-empty strings")
            if isinstance(value, str):
                try:
                    value = Decimal(value)
                except InvalidOperation as exc:
                    raise ValueError(f"feature {key} must be Decimal") from exc
            if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
                raise ValueError(f"feature {key} must be Decimal")  # noqa: TRY004
            if not value.is_finite() or not Decimal(0) <= value <= Decimal(1):
                raise ValueError(f"feature {key} must be finite and within [0, 1]")
            copied[key] = value
        return MappingProxyType(copied)

    @model_validator(mode="after")
    def validate_causality(self) -> Layer2FeatureVector:
        if self.available_at_utc < self.reference_time_utc:
            raise ValueError("Layer 1 inputs cannot be available before reference time")
        expected_ids = {
            "l1." + timeframe + "." + dimension.value + "." + phase_class.value
            for timeframe in ("macro", "intermediate", "micro")
            for dimension, classes in _LAYER1_PHASE_FEATURE_CLASSES.items()
            for phase_class in classes
        }
        if set(self.values) != expected_ids:
            raise ValueError("Layer 2 v1 requires the exact 63-feature Layer 1 schema")
        canonical = json.dumps(
            {
                "schema_version": self.schema_version,
                "assessment_id": self.source_assessment_id,
                "symbol": self.symbol,
                "reference_time_utc": self.reference_time_utc.isoformat(),
                "available_at_utc": self.available_at_utc.isoformat(),
                "feature_set_version": self.layer1_feature_set_version,
                "values": {
                    key: format(value, "f")
                    for key, value in sorted(self.values.items())
                },
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        expected_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if self.vector_id != expected_id:
            raise ValueError("feature vector ID does not match its canonical payload")
        return self


class Layer2PhasePrediction(ImmutableLayer2Model):
    """One calibrated model output tied to an exact feature vector and artifact."""

    symbol: str = Field(min_length=3, max_length=20)
    source_assessment_id: str = Field(min_length=1, max_length=160)
    feature_vector_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    reference_time_utc: datetime
    available_at_utc: datetime
    model_family: ModelFamily
    model_id: str = Field(min_length=1, max_length=100)
    model_version: str = Field(min_length=1, max_length=100)
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_version: str = Field(min_length=1, max_length=100)
    probabilities: Mapping[MarketPhase, Decimal]
    model_disagreement: Decimal = Field(ge=0, le=1)
    model_healthy: bool = True
    distribution_shift_detected: bool = False

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, value: str) -> str:
        return _symbol(value)

    @field_validator("reference_time_utc", "available_at_utc")
    @classmethod
    def validate_timestamps(cls, value: datetime) -> datetime:
        return _utc(value, "timestamp")

    @field_validator("probabilities", mode="before")
    @classmethod
    def validate_probabilities(
        cls,
        values: Mapping[MarketPhase, Decimal],
    ) -> Mapping[MarketPhase, Decimal]:
        copied = {}
        for raw_phase, raw_probability in values.items():
            try:
                phase = (
                    raw_phase
                    if isinstance(raw_phase, MarketPhase)
                    else MarketPhase(raw_phase)
                )
            except ValueError as exc:
                raise ValueError("probability keys must be MarketPhase values") from exc
            if phase in copied:
                raise ValueError("phase probabilities must not contain duplicate classes")
            copied[phase] = raw_probability
        if set(copied) != set(MarketPhase):
            raise ValueError("probabilities must contain every market phase exactly once")
        for phase, probability in tuple(copied.items()):
            if isinstance(probability, str):
                try:
                    probability = Decimal(probability)
                except InvalidOperation as exc:
                    raise ValueError(f"probability for {phase.value} must be Decimal") from exc
            if isinstance(probability, (bool, float)) or not isinstance(probability, Decimal):
                raise ValueError(f"probability for {phase.value} must be Decimal")  # noqa: TRY004
            if not probability.is_finite() or not Decimal(0) <= probability <= Decimal(1):
                raise ValueError("probabilities must be finite and within [0, 1]")
            copied[phase] = probability
        if abs(sum(copied.values(), Decimal(0)) - Decimal(1)) > Decimal("0.000001"):
            raise ValueError("phase probabilities must sum to one")
        return MappingProxyType(copied)

    @field_validator("model_disagreement", mode="before")
    @classmethod
    def validate_disagreement_type(cls, value: Decimal) -> Decimal:
        if isinstance(value, str):
            value = Decimal(value)
        if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
            raise ValueError("model_disagreement must be Decimal")  # noqa: TRY004
        return value

    @field_validator("model_healthy", "distribution_shift_detected", mode="before")
    @classmethod
    def validate_health_flags(cls, value: bool) -> bool:
        if not isinstance(value, bool):
            raise ValueError("model health and shift indicators must be boolean")  # noqa: TRY004
        return value

    @model_validator(mode="after")
    def validate_prediction(self) -> Layer2PhasePrediction:
        if self.available_at_utc < self.reference_time_utc:
            raise ValueError("prediction cannot be available before its reference time")
        return self


class Layer2DecisionPolicy(ImmutableLayer2Model):
    """Explicit confidence, ambiguity, disagreement, and hysteresis limits."""

    entry_min_confidence: Decimal = Field(ge=0, le=1)
    exit_min_confidence: Decimal = Field(ge=0, le=1)
    entry_min_margin: Decimal = Field(ge=0, le=1)
    exit_min_margin: Decimal = Field(ge=-1, le=1)
    entry_max_entropy: Decimal = Field(ge=0, le=1)
    exit_max_entropy: Decimal = Field(ge=0, le=1)
    max_model_disagreement: Decimal = Field(ge=0, le=1)

    @field_validator(
        "entry_min_confidence",
        "exit_min_confidence",
        "entry_min_margin",
        "exit_min_margin",
        "entry_max_entropy",
        "exit_max_entropy",
        "max_model_disagreement",
        mode="before",
    )
    @classmethod
    def validate_decimal_thresholds(cls, value: Decimal) -> Decimal:
        if isinstance(value, str):
            value = Decimal(value)
        if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
            raise ValueError("decision thresholds must be Decimal")  # noqa: TRY004
        if not value.is_finite():
            raise ValueError("decision thresholds must be finite")
        return value

    @model_validator(mode="after")
    def validate_threshold_order(self) -> Layer2DecisionPolicy:
        if self.entry_min_confidence < self.exit_min_confidence:
            raise ValueError("entry confidence must be at least exit confidence")
        if self.entry_min_margin < self.exit_min_margin:
            raise ValueError("entry margin must be at least exit margin")
        if self.entry_max_entropy > self.exit_max_entropy:
            raise ValueError("entry entropy limit must not exceed exit entropy limit")
        return self


class Layer2PhaseDecision(ImmutableLayer2Model):
    """Published or abstained phase decision; never an execution authorization."""

    decision_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    symbol: str = Field(min_length=3, max_length=20)
    source_assessment_id: str = Field(min_length=1, max_length=160)
    feature_vector_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    reference_time_utc: datetime
    available_at_utc: datetime
    model_id: str = Field(min_length=1, max_length=100)
    model_version: str = Field(min_length=1, max_length=100)
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_version: str | None = Field(default=None, min_length=1, max_length=100)
    decision_policy_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    probabilities: Mapping[MarketPhase, Decimal] | None = None
    model_healthy: bool | None = None
    distribution_shift_detected: bool | None = None
    previous_decision_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    previous_published_phase: MarketPhase | None = None
    candidate_phase: MarketPhase
    published_phase: MarketPhase | None
    status: PhaseDecisionStatus
    confidence: Decimal = Field(ge=0, le=1)
    margin: Decimal = Field(ge=0, le=1)
    normalized_entropy: Decimal = Field(ge=0, le=1)
    model_disagreement: Decimal = Field(ge=0, le=1)
    reasons: tuple[str, ...] = ()

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, value: str) -> str:
        return _symbol(value)

    @field_validator("reference_time_utc", "available_at_utc")
    @classmethod
    def validate_timestamps(cls, value: datetime) -> datetime:
        return _utc(value, "timestamp")

    @field_validator("reasons")
    @classmethod
    def normalize_reasons(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(dict.fromkeys(item.strip() for item in values if item.strip()))
        return normalized

    @field_validator("probabilities", mode="before")
    @classmethod
    def validate_decision_probabilities(
        cls,
        values: Mapping[MarketPhase, Decimal],
    ) -> Mapping[MarketPhase, Decimal] | None:
        if values is None:
            return None
        if not isinstance(values, Mapping):
            raise ValueError("decision probabilities must be a mapping")
        copied: dict[MarketPhase, Decimal] = {}
        for raw_phase, raw_probability in values.items():
            phase = raw_phase if isinstance(raw_phase, MarketPhase) else MarketPhase(raw_phase)
            if phase in copied:
                raise ValueError("decision probabilities must not contain duplicate phases")
            probability = raw_probability
            if isinstance(probability, str):
                probability = Decimal(probability)
            if isinstance(probability, (bool, float)) or not isinstance(probability, Decimal):
                raise ValueError("decision probabilities must be Decimal")
            if not probability.is_finite() or not Decimal(0) <= probability <= Decimal(1):
                raise ValueError("decision probabilities must be finite and within [0, 1]")
            copied[phase] = probability
        if set(copied) != set(MarketPhase):
            raise ValueError("decision probabilities must contain all phases exactly once")
        if abs(sum(copied.values(), Decimal(0)) - Decimal(1)) > Decimal("0.000001"):
            raise ValueError("decision probabilities must sum to one")
        return MappingProxyType(copied)

    @field_validator("model_healthy", "distribution_shift_detected", mode="before")
    @classmethod
    def validate_decision_health_flags(cls, value: bool | None) -> bool | None:
        if value is not None and not isinstance(value, bool):
            raise ValueError("decision health and shift flags must be boolean")
        return value

    @field_validator(
        "confidence",
        "margin",
        "normalized_entropy",
        "model_disagreement",
        mode="before",
    )
    @classmethod
    def validate_decision_decimal_types(cls, value: Decimal) -> Decimal:
        if isinstance(value, str):
            value = Decimal(value)
        if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
            raise ValueError("decision metrics must be Decimal")  # noqa: TRY004
        if not value.is_finite():
            raise ValueError("decision metrics must be finite")
        return value

    @model_validator(mode="after")
    def validate_decision(self) -> Layer2PhaseDecision:
        if self.available_at_utc < self.reference_time_utc:
            raise ValueError("decision cannot be available before its reference time")
        audit_fields = (
            self.calibration_version,
            self.decision_policy_digest,
            self.probabilities,
            self.model_healthy,
            self.distribution_shift_detected,
        )
        if any(value is None for value in audit_fields) and not all(
            value is None for value in audit_fields
        ):
            raise ValueError("decision prediction provenance must be complete or entirely legacy")
        if self.previous_decision_id is not None and self.previous_published_phase is None:
            raise ValueError("previous decision ID requires a previous published phase")
        if self.status is PhaseDecisionStatus.PUBLISHED:
            if self.published_phase is None or self.published_phase is MarketPhase.UNRESOLVED:
                raise ValueError("published decisions require a resolved market phase")
        elif self.published_phase is not None:
            raise ValueError("abstained decisions must not publish a market phase")
        if self.probabilities is not None:
            ordered = sorted(self.probabilities.values(), reverse=True)
            expected_candidate = max(
                MarketPhase,
                key=lambda phase: self.probabilities[phase],
            )
            if self.candidate_phase is not expected_candidate:
                raise ValueError("candidate phase must match the highest probability")
            if self.confidence != ordered[0] or self.margin != ordered[0] - ordered[1]:
                raise ValueError("confidence and margin must match the stored probabilities")
            expected_entropy = -sum(
                (
                    probability * probability.ln()
                    for probability in self.probabilities.values()
                    if probability > 0
                ),
                Decimal(0),
            ) / Decimal(len(MarketPhase)).ln()
            if abs(self.normalized_entropy - expected_entropy) > Decimal("0.000001"):
                raise ValueError("normalized entropy must match the stored probabilities")
            if not self.model_healthy or self.distribution_shift_detected:
                if self.status is PhaseDecisionStatus.PUBLISHED:
                    raise ValueError("unhealthy or shifted model decisions cannot be published")
            if (
                self.published_phase is not None
                and self.published_phase is not self.candidate_phase
                and self.published_phase is not self.previous_published_phase
            ):
                raise ValueError("only hysteresis may retain a phase other than the candidate")
        return self


class Layer2PhaseLabel(ImmutableLayer2Model):
    """Outcome-derived training label; target window must end after the input time."""

    label_id: str = Field(min_length=1, max_length=160)
    symbol: str = Field(min_length=3, max_length=20)
    source_assessment_id: str = Field(min_length=1, max_length=160)
    reference_time_utc: datetime
    target_end_time_utc: datetime
    target_window_bars: int = Field(ge=2)
    outcome_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    outcome_json: str = Field(min_length=2, max_length=12000)
    label_policy_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    phase: MarketPhase
    method: str = Field(min_length=1, max_length=80)
    version: str = Field(min_length=1, max_length=40)

    @field_validator("symbol")
    @classmethod
    def validate_symbol(cls, value: str) -> str:
        return _symbol(value)

    @field_validator("reference_time_utc", "target_end_time_utc")
    @classmethod
    def validate_timestamps(cls, value: datetime) -> datetime:
        return _utc(value, "timestamp")

    @field_validator("outcome_json")
    @classmethod
    def validate_outcome_json(cls, value: str) -> str:
        try:
            payload = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError("outcome_json must be valid JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("outcome_json must contain an object")
        canonical = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        if canonical != value:
            raise ValueError("outcome_json must use canonical serialization")
        return value

    @field_validator("target_window_bars")
    @classmethod
    def validate_target_window_bars(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError("target_window_bars must be an integer of at least two")
        return value


    @model_validator(mode="after")
    def validate_target_window(self) -> Layer2PhaseLabel:
        if hashlib.sha256(self.outcome_json.encode("utf-8")).hexdigest() != self.outcome_digest:
            raise ValueError("outcome_digest must match canonical outcome_json")
        outcome = json.loads(self.outcome_json)
        try:
            outcome_reference = datetime.fromisoformat(
                str(outcome["reference_time_utc"]).replace("Z", "+00:00")
            ).astimezone(UTC)
            outcome_end = datetime.fromisoformat(
                str(outcome["target_end_time_utc"]).replace("Z", "+00:00")
            ).astimezone(UTC)
        except (KeyError, ValueError) as exc:
            raise ValueError("outcome_json lacks valid target identity timestamps") from exc
        if (
            outcome.get("symbol") != self.symbol
            or outcome.get("source_assessment_id") != self.source_assessment_id
            or outcome_reference != self.reference_time_utc
            or outcome_end != self.target_end_time_utc
            or outcome.get("target_bar_count") != self.target_window_bars
        ):
            raise ValueError("outcome_json identity does not match the phase label")
        if self.target_end_time_utc <= self.reference_time_utc:
            raise ValueError("label target window must end after its input reference time")
        return self


class Layer2TrainingSample(ImmutableLayer2Model):
    """A causal feature vector paired with a label from a strictly future window."""

    features: Layer2FeatureVector
    label: Layer2PhaseLabel

    @model_validator(mode="after")
    def validate_alignment(self) -> Layer2TrainingSample:
        if self.features.symbol != self.label.symbol:
            raise ValueError("feature and label symbols must match")
        if self.features.source_assessment_id != self.label.source_assessment_id:
            raise ValueError("feature and label must reference the same Layer 1 assessment")
        if self.features.reference_time_utc != self.label.reference_time_utc:
            raise ValueError("feature and label reference times must match")
        if self.label.target_end_time_utc <= self.features.available_at_utc:
            raise ValueError(
                "training label window must end after the feature vector is available"
            )
        return self
