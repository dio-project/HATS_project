"""Causal, session-bounded Layer 3 execution labels and training samples."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Mapping

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hats_api.layer3.contracts import Layer3FeatureVector, Layer3Side


class Layer3TrainingDataError(ValueError):
    """Layer 3 training data violates provenance or execution-label invariants."""


class Layer3LabelPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1, max_length=40)
    maximum_limit_offset_ticks: int = Field(ge=0, le=100)
    maximum_order_lifetime_seconds: int = Field(ge=1, le=3600)
    minimum_net_edge_atr: Decimal = Field(gt=0)

    @field_validator("minimum_net_edge_atr", mode="before")
    @classmethod
    def validate_minimum_edge(cls, value: Decimal) -> Decimal:
        if isinstance(value, (bool, float)):
            raise TypeError("minimum_net_edge_atr must be Decimal")
        try:
            result = value if isinstance(value, Decimal) else Decimal(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("minimum_net_edge_atr must be Decimal") from exc
        if not result.is_finite() or result <= 0:
            raise ValueError("minimum_net_edge_atr must be finite and positive")
        return result


def layer3_label_policy_digest(policy: Layer3LabelPolicy) -> str:
    if not isinstance(policy, Layer3LabelPolicy):
        raise TypeError("policy must be a Layer3LabelPolicy")
    payload = json.dumps(
        policy.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Layer3ExecutionLabel(BaseModel):
    """One observed or simulated limit-order outcome, including its cost model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    symbol: str = Field(min_length=3, max_length=20)
    source_assessment_id: str = Field(min_length=1, max_length=160)
    layer2_decision_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    reference_time_utc: datetime
    target_end_time_utc: datetime
    session_close_utc: datetime
    session_schedule_version: str = Field(min_length=1, max_length=100)
    side: Layer3Side
    limit_offset_ticks: int = Field(ge=0, le=100)
    filled: bool
    realized_net_edge_atr: Decimal | None = None
    cost_model_version: str = Field(min_length=1, max_length=100)
    execution_source: str = Field(min_length=1, max_length=100)
    label_method: str = Field(min_length=1, max_length=80)
    label_version: str = Field(min_length=1, max_length=40)
    label_policy_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("symbol must not be empty")
        return normalized

    @field_validator(
        "reference_time_utc",
        "target_end_time_utc",
        "session_close_utc",
    )
    @classmethod
    def normalize_timestamps(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Layer 3 label timestamps must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("realized_net_edge_atr", mode="before")
    @classmethod
    def validate_realized_edge(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        if isinstance(value, (bool, float)):
            raise TypeError("realized_net_edge_atr must be Decimal")
        try:
            result = value if isinstance(value, Decimal) else Decimal(value)
        except (TypeError, ValueError) as exc:
            raise ValueError("realized_net_edge_atr must be Decimal") from exc
        if not result.is_finite():
            raise ValueError("realized_net_edge_atr must be finite")
        return result

    @field_validator("filled")
    @classmethod
    def validate_filled(cls, value: bool) -> bool:
        if not isinstance(value, bool):
            raise TypeError("filled must be boolean")
        return value

    @model_validator(mode="after")
    def validate_label(self) -> Layer3ExecutionLabel:
        if self.target_end_time_utc <= self.reference_time_utc:
            raise ValueError("execution label target must end after its reference")
        if self.target_end_time_utc > self.session_close_utc:
            raise ValueError("execution label cannot cross the broker session close")
        if self.target_end_time_utc - self.reference_time_utc > timedelta(hours=1):
            raise ValueError("Layer 3 v1 labels cannot exceed the 1H execution horizon")
        if self.session_close_utc <= self.reference_time_utc:
            raise ValueError("session close must follow the execution reference")
        if not self.session_schedule_version.strip():
            raise ValueError("session schedule version must not be empty")
        if self.side is Layer3Side.ABSTAIN:
            if self.limit_offset_ticks != 0 or self.filled or self.realized_net_edge_atr is not None:
                raise ValueError("abstain labels cannot contain order or fill outcomes")
        elif self.filled and self.realized_net_edge_atr is None:
            raise ValueError("filled orders require a realized net edge")
        elif not self.filled and self.realized_net_edge_atr is not None:
            raise ValueError("unfilled orders cannot declare a realized trade edge")
        return self


class Layer3TrainingSample(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    features: Layer3FeatureVector
    label: Layer3ExecutionLabel

    @model_validator(mode="after")
    def validate_sample(self) -> Layer3TrainingSample:
        features = self.features
        label = self.label
        if (
            features.symbol != label.symbol
            or features.source_assessment_id != label.source_assessment_id
            or features.layer2_decision_id != label.layer2_decision_id
            or features.reference_time_utc != label.reference_time_utc
        ):
            raise ValueError("Layer 3 features and execution label provenance must match")
        if label.target_end_time_utc <= features.available_at_utc:
            raise ValueError("execution label must end after all model inputs are available")
        if label.session_close_utc != features.session_close_utc:
            raise ValueError("execution label session close must match feature provenance")
        return self


def build_layer3_training_sample(
    features: Layer3FeatureVector,
    label: Layer3ExecutionLabel,
    *,
    policy: Layer3LabelPolicy,
) -> Layer3TrainingSample:
    if not isinstance(features, Layer3FeatureVector):
        raise TypeError("features must be a Layer3FeatureVector")
    if not isinstance(label, Layer3ExecutionLabel):
        raise TypeError("label must be a Layer3ExecutionLabel")
    if not isinstance(policy, Layer3LabelPolicy):
        raise TypeError("policy must be a Layer3LabelPolicy")
    if label.label_policy_digest != layer3_label_policy_digest(policy):
        raise Layer3TrainingDataError("execution label policy digest does not match")
    if label.limit_offset_ticks > policy.maximum_limit_offset_ticks:
        raise Layer3TrainingDataError("execution label offset exceeds policy maximum")
    if label.target_end_time_utc - label.reference_time_utc > timedelta(
        seconds=policy.maximum_order_lifetime_seconds
    ):
        raise Layer3TrainingDataError("execution label exceeds configured order lifetime")
    if (
        label.side is not Layer3Side.ABSTAIN
        and label.filled
        and label.realized_net_edge_atr < policy.minimum_net_edge_atr
    ):
        raise Layer3TrainingDataError(
            "filled execution label does not meet the minimum net-edge policy"
        )
    try:
        return Layer3TrainingSample(features=features, label=label)
    except ValueError as exc:
        raise Layer3TrainingDataError(str(exc)) from exc
