"""Causal, session-bounded Layer 3 action outcomes and training samples."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import product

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

    @field_validator("version")
    @classmethod
    def normalize_version(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("version must not be empty")
        return normalized

    @field_validator("maximum_limit_offset_ticks", "maximum_order_lifetime_seconds", mode="before")
    @classmethod
    def validate_integer_policy(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("Layer 3 label policy limits must be integers")
        return value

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


class Layer3ActionOutcome(BaseModel):
    """Observed outcome for one side/offset candidate from a common reference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    side: Layer3Side
    limit_offset_ticks: int = Field(ge=0, le=100)
    filled: bool
    realized_net_edge_atr: Decimal | None = None

    @field_validator("side")
    @classmethod
    def validate_action_side(cls, value: Layer3Side) -> Layer3Side:
        if value is Layer3Side.ABSTAIN:
            raise ValueError("action outcomes must be BUY or SELL")
        return value

    @field_validator("limit_offset_ticks", mode="before")
    @classmethod
    def validate_offset_integer(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("limit_offset_ticks must be an integer")
        return value

    @field_validator("filled", mode="before")
    @classmethod
    def validate_filled_type(cls, value: bool) -> bool:
        if not isinstance(value, bool):
            raise TypeError("filled must be boolean")
        return value

    @field_validator("limit_offset_ticks", mode="before")
    @classmethod
    def validate_offset_integer(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("limit_offset_ticks must be an integer")
        return value

    @field_validator("filled", mode="before")
    @classmethod
    def validate_filled_boolean(cls, value: bool) -> bool:
        if not isinstance(value, bool):
            raise TypeError("filled must be boolean")
        return value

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

    @model_validator(mode="after")
    def validate_fill_outcome(self) -> Layer3ActionOutcome:
        if self.filled and self.realized_net_edge_atr is None:
            raise ValueError("filled actions require realized net edge")
        if not self.filled and self.realized_net_edge_atr is not None:
            raise ValueError("unfilled actions cannot declare realized net edge")
        return self


class Layer3ExecutionLabel(BaseModel):
    """Complete action grid and its best net-edge target for one 1H context."""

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
    action_outcomes: tuple[Layer3ActionOutcome, ...]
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
        "source_assessment_id",
        "session_schedule_version",
        "cost_model_version",
        "execution_source",
        "label_method",
        "label_version",
    )
    @classmethod
    def normalize_identifiers(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Layer 3 label identifiers must not be empty")
        return normalized

    @field_validator("reference_time_utc", "target_end_time_utc", "session_close_utc")
    @classmethod
    def normalize_timestamps(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Layer 3 label timestamps must be timezone-aware")
        return value.astimezone(UTC)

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
        if self.action_outcomes != tuple(
            sorted(
                self.action_outcomes,
                key=lambda item: (item.side.value, item.limit_offset_ticks),
            )
        ):
            raise ValueError("action outcomes must use canonical side/offset ordering")
        if not self.cost_model_version.strip() or not self.execution_source.strip():
            raise ValueError("execution source and cost model version are required")
        payload = _label_payload(
            symbol=self.symbol,
            source_assessment_id=self.source_assessment_id,
            layer2_decision_id=self.layer2_decision_id,
            reference_time_utc=self.reference_time_utc,
            target_end_time_utc=self.target_end_time_utc,
            session_close_utc=self.session_close_utc,
            session_schedule_version=self.session_schedule_version,
            side=self.side,
            action_outcomes=self.action_outcomes,
            cost_model_version=self.cost_model_version,
            execution_source=self.execution_source,
            label_method=self.label_method,
            label_version=self.label_version,
            label_policy_digest=self.label_policy_digest,
        )
        serialized = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        if hashlib.sha256(serialized.encode("utf-8")).hexdigest() != self.label_id:
            raise ValueError("label_id must match the canonical execution outcome")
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


def _label_payload(
    *,
    symbol: str,
    source_assessment_id: str,
    layer2_decision_id: str,
    reference_time_utc: datetime,
    target_end_time_utc: datetime,
    session_close_utc: datetime,
    session_schedule_version: str,
    side: Layer3Side,
    action_outcomes: tuple[Layer3ActionOutcome, ...],
    cost_model_version: str,
    execution_source: str,
    label_method: str,
    label_version: str,
    label_policy_digest: str,
) -> dict[str, object]:
    return {
        "symbol": symbol.strip().upper(),
        "source_assessment_id": source_assessment_id,
        "layer2_decision_id": layer2_decision_id,
        "reference_time_utc": reference_time_utc.astimezone(UTC).isoformat(),
        "target_end_time_utc": target_end_time_utc.astimezone(UTC).isoformat(),
        "session_close_utc": session_close_utc.astimezone(UTC).isoformat(),
        "session_schedule_version": session_schedule_version.strip(),
        "side": side.value,
        "action_outcomes": [
            item.model_dump(mode="json") for item in action_outcomes
        ],
        "cost_model_version": cost_model_version.strip(),
        "execution_source": execution_source.strip(),
        "label_method": label_method.strip(),
        "label_version": label_version.strip(),
        "label_policy_digest": label_policy_digest,
    }


def build_layer3_training_sample(
    features: Layer3FeatureVector,
    *,
    action_outcomes: tuple[Layer3ActionOutcome, ...],
    target_end_time_utc: datetime,
    session_schedule_version: str,
    cost_model_version: str,
    execution_source: str,
    label_method: str,
    label_version: str,
    policy: Layer3LabelPolicy,
) -> Layer3TrainingSample:
    if not isinstance(features, Layer3FeatureVector):
        raise TypeError("features must be a Layer3FeatureVector")
    if not isinstance(policy, Layer3LabelPolicy):
        raise TypeError("policy must be a Layer3LabelPolicy")
    if not isinstance(target_end_time_utc, datetime) or target_end_time_utc.tzinfo is None:
        raise ValueError("target_end_time_utc must be timezone-aware")
    if not isinstance(action_outcomes, tuple) or not action_outcomes:
        raise TypeError("action_outcomes must be a non-empty tuple")
    if any(not isinstance(item, Layer3ActionOutcome) for item in action_outcomes):
        raise TypeError("action_outcomes must contain Layer3ActionOutcome values")

    expected = {
        (side, offset)
        for side, offset in product(
            (Layer3Side.BUY, Layer3Side.SELL),
            range(policy.maximum_limit_offset_ticks + 1),
        )
    }
    actual = {(item.side, item.limit_offset_ticks) for item in action_outcomes}
    if actual != expected or len(action_outcomes) != len(expected):
        raise Layer3TrainingDataError(
            "action outcomes must contain every BUY/SELL offset exactly once"
        )

    action_outcomes = tuple(
        sorted(action_outcomes, key=lambda item: (item.side.value, item.limit_offset_ticks))
    )
    eligible = tuple(
        item
        for item in action_outcomes
        if item.filled
        and item.realized_net_edge_atr is not None
        and item.realized_net_edge_atr >= policy.minimum_net_edge_atr
    )
    if eligible:
        best_edge = max(item.realized_net_edge_atr for item in eligible)
        best_candidates = tuple(
            item for item in eligible if item.realized_net_edge_atr == best_edge
        )
        best_sides = {item.side for item in best_candidates}
        if len(best_sides) == 1:
            best = min(best_candidates, key=lambda item: item.limit_offset_ticks)
            side = best.side
        else:
            side = Layer3Side.ABSTAIN
    else:
        side = Layer3Side.ABSTAIN
    reference = features.reference_time_utc
    target_end = target_end_time_utc.astimezone(UTC)
    if target_end - features.reference_time_utc > timedelta(
        seconds=policy.maximum_order_lifetime_seconds
    ):
        raise Layer3TrainingDataError("execution outcome exceeds configured order lifetime")
    session_close = features.session_close_utc
    policy_digest = layer3_label_policy_digest(policy)
    payload = _label_payload(
        symbol=features.symbol,
        source_assessment_id=features.source_assessment_id,
        layer2_decision_id=features.layer2_decision_id,
        reference_time_utc=reference,
        target_end_time_utc=target_end,
        session_close_utc=session_close,
        session_schedule_version=session_schedule_version,
        side=side,
        action_outcomes=action_outcomes,
        cost_model_version=cost_model_version,
        execution_source=execution_source,
        label_method=label_method,
        label_version=label_version,
        label_policy_digest=policy_digest,
    )
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    label = Layer3ExecutionLabel(
        label_id=hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
        **payload,
    )
    try:
        return Layer3TrainingSample(features=features, label=label)
    except ValueError as exc:
        raise Layer3TrainingDataError(str(exc)) from exc
