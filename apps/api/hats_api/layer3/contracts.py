"""Layer 3 tactical entry contracts; no risk authorization or broker commands."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hats_api.layer1.contracts import DirectionClass, Layer1Assessment, ModelFamily
from hats_api.layer1.market_primitives import MidpointOHLC
from hats_api.layer2.contracts import Layer2PhaseDecision, MarketPhase


class Layer3Side(StrEnum):
    BUY = "buy"
    SELL = "sell"
    ABSTAIN = "abstain"


class Layer3DecisionStatus(StrEnum):
    PROPOSED = "proposed"
    ABSTAINED = "abstained"


class Layer3CancellationStatus(StrEnum):
    KEEP_WORKING = "keep_working"
    CANCEL_REMAINDER = "cancel_remainder"


class Layer3CancelReason(StrEnum):
    EXPIRED = "expired"
    SESSION_CLOSED = "session_closed"
    PHASE_CHANGED = "phase_changed"
    SIGNAL_DECAYED = "signal_decayed"
    QUOTE_STALE = "quote_stale"
    SPREAD_WIDENED = "spread_widened"
    PRICE_MOVED = "price_moved"
    QUOTE_SOURCE_CHANGED = "quote_source_changed"
    QUOTE_ORDER_VIOLATION = "quote_order_violation"
    CONTEXT_CHANGED = "context_changed"
    FEATURE_SET_CHANGED = "feature_set_changed"
    MODEL_VERSION_CHANGED = "model_version_changed"
    TREND_DIRECTION_CHANGED = "trend_direction_changed"
    INSTRUMENT_SPEC_CHANGED = "instrument_spec_changed"
    SESSION_CLOSE_CHANGED = "session_close_changed"


class Layer3ModelState(StrEnum):
    CANDIDATE = "candidate"
    SHADOW = "shadow"
    APPROVED = "approved"
    RETIRED = "retired"


class Layer3ModelError(ValueError):
    """Layer 3 model or artifact contract is invalid."""


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _decimal(value: Decimal, field: str) -> Decimal:
    if isinstance(value, str):
        try:
            value = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"{field} must be Decimal") from exc
    if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
        raise ValueError(f"{field} must be Decimal")  # noqa: TRY004
    if not value.is_finite():
        raise ValueError(f"{field} must be finite")
    return value


class ImmutableLayer3Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Layer3InstrumentSpec(ImmutableLayer3Model):
    symbol: str = Field(min_length=3, max_length=20)
    tick_size: Decimal = Field(gt=0)

    @field_validator("tick_size", mode="before")
    @classmethod
    def validate_tick_size(cls, value: Decimal) -> Decimal:
        return _decimal(value, "tick_size")

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("symbol must not be empty")
        return normalized


class Layer3QuoteSnapshot(ImmutableLayer3Model):
    symbol: str = Field(min_length=3, max_length=20)
    source: str = Field(min_length=1, max_length=100)
    timestamp_utc: datetime
    bid: Decimal = Field(gt=0)
    ask: Decimal = Field(gt=0)

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("symbol must not be empty")
        return normalized

    @field_validator("source")
    @classmethod
    def normalize_source(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("source must not be empty")
        return normalized

    @field_validator("timestamp_utc")
    @classmethod
    def normalize_timestamp(cls, value: datetime) -> datetime:
        return _utc(value, "quote timestamp")

    @field_validator("bid", "ask", mode="before")
    @classmethod
    def validate_price(cls, value: Decimal) -> Decimal:
        return _decimal(value, "quote price")

    @model_validator(mode="after")
    def validate_quote(self) -> Layer3QuoteSnapshot:
        if self.ask < self.bid:
            raise ValueError("ask must be greater than or equal to bid")
        return self

    @property
    def midpoint(self) -> Decimal:
        return (self.bid + self.ask) / Decimal(2)

    @property
    def spread(self) -> Decimal:
        return self.ask - self.bid


class Layer3EntryContext(ImmutableLayer3Model):
    """All causal context needed for one 1H tactical proposal."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    assessment: Layer1Assessment
    phase_decision: Layer2PhaseDecision
    quote: Layer3QuoteSnapshot
    candle: MidpointOHLC
    instrument: Layer3InstrumentSpec
    atr_at_reference: Decimal = Field(gt=0)
    now_utc: datetime
    session_close_utc: datetime

    @field_validator("atr_at_reference", mode="before")
    @classmethod
    def validate_atr(cls, value: Decimal) -> Decimal:
        return _decimal(value, "atr_at_reference")

    @field_validator("now_utc", "session_close_utc")
    @classmethod
    def normalize_times(cls, value: datetime) -> datetime:
        return _utc(value, "context timestamp")

    @model_validator(mode="after")
    def validate_context(self) -> Layer3EntryContext:
        if (
            self.assessment.symbol != self.phase_decision.symbol
            or self.assessment.assessment_id != self.phase_decision.source_assessment_id
            or self.assessment.reference_time_utc != self.phase_decision.reference_time_utc
        ):
            raise ValueError("Layer 1 and Layer 2 provenance must match")
        if self.instrument.symbol != self.assessment.symbol:
            raise ValueError("instrument specification symbol does not match context")
        if self.quote.symbol != self.assessment.symbol:
            raise ValueError("quote symbol does not match context")
        if self.candle.close_time_utc != self.assessment.reference_time_utc:
            raise ValueError("1H execution candle must close at the Layer 1 reference time")
        if self.candle.close_time_utc - self.candle.open_time_utc != timedelta(hours=1):
            raise ValueError("Layer 3 execution candle must be exactly 1H")
        if self.quote.timestamp_utc < self.phase_decision.available_at_utc:
            raise ValueError("quote must be at or after Layer 2 decision availability")
        if self.quote.timestamp_utc > self.now_utc:
            raise ValueError("quote timestamp cannot be in the future")
        if self.session_close_utc <= self.assessment.reference_time_utc:
            raise ValueError("broker session close must follow the reference candle")
        if self.phase_decision.available_at_utc > self.now_utc:
            raise ValueError("Layer 2 decision cannot be available in the future")
        if self.phase_decision.available_at_utc < self.assessment.available_at_utc:
            raise ValueError("Layer 2 decision cannot predate Layer 1 assessment availability")
        for price in (self.quote.bid, self.quote.ask):
            if price % self.instrument.tick_size != 0:
                raise ValueError("quote prices must align to the instrument tick size")
        return self


class Layer3FeatureVector(ImmutableLayer3Model):
    vector_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    schema_version: str = "layer3-entry-v1"
    symbol: str
    source_assessment_id: str
    layer1_feature_set_version: str
    layer2_decision_id: str
    reference_time_utc: datetime
    available_at_utc: datetime
    quote_source: str
    quote_time_utc: datetime
    session_close_utc: datetime
    values: Mapping[str, Decimal]

    @field_validator(
        "reference_time_utc",
        "available_at_utc",
        "quote_time_utc",
        "session_close_utc",
    )
    @classmethod
    def normalize_timestamps(cls, value: datetime) -> datetime:
        return _utc(value, "feature timestamp")

    @field_validator("values", mode="before")
    @classmethod
    def validate_values(cls, values: Mapping[str, Decimal]) -> Mapping[str, Decimal]:
        if not isinstance(values, Mapping):
            raise ValueError("feature values must be a mapping")  # noqa: TRY004
        copied = {}
        for key, raw_value in values.items():
            if not isinstance(key, str) or not key:
                raise ValueError("feature identifiers must be non-empty strings")
            value = _decimal(raw_value, key)
            copied[key] = value
        return MappingProxyType(copied)

    @model_validator(mode="after")
    def validate_identity(self) -> Layer3FeatureVector:
        if self.schema_version != "layer3-entry-v1":
            raise ValueError("unsupported Layer 3 feature schema version")
        l1_ids = {key for key in self.values if key.startswith("l1.")}
        expected_extra_ids = {
            "l2.phase." + phase
            for phase in (
                "trend_impulse",
                "trend_pullback",
                "range_rotation",
                "breakout_transition",
                "reversal_transition",
                "unresolved",
            )
        } | {
            "l2.confidence",
            "l2.margin",
            "l2.entropy",
            "l2.model_disagreement",
            "market.spread_ticks",
            "market.quote_age_seconds",
            "market.quote_delay_seconds",
            "market.mid_vs_candle_close_atr",
            "candle.body_atr",
            "candle.range_atr",
            "candle.upper_wick_atr",
            "candle.lower_wick_atr",
            "candle.close_location",
            "instrument.tick_size_atr",
            "session.seconds_to_close",
        }
        if len(l1_ids) != 63 or set(self.values) - l1_ids != expected_extra_ids:
            raise ValueError("Layer 3 v1 requires the exact 84-feature schema")
        if self.available_at_utc < self.reference_time_utc:
            raise ValueError("feature vector cannot be available before reference time")
        canonical = json.dumps(
            {
                "schema_version": self.schema_version,
                "symbol": self.symbol,
                "source_assessment_id": self.source_assessment_id,
                "layer1_feature_set_version": self.layer1_feature_set_version,
                "layer2_decision_id": self.layer2_decision_id,
                "reference_time_utc": self.reference_time_utc.isoformat(),
                "available_at_utc": self.available_at_utc.isoformat(),
                "quote_source": self.quote_source,
                "quote_time_utc": self.quote_time_utc.isoformat(),
                "session_close_utc": self.session_close_utc.isoformat(),
                "values": {key: format(value, "f") for key, value in sorted(self.values.items())},
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        expected_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if expected_id != self.vector_id:
            raise ValueError("Layer 3 feature vector ID does not match its payload")
        return self


class Layer3Prediction(ImmutableLayer3Model):
    symbol: str
    source_assessment_id: str
    layer2_decision_id: str
    feature_vector_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    reference_time_utc: datetime
    available_at_utc: datetime
    model_family: ModelFamily
    model_id: str = Field(min_length=1, max_length=100)
    model_version: str = Field(min_length=1, max_length=100)
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_version: str = Field(min_length=1, max_length=100)
    cost_model_version: str = Field(min_length=1, max_length=100)
    side_probabilities: Mapping[Layer3Side, Decimal]
    limit_offset_ticks: int
    expected_net_edge_atr: Decimal
    estimated_fill_probability: Decimal = Field(ge=0, le=1)
    signal_strength: Decimal = Field(ge=0, le=1)
    model_disagreement: Decimal = Field(ge=0, le=1)
    model_healthy: bool = True
    distribution_shift_detected: bool = False

    @field_validator("reference_time_utc", "available_at_utc")
    @classmethod
    def normalize_timestamps(cls, value: datetime) -> datetime:
        return _utc(value, "prediction timestamp")

    @field_validator(
        "expected_net_edge_atr",
        "estimated_fill_probability",
        "signal_strength",
        "model_disagreement",
        mode="before",
    )
    @classmethod
    def validate_decimal_metrics(cls, value: Decimal) -> Decimal:
        return _decimal(value, "prediction metric")

    @field_validator("limit_offset_ticks", mode="before")
    @classmethod
    def validate_offset(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("limit_offset_ticks must be a non-negative integer")
        return value

    @field_validator("side_probabilities", mode="before")
    @classmethod
    def validate_side_probabilities(
        cls,
        values: Mapping[Layer3Side, Decimal],
    ) -> Mapping[Layer3Side, Decimal]:
        if not isinstance(values, Mapping):
            raise ValueError("side probabilities must be a mapping")  # noqa: TRY004
        copied: dict[Layer3Side, Decimal] = {}
        for raw_side, raw_probability in values.items():
            side = raw_side if isinstance(raw_side, Layer3Side) else Layer3Side(raw_side)
            probability = _decimal(raw_probability, "side probability")
            if not Decimal(0) <= probability <= Decimal(1):
                raise ValueError("side probabilities must be within [0, 1]")
            copied[side] = probability
        if set(copied) != set(Layer3Side):
            raise ValueError("side probabilities must include BUY, SELL, and ABSTAIN")
        if abs(sum(copied.values(), Decimal(0)) - Decimal(1)) > Decimal("0.000001"):
            raise ValueError("side probabilities must sum to one")
        return MappingProxyType(copied)

    @field_validator("model_healthy", "distribution_shift_detected", mode="before")
    @classmethod
    def validate_model_flags(cls, value: bool) -> bool:
        if not isinstance(value, bool):
            raise ValueError("model flags must be boolean")  # noqa: TRY004
        return value

    @field_validator("symbol")
    @classmethod
    def normalize_prediction_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("prediction symbol must not be empty")
        return normalized

    @model_validator(mode="after")
    def validate_prediction(self) -> Layer3Prediction:
        if self.available_at_utc < self.reference_time_utc:
            raise ValueError("prediction cannot be available before its reference time")
        if not self.calibration_version or not self.cost_model_version:
            raise ValueError("calibration and transaction-cost model versions are required")
        return self


class Layer3DecisionPolicy(ImmutableLayer3Model):
    minimum_side_probability: Decimal = Field(gt=Decimal("0.5"), le=1)
    minimum_side_margin: Decimal = Field(gt=0, le=1)
    minimum_expected_net_edge_atr: Decimal = Field(gt=0)
    minimum_fill_probability: Decimal = Field(ge=0, le=1)
    minimum_signal_strength: Decimal = Field(ge=0, le=1)
    maximum_model_disagreement: Decimal = Field(ge=0, le=1)
    maximum_spread_ticks: Decimal = Field(gt=0)
    maximum_quote_age_seconds: int
    maximum_limit_offset_ticks: int
    maximum_order_lifetime_seconds: int

    @field_validator(
        "minimum_side_probability",
        "minimum_side_margin",
        "minimum_expected_net_edge_atr",
        "minimum_fill_probability",
        "minimum_signal_strength",
        "maximum_model_disagreement",
        "maximum_spread_ticks",
        mode="before",
    )
    @classmethod
    def validate_decimal_policy(cls, value: Decimal) -> Decimal:
        return _decimal(value, "Layer 3 policy threshold")

    @field_validator(
        "maximum_quote_age_seconds",
        "maximum_limit_offset_ticks",
        "maximum_order_lifetime_seconds",
        mode="before",
    )
    @classmethod
    def validate_integer_policy(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("Layer 3 integer policy values must be non-negative integers")
        return value

    @model_validator(mode="after")
    def validate_policy(self) -> Layer3DecisionPolicy:
        if self.maximum_quote_age_seconds < 1:
            raise ValueError("maximum_quote_age_seconds must be positive")
        if self.maximum_order_lifetime_seconds < 1:
            raise ValueError("maximum_order_lifetime_seconds must be positive")
        if self.maximum_order_lifetime_seconds > 3600:
            raise ValueError("1H limit proposals cannot live longer than one execution candle")
        return self


class Layer3OrderProposal(ImmutableLayer3Model):
    proposal_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    symbol: str
    side: Layer3Side
    phase: MarketPhase
    limit_price: Decimal = Field(gt=0)
    tick_size: Decimal = Field(gt=0)
    limit_offset_ticks: int
    created_at_utc: datetime
    expires_at_utc: datetime
    session_close_utc: datetime
    reference_time_utc: datetime
    quote_time_utc: datetime
    quote_source: str
    source_assessment_id: str
    layer1_feature_set_version: str
    layer1_model_bundle_version: str
    intermediate_direction: DirectionClass
    layer2_decision_id: str
    layer2_model_id: str
    layer2_model_version: str
    layer2_artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    feature_vector_id: str
    model_id: str
    model_version: str
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_version: str = Field(min_length=1, max_length=100)
    cost_model_version: str = Field(min_length=1, max_length=100)
    expected_net_edge_atr: Decimal
    estimated_fill_probability: Decimal
    signal_strength: Decimal

    @field_validator(
        "created_at_utc",
        "expires_at_utc",
        "session_close_utc",
        "reference_time_utc",
        "quote_time_utc",
    )
    @classmethod
    def normalize_times(cls, value: datetime) -> datetime:
        return _utc(value, "proposal timestamp")

    @field_validator(
        "limit_price",
        "tick_size",
        "expected_net_edge_atr",
        "estimated_fill_probability",
        "signal_strength",
        mode="before",
    )
    @classmethod
    def validate_proposal_decimals(cls, value: Decimal) -> Decimal:
        return _decimal(value, "proposal metric")

    @field_validator("limit_offset_ticks", mode="before")
    @classmethod
    def validate_proposal_offset(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("limit_offset_ticks must be a non-negative integer")
        return value

    def _identity_payload(self) -> dict[str, object]:
        return {
            "symbol": self.symbol,
            "source_assessment_id": self.source_assessment_id,
            "layer1_feature_set_version": self.layer1_feature_set_version,
            "layer1_model_bundle_version": self.layer1_model_bundle_version,
            "intermediate_direction": self.intermediate_direction.value,
            "layer2_decision_id": self.layer2_decision_id,
            "layer2_model_id": self.layer2_model_id,
            "layer2_model_version": self.layer2_model_version,
            "layer2_artifact_sha256": self.layer2_artifact_sha256,
            "feature_vector_id": self.feature_vector_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "artifact_sha256": self.artifact_sha256,
            "side": self.side.value,
            "phase": self.phase.value,
            "limit_price": format(self.limit_price, "f"),
            "tick_size": format(self.tick_size, "f"),
            "limit_offset_ticks": self.limit_offset_ticks,
            "quote_source": self.quote_source,
            "quote_time_utc": self.quote_time_utc.isoformat(),
            "session_close_utc": self.session_close_utc.isoformat(),
            "calibration_version": self.calibration_version,
            "cost_model_version": self.cost_model_version,
            "expected_net_edge_atr": format(self.expected_net_edge_atr, "f"),
            "estimated_fill_probability": format(self.estimated_fill_probability, "f"),
            "signal_strength": format(self.signal_strength, "f"),
            "created_at_utc": self.created_at_utc.isoformat(),
            "expires_at_utc": self.expires_at_utc.isoformat(),
        }

    @classmethod
    def create(cls, **values: object) -> Layer3OrderProposal:
        candidate = cls.model_construct(proposal_id="0" * 64, **values)
        digest = hashlib.sha256(
            json.dumps(
                candidate._identity_payload(),
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return cls(proposal_id=digest, **values)

    @model_validator(mode="after")
    def validate_proposal(self) -> Layer3OrderProposal:
        if self.side is Layer3Side.ABSTAIN:
            raise ValueError("order proposal side must be BUY or SELL")
        if self.phase is MarketPhase.TREND_PULLBACK:
            expected_side = (
                Layer3Side.BUY
                if self.intermediate_direction is DirectionClass.BULLISH
                else Layer3Side.SELL
                if self.intermediate_direction is DirectionClass.BEARISH
                else Layer3Side.ABSTAIN
            )
            if self.side is not expected_side:
                raise ValueError("trend pullback proposal must align with Intermediate direction")
        if self.expires_at_utc <= self.created_at_utc:
            raise ValueError("proposal expiry must follow creation")
        if self.expires_at_utc > self.session_close_utc:
            raise ValueError("proposal must expire no later than the broker session close")
        if self.created_at_utc < self.reference_time_utc:
            raise ValueError("proposal cannot be created before its reference candle")
        if self.quote_time_utc < self.reference_time_utc:
            raise ValueError("proposal quote cannot predate its reference candle")
        if self.estimated_fill_probability <= 0 or self.signal_strength <= 0:
            raise ValueError("proposal fill probability and signal strength must be positive")
        if self.expected_net_edge_atr <= 0:
            raise ValueError("proposal must have positive expected net edge")
        if not Decimal(0) < self.estimated_fill_probability <= Decimal(1):
            raise ValueError("proposal fill probability must be within (0, 1]")
        if not Decimal(0) < self.signal_strength <= Decimal(1):
            raise ValueError("proposal signal strength must be within (0, 1]")
        if self.limit_price % self.tick_size != 0:
            raise ValueError("limit price must align to instrument tick size")
        expected_id = hashlib.sha256(
            json.dumps(
                self._identity_payload(),
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if expected_id != self.proposal_id:
            raise ValueError("proposal ID does not match immutable proposal payload")
        return self


class Layer3Decision(ImmutableLayer3Model):
    decision_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    symbol: str
    source_assessment_id: str
    layer2_decision_id: str
    feature_vector_id: str
    model_id: str = Field(min_length=1, max_length=100)
    model_version: str = Field(min_length=1, max_length=100)
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    calibration_version: str = Field(min_length=1, max_length=100)
    cost_model_version: str = Field(min_length=1, max_length=100)
    reference_time_utc: datetime
    available_at_utc: datetime
    status: Layer3DecisionStatus
    proposal: Layer3OrderProposal | None
    reasons: tuple[str, ...]

    @field_validator("reference_time_utc", "available_at_utc")
    @classmethod
    def normalize_times(cls, value: datetime) -> datetime:
        return _utc(value, "decision timestamp")

    @model_validator(mode="after")
    def validate_decision(self) -> Layer3Decision:
        if self.status is Layer3DecisionStatus.PROPOSED and self.proposal is None:
            raise ValueError("proposed decision must include an order proposal")
        if self.available_at_utc < self.reference_time_utc:
            raise ValueError("decision cannot be available before its reference time")
        if self.proposal is not None and (
            self.proposal.symbol != self.symbol
            or self.proposal.source_assessment_id != self.source_assessment_id
            or self.proposal.layer2_decision_id != self.layer2_decision_id
            or self.proposal.feature_vector_id != self.feature_vector_id
            or self.proposal.model_id != self.model_id
            or self.proposal.model_version != self.model_version
            or self.proposal.artifact_sha256 != self.artifact_sha256
            or self.proposal.calibration_version != self.calibration_version
            or self.proposal.cost_model_version != self.cost_model_version
            or self.proposal.reference_time_utc != self.reference_time_utc
            or self.proposal.created_at_utc != self.available_at_utc
        ):
            raise ValueError("proposal provenance must match its Layer 3 decision")
        if self.status is Layer3DecisionStatus.ABSTAINED and self.proposal is not None:
            raise ValueError("abstained decision must not include an order proposal")
        if self.status is Layer3DecisionStatus.ABSTAINED and not self.reasons:
            raise ValueError("abstained decision must include a reason")
        if self.status is Layer3DecisionStatus.PROPOSED and self.reasons:
            raise ValueError("proposed decision must not include abstention reasons")
        identity = {
            "source_assessment_id": self.source_assessment_id,
            "layer2_decision_id": self.layer2_decision_id,
            "feature_vector_id": self.feature_vector_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "artifact_sha256": self.artifact_sha256,
            "calibration_version": self.calibration_version,
            "cost_model_version": self.cost_model_version,
            "available_at_utc": self.available_at_utc.isoformat(),
            "proposal_id": self.proposal.proposal_id if self.proposal is not None else None,
            "reasons": self.reasons,
        }
        expected_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if expected_id != self.decision_id:
            raise ValueError("decision ID does not match immutable decision payload")
        return self


class Layer3CancellationPolicy(ImmutableLayer3Model):
    maximum_quote_age_seconds: int
    maximum_spread_ticks: Decimal
    minimum_signal_strength: Decimal
    maximum_distance_from_limit_ticks: Decimal
    cancel_if_phase_changes: bool = True
    cancel_at_session_close: bool = True

    @field_validator(
        "maximum_quote_age_seconds",
        mode="before",
    )
    @classmethod
    def validate_age(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("maximum_quote_age_seconds must be positive")
        return value

    @field_validator(
        "maximum_spread_ticks",
        "minimum_signal_strength",
        "maximum_distance_from_limit_ticks",
        mode="before",
    )
    @classmethod
    def validate_cancel_thresholds(cls, value: Decimal) -> Decimal:
        return _decimal(value, "cancellation threshold")

    @field_validator("cancel_if_phase_changes", "cancel_at_session_close", mode="before")
    @classmethod
    def validate_cancel_flags(cls, value: bool) -> bool:
        if not isinstance(value, bool):
            raise ValueError("cancellation flags must be boolean")  # noqa: TRY004
        return value

    @model_validator(mode="after")
    def validate_cancel_policy(self) -> Layer3CancellationPolicy:
        if self.maximum_spread_ticks <= 0:
            raise ValueError("maximum_spread_ticks must be positive")
        if not Decimal(0) <= self.minimum_signal_strength <= Decimal(1):
            raise ValueError("minimum_signal_strength must be within [0, 1]")
        if self.maximum_distance_from_limit_ticks <= 0:
            raise ValueError("maximum_distance_from_limit_ticks must be positive")
        return self


class Layer3CancellationDecision(ImmutableLayer3Model):
    status: Layer3CancellationStatus
    reasons: tuple[Layer3CancelReason, ...]

    @model_validator(mode="after")
    def validate_reasons(self) -> Layer3CancellationDecision:
        if self.status is Layer3CancellationStatus.KEEP_WORKING and self.reasons:
            raise ValueError("KEEP_WORKING must not contain cancellation reasons")
        if self.status is Layer3CancellationStatus.CANCEL_REMAINDER and not self.reasons:
            raise ValueError("CANCEL_REMAINDER requires at least one reason")
        return self

    evaluated_at_utc: datetime

    @field_validator("evaluated_at_utc")
    @classmethod
    def normalize_evaluation_time(cls, value: datetime) -> datetime:
        return _utc(value, "cancellation evaluation time")
