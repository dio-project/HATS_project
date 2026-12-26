"""Layer 3 immutable limit-entry proposals and model output contracts."""
from __future__ import annotations

import re
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hats_api.layer2.contracts import MarketPhase, PhaseDirection


class EntrySide(StrEnum):
    BUY = "buy"
    SELL = "sell"


class Layer3ProposalStatus(StrEnum):
    PROPOSED = "proposed"


def _utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


class Layer3EntryModelOutput(BaseModel):
    """Untrusted model output, validated before proposal construction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit_offset_atr: Decimal = Field(ge=0, le=2)
    stop_distance_atr: Decimal = Field(gt=0, le=5)
    target_distance_atr: Decimal = Field(gt=0, le=10)
    expected_fill_probability: Decimal = Field(ge=0, le=1)
    expected_net_r: Decimal = Field(ge=-10, le=10)
    order_ttl_seconds: int = Field(ge=1, le=86_400)
    signal_half_life_seconds: int = Field(ge=1, le=86_400)

    @field_validator(
        "limit_offset_atr",
        "stop_distance_atr",
        "target_distance_atr",
        "expected_fill_probability",
        "expected_net_r",
    )
    @classmethod
    def finite_decimal(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("model output decimals must be finite")
        return value


class Layer3LimitOrderProposal(BaseModel):
    """A non-authoritative order proposal; contains no size or risk authorization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    proposal_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: Layer3ProposalStatus = Layer3ProposalStatus.PROPOSED
    symbol: str = Field(min_length=3, max_length=20)
    source: str = Field(min_length=1, max_length=100)
    timeframe: Literal["1h"] = "1h"
    side: EntrySide
    phase: MarketPhase
    direction: PhaseDirection
    reference_time_utc: datetime
    created_at_utc: datetime
    expires_at_utc: datetime
    session_close_at_utc: datetime
    reference_mid_price: Decimal = Field(gt=0)
    limit_price: Decimal = Field(gt=0)
    tick_size: Decimal = Field(gt=0)
    atr: Decimal = Field(gt=0)
    limit_offset_atr: Decimal = Field(ge=0, le=2)
    stop_distance_atr: Decimal = Field(gt=0, le=5)
    target_distance_atr: Decimal = Field(gt=0, le=10)
    expected_fill_probability: Decimal = Field(ge=0, le=1)
    expected_net_r: Decimal = Field(gt=0, le=10)
    signal_half_life_seconds: int = Field(ge=1, le=86_400)
    layer1_assessment_id: str = Field(min_length=1, max_length=128)
    phase_prediction_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    feature_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_id: str = Field(min_length=1, max_length=100)
    model_version: str = Field(min_length=1, max_length=100)
    model_artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("phase", mode="before")
    @classmethod
    def normalize_phase(cls, value):
        return value if isinstance(value, MarketPhase) else MarketPhase(value)

    @field_validator("direction", mode="before")
    @classmethod
    def normalize_direction(cls, value):
        return value if isinstance(value, PhaseDirection) else PhaseDirection(value)

    @field_validator("side", mode="before")
    @classmethod
    def normalize_side(cls, value):
        return value if isinstance(value, EntrySide) else EntrySide(value)

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized):
            raise ValueError("symbol must be a normalized instrument identifier")
        return normalized

    @field_validator(
        "source",
        "phase",
        "layer1_assessment_id",
        "model_id",
        "model_version",
    )
    @classmethod
    def normalize_identifiers(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("identifier must not be empty")
        return normalized

    @field_validator(
        "reference_time_utc",
        "created_at_utc",
        "expires_at_utc",
        "session_close_at_utc",
    )
    @classmethod
    def normalize_timestamps(cls, value: datetime, info) -> datetime:
        return _utc(value, info.field_name)

    @field_validator(
        "reference_mid_price",
        "limit_price",
        "tick_size",
        "atr",
        "limit_offset_atr",
        "stop_distance_atr",
        "target_distance_atr",
        "expected_fill_probability",
        "expected_net_r",
    )
    @classmethod
    def finite_prices_and_metrics(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("proposal decimals must be finite")
        return value

    @model_validator(mode="after")
    def validate_order_semantics(self) -> Layer3LimitOrderProposal:
        if self.expires_at_utc <= self.created_at_utc:
            raise ValueError("proposal expiry must follow creation time")
        if self.expires_at_utc >= self.session_close_at_utc:
            raise ValueError("proposal must expire before its broker session close")
        if self.reference_time_utc > self.created_at_utc:
            raise ValueError("proposal cannot precede its feature reference")
        if self.expected_net_r <= 0:
            raise ValueError("proposal expected net R must be positive")
        if self.phase is MarketPhase.NO_TRADE:
            raise ValueError("Layer 3 cannot create proposals for NO_TRADE")
        if self.direction is PhaseDirection.NEUTRAL:
            raise ValueError("Layer 3 requires a directional Layer 2 phase")
        if self.side is EntrySide.BUY and self.direction is not PhaseDirection.BULLISH:
            raise ValueError("buy proposals require bullish phase direction")
        if self.side is EntrySide.SELL and self.direction is not PhaseDirection.BEARISH:
            raise ValueError("sell proposals require bearish phase direction")
        if self.limit_price % self.tick_size != 0:
            raise ValueError("limit price must align to the instrument tick size")
        return self

    @property
    def reward_risk_ratio(self) -> Decimal:
        return self.target_distance_atr / self.stop_distance_atr
