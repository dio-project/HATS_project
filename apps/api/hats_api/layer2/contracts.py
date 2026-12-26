"""Typed Layer 2 tactical phase contracts.

Layer 2 classifies the tactical state of completed 1H market data. It does not
construct orders, authorize trades, or enforce risk controls.
"""
from __future__ import annotations

import re
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MarketPhase(StrEnum):
    TREND_CONTINUATION = "trend_continuation"
    TREND_PULLBACK = "trend_pullback"
    RANGE_ROTATION = "range_rotation"
    BREAKOUT = "breakout"
    NO_TRADE = "no_trade"


class PhaseDirection(StrEnum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    NEUTRAL = "neutral"


class PhasePublicationStatus(StrEnum):
    PUBLISHED = "published"
    ABSTAINED = "abstained"


_PHASE_LABELS = frozenset(item.value for item in MarketPhase)
_DIRECTIONAL_PHASES = frozenset(
    {MarketPhase.TREND_CONTINUATION, MarketPhase.TREND_PULLBACK, MarketPhase.BREAKOUT}
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


class Layer2PhasePrediction(BaseModel):
    """Immutable, calibrated phase result with input/model provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    symbol: str = Field(min_length=3, max_length=20)
    source: str = Field(min_length=1, max_length=100)
    timeframe: Literal["1h"] = "1h"
    reference_time_utc: datetime
    available_at_utc: datetime
    feature_set_version: str = Field(min_length=1, max_length=40)
    feature_schema_version: int = Field(ge=1)
    feature_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    model_id: str = Field(min_length=1, max_length=100)
    model_version: str = Field(min_length=1, max_length=100)
    model_artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    direction: PhaseDirection
    candidate_phase: MarketPhase | None = None
    published_phase: MarketPhase | None = None
    probabilities: dict[str, Decimal] = Field(default_factory=dict)
    confidence: Decimal | None = Field(default=None, ge=0, le=1)
    margin: Decimal | None = Field(default=None, ge=0, le=1)
    normalized_entropy: Decimal | None = Field(default=None, ge=0, le=1)
    publication_status: PhasePublicationStatus
    abstention_reasons: tuple[str, ...] = ()

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized):
            raise ValueError("symbol must be a normalized instrument identifier")
        return normalized

    @field_validator("source", "model_id", "model_version", "feature_set_version")
    @classmethod
    def normalize_identifiers(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("identifier must not be empty")
        return normalized

    @field_validator("reference_time_utc", "available_at_utc")
    @classmethod
    def normalize_timestamps(cls, value: datetime, info) -> datetime:
        return _utc(value, info.field_name)

    @field_validator("feature_digest", "model_artifact_sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if not _SHA256.fullmatch(value):
            raise ValueError("digest must be a lowercase SHA-256 hex string")
        return value

    @field_validator("probabilities")
    @classmethod
    def validate_probabilities(cls, values: dict[str, Decimal]) -> dict[str, Decimal]:
        if set(values) != _PHASE_LABELS:
            raise ValueError("probabilities must contain all five phase classes exactly")
        for label, value in values.items():
            if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
                raise ValueError(f"probability for {label} must be Decimal")
            if not value.is_finite() or not Decimal(0) <= value <= Decimal(1):
                raise ValueError("phase probabilities must be finite and within [0, 1]")
        if abs(sum(values.values(), Decimal(0)) - Decimal(1)) > Decimal("0.000001"):
            raise ValueError("phase probabilities must sum to one")
        return values

    @model_validator(mode="after")
    def validate_publication(self) -> Layer2PhasePrediction:
        if self.available_at_utc < self.reference_time_utc:
            raise ValueError("phase prediction cannot precede its reference time")
        if self.candidate_phase is None:
            if self.confidence is not None or self.margin is not None:
                raise ValueError("candidate metrics require a candidate phase")
        else:
            if self.probabilities.get(self.candidate_phase.value) != max(
                self.probabilities.values()
            ):
                raise ValueError("candidate phase must have the maximum probability")
            if self.confidence != self.probabilities[self.candidate_phase.value]:
                raise ValueError("confidence must equal candidate probability")
            ordered = sorted(self.probabilities.values(), reverse=True)
            if len(ordered) < 2 or self.margin != ordered[0] - ordered[1]:
                raise ValueError("margin must equal the top-two probability gap")
        if self.publication_status is PhasePublicationStatus.PUBLISHED:
            if self.published_phase is None or self.abstention_reasons:
                raise ValueError("published predictions require a phase and no abstention reasons")
            if self.published_phase in _DIRECTIONAL_PHASES and self.direction is PhaseDirection.NEUTRAL:
                raise ValueError("directional phases require a non-neutral Layer 1 direction")
        else:
            if self.published_phase is not None or not self.abstention_reasons:
                raise ValueError("abstained predictions require reasons and no published phase")
        if len(self.abstention_reasons) != len(set(self.abstention_reasons)):
            raise ValueError("abstention reasons must be unique")
        if self.normalized_entropy is not None and not Decimal(0) <= self.normalized_entropy <= Decimal(1):
            raise ValueError("normalized entropy must be within [0, 1]")
        return self
