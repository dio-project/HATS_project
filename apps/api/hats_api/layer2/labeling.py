"""Versioned, forward-outcome phase labeling for offline training only."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hats_api.layer1.contracts import DirectionClass
from hats_api.layer2.contracts import Layer2PhaseLabel, MarketPhase


class Layer2LabelingError(ValueError):
    """Invalid forward outcome or label policy."""


class Layer2ForwardOutcome(BaseModel):
    """Summary metrics calculated only from candles after the feature timestamp."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=3, max_length=20)
    source_assessment_id: str = Field(min_length=1, max_length=160)
    reference_time_utc: datetime
    reference_context_available_at_utc: datetime
    session_close_time_utc: datetime
    session_schedule_version: str = Field(min_length=1, max_length=100)
    target_end_time_utc: datetime
    target_bar_count: int = Field(ge=2)
    atr_at_reference: Decimal
    prior_range_high: Decimal | None = None
    prior_range_low: Decimal | None = None
    prior_structure_invalidation: Decimal | None = None
    trend_direction: DirectionClass
    trend_aligned_net_return_atr: Decimal
    max_favorable_excursion_atr: Decimal = Field(ge=0)
    max_adverse_excursion_atr: Decimal = Field(ge=0)
    path_efficiency: Decimal = Field(ge=0, le=1)
    range_expansion_ratio: Decimal = Field(ge=0)
    pullback_depth_atr: Decimal = Field(ge=0)
    continuation_after_pullback_atr: Decimal = Field(ge=0)
    breakout_confirmed: bool
    reversal_confirmed: bool

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized):
            raise ValueError("symbol must be a normalized instrument identifier")
        return normalized

    @field_validator(
        "reference_time_utc",
        "reference_context_available_at_utc",
        "session_close_time_utc",
        "target_end_time_utc",
    )
    @classmethod
    def validate_timestamps(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("timestamps must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("target_bar_count")
    @classmethod
    def validate_target_bar_count(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError("target_bar_count must be an integer of at least two")
        return value

    @field_validator(
        "atr_at_reference",
        "trend_aligned_net_return_atr",
        "max_favorable_excursion_atr",
        "max_adverse_excursion_atr",
        "path_efficiency",
        "range_expansion_ratio",
        "pullback_depth_atr",
        "continuation_after_pullback_atr",
        mode="before",
    )
    @classmethod
    def validate_finite_metrics(cls, value: Decimal) -> Decimal:
        if isinstance(value, str):
            value = Decimal(value)
        if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
            raise ValueError("forward outcome metrics must be Decimal")  # noqa: TRY004
        if not value.is_finite():
            raise ValueError("forward outcome metrics must be finite")
        return value

    @field_validator("breakout_confirmed", "reversal_confirmed", mode="before")
    @classmethod
    def validate_confirmation_flags(cls, value: bool) -> bool:
        if not isinstance(value, bool):
            raise ValueError("confirmation flags must be boolean")  # noqa: TRY004
        return value

    @field_validator(
        "prior_range_high",
        "prior_range_low",
        "prior_structure_invalidation",
        mode="before",
    )
    @classmethod
    def validate_optional_reference_prices(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        if isinstance(value, str):
            value = Decimal(value)
        if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
            raise ValueError("reference structure prices must be Decimal")
        if not value.is_finite() or value <= 0:
            raise ValueError("reference structure prices must be finite and positive")
        return value

    @model_validator(mode="after")
    def validate_outcome(self) -> Layer2ForwardOutcome:
        if self.target_end_time_utc <= self.reference_time_utc:
            raise ValueError("forward outcome must end after its reference time")
        if self.target_end_time_utc > self.session_close_time_utc:
            raise ValueError("forward outcome must end before the configured session close")
        if self.session_close_time_utc <= self.reference_time_utc:
            raise ValueError("session close must follow the input reference time")
        if not self.session_schedule_version.strip():
            raise ValueError("session_schedule_version must be a non-empty identifier")
        if self.atr_at_reference <= 0:
            raise ValueError("atr_at_reference must be positive")
        if self.reference_context_available_at_utc > self.reference_time_utc:
            raise ValueError("reference context must be available by the input reference time")
        if (self.prior_range_high is None) != (self.prior_range_low is None):
            raise ValueError("prior range high and low must be supplied together")
        if (
            self.prior_range_high is not None
            and self.prior_range_high <= self.prior_range_low
        ):
            raise ValueError("prior range high must exceed prior range low")
        return self


class Layer2ForwardLabelPolicy(BaseModel):
    """All outcome boundaries are explicit and must be selected empirically."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str = Field(min_length=1, max_length=40)
    target_window_bars: int = Field(default=4, ge=2)
    reversal_min_move_atr: Decimal = Field(gt=0)
    reversal_min_efficiency: Decimal = Field(ge=0, le=1)
    breakout_min_move_atr: Decimal = Field(gt=0)
    breakout_min_expansion_ratio: Decimal = Field(gt=0)
    pullback_min_depth_atr: Decimal = Field(gt=0)
    pullback_max_depth_atr: Decimal = Field(gt=0)
    pullback_min_continuation_atr: Decimal = Field(gt=0)
    pullback_max_adverse_atr: Decimal = Field(gt=0)
    impulse_min_move_atr: Decimal = Field(gt=0)
    impulse_min_efficiency: Decimal = Field(ge=0, le=1)
    impulse_max_adverse_atr: Decimal = Field(gt=0)
    impulse_max_pullback_depth_atr: Decimal = Field(gt=0)
    range_max_net_move_atr: Decimal = Field(gt=0)
    range_min_excursion_atr: Decimal = Field(gt=0)
    range_max_expansion_ratio: Decimal = Field(gt=0)

    @field_validator(
        "reversal_min_move_atr",
        "reversal_min_efficiency",
        "breakout_min_move_atr",
        "breakout_min_expansion_ratio",
        "pullback_min_depth_atr",
        "pullback_max_depth_atr",
        "pullback_min_continuation_atr",
        "pullback_max_adverse_atr",
        "impulse_min_move_atr",
        "impulse_min_efficiency",
        "impulse_max_adverse_atr",
        "impulse_max_pullback_depth_atr",
        "range_max_net_move_atr",
        "range_min_excursion_atr",
        "range_max_expansion_ratio",
        mode="before",
    )
    @classmethod
    def validate_finite_thresholds(cls, value: Decimal) -> Decimal:
        if isinstance(value, str):
            value = Decimal(value)
        if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
            raise ValueError("label thresholds must be Decimal")  # noqa: TRY004
        if not value.is_finite():
            raise ValueError("label thresholds must be finite")
        return value

    @field_validator("target_window_bars")
    @classmethod
    def validate_target_window_bars(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError("target_window_bars must be an integer of at least two")
        return value

    @model_validator(mode="after")
    def validate_threshold_relationships(self) -> Layer2ForwardLabelPolicy:
        if self.pullback_min_depth_atr >= self.pullback_max_depth_atr:
            raise ValueError("pullback minimum depth must be below maximum depth")
        if self.impulse_max_pullback_depth_atr >= self.pullback_min_depth_atr:
            raise ValueError("impulse maximum pullback depth must be below pullback minimum")
        if self.range_max_net_move_atr >= self.impulse_min_move_atr:
            raise ValueError("range net-move limit must be below impulse minimum move")
        if self.range_max_expansion_ratio >= self.breakout_min_expansion_ratio:
            raise ValueError("range expansion limit must be below breakout expansion minimum")
        return self


def layer2_label_policy_digest(policy: Layer2ForwardLabelPolicy) -> str:
    """Hash the complete label policy, including its forward horizon."""
    if not isinstance(policy, Layer2ForwardLabelPolicy):
        raise TypeError("policy must be a Layer2ForwardLabelPolicy")
    serialized = json.dumps(
        policy.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _canonical_outcome_json(outcome: Layer2ForwardOutcome) -> str:
    return json.dumps(
        outcome.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _canonical_outcome_digest(outcome_json: str) -> str:
    return hashlib.sha256(outcome_json.encode("utf-8")).hexdigest()


def label_forward_outcome(
    outcome: Layer2ForwardOutcome,
    *,
    policy: Layer2ForwardLabelPolicy,
) -> Layer2PhaseLabel:
    """Map a strictly future, normalized path summary to one versioned phase label.

    Priority is reversal, breakout, trend pullback, trend impulse, range
    rotation, then unresolved. This is an offline target-labeling function;
    its output is never a live prediction or a trade instruction.
    """
    if not isinstance(outcome, Layer2ForwardOutcome):
        raise TypeError("outcome must be a Layer2ForwardOutcome")
    if not isinstance(policy, Layer2ForwardLabelPolicy):
        raise TypeError("policy must be a Layer2ForwardLabelPolicy")
    if outcome.target_bar_count != policy.target_window_bars:
        raise Layer2LabelingError(
            "forward outcome bar count does not match the versioned label horizon"
        )

    direction_is_known = outcome.trend_direction is not DirectionClass.NEUTRAL
    phase = MarketPhase.UNRESOLVED

    if (
        direction_is_known
        and outcome.reversal_confirmed
        and outcome.trend_aligned_net_return_atr <= -policy.reversal_min_move_atr
        and outcome.path_efficiency >= policy.reversal_min_efficiency
    ):
        phase = MarketPhase.REVERSAL_TRANSITION
    elif (
        outcome.breakout_confirmed
        and abs(outcome.trend_aligned_net_return_atr) >= policy.breakout_min_move_atr
        and outcome.range_expansion_ratio >= policy.breakout_min_expansion_ratio
    ):
        phase = MarketPhase.BREAKOUT_TRANSITION
    elif (
        direction_is_known
        and policy.pullback_min_depth_atr
        <= outcome.pullback_depth_atr
        <= policy.pullback_max_depth_atr
        and outcome.continuation_after_pullback_atr
        >= policy.pullback_min_continuation_atr
        and outcome.max_adverse_excursion_atr <= policy.pullback_max_adverse_atr
        and outcome.trend_aligned_net_return_atr > 0
    ):
        phase = MarketPhase.TREND_PULLBACK
    elif (
        direction_is_known
        and outcome.trend_aligned_net_return_atr >= policy.impulse_min_move_atr
        and outcome.path_efficiency >= policy.impulse_min_efficiency
        and outcome.max_adverse_excursion_atr <= policy.impulse_max_adverse_atr
        and outcome.pullback_depth_atr <= policy.impulse_max_pullback_depth_atr
    ):
        phase = MarketPhase.TREND_IMPULSE
    elif (
        abs(outcome.trend_aligned_net_return_atr) <= policy.range_max_net_move_atr
        and outcome.max_favorable_excursion_atr >= policy.range_min_excursion_atr
        and outcome.max_adverse_excursion_atr >= policy.range_min_excursion_atr
        and outcome.range_expansion_ratio <= policy.range_max_expansion_ratio
    ):
        phase = MarketPhase.RANGE_ROTATION

    outcome_json = _canonical_outcome_json(outcome)
    outcome_digest = _canonical_outcome_digest(outcome_json)
    policy_digest = layer2_label_policy_digest(policy)
    identity = {
        "source_assessment_id": outcome.source_assessment_id,
        "reference_time_utc": outcome.reference_time_utc.isoformat(),
        "target_end_time_utc": outcome.target_end_time_utc.isoformat(),
        "target_window_bars": outcome.target_bar_count,
        "outcome_digest": outcome_digest,
        "label_policy_digest": policy_digest,
        "method": "forward-outcome",
        "version": policy.version,
        "phase": phase.value,
    }
    label_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return Layer2PhaseLabel(
        label_id=label_id,
        symbol=outcome.symbol,
        source_assessment_id=outcome.source_assessment_id,
        reference_time_utc=outcome.reference_time_utc,
        target_end_time_utc=outcome.target_end_time_utc,
        target_window_bars=outcome.target_bar_count,
        outcome_digest=outcome_digest,
        outcome_json=outcome_json,
        label_policy_digest=policy_digest,
        phase=phase,
        method="forward-outcome",
        version=policy.version,
    )
