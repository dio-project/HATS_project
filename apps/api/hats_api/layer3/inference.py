"""Layer 3 model inference and passive limit proposal construction."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from typing import Protocol

from hats_api.inference import ValidatedModelInput
from hats_api.layer1.contracts import (
    DirectionClass,
    FeatureEligibility,
    Layer1Assessment,
    Layer1Timeframe,
    MarketDimension,
)
from hats_api.layer2.contracts import (
    Layer2PhasePrediction,
    MarketPhase,
    PhaseDirection,
    PhasePublicationStatus,
)
from hats_api.layer3.contracts import (
    EntrySide,
    Layer3EntryModelOutput,
    Layer3LimitOrderProposal,
)
from hats_api.layer3.model_contract import ENTRY_FEATURES


class Layer3InferenceError(RuntimeError):
    """Raised when input provenance or model identity is invalid."""


@dataclass(frozen=True, slots=True)
class Layer3Quote:
    symbol: str
    source: str
    bid: Decimal
    ask: Decimal
    available_at_utc: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.symbol, str) or not self.symbol.strip():
            raise ValueError("quote symbol must be non-empty")
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("quote source must be non-empty")
        if (
            not isinstance(self.bid, Decimal)
            or not isinstance(self.ask, Decimal)
            or not self.bid.is_finite()
            or not self.ask.is_finite()
            or self.bid <= 0
            or self.ask <= self.bid
        ):
            raise ValueError("quote bid/ask must be finite Decimals with 0 < bid < ask")
        if (
            not isinstance(self.available_at_utc, datetime)
            or self.available_at_utc.tzinfo is None
            or self.available_at_utc.utcoffset() is None
        ):
            raise ValueError("quote timestamp must be timezone-aware")
        object.__setattr__(self, "symbol", self.symbol.strip().upper())
        object.__setattr__(self, "source", self.source.strip())
        object.__setattr__(
            self,
            "available_at_utc",
            self.available_at_utc.astimezone(UTC),
        )


@dataclass(frozen=True, slots=True)
class Layer3ProposalPolicy:
    minimum_expected_fill_probability: Decimal
    minimum_expected_net_r: Decimal
    minimum_reward_risk_ratio: Decimal
    maximum_limit_offset_atr: Decimal
    maximum_order_ttl_seconds: int
    maximum_signal_half_life_seconds: int
    maximum_quote_age_seconds: int
    maximum_signal_age_seconds: int
    session_close_buffer_seconds: int
    maximum_quote_drift_atr: Decimal
    minimum_remaining_signal_strength: Decimal

    def __post_init__(self) -> None:
        decimal_fields = (
            "minimum_expected_fill_probability",
            "minimum_expected_net_r",
            "minimum_reward_risk_ratio",
            "maximum_limit_offset_atr",
            "maximum_quote_drift_atr",
            "minimum_remaining_signal_strength",
        )
        for name in decimal_fields:
            value = getattr(self, name)
            if (
                isinstance(value, (bool, float))
                or not isinstance(value, Decimal)
                or not value.is_finite()
            ):
                raise ValueError(f"{name} must be a finite Decimal")
        if not Decimal(0) <= self.minimum_expected_fill_probability <= Decimal(1):
            raise ValueError("minimum_expected_fill_probability must be within [0, 1]")
        if self.minimum_expected_fill_probability <= 0:
            raise ValueError("minimum_expected_fill_probability must be positive")
        if self.minimum_expected_net_r <= 0:
            raise ValueError("minimum_expected_net_r must be positive")
        if self.minimum_reward_risk_ratio <= 0:
            raise ValueError("minimum_reward_risk_ratio must be positive")
        if self.maximum_limit_offset_atr <= 0:
            raise ValueError("maximum_limit_offset_atr must be positive")
        if self.maximum_quote_drift_atr <= 0:
            raise ValueError("maximum_quote_drift_atr must be positive")
        if not Decimal(0) < self.minimum_remaining_signal_strength <= Decimal(1):
            raise ValueError("minimum_remaining_signal_strength must be within (0, 1]")
        for name in (
            "maximum_order_ttl_seconds",
            "maximum_signal_half_life_seconds",
            "maximum_quote_age_seconds",
            "maximum_signal_age_seconds",
            "session_close_buffer_seconds",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


class Layer3ModelAdapter(Protocol):
    @property
    def model_id(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    @property
    def artifact_sha256(self) -> str: ...

    @property
    def approved(self) -> bool: ...

    def predict_entry(
        self,
        features: Mapping[str, Decimal],
    ) -> Layer3EntryModelOutput: ...


@dataclass(frozen=True, slots=True)
class Layer3ProposalOutcome:
    proposal: Layer3LimitOrderProposal | None
    rejection_reason: str | None

    def __post_init__(self) -> None:
        if (self.proposal is None) == (self.rejection_reason is None):
            raise ValueError("proposal outcome must contain exactly one of proposal or rejection")
        if self.rejection_reason is not None and not self.rejection_reason.strip():
            raise ValueError("rejection_reason must not be empty")


def _utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise Layer3InferenceError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


def _digest(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _round_passive_price(
    raw_price: Decimal,
    tick_size: Decimal,
    side: EntrySide,
) -> Decimal:
    rounding = ROUND_FLOOR if side is EntrySide.BUY else ROUND_CEILING
    ticks = (raw_price / tick_size).to_integral_value(rounding=rounding)
    return ticks * tick_size


class Layer3InferenceService:
    """Convert an approved model output into a passive, expiring limit proposal."""

    def __init__(
        self,
        adapter: Layer3ModelAdapter,
        policy: Layer3ProposalPolicy,
    ) -> None:
        if not isinstance(policy, Layer3ProposalPolicy):
            raise TypeError("policy must be Layer3ProposalPolicy")
        for attribute in (
            "model_id",
            "model_version",
            "artifact_sha256",
            "approved",
            "predict_entry",
        ):
            if not hasattr(adapter, attribute):
                raise TypeError(f"adapter must implement {attribute}")
        if adapter.approved is not True:
            raise Layer3InferenceError("Layer 3 model artifact is not approved")
        if (
            not isinstance(adapter.model_id, str)
            or not adapter.model_id.strip()
            or not isinstance(adapter.model_version, str)
            or not adapter.model_version.strip()
            or not isinstance(adapter.artifact_sha256, str)
            or len(adapter.artifact_sha256) != 64
        ):
            raise Layer3InferenceError("Layer 3 adapter identity is invalid")
        self.adapter = adapter
        self.policy = policy

    def propose(
        self,
        model_input: ValidatedModelInput,
        layer1_assessment: Layer1Assessment,
        phase_prediction: Layer2PhasePrediction,
        quote: Layer3Quote,
        *,
        tick_size: Decimal,
        session_close_at_utc: datetime,
        now_utc: datetime,
    ) -> Layer3ProposalOutcome:
        if not isinstance(model_input, ValidatedModelInput):
            raise TypeError("model_input must be ValidatedModelInput")
        if not isinstance(layer1_assessment, Layer1Assessment):
            raise TypeError("layer1_assessment must be Layer1Assessment")
        if not isinstance(phase_prediction, Layer2PhasePrediction):
            raise TypeError("phase_prediction must be Layer2PhasePrediction")
        if not isinstance(quote, Layer3Quote):
            raise TypeError("quote must be Layer3Quote")
        now = _utc(now_utc, "now_utc")
        session_close = _utc(session_close_at_utc, "session_close_at_utc")
        if model_input.layer != "layer3_entry" or model_input.timeframe != "1h":
            raise Layer3InferenceError("Layer 3 requires validated 1H entry features")
        if set(model_input.features) != set(ENTRY_FEATURES):
            raise Layer3InferenceError("model input does not match the Layer 3 feature schema")
        reference = model_input.candle_close_time_utc.astimezone(UTC)
        symbol = model_input.symbol.strip().upper()
        source = model_input.source.strip()
        if (
            layer1_assessment.symbol != symbol
            or layer1_assessment.source != source
            or layer1_assessment.reference_time_utc != reference
            or phase_prediction.symbol != symbol
            or phase_prediction.source != source
            or phase_prediction.reference_time_utc != reference
        ):
            raise Layer3InferenceError(
                "Layer 1, Layer 2 and Layer 3 inputs must share symbol, source and reference"
            )
        if layer1_assessment.available_at_utc > now or phase_prediction.available_at_utc > now:
            raise Layer3InferenceError("upstream assessments are not yet available")
        if phase_prediction.publication_status is not PhasePublicationStatus.PUBLISHED:
            return Layer3ProposalOutcome(None, "layer2_phase_not_published")
        if phase_prediction.published_phase is MarketPhase.NO_TRADE:
            return Layer3ProposalOutcome(None, "layer2_no_trade_phase")
        if phase_prediction.direction is PhaseDirection.NEUTRAL:
            return Layer3ProposalOutcome(None, "layer2_direction_unavailable")

        micro_direction = next(
            (
                item
                for item in layer1_assessment.dimensions
                if item.dimension is MarketDimension.DIRECTION
                and item.timeframe is Layer1Timeframe.MICRO
            ),
            None,
        )
        expected_direction = (
            PhaseDirection.BULLISH
            if micro_direction is not None
            and micro_direction.input_quality is FeatureEligibility.ELIGIBLE
            and micro_direction.published_class is DirectionClass.BULLISH
            else PhaseDirection.BEARISH
            if micro_direction is not None
            and micro_direction.input_quality is FeatureEligibility.ELIGIBLE
            and micro_direction.published_class is DirectionClass.BEARISH
            else PhaseDirection.NEUTRAL
        )
        if expected_direction is not phase_prediction.direction:
            raise Layer3InferenceError("Layer 2 direction does not match eligible Layer 1 Micro direction")

        if quote.symbol.strip().upper() != symbol or quote.source.strip() != source:
            raise Layer3InferenceError("quote identity does not match the model input")
        quote_time = _utc(quote.available_at_utc, "quote.available_at_utc")
        if quote_time > now:
            raise Layer3InferenceError("quote timestamp is in the future")
        quote_age = (now - quote_time).total_seconds()
        if quote_age > self.policy.maximum_quote_age_seconds:
            return Layer3ProposalOutcome(None, "quote_stale")
        if not isinstance(tick_size, Decimal) or not tick_size.is_finite() or tick_size <= 0:
            raise Layer3InferenceError("tick_size must be a finite positive Decimal")
        if session_close <= now + timedelta(
            seconds=self.policy.session_close_buffer_seconds
        ):
            return Layer3ProposalOutcome(None, "insufficient_time_before_session_close")

        signal_age = (now - reference).total_seconds()
        if signal_age < 0 or signal_age > self.policy.maximum_signal_age_seconds:
            return Layer3ProposalOutcome(None, "phase_signal_stale")

        atr = model_input.features.get("atr_14")
        if not isinstance(atr, Decimal) or not atr.is_finite() or atr <= 0:
            raise Layer3InferenceError("Layer 3 input requires a positive Decimal atr_14")

        if model_input.model_id != self.adapter.model_id:
            raise Layer3InferenceError("validated model input does not match adapter model_id")
        if model_input.model_version != self.adapter.model_version:
            raise Layer3InferenceError("validated model input does not match adapter model_version")
        try:
            output = self.adapter.predict_entry(model_input.features)
        except Exception as exc:
            raise Layer3InferenceError("Layer 3 model adapter inference failed") from exc
        if not isinstance(output, Layer3EntryModelOutput):
            raise Layer3InferenceError("Layer 3 adapter must return Layer3EntryModelOutput")

        if output.expected_fill_probability < self.policy.minimum_expected_fill_probability:
            return Layer3ProposalOutcome(None, "expected_fill_probability_below_policy")
        if output.expected_net_r < self.policy.minimum_expected_net_r:
            return Layer3ProposalOutcome(None, "expected_net_r_below_policy")
        if output.limit_offset_atr > self.policy.maximum_limit_offset_atr:
            return Layer3ProposalOutcome(None, "limit_offset_exceeds_policy")
        if output.order_ttl_seconds > self.policy.maximum_order_ttl_seconds:
            return Layer3ProposalOutcome(None, "order_ttl_exceeds_policy")
        if output.signal_half_life_seconds > self.policy.maximum_signal_half_life_seconds:
            return Layer3ProposalOutcome(None, "signal_half_life_exceeds_policy")
        if (
            output.target_distance_atr / output.stop_distance_atr
            < self.policy.minimum_reward_risk_ratio
        ):
            return Layer3ProposalOutcome(None, "reward_risk_ratio_below_policy")

        side = (
            EntrySide.BUY
            if phase_prediction.direction is PhaseDirection.BULLISH
            else EntrySide.SELL
        )
        midpoint = (quote.bid + quote.ask) / Decimal(2)
        offset = output.limit_offset_atr * atr
        raw_limit = midpoint - offset if side is EntrySide.BUY else midpoint + offset
        limit_price = _round_passive_price(raw_limit, tick_size, side)
        if limit_price <= 0:
            return Layer3ProposalOutcome(None, "rounded_limit_price_not_positive")
        if side is EntrySide.BUY and limit_price >= quote.ask:
            return Layer3ProposalOutcome(None, "buy_limit_would_be_marketable")
        if side is EntrySide.SELL and limit_price <= quote.bid:
            return Layer3ProposalOutcome(None, "sell_limit_would_be_marketable")

        evaluation_time = max(
            reference,
            quote_time,
            layer1_assessment.available_at_utc,
            phase_prediction.available_at_utc,
        )
        if evaluation_time > now:
            raise Layer3InferenceError("proposal evaluation time is in the future")
        expiry = min(
            evaluation_time + timedelta(seconds=output.order_ttl_seconds),
            session_close - timedelta(
                seconds=self.policy.session_close_buffer_seconds
            ),
        )
        if expiry <= now:
            return Layer3ProposalOutcome(None, "no_valid_intraday_order_lifetime")

        phase_digest = _digest(phase_prediction.model_dump(mode="json"))
        identity = {
            "symbol": symbol,
            "source": source,
            "reference_time_utc": reference.isoformat(),
            "phase_prediction_digest": phase_digest,
            "layer1_assessment_id": layer1_assessment.assessment_id,
            "model_id": self.adapter.model_id,
            "model_version": self.adapter.model_version,
            "model_artifact_sha256": self.adapter.artifact_sha256,
            "quote_available_at_utc": quote_time.isoformat(),
            "reference_mid_price": format(midpoint, "f"),
            "tick_size": format(tick_size, "f"),
            "atr": format(atr, "f"),
            "limit_price": format(limit_price, "f"),
            "model_output": output.model_dump(mode="json"),
            "created_at_utc": evaluation_time.isoformat(),
            "expires_at_utc": expiry.isoformat(),
            "session_close_at_utc": session_close.isoformat(),
        }
        proposal_id = _digest(identity)
        proposal = Layer3LimitOrderProposal(
            proposal_id=proposal_id,
            symbol=symbol,
            source=source,
            side=side,
            phase=phase_prediction.published_phase,
            direction=phase_prediction.direction,
            reference_time_utc=reference,
            created_at_utc=evaluation_time,
            expires_at_utc=expiry,
            session_close_at_utc=session_close,
            reference_mid_price=midpoint,
            limit_price=limit_price,
            tick_size=tick_size,
            atr=atr,
            limit_offset_atr=output.limit_offset_atr,
            stop_distance_atr=output.stop_distance_atr,
            target_distance_atr=output.target_distance_atr,
            expected_fill_probability=output.expected_fill_probability,
            expected_net_r=output.expected_net_r,
            signal_half_life_seconds=output.signal_half_life_seconds,
            layer1_assessment_id=layer1_assessment.assessment_id,
            phase_prediction_digest=phase_digest,
            feature_digest=model_input.feature_digest,
            model_id=self.adapter.model_id,
            model_version=self.adapter.model_version,
            model_artifact_sha256=self.adapter.artifact_sha256,
        )
        return Layer3ProposalOutcome(proposal, None)
