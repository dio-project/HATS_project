"""Leakage-safe, cost-aware supervised labels for Layer 2.

Labels are generated only from a point-in-time context and a bounded sequence
of later 1H bars from the same broker session. They are research targets, not
trade instructions or proof of profitability.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from collections.abc import Sequence

from hats_api.layer1.contracts import (
    DirectionClass,
    EnvironmentalStabilityClass,
    MarketStructureClass,
    TrendStrengthClass,
    VolatilityConditionClass,
)
from hats_api.layer2.contracts import MarketPhase, PhaseDirection


class PhaseLabelError(ValueError):
    """Raised when phase-label inputs violate point-in-time constraints."""


def _finite_positive(value: Decimal, name: str, *, allow_zero: bool = False) -> None:
    if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
        raise PhaseLabelError(f"{name} must be Decimal")
    if not value.is_finite() or value < 0 or (not allow_zero and value == 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise PhaseLabelError(f"{name} must be finite and {qualifier}")


def _utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise PhaseLabelError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class PhaseLabelBar:
    """One future completed 1H bar; session_id comes from the broker calendar."""

    close_time_utc: datetime
    high: Decimal
    low: Decimal
    close: Decimal
    session_id: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "close_time_utc", _utc(self.close_time_utc, "bar close time")
        )
        for name in ("high", "low", "close"):
            value = getattr(self, name)
            _finite_positive(value, name)
        if self.high < self.low or not self.low <= self.close <= self.high:
            raise PhaseLabelError("future bar violates OHLC price bounds")
        session = self.session_id.strip() if isinstance(self.session_id, str) else ""
        if not session:
            raise PhaseLabelError("future bar requires a broker session identifier")
        object.__setattr__(self, "session_id", session)


@dataclass(frozen=True, slots=True)
class PhaseLabelContext:
    """Features and structure known at the label reference time, never later."""

    symbol: str
    source: str
    reference_time_utc: datetime
    session_id: str
    close: Decimal
    atr: Decimal
    market_structure: MarketStructureClass
    direction: DirectionClass
    trend_strength: TrendStrengthClass
    volatility_condition: VolatilityConditionClass
    environmental_stability: EnvironmentalStabilityClass
    range_high: Decimal
    range_low: Decimal
    range_position: Decimal
    pullback_depth_atr: Decimal

    def __post_init__(self) -> None:
        symbol = self.symbol.strip().upper() if isinstance(self.symbol, str) else ""
        source = self.source.strip() if isinstance(self.source, str) else ""
        session = self.session_id.strip() if isinstance(self.session_id, str) else ""
        if (
            not re.fullmatch(r"[A-Z0-9._-]{3,20}", symbol)
            or not source
            or len(source) > 100
            or not session
        ):
            raise PhaseLabelError("context requires a valid symbol, source, and session")
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "session_id", session)
        object.__setattr__(
            self,
            "reference_time_utc",
            _utc(self.reference_time_utc, "reference time"),
        )
        for name in ("close", "atr", "range_high", "range_low"):
            _finite_positive(getattr(self, name), name)
        _finite_positive(self.range_position, "range_position", allow_zero=True)
        _finite_positive(self.pullback_depth_atr, "pullback_depth_atr", allow_zero=True)
        if self.range_high <= self.range_low:
            raise PhaseLabelError("range_high must exceed range_low")
        if not Decimal(0) <= self.range_position <= Decimal(1):
            raise PhaseLabelError("range_position must be within [0, 1]")
        if not isinstance(self.market_structure, MarketStructureClass):
            raise PhaseLabelError("market_structure must be MarketStructureClass")
        if not isinstance(self.direction, DirectionClass):
            raise PhaseLabelError("direction must be DirectionClass")
        if not isinstance(self.trend_strength, TrendStrengthClass):
            raise PhaseLabelError("trend_strength must be TrendStrengthClass")
        if not isinstance(self.volatility_condition, VolatilityConditionClass):
            raise PhaseLabelError("volatility_condition must be VolatilityConditionClass")
        if not isinstance(self.environmental_stability, EnvironmentalStabilityClass):
            raise PhaseLabelError("environmental_stability must be EnvironmentalStabilityClass")


@dataclass(frozen=True, slots=True)
class PhaseLabelConfig:
    """Initial research-label parameters; tune only with purged walk-forward data."""

    horizon_bars: int = 4
    minimum_net_edge_atr: Decimal = Decimal("0.75")
    maximum_adverse_atr: Decimal = Decimal("0.75")
    pullback_depth_threshold_atr: Decimal = Decimal("0.35")
    breakout_buffer_atr: Decimal = Decimal("0.10")
    range_edge_fraction: Decimal = Decimal("0.20")

    def __post_init__(self) -> None:
        if isinstance(self.horizon_bars, bool) or not isinstance(self.horizon_bars, int):
            raise PhaseLabelError("horizon_bars must be an integer")
        if self.horizon_bars != 4:
            raise PhaseLabelError("horizon_bars must equal the fixed four-bar 1H horizon")
        for name in (
            "minimum_net_edge_atr",
            "maximum_adverse_atr",
            "pullback_depth_threshold_atr",
            "breakout_buffer_atr",
            "range_edge_fraction",
        ):
            _finite_positive(
                getattr(self, name),
                name,
                allow_zero=name in {"pullback_depth_threshold_atr", "breakout_buffer_atr"},
            )
        if not Decimal(0) < self.range_edge_fraction < Decimal("0.5"):
            raise PhaseLabelError("range_edge_fraction must be within (0, 0.5)")


@dataclass(frozen=True, slots=True)
class PhaseLabelCosts:
    """All costs expressed in absolute price units per unit traded."""

    spread: Decimal
    commission: Decimal
    slippage: Decimal

    def __post_init__(self) -> None:
        for name in ("spread", "commission", "slippage"):
            _finite_positive(getattr(self, name), name, allow_zero=True)

    @property
    def round_trip(self) -> Decimal:
        return self.spread + self.commission + self.slippage


@dataclass(frozen=True, slots=True)
class PhaseLabelResult:
    symbol: str
    source: str
    session_id: str
    phase: MarketPhase | None
    direction: PhaseDirection
    reason: str
    reference_time_utc: datetime
    horizon_end_utc: datetime | None
    evaluated_future_bars: int
    gross_target_distance: Decimal | None
    maximum_adverse_distance: Decimal | None


def _barrier_outcome(
    bars: Sequence[PhaseLabelBar],
    *,
    entry: Decimal,
    direction: PhaseDirection,
    target_distance: Decimal,
    stop_distance: Decimal,
) -> str:
    for bar in bars:
        if direction is PhaseDirection.BULLISH:
            target_hit = bar.high >= entry + target_distance
            stop_hit = bar.low <= entry - stop_distance
        else:
            target_hit = bar.low <= entry - target_distance
            stop_hit = bar.high >= entry + stop_distance
        if target_hit and stop_hit:
            return "ambiguous_same_bar_barrier"
        if target_hit:
            return "target_before_stop"
        if stop_hit:
            return "stop_before_target"
    return "neither_barrier_reached"


def _result(
    context: PhaseLabelContext,
    phase: MarketPhase | None,
    direction: PhaseDirection,
    reason: str,
    bars: Sequence[PhaseLabelBar],
    target: Decimal | None = None,
    stop: Decimal | None = None,
) -> PhaseLabelResult:
    return PhaseLabelResult(
        symbol=context.symbol,
        source=context.source,
        session_id=context.session_id,
        phase=phase,
        direction=direction,
        reason=reason,
        reference_time_utc=context.reference_time_utc,
        horizon_end_utc=bars[-1].close_time_utc if bars else None,
        evaluated_future_bars=len(bars),
        gross_target_distance=target,
        maximum_adverse_distance=stop,
    )


def label_market_phase(
    context: PhaseLabelContext,
    future_bars: Sequence[PhaseLabelBar],
    *,
    costs: PhaseLabelCosts,
    config: PhaseLabelConfig = PhaseLabelConfig(),
) -> PhaseLabelResult:
    """Assign a phase from forward path outcomes without crossing broker sessions.

    Incomplete horizons and cross-session windows are excluded (phase=None).
    A valid but non-profitable/ambiguous setup is explicitly labelled NO_TRADE.
    Same-bar target/stop ambiguity is conservatively labelled NO_TRADE.
    """
    if not isinstance(context, PhaseLabelContext):
        raise PhaseLabelError("context must be PhaseLabelContext")
    if not isinstance(costs, PhaseLabelCosts):
        raise PhaseLabelError("costs must be PhaseLabelCosts")
    if not isinstance(config, PhaseLabelConfig):
        raise PhaseLabelError("config must be PhaseLabelConfig")

    bars = tuple(future_bars[: config.horizon_bars])
    if len(bars) < config.horizon_bars:
        return _result(
            context, None, PhaseDirection.NEUTRAL,
            "incomplete_forward_horizon", bars,
        )
    if context.market_structure is MarketStructureClass.RANGING:
        if not context.range_low <= context.close <= context.range_high:
            raise PhaseLabelError("ranging context close must remain inside its prior range")
        expected_position = (
            context.close - context.range_low
        ) / (context.range_high - context.range_low)
        if abs(expected_position - context.range_position) > Decimal("0.01"):
            raise PhaseLabelError(
                "range_position must match close location within the supplied prior range"
            )
    previous_time = context.reference_time_utc
    for bar in bars:
        if not isinstance(bar, PhaseLabelBar):
            raise PhaseLabelError("future_bars must contain PhaseLabelBar values")
        interval = bar.close_time_utc - previous_time
        if interval <= timedelta(0):
            raise PhaseLabelError(
                "future bars must be strictly after and ordered from reference"
            )
        if interval != timedelta(hours=1):
            return _result(
                context, None, PhaseDirection.NEUTRAL,
                "forward_horizon_contains_missing_or_misaligned_1h_bars",
                bars,
            )
        previous_time = bar.close_time_utc
    if any(bar.session_id != context.session_id for bar in bars):
        return _result(
            context, None, PhaseDirection.NEUTRAL,
            "forward_horizon_crosses_broker_session", bars,
        )

    if context.environmental_stability in {
        EnvironmentalStabilityClass.DETERIORATING,
        EnvironmentalStabilityClass.UNSTABLE,
    }:
        return _result(
            context, MarketPhase.NO_TRADE, PhaseDirection.NEUTRAL,
            "layer1_environmental_instability", bars,
        )
    if context.volatility_condition is VolatilityConditionClass.EXTREME:
        return _result(
            context, MarketPhase.NO_TRADE, PhaseDirection.NEUTRAL,
            "layer1_extreme_volatility", bars,
        )
    if (
        context.environmental_stability is EnvironmentalStabilityClass.TRANSITIONING
        and context.market_structure is not MarketStructureClass.TRANSITIONAL
    ):
        return _result(
            context, MarketPhase.NO_TRADE, PhaseDirection.NEUTRAL,
            "layer1_environment_transition_requires_breakout_phase", bars,
        )
    if (
        context.market_structure is MarketStructureClass.TRENDING
        and context.trend_strength not in {
            TrendStrengthClass.STRONG,
            TrendStrengthClass.MODERATE,
        }
    ):
        return _result(
            context, MarketPhase.NO_TRADE, PhaseDirection.NEUTRAL,
            "layer1_trend_strength_insufficient", bars,
        )
    if (
        context.market_structure is MarketStructureClass.RANGING
        and context.volatility_condition is VolatilityConditionClass.HIGH
    ):
        return _result(
            context, MarketPhase.NO_TRADE, PhaseDirection.NEUTRAL,
            "layer1_range_rotation_high_volatility", bars,
        )

    atr = context.atr
    required_net_edge = config.minimum_net_edge_atr * atr
    target = required_net_edge + costs.round_trip
    stop = config.maximum_adverse_atr * atr
    structure = context.market_structure
    direction = PhaseDirection.NEUTRAL
    phase: MarketPhase | None = None
    target_distance = target
    stop_distance = stop

    breakout_buffer = config.breakout_buffer_atr * atr
    if (
        structure is MarketStructureClass.TRANSITIONAL
        and context.close > context.range_high + breakout_buffer
    ):
        phase = MarketPhase.BREAKOUT
        direction = PhaseDirection.BULLISH
    elif (
        structure is MarketStructureClass.TRANSITIONAL
        and context.close < context.range_low - breakout_buffer
    ):
        phase = MarketPhase.BREAKOUT
        direction = PhaseDirection.BEARISH
    elif structure is MarketStructureClass.TRENDING:
        if context.direction is DirectionClass.BULLISH:
            direction = PhaseDirection.BULLISH
        elif context.direction is DirectionClass.BEARISH:
            direction = PhaseDirection.BEARISH
        else:
            return _result(
                context, MarketPhase.NO_TRADE, PhaseDirection.NEUTRAL,
                "trend_direction_unavailable", bars, target, stop,
            )
        phase = (
            MarketPhase.TREND_PULLBACK
            if context.pullback_depth_atr >= config.pullback_depth_threshold_atr
            else MarketPhase.TREND_CONTINUATION
        )
    elif structure is MarketStructureClass.RANGING:
        midpoint = (context.range_high + context.range_low) / Decimal(2)
        if context.range_position <= config.range_edge_fraction:
            direction = PhaseDirection.BULLISH
            phase = MarketPhase.RANGE_ROTATION
            target_distance = midpoint - context.close
            stop_distance = min(
                stop,
                context.close - (context.range_low - breakout_buffer),
            )
        elif context.range_position >= Decimal(1) - config.range_edge_fraction:
            direction = PhaseDirection.BEARISH
            phase = MarketPhase.RANGE_ROTATION
            target_distance = context.close - midpoint
            stop_distance = min(
                stop,
                (context.range_high + breakout_buffer) - context.close,
            )
        else:
            return _result(
                context, MarketPhase.NO_TRADE, PhaseDirection.NEUTRAL,
                "range_midpoint_has_no_clear_rotation_edge", bars, target, stop,
            )
    else:
        return _result(
            context, MarketPhase.NO_TRADE, PhaseDirection.NEUTRAL,
            "no_confirmed_phase_setup", bars, target, stop,
        )

    expected_layer1_direction = (
        PhaseDirection.BULLISH
        if context.direction is DirectionClass.BULLISH
        else PhaseDirection.BEARISH
        if context.direction is DirectionClass.BEARISH
        else PhaseDirection.NEUTRAL
    )
    if direction is not expected_layer1_direction:
        return _result(
            context, MarketPhase.NO_TRADE, direction,
            "phase_direction_conflicts_with_layer1_context",
            bars, target_distance, stop_distance,
        )

    if target_distance < costs.round_trip + required_net_edge:
        return _result(
            context, MarketPhase.NO_TRADE, direction,
            "target_distance_does_not_cover_costs_and_minimum_edge",
            bars, target_distance, stop_distance,
        )
    if stop_distance <= 0:
        return _result(
            context, MarketPhase.NO_TRADE, direction,
            "invalid_or_exhausted_structural_stop_distance",
            bars, target_distance, stop_distance,
        )

    outcome = _barrier_outcome(
        bars,
        entry=context.close,
        direction=direction,
        target_distance=target_distance,
        stop_distance=stop_distance,
    )
    if outcome == "target_before_stop":
        return _result(
            context, phase, direction, "net_edge_target_reached_before_adverse_barrier",
            bars, target_distance, stop_distance,
        )
    return _result(
        context, MarketPhase.NO_TRADE, direction, outcome,
        bars, target_distance, stop_distance,
    )
