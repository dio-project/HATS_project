"""Causal forward-path metric construction for offline phase labeling."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
from itertools import pairwise

from hats_api.layer1.contracts import DirectionClass
from hats_api.layer1.market_primitives import MidpointOHLC
from hats_api.layer2.labeling import Layer2ForwardOutcome


class Layer2OutcomeError(ValueError):
    """Invalid future-candle path or past-only reference context."""


def _positive_decimal(value: Decimal, field: str) -> Decimal:
    if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
        raise TypeError(f"{field} must be Decimal")
    if not value.is_finite() or value <= 0:
        raise Layer2OutcomeError(f"{field} must be finite and positive")
    return value


def measure_forward_outcome(
    *,
    symbol: str,
    source_assessment_id: str,
    reference_time_utc: datetime,
    trend_direction: DirectionClass,
    future_bars: Sequence[MidpointOHLC],
    expected_interval: timedelta,
    atr_at_reference: Decimal,
    reference_context_available_at_utc: datetime,
    session_close_time_utc: datetime,
    session_schedule_version: str,
    prior_range_high: Decimal | None = None,
    prior_range_low: Decimal | None = None,
    prior_structure_invalidation: Decimal | None = None,
) -> Layer2ForwardOutcome:
    """Measure only bars strictly after the Layer 1 reference timestamp.

    Returns and excursions are normalized by ATR measured at the reference
    time. Net return, favorable/adverse excursions, pullback depth, and
    continuation are expressed relative to the prevailing Layer 1 direction.
    Range expansion is future high-low divided by reference ATR times sqrt(N).
    Structural flags use only boundaries supplied from pre-reference data.
    Pullback depth requires a completed-bar impulse extreme, a later
    countertrend extreme, and a subsequent continuation; a single candle's
    unknowable intrabar path is never inferred. Breakouts and reversals require
    two consecutive closes beyond their prior structural boundary.
    """
    if not isinstance(trend_direction, DirectionClass):
        raise TypeError("trend_direction must be a DirectionClass")
    if not isinstance(reference_time_utc, datetime):
        raise TypeError("reference_time_utc must be a datetime")
    if reference_time_utc.tzinfo is None or reference_time_utc.utcoffset() is None:
        raise Layer2OutcomeError("reference_time_utc must be timezone-aware")
    reference = reference_time_utc.astimezone(UTC)
    if (
        not isinstance(reference_context_available_at_utc, datetime)
        or reference_context_available_at_utc.tzinfo is None
        or reference_context_available_at_utc.utcoffset() is None
    ):
        raise Layer2OutcomeError(
            "reference context availability must be timezone-aware"
        )
    context_available = reference_context_available_at_utc.astimezone(UTC)
    if (
        not isinstance(session_close_time_utc, datetime)
        or session_close_time_utc.tzinfo is None
        or session_close_time_utc.utcoffset() is None
    ):
        raise Layer2OutcomeError("session_close_time_utc must be timezone-aware")
    session_close = session_close_time_utc.astimezone(UTC)
    if (
        not isinstance(session_schedule_version, str)
        or not session_schedule_version.strip()
        or len(session_schedule_version.strip()) > 100
    ):
        raise Layer2OutcomeError("session_schedule_version must be a non-empty identifier")
    if session_close <= reference:
        raise Layer2OutcomeError("session close must follow the input reference time")
    if context_available > reference:
        raise Layer2OutcomeError(
            "ATR and structural reference context must be available by the input reference time"
        )
    if not isinstance(expected_interval, timedelta) or expected_interval != timedelta(hours=1):
        raise Layer2OutcomeError("Layer 2 v1 forward labels require completed 1H candles")
    atr = _positive_decimal(atr_at_reference, "atr_at_reference")
    bars = tuple(future_bars)
    if len(bars) < 2 or any(not isinstance(bar, MidpointOHLC) for bar in bars):
        raise Layer2OutcomeError("future_bars must contain at least two MidpointOHLC bars")
    if bars[0].open_time_utc != reference:
        raise Layer2OutcomeError("first future bar must open at the Layer 1 reference time")
    for previous, current in pairwise(bars):
        if current.open_time_utc != previous.close_time_utc:
            raise Layer2OutcomeError("future bars must be contiguous without gaps or overlap")
    if any(
        bar.close_time_utc - bar.open_time_utc != expected_interval
        for bar in bars
    ):
        raise Layer2OutcomeError("future bar durations must match expected_interval")
    if bars[-1].close_time_utc > session_close:
        raise Layer2OutcomeError(
            "forward outcome must end before the configured session close"
        )

    boundaries = {
        "prior_range_high": prior_range_high,
        "prior_range_low": prior_range_low,
        "prior_structure_invalidation": prior_structure_invalidation,
    }
    for name, value in boundaries.items():
        if value is not None:
            _positive_decimal(value, name)
    if (prior_range_high is None) != (prior_range_low is None):
        raise Layer2OutcomeError("prior range high and low must be supplied together")
    if prior_range_high is not None and prior_range_high <= prior_range_low:
        raise Layer2OutcomeError("prior range high must exceed prior range low")

    with localcontext() as context:
        context.prec = 28
        entry = bars[0].open
        if prior_range_high is not None and not prior_range_low < entry < prior_range_high:
            raise Layer2OutcomeError("reference entry must lie inside the prior range")
        if prior_structure_invalidation is not None:
            if trend_direction is DirectionClass.BULLISH and prior_structure_invalidation >= entry:
                raise Layer2OutcomeError(
                    "bullish structure invalidation must be below the reference entry"
                )
            if trend_direction is DirectionClass.BEARISH and prior_structure_invalidation <= entry:
                raise Layer2OutcomeError(
                    "bearish structure invalidation must be above the reference entry"
                )
            if trend_direction is DirectionClass.NEUTRAL:
                raise Layer2OutcomeError(
                    "neutral trend cannot define a directional structure invalidation"
                )
        last_close = bars[-1].close
        highest = max(bar.high for bar in bars)
        lowest = min(bar.low for bar in bars)
        direction_sign = (
            Decimal(1)
            if trend_direction is DirectionClass.BULLISH
            else Decimal(-1)
            if trend_direction is DirectionClass.BEARISH
            else Decimal(0)
        )
        trend_net = (last_close - entry) / atr * direction_sign
        pullback_depth = Decimal(0)
        continuation = Decimal(0)
        if trend_direction is DirectionClass.BEARISH:
            favorable = (entry - lowest) / atr
            adverse = (highest - entry) / atr
            for pullback_index in range(1, len(bars) - 1):
                prior_low = min(bar.low for bar in bars[:pullback_index])
                pullback_high = bars[pullback_index].high
                later_low = min(bar.low for bar in bars[pullback_index + 1 :])
                depth = max(Decimal(0), (pullback_high - prior_low) / atr)
                recovery = max(Decimal(0), (pullback_high - later_low) / atr)
                if depth > pullback_depth and recovery > 0:
                    pullback_depth = depth
                    continuation = recovery
        elif trend_direction is DirectionClass.BULLISH:
            favorable = (highest - entry) / atr
            adverse = (entry - lowest) / atr
            for pullback_index in range(1, len(bars) - 1):
                prior_high = max(bar.high for bar in bars[:pullback_index])
                pullback_low = bars[pullback_index].low
                later_high = max(bar.high for bar in bars[pullback_index + 1 :])
                depth = max(Decimal(0), (prior_high - pullback_low) / atr)
                recovery = max(Decimal(0), (later_high - pullback_low) / atr)
                if depth > pullback_depth and recovery > 0:
                    pullback_depth = depth
                    continuation = recovery
        else:
            favorable = (highest - entry) / atr
            adverse = (entry - lowest) / atr

        path_length = abs(bars[0].close - entry) + sum(
            (abs(current.close - previous.close) for previous, current in pairwise(bars)),
            Decimal(0),
        )
        displacement = abs(last_close - entry)
        efficiency = (
            min(Decimal(1), displacement / path_length)
            if path_length > 0
            else Decimal(0)
        )
        expansion = (highest - lowest) / (atr * Decimal(len(bars)).sqrt())
        last_two_closes = (bars[-2].close, bars[-1].close)
        breakout = (
            prior_range_high is not None
            and prior_range_low is not None
            and (
                all(close > prior_range_high for close in last_two_closes)
                or all(close < prior_range_low for close in last_two_closes)
            )
        )
        reversal = (
            prior_structure_invalidation is not None
            and (
                (
                    trend_direction is DirectionClass.BULLISH
                    and all(close < prior_structure_invalidation for close in last_two_closes)
                )
                or (
                    trend_direction is DirectionClass.BEARISH
                    and all(close > prior_structure_invalidation for close in last_two_closes)
                )
            )
        )

    return Layer2ForwardOutcome(
        symbol=symbol,
        source_assessment_id=source_assessment_id,
        reference_time_utc=reference,
        reference_context_available_at_utc=context_available,
        session_close_time_utc=session_close,
        session_schedule_version=session_schedule_version.strip(),
        target_end_time_utc=bars[-1].close_time_utc,
        target_bar_count=len(bars),
        atr_at_reference=atr,
        prior_range_high=prior_range_high,
        prior_range_low=prior_range_low,
        prior_structure_invalidation=prior_structure_invalidation,
        trend_direction=trend_direction,
        trend_aligned_net_return_atr=trend_net,
        max_favorable_excursion_atr=favorable,
        max_adverse_excursion_atr=adverse,
        path_efficiency=efficiency,
        range_expansion_ratio=expansion,
        pullback_depth_atr=pullback_depth,
        continuation_after_pullback_atr=continuation,
        breakout_confirmed=bool(breakout),
        reversal_confirmed=bool(reversal),
    )
