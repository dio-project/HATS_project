"""Strictly prior rolling baselines used by Layer 1 tick features and targets."""
from __future__ import annotations

from collections.abc import Sequence

from dataclasses import dataclass

from datetime import UTC, datetime

from decimal import Decimal, localcontext

from itertools import pairwise

from statistics import median

from hats_api.layer1.hourly_aggregation import HourlyQuoteAggregate

from hats_api.layer1.market_primitives import MidpointOHLC

class BaselineUnavailableError(ValueError):
    """Raised when there is insufficient strictly prior history for a baseline."""


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise BaselineUnavailableError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class PriorBaseline:
    value: Decimal
    sample_count: int
    window_start_utc: datetime
    window_end_utc: datetime


def calculate_prior_spread_baseline(
    aggregates: Sequence[HourlyQuoteAggregate],
    *,
    symbol: str,
    source: str,
    current_hour_open_utc: datetime,
    lookback_bars: int = 24,
) -> PriorBaseline:
    """Median of the previous N completed hourly spreads for one symbol/source."""
    current_open = _utc(current_hour_open_utc, "current_hour_open_utc")
    if isinstance(lookback_bars, bool) or not isinstance(lookback_bars, int) or lookback_bars < 2:
        raise BaselineUnavailableError("lookback_bars must be an integer >= 2")
    normalized_symbol = symbol.strip().upper()
    normalized_source = source.strip()
    eligible = tuple(
        item for item in aggregates
        if item.symbol == normalized_symbol
        and item.source == normalized_source
        and item.close_time_utc <= current_open
    )
    if len(eligible) < lookback_bars:
        raise BaselineUnavailableError("insufficient prior hourly spread observations")
    previous: HourlyQuoteAggregate | None = None
    for item in eligible:
        if item.close_time_utc <= item.open_time_utc:
            raise BaselineUnavailableError("invalid hourly spread aggregate interval")
        if previous is not None and item.open_time_utc < previous.close_time_utc:
            raise BaselineUnavailableError("prior hourly spread aggregates overlap or are out of order")
        previous = item
    window = eligible[-lookback_bars:]
    values = tuple(item.spread_median_time_weighted for item in window)
    if any(not value.is_finite() or value < 0 for value in values):
        raise BaselineUnavailableError("prior spread observations must be finite and non-negative")
    baseline = median(values)
    if not isinstance(baseline, Decimal) or not baseline.is_finite() or baseline <= 0:
        raise BaselineUnavailableError("prior median spread baseline must be positive")
    if window[-1].close_time_utc > current_open:
        raise BaselineUnavailableError("spread baseline overlaps the current hour")
    return PriorBaseline(
        value=baseline, sample_count=lookback_bars,
        window_start_utc=window[0].open_time_utc,
        window_end_utc=window[-1].close_time_utc,
    )


def calculate_prior_realized_volatility(
    bars: Sequence[MidpointOHLC],
    *,
    reference_index: int,
    lookback_bars: int = 24,
) -> PriorBaseline:
    """RMS of the last N completed-bar log returns ending at reference_index."""
    if isinstance(reference_index, bool) or not isinstance(reference_index, int) or reference_index < 0:
        raise BaselineUnavailableError("reference_index must be a non-negative integer")
    if isinstance(lookback_bars, bool) or not isinstance(lookback_bars, int) or lookback_bars < 2:
        raise BaselineUnavailableError("lookback_bars must be an integer >= 2")
    if reference_index < lookback_bars or reference_index >= len(bars):
        raise BaselineUnavailableError("insufficient prior hourly bars for volatility baseline")
    selected = tuple(bars[reference_index - lookback_bars : reference_index + 1])
    for previous, current in pairwise(selected):
        if current.open_time_utc < previous.close_time_utc:
            raise BaselineUnavailableError("volatility bars must be chronological and non-overlapping")
    with localcontext() as context:
        context.prec = 28
        returns = tuple(
            (current.close / previous.close).ln()
            for previous, current in zip(selected, selected[1:])
        )
        value = (sum((item * item for item in returns), Decimal(0)) / Decimal(lookback_bars)).sqrt()
    if not value.is_finite() or value <= 0:
        raise BaselineUnavailableError("prior realised volatility baseline must be positive")
    return PriorBaseline(
        value=value, sample_count=lookback_bars,
        window_start_utc=selected[0].close_time_utc,
        window_end_utc=selected[-1].close_time_utc,
    )
