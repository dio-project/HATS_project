"""Canonical quote, midpoint-bar, and log-return primitives for Layer 1.

These pure domain primitives preserve source event ordering and never infer
missing sides, repair crossed quotes, or synthesize empty bars.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, DecimalException, localcontext
from itertools import pairwise


class MarketPrimitiveError(ValueError):
    """Raised when market observations violate the canonical data contract."""


def _decimal(value: Decimal | str | int, field: str) -> Decimal:
    if isinstance(value, (bool, float)):
        raise MarketPrimitiveError(f"{field} must be Decimal, string, or integer")
    try:
        result = value if isinstance(value, Decimal) else Decimal(value)
    except (DecimalException, TypeError, ValueError) as exc:
        raise MarketPrimitiveError(f"{field} must be a valid decimal") from exc
    if not result.is_finite():
        raise MarketPrimitiveError(f"{field} must be finite")
    return result


def _positive_decimal(value: Decimal | str | int, field: str) -> Decimal:
    result = _decimal(value, field)
    if result <= 0:
        raise MarketPrimitiveError(f"{field} must be strictly positive")
    return result


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise MarketPrimitiveError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class Quote:
    """One two-sided quote event; equal timestamps require source sequence IDs."""

    timestamp_utc: datetime
    bid: Decimal
    ask: Decimal
    sequence: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_utc", _utc(self.timestamp_utc, "timestamp"))
        object.__setattr__(self, "bid", _positive_decimal(self.bid, "bid"))
        object.__setattr__(self, "ask", _positive_decimal(self.ask, "ask"))
        if self.ask < self.bid:
            raise MarketPrimitiveError("crossed quote: ask must be greater than or equal to bid")
        if self.sequence is not None and (
            isinstance(self.sequence, bool) or not isinstance(self.sequence, int) or self.sequence < 0
        ):
            raise MarketPrimitiveError("sequence must be a non-negative integer")

    @property
    def midpoint(self) -> Decimal:
        return (self.bid + self.ask) / Decimal(2)


@dataclass(frozen=True, slots=True)
class MidpointOHLC:
    """Midpoint OHLC for the half-open interval [open_time_utc, close_time_utc)."""

    open_time_utc: datetime
    close_time_utc: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    observation_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "open_time_utc", _utc(self.open_time_utc, "bar open time"))
        object.__setattr__(self, "close_time_utc", _utc(self.close_time_utc, "bar close time"))
        if self.close_time_utc <= self.open_time_utc:
            raise MarketPrimitiveError("bar close time must be later than open time")
        for name in ("open", "high", "low", "close"):
            object.__setattr__(self, name, _positive_decimal(getattr(self, name), name))
        if self.high < max(self.open, self.close, self.low):
            raise MarketPrimitiveError("bar high must be >= open, close, and low")
        if self.low > min(self.open, self.close, self.high):
            raise MarketPrimitiveError("bar low must be <= open, close, and high")
        if (
            isinstance(self.observation_count, bool)
            or not isinstance(self.observation_count, int)
            or self.observation_count < 1
        ):
            raise MarketPrimitiveError("bar observation_count must be positive")


def validate_quote_order(quotes: Iterable[Quote]) -> tuple[Quote, ...]:
    """Materialize quotes and enforce chronological, unambiguous event order."""
    observations = tuple(quotes)
    previous: Quote | None = None
    for current in observations:
        if not isinstance(current, Quote):
            raise MarketPrimitiveError("all observations must be Quote instances")
        if previous is not None:
            if current.timestamp_utc < previous.timestamp_utc:
                raise MarketPrimitiveError("quote timestamps must be non-decreasing")
            if current.timestamp_utc == previous.timestamp_utc:
                if previous.sequence is None or current.sequence is None:
                    raise MarketPrimitiveError(
                        "equal timestamps require sequence IDs on both quote events"
                    )
                if current.sequence <= previous.sequence:
                    raise MarketPrimitiveError(
                        "sequence IDs must increase for events sharing a timestamp"
                    )
        previous = current
    return observations


def build_midpoint_ohlc(
    quotes: Iterable[Quote],
    *,
    open_time_utc: datetime,
    close_time_utc: datetime,
) -> MidpointOHLC:
    """Aggregate ordered quotes into midpoint OHLC over [open, close)."""
    start = _utc(open_time_utc, "bar open time")
    end = _utc(close_time_utc, "bar close time")
    if end <= start:
        raise MarketPrimitiveError("bar close time must be later than open time")
    ordered = validate_quote_order(quotes)
    selected = tuple(
        quote for quote in ordered if start <= quote.timestamp_utc < end
    )
    if not selected:
        raise MarketPrimitiveError("cannot construct midpoint OHLC from an empty interval")
    midpoints = tuple(quote.midpoint for quote in selected)
    return MidpointOHLC(
        open_time_utc=start,
        close_time_utc=end,
        open=midpoints[0],
        high=max(midpoints),
        low=min(midpoints),
        close=midpoints[-1],
        observation_count=len(midpoints),
    )


def calculate_log_returns(
    prices: Iterable[Decimal | str | int],
) -> tuple[Decimal, ...]:
    """Return consecutive natural-log price changes at fixed Decimal precision."""
    values = tuple(_positive_decimal(value, "price") for value in prices)
    if len(values) < 2:
        raise MarketPrimitiveError("at least two prices are required for log returns")
    try:
        with localcontext() as context:
            context.prec = 28
            return tuple(
                (current / previous).ln()
                for previous, current in pairwise(values)
            )
    except DecimalException as exc:
        raise MarketPrimitiveError("log-return calculation failed") from exc
