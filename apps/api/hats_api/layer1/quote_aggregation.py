"""Causal midpoint OHLC and spread aggregation from persisted quote snapshots."""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, DecimalException
from itertools import pairwise

from hats_api.layer1.environmental_stability_features import SpreadObservation
from hats_api.layer1.market_primitives import (
    MarketPrimitiveError,
    MidpointOHLC,
    Quote,
    build_midpoint_ohlc,
    validate_quote_order,
)
from hats_api.layer1.swing_detection import PriceObservation


class QuoteAggregationError(ValueError):
    """Raised when quote history cannot produce complete causal bar inputs."""


@dataclass(frozen=True, slots=True)
class AvailableQuote:
    """A quote event paired with its actual ingestion/availability timestamp."""

    symbol: str
    source: str
    quote: Quote
    available_at_utc: datetime

    def __post_init__(self) -> None:
        symbol = self.symbol.strip().upper() if isinstance(self.symbol, str) else ""
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", symbol):
            raise QuoteAggregationError("quote symbol must be a normalized instrument identifier")
        object.__setattr__(self, "symbol", symbol)
        if not isinstance(self.source, str) or not self.source.strip():
            raise QuoteAggregationError("quote source must be non-empty")
        object.__setattr__(self, "source", self.source.strip())
        if not isinstance(self.quote, Quote):
            raise QuoteAggregationError("quote must be a Quote instance")
        available = _utc(self.available_at_utc, "quote availability")
        if available < self.quote.timestamp_utc:
            raise QuoteAggregationError("quote cannot be available before its event timestamp")
        object.__setattr__(self, "available_at_utc", available)


@dataclass(frozen=True, slots=True)
class BarInterval:
    """One expected completed bar interval, represented as [open, close)."""

    open_time_utc: datetime
    close_time_utc: datetime

    def __post_init__(self) -> None:
        open_time = _utc(self.open_time_utc, "bar open time")
        close_time = _utc(self.close_time_utc, "bar close time")
        if close_time <= open_time:
            raise QuoteAggregationError("bar close time must follow bar open time")
        object.__setattr__(self, "open_time_utc", open_time)
        object.__setattr__(self, "close_time_utc", close_time)


@dataclass(frozen=True, slots=True)
class Layer1QuoteInputs:
    """Aligned, complete midpoint bars and causal price/spread observations."""

    symbol: str
    source: str
    evaluated_at_utc: datetime
    intervals: tuple[BarInterval, ...]
    midpoint_bars: tuple[MidpointOHLC, ...]
    price_observations: tuple[PriceObservation, ...]
    spread_observations: tuple[SpreadObservation, ...]

    def __post_init__(self) -> None:
        symbol = self.symbol.strip().upper() if isinstance(self.symbol, str) else ""
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", symbol):
            raise QuoteAggregationError("symbol must be normalized")
        object.__setattr__(self, "symbol", symbol)
        if not isinstance(self.source, str) or not self.source.strip():
            raise QuoteAggregationError("source must be non-empty")
        object.__setattr__(self, "source", self.source.strip())
        evaluated = _utc(self.evaluated_at_utc, "evaluation time")
        for name in (
            "intervals",
            "midpoint_bars",
            "price_observations",
            "spread_observations",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        count = len(self.intervals)
        if count == 0 or any(
            len(getattr(self, name)) != count
            for name in ("midpoint_bars", "price_observations", "spread_observations")
        ):
            raise QuoteAggregationError(
                "quote inputs must contain equally sized non-empty intervals"
            )
        if any(not isinstance(item, BarInterval) for item in self.intervals):
            raise QuoteAggregationError("intervals must contain BarInterval instances")
        if any(not isinstance(item, MidpointOHLC) for item in self.midpoint_bars):
            raise QuoteAggregationError("midpoint bars must contain MidpointOHLC instances")
        if any(not isinstance(item, PriceObservation) for item in self.price_observations):
            raise QuoteAggregationError(
                "price observations must contain PriceObservation instances"
            )
        if any(not isinstance(item, SpreadObservation) for item in self.spread_observations):
            raise QuoteAggregationError(
                "spread observations must contain SpreadObservation instances"
            )
        for previous, current in pairwise(self.intervals):
            if current.open_time_utc < previous.close_time_utc:
                raise QuoteAggregationError(
                    "quote input intervals must be ordered and non-overlapping"
                )
        for previous, current in pairwise(self.price_observations):
            if current.available_at_utc < previous.available_at_utc:
                raise QuoteAggregationError(
                    "price observation availability must be non-decreasing"
                )
        for previous, current in pairwise(self.spread_observations):
            if current.available_at_utc < previous.available_at_utc:
                raise QuoteAggregationError(
                    "spread observation availability must be non-decreasing"
                )
        for interval, bar, price, spread in zip(
            self.intervals,
            self.midpoint_bars,
            self.price_observations,
            self.spread_observations,
            strict=True,
        ):
            if (
                bar.open_time_utc != interval.open_time_utc
                or bar.close_time_utc != interval.close_time_utc
                or price.timestamp_utc != interval.close_time_utc
                or spread.timestamp_utc != interval.close_time_utc
                or price.close != bar.close
            ):
                raise QuoteAggregationError(
                    "midpoint bars, price observations, and spreads must align to intervals"
                )
            if (
                price.available_at_utc < interval.close_time_utc
                or spread.available_at_utc < interval.close_time_utc
                or price.available_at_utc > evaluated
                or spread.available_at_utc > evaluated
            ):
                raise QuoteAggregationError(
                    "quote inputs must be available between bar close and evaluation time"
                )
        object.__setattr__(self, "evaluated_at_utc", evaluated)

    @property
    def reference_time_utc(self) -> datetime:
        return self.intervals[-1].close_time_utc

    @property
    def available_at_utc(self) -> datetime:
        return max(
            max(item.available_at_utc for item in self.price_observations),
            max(item.available_at_utc for item in self.spread_observations),
        )


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise QuoteAggregationError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _median(values: Sequence[Decimal]) -> Decimal:
    ordered = sorted(values)
    if not ordered:
        raise QuoteAggregationError("cannot calculate a spread median from no quotes")
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / Decimal(2)


def quote_observations_from_records(
    records: Sequence[Mapping[str, object]],
) -> tuple[AvailableQuote, ...]:
    """Convert MarketDataService quote records into validated domain observations."""
    observations: list[AvailableQuote] = []
    for record in records:
        try:
            quote = Quote(
                timestamp_utc=datetime.fromisoformat(str(record["timestamp_utc"])),
                bid=Decimal(str(record["bid"])),
                ask=Decimal(str(record["ask"])),
                sequence=record.get("sequence"),
            )
            available = datetime.fromisoformat(str(record["ingested_at"]))
            observations.append(
                AvailableQuote(
                    symbol=str(record["symbol"]),
                    source=str(record["source"]),
                    quote=quote,
                    available_at_utc=available,
                )
            )
        except (KeyError, TypeError, ValueError, DecimalException) as exc:
            raise QuoteAggregationError("invalid persisted quote record") from exc
    return tuple(observations)


def build_layer1_quote_inputs(
    quotes: Sequence[AvailableQuote],
    intervals: Sequence[BarInterval],
    *,
    evaluated_at_utc: datetime,
) -> Layer1QuoteInputs:
    """Build complete midpoint bars without forward-filling or backdating quotes."""
    evaluated = _utc(evaluated_at_utc, "evaluation time")
    quote_tuple = tuple(quotes)
    interval_tuple = tuple(intervals)
    if not interval_tuple:
        raise QuoteAggregationError("at least one completed bar interval is required")
    if any(not isinstance(item, AvailableQuote) for item in quote_tuple):
        raise QuoteAggregationError("quotes must contain AvailableQuote instances")
    if any(not isinstance(item, BarInterval) for item in interval_tuple):
        raise QuoteAggregationError("intervals must contain BarInterval instances")

    symbol = quote_tuple[0].symbol if quote_tuple else ""
    source = quote_tuple[0].source if quote_tuple else ""
    if not symbol or not source:
        raise QuoteAggregationError("quote history is empty")
    if any(item.symbol != symbol or item.source != source for item in quote_tuple):
        raise QuoteAggregationError("quote history must contain one symbol and one source")

    raw_quotes = tuple(item.quote for item in quote_tuple)
    try:
        validate_quote_order(raw_quotes)
    except MarketPrimitiveError as exc:
        raise QuoteAggregationError(str(exc)) from exc
    for previous, current in pairwise(quote_tuple):
        if current.available_at_utc < previous.available_at_utc:
            raise QuoteAggregationError("quote availability must be non-decreasing")
    if any(item.available_at_utc > evaluated for item in quote_tuple):
        raise QuoteAggregationError("quote history contains data unavailable at evaluation time")

    for previous, current in pairwise(interval_tuple):
        if current.open_time_utc < previous.close_time_utc:
            raise QuoteAggregationError("bar intervals must be ordered and non-overlapping")
    if any(item.close_time_utc > evaluated for item in interval_tuple):
        raise QuoteAggregationError("all bar intervals must be complete at evaluation time")

    bars: list[MidpointOHLC] = []
    prices: list[PriceObservation] = []
    spreads: list[SpreadObservation] = []
    for interval in interval_tuple:
        selected = tuple(
            item
            for item in quote_tuple
            if interval.open_time_utc
            <= item.quote.timestamp_utc
            < interval.close_time_utc
        )
        if not selected:
            raise QuoteAggregationError(
                "expected bar interval contains no quotes: "
                f"{interval.open_time_utc.isoformat()}/{interval.close_time_utc.isoformat()}"
            )
        try:
            bar = build_midpoint_ohlc(
                (item.quote for item in selected),
                open_time_utc=interval.open_time_utc,
                close_time_utc=interval.close_time_utc,
            )
        except MarketPrimitiveError as exc:
            raise QuoteAggregationError(str(exc)) from exc

        availability = max(
            interval.close_time_utc,
            max(item.available_at_utc for item in selected),
        )
        median_spread = _median(
            tuple(item.quote.ask - item.quote.bid for item in selected)
        )
        bars.append(bar)
        prices.append(
            PriceObservation(
                timestamp_utc=interval.close_time_utc,
                close=bar.close,
                available_at_utc=availability,
            )
        )
        spreads.append(
            SpreadObservation(
                timestamp_utc=interval.close_time_utc,
                median_spread=median_spread,
                available_at_utc=availability,
                quote_count=len(selected),
            )
        )

    return Layer1QuoteInputs(
        symbol=symbol,
        source=source,
        evaluated_at_utc=evaluated,
        intervals=interval_tuple,
        midpoint_bars=tuple(bars),
        price_observations=tuple(prices),
        spread_observations=tuple(spreads),
    )
