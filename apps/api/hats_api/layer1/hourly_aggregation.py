"""Bounded, deterministic aggregation of canonical bid/ask ticks into 1H rows."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext

from hats_api.layer1.market_primitives import (
    MarketPrimitiveError,
    MidpointOHLC,
    Quote,
    build_midpoint_ohlc,
    validate_quote_order,
)
from hats_api.market_data import QuoteTickEvent


class HourlyAggregationError(ValueError):
    """Raised when a quote stream cannot produce a trustworthy hourly aggregate."""


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise HourlyAggregationError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class CanonicalQuoteEnvelope:
    """Provider-neutral event with event-time, receive-time, and replay identity."""

    quote: QuoteTickEvent
    received_at_utc: datetime
    stream_epoch: str
    event_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.quote, QuoteTickEvent):
            raise HourlyAggregationError("quote must be a canonical QuoteTickEvent")
        received = _utc(self.received_at_utc, "received_at_utc")
        if received < self.quote.timestamp_utc:
            raise HourlyAggregationError("receive time cannot precede event time")
        epoch = self.stream_epoch.strip() if isinstance(self.stream_epoch, str) else ""
        event_id = self.event_id.strip() if isinstance(self.event_id, str) else ""
        if not epoch or len(epoch) > 100 or not event_id or len(event_id) > 200:
            raise HourlyAggregationError("stream_epoch and event_id must be bounded non-empty identifiers")
        object.__setattr__(self, "received_at_utc", received)
        object.__setattr__(self, "stream_epoch", epoch)
        object.__setattr__(self, "event_id", event_id)


@dataclass(frozen=True, slots=True)
class HourlyQuoteAggregate:
    """Completed one-hour observation; spread values use instrument price units."""

    symbol: str
    source: str
    stream_epoch: str
    open_time_utc: datetime
    close_time_utc: datetime
    midpoint_ohlc: MidpointOHLC
    quote_count: int
    spread_mean_time_weighted: Decimal
    spread_median_time_weighted: Decimal
    spread_p95_time_weighted: Decimal
    spread_max_observed: Decimal
    quote_update_rate_per_second: Decimal
    quote_direction_imbalance: Decimal
    unchanged_midpoint_fraction: Decimal
    high_occurrence_time_utc: datetime
    low_occurrence_time_utc: datetime
    high_low_order: str
    path_efficiency: Decimal
    realized_variation: Decimal
    first_event_time_utc: datetime
    last_event_time_utc: datetime
    first_received_at_utc: datetime
    last_received_at_utc: datetime
    feed_coverage_ratio: Decimal
    source_event_digest: str


def _weighted_quantile(values: list[tuple[Decimal, Decimal]], quantile: Decimal) -> Decimal:
    ordered = sorted(values, key=lambda item: item[0])
    total = sum((weight for _, weight in ordered), Decimal(0))
    if total <= 0:
        raise HourlyAggregationError("spread duration weights must sum to a positive value")
    threshold = total * quantile
    cumulative = Decimal(0)
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return value
    return ordered[-1][0]


class HourlyQuoteAggregator:
    """Aggregate one symbol/source stream with explicit UTC-hour alignment.

    The feed monitor supplies coverage evidence; this class cannot infer that
    an absent quote was a valid quiet interval rather than a feed outage.
    """

    def __init__(
        self,
        *,
        symbol: str,
        source: str,
        stream_epoch: str,
        alignment_offset_seconds: int = 0,
        maximum_events_per_hour: int = 250_000,
        minimum_events_per_hour: int = 2,
        minimum_feed_coverage: Decimal = Decimal("0.98"),
    ) -> None:
        normalized_symbol = symbol.strip().upper() if isinstance(symbol, str) else ""
        normalized_source = source.strip() if isinstance(source, str) else ""
        normalized_epoch = stream_epoch.strip() if isinstance(stream_epoch, str) else ""
        if not normalized_symbol or not normalized_source or not normalized_epoch:
            raise HourlyAggregationError("symbol, source, and stream_epoch are required")
        if isinstance(alignment_offset_seconds, bool) or not isinstance(alignment_offset_seconds, int) or not 0 <= alignment_offset_seconds < 3600:
            raise HourlyAggregationError("alignment_offset_seconds must be in [0, 3599]")
        for value, field in ((maximum_events_per_hour, "maximum_events_per_hour"), (minimum_events_per_hour, "minimum_events_per_hour")):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise HourlyAggregationError(f"{field} must be a positive integer")
        if minimum_events_per_hour > maximum_events_per_hour:
            raise HourlyAggregationError("minimum event count cannot exceed event capacity")
        if not isinstance(minimum_feed_coverage, Decimal) or not minimum_feed_coverage.is_finite() or not Decimal(0) < minimum_feed_coverage <= Decimal(1):
            raise HourlyAggregationError("minimum_feed_coverage must be within (0, 1]")
        self.symbol = normalized_symbol
        self.source = normalized_source
        self.stream_epoch = normalized_epoch
        self.alignment_offset_seconds = alignment_offset_seconds
        self.maximum_events = maximum_events_per_hour
        self.minimum_events = minimum_events_per_hour
        self.minimum_feed_coverage = minimum_feed_coverage
        self._events: list[CanonicalQuoteEnvelope] = []
        self._event_ids: dict[str, str] = {}
        self._bucket_open: datetime | None = None
        self._last_event: CanonicalQuoteEnvelope | None = None
        self._last_finalized: datetime | None = None

    def _bucket_start(self, timestamp: datetime) -> datetime:
        epoch_seconds = int(timestamp.timestamp())
        aligned = ((epoch_seconds - self.alignment_offset_seconds) // 3600) * 3600
        return datetime.fromtimestamp(aligned + self.alignment_offset_seconds, UTC)

    @staticmethod
    def _fingerprint(event: CanonicalQuoteEnvelope) -> str:
        payload = "|".join((
            event.quote.symbol, event.quote.source, event.quote.timestamp_utc.isoformat(),
            str(event.quote.sequence), str(event.quote.bid), str(event.quote.ask),
            event.received_at_utc.isoformat(), event.stream_epoch,
        ))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def add(self, event: CanonicalQuoteEnvelope) -> bool:
        """Add one event; return False for an identical replayed event."""
        if not isinstance(event, CanonicalQuoteEnvelope):
            raise TypeError("event must be a CanonicalQuoteEnvelope")
        quote = event.quote
        if quote.symbol != self.symbol or quote.source != self.source or event.stream_epoch != self.stream_epoch:
            raise HourlyAggregationError("event symbol, source, or stream epoch does not match aggregator")
        fingerprint = self._fingerprint(event)
        prior = self._event_ids.get(event.event_id)
        if prior is not None:
            if prior != fingerprint:
                raise HourlyAggregationError("event_id was replayed with a conflicting payload")
            return False
        bucket = self._bucket_start(quote.timestamp_utc)
        if self._last_finalized is not None and bucket <= self._last_finalized:
            raise HourlyAggregationError("cannot append to a finalized or earlier hour")
        if self._bucket_open is None:
            self._bucket_open = bucket
        if bucket != self._bucket_open:
            raise HourlyAggregationError("finalize the current hour before adding a different bucket")
        previous = self._last_event
        if previous is not None and quote.timestamp_utc < previous.quote.timestamp_utc:
            raise HourlyAggregationError("out-of-order quote event")
        if previous is not None and event.received_at_utc < previous.received_at_utc:
            raise HourlyAggregationError("receive timestamps must be non-decreasing")
        if (
            previous is not None
            and quote.timestamp_utc == previous.quote.timestamp_utc
            and (
                previous.quote.sequence is None
                or quote.sequence is None
                or quote.sequence <= previous.quote.sequence
            )
        ):
            raise HourlyAggregationError("same-timestamp events require increasing sequence IDs")
        if len(self._events) >= self.maximum_events:
            raise HourlyAggregationError("hourly event capacity exceeded; bucket is invalid")
        self._events.append(event)
        self._event_ids[event.event_id] = fingerprint
        self._last_event = event
        return True

    def finalize(
        self,
        *,
        close_time_utc: datetime,
        feed_coverage_ratio: Decimal,
    ) -> HourlyQuoteAggregate:
        """Finalize exactly one configured hour after external feed-health validation."""
        if self._bucket_open is None or not self._events:
            raise HourlyAggregationError("cannot finalize an empty hourly bucket")
        close = _utc(close_time_utc, "close_time_utc")
        if close != self._bucket_open + timedelta(hours=1):
            raise HourlyAggregationError("close_time_utc does not match configured hourly boundary")
        if not isinstance(feed_coverage_ratio, Decimal) or not feed_coverage_ratio.is_finite() or not Decimal(0) <= feed_coverage_ratio <= Decimal(1):
            raise HourlyAggregationError("feed_coverage_ratio must be within [0, 1]")
        if feed_coverage_ratio < self.minimum_feed_coverage:
            raise HourlyAggregationError("feed coverage is below configured minimum")
        if len(self._events) < self.minimum_events:
            raise HourlyAggregationError("hour contains fewer than required quote events")

        quotes = tuple(Quote(
            timestamp_utc=item.quote.timestamp_utc, bid=item.quote.bid,
            ask=item.quote.ask, sequence=item.quote.sequence,
        ) for item in self._events)
        try:
            validate_quote_order(quotes)
            bar = build_midpoint_ohlc(quotes, open_time_utc=self._bucket_open, close_time_utc=close)
        except MarketPrimitiveError as exc:
            raise HourlyAggregationError(str(exc)) from exc

        spreads: list[tuple[Decimal, Decimal]] = []
        weighted_sum = Decimal(0)
        high_time: datetime | None = None
        low_time: datetime | None = None
        high_index: int | None = None
        low_index: int | None = None
        observed_seconds = Decimal(0)
        changes: list[Decimal] = []
        for index, item in enumerate(self._events):
            quote = item.quote
            next_time = self._events[index + 1].quote.timestamp_utc if index + 1 < len(self._events) else close
            duration = Decimal(str((next_time - quote.timestamp_utc).total_seconds()))
            if duration > 0:
                spread = quote.ask - quote.bid
                spreads.append((spread, duration))
                weighted_sum += spread * duration
                observed_seconds += duration
            midpoint = (quote.bid + quote.ask) / Decimal(2)
            if midpoint == bar.high and high_time is None:
                high_time, high_index = quote.timestamp_utc, index
            if midpoint == bar.low and low_time is None:
                low_time, low_index = quote.timestamp_utc, index
            if index:
                previous = self._events[index - 1].quote
                changes.append(midpoint - (previous.bid + previous.ask) / Decimal(2))
        if not spreads:
            raise HourlyAggregationError("hour has no positive-duration spread observations")

        total_seconds = Decimal(3600)
        up = sum(value > 0 for value in changes)
        down = sum(value < 0 for value in changes)
        unchanged = sum(value == 0 for value in changes)
        directional = up + down
        imbalance = Decimal(up - down) / Decimal(directional) if directional else Decimal(0)
        unchanged_fraction = Decimal(unchanged) / Decimal(len(changes)) if changes else Decimal(0)
        path = sum((abs(value) for value in changes), Decimal(0))
        efficiency = abs(quotes[-1].midpoint - quotes[0].midpoint) / path if path else Decimal(0)
        with localcontext() as context:
            context.prec = 28
            midpoint_ratios = tuple(
                (self._events[index].quote.bid + self._events[index].quote.ask) /
                (self._events[index - 1].quote.bid + self._events[index - 1].quote.ask)
                for index in range(1, len(self._events))
            )
            variation = sum((ratio.ln() ** 2 for ratio in midpoint_ratios), Decimal(0)).sqrt()
        high_time = high_time or self._events[0].quote.timestamp_utc
        low_time = low_time or self._events[0].quote.timestamp_utc
        order = (
            "high_first" if high_index is not None and low_index is not None and high_index < low_index
            else "low_first" if high_index is not None and low_index is not None and low_index < high_index
            else "same_timestamp"
        )
        digest = hashlib.sha256("|".join(self._fingerprint(item) for item in self._events).encode("utf-8")).hexdigest()
        result = HourlyQuoteAggregate(
            symbol=self.symbol, source=self.source, stream_epoch=self.stream_epoch,
            open_time_utc=self._bucket_open, close_time_utc=close, midpoint_ohlc=bar,
            quote_count=len(self._events),
            spread_mean_time_weighted=weighted_sum / observed_seconds,
            spread_median_time_weighted=_weighted_quantile(spreads, Decimal("0.5")),
            spread_p95_time_weighted=_weighted_quantile(spreads, Decimal("0.95")),
            spread_max_observed=max(value for value, _ in spreads),
            quote_update_rate_per_second=Decimal(len(self._events)) / total_seconds,
            quote_direction_imbalance=imbalance, unchanged_midpoint_fraction=unchanged_fraction,
            high_occurrence_time_utc=high_time, low_occurrence_time_utc=low_time,
            high_low_order=order, path_efficiency=efficiency, realized_variation=variation,
            first_event_time_utc=self._events[0].quote.timestamp_utc,
            last_event_time_utc=self._events[-1].quote.timestamp_utc,
            first_received_at_utc=self._events[0].received_at_utc,
            last_received_at_utc=max(item.received_at_utc for item in self._events),
            feed_coverage_ratio=feed_coverage_ratio, source_event_digest=digest,
        )
        self._last_finalized = self._bucket_open
        self._events.clear()
        self._event_ids.clear()
        self._last_event = None
        self._bucket_open = None
        return result
