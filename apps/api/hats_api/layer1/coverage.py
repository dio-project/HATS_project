"""Session-calendar-aware historical quote coverage and integrity reporting."""
from __future__ import annotations

from bisect import bisect_right

from collections.abc import Sequence

from dataclasses import dataclass

from datetime import UTC, datetime

from decimal import Decimal

from itertools import pairwise

from hats_api.layer1.hourly_aggregation import CanonicalQuoteEnvelope

class HistoricalCoverageError(ValueError):
    """Raised when expected intervals or quote history cannot be evaluated."""


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise HistoricalCoverageError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class ExpectedHour:
    open_time_utc: datetime
    close_time_utc: datetime

    def __post_init__(self) -> None:
        open_time = _utc(self.open_time_utc, "expected open")
        close_time = _utc(self.close_time_utc, "expected close")
        if (close_time - open_time).total_seconds() != 3600:
            raise HistoricalCoverageError("each expected interval must be exactly one hour")
        object.__setattr__(self, "open_time_utc", open_time)
        object.__setattr__(self, "close_time_utc", close_time)


@dataclass(frozen=True, slots=True)
class HistoricalCoveragePolicy:
    minimum_quotes_per_hour: int = 2
    minimum_covered_fraction: Decimal = Decimal("0.98")
    maximum_event_gap_seconds: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.minimum_quotes_per_hour, bool) or not isinstance(self.minimum_quotes_per_hour, int) or self.minimum_quotes_per_hour < 2:
            raise HistoricalCoverageError("minimum_quotes_per_hour must be an integer >= 2")
        if not isinstance(self.minimum_covered_fraction, Decimal) or not self.minimum_covered_fraction.is_finite() or not Decimal(0) < self.minimum_covered_fraction <= Decimal(1):
            raise HistoricalCoverageError("minimum_covered_fraction must be within (0, 1]")
        if self.maximum_event_gap_seconds is not None and (
            isinstance(self.maximum_event_gap_seconds, bool)
            or not isinstance(self.maximum_event_gap_seconds, int)
            or self.maximum_event_gap_seconds <= 0
        ):
            raise HistoricalCoverageError("maximum_event_gap_seconds must be a positive integer")


@dataclass(frozen=True, slots=True)
class HourCoverage:
    interval: ExpectedHour
    quote_count: int
    maximum_event_gap_seconds: Decimal | None
    covered: bool
    reason: str | None


@dataclass(frozen=True, slots=True)
class HistoricalCoverageReport:
    symbol: str
    source: str
    expected_hour_count: int
    covered_hour_count: int
    coverage_fraction: Decimal
    quote_event_count: int
    unexpected_event_count: int
    first_event_time_utc: datetime | None
    last_event_time_utc: datetime | None
    maximum_observed_gap_seconds: Decimal | None
    eligible: bool
    hourly_coverage: tuple[HourCoverage, ...]
    reasons: tuple[str, ...]


def validate_historical_quote_coverage(
    events: Sequence[CanonicalQuoteEnvelope],
    expected_hours: Sequence[ExpectedHour],
    *,
    symbol: str,
    source: str,
    policy: HistoricalCoveragePolicy,
) -> HistoricalCoverageReport:
    """Compare canonical quote events with intervals from an authoritative session calendar.

    This reports data presence and configured gap thresholds. It does not infer
    expected market hours, treat weekends as missing bars, or claim that a
    low-update interval is a provider outage without a source-specific policy.
    """
    normalized_symbol = symbol.strip().upper()
    normalized_source = source.strip()
    if not normalized_symbol or not normalized_source:
        raise HistoricalCoverageError("symbol and source are required")
    hours = tuple(expected_hours)
    if not hours:
        raise HistoricalCoverageError("expected_hours must not be empty")
    if any(not isinstance(item, ExpectedHour) for item in hours):
        raise TypeError("expected_hours must contain ExpectedHour values")
    for previous, current in pairwise(hours):
        if current.open_time_utc < previous.close_time_utc:
            raise HistoricalCoverageError("expected hourly intervals must be ordered and non-overlapping")
    if not isinstance(policy, HistoricalCoveragePolicy):
        raise TypeError("policy must be HistoricalCoveragePolicy")

    rows = tuple(events)
    previous_key: tuple[datetime, int | None] | None = None
    for event in rows:
        if not isinstance(event, CanonicalQuoteEnvelope):
            raise TypeError("events must contain CanonicalQuoteEnvelope values")
        quote = event.quote
        if quote.symbol != normalized_symbol or quote.source != normalized_source:
            raise HistoricalCoverageError("quote history must contain exactly one symbol and source")
        sequence = quote.sequence
        key = (quote.timestamp_utc, sequence)
        if previous_key is not None:
            previous_timestamp, previous_sequence = previous_key
            if quote.timestamp_utc < previous_timestamp:
                raise HistoricalCoverageError("quote events must be chronologically ordered")
            if quote.timestamp_utc == previous_timestamp and (
                sequence is None or previous_sequence is None or sequence <= previous_sequence
            ):
                raise HistoricalCoverageError("same-time quote events require increasing sequence IDs")
        previous_key = key

    starts = [item.open_time_utc for item in hours]
    buckets: list[list[datetime]] = [[] for _ in hours]
    unexpected = 0
    for event in rows:
        timestamp = event.quote.timestamp_utc
        index = bisect_right(starts, timestamp) - 1
        if index < 0 or timestamp >= hours[index].close_time_utc:
            unexpected += 1
            continue
        buckets[index].append(timestamp)

    hourly: list[HourCoverage] = []
    maximum_observed_gap: Decimal | None = None
    for interval, timestamps in zip(hours, buckets):
        if timestamps:
            gaps = [Decimal(str((timestamps[0] - interval.open_time_utc).total_seconds()))]
            gaps.extend(Decimal(str((right - left).total_seconds())) for left, right in pairwise(timestamps))
            gaps.append(Decimal(str((interval.close_time_utc - timestamps[-1]).total_seconds())))
        else:
            gaps = [Decimal(3600)]
        maximum_gap = max(gaps) if gaps else Decimal(3600)
        maximum_observed_gap = maximum_gap if maximum_observed_gap is None else max(maximum_observed_gap, maximum_gap)
        reason = None
        if len(timestamps) < policy.minimum_quotes_per_hour:
            reason = "insufficient_quote_events"
        elif policy.maximum_event_gap_seconds is not None and maximum_gap > Decimal(policy.maximum_event_gap_seconds):
            reason = "maximum_event_gap_exceeded"
        hourly.append(HourCoverage(
            interval=interval, quote_count=len(timestamps),
            maximum_event_gap_seconds=maximum_gap,
            covered=reason is None, reason=reason,
        ))

    covered_count = sum(item.covered for item in hourly)
    fraction = Decimal(covered_count) / Decimal(len(hours))
    reasons: list[str] = []
    if fraction < policy.minimum_covered_fraction:
        reasons.append("covered_fraction_below_policy")
    if unexpected:
        reasons.append("quotes_outside_expected_session_intervals")
    if any(not item.covered for item in hourly):
        reasons.append("one_or_more_hourly_intervals_not_covered")
    return HistoricalCoverageReport(
        symbol=normalized_symbol, source=normalized_source,
        expected_hour_count=len(hours), covered_hour_count=covered_count,
        coverage_fraction=fraction, quote_event_count=len(rows),
        unexpected_event_count=unexpected,
        first_event_time_utc=rows[0].quote.timestamp_utc if rows else None,
        last_event_time_utc=rows[-1].quote.timestamp_utc if rows else None,
        maximum_observed_gap_seconds=maximum_observed_gap,
        eligible=not reasons, hourly_coverage=tuple(hourly), reasons=tuple(reasons),
    )
