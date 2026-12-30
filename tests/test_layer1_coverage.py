from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.coverage import (
    ExpectedHour,
    HistoricalCoverageError,
    HistoricalCoveragePolicy,
    validate_historical_quote_coverage,
)
from hats_api.layer1.hourly_aggregation import CanonicalQuoteEnvelope
from hats_api.market_data import QuoteTickEvent

START = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)


def event(minute, sequence):
    timestamp = START + timedelta(minutes=minute)
    quote = QuoteTickEvent(
        symbol="EURUSD", timestamp_utc=timestamp, bid="1.1000",
        ask="1.1002", source="feed", sequence=sequence,
    )
    return CanonicalQuoteEnvelope(
        quote=quote, received_at_utc=timestamp,
        stream_epoch="history", event_id=f"q-{sequence}",
    )


def test_coverage_uses_expected_session_hours_and_reports_gaps():
    expected = (
        ExpectedHour(START, START + timedelta(hours=1)),
        ExpectedHour(START + timedelta(hours=1), START + timedelta(hours=2)),
    )
    events = (event(0, 1), event(30, 2), event(60, 3), event(90, 4))
    report = validate_historical_quote_coverage(
        events, expected, symbol="EURUSD", source="feed",
        policy=HistoricalCoveragePolicy(
            minimum_quotes_per_hour=2,
            minimum_covered_fraction=Decimal("1"),
            maximum_event_gap_seconds=1800,
        ),
    )
    assert report.expected_hour_count == 2
    assert report.covered_hour_count == 2
    assert report.coverage_fraction == 1
    assert report.eligible is True


def test_coverage_does_not_invent_weekend_hours_and_rejects_unexpected_quotes():
    first = ExpectedHour(START, START + timedelta(hours=1))
    monday = ExpectedHour(START + timedelta(days=3), START + timedelta(days=3, hours=1))
    events = (event(0, 1), event(30, 2))
    report = validate_historical_quote_coverage(
        events, (first, monday), symbol="EURUSD", source="feed",
        policy=HistoricalCoveragePolicy(minimum_quotes_per_hour=2),
    )
    assert report.expected_hour_count == 2
    assert report.covered_hour_count == 1
    assert report.eligible is False
    assert "one_or_more_hourly_intervals_not_covered" in report.reasons


def test_coverage_rejects_out_of_order_events_and_invalid_expected_intervals():
    with pytest.raises(HistoricalCoverageError, match="chronologically"):
        validate_historical_quote_coverage(
            (event(30, 2), event(0, 1)),
            (ExpectedHour(START, START + timedelta(hours=1)),),
            symbol="EURUSD", source="feed",
            policy=HistoricalCoveragePolicy(),
        )
    with pytest.raises(HistoricalCoverageError, match="exactly one hour"):
        ExpectedHour(START, START + timedelta(minutes=30))
