from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.hourly_aggregation import (
    CanonicalQuoteEnvelope,
    HourlyAggregationError,
    HourlyQuoteAggregator,
)
from hats_api.market_data import QuoteTickEvent
from hats_api.layer1.quote_provider import canonical_envelopes_from_records, replay_completed_hour

START = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)


def envelope(minute, bid, ask, sequence, event_id):
    timestamp = START + timedelta(minutes=minute)
    quote = QuoteTickEvent(
        symbol="eurusd", timestamp_utc=timestamp, bid=bid, ask=ask,
        source="test-feed", sequence=sequence,
    )
    return CanonicalQuoteEnvelope(
        quote=quote, received_at_utc=timestamp + timedelta(milliseconds=10),
        stream_epoch="session-1", event_id=event_id,
    )


def make_aggregator(**kwargs):
    return HourlyQuoteAggregator(
        symbol="EURUSD", source="test-feed", stream_epoch="session-1", **kwargs
    )


def test_hourly_aggregation_computes_midpoint_path_and_time_weighted_spread():
    aggregator = make_aggregator()
    events = (
        envelope(0, "1.1000", "1.1002", 1, "q1"),
        envelope(20, "1.1005", "1.1007", 2, "q2"),
        envelope(40, "1.0995", "1.0997", 3, "q3"),
        envelope(59, "1.1002", "1.1004", 4, "q4"),
    )
    for event in events:
        assert aggregator.add(event) is True

    result = aggregator.finalize(
        close_time_utc=START + timedelta(hours=1),
        feed_coverage_ratio=Decimal("1"),
    )

    assert result.midpoint_ohlc.open == Decimal("1.1001")
    assert result.midpoint_ohlc.high == Decimal("1.1006")
    assert result.midpoint_ohlc.low == Decimal("1.0996")
    assert result.midpoint_ohlc.close == Decimal("1.1003")
    assert result.quote_count == 4
    assert result.spread_mean_time_weighted == Decimal("0.0002")
    assert result.high_occurrence_time_utc == START + timedelta(minutes=20)
    assert result.low_occurrence_time_utc == START + timedelta(minutes=40)
    assert result.high_low_order == "high_first"
    assert result.quote_direction_imbalance == Decimal(1) / Decimal(3)
    assert result.unchanged_midpoint_fraction == 0
    assert result.source_event_digest and len(result.source_event_digest) == 64


def test_identical_replay_is_idempotent_but_conflicting_replay_is_rejected():
    aggregator = make_aggregator()
    event = envelope(0, "1.1", "1.1002", 1, "event-1")
    assert aggregator.add(event) is True
    assert aggregator.add(event) is False
    conflicting = envelope(0, "1.1001", "1.1003", 1, "event-1")
    with pytest.raises(HourlyAggregationError, match="conflicting payload"):
        aggregator.add(conflicting)


def test_out_of_order_and_unsequenced_same_timestamp_events_are_rejected():
    aggregator = make_aggregator()
    aggregator.add(envelope(10, "1.1", "1.1002", 1, "first"))
    with pytest.raises(HourlyAggregationError, match="out-of-order"):
        aggregator.add(envelope(9, "1.1", "1.1002", 2, "late"))

    same_time = make_aggregator()
    same_time.add(envelope(10, "1.1", "1.1002", None, "first"))
    with pytest.raises(HourlyAggregationError, match="same-timestamp"):
        same_time.add(envelope(10, "1.1", "1.1002", None, "second"))


def test_finalization_fails_closed_on_inadequate_coverage_or_event_capacity():
    aggregator = make_aggregator(minimum_feed_coverage=Decimal("0.99"))
    aggregator.add(envelope(0, "1.1", "1.1002", 1, "q1"))
    aggregator.add(envelope(30, "1.1", "1.1002", 2, "q2"))
    with pytest.raises(HourlyAggregationError, match="coverage"):
        aggregator.finalize(
            close_time_utc=START + timedelta(hours=1),
            feed_coverage_ratio=Decimal("0.95"),
        )

    bounded = make_aggregator(maximum_events_per_hour=1, minimum_events_per_hour=1)
    bounded.add(envelope(0, "1.1", "1.1002", 1, "q1"))
    with pytest.raises(HourlyAggregationError, match="capacity"):
        bounded.add(envelope(30, "1.1", "1.1002", 2, "q2"))


def test_finalized_hour_cannot_be_reopened():
    aggregator = make_aggregator()
    aggregator.add(envelope(0, "1.1", "1.1002", 1, "q1"))
    aggregator.add(envelope(30, "1.1", "1.1002", 2, "q2"))
    aggregator.finalize(
        close_time_utc=START + timedelta(hours=1),
        feed_coverage_ratio=Decimal("1"),
    )
    with pytest.raises(HourlyAggregationError, match="finalized"):
        aggregator.add(envelope(40, "1.1", "1.1002", 3, "q3"))



def test_historical_quote_records_replay_through_the_same_hourly_aggregator():
    records = []
    for minute, bid, ask, sequence in (
        (0, "1.1000", "1.1002", 1),
        (20, "1.1005", "1.1007", 2),
        (40, "1.0995", "1.0997", 3),
    ):
        timestamp = START + timedelta(minutes=minute)
        records.append({
            "symbol": "EURUSD",
            "source": "test-feed",
            "timestamp_utc": timestamp.isoformat(),
            "ingested_at": (timestamp + timedelta(milliseconds=5)).isoformat(),
            "bid": bid,
            "ask": ask,
            "sequence": sequence,
            "source_timestamp": None,
            "source_timezone": None,
        })
    envelopes = canonical_envelopes_from_records(records, stream_epoch="history-import-1")
    result = replay_completed_hour(
        envelopes, symbol="EURUSD", source="test-feed",
        stream_epoch="history-import-1",
        close_time_utc=START + timedelta(hours=1),
        feed_coverage_ratio=Decimal("1"),
    )
    assert result.quote_count == 3
    assert result.midpoint_ohlc.high == Decimal("1.1006")



def test_historical_backfill_uses_event_time_not_import_timestamp_as_availability():
    event_time = START
    imported_at = START + timedelta(days=100)
    envelopes = canonical_envelopes_from_records(
        [{
            "symbol": "EURUSD", "source": "feed",
            "timestamp_utc": event_time.isoformat(),
            "ingested_at": imported_at.isoformat(),
            "bid": "1.1000", "ask": "1.1002", "sequence": 1,
            "source_timestamp": None, "source_timezone": None,
        }],
        stream_epoch="backfill",
    )
    assert envelopes[0].received_at_utc == event_time
