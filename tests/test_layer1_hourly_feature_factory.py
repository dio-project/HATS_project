from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.hourly_aggregation import CanonicalQuoteEnvelope, HourlyQuoteAggregator
from hats_api.layer1.hourly_feature_factory import (
    HourlyFeatureFactoryError,
    aggregate_hourly_quotes_to_interval,
)
from hats_api.layer1.market_data import QuoteTickEvent
from hats_api.layer1.timeframe_alignment import ForexSessionCalendar


START = datetime(2026, 1, 5, 22, 0, tzinfo=UTC)


def hourly_aggregates(count=4):
    aggregator = HourlyQuoteAggregator(
        symbol="EURUSD", source="feed", stream_epoch="factory",
        minimum_feed_coverage=Decimal("0.9"),
    )
    results = []
    sequence = 0
    for hour in range(count):
        opened = START + timedelta(hours=hour)
        base = Decimal("1.1000") + Decimal(hour) * Decimal("0.0001")
        for minute, midpoint in ((0, base), (30, base + Decimal("0.00005"))):
            timestamp = opened + timedelta(minutes=minute)
            sequence += 1
            quote = QuoteTickEvent(
                symbol="EURUSD", timestamp_utc=timestamp,
                bid=midpoint - Decimal("0.0001"),
                ask=midpoint + Decimal("0.0001"),
                source="feed", sequence=sequence,
            )
            aggregator.add(CanonicalQuoteEnvelope(
                quote=quote, received_at_utc=timestamp,
                stream_epoch="factory", event_id=f"e-{sequence}",
            ))
        results.append(aggregator.finalize(
            close_time_utc=opened + timedelta(hours=1),
            feed_coverage_ratio=Decimal("1"),
        ))
    return tuple(results)


def test_higher_timeframe_ohlc_and_spread_are_derived_from_hourly_aggregates():
    calendar = ForexSessionCalendar()
    aggregates = hourly_aggregates()
    bar, price, spread, available = aggregate_hourly_quotes_to_interval(
        aggregates,
        open_time_utc=START,
        close_time_utc=START + timedelta(hours=4),
        calendar=calendar,
        symbol="EURUSD",
        source="feed",
    )
    assert bar.open == aggregates[0].midpoint_ohlc.open
    assert bar.high == max(item.midpoint_ohlc.high for item in aggregates)
    assert bar.low == min(item.midpoint_ohlc.low for item in aggregates)
    assert bar.close == aggregates[-1].midpoint_ohlc.close
    assert bar.observation_count == sum(item.midpoint_ohlc.observation_count for item in aggregates)
    assert price.timestamp_utc == START + timedelta(hours=4)
    assert spread.median_spread == Decimal("0.0002")
    assert spread.quote_count == 8
    assert available == aggregates[-1].last_received_at_utc


def test_higher_timeframe_aggregation_fails_closed_when_one_hour_is_missing():
    with pytest.raises(HourlyFeatureFactoryError, match="missing or misaligned"):
        aggregate_hourly_quotes_to_interval(
            hourly_aggregates()[:-1],
            open_time_utc=START,
            close_time_utc=START + timedelta(hours=4),
            calendar=ForexSessionCalendar(),
            symbol="EURUSD",
            source="feed",
        )
