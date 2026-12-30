from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.baselines import (
    BaselineUnavailableError,
    calculate_prior_realized_volatility,
    calculate_prior_spread_baseline,
)
from hats_api.layer1.hourly_aggregation import CanonicalQuoteEnvelope, HourlyQuoteAggregator
from hats_api.layer1.market_primitives import MidpointOHLC
from hats_api.market_data import QuoteTickEvent

START = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)


def prior_aggregates(count=24):
    aggregator = HourlyQuoteAggregator(
        symbol="EURUSD", source="feed", stream_epoch="baseline",
        minimum_feed_coverage=Decimal("0.9"),
    )
    results = []
    sequence = 0
    for hour in range(count):
        open_time = START + timedelta(hours=hour)
        for minute, midpoint in ((0, Decimal("1.1000")), (30, Decimal("1.1001"))):
            timestamp = open_time + timedelta(minutes=minute)
            sequence += 1
            quote = QuoteTickEvent(
                symbol="EURUSD", timestamp_utc=timestamp,
                bid=midpoint - Decimal("0.0001"), ask=midpoint + Decimal("0.0001"),
                source="feed", sequence=sequence,
            )
            aggregator.add(CanonicalQuoteEnvelope(
                quote=quote, received_at_utc=timestamp,
                stream_epoch="baseline", event_id=f"q-{sequence}",
            ))
        results.append(aggregator.finalize(
            close_time_utc=open_time + timedelta(hours=1),
            feed_coverage_ratio=Decimal("1"),
        ))
    return tuple(results)


def test_spread_baseline_uses_only_previous_24_completed_hours():
    aggregates = prior_aggregates()
    result = calculate_prior_spread_baseline(
        aggregates, symbol="EURUSD", source="feed",
        current_hour_open_utc=START + timedelta(hours=24),
    )
    assert result.sample_count == 24
    assert result.value == Decimal("0.0002")
    assert result.window_end_utc == START + timedelta(hours=24)


def test_spread_baseline_rejects_insufficient_or_future_only_history():
    with pytest.raises(BaselineUnavailableError, match="insufficient"):
        calculate_prior_spread_baseline(
            prior_aggregates(12), symbol="EURUSD", source="feed",
            current_hour_open_utc=START + timedelta(hours=12),
        )


def test_prior_volatility_baseline_uses_only_completed_bars():
    bars = []
    previous = Decimal("1.1000")
    for index in range(30):
        open_time = START + timedelta(hours=index)
        close = previous + Decimal("0.0001") * (1 if index % 2 else -1)
        bars.append(MidpointOHLC(
            open_time_utc=open_time,
            close_time_utc=open_time + timedelta(hours=1),
            open=previous, high=max(previous, close) + Decimal("0.0001"),
            low=min(previous, close) - Decimal("0.0001"),
            close=close, observation_count=10,
        ))
        previous = close
    result = calculate_prior_realized_volatility(
        bars, reference_index=29, lookback_bars=24,
    )
    assert result.sample_count == 24
    assert result.value > 0
    assert result.window_end_utc == bars[29].close_time_utc
    with pytest.raises(BaselineUnavailableError, match="insufficient"):
        calculate_prior_realized_volatility(bars, reference_index=10, lookback_bars=24)
