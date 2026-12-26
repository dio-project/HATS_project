from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import Layer1Timeframe
from hats_api.layer1.feature_pipeline import calculate_layer1_feature_batch
from hats_api.layer1.market_primitives import Quote
from hats_api.layer1.quote_aggregation import (
    AvailableQuote,
    BarInterval,
    QuoteAggregationError,
    build_layer1_quote_inputs,
    quote_observations_from_records,
)
from hats_api.market_data import MarketDataService, QuoteTickEvent
from hats_api.storage import ConfigStore

START = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)


def available_quote(
    timestamp,
    bid="1.1000",
    ask="1.1002",
    *,
    sequence=None,
    available_at=None,
    symbol="EURUSD",
    source="dukascopy",
):
    return AvailableQuote(
        symbol=symbol,
        source=source,
        quote=Quote(
            timestamp_utc=timestamp,
            bid=Decimal(bid),
            ask=Decimal(ask),
            sequence=sequence,
        ),
        available_at_utc=available_at or timestamp,
    )


def two_hour_history():
    intervals = (
        BarInterval(START, START + timedelta(hours=1)),
        BarInterval(START + timedelta(hours=1), START + timedelta(hours=2)),
    )
    quotes = (
        available_quote(START + timedelta(minutes=15)),
        available_quote(
            START + timedelta(minutes=45),
            bid="1.1002",
            ask="1.1004",
        ),
        available_quote(
            START + timedelta(hours=1, minutes=15),
            bid="1.1004",
            ask="1.1006",
        ),
        available_quote(
            START + timedelta(hours=1, minutes=45),
            bid="1.1006",
            ask="1.1008",
        ),
    )
    return quotes, intervals


def test_quote_aggregation_builds_aligned_midpoint_and_spread_inputs():
    quotes, intervals = two_hour_history()
    result = build_layer1_quote_inputs(
        quotes,
        intervals,
        evaluated_at_utc=START + timedelta(hours=2),
    )

    assert result.symbol == "EURUSD"
    assert result.source == "dukascopy"
    assert len(result.midpoint_bars) == 2
    assert len(result.price_observations) == 2
    assert len(result.spread_observations) == 2
    assert result.midpoint_bars[0].open == Decimal("1.1001")
    assert result.midpoint_bars[0].close == Decimal("1.1003")
    assert result.spread_observations[0].median_spread == Decimal("0.0002")
    assert result.spread_observations[0].quote_count == 2
    assert result.reference_time_utc == START + timedelta(hours=2)
    assert result.available_at_utc == START + timedelta(hours=2)


def test_quote_aggregation_uses_actual_late_availability_without_backdating():
    quotes, intervals = two_hour_history()
    delayed = (
        *quotes[:-1],
        available_quote(
            quotes[-1].quote.timestamp_utc,
            bid="1.1006",
            ask="1.1008",
            available_at=START + timedelta(hours=2, minutes=3),
        ),
    )
    result = build_layer1_quote_inputs(
        delayed,
        intervals,
        evaluated_at_utc=START + timedelta(hours=2, minutes=3),
    )
    assert result.available_at_utc == START + timedelta(hours=2, minutes=3)
    assert result.price_observations[-1].available_at_utc == (
        START + timedelta(hours=2, minutes=3)
    )


def test_quote_aggregation_rejects_quotes_not_yet_available_at_evaluation():
    quotes, intervals = two_hour_history()
    delayed = (
        *quotes[:-1],
        available_quote(
            quotes[-1].quote.timestamp_utc,
            available_at=START + timedelta(hours=2, minutes=1),
        ),
    )
    with pytest.raises(QuoteAggregationError, match="unavailable at evaluation"):
        build_layer1_quote_inputs(
            delayed,
            intervals,
            evaluated_at_utc=START + timedelta(hours=2),
        )


def test_empty_expected_interval_is_never_fabricated_or_skipped():
    quotes, intervals = two_hour_history()
    incomplete = quotes[:2]
    with pytest.raises(QuoteAggregationError, match="contains no quotes"):
        build_layer1_quote_inputs(
            incomplete,
            intervals,
            evaluated_at_utc=START + timedelta(hours=2),
        )


def test_equal_timestamps_require_increasing_sequences():
    timestamp = START + timedelta(minutes=10)
    quotes = (
        available_quote(timestamp, sequence=2),
        available_quote(
            timestamp,
            bid="1.1001",
            ask="1.1003",
            sequence=1,
        ),
    )
    interval = (BarInterval(START, START + timedelta(hours=1)),)
    with pytest.raises(QuoteAggregationError, match="sequence IDs must increase"):
        build_layer1_quote_inputs(
            quotes,
            interval,
            evaluated_at_utc=START + timedelta(hours=1),
        )


def test_quote_history_must_be_source_and_symbol_consistent():
    quotes, intervals = two_hour_history()
    mixed = (
        *quotes[:-1],
        available_quote(
            quotes[-1].quote.timestamp_utc,
            symbol="GBPUSD",
        ),
    )
    with pytest.raises(QuoteAggregationError, match="one symbol and one source"):
        build_layer1_quote_inputs(
            mixed,
            intervals,
            evaluated_at_utc=START + timedelta(hours=2),
        )


def test_quote_availability_must_be_monotonic_in_event_order():
    quotes, intervals = two_hour_history()
    reordered_availability = (
        quotes[0],
        available_quote(
            quotes[1].quote.timestamp_utc,
            available_at=START + timedelta(hours=1, minutes=30),
        ),
        available_quote(
            quotes[2].quote.timestamp_utc,
            bid="1.1004",
            ask="1.1006",
            available_at=START + timedelta(hours=1, minutes=20),
        ),
        quotes[3],
    )
    with pytest.raises(QuoteAggregationError, match="availability must be non-decreasing"):
        build_layer1_quote_inputs(
            reordered_availability,
            intervals,
            evaluated_at_utc=START + timedelta(hours=2),
        )


def test_bar_intervals_must_be_complete_and_non_overlapping():
    quotes, intervals = two_hour_history()
    overlapping = (
        intervals[0],
        BarInterval(
            START + timedelta(minutes=30),
            START + timedelta(hours=2),
        ),
    )
    with pytest.raises(QuoteAggregationError, match="non-overlapping"):
        build_layer1_quote_inputs(
            quotes,
            overlapping,
            evaluated_at_utc=START + timedelta(hours=2),
        )
    with pytest.raises(QuoteAggregationError, match="complete at evaluation"):
        build_layer1_quote_inputs(
            quotes[:2],
            intervals,
            evaluated_at_utc=START + timedelta(hours=1),
        )


def test_quote_records_are_converted_with_actual_ingestion_availability():
    record = {
        "symbol": "EURUSD",
        "source": "dukascopy",
        "timestamp_utc": (START + timedelta(minutes=10)).isoformat(),
        "bid": "1.1000",
        "ask": "1.1002",
        "sequence": 5,
        "ingested_at": (START + timedelta(minutes=10, seconds=1)).isoformat(),
    }
    result = quote_observations_from_records((record,))
    assert len(result) == 1
    assert result[0].quote.sequence == 5
    assert result[0].available_at_utc == START + timedelta(minutes=10, seconds=1)


def test_invalid_persisted_quote_record_is_rejected():
    with pytest.raises(QuoteAggregationError, match="invalid persisted quote record"):
        quote_observations_from_records(({"symbol": "EURUSD"},))



def test_persisted_quotes_flow_into_symbol_bound_layer1_feature_batch():
    store = ConfigStore("sqlite:///:memory:")
    store.initialize()
    service = MarketDataService(store)
    interval = BarInterval(START, START + timedelta(hours=1))
    quote_times = (
        START + timedelta(minutes=5),
        START + timedelta(minutes=20),
        START + timedelta(minutes=40),
        START + timedelta(minutes=55),
    )
    try:
        for index, timestamp in enumerate(quote_times, start=1):
            result = service.ingest_quote(
                QuoteTickEvent(
                    symbol="EURUSD",
                    timestamp_utc=timestamp,
                    bid=Decimal("1.1000") + Decimal(index) / Decimal(10000),
                    ask=Decimal("1.1002") + Decimal(index) / Decimal(10000),
                    source="dukascopy",
                    sequence=index,
                )
            )
            assert result.status == "accepted"

        evaluation_time = datetime.now(UTC) + timedelta(seconds=1)
        records = service.get_quotes(
            "EURUSD",
            "dukascopy",
            interval.open_time_utc,
            interval.close_time_utc,
        )
        available_quotes = quote_observations_from_records(records)
        inputs = build_layer1_quote_inputs(
            available_quotes,
            (interval,),
            evaluated_at_utc=evaluation_time,
        )
        batch = calculate_layer1_feature_batch(
            symbol=inputs.symbol,
            source=inputs.source,
            timeframe=Layer1Timeframe.MICRO,
            evaluated_at_utc=evaluation_time,
            price_observations=inputs.price_observations,
            midpoint_bars=inputs.midpoint_bars,
            spread_observations=inputs.spread_observations,
        )
        assert batch.symbol == "EURUSD"
        assert batch.reference_time_utc == interval.close_time_utc
        assert batch.available_at_utc == inputs.available_at_utc
    finally:
        store.engine.dispose()



def test_quote_input_batch_rejects_overlapping_intervals():
    quotes, intervals = two_hour_history()
    result = build_layer1_quote_inputs(
        quotes,
        intervals,
        evaluated_at_utc=START + timedelta(hours=2),
    )
    overlapping = (
        intervals[0],
        BarInterval(
            START + timedelta(minutes=30),
            START + timedelta(hours=2),
        ),
    )
    with pytest.raises(QuoteAggregationError, match="ordered and non-overlapping"):
        type(result)(
            symbol=result.symbol,
            source=result.source,
            evaluated_at_utc=result.evaluated_at_utc,
            intervals=overlapping,
            midpoint_bars=result.midpoint_bars,
            price_observations=result.price_observations,
            spread_observations=result.spread_observations,
        )
