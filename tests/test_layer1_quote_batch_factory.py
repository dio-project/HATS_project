from datetime import UTC, datetime, timedelta

import pytest

from hats_api.layer1.contracts import Layer1Timeframe
from hats_api.layer1.quote_batch_factory import QuoteBackedLayer1BatchFactory
from hats_api.layer1.scheduling import CompletedCandle
from hats_api.market_data import MarketDataService, QuoteTickEvent
from hats_api.storage import ConfigStore

START = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
EVALUATED = datetime.now(UTC) + timedelta(hours=1)


@pytest.fixture
def market_data():
    store = ConfigStore("sqlite:///:memory:")
    store.initialize()
    service = MarketDataService(store)
    yield service
    store.engine.dispose()


def add_quote(service, timestamp, bid, ask):
    service.ingest_quote(
        QuoteTickEvent(
            symbol="EURUSD",
            timestamp_utc=timestamp,
            bid=bid,
            ask=ask,
            source="dukascopy",
        )
    )


def completed_candle():
    return CompletedCandle(
        symbol="EURUSD",
        timeframe="1h",
        source="dukascopy",
        open_time_utc=START + timedelta(hours=1),
        close_time_utc=START + timedelta(hours=2),
        is_closed=True,
    )


def test_quote_backed_factory_builds_batch_from_persisted_quotes(market_data):
    add_quote(market_data, START + timedelta(minutes=20), "1.1000", "1.1002")
    add_quote(
        market_data,
        START + timedelta(hours=1, minutes=20),
        "1.1002",
        "1.1004",
    )
    factory = QuoteBackedLayer1BatchFactory(
        market_data,
        timeframe_mapping={Layer1Timeframe.MICRO: "1h"},
        history_bars=2,
        clock=lambda: EVALUATED,
    )

    batch = factory(completed_candle())

    assert batch.symbol == "EURUSD"
    assert batch.timeframe is Layer1Timeframe.MICRO
    assert batch.reference_time_utc == START + timedelta(hours=2)
    assert batch.available_at_utc is not None
    assert batch.available_at_utc <= EVALUATED
    assert batch.evaluated_at_utc == batch.available_at_utc
    assert factory(completed_candle()) == batch
    assert batch.input_bar_count == 2
    assert batch.input_spread_count == 2
    assert len(batch.feature_values) == 39


def test_quote_backed_factory_fails_closed_for_missing_interval(market_data):
    add_quote(market_data, START + timedelta(minutes=20), "1.1000", "1.1002")
    factory = QuoteBackedLayer1BatchFactory(
        market_data,
        timeframe_mapping={Layer1Timeframe.MICRO: "1h"},
        history_bars=2,
        clock=lambda: EVALUATED,
    )

    with pytest.raises(ValueError, match="contains no quotes"):
        factory(completed_candle())


def test_quote_backed_factory_requires_explicit_unique_mapping(market_data):
    with pytest.raises(ValueError, match="non-empty mapping"):
        QuoteBackedLayer1BatchFactory(market_data, timeframe_mapping={})
    with pytest.raises(ValueError, match="only one Layer 1 timeframe"):
        QuoteBackedLayer1BatchFactory(
            market_data,
            timeframe_mapping={
                Layer1Timeframe.MACRO: "4h",
                Layer1Timeframe.MICRO: "4h",
            },
        )


def test_quote_backed_factory_rejects_unmapped_and_misaligned_candles(market_data):
    factory = QuoteBackedLayer1BatchFactory(
        market_data,
        timeframe_mapping={Layer1Timeframe.MICRO: "1h"},
        history_bars=1,
        clock=lambda: EVALUATED,
    )
    unmapped = CompletedCandle(
        symbol="EURUSD",
        timeframe="4h",
        source="dukascopy",
        open_time_utc=START - timedelta(hours=2),
        close_time_utc=START + timedelta(hours=2),
        is_closed=True,
    )
    with pytest.raises(ValueError, match="has no Layer 1 mapping"):
        factory(unmapped)

    misaligned = CompletedCandle(
        symbol="EURUSD",
        timeframe="1h",
        source="dukascopy",
        open_time_utc=START,
        close_time_utc=START + timedelta(hours=2),
        is_closed=True,
    )
    with pytest.raises(ValueError, match="does not match"):
        factory(misaligned)
