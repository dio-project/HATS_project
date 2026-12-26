from datetime import UTC, datetime, timedelta
from threading import Event

import pytest

from hats_api.layer1.contracts import Layer1Timeframe
from hats_api.layer1.worker import (
    Layer1OutboxWorker,
    _timeframe_mapping_from_environment,
)
from hats_api.market_data import CandleEvent, MarketDataService
from hats_api.storage import ConfigStore


@pytest.fixture
def service():
    store = ConfigStore("sqlite:///:memory:")
    store.initialize()
    value = MarketDataService(store)
    yield value
    store.engine.dispose()


def make_candle(timeframe="1h"):
    close = datetime.now(UTC) - timedelta(minutes=1)
    duration = timedelta(hours=4) if timeframe == "4h" else timedelta(hours=1)
    return CandleEvent(
        symbol="EURUSD",
        timeframe=timeframe,
        open_time_utc=close - duration,
        close_time_utc=close,
        open="1.1000",
        high="1.1010",
        low="1.0990",
        close="1.1005",
        is_closed=True,
        source="dukascopy",
    )


def test_worker_dispatches_only_configured_timeframes(service):
    service.ingest(make_candle("1h"))
    service.ingest(make_candle("4h"))
    handled = []
    worker = Layer1OutboxWorker(
        service,
        handled.append,
        source_timeframes=("1h",),
        batch_size=10,
        poll_interval_seconds=0.5,
    )

    assert worker.run_once() == 1
    assert [item.timeframe for item in handled] == ["1h"]


def test_worker_validates_configuration_and_stop_event(service):
    with pytest.raises(ValueError, match="must contain supported intervals"):
        Layer1OutboxWorker(service, lambda _: None, source_timeframes=())
    with pytest.raises(ValueError, match="must be unique"):
        Layer1OutboxWorker(
            service,
            lambda _: None,
            source_timeframes=("1h", "1h"),
        )

    worker = Layer1OutboxWorker(
        service,
        lambda _: None,
        source_timeframes=("1h",),
    )
    stopped = Event()
    stopped.set()
    worker.run_forever(stopped)



def test_worker_requires_explicit_analytical_timeframe_mapping(monkeypatch):
    monkeypatch.delenv("HATS_LAYER1_TIMEFRAME_MAPPING", raising=False)
    with pytest.raises(RuntimeError, match="is required"):
        _timeframe_mapping_from_environment()

    monkeypatch.setenv(
        "HATS_LAYER1_TIMEFRAME_MAPPING",
        '{"macro":"1d","intermediate":"4h","micro":"1h"}',
    )
    assert _timeframe_mapping_from_environment() == {
        Layer1Timeframe.MACRO: "1d",
        Layer1Timeframe.INTERMEDIATE: "4h",
        Layer1Timeframe.MICRO: "1h",
    }

    monkeypatch.setenv("HATS_LAYER1_TIMEFRAME_MAPPING", "{invalid")
    with pytest.raises(RuntimeError, match="valid JSON"):
        _timeframe_mapping_from_environment()
