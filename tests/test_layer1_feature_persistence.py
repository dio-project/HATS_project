from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import Layer1Timeframe
from hats_api.layer1.feature_persistence import Layer1FeatureBatchStore
from hats_api.layer1.feature_pipeline import (
    Layer1FeatureConfig,
    calculate_layer1_feature_batch,
)
from hats_api.layer1.feature_processing import (
    CompletedCandleFeatureProcessor,
    Layer1FeatureProcessingError,
)
from hats_api.layer1.scheduling import (
    CandleJobStatus,
    CompletedCandle,
    CompletedCandleScheduler,
)
from hats_api.layer1.swing_detection import PriceObservation
from hats_api.market_data import CandleEvent
from hats_api.storage import ConfigStore

START = datetime(2026, 1, 1, tzinfo=UTC)


@pytest.fixture
def stores():
    config_store = ConfigStore("sqlite:///:memory:")
    config_store.initialize()
    feature_store = Layer1FeatureBatchStore(config_store)
    scheduler = CompletedCandleScheduler(config_store)
    yield config_store, feature_store, scheduler
    config_store.engine.dispose()


def make_batch(symbol="EURUSD", start=START, source="dukascopy"):
    observations = tuple(
        PriceObservation(
            timestamp_utc=start + timedelta(hours=index + 1),
            close=Decimal(100 + index),
            available_at_utc=start + timedelta(hours=index + 1),
        )
        for index in range(12)
    )
    return calculate_layer1_feature_batch(
        symbol=symbol,
        source=source,
        timeframe=Layer1Timeframe.MICRO,
        evaluated_at_utc=observations[-1].timestamp_utc,
        price_observations=observations,
        midpoint_bars=(),
        config=Layer1FeatureConfig(
            direction_lookback_bars=2,
            trend_lookback_bars=2,
            retracement_lookback_episodes=1,
            volatility_short_lookback=2,
            volatility_long_lookback=3,
            volatility_reference_lookback=2,
            structure_swing_lookback=4,
            structure_breakout_lookback_bars=2,
            stability_lookback=2,
            stability_reference_lookback=2,
            stability_volatility_window=2,
            stability_volatility_lookback=2,
            stability_volatility_reference_lookback=2,
        ),
    )


def make_candle():
    close = START + timedelta(hours=12)
    return CompletedCandle(
        symbol="EURUSD",
        timeframe="1h",
        source="dukascopy",
        open_time_utc=close - timedelta(hours=1),
        close_time_utc=close,
        is_closed=True,
    )


def test_feature_batch_round_trip_is_immutable_and_idempotent(stores):
    _, feature_store, _ = stores
    batch = make_batch()

    first = feature_store.persist(batch)
    second = feature_store.persist(batch)
    restored = feature_store.get(first.batch_id)

    assert first.status == "stored"
    assert second.status == "existing"
    assert restored == batch


def test_feature_batch_history_is_chronological_and_scoped(stores):
    _, feature_store, _ = stores
    first = make_batch()
    feature_store.persist(first)

    later_observations = tuple(
        PriceObservation(
            timestamp_utc=START + timedelta(days=1, hours=index + 1),
            close=Decimal(110 + index),
            available_at_utc=START + timedelta(days=1, hours=index + 1),
        )
        for index in range(12)
    )
    later = calculate_layer1_feature_batch(
        symbol="EURUSD",
        source="dukascopy",
        timeframe=Layer1Timeframe.MICRO,
        evaluated_at_utc=later_observations[-1].timestamp_utc,
        price_observations=later_observations,
        midpoint_bars=(),
        config=Layer1FeatureConfig(
            direction_lookback_bars=2,
            trend_lookback_bars=2,
            retracement_lookback_episodes=1,
            volatility_short_lookback=2,
            volatility_long_lookback=3,
            volatility_reference_lookback=2,
            structure_swing_lookback=4,
            structure_breakout_lookback_bars=2,
            stability_lookback=2,
            stability_reference_lookback=2,
            stability_volatility_window=2,
            stability_volatility_lookback=2,
            stability_volatility_reference_lookback=2,
        ),
    )
    feature_store.persist(later)
    other_source = make_batch(start=START + timedelta(days=2), source="oanda")
    feature_store.persist(other_source)

    history = feature_store.get_history(
        symbol="eurusd",
        source="dukascopy",
        timeframe=Layer1Timeframe.MICRO,
    )
    assert history == [first, later]


def test_completed_candle_processor_persists_once(stores):
    _, feature_store, scheduler = stores
    batch = make_batch()
    calls = []

    processor = CompletedCandleFeatureProcessor(
        scheduler,
        feature_store,
        lambda _: calls.append(batch) or batch,
    )
    candle = make_candle()

    first = processor.process(candle, now_utc=candle.close_time_utc)
    second = processor.process(candle, now_utc=candle.close_time_utc)

    assert first.job.status is CandleJobStatus.PROCESSED
    assert first.persistence.status == "stored"
    assert second.job.status is CandleJobStatus.SUCCEEDED
    assert second.persistence is None
    assert calls == [batch]
    assert feature_store.get_history(
        symbol="EURUSD",
        timeframe=Layer1Timeframe.MICRO,
        source="dukascopy",
    ) == [batch]


def test_completed_candle_processor_rejects_mismatched_reference(stores):
    _, feature_store, scheduler = stores
    wrong_batch = make_batch(symbol="GBPUSD")
    processor = CompletedCandleFeatureProcessor(
        scheduler,
        feature_store,
        lambda _: wrong_batch,
    )
    candle = make_candle()

    with pytest.raises(Layer1FeatureProcessingError, match="symbol must match"):
        processor.process(candle, now_utc=candle.close_time_utc)

    assert feature_store.get_history(
        symbol="EURUSD",
        timeframe=Layer1Timeframe.MICRO,
        source="dukascopy",
    ) == []


def test_market_candle_adapter_runs_from_post_commit_ingestion_callback(stores):
    _, feature_store, scheduler = stores
    batch = make_batch()
    processor = CompletedCandleFeatureProcessor(
        scheduler,
        feature_store,
        lambda _: batch,
    )
    event = CandleEvent(
        symbol="EURUSD",
        timeframe="1h",
        open_time_utc=START + timedelta(hours=11),
        close_time_utc=START + timedelta(hours=12),
        open=Decimal(110),
        high=Decimal(112),
        low=Decimal(109),
        close=Decimal(111),
        is_closed=True,
        source="dukascopy",
    )

    result = processor.handle_market_candle(event)

    assert result.job.status is CandleJobStatus.PROCESSED
    assert result.persistence.status == "stored"
    assert feature_store.get_history(
        symbol="EURUSD",
        timeframe=Layer1Timeframe.MICRO,
        source="dukascopy",
    ) == [batch]



def test_feature_batch_history_limit_returns_latest_window_in_chronological_order(stores):
    _, feature_store, _ = stores
    batches = [
        make_batch(start=START + timedelta(days=day))
        for day in range(3)
    ]
    for batch in batches:
        feature_store.persist(batch)

    history = feature_store.get_history(
        symbol="EURUSD",
        timeframe=Layer1Timeframe.MICRO,
        source="dukascopy",
        limit=2,
    )

    assert history == batches[1:]



def test_completed_candle_processor_rejects_mismatched_source(stores):
    _, feature_store, scheduler = stores
    wrong_batch = make_batch(source="oanda")
    processor = CompletedCandleFeatureProcessor(
        scheduler,
        feature_store,
        lambda _: wrong_batch,
    )
    candle = make_candle()

    with pytest.raises(Layer1FeatureProcessingError, match="source must match"):
        processor.process(candle, now_utc=candle.close_time_utc)
