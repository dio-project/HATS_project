"""Supervised polling worker for durable Layer 1 candle events."""
from __future__ import annotations

import json
import logging
import os
import signal
from collections.abc import Callable, Sequence
from threading import Event

from hats_api.layer1.contracts import Layer1Timeframe
from hats_api.layer1.feature_persistence import Layer1FeatureBatchStore
from hats_api.layer1.feature_pipeline import Layer1FeatureConfig
from hats_api.layer1.feature_processing import CompletedCandleFeatureProcessor
from hats_api.layer1.quote_batch_factory import QuoteBackedLayer1BatchFactory
from hats_api.layer1.scheduling import CompletedCandleScheduler
from hats_api.market_data import CandleEvent, MarketDataService, Timeframe
from hats_api.storage import ConfigStore

logger = logging.getLogger(__name__)


class Layer1OutboxWorker:
    """Drain only candle intervals explicitly mapped into Layer 1."""

    def __init__(
        self,
        market_data: MarketDataService,
        handler: Callable[[CandleEvent], object],
        *,
        source_timeframes: Sequence[Timeframe],
        batch_size: int = 100,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        if not isinstance(market_data, MarketDataService):
            raise TypeError("market_data must be a MarketDataService")
        if not callable(handler):
            raise TypeError("handler must be callable; use processor.handle_market_candle")
        timeframes = tuple(source_timeframes)
        if not timeframes or any(item not in Timeframe.__args__ for item in timeframes):
            raise ValueError("source_timeframes must contain supported intervals")
        if len(set(timeframes)) != len(timeframes):
            raise ValueError("source_timeframes must be unique")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 1000:
            raise ValueError("batch_size must be an integer between 1 and 1000")
        if (
            isinstance(poll_interval_seconds, bool)
            or not isinstance(poll_interval_seconds, (int, float))
            or not 0.1 <= poll_interval_seconds <= 60
        ):
            raise ValueError("poll_interval_seconds must be between 0.1 and 60")
        self.market_data = market_data
        self.handler = handler
        self.source_timeframes = timeframes
        self.batch_size = batch_size
        self.poll_interval_seconds = float(poll_interval_seconds)

    def run_once(self) -> int:
        """Dispatch one bounded batch; failed events remain pending with backoff."""
        return self.market_data.dispatch_completed_candles(
            self.handler,
            limit=self.batch_size,
            timeframes=self.source_timeframes,
        )

    def run_forever(self, stop_event: Event) -> None:
        """Poll until stopped; log failures and continue after retry backoff."""
        if not isinstance(stop_event, Event):
            raise TypeError("stop_event must be a threading.Event")
        while not stop_event.is_set():
            try:
                self.run_once()
            except Exception:
                logger.exception("Layer 1 outbox dispatch failed")
            stop_event.wait(self.poll_interval_seconds)



def _positive_int_setting(name: str, default: int, *, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if value < 1 or value > maximum or str(value) != raw.strip():
        raise RuntimeError(f"{name} must be between 1 and {maximum}")
    return value


def _timeframe_mapping_from_environment() -> dict[Layer1Timeframe, str]:
    raw = os.getenv("HATS_LAYER1_TIMEFRAME_MAPPING")
    if not raw:
        raise RuntimeError(
            "HATS_LAYER1_TIMEFRAME_MAPPING is required; configure explicit "
            "Macro/Intermediate/Micro source intervals as JSON"
        )
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("HATS_LAYER1_TIMEFRAME_MAPPING must be valid JSON") from exc
    if not isinstance(payload, dict) or not payload:
        raise RuntimeError("HATS_LAYER1_TIMEFRAME_MAPPING must be a non-empty JSON object")
    mapping: dict[Layer1Timeframe, str] = {}
    try:
        for key, value in payload.items():
            if not isinstance(value, str):
                raise ValueError("source timeframe values must be strings")
            mapping[Layer1Timeframe(key)] = value
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            "HATS_LAYER1_TIMEFRAME_MAPPING keys must be macro, intermediate, or micro"
        ) from exc
    return mapping


def main() -> None:
    """Run the Layer 1 outbox worker as a separately supervised process."""
    logging.basicConfig(
        level=os.getenv("HATS_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    mapping = _timeframe_mapping_from_environment()
    history_bars = _positive_int_setting(
        "HATS_LAYER1_HISTORY_BARS",
        250,
        maximum=5000,
    )
    max_quotes = _positive_int_setting(
        "HATS_LAYER1_MAX_QUOTES",
        100_000,
        maximum=500_000,
    )
    batch_size = _positive_int_setting(
        "HATS_LAYER1_WORKER_BATCH_SIZE",
        100,
        maximum=1000,
    )
    poll_interval = float(os.getenv("HATS_LAYER1_POLL_INTERVAL_SECONDS", "1.0"))
    if not 0.1 <= poll_interval <= 60:
        raise RuntimeError("HATS_LAYER1_POLL_INTERVAL_SECONDS must be between 0.1 and 60")

    store = ConfigStore()
    store.initialize()
    market_data = MarketDataService(store)
    feature_store = Layer1FeatureBatchStore(store)
    scheduler = CompletedCandleScheduler(store)
    batch_factory = QuoteBackedLayer1BatchFactory(
        market_data,
        timeframe_mapping=mapping,
        history_bars=history_bars,
        max_quotes=max_quotes,
        feature_config=Layer1FeatureConfig(),
    )
    processor = CompletedCandleFeatureProcessor(
        scheduler,
        feature_store,
        batch_factory,
    )
    worker = Layer1OutboxWorker(
        market_data,
        processor.handle_market_candle,
        source_timeframes=tuple(mapping.values()),
        batch_size=batch_size,
        poll_interval_seconds=poll_interval,
    )

    stop_event = Event()
    signal.signal(signal.SIGINT, lambda *_: stop_event.set())
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    logger.info(
        "Starting Layer 1 outbox worker for source intervals %s",
        ", ".join(worker.source_timeframes),
    )
    try:
        worker.run_forever(stop_event)
    finally:
        store.engine.dispose()


if __name__ == "__main__":
    main()
