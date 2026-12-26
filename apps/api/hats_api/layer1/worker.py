"""Supervised polling worker for durable Layer 1 candle events."""
from __future__ import annotations

import logging
from collections.abc import Sequence
from threading import Event

from hats_api.layer1.feature_processing import CompletedCandleFeatureProcessor
from hats_api.market_data import MarketDataService, Timeframe

logger = logging.getLogger(__name__)


class Layer1OutboxWorker:
    """Drain only candle intervals explicitly mapped into Layer 1."""

    def __init__(
        self,
        market_data: MarketDataService,
        processor: CompletedCandleFeatureProcessor,
        *,
        source_timeframes: Sequence[Timeframe],
        batch_size: int = 100,
        poll_interval_seconds: float = 1.0,
    ) -> None:
        if not isinstance(market_data, MarketDataService):
            raise TypeError("market_data must be a MarketDataService")
        if not isinstance(processor, CompletedCandleFeatureProcessor):
            raise TypeError("processor must be a CompletedCandleFeatureProcessor")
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
        self.processor = processor
        self.source_timeframes = timeframes
        self.batch_size = batch_size
        self.poll_interval_seconds = float(poll_interval_seconds)

    def run_once(self) -> int:
        """Dispatch one bounded batch; failed events remain pending with backoff."""
        return self.market_data.dispatch_completed_candles(
            self.processor.handle_market_candle,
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
