"""Connect completed-candle jobs to immutable Layer 1 feature persistence."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from hats_api.layer1.feature_persistence import (
    Layer1FeatureBatchStore,
    Layer1FeaturePersistenceResult,
)
from hats_api.layer1.feature_pipeline import Layer1FeatureBatch
from hats_api.layer1.scheduling import (
    CandleJobResult,
    CompletedCandle,
    CompletedCandleScheduler,
)
from hats_api.market_data import CandleEvent


class Layer1FeatureProcessingError(RuntimeError):
    """A completed candle could not produce a valid feature batch."""


@dataclass(frozen=True, slots=True)
class Layer1FeatureProcessingResult:
    job: CandleJobResult
    persistence: Layer1FeaturePersistenceResult | None


class CompletedCandleFeatureProcessor:
    """At-least-once candle processor with idempotent feature-batch persistence.

    The batch factory must be deterministic for a candle identity and feature
    configuration. It loads canonical persisted market data and invokes the
    pure feature pipeline. This adapter validates and persists its output.
    """

    def __init__(
        self,
        scheduler: CompletedCandleScheduler,
        feature_store: Layer1FeatureBatchStore,
        batch_factory: Callable[[CompletedCandle], Layer1FeatureBatch],
    ) -> None:
        if not isinstance(scheduler, CompletedCandleScheduler):
            raise TypeError("scheduler must be a CompletedCandleScheduler")
        if not isinstance(feature_store, Layer1FeatureBatchStore):
            raise TypeError("feature_store must be a Layer1FeatureBatchStore")
        if not callable(batch_factory):
            raise TypeError("batch_factory must be callable")
        self.scheduler = scheduler
        self.feature_store = feature_store
        self.batch_factory = batch_factory

    def handle_market_candle(self, event: CandleEvent) -> Layer1FeatureProcessingResult:
        """Adapter suitable for MarketDataService's post-commit candle callback."""
        if not isinstance(event, CandleEvent):
            raise TypeError("event must be a CandleEvent")
        if not event.is_closed:
            raise Layer1FeatureProcessingError(
                "only completed market candles may enter Layer 1 processing"
            )
        candle = CompletedCandle(
            symbol=event.symbol,
            timeframe=event.timeframe,
            source=event.source,
            open_time_utc=event.open_time_utc,
            close_time_utc=event.close_time_utc,
            is_closed=event.is_closed,
        )
        return self.process(candle, now_utc=datetime.now(UTC))

    def process(
        self,
        candle: CompletedCandle,
        *,
        now_utc: datetime | None = None,
    ) -> Layer1FeatureProcessingResult:
        persistence_result: Layer1FeaturePersistenceResult | None = None

        def calculate_and_persist(item: CompletedCandle) -> None:
            nonlocal persistence_result
            batch = self.batch_factory(item)
            if not isinstance(batch, Layer1FeatureBatch):
                raise Layer1FeatureProcessingError(
                    "batch_factory must return a Layer1FeatureBatch"
                )
            if batch.symbol != item.symbol:
                raise Layer1FeatureProcessingError(
                    "feature batch symbol must match the completed candle"
                )
            if batch.source != item.source:
                raise Layer1FeatureProcessingError(
                    "feature batch source must match the completed candle"
                )
            if batch.reference_time_utc != item.close_time_utc:
                raise Layer1FeatureProcessingError(
                    "feature batch reference time must match candle close time"
                )
            if batch.available_at_utc is None:
                raise Layer1FeatureProcessingError(
                    "feature batch must have an available input reference"
                )
            persistence_result = self.feature_store.persist(batch)

        job_result = self.scheduler.process(
            candle,
            calculate_and_persist,
            now_utc=now_utc,
        )
        return Layer1FeatureProcessingResult(
            job=job_result,
            persistence=persistence_result,
        )
