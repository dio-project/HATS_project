"""Build causal Layer 1 feature batches from persisted quote history."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from types import MappingProxyType

from hats_api.layer1.contracts import Layer1Timeframe
from hats_api.layer1.feature_pipeline import (
    Layer1FeatureBatch,
    Layer1FeatureConfig,
    calculate_layer1_feature_batch,
)
from hats_api.layer1.quote_aggregation import (
    BarInterval,
    build_layer1_quote_inputs,
    quote_observations_from_records,
)
from hats_api.layer1.scheduling import CompletedCandle
from hats_api.layer1.timeframe_alignment import ForexSessionCalendar
from hats_api.market_data import MarketDataService

_DEFAULT_FEATURE_CONFIG = Layer1FeatureConfig()

_TIMEFRAME_SECONDS = {
    "5m": 5 * 60,
    "15m": 15 * 60,
    "30m": 30 * 60,
    "1h": 60 * 60,
    "4h": 4 * 60 * 60,
    "5h": 5 * 60 * 60,
    "12h": 12 * 60 * 60,
    "1d": 24 * 60 * 60,
}


class QuoteBackedLayer1BatchFactory:
    """Construct one analytical batch from persisted bid/ask quote observations.

    The analytical-to-source timeframe mapping is mandatory and explicit.
    Each invocation reads a bounded, complete history ending at the completed
    candle close. Missing quote intervals and truncated quote ranges fail closed.
    """

    def __init__(
        self,
        market_data: MarketDataService,
        *,
        timeframe_mapping: Mapping[Layer1Timeframe, str],
        history_bars: int = 250,
        max_quotes: int = 100_000,
        feature_config: Layer1FeatureConfig = _DEFAULT_FEATURE_CONFIG,
        clock: Callable[[], datetime] | None = None,
        session_calendar: ForexSessionCalendar | None = None,
    ) -> None:
        if not isinstance(market_data, MarketDataService):
            raise TypeError("market_data must be a MarketDataService")
        if not isinstance(timeframe_mapping, Mapping) or not timeframe_mapping:
            raise ValueError("timeframe_mapping must be a non-empty mapping")
        normalized: dict[Layer1Timeframe, str] = {}
        for layer_timeframe, source_timeframe in timeframe_mapping.items():
            if not isinstance(layer_timeframe, Layer1Timeframe):
                raise TypeError("timeframe mapping keys must be Layer1Timeframe values")
            if source_timeframe not in _TIMEFRAME_SECONDS:
                raise ValueError(f"unsupported source timeframe: {source_timeframe!r}")
            normalized[layer_timeframe] = source_timeframe
        if len(set(normalized.values())) != len(normalized):
            raise ValueError("each source timeframe may map to only one Layer 1 timeframe")
        if (
            isinstance(history_bars, bool)
            or not isinstance(history_bars, int)
            or not 1 <= history_bars <= 5000
        ):
            raise ValueError("history_bars must be an integer between 1 and 5000")
        if (
            isinstance(max_quotes, bool)
            or not isinstance(max_quotes, int)
            or not 1 <= max_quotes <= 500_000
        ):
            raise ValueError("max_quotes must be an integer between 1 and 500000")
        if not isinstance(feature_config, Layer1FeatureConfig):
            raise TypeError("feature_config must be a Layer1FeatureConfig")
        if clock is not None and not callable(clock):
            raise TypeError("clock must be callable")
        self.market_data = market_data
        self.timeframe_mapping = MappingProxyType(normalized)
        self._layer_timeframe_by_source = MappingProxyType(
            {source: layer for layer, source in normalized.items()}
        )
        self.history_bars = history_bars
        self.max_quotes = max_quotes
        self.feature_config = feature_config
        self.clock = clock or (lambda: datetime.now(UTC))
        if session_calendar is not None and not isinstance(session_calendar, ForexSessionCalendar):
            raise TypeError("session_calendar must be a ForexSessionCalendar")
        self.session_calendar = session_calendar or ForexSessionCalendar()

    def __call__(self, candle: CompletedCandle) -> Layer1FeatureBatch:
        if not isinstance(candle, CompletedCandle):
            raise TypeError("candle must be a CompletedCandle")
        if not candle.is_closed:
            raise ValueError("only completed candles can produce Layer 1 features")
        layer_timeframe = self._layer_timeframe_by_source.get(candle.timeframe)
        if layer_timeframe is None:
            raise ValueError(
                f"source timeframe {candle.timeframe!r} has no Layer 1 mapping"
            )

        duration_seconds = _TIMEFRAME_SECONDS[candle.timeframe]
        duration = timedelta(seconds=duration_seconds)
        expected_duration = candle.close_time_utc - candle.open_time_utc
        if expected_duration != duration:
            raise ValueError("completed candle interval does not match its timeframe")

        evaluation_cutoff = self.clock()
        if not isinstance(evaluation_cutoff, datetime) or evaluation_cutoff.tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime")
        evaluation_cutoff = evaluation_cutoff.astimezone(UTC)
        if evaluation_cutoff < candle.close_time_utc:
            raise ValueError("evaluation cutoff cannot precede the completed candle close")

        if candle.timeframe in {"1h", "4h", "1d"}:
            intervals = self.session_calendar.history_intervals(
                end_time_utc=candle.close_time_utc,
                timeframe=candle.timeframe,
                count=self.history_bars,
            )
            if (
                intervals[-1].open_time_utc != candle.open_time_utc
                or intervals[-1].close_time_utc != candle.close_time_utc
            ):
                raise ValueError("completed candle does not match the canonical New York-close calendar")
        else:
            range_start = candle.close_time_utc - duration * self.history_bars
            intervals = tuple(
                BarInterval(
                    open_time_utc=range_start + duration * index,
                    close_time_utc=range_start + duration * (index + 1),
                )
                for index in range(self.history_bars)
            )
        range_start = intervals[0].open_time_utc
        records = self.market_data.get_quotes(
            candle.symbol,
            candle.source,
            range_start,
            candle.close_time_utc,
            limit=self.max_quotes,
        )
        quote_observations = quote_observations_from_records(records)
        if not quote_observations:
            raise ValueError("quote history is empty")
        evaluated_at = max(
            candle.close_time_utc,
            max(item.available_at_utc for item in quote_observations),
        )
        if evaluated_at > evaluation_cutoff:
            raise ValueError("quote history contains data after the evaluation cutoff")
        quote_inputs = build_layer1_quote_inputs(
            quote_observations,
            intervals,
            evaluated_at_utc=evaluated_at,
        )
        return calculate_layer1_feature_batch(
            symbol=candle.symbol,
            source=candle.source,
            timeframe=layer_timeframe,
            evaluated_at_utc=evaluated_at,
            price_observations=quote_inputs.price_observations,
            midpoint_bars=quote_inputs.midpoint_bars,
            spread_observations=quote_inputs.spread_observations,
            config=self.feature_config,
        )
