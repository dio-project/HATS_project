"""Build all Layer 1 analytical timeframes from canonical completed 1H quote aggregates."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from statistics import median
from types import MappingProxyType

from hats_api.layer1.contracts import Layer1Timeframe
from hats_api.layer1.environmental_stability_features import SpreadObservation
from hats_api.layer1.feature_pipeline import (
    Layer1FeatureBatch,
    Layer1FeatureConfig,
    calculate_layer1_feature_batch,
)
from hats_api.layer1.hourly_aggregation import HourlyQuoteAggregate
from hats_api.layer1.market_primitives import MidpointOHLC
from hats_api.layer1.scheduling import CompletedCandle
from hats_api.layer1.swing_detection import PriceObservation
from hats_api.layer1.timeframe_alignment import ForexSessionCalendar


class HourlyFeatureFactoryError(ValueError):
    """Raised when hourly aggregates cannot form a complete higher timeframe."""


def aggregate_hourly_quotes_to_interval(
    hourly_aggregates: Sequence[HourlyQuoteAggregate],
    *,
    open_time_utc: datetime,
    close_time_utc: datetime,
    calendar: ForexSessionCalendar,
    symbol: str,
    source: str,
    minimum_feed_coverage: Decimal = Decimal("0.98"),
) -> tuple[MidpointOHLC, PriceObservation, SpreadObservation, datetime]:
    """Aggregate exactly 1, 4, or 24 complete hourly quote aggregates."""
    if open_time_utc.tzinfo is None or open_time_utc.utcoffset() is None or close_time_utc.tzinfo is None or close_time_utc.utcoffset() is None:
        raise HourlyFeatureFactoryError("timeframe interval boundaries must be timezone-aware")
    if not isinstance(calendar, ForexSessionCalendar):
        raise TypeError("calendar must be a ForexSessionCalendar")
    if any(not isinstance(item, HourlyQuoteAggregate) for item in hourly_aggregates):
        raise TypeError("hourly_aggregates must contain HourlyQuoteAggregate values")
    opened = open_time_utc.astimezone(UTC)
    closed = close_time_utc.astimezone(UTC)
    if not isinstance(minimum_feed_coverage, Decimal) or not minimum_feed_coverage.is_finite() or not Decimal(0) < minimum_feed_coverage <= Decimal(1):
        raise HourlyFeatureFactoryError("minimum_feed_coverage must be within (0, 1]")
    expected_hours = calendar.expected_intervals(opened, closed, timeframe="1h")
    if not expected_hours or expected_hours[0].open_time_utc != opened or expected_hours[-1].close_time_utc != closed:
        raise HourlyFeatureFactoryError("requested timeframe interval does not tile into canonical 1H bars")
    by_open: dict[datetime, HourlyQuoteAggregate] = {}
    requested_symbol = symbol.strip().upper()
    requested_source = source.strip()
    if not requested_symbol or not requested_source:
        raise HourlyFeatureFactoryError("symbol and source are required")
    for item in hourly_aggregates:
        if item.symbol != requested_symbol or item.source != requested_source:
            continue
        if item.open_time_utc < opened or item.close_time_utc > closed:
            continue
        if item.open_time_utc in by_open:
            raise HourlyFeatureFactoryError("duplicate hourly aggregate interval")
        if (
            item.midpoint_ohlc.open_time_utc != item.open_time_utc
            or item.midpoint_ohlc.close_time_utc != item.close_time_utc
            or not item.feed_coverage_ratio.is_finite()
            or not item.spread_median_time_weighted.is_finite()
            or item.quote_count < 1
        ):
            raise HourlyFeatureFactoryError("hourly aggregate metadata or values are inconsistent")
        by_open[item.open_time_utc] = item
    selected: list[HourlyQuoteAggregate] = []
    for interval in expected_hours:
        item = by_open.get(interval.open_time_utc)
        if item is None or item.close_time_utc != interval.close_time_utc:
            raise HourlyFeatureFactoryError("missing or misaligned hourly aggregate")
        if item.feed_coverage_ratio < minimum_feed_coverage:
            raise HourlyFeatureFactoryError("hourly aggregate is below the feed coverage policy")
        selected.append(item)
    if not selected:
        raise HourlyFeatureFactoryError("no hourly aggregates are available")
    bars = tuple(item.midpoint_ohlc for item in selected)
    bar = MidpointOHLC(
        open_time_utc=opened,
        close_time_utc=closed,
        open=bars[0].open,
        high=max(item.high for item in bars),
        low=min(item.low for item in bars),
        close=bars[-1].close,
        observation_count=sum(item.observation_count for item in bars),
    )
    available_at = max(closed, max(item.last_received_at_utc for item in selected))
    spread = median(tuple(item.spread_median_time_weighted for item in selected))
    quote_count = sum(item.quote_count for item in selected)
    price_observation = PriceObservation(
        timestamp_utc=closed,
        close=bar.close,
        available_at_utc=available_at,
    )
    spread_observation = SpreadObservation(
        timestamp_utc=closed,
        median_spread=spread,
        available_at_utc=available_at,
        quote_count=quote_count,
    )
    return bar, price_observation, spread_observation, available_at


class Layer1HourlyAggregateBatchFactory:
    """Generate Macro/Intermediate/Micro batches from one shared hourly aggregate history."""

    def __init__(
        self,
        *,
        timeframe_mapping: Mapping[Layer1Timeframe, str],
        history_bars: int = 250,
        feature_config: Layer1FeatureConfig | None = None,
        calendar: ForexSessionCalendar | None = None,
        minimum_feed_coverage: Decimal = Decimal("0.98"),
    ) -> None:
        if not isinstance(timeframe_mapping, Mapping) or not timeframe_mapping:
            raise ValueError("timeframe_mapping must be a non-empty mapping")
        normalized: dict[Layer1Timeframe, str] = {}
        for layer_timeframe, source_timeframe in timeframe_mapping.items():
            if not isinstance(layer_timeframe, Layer1Timeframe):
                raise TypeError("timeframe mapping keys must be Layer1Timeframe values")
            if source_timeframe not in {"1h", "4h", "1d"}:
                raise ValueError("Layer 1 source timeframes must be 1h, 4h, or 1d")
            normalized[layer_timeframe] = source_timeframe
        if len(set(normalized.values())) != len(normalized):
            raise ValueError("each source timeframe may map to only one Layer 1 timeframe")
        if isinstance(history_bars, bool) or not isinstance(history_bars, int) or history_bars < 2:
            raise ValueError("history_bars must be an integer >= 2")
        if feature_config is not None and not isinstance(feature_config, Layer1FeatureConfig):
            raise TypeError("feature_config must be a Layer1FeatureConfig")
        if calendar is not None and not isinstance(calendar, ForexSessionCalendar):
            raise TypeError("calendar must be a ForexSessionCalendar")
        if not isinstance(minimum_feed_coverage, Decimal) or not minimum_feed_coverage.is_finite() or not Decimal(0) < minimum_feed_coverage <= Decimal(1):
            raise ValueError("minimum_feed_coverage must be within (0, 1]")
        self.timeframe_mapping = MappingProxyType(normalized)
        self.layer_timeframe_by_source = MappingProxyType({value: key for key, value in normalized.items()})
        self.history_bars = history_bars
        self.feature_config = feature_config or Layer1FeatureConfig()
        self.calendar = calendar or ForexSessionCalendar()
        self.minimum_feed_coverage = minimum_feed_coverage

    def __call__(
        self,
        candle: CompletedCandle,
        hourly_aggregates: Sequence[HourlyQuoteAggregate],
        *,
        evaluated_at_utc: datetime,
    ) -> Layer1FeatureBatch:
        if not isinstance(candle, CompletedCandle) or not candle.is_closed:
            raise TypeError("candle must be an explicitly completed CompletedCandle")
        layer_timeframe = self.layer_timeframe_by_source.get(candle.timeframe)
        if layer_timeframe is None:
            raise ValueError("completed candle timeframe is not mapped to Layer 1")
        if evaluated_at_utc.tzinfo is None or evaluated_at_utc.utcoffset() is None:
            raise ValueError("evaluation time must be timezone-aware")
        evaluated = evaluated_at_utc.astimezone(UTC)
        if evaluated < candle.close_time_utc:
            raise ValueError("evaluation time cannot precede the completed candle close")
        intervals = self.calendar.history_intervals(
            end_time_utc=candle.close_time_utc,
            timeframe=candle.timeframe,
            count=self.history_bars,
        )
        if intervals[-1].open_time_utc != candle.open_time_utc or intervals[-1].close_time_utc != candle.close_time_utc:
            raise HourlyFeatureFactoryError("completed candle does not match canonical session alignment")
        midpoint_bars: list[MidpointOHLC] = []
        prices: list[PriceObservation] = []
        spreads: list[SpreadObservation] = []
        available_times: list[datetime] = []
        for interval in intervals:
            bar, price, spread, available = aggregate_hourly_quotes_to_interval(
                hourly_aggregates,
                open_time_utc=interval.open_time_utc,
                close_time_utc=interval.close_time_utc,
                calendar=self.calendar,
                symbol=candle.symbol,
                source=candle.source,
                minimum_feed_coverage=self.minimum_feed_coverage,
            )
            midpoint_bars.append(bar)
            prices.append(price)
            spreads.append(spread)
            available_times.append(available)
        available_at = max(available_times)
        if available_at > evaluated:
            raise HourlyFeatureFactoryError("hourly aggregate history contains data unavailable at evaluation time")
        return calculate_layer1_feature_batch(
            symbol=candle.symbol,
            source=candle.source,
            timeframe=layer_timeframe,
            evaluated_at_utc=evaluated,
            price_observations=prices,
            midpoint_bars=midpoint_bars,
            spread_observations=spreads,
            config=self.feature_config,
        )
