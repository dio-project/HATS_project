from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import FeatureEligibility, Layer1Timeframe, MissingReason
from hats_api.layer1.environmental_stability_features import SpreadObservation
from hats_api.layer1.feature_catalog import FEATURE_SPECS
from hats_api.layer1.feature_pipeline import (
    Layer1FeatureBatch,
    Layer1FeatureConfig,
    Layer1FeaturePipelineError,
    calculate_layer1_feature_batch,
)
from hats_api.layer1.market_primitives import MidpointOHLC
from hats_api.layer1.swing_detection import PriceObservation

START = datetime(2026, 1, 1, tzinfo=UTC)
PRICES = ["100", "103", "99", "105", "101", "107", "102", "109", "104", "111", "106", "112"]


def make_inputs(prices=PRICES):
    observations = []
    bars = []
    spreads = []
    previous_close = Decimal(prices[0])
    for index, price_text in enumerate(prices):
        close = Decimal(price_text)
        open_time = START + timedelta(hours=index)
        close_time = open_time + timedelta(hours=1)
        observations.append(
            PriceObservation(
                timestamp_utc=close_time,
                close=close,
                available_at_utc=close_time,
            )
        )
        high = max(previous_close, close) * Decimal("1.001")
        low = min(previous_close, close) * Decimal("0.999")
        bars.append(
            MidpointOHLC(
                open_time_utc=open_time,
                close_time_utc=close_time,
                open=previous_close,
                high=high,
                low=low,
                close=close,
                observation_count=2,
            )
        )
        spreads.append(
            SpreadObservation(
                timestamp_utc=close_time,
                median_spread=Decimal("0.0001") if index < len(prices) - 2 else Decimal("0.0002"),
                available_at_utc=close_time,
                quote_count=10,
            )
        )
        previous_close = close
    return tuple(observations), tuple(bars), tuple(spreads)


def small_config():
    return Layer1FeatureConfig(
        direction_lookback_bars=2,
        trend_lookback_bars=2,
        retracement_lookback_episodes=1,
        swing_reversal_threshold=Decimal("0.02"),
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
        stability_shock_multiplier=Decimal(1),
    )


def calculate(
    observations=None,
    bars=None,
    spreads=None,
    *,
    symbol="EURUSD",
    source="test-source",
    evaluated_at_utc=START + timedelta(hours=20),
):
    default_observations, default_bars, default_spreads = make_inputs()
    return calculate_layer1_feature_batch(
        symbol=symbol,
        source=source,
        timeframe=Layer1Timeframe.MICRO,
        evaluated_at_utc=evaluated_at_utc,
        price_observations=default_observations if observations is None else observations,
        midpoint_bars=default_bars if bars is None else bars,
        spread_observations=default_spreads if spreads is None else spreads,
        config=small_config(),
    )


def test_orchestrator_returns_all_39_features_in_catalog_order():
    observations, bars, spreads = make_inputs()
    result = calculate(observations, bars, spreads)

    assert isinstance(result, Layer1FeatureBatch)
    assert result.symbol == "EURUSD"
    assert result.source == "test-source"
    assert result.timeframe is Layer1Timeframe.MICRO
    assert len(result.feature_values) == 39
    assert tuple(item.feature_id for item in result.feature_values) == tuple(
        spec.feature_id for spec in FEATURE_SPECS
    )
    assert result.reference_time_utc == observations[-1].timestamp_utc
    assert result.available_at_utc == observations[-1].available_at_utc
    assert result.input_bar_count == len(bars)
    assert result.input_spread_count == len(spreads)
    assert result.swing_count > 0


def test_orchestrator_preserves_partial_feature_availability():
    observations, _, spreads = make_inputs()
    result = calculate(observations, (), spreads)
    values = {item.feature_id: item for item in result.feature_values}

    assert values["L1.DIR.NET_DISPLACEMENT"].value is not None
    assert values["L1.VOL.REALIZED"].value is None
    assert values["L1.VOL.REALIZED"].missing_reason is MissingReason.INSUFFICIENT_HISTORY


def test_empty_input_produces_a_complete_unavailable_feature_batch():
    result = calculate((), (), ())
    assert len(result.feature_values) == 39
    assert result.reference_time_utc is None
    assert result.available_at_utc is None
    assert all(item.value is None for item in result.feature_values)
    assert all(item.eligibility is FeatureEligibility.INSUFFICIENT_DATA for item in result.feature_values)


def test_future_available_price_observation_is_rejected():
    observations, bars, spreads = make_inputs()
    future = PriceObservation(
        timestamp_utc=observations[-1].timestamp_utc,
        close=observations[-1].close,
        available_at_utc=START + timedelta(days=2),
    )
    with pytest.raises(Layer1FeaturePipelineError, match="not available at evaluation time"):
        calculate((*observations[:-1], future), bars, spreads)


def test_midpoint_bar_and_price_observation_must_match():
    observations, bars, spreads = make_inputs()
    invalid_bar = MidpointOHLC(
        open_time_utc=bars[-1].open_time_utc,
        close_time_utc=bars[-1].close_time_utc,
        open=bars[-1].open,
        high=Decimal(114),
        low=bars[-1].low,
        close=Decimal(113),
        observation_count=bars[-1].observation_count,
    )
    with pytest.raises(Layer1FeaturePipelineError, match="must match"):
        calculate(observations, (*bars[:-1], invalid_bar), spreads)


def test_partial_midpoint_bar_history_is_rejected():
    observations, bars, spreads = make_inputs()
    with pytest.raises(Layer1FeaturePipelineError, match="align one-to-one"):
        calculate(observations, bars[:-1], spreads)


def test_midpoint_bar_after_evaluation_time_is_rejected():
    observations, bars, spreads = make_inputs()
    with pytest.raises(Layer1FeaturePipelineError, match="not available at evaluation time"):
        calculate(
            observations,
            bars,
            spreads,
            evaluated_at_utc=START + timedelta(hours=5),
        )


def test_spread_summaries_must_align_with_price_observations():
    observations, bars, spreads = make_inputs()
    invalid = (spreads[0], *spreads[2:], spreads[1])
    with pytest.raises(ValueError, match="timestamps must strictly increase"):
        calculate(observations, bars, invalid)


def test_invalid_batch_metadata_is_rejected():
    result = calculate()
    with pytest.raises(Layer1FeaturePipelineError, match="timeframe"):
        Layer1FeatureBatch(
            symbol="EURUSD",
            source=result.source,
            timeframe="micro",
            evaluated_at_utc=result.evaluated_at_utc,
            reference_time_utc=result.reference_time_utc,
            available_at_utc=result.available_at_utc,
            feature_values=result.feature_values,
            feature_config_digest=result.feature_config_digest,
            swing_count=result.swing_count,
            input_bar_count=result.input_bar_count,
            input_spread_count=result.input_spread_count,
        )


def test_feature_batch_rejects_mutable_or_incomplete_feature_payloads():
    result = calculate()
    with pytest.raises(Layer1FeaturePipelineError, match="canonical order"):
        Layer1FeatureBatch(
            symbol=result.symbol,
            source=result.source,
            timeframe=result.timeframe,
            evaluated_at_utc=result.evaluated_at_utc,
            reference_time_utc=result.reference_time_utc,
            available_at_utc=result.available_at_utc,
            feature_values=result.feature_values[:-1],
            feature_config_digest=result.feature_config_digest,
            swing_count=result.swing_count,
            input_bar_count=result.input_bar_count,
            input_spread_count=result.input_spread_count,
        )



def test_spread_availability_is_included_in_feature_batch_availability():
    observations, bars, spreads = make_inputs()
    delayed_spreads = (
        *spreads[:-1],
        SpreadObservation(
            timestamp_utc=spreads[-1].timestamp_utc,
            median_spread=spreads[-1].median_spread,
            available_at_utc=spreads[-1].available_at_utc + timedelta(minutes=2),
            quote_count=spreads[-1].quote_count,
        ),
    )
    delayed_observations = (
        *observations[:-1],
        PriceObservation(
            timestamp_utc=observations[-1].timestamp_utc,
            close=observations[-1].close,
            available_at_utc=delayed_spreads[-1].available_at_utc,
        ),
    )
    result = calculate(
        delayed_observations,
        bars,
        delayed_spreads,
        evaluated_at_utc=START + timedelta(hours=20),
    )
    assert result.available_at_utc == delayed_spreads[-1].available_at_utc


def test_spread_timestamp_must_match_its_price_observation():
    observations, bars, spreads = make_inputs()
    shifted = SpreadObservation(
        timestamp_utc=spreads[-1].timestamp_utc + timedelta(seconds=1),
        median_spread=spreads[-1].median_spread,
        available_at_utc=spreads[-1].available_at_utc + timedelta(seconds=1),
        quote_count=spreads[-1].quote_count,
    )
    with pytest.raises(Layer1FeaturePipelineError, match="align with price observation"):
        calculate(observations, bars, (*spreads[:-1], shifted))


def test_feature_batch_requires_a_normalized_instrument_symbol():
    result = calculate()
    with pytest.raises(Layer1FeaturePipelineError, match="instrument identifier"):
        Layer1FeatureBatch(
            symbol="",
            source=result.source,
            timeframe=result.timeframe,
            evaluated_at_utc=result.evaluated_at_utc,
            reference_time_utc=result.reference_time_utc,
            available_at_utc=result.available_at_utc,
            feature_values=result.feature_values,
            feature_config_digest=result.feature_config_digest,
            swing_count=result.swing_count,
            input_bar_count=result.input_bar_count,
            input_spread_count=result.input_spread_count,
        )



def test_price_observation_cannot_predate_spread_summary_availability():
    observations, bars, spreads = make_inputs()
    delayed_spreads = (
        *spreads[:-1],
        SpreadObservation(
            timestamp_utc=spreads[-1].timestamp_utc,
            median_spread=spreads[-1].median_spread,
            available_at_utc=spreads[-1].available_at_utc + timedelta(minutes=2),
            quote_count=spreads[-1].quote_count,
        ),
    )
    with pytest.raises(
        Layer1FeaturePipelineError,
        match="price observation cannot be available before its spread summary",
    ):
        calculate(observations, bars, delayed_spreads)



def test_feature_config_rejects_invalid_lookbacks_and_thresholds():
    with pytest.raises(Layer1FeaturePipelineError, match="direction_lookback_bars"):
        Layer1FeatureConfig(direction_lookback_bars=0)
    with pytest.raises(Layer1FeaturePipelineError, match="retracement_lookback_episodes"):
        Layer1FeatureConfig(retracement_lookback_episodes=0)
    with pytest.raises(Layer1FeaturePipelineError, match="stability_volatility_window"):
        Layer1FeatureConfig(stability_volatility_window=0)
    with pytest.raises(Layer1FeaturePipelineError, match="swing_reversal_threshold"):
        Layer1FeatureConfig(swing_reversal_threshold=Decimal(0))
    with pytest.raises(Layer1FeaturePipelineError, match="structure_boundary_tolerance"):
        Layer1FeatureConfig(structure_boundary_tolerance=Decimal("-0.01"))
    with pytest.raises(Layer1FeaturePipelineError, match="structure_boundary_tolerance"):
        Layer1FeatureConfig(structure_boundary_tolerance=Decimal(1))
    with pytest.raises(Layer1FeaturePipelineError, match="must not exceed"):
        Layer1FeatureConfig(
            volatility_short_lookback=4,
            volatility_long_lookback=3,
        )
