from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import MissingReason
from hats_api.layer1.market_structure_features import (
    MARKET_STRUCTURE_FEATURE_DEFINITIONS,
    MarketStructureFeatureError,
    calculate_market_structure_features,
)
from hats_api.layer1.swing_detection import PriceObservation, detect_confirmed_swings

START = datetime(2026, 1, 1, tzinfo=UTC)
PRICES = ["100", "103", "99", "105", "101", "107", "102", "109", "104", "111", "106", "112"]


def observations(prices: list[str]) -> tuple[PriceObservation, ...]:
    return tuple(
        PriceObservation(
            timestamp_utc=START + timedelta(hours=index),
            close=Decimal(price),
            available_at_utc=START + timedelta(hours=index),
        )
        for index, price in enumerate(prices)
    )


def calculate(prices: list[str] = PRICES, **kwargs):
    source = observations(prices)
    swings = detect_confirmed_swings(source, reversal_threshold="0.02")
    return calculate_market_structure_features(swings, source, **kwargs)


def feature_map(values):
    return {value.feature_id: value for value in values}


def test_market_structure_feature_inventory_is_eleven_stable_ids():
    assert [item.feature_id for item in MARKET_STRUCTURE_FEATURE_DEFINITIONS] == [
        "L1.STRUCT.LEG.MAGNITUDE",
        "L1.STRUCT.LEG.DURATION",
        "L1.STRUCT.LEG.EFFICIENCY",
        "L1.STRUCT.HIGHER_HIGH_FREQUENCY",
        "L1.STRUCT.LOWER_LOW_FREQUENCY",
        "L1.STRUCT.RANGE.WIDTH",
        "L1.STRUCT.RANGE.POSITION",
        "L1.STRUCT.RANGE.BOUNDARY_PROXIMITY",
        "L1.STRUCT.RANGE.BOUNDARY_INTERACTION",
        "L1.STRUCT.BREAKOUT.MAGNITUDE",
        "L1.STRUCT.BREAKOUT.PERSISTENCE",
    ]


def test_calculates_leg_trend_range_and_breakout_features_causally():
    result = feature_map(calculate())

    assert len(result) == 11
    assert tuple(result) == tuple(item.feature_id for item in MARKET_STRUCTURE_FEATURE_DEFINITIONS)
    assert result["L1.STRUCT.LEG.MAGNITUDE"].value is not None
    assert result["L1.STRUCT.LEG.DURATION"].value == Decimal(3600)
    efficiency = result["L1.STRUCT.LEG.EFFICIENCY"].value
    assert efficiency is not None and Decimal(0) <= efficiency <= Decimal(1)
    assert result["L1.STRUCT.HIGHER_HIGH_FREQUENCY"].value == Decimal(1)
    assert result["L1.STRUCT.LOWER_LOW_FREQUENCY"].value == Decimal(0)
    assert result["L1.STRUCT.RANGE.WIDTH"].value is not None
    assert result["L1.STRUCT.RANGE.POSITION"].value > Decimal(1)
    assert result["L1.STRUCT.RANGE.BOUNDARY_PROXIMITY"].value is not None
    assert result["L1.STRUCT.RANGE.BOUNDARY_INTERACTION"].value is not None
    assert result["L1.STRUCT.BREAKOUT.MAGNITUDE"].value > 0
    assert result["L1.STRUCT.BREAKOUT.PERSISTENCE"].value == Decimal(1) / Decimal(6)


def test_incomplete_swing_window_marks_range_and_breakout_features_missing():
    result = feature_map(calculate(PRICES[:7], swing_lookback=8))
    for feature_id in (
        "L1.STRUCT.RANGE.WIDTH",
        "L1.STRUCT.RANGE.POSITION",
        "L1.STRUCT.RANGE.BOUNDARY_PROXIMITY",
        "L1.STRUCT.RANGE.BOUNDARY_INTERACTION",
        "L1.STRUCT.BREAKOUT.MAGNITUDE",
        "L1.STRUCT.BREAKOUT.PERSISTENCE",
    ):
        assert result[feature_id].value is None
        assert result[feature_id].missing_reason is MissingReason.INSUFFICIENT_HISTORY


def test_frequency_features_require_complete_pivot_comparison_windows():
    result = feature_map(calculate(PRICES[:6], swing_lookback=8))
    assert result["L1.STRUCT.HIGHER_HIGH_FREQUENCY"].value is None
    assert result["L1.STRUCT.LOWER_LOW_FREQUENCY"].value is None


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"swing_lookback": 3}, "at least four"),
        ({"swing_lookback": True}, "at least four"),
        ({"breakout_lookback_bars": 0}, "positive integer"),
        ({"breakout_lookback_bars": False}, "positive integer"),
        ({"boundary_tolerance": 1}, r"\[0, 1\)"),
        ({"boundary_tolerance": -1}, r"\[0, 1\)"),
        ({"boundary_tolerance": 0.1}, "not float"),
    ],
)
def test_invalid_configuration_is_rejected(kwargs, message):
    with pytest.raises(MarketStructureFeatureError, match=message):
        calculate(**kwargs)


def test_swings_must_match_the_exact_source_observation_sequence():
    source = observations(PRICES)
    swings = detect_confirmed_swings(source, reversal_threshold="0.02")
    with pytest.raises(MarketStructureFeatureError, match="does not match"):
        calculate_market_structure_features(swings, source[1:])


def test_observations_must_be_strictly_ordered():
    source = observations(PRICES)
    invalid = (source[1], source[0], *source[2:])
    swings = detect_confirmed_swings(source, reversal_threshold="0.02")
    with pytest.raises(MarketStructureFeatureError, match="strictly increase"):
        calculate_market_structure_features(swings, invalid)


def test_no_swings_returns_explicit_missing_features():
    source = observations(["100", "100.1", "100.2"])
    result = calculate_market_structure_features((), source)
    assert len(result) == 11
    assert all(item.value is None for item in result)



def test_breakout_history_requires_the_complete_observation_window():
    result = feature_map(calculate(breakout_lookback_bars=20))
    assert result["L1.STRUCT.RANGE.BOUNDARY_INTERACTION"].value is None
    assert result["L1.STRUCT.RANGE.BOUNDARY_INTERACTION"].missing_reason is MissingReason.INSUFFICIENT_HISTORY
    assert result["L1.STRUCT.BREAKOUT.MAGNITUDE"].value is not None
    assert result["L1.STRUCT.BREAKOUT.PERSISTENCE"].value is None
    assert result["L1.STRUCT.BREAKOUT.PERSISTENCE"].missing_reason is MissingReason.INSUFFICIENT_HISTORY
