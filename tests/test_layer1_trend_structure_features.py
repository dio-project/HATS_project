from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext

import pytest

from hats_api.layer1.contracts import FeatureEligibility, MissingReason
from hats_api.layer1.swing_detection import PriceObservation, detect_confirmed_swings
from hats_api.layer1.trend_structure_features import (
    TREND_STRUCTURE_FEATURE_DEFINITIONS,
    TrendStructureFeatureError,
    calculate_trend_structure_features,
)


START = datetime(2026, 1, 1, tzinfo=UTC)


def make_observations(prices: list[str]) -> tuple[PriceObservation, ...]:
    return tuple(
        PriceObservation(
            START + timedelta(minutes=index),
            Decimal(price),
            START + timedelta(minutes=index),
        )
        for index, price in enumerate(prices)
    )


def calculate(prices: list[str], lookback: int = 1):
    observations = make_observations(prices)
    swings = detect_confirmed_swings(observations, reversal_threshold="0.02")
    return calculate_trend_structure_features(
        swings, observations, lookback_episodes=lookback
    )


def as_map(result):
    return {item.feature_id: item for item in result}


def test_structural_feature_ids_are_stable():
    assert [item.feature_id for item in TREND_STRUCTURE_FEATURE_DEFINITIONS] == [
        "L1.TREND.RETRACEMENT_DEPTH",
        "L1.TREND.RETRACEMENT_FREQUENCY",
        "L1.TREND.RETRACEMENT_DURATION",
        "L1.TREND.RECOVERY_MAGNITUDE",
        "L1.TREND.RECOVERY_TIME",
    ]


def test_retracement_depth_is_not_clipped_and_recovery_time_is_explicit():
    result = as_map(calculate(["100", "103", "99", "104", "101", "102"]))
    depth = result["L1.TREND.RETRACEMENT_DEPTH"]
    assert depth.value is not None and depth.value > 1
    assert result["L1.TREND.RETRACEMENT_DURATION"].value == Decimal(60)
    recovery_time = result["L1.TREND.RECOVERY_TIME"]
    assert recovery_time.value is None
    assert recovery_time.missing_reason is MissingReason.NOT_COMPUTED


def test_completed_retracement_and_structural_recovery_are_measured():
    result = as_map(calculate(["100", "103", "99", "104", "101", "105"]))
    depth = result["L1.TREND.RETRACEMENT_DEPTH"]
    assert depth.value is not None and Decimal(0) < depth.value < Decimal(1)
    assert result["L1.TREND.RECOVERY_TIME"].value == Decimal(60)
    assert result["L1.TREND.RECOVERY_MAGNITUDE"].value is not None


def test_retracement_frequency_requires_full_episode_lookback():
    result = as_map(calculate(["100", "103", "99", "104", "101", "102"], lookback=3))
    frequency = result["L1.TREND.RETRACEMENT_FREQUENCY"]
    assert frequency.value is None
    assert frequency.missing_reason is MissingReason.INSUFFICIENT_HISTORY


def test_retracement_frequency_uses_depth_below_one():
    result = as_map(calculate(["100", "103", "99", "104", "101", "105"], lookback=3))
    assert result["L1.TREND.RETRACEMENT_FREQUENCY"].value == Decimal("0.3333333333333333333333333333")


@pytest.mark.parametrize("lookback", [0, -1, True, 1.5])
def test_structural_outputs_are_independent_of_caller_decimal_context():
    baseline = calculate(["100", "103", "99", "104", "101", "105"], lookback=3)
    with localcontext() as context:
        context.prec = 6
        constrained = calculate(
            ["100", "103", "99", "104", "101", "105"], lookback=3
        )
    assert constrained == baseline


def test_invalid_episode_lookback_is_rejected(lookback):
    observations = make_observations(["100", "103", "99", "104", "101", "105"])
    swings = detect_confirmed_swings(observations, reversal_threshold="0.02")
    with pytest.raises(TrendStructureFeatureError, match="positive integer"):
        calculate_trend_structure_features(
            swings, observations, lookback_episodes=lookback
        )


def test_swing_indices_must_match_the_observation_sequence():
    observations = make_observations(["100", "103", "99", "104", "101", "105"])
    swings = detect_confirmed_swings(observations, reversal_threshold="0.02")
    with pytest.raises(TrendStructureFeatureError, match="occurrence does not match"):
        calculate_trend_structure_features(swings, observations[1:])


def test_no_completed_episode_returns_explicit_missing_values():
    observations = make_observations(["100", "101", "102"])
    swings = detect_confirmed_swings(observations, reversal_threshold="0.02")
    result = calculate_trend_structure_features(swings, observations)
    assert all(item.value is None for item in result)
    assert all(item.eligibility is FeatureEligibility.INSUFFICIENT_DATA for item in result)
