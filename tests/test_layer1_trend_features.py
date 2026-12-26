from decimal import Decimal

import pytest

from hats_api.layer1.contracts import FeatureEligibility, MissingReason
from hats_api.layer1.trend_features import (
    TREND_BASE_FEATURE_DEFINITIONS,
    TrendFeatureError,
    calculate_trend_base_features,
)


def values(closes: list[str], lookback: int = 20) -> dict[str, Decimal | None]:
    return {
        item.feature_id: item.value
        for item in calculate_trend_base_features(closes, lookback_bars=lookback)
    }


def test_trend_base_feature_ids_are_stable():
    assert [item.feature_id for item in TREND_BASE_FEATURE_DEFINITIONS] == [
        "L1.TREND.DIRECTIONAL_MAGNITUDE",
        "L1.TREND.MOVEMENT_CONSISTENCY",
        "L1.TREND.PERSISTENCE",
    ]


def test_insufficient_history_is_explicit():
    result = calculate_trend_base_features(["1.1"] * 20)
    assert len(result) == 3
    assert all(item.value is None for item in result)
    assert all(item.eligibility is FeatureEligibility.INSUFFICIENT_DATA for item in result)
    assert all(item.missing_reason is MissingReason.INSUFFICIENT_HISTORY for item in result)


def test_monotonic_rise_has_full_consistency_and_persistence():
    closes = [str(Decimal("1.1") + Decimal(index) / Decimal(10000)) for index in range(21)]
    result = values(closes)
    assert result["L1.TREND.DIRECTIONAL_MAGNITUDE"] > 0
    assert result["L1.TREND.MOVEMENT_CONSISTENCY"] == Decimal(1)
    assert result["L1.TREND.PERSISTENCE"] == Decimal(1)


def test_flat_series_has_zero_magnitude_and_consistency():
    result = values(["1.1"] * 21)
    assert result["L1.TREND.DIRECTIONAL_MAGNITUDE"] == 0
    assert result["L1.TREND.MOVEMENT_CONSISTENCY"] == 0
    assert result["L1.TREND.PERSISTENCE"] == 0


def test_consistency_is_magnitude_weighted_not_count_weighted():
    # One large positive move outweighs two small negative moves.
    closes = ["100", "99.9", "99.8", "101.8"]
    result = values(closes, lookback=3)
    assert result["L1.TREND.MOVEMENT_CONSISTENCY"] > Decimal("0.9")


@pytest.mark.parametrize("lookback", [0, 1, -1, True])
def test_invalid_lookback_is_rejected(lookback):
    with pytest.raises(TrendFeatureError, match="integer of at least 2"):
        calculate_trend_base_features(["1.1"] * 21, lookback_bars=lookback)


def test_invalid_prices_are_rejected():
    with pytest.raises(TrendFeatureError):
        calculate_trend_base_features(["1.1"] * 20 + ["0"])
