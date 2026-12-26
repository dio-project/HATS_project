from decimal import Decimal

import pytest

from hats_api.layer1.contracts import FeatureEligibility, MissingReason
from hats_api.layer1.direction_features import (
    DIRECTION_FEATURE_DEFINITIONS,
    DirectionFeatureError,
    calculate_direction_features,
)


def _values(closes: list[str]) -> dict[str, Decimal | None]:
    return {item.feature_id: item.value for item in calculate_direction_features(closes)}


def test_direction_feature_family_has_six_stable_identifiers():
    assert [item.feature_id for item in DIRECTION_FEATURE_DEFINITIONS] == [
        "L1.DIR.NET_DISPLACEMENT", "L1.DIR.NORMALIZED_DISPLACEMENT",
        "L1.DIR.PATH_EFFICIENCY", "L1.DIR.CONSISTENCY",
        "L1.DIR.PERSISTENCE", "L1.DIR.REVERSAL_FREQUENCY",
    ]


def test_insufficient_history_does_not_shorten_lookback():
    result = calculate_direction_features(["1.1000"] * 20)
    assert len(result) == 6
    assert all(item.value is None for item in result)
    assert all(item.eligibility is FeatureEligibility.INSUFFICIENT_DATA for item in result)
    assert all(item.missing_reason is MissingReason.INSUFFICIENT_HISTORY for item in result)


def test_flat_window_produces_six_finite_zero_features():
    assert set(_values(["1.1000"] * 21).values()) == {Decimal(0)}


def test_monotonic_rising_window_has_positive_direction_and_full_efficiency():
    closes = [str(Decimal("1.1000") + Decimal(index) / Decimal("10000")) for index in range(21)]
    values = _values(closes)
    assert values["L1.DIR.NET_DISPLACEMENT"] > 0
    assert values["L1.DIR.NORMALIZED_DISPLACEMENT"] > 0
    assert values["L1.DIR.PATH_EFFICIENCY"] == Decimal(1)
    assert values["L1.DIR.CONSISTENCY"] == Decimal(1)
    assert values["L1.DIR.PERSISTENCE"] == Decimal(1)
    assert values["L1.DIR.REVERSAL_FREQUENCY"] == Decimal(0)


def test_monotonic_falling_window_has_negative_displacement():
    closes = [str(Decimal("1.1200") - Decimal(index) / Decimal("10000")) for index in range(21)]
    values = _values(closes)
    assert values["L1.DIR.NET_DISPLACEMENT"] < 0
    assert values["L1.DIR.NORMALIZED_DISPLACEMENT"] < 0
    assert values["L1.DIR.PATH_EFFICIENCY"] == Decimal(1)
    assert values["L1.DIR.CONSISTENCY"] == Decimal(1)


def test_alternating_returns_produce_high_reversal_frequency():
    closes = ["1.1000"]
    for index in range(20):
        previous = Decimal(closes[-1])
        next_price = previous + Decimal("0.0010") if index % 2 == 0 else previous - Decimal("0.0010")
        closes.append(str(next_price))
    values = _values(closes)
    assert values["L1.DIR.PATH_EFFICIENCY"] < Decimal("0.1")
    assert values["L1.DIR.REVERSAL_FREQUENCY"] > Decimal("0.8")


@pytest.mark.parametrize("invalid", ["0", "-1", "NaN", "Infinity"])
def test_invalid_close_prices_are_rejected(invalid: str):
    with pytest.raises(DirectionFeatureError):
        calculate_direction_features(["1.1000"] * 20 + [invalid])


def test_float_inputs_are_rejected():
    with pytest.raises(DirectionFeatureError, match="Decimal, string, or integer"):
        calculate_direction_features([1.1] * 21)


@pytest.mark.parametrize("lookback", [0, 1, -1, True])
def test_lookback_must_be_integer_at_least_two(lookback: int):
    with pytest.raises(DirectionFeatureError, match="integer of at least 2"):
        calculate_direction_features(["1.1000"] * 21, lookback_bars=lookback)


def test_custom_lookback_uses_exact_trailing_window():
    closes = ["1.1000", "1.1010", "1.1020", "1.1030", "1.1040"]
    result = calculate_direction_features(closes, lookback_bars=3)
    assert all(item.value is not None for item in result)
    expected = (Decimal("1.1040") / Decimal("1.1010")).ln()
    assert abs(result[0].value - expected) < Decimal("1e-26")
