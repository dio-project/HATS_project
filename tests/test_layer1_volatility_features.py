from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import MissingReason
from hats_api.layer1.market_primitives import MidpointOHLC, calculate_log_returns
from hats_api.layer1.volatility_features import (
    VOLATILITY_FEATURE_DEFINITIONS,
    VolatilityFeatureError,
    calculate_volatility_features,
)

START = datetime(2026, 1, 1, tzinfo=UTC)


def bars_from_closes(closes: list[str]) -> tuple[MidpointOHLC, ...]:
    result = []
    for index, close in enumerate(closes):
        value = Decimal(close)
        result.append(
            MidpointOHLC(
                START + timedelta(minutes=index),
                START + timedelta(minutes=index + 1),
                value,
                value * Decimal("1.001"),
                value * Decimal("0.999"),
                value,
                1,
            )
        )
    return tuple(result)


def feature_map(result):
    return {item.feature_id: item for item in result}


def test_volatility_feature_ids_are_stable():
    assert [item.feature_id for item in VOLATILITY_FEATURE_DEFINITIONS] == [
        "L1.VOL.REALIZED",
        "L1.VOL.RANGE_BASED",
        "L1.VOL.TRUE_RANGE",
        "L1.VOL.RELATIVE",
        "L1.VOL.PERCENTILE",
        "L1.VOL.RATIO",
        "L1.VOL.CHANGE",
        "L1.VOL.ACCELERATION",
    ]


def test_flat_market_has_zero_realized_and_range_volatility():
    result = feature_map(
        calculate_volatility_features(
            bars_from_closes(["1.1"] * 8),
            short_lookback=2,
            long_lookback=3,
            reference_lookback=2,
        )
    )
    assert result["L1.VOL.REALIZED"].value == 0
    assert result["L1.VOL.RANGE_BASED"].value is not None
    assert result["L1.VOL.RANGE_BASED"].value > 0
    assert result["L1.VOL.TRUE_RANGE"].value is not None
    assert result["L1.VOL.RELATIVE"].missing_reason is MissingReason.NOT_COMPUTED
    assert result["L1.VOL.RATIO"].missing_reason is MissingReason.NOT_COMPUTED
    assert result["L1.VOL.PERCENTILE"].value == Decimal("0.5")
    assert result["L1.VOL.CHANGE"].value == 0
    assert result["L1.VOL.ACCELERATION"].value == 0


def test_realized_volatility_is_root_sum_of_squared_log_returns():
    closes = ["1.1000", "1.1010", "1.0990", "1.1020"]
    result = feature_map(
        calculate_volatility_features(
            bars_from_closes(closes),
            short_lookback=2,
            long_lookback=3,
            reference_lookback=1,
        )
    )
    returns = [
        (Decimal(closes[index + 1]) / Decimal(closes[index])).ln()
        for index in range(3)
    ]
    expected = sum((value * value for value in returns), Decimal(0)).sqrt()
    assert result["L1.VOL.REALIZED"].value == expected


def test_parkinson_estimator_uses_midpoint_high_low_ranges():
    bars = bars_from_closes(["1.1000", "1.1010", "1.0990", "1.1020"])
    result = feature_map(
        calculate_volatility_features(
            bars, short_lookback=2, long_lookback=3, reference_lookback=1
        )
    )
    selected = bars[-3:]
    log_two = Decimal(2).ln()
    expected = (
        sum(((bar.high / bar.low).ln() ** 2 for bar in selected), Decimal(0))
        / (Decimal(4) * Decimal(3) * log_two)
    ).sqrt()
    assert result["L1.VOL.RANGE_BASED"].value == expected


def test_true_range_includes_previous_close_gap():
    bars = bars_from_closes(["1.1000", "1.1000", "1.1100"])
    result = feature_map(
        calculate_volatility_features(
            bars, short_lookback=2, long_lookback=2, reference_lookback=1
        )
    )
    selected = bars[-2:]
    previous_close = bars[-3].close
    ranges = []
    for bar in selected:
        ranges.append(
            max(
                (bar.high / bar.low).ln(),
                abs((bar.high / previous_close).ln()),
                abs((bar.low / previous_close).ln()),
            )
        )
        previous_close = bar.close
    expected = sum(ranges, Decimal(0)) / Decimal(2)
    assert result["L1.VOL.TRUE_RANGE"].value == expected


def test_volatility_change_and_acceleration_use_consecutive_windows():
    bars = bars_from_closes(
        ["1.1000", "1.1010", "1.0990", "1.1020", "1.0980", "1.1040"]
    )
    result = feature_map(
        calculate_volatility_features(
            bars, short_lookback=2, long_lookback=3, reference_lookback=1
        )
    )
    returns = calculate_log_returns(bar.close for bar in bars)

    def realized(window):
        return sum((value * value for value in window), Decimal(0)).sqrt()

    current = realized(returns[-3:])
    previous = realized(returns[-4:-1])
    previous_two = realized(returns[-5:-2])
    current_change = (current / previous).ln()
    previous_change = (previous / previous_two).ln()
    assert result["L1.VOL.CHANGE"].value == current_change
    assert result["L1.VOL.ACCELERATION"].value == current_change - previous_change


def test_historical_reference_uses_only_windows_ending_before_current_window():
    bars = bars_from_closes(
        ["1.1000", "1.1010", "1.1000", "1.1020", "1.1000", "1.1050", "1.1000"]
    )
    result = feature_map(
        calculate_volatility_features(
            bars, short_lookback=2, long_lookback=2, reference_lookback=3
        )
    )
    returns = calculate_log_returns(bar.close for bar in bars)
    current_start = len(returns) - 2
    historical_start = current_start - 2 - 3 + 1
    prior_volatilities = [
        sum(
            (value * value for value in returns[start : start + 2]),
            Decimal(0),
        ).sqrt()
        for start in range(historical_start, current_start - 2 + 1)
    ]
    historical_median = sorted(prior_volatilities)[1]
    current_volatility = sum(
        (value * value for value in returns[-2:]), Decimal(0)
    ).sqrt()
    assert result["L1.VOL.RELATIVE"].value == current_volatility / historical_median
    assert result["L1.VOL.PERCENTILE"].value is not None
    assert Decimal(0) <= result["L1.VOL.PERCENTILE"].value <= Decimal(1)


def test_insufficient_reference_history_is_not_shortened():
    result = feature_map(
        calculate_volatility_features(
            bars_from_closes(["1.1", "1.101", "1.102", "1.103"]),
            short_lookback=2,
            long_lookback=2,
            reference_lookback=3,
        )
    )
    assert result["L1.VOL.RELATIVE"].missing_reason is MissingReason.INSUFFICIENT_HISTORY
    assert result["L1.VOL.PERCENTILE"].missing_reason is MissingReason.INSUFFICIENT_HISTORY


def test_volatility_ratio_uses_same_estimator_for_both_windows():
    result = feature_map(
        calculate_volatility_features(
            bars_from_closes(["1", "1.01", "1.00", "1.03", "1.01", "1.04"]),
            short_lookback=2,
            long_lookback=4,
            reference_lookback=1,
        )
    )
    assert result["L1.VOL.RATIO"].value is not None
    assert result["L1.VOL.RATIO"].value >= 0


@pytest.mark.parametrize(
    ("short", "long", "reference"),
    [(1, 3, 2), (4, 3, 2), (2, 1, 2), (2, 3, 0), (True, 3, 2)],
)
def test_invalid_lookbacks_are_rejected(short, long, reference):
    with pytest.raises(VolatilityFeatureError):
        calculate_volatility_features(
            bars_from_closes(["1.1"] * 8),
            short_lookback=short,
            long_lookback=long,
            reference_lookback=reference,
        )


def test_overlapping_or_out_of_order_bars_are_rejected():
    bars = list(bars_from_closes(["1.1", "1.101", "1.102"]))
    bars[2] = MidpointOHLC(
        bars[1].open_time_utc,
        bars[2].close_time_utc,
        bars[2].open,
        bars[2].high,
        bars[2].low,
        bars[2].close,
        1,
    )
    with pytest.raises(VolatilityFeatureError, match="non-overlapping"):
        calculate_volatility_features(
            bars, short_lookback=2, long_lookback=2, reference_lookback=1
        )
