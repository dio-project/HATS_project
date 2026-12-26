from decimal import Decimal

import pytest

from hats_api.layer1.rolling_primitives import (
    RollingPrimitiveError,
    median,
    median_absolute_deviation,
    population_stddev,
    rolling_mad,
    rolling_median,
    rolling_stddev,
    rolling_windows,
)


def test_rolling_windows_are_complete_and_oldest_first():
    assert rolling_windows(["1", "2", "3", "4"], window_size=3) == (
        (Decimal("1"), Decimal("2"), Decimal("3")),
        (Decimal("2"), Decimal("3"), Decimal("4")),
    )


def test_rolling_windows_reject_insufficient_history_without_shortening():
    with pytest.raises(RollingPrimitiveError, match="insufficient history"):
        rolling_windows(["1", "2"], window_size=3)


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_window_size_must_be_positive_integer(size):
    with pytest.raises(RollingPrimitiveError, match="positive integer"):
        rolling_windows(["1"], window_size=size)


def test_median_handles_odd_and_even_cardinality():
    assert median(["3", "1", "2"]) == Decimal("2")
    assert median(["4", "1", "3", "2"]) == Decimal("2.5")


def test_median_absolute_deviation_is_unscaled():
    assert median_absolute_deviation(["1", "2", "3", "100"]) == Decimal("1")


def test_population_standard_deviation_uses_ddof_zero():
    assert population_stddev(["2", "2", "2"]) == Decimal(0)
    assert population_stddev(["1", "2", "3"]) == (Decimal(2) / Decimal(3)).sqrt()


def test_rolling_statistics_have_one_output_per_complete_window():
    values = ["1", "2", "3", "4"]
    assert rolling_median(values, window_size=3) == (Decimal("2"), Decimal("3"))
    assert rolling_mad(values, window_size=3) == (Decimal("1"), Decimal("1"))
    assert len(rolling_stddev(values, window_size=3)) == 2


@pytest.mark.parametrize("values", [["1", "NaN"], ["1", "Infinity"], ["1", 1.5]])
def test_non_finite_and_float_inputs_are_rejected(values):
    with pytest.raises(RollingPrimitiveError):
        rolling_windows(values, window_size=1)


def test_empty_statistics_are_rejected():
    for operation in (median, median_absolute_deviation, population_stddev):
        with pytest.raises(RollingPrimitiveError):
            operation([])
