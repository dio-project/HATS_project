"""Exact-window Decimal statistics for causal Layer 1 feature calculations."""
from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal, DecimalException, localcontext
from itertools import pairwise


class RollingPrimitiveError(ValueError):
    """Raised when rolling-statistic inputs violate the calculation contract."""


def _finite_decimal(value: Decimal | str | int) -> Decimal:
    if isinstance(value, (bool, float)):
        raise RollingPrimitiveError("values must be Decimal, string, or integer")
    try:
        result = value if isinstance(value, Decimal) else Decimal(value)
    except (DecimalException, TypeError, ValueError) as exc:
        raise RollingPrimitiveError("value is not a valid decimal") from exc
    if not result.is_finite():
        raise RollingPrimitiveError("values must be finite")
    return result


def _window_size(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RollingPrimitiveError("window_size must be a positive integer")
    return value


def rolling_windows(
    values: Iterable[Decimal | str | int],
    *,
    window_size: int,
) -> tuple[tuple[Decimal, ...], ...]:
    """Return all complete trailing windows, oldest first, without padding."""
    size = _window_size(window_size)
    observations = tuple(_finite_decimal(value) for value in values)
    if len(observations) < size:
        raise RollingPrimitiveError(
            f"insufficient history: need {size} observations, got {len(observations)}"
        )
    return tuple(
        observations[index : index + size]
        for index in range(len(observations) - size + 1)
    )


def median(values: Iterable[Decimal | str | int]) -> Decimal:
    """Return the exact-order-statistic median; average the middle pair if even."""
    observations = tuple(sorted(_finite_decimal(value) for value in values))
    if not observations:
        raise RollingPrimitiveError("median requires at least one observation")
    middle = len(observations) // 2
    if len(observations) % 2:
        return observations[middle]
    with localcontext() as context:
        context.prec = 28
        return (observations[middle - 1] + observations[middle]) / Decimal(2)


def median_absolute_deviation(
    values: Iterable[Decimal | str | int],
) -> Decimal:
    """Return the unscaled median absolute deviation about the sample median."""
    observations = tuple(_finite_decimal(value) for value in values)
    if not observations:
        raise RollingPrimitiveError("median absolute deviation requires observations")
    center = median(observations)
    return median(abs(value - center) for value in observations)


def population_stddev(values: Iterable[Decimal | str | int]) -> Decimal:
    """Return population standard deviation (ddof=0) at Decimal precision 28."""
    observations = tuple(_finite_decimal(value) for value in values)
    if not observations:
        raise RollingPrimitiveError("standard deviation requires observations")
    try:
        with localcontext() as context:
            context.prec = 28
            center = sum(observations, Decimal(0)) / Decimal(len(observations))
            variance = sum(
                ((value - center) ** 2 for value in observations), Decimal(0)
            ) / Decimal(len(observations))
            return variance.sqrt()
    except DecimalException as exc:
        raise RollingPrimitiveError("standard deviation calculation failed") from exc


def rolling_median(
    values: Iterable[Decimal | str | int],
    *,
    window_size: int,
) -> tuple[Decimal, ...]:
    """Calculate the median for every complete trailing window."""
    return tuple(median(window) for window in rolling_windows(values, window_size=window_size))


def rolling_mad(
    values: Iterable[Decimal | str | int],
    *,
    window_size: int,
) -> tuple[Decimal, ...]:
    """Calculate unscaled median absolute deviation for complete trailing windows."""
    return tuple(
        median_absolute_deviation(window)
        for window in rolling_windows(values, window_size=window_size)
    )


def rolling_stddev(
    values: Iterable[Decimal | str | int],
    *,
    window_size: int,
) -> tuple[Decimal, ...]:
    """Calculate population standard deviation for complete trailing windows."""
    return tuple(
        population_stddev(window)
        for window in rolling_windows(values, window_size=window_size)
    )
