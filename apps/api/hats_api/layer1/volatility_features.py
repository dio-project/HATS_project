"""Deterministic Layer 1 volatility feature calculations from midpoint OHLC."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
from itertools import pairwise

from hats_api.layer1.contracts import FeatureEligibility, FeatureValue, MissingReason
from hats_api.layer1.market_primitives import MidpointOHLC, calculate_log_returns
from hats_api.layer1.rolling_primitives import median

VOLATILITY_FEATURE_VERSION = "1.0.0"
DEFAULT_VOLATILITY_SHORT_LOOKBACK = 5
DEFAULT_VOLATILITY_LONG_LOOKBACK = 20
DEFAULT_VOLATILITY_REFERENCE_LOOKBACK = 100


class VolatilityFeatureError(ValueError):
    """Raised when Volatility feature inputs violate the calculation contract."""


@dataclass(frozen=True, slots=True)
class VolatilityFeatureDefinition:
    feature_id: str
    version: str
    unit: str
    description: str


VOLATILITY_FEATURE_DEFINITIONS: tuple[VolatilityFeatureDefinition, ...] = (
    VolatilityFeatureDefinition(
        "L1.VOL.REALIZED",
        VOLATILITY_FEATURE_VERSION,
        "log_return",
        "Square root of the sum of squared midpoint close log returns.",
    ),
    VolatilityFeatureDefinition(
        "L1.VOL.RANGE_BASED",
        VOLATILITY_FEATURE_VERSION,
        "log_return",
        "Parkinson range-based volatility estimator from midpoint high/low values.",
    ),
    VolatilityFeatureDefinition(
        "L1.VOL.TRUE_RANGE",
        VOLATILITY_FEATURE_VERSION,
        "log_return",
        "Mean logarithmic true range including gaps from the previous midpoint close.",
    ),
    VolatilityFeatureDefinition(
        "L1.VOL.RELATIVE",
        VOLATILITY_FEATURE_VERSION,
        "ratio",
        "Current realized volatility divided by the median of strictly prior realized volatility.",
    ),
    VolatilityFeatureDefinition(
        "L1.VOL.PERCENTILE",
        VOLATILITY_FEATURE_VERSION,
        "ratio",
        "Midrank empirical percentile of current realized volatility against strictly prior values.",
    ),
    VolatilityFeatureDefinition(
        "L1.VOL.RATIO",
        VOLATILITY_FEATURE_VERSION,
        "ratio",
        "Short-window realized volatility divided by long-window realized volatility.",
    ),
    VolatilityFeatureDefinition(
        "L1.VOL.CHANGE",
        VOLATILITY_FEATURE_VERSION,
        "log_return",
        "Logarithmic change in realized volatility relative to the preceding window.",
    ),
    VolatilityFeatureDefinition(
        "L1.VOL.ACCELERATION",
        VOLATILITY_FEATURE_VERSION,
        "log_return",
        "Difference between consecutive logarithmic realized-volatility changes.",
    ),
)


def _missing(
    index: int,
    reason: MissingReason = MissingReason.INSUFFICIENT_HISTORY,
) -> FeatureValue:
    definition = VOLATILITY_FEATURE_DEFINITIONS[index]
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=None,
        eligibility=FeatureEligibility.INSUFFICIENT_DATA,
        missing_reason=reason,
    )


def _present(index: int, value: Decimal) -> FeatureValue:
    definition = VOLATILITY_FEATURE_DEFINITIONS[index]
    if not value.is_finite():
        raise VolatilityFeatureError(f"{definition.feature_id} produced a non-finite value")
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=value,
        eligibility=FeatureEligibility.ELIGIBLE,
    )


def _validate_lookback(value: int, name: str, *, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise VolatilityFeatureError(f"{name} must be an integer of at least {minimum}")


def _validate_bars(bars: Sequence[MidpointOHLC]) -> None:
    if any(not isinstance(bar, MidpointOHLC) for bar in bars):
        raise VolatilityFeatureError("all observations must be MidpointOHLC instances")
    for previous, current in pairwise(bars):
        if current.open_time_utc < previous.close_time_utc:
            raise VolatilityFeatureError("midpoint bars must be ordered and non-overlapping")
        if current.close_time_utc <= previous.close_time_utc:
            raise VolatilityFeatureError("midpoint bar close times must increase")


def _realized_volatility(returns: Sequence[Decimal]) -> Decimal:
    return sum((value * value for value in returns), Decimal(0)).sqrt()


def _log_volatility_change(current: Decimal, previous: Decimal) -> Decimal | None:
    if current == 0 and previous == 0:
        return Decimal(0)
    if current <= 0 or previous <= 0:
        return None
    return (current / previous).ln()


def _parkinson_volatility(bars: Sequence[MidpointOHLC]) -> Decimal:
    log_two = Decimal(2).ln()
    squared_ranges = sum(
        ((bar.high / bar.low).ln() ** 2 for bar in bars), Decimal(0)
    )
    return (squared_ranges / (Decimal(4) * Decimal(len(bars)) * log_two)).sqrt()


def _mean_log_true_range(
    bars: Sequence[MidpointOHLC],
    previous_close: Decimal,
) -> Decimal:
    ranges: list[Decimal] = []
    prior_close = previous_close
    for bar in bars:
        high_low = (bar.high / bar.low).ln()
        high_gap = abs((bar.high / prior_close).ln())
        low_gap = abs((bar.low / prior_close).ln())
        ranges.append(max(high_low, high_gap, low_gap))
        prior_close = bar.close
    return sum(ranges, Decimal(0)) / Decimal(len(ranges))


def calculate_volatility_features(
    bars: Sequence[MidpointOHLC],
    *,
    short_lookback: int = DEFAULT_VOLATILITY_SHORT_LOOKBACK,
    long_lookback: int = DEFAULT_VOLATILITY_LONG_LOOKBACK,
    reference_lookback: int = DEFAULT_VOLATILITY_REFERENCE_LOOKBACK,
) -> tuple[FeatureValue, ...]:
    """Calculate eight volatility features with strict historical separation.

    Realized volatility is sqrt(sum(r²)); Parkinson uses midpoint high/low
    ranges; true range is a mean logarithmic range including previous-close
    gaps. Relative volatility and percentile use only rolling windows ending
    strictly before the current window. No annualization or clipping is applied.
    """
    _validate_lookback(short_lookback, "short_lookback", minimum=2)
    _validate_lookback(long_lookback, "long_lookback", minimum=2)
    _validate_lookback(reference_lookback, "reference_lookback")
    if short_lookback > long_lookback:
        raise VolatilityFeatureError("short_lookback must not exceed long_lookback")
    _validate_bars(bars)

    results: list[FeatureValue] = []
    closes = tuple(bar.close for bar in bars)
    try:
        with localcontext() as context:
            context.prec = 28
            returns = calculate_log_returns(closes) if len(closes) >= 2 else ()

            if len(returns) >= long_lookback:
                current_returns = returns[-long_lookback:]
                current_realized = _realized_volatility(current_returns)
                results.append(_present(0, current_realized))
            else:
                current_realized = None
                results.append(_missing(0))

            if len(bars) >= long_lookback:
                results.append(
                    _present(1, _parkinson_volatility(bars[-long_lookback:]))
                )
            else:
                results.append(_missing(1))

            if len(bars) >= long_lookback + 1:
                true_range = _mean_log_true_range(
                    bars[-long_lookback:],
                    bars[-long_lookback - 1].close,
                )
                results.append(_present(2, true_range))
            else:
                results.append(_missing(2))

            if (
                current_realized is not None
                and len(returns) >= (2 * long_lookback) + reference_lookback - 1
            ):
                current_start = len(returns) - long_lookback
                historical_start = (
                    current_start - long_lookback - reference_lookback + 1
                )
                prior_volatilities = tuple(
                    _realized_volatility(
                        returns[start : start + long_lookback]
                    )
                    for start in range(
                        historical_start,
                        current_start - long_lookback + 1,
                    )
                )
                historical_median = median(prior_volatilities)
                if historical_median > 0:
                    results.append(
                        _present(3, current_realized / historical_median)
                    )
                else:
                    results.append(_missing(3, MissingReason.NOT_COMPUTED))

                less = sum(value < current_realized for value in prior_volatilities)
                equal = sum(value == current_realized for value in prior_volatilities)
                percentile = (
                    Decimal(less) + Decimal(equal) / Decimal(2)
                ) / Decimal(reference_lookback)
                results.append(_present(4, percentile))
            else:
                results.extend((_missing(3), _missing(4)))

            if current_realized is not None:
                short_realized = _realized_volatility(returns[-short_lookback:])
                if current_realized > 0:
                    results.append(_present(5, short_realized / current_realized))
                else:
                    results.append(_missing(5, MissingReason.NOT_COMPUTED))
            else:
                results.append(_missing(5))

            if current_realized is not None and len(returns) >= long_lookback + 1:
                previous_realized = _realized_volatility(
                    returns[-long_lookback - 1 : -1]
                )
                current_change = _log_volatility_change(
                    current_realized, previous_realized
                )
                if current_change is None:
                    results.append(_missing(6, MissingReason.NOT_COMPUTED))
                else:
                    results.append(_present(6, current_change))
            else:
                previous_realized = None
                current_change = None
                results.append(_missing(6))

            if (
                current_realized is not None
                and previous_realized is not None
                and len(returns) >= long_lookback + 2
            ):
                previous_two_realized = _realized_volatility(
                    returns[-long_lookback - 2 : -2]
                )
                previous_change = _log_volatility_change(
                    previous_realized, previous_two_realized
                )
                if current_change is None or previous_change is None:
                    results.append(_missing(7, MissingReason.NOT_COMPUTED))
                else:
                    results.append(
                        _present(7, current_change - previous_change)
                    )
            else:
                results.append(_missing(7))
    except DecimalException as exc:
        raise VolatilityFeatureError("volatility calculation failed") from exc

    return tuple(results)
