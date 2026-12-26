"""Causal Environmental Stability features for price and quote conditions."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, DecimalException, localcontext
from itertools import pairwise

from hats_api.layer1.contracts import FeatureEligibility, FeatureValue, MissingReason
from hats_api.layer1.rolling_primitives import median, median_absolute_deviation
from hats_api.layer1.swing_detection import PriceObservation

ENVIRONMENTAL_STABILITY_FEATURE_VERSION = "1.0.0"
DEFAULT_STABILITY_LOOKBACK = 20
DEFAULT_STABILITY_REFERENCE_LOOKBACK = 100
DEFAULT_STABILITY_VOLATILITY_WINDOW = 5
DEFAULT_STABILITY_VOLATILITY_LOOKBACK = 10
DEFAULT_STABILITY_VOLATILITY_REFERENCE_LOOKBACK = 50
DEFAULT_STABILITY_SHOCK_MULTIPLIER = Decimal("3")


class EnvironmentalStabilityFeatureError(ValueError):
    """Raised when Environmental Stability inputs violate their data contract."""


@dataclass(frozen=True, slots=True)
class EnvironmentalStabilityFeatureDefinition:
    feature_id: str
    version: str
    unit: str
    description: str


ENVIRONMENTAL_STABILITY_FEATURE_DEFINITIONS: tuple[
    EnvironmentalStabilityFeatureDefinition, ...
] = (
    EnvironmentalStabilityFeatureDefinition(
        "L1.STABILITY.RETURN_DISPERSION",
        ENVIRONMENTAL_STABILITY_FEATURE_VERSION,
        "ratio",
        "Current return MAD divided by the median absolute return in the same window.",
    ),
    EnvironmentalStabilityFeatureDefinition(
        "L1.STABILITY.RETURN_SHOCK_FREQUENCY",
        ENVIRONMENTAL_STABILITY_FEATURE_VERSION,
        "ratio",
        "Fraction of current absolute returns above a strictly prior robust shock threshold.",
    ),
    EnvironmentalStabilityFeatureDefinition(
        "L1.STABILITY.VOLATILITY_DISPERSION",
        ENVIRONMENTAL_STABILITY_FEATURE_VERSION,
        "ratio",
        "MAD of current non-overlapping realized-volatility blocks divided by their median.",
    ),
    EnvironmentalStabilityFeatureDefinition(
        "L1.STABILITY.VOLATILITY_SHOCK_FREQUENCY",
        ENVIRONMENTAL_STABILITY_FEATURE_VERSION,
        "ratio",
        "Fraction of current realized-volatility blocks above a strictly prior robust shock threshold.",
    ),
    EnvironmentalStabilityFeatureDefinition(
        "L1.STABILITY.SPREAD_DISPERSION",
        ENVIRONMENTAL_STABILITY_FEATURE_VERSION,
        "ratio",
        "MAD of current per-bar median spreads divided by their median.",
    ),
    EnvironmentalStabilityFeatureDefinition(
        "L1.STABILITY.SPREAD_SHOCK_FREQUENCY",
        ENVIRONMENTAL_STABILITY_FEATURE_VERSION,
        "ratio",
        "Fraction of current per-bar median spreads above a strictly prior robust shock threshold.",
    ),
)


@dataclass(frozen=True, slots=True)
class SpreadObservation:
    """Median quoted spread for one completed bar, in instrument price units."""

    timestamp_utc: datetime
    median_spread: Decimal
    available_at_utc: datetime
    quote_count: int

    def __post_init__(self) -> None:
        timestamp = _utc(self.timestamp_utc, "spread timestamp")
        available = _utc(self.available_at_utc, "spread availability")
        spread = _non_negative_decimal(self.median_spread, "median_spread")
        if available < timestamp:
            raise EnvironmentalStabilityFeatureError(
                "spread summary cannot be available before its bar timestamp"
            )
        if (
            isinstance(self.quote_count, bool)
            or not isinstance(self.quote_count, int)
            or self.quote_count < 1
        ):
            raise EnvironmentalStabilityFeatureError("quote_count must be a positive integer")
        object.__setattr__(self, "timestamp_utc", timestamp)
        object.__setattr__(self, "available_at_utc", available)
        object.__setattr__(self, "median_spread", spread)


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise EnvironmentalStabilityFeatureError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _non_negative_decimal(value: Decimal | str | int, field: str) -> Decimal:
    if isinstance(value, (bool, float)):
        raise EnvironmentalStabilityFeatureError(f"{field} must be Decimal-compatible, not float")
    try:
        result = value if isinstance(value, Decimal) else Decimal(value)
    except (DecimalException, TypeError, ValueError) as exc:
        raise EnvironmentalStabilityFeatureError(f"{field} must be a valid decimal") from exc
    if not result.is_finite() or result < 0:
        raise EnvironmentalStabilityFeatureError(f"{field} must be finite and non-negative")
    return result


def _missing(
    index: int,
    reason: MissingReason = MissingReason.INSUFFICIENT_HISTORY,
) -> FeatureValue:
    definition = ENVIRONMENTAL_STABILITY_FEATURE_DEFINITIONS[index]
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=None,
        eligibility=FeatureEligibility.INSUFFICIENT_DATA,
        missing_reason=reason,
    )


def _present(index: int, value: Decimal) -> FeatureValue:
    definition = ENVIRONMENTAL_STABILITY_FEATURE_DEFINITIONS[index]
    if not value.is_finite():
        raise EnvironmentalStabilityFeatureError(
            f"{definition.feature_id} produced a non-finite value"
        )
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=value,
        eligibility=FeatureEligibility.ELIGIBLE,
    )


def _validate_lookback(value: int, name: str, minimum: int = 1) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise EnvironmentalStabilityFeatureError(
            f"{name} must be an integer of at least {minimum}"
        )


def _validate_price_observations(observations: Sequence[PriceObservation]) -> None:
    if any(not isinstance(item, PriceObservation) for item in observations):
        raise EnvironmentalStabilityFeatureError(
            "all price observations must be PriceObservation instances"
        )
    for previous, current in pairwise(observations):
        if current.timestamp_utc <= previous.timestamp_utc:
            raise EnvironmentalStabilityFeatureError(
                "price observation timestamps must strictly increase"
            )
        if current.available_at_utc < previous.available_at_utc:
            raise EnvironmentalStabilityFeatureError(
                "price observation availability must be non-decreasing"
            )


def _validate_spread_observations(
    spreads: Sequence[SpreadObservation],
    observations: Sequence[PriceObservation],
) -> None:
    if any(not isinstance(item, SpreadObservation) for item in spreads):
        raise EnvironmentalStabilityFeatureError(
            "all spread observations must be SpreadObservation instances"
        )
    for previous, current in pairwise(spreads):
        if current.timestamp_utc <= previous.timestamp_utc:
            raise EnvironmentalStabilityFeatureError(
                "spread observation timestamps must strictly increase"
            )
        if current.available_at_utc < previous.available_at_utc:
            raise EnvironmentalStabilityFeatureError(
                "spread observation availability must be non-decreasing"
            )
    if spreads and len(spreads) != len(observations):
        raise EnvironmentalStabilityFeatureError(
            "spread summaries must align one-to-one with price observations"
        )
    for spread, price in zip(spreads, observations, strict=False):
        if spread.timestamp_utc != price.timestamp_utc:
            raise EnvironmentalStabilityFeatureError(
                "spread summaries must align with price observation timestamps"
            )
        if spread.available_at_utc > price.available_at_utc:
            raise EnvironmentalStabilityFeatureError(
                "price observation cannot be available before its spread summary"
            )


def _realized_volatility(returns: Sequence[Decimal]) -> Decimal:
    return sum((value * value for value in returns), Decimal(0)).sqrt()


def _shock_threshold(reference: Sequence[Decimal], multiplier: Decimal) -> Decimal:
    return median(reference) + multiplier * median_absolute_deviation(reference)


def _dispersion_ratio(
    values: Sequence[Decimal],
    *,
    scale_values: Sequence[Decimal] | None = None,
) -> Decimal | None:
    scale = median(values if scale_values is None else scale_values)
    if scale <= 0:
        return None
    return median_absolute_deviation(values) / scale


def _volatility_blocks(
    returns: Sequence[Decimal],
    *,
    window_size: int,
    current_count: int,
    reference_count: int,
) -> tuple[tuple[Decimal, ...], tuple[Decimal, ...]] | None:
    total_blocks = current_count + reference_count
    required_returns = total_blocks * window_size
    if len(returns) < required_returns:
        return None
    selected = returns[-required_returns:]
    values = tuple(
        _realized_volatility(selected[start : start + window_size])
        for start in range(0, required_returns, window_size)
    )
    return values[:reference_count], values[reference_count:]


def calculate_environmental_stability_features(
    observations: Sequence[PriceObservation],
    spread_observations: Sequence[SpreadObservation] = (),
    *,
    lookback: int = DEFAULT_STABILITY_LOOKBACK,
    reference_lookback: int = DEFAULT_STABILITY_REFERENCE_LOOKBACK,
    volatility_window: int = DEFAULT_STABILITY_VOLATILITY_WINDOW,
    volatility_lookback: int = DEFAULT_STABILITY_VOLATILITY_LOOKBACK,
    volatility_reference_lookback: int = DEFAULT_STABILITY_VOLATILITY_REFERENCE_LOOKBACK,
    shock_multiplier: Decimal | str | int = DEFAULT_STABILITY_SHOCK_MULTIPLIER,
) -> tuple[FeatureValue, ...]:
    """Calculate six robust stability features with strictly prior shock baselines.

    Spread inputs are one median quoted spread per completed price bar. They
    must be timestamp-aligned with price observations; raw tick counts are not
    used as a time-weighted spread proxy. Volatility blocks are non-overlapping
    to prevent current/reference contamination. Defaults are provisional
    research settings, not validated class or trading thresholds.
    """
    _validate_lookback(lookback, "lookback", minimum=2)
    _validate_lookback(reference_lookback, "reference_lookback", minimum=2)
    _validate_lookback(volatility_window, "volatility_window", minimum=2)
    _validate_lookback(volatility_lookback, "volatility_lookback", minimum=2)
    _validate_lookback(
        volatility_reference_lookback, "volatility_reference_lookback", minimum=2
    )
    if isinstance(shock_multiplier, (bool, float)):
        raise EnvironmentalStabilityFeatureError(
            "shock_multiplier must be Decimal-compatible, not float"
        )
    try:
        multiplier = Decimal(shock_multiplier)
    except (DecimalException, TypeError, ValueError) as exc:
        raise EnvironmentalStabilityFeatureError(
            "shock_multiplier must be a valid decimal"
        ) from exc
    if not multiplier.is_finite() or multiplier <= 0:
        raise EnvironmentalStabilityFeatureError(
            "shock_multiplier must be finite and strictly positive"
        )

    _validate_price_observations(observations)
    _validate_spread_observations(spread_observations, observations)

    results: list[FeatureValue] = []
    try:
        with localcontext() as context:
            context.prec = 28
            returns = tuple(
                (current.close / previous.close).ln()
                for previous, current in pairwise(observations)
            )

            if len(returns) >= lookback:
                current_returns = returns[-lookback:]
                dispersion = _dispersion_ratio(
                    current_returns,
                    scale_values=tuple(abs(value) for value in current_returns),
                )
                if dispersion is None:
                    results.append(_missing(0, MissingReason.NOT_COMPUTED))
                else:
                    results.append(_present(0, dispersion))
            else:
                current_returns = ()
                results.append(_missing(0))

            if len(returns) >= lookback + reference_lookback:
                prior_absolute_returns = tuple(
                    abs(value)
                    for value in returns[-lookback - reference_lookback : -lookback]
                )
                current_absolute_returns = tuple(abs(value) for value in current_returns)
                threshold = _shock_threshold(prior_absolute_returns, multiplier)
                shock_count = sum(value > threshold for value in current_absolute_returns)
                results.append(_present(1, Decimal(shock_count) / Decimal(lookback)))
            else:
                results.append(_missing(1))

            volatility = _volatility_blocks(
                returns,
                window_size=volatility_window,
                current_count=volatility_lookback,
                reference_count=volatility_reference_lookback,
            )
            if volatility is None:
                results.extend((_missing(2), _missing(3)))
            else:
                prior_volatility, current_volatility = volatility
                dispersion = _dispersion_ratio(current_volatility)
                if dispersion is None:
                    results.append(_missing(2, MissingReason.NOT_COMPUTED))
                else:
                    results.append(_present(2, dispersion))
                threshold = _shock_threshold(prior_volatility, multiplier)
                shock_count = sum(value > threshold for value in current_volatility)
                results.append(
                    _present(
                        3,
                        Decimal(shock_count) / Decimal(volatility_lookback),
                    )
                )

            if not spread_observations:
                results.extend(
                    (
                        _missing(4, MissingReason.REFERENCE_UNAVAILABLE),
                        _missing(5, MissingReason.REFERENCE_UNAVAILABLE),
                    )
                )
            elif len(spread_observations) >= lookback + reference_lookback:
                spreads = tuple(item.median_spread for item in spread_observations)
                current_spreads = spreads[-lookback:]
                prior_spreads = spreads[-lookback - reference_lookback : -lookback]
                dispersion = _dispersion_ratio(current_spreads)
                if dispersion is None:
                    results.append(_missing(4, MissingReason.NOT_COMPUTED))
                else:
                    results.append(_present(4, dispersion))
                threshold = _shock_threshold(prior_spreads, multiplier)
                shock_count = sum(value > threshold for value in current_spreads)
                results.append(_present(5, Decimal(shock_count) / Decimal(lookback)))
            else:
                results.extend((_missing(4), _missing(5)))
    except DecimalException as exc:
        raise EnvironmentalStabilityFeatureError(
            "Environmental Stability calculation failed"
        ) from exc

    return tuple(results)
