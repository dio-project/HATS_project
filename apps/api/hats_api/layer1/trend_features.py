"""Deterministic Layer 1 Trend Strength base-feature calculations.

Structural retracement/recovery features are intentionally implemented later,
after the causal swing detector exists.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext

from hats_api.layer1.contracts import FeatureEligibility, FeatureValue, MissingReason
from hats_api.layer1.direction_features import (
    DEFAULT_DIRECTION_LOOKBACK_BARS,
    calculate_direction_features,
)
from hats_api.layer1.market_primitives import calculate_log_returns

TREND_FEATURE_VERSION = "1.0.0"
DEFAULT_TREND_LOOKBACK_BARS = DEFAULT_DIRECTION_LOOKBACK_BARS


class TrendFeatureError(ValueError):
    """Raised when Trend Strength feature inputs violate the calculation contract."""


@dataclass(frozen=True, slots=True)
class TrendFeatureDefinition:
    feature_id: str
    version: str
    lookback_bars: int
    unit: str
    description: str


TREND_BASE_FEATURE_DEFINITIONS: tuple[TrendFeatureDefinition, ...] = (
    TrendFeatureDefinition(
        "L1.TREND.DIRECTIONAL_MAGNITUDE",
        TREND_FEATURE_VERSION,
        DEFAULT_TREND_LOOKBACK_BARS,
        "absolute_log_return",
        "Absolute net log-price displacement over the configured lookback.",
    ),
    TrendFeatureDefinition(
        "L1.TREND.MOVEMENT_CONSISTENCY",
        TREND_FEATURE_VERSION,
        DEFAULT_TREND_LOOKBACK_BARS,
        "ratio",
        "Share of absolute log-return magnitude aligned with net displacement.",
    ),
    TrendFeatureDefinition(
        "L1.TREND.PERSISTENCE",
        TREND_FEATURE_VERSION,
        DEFAULT_TREND_LOOKBACK_BARS,
        "ratio",
        "Longest uninterrupted same-sign return run divided by all returns.",
    ),
)


def _missing(definition: TrendFeatureDefinition) -> FeatureValue:
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=None,
        eligibility=FeatureEligibility.INSUFFICIENT_DATA,
        missing_reason=MissingReason.INSUFFICIENT_HISTORY,
    )


def _present(definition: TrendFeatureDefinition, value: Decimal) -> FeatureValue:
    if not value.is_finite():
        raise TrendFeatureError(f"{definition.feature_id} produced a non-finite value")
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=value,
        eligibility=FeatureEligibility.ELIGIBLE,
    )


def calculate_trend_base_features(
    closes: Sequence[Decimal | str | int],
    *,
    lookback_bars: int = DEFAULT_TREND_LOOKBACK_BARS,
) -> tuple[FeatureValue, ...]:
    """Calculate displacement magnitude, weighted consistency, and persistence.

    The calculation requires exactly N returns (N+1 closes). Older observations
    are ignored. Insufficient history is explicit and is never shortened.
    """
    if (
        isinstance(lookback_bars, bool)
        or not isinstance(lookback_bars, int)
        or lookback_bars < 2
    ):
        raise TrendFeatureError("lookback_bars must be an integer of at least 2")
    if len(closes) < lookback_bars + 1:
        return tuple(_missing(item) for item in TREND_BASE_FEATURE_DEFINITIONS)

    try:
        returns = calculate_log_returns(closes[-(lookback_bars + 1):])
        direction_values = calculate_direction_features(
            closes[-(lookback_bars + 1):], lookback_bars=lookback_bars
        )
        net = direction_values[0].value
        persistence = direction_values[4].value
        if net is None or persistence is None:
            raise TrendFeatureError("Direction dependency unexpectedly unavailable")

        with localcontext() as context:
            context.prec = 28
            total_magnitude = sum((abs(value) for value in returns), Decimal(0))
            aligned_magnitude = sum(
                (
                    abs(value)
                    for value in returns
                    if (net > 0 and value > 0) or (net < 0 and value < 0)
                ),
                Decimal(0),
            )
            consistency = (
                aligned_magnitude / total_magnitude
                if total_magnitude
                else Decimal(0)
            )
            return (
                _present(TREND_BASE_FEATURE_DEFINITIONS[0], abs(net)),
                _present(TREND_BASE_FEATURE_DEFINITIONS[1], consistency),
                _present(TREND_BASE_FEATURE_DEFINITIONS[2], persistence),
            )
    except (ArithmeticError, DecimalException, ValueError) as exc:
        if isinstance(exc, TrendFeatureError):
            raise
        raise TrendFeatureError("Trend Strength feature calculation failed") from exc
