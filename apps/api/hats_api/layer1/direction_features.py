"""Deterministic Layer 1 Direction feature calculations.

This module is intentionally pure: it has no persistence, model inference,
broker, execution, or risk-policy dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
from typing import Sequence

from hats_api.layer1.contracts import FeatureEligibility, FeatureValue, MissingReason

DIRECTION_FEATURE_VERSION = "1.0.0"
DEFAULT_DIRECTION_LOOKBACK_BARS = 20


class DirectionFeatureError(ValueError):
    """Raised when Direction feature inputs violate the calculation contract."""


@dataclass(frozen=True, slots=True)
class DirectionFeatureDefinition:
    feature_id: str
    version: str
    lookback_bars: int
    unit: str
    description: str


def _definition(feature_id: str, unit: str, description: str) -> DirectionFeatureDefinition:
    return DirectionFeatureDefinition(
        feature_id=feature_id,
        version=DIRECTION_FEATURE_VERSION,
        lookback_bars=DEFAULT_DIRECTION_LOOKBACK_BARS,
        unit=unit,
        description=description,
    )


DIRECTION_FEATURE_DEFINITIONS: tuple[DirectionFeatureDefinition, ...] = (
    _definition("L1.DIR.NET_DISPLACEMENT", "log_return",
                "Signed log-price displacement over the configured lookback."),
    _definition("L1.DIR.NORMALIZED_DISPLACEMENT", "dimensionless",
                "Net log displacement divided by root sum of squared log returns."),
    _definition("L1.DIR.PATH_EFFICIENCY", "ratio",
                "Absolute net log displacement divided by total absolute path length."),
    _definition("L1.DIR.CONSISTENCY", "ratio",
                "Fraction of non-zero returns aligned with the net displacement direction."),
    _definition("L1.DIR.PERSISTENCE", "ratio",
                "Longest uninterrupted same-sign return run divided by all returns."),
    _definition("L1.DIR.REVERSAL_FREQUENCY", "ratio",
                "Sign changes among non-zero returns divided by adjacent non-zero pairs."),
)


def _as_positive_decimal(value: Decimal | str | int) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise DirectionFeatureError("Close prices must be Decimal, string, or integer values")
    try:
        result = value if isinstance(value, Decimal) else Decimal(value)
    except (DecimalException, TypeError, ValueError) as exc:
        raise DirectionFeatureError("Close price is not a valid decimal") from exc
    if not result.is_finite() or result <= 0:
        raise DirectionFeatureError("Close prices must be finite and strictly positive")
    return result


def _missing_feature(definition: DirectionFeatureDefinition) -> FeatureValue:
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=None,
        eligibility=FeatureEligibility.INSUFFICIENT_DATA,
        missing_reason=MissingReason.INSUFFICIENT_HISTORY,
    )


def _present_feature(definition: DirectionFeatureDefinition, value: Decimal) -> FeatureValue:
    if not value.is_finite():
        raise DirectionFeatureError(
            f"Feature {definition.feature_id} produced a non-finite value"
        )
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=value,
        eligibility=FeatureEligibility.ELIGIBLE,
    )


def calculate_direction_features(
    closes: Sequence[Decimal | str | int],
    *,
    lookback_bars: int = DEFAULT_DIRECTION_LOOKBACK_BARS,
) -> tuple[FeatureValue, ...]:
    """Calculate six Direction features over an exact trailing bar window.

    A lookback of N returns requires N+1 closes. Extra older closes are ignored.
    Incomplete history marks all outputs insufficient; it is never shortened.
    Zero returns are excluded from consistency and reversal denominators and
    break persistence runs. A flat window yields six zero-valued features.
    """
    if isinstance(lookback_bars, bool) or not isinstance(lookback_bars, int) or lookback_bars < 2:
        raise DirectionFeatureError("lookback_bars must be an integer of at least 2")
    if len(closes) < lookback_bars + 1:
        return tuple(_missing_feature(item) for item in DIRECTION_FEATURE_DEFINITIONS)

    prices = tuple(
        _as_positive_decimal(value) for value in closes[-(lookback_bars + 1):]
    )
    try:
        with localcontext() as context:
            context.prec = 28
            returns = tuple(
                (current / previous).ln()
                for previous, current in zip(prices[:-1], prices[1:], strict=True)
            )
            net = sum(returns, Decimal(0))
            path = sum((abs(value) for value in returns), Decimal(0))
            root_squared_path = sum(
                (value * value for value in returns), Decimal(0)
            ).sqrt()
            normalized = net / root_squared_path if root_squared_path else Decimal(0)
            efficiency = abs(net) / path if path else Decimal(0)

            signs = tuple(1 if value > 0 else -1 for value in returns if value != 0)
            if net > 0:
                consistency = (
                    Decimal(sum(sign > 0 for sign in signs)) / Decimal(len(signs))
                    if signs else Decimal(0)
                )
            elif net < 0:
                consistency = (
                    Decimal(sum(sign < 0 for sign in signs)) / Decimal(len(signs))
                    if signs else Decimal(0)
                )
            else:
                consistency = Decimal(0)

            longest_run = current_run = 0
            previous_sign = 0
            for value in returns:
                sign = 1 if value > 0 else -1 if value < 0 else 0
                if sign == 0:
                    current_run = 0
                elif sign == previous_sign:
                    current_run += 1
                else:
                    current_run = 1
                longest_run = max(longest_run, current_run)
                previous_sign = sign
            persistence = Decimal(longest_run) / Decimal(len(returns))

            reversal_count = sum(
                previous != current
                for previous, current in zip(signs, signs[1:])
            )
            reversal_pairs = max(len(signs) - 1, 0)
            reversal_frequency = (
                Decimal(reversal_count) / Decimal(reversal_pairs)
                if reversal_pairs else Decimal(0)
            )

            values = (net, normalized, efficiency, consistency, persistence, reversal_frequency)
            return tuple(
                _present_feature(definition, value)
                for definition, value in zip(DIRECTION_FEATURE_DEFINITIONS, values, strict=True)
            )
    except DecimalException as exc:
        raise DirectionFeatureError(
            "Decimal arithmetic failed during Direction feature calculation"
        ) from exc
