"""Causal directional-change swing detection for Layer 1 structure features."""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, DecimalException, localcontext
from enum import StrEnum
from itertools import pairwise


class SwingDetectionError(ValueError):
    """Raised when swing detector inputs violate the causal data contract."""


class SwingType(StrEnum):
    HIGH = "high"
    LOW = "low"


def _positive_decimal(value: Decimal | str | int, field: str) -> Decimal:
    if isinstance(value, (bool, float)):
        raise SwingDetectionError(f"{field} must be Decimal, string, or integer")
    try:
        result = value if isinstance(value, Decimal) else Decimal(value)
    except (DecimalException, TypeError, ValueError) as exc:
        raise SwingDetectionError(f"{field} must be a valid decimal") from exc
    if not result.is_finite() or result <= 0:
        raise SwingDetectionError(f"{field} must be finite and strictly positive")
    return result


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise SwingDetectionError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class PriceObservation:
    timestamp_utc: datetime
    close: Decimal
    available_at_utc: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_utc", _utc(self.timestamp_utc, "timestamp"))
        object.__setattr__(self, "close", _positive_decimal(self.close, "close"))
        object.__setattr__(
            self, "available_at_utc", _utc(self.available_at_utc, "availability time")
        )
        if self.available_at_utc < self.timestamp_utc:
            raise SwingDetectionError("observation cannot be available before its timestamp")


@dataclass(frozen=True, slots=True)
class ConfirmedSwing:
    """A pivot with separate occurrence, confirmation, and availability times."""

    swing_type: SwingType
    price: Decimal
    occurrence_time_utc: datetime
    confirmed_at_utc: datetime
    available_at_utc: datetime
    occurrence_index: int
    confirmation_index: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "occurrence_time_utc", _utc(self.occurrence_time_utc, "occurrence time")
        )
        object.__setattr__(
            self, "confirmed_at_utc", _utc(self.confirmed_at_utc, "confirmation time")
        )
        object.__setattr__(
            self, "available_at_utc", _utc(self.available_at_utc, "availability time")
        )
        object.__setattr__(self, "price", _positive_decimal(self.price, "swing price"))
        if self.confirmed_at_utc < self.occurrence_time_utc:
            raise SwingDetectionError("swing cannot be confirmed before it occurs")
        if self.available_at_utc < self.confirmed_at_utc:
            raise SwingDetectionError("swing cannot be available before confirmation")
        if (
            isinstance(self.occurrence_index, bool)
            or not isinstance(self.occurrence_index, int)
            or self.occurrence_index < 0
        ):
            raise SwingDetectionError("occurrence_index must be a non-negative integer")
        if (
            isinstance(self.confirmation_index, bool)
            or not isinstance(self.confirmation_index, int)
            or self.confirmation_index <= self.occurrence_index
        ):
            raise SwingDetectionError("confirmation_index must follow occurrence_index")


def detect_confirmed_swings(
    observations: Iterable[PriceObservation],
    *,
    reversal_threshold: Decimal | str | int,
) -> tuple[ConfirmedSwing, ...]:
    """Detect alternating pivots using a fixed log-price reversal threshold.

    The initial running high and low establish direction. A pivot is emitted only
    after a subsequent close reverses by at least the threshold. The final
    unconfirmed extreme is never emitted. Threshold is a natural-log return,
    not a percentage expressed in basis points.
    """
    threshold = _positive_decimal(reversal_threshold, "reversal_threshold")
    ordered = tuple(observations)
    if any(not isinstance(item, PriceObservation) for item in ordered):
        raise SwingDetectionError("all observations must be PriceObservation instances")
    for previous, current in pairwise(ordered):
        if current.timestamp_utc <= previous.timestamp_utc:
            raise SwingDetectionError("observation timestamps must be strictly increasing")
        if current.available_at_utc < previous.available_at_utc:
            raise SwingDetectionError("observation availability must be non-decreasing")
    if len(ordered) < 2:
        return ()

    swings: list[ConfirmedSwing] = []
    direction: str | None = None
    initial_low_index = initial_high_index = 0
    initial_low = initial_high = ordered[0]
    extreme_index = 0
    extreme = ordered[0]

    try:
        with localcontext() as context:
            context.prec = 28
            for index, current in enumerate(ordered[1:], start=1):
                if direction is None:
                    if current.close > initial_high.close:
                        initial_high_index, initial_high = index, current
                        if (current.close / initial_low.close).ln() >= threshold:
                            swings.append(
                                ConfirmedSwing(
                                    SwingType.LOW,
                                    initial_low.close,
                                    initial_low.timestamp_utc,
                                    current.timestamp_utc,
                                    current.available_at_utc,
                                    initial_low_index,
                                    index,
                                )
                            )
                            direction = "up"
                            extreme_index, extreme = index, current
                    elif current.close < initial_low.close:
                        initial_low_index, initial_low = index, current
                        if (initial_high.close / current.close).ln() >= threshold:
                            swings.append(
                                ConfirmedSwing(
                                    SwingType.HIGH,
                                    initial_high.close,
                                    initial_high.timestamp_utc,
                                    current.timestamp_utc,
                                    current.available_at_utc,
                                    initial_high_index,
                                    index,
                                )
                            )
                            direction = "down"
                            extreme_index, extreme = index, current
                    continue

                if direction == "up":
                    if current.close > extreme.close:
                        extreme_index, extreme = index, current
                    elif (extreme.close / current.close).ln() >= threshold:
                        swings.append(
                            ConfirmedSwing(
                                SwingType.HIGH,
                                extreme.close,
                                extreme.timestamp_utc,
                                current.timestamp_utc,
                                current.available_at_utc,
                                extreme_index,
                                index,
                            )
                        )
                        direction = "down"
                        extreme_index, extreme = index, current
                else:
                    if current.close < extreme.close:
                        extreme_index, extreme = index, current
                    elif (current.close / extreme.close).ln() >= threshold:
                        swings.append(
                            ConfirmedSwing(
                                SwingType.LOW,
                                extreme.close,
                                extreme.timestamp_utc,
                                current.timestamp_utc,
                                current.available_at_utc,
                                extreme_index,
                                index,
                            )
                        )
                        direction = "up"
                        extreme_index, extreme = index, current
    except DecimalException as exc:
        raise SwingDetectionError("directional-change calculation failed") from exc

    return tuple(swings)
