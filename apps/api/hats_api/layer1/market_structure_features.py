"""Causal Market Structure features derived from confirmed swing pivots."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
from itertools import pairwise

from hats_api.layer1.contracts import FeatureEligibility, FeatureValue, MissingReason
from hats_api.layer1.swing_detection import ConfirmedSwing, PriceObservation, SwingType

MARKET_STRUCTURE_FEATURE_VERSION = "1.0.0"
DEFAULT_STRUCTURE_SWING_LOOKBACK = 8
DEFAULT_STRUCTURE_BREAKOUT_LOOKBACK_BARS = 6
DEFAULT_STRUCTURE_BOUNDARY_TOLERANCE = Decimal("0.10")


class MarketStructureFeatureError(ValueError):
    """Raised when Market Structure feature inputs violate their causal contract."""


@dataclass(frozen=True, slots=True)
class MarketStructureFeatureDefinition:
    feature_id: str
    version: str
    unit: str
    description: str


MARKET_STRUCTURE_FEATURE_DEFINITIONS: tuple[MarketStructureFeatureDefinition, ...] = (
    MarketStructureFeatureDefinition(
        "L1.STRUCT.LEG.MAGNITUDE", MARKET_STRUCTURE_FEATURE_VERSION, "log_return",
        "Absolute log displacement of the latest confirmed swing leg.",
    ),
    MarketStructureFeatureDefinition(
        "L1.STRUCT.LEG.DURATION", MARKET_STRUCTURE_FEATURE_VERSION, "seconds",
        "Elapsed time between the occurrence of the latest confirmed swing pivots.",
    ),
    MarketStructureFeatureDefinition(
        "L1.STRUCT.LEG.EFFICIENCY", MARKET_STRUCTURE_FEATURE_VERSION, "ratio",
        "Absolute leg displacement divided by total absolute close-to-close path length.",
    ),
    MarketStructureFeatureDefinition(
        "L1.STRUCT.HIGHER_HIGH_FREQUENCY", MARKET_STRUCTURE_FEATURE_VERSION, "ratio",
        "Fraction of consecutive high-pivot comparisons that make a higher high.",
    ),
    MarketStructureFeatureDefinition(
        "L1.STRUCT.LOWER_LOW_FREQUENCY", MARKET_STRUCTURE_FEATURE_VERSION, "ratio",
        "Fraction of consecutive low-pivot comparisons that make a lower low.",
    ),
    MarketStructureFeatureDefinition(
        "L1.STRUCT.RANGE.WIDTH", MARKET_STRUCTURE_FEATURE_VERSION, "log_return",
        "Log width between the highest confirmed high and lowest confirmed low in the swing window.",
    ),
    MarketStructureFeatureDefinition(
        "L1.STRUCT.RANGE.POSITION", MARKET_STRUCTURE_FEATURE_VERSION, "ratio",
        "Latest close position within the confirmed swing range; values outside zero to one are preserved.",
    ),
    MarketStructureFeatureDefinition(
        "L1.STRUCT.RANGE.BOUNDARY_PROXIMITY", MARKET_STRUCTURE_FEATURE_VERSION, "ratio",
        "Normalized distance from the latest close to the nearest confirmed range boundary.",
    ),
    MarketStructureFeatureDefinition(
        "L1.STRUCT.RANGE.BOUNDARY_INTERACTION", MARKET_STRUCTURE_FEATURE_VERSION, "ratio",
        "Fraction of observations in the configured window closing within the boundary tolerance.",
    ),
    MarketStructureFeatureDefinition(
        "L1.STRUCT.BREAKOUT.MAGNITUDE", MARKET_STRUCTURE_FEATURE_VERSION, "log_return",
        "Positive log displacement beyond the confirmed swing range, or zero while inside it.",
    ),
    MarketStructureFeatureDefinition(
        "L1.STRUCT.BREAKOUT.PERSISTENCE", MARKET_STRUCTURE_FEATURE_VERSION, "ratio",
        "Fraction of recent closes remaining outside the confirmed swing range.",
    ),
)


@dataclass(frozen=True, slots=True)
class ConfirmedSwingRange:
    high: Decimal
    low: Decimal
    swing_count: int


def _missing(index: int, reason: MissingReason = MissingReason.INSUFFICIENT_HISTORY) -> FeatureValue:
    definition = MARKET_STRUCTURE_FEATURE_DEFINITIONS[index]
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=None,
        eligibility=FeatureEligibility.INSUFFICIENT_DATA,
        missing_reason=reason,
    )


def _present(index: int, value: Decimal) -> FeatureValue:
    definition = MARKET_STRUCTURE_FEATURE_DEFINITIONS[index]
    if not value.is_finite():
        raise MarketStructureFeatureError(f"{definition.feature_id} produced a non-finite value")
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=value,
        eligibility=FeatureEligibility.ELIGIBLE,
    )


def _elapsed_seconds(start, end) -> Decimal:
    delta = end - start
    return (
        Decimal(delta.days * 86_400 + delta.seconds)
        + Decimal(delta.microseconds) / Decimal(1_000_000)
    )


def _validate_inputs(
    swings: Sequence[ConfirmedSwing],
    observations: Sequence[PriceObservation],
) -> None:
    if any(not isinstance(item, ConfirmedSwing) for item in swings):
        raise MarketStructureFeatureError("all swings must be ConfirmedSwing instances")
    if any(not isinstance(item, PriceObservation) for item in observations):
        raise MarketStructureFeatureError("all observations must be PriceObservation instances")

    for previous, current in pairwise(observations):
        if current.timestamp_utc <= previous.timestamp_utc:
            raise MarketStructureFeatureError("observation timestamps must strictly increase")
        if current.available_at_utc < previous.available_at_utc:
            raise MarketStructureFeatureError("observation availability must be non-decreasing")

    for previous, current in pairwise(swings):
        if current.occurrence_index <= previous.occurrence_index:
            raise MarketStructureFeatureError("swing occurrence indices must strictly increase")
        if current.occurrence_index < previous.confirmation_index:
            raise MarketStructureFeatureError("next swing cannot occur before prior swing confirmation")
        if current.swing_type is previous.swing_type:
            raise MarketStructureFeatureError("confirmed swing types must alternate")
        if current.available_at_utc < previous.available_at_utc:
            raise MarketStructureFeatureError("swing availability must be non-decreasing")

    for swing in swings:
        if swing.occurrence_index >= len(observations) or swing.confirmation_index >= len(observations):
            raise MarketStructureFeatureError("swing index is outside the source observations")
        occurrence = observations[swing.occurrence_index]
        confirmation = observations[swing.confirmation_index]
        if occurrence.timestamp_utc != swing.occurrence_time_utc or occurrence.close != swing.price:
            raise MarketStructureFeatureError("swing occurrence does not match source observation")
        if (
            confirmation.timestamp_utc != swing.confirmed_at_utc
            or confirmation.available_at_utc != swing.available_at_utc
        ):
            raise MarketStructureFeatureError("swing confirmation does not match source observation")

    if swings and observations:
        latest = observations[-1]
        if latest.timestamp_utc < swings[-1].confirmed_at_utc:
            raise MarketStructureFeatureError("latest observation predates swing confirmation")
        if latest.available_at_utc < swings[-1].available_at_utc:
            raise MarketStructureFeatureError("latest observation predates swing availability")


def _latest_range(swings: Sequence[ConfirmedSwing], lookback: int) -> ConfirmedSwingRange | None:
    selected = swings[-lookback:]
    highs = tuple(item for item in selected if item.swing_type is SwingType.HIGH)
    lows = tuple(item for item in selected if item.swing_type is SwingType.LOW)
    if not highs or not lows:
        return None
    high = max(highs, key=lambda item: item.price)
    low = min(lows, key=lambda item: item.price)
    if high.price <= low.price:
        return None
    return ConfirmedSwingRange(high.price, low.price, len(selected))


def calculate_market_structure_features(
    swings: Sequence[ConfirmedSwing],
    observations: Sequence[PriceObservation],
    *,
    swing_lookback: int = DEFAULT_STRUCTURE_SWING_LOOKBACK,
    breakout_lookback_bars: int = DEFAULT_STRUCTURE_BREAKOUT_LOOKBACK_BARS,
    boundary_tolerance: Decimal | str | int = DEFAULT_STRUCTURE_BOUNDARY_TOLERANCE,
) -> tuple[FeatureValue, ...]:
    """Calculate eleven causal structure features from confirmed pivots and closes.

    The caller supplies swings generated from the exact observation sequence.
    A pivot is usable only after its confirmation/availability event. Range
    boundaries use confirmed pivots only; no retrospective extrema are inferred.
    Lookbacks are observation counts, not elapsed calendar time, so missing
    market intervals are never silently synthesized.
    """
    if isinstance(swing_lookback, bool) or not isinstance(swing_lookback, int) or swing_lookback < 4:
        raise MarketStructureFeatureError("swing_lookback must be an integer of at least four")
    if (
        isinstance(breakout_lookback_bars, bool)
        or not isinstance(breakout_lookback_bars, int)
        or breakout_lookback_bars < 1
    ):
        raise MarketStructureFeatureError("breakout_lookback_bars must be a positive integer")
    if isinstance(boundary_tolerance, (bool, float)):
        raise MarketStructureFeatureError("boundary_tolerance must be Decimal-compatible, not float")
    try:
        tolerance = Decimal(boundary_tolerance)
    except (DecimalException, TypeError, ValueError) as exc:
        raise MarketStructureFeatureError("boundary_tolerance must be a valid decimal") from exc
    if not tolerance.is_finite() or tolerance < 0 or tolerance >= 1:
        raise MarketStructureFeatureError("boundary_tolerance must be finite and in [0, 1)")
    _validate_inputs(swings, observations)

    result: list[FeatureValue] = []
    try:
        with localcontext() as context:
            context.prec = 28

            if len(swings) >= 2:
                start, end = swings[-2], swings[-1]
                magnitude = abs((end.price / start.price).ln())
                result.append(_present(0, magnitude))
                result.append(_present(1, _elapsed_seconds(
                    start.occurrence_time_utc, end.occurrence_time_utc
                )))
                path = observations[start.occurrence_index : end.occurrence_index + 1]
                path_length = sum(
                    (abs((current.close / previous.close).ln()) for previous, current in pairwise(path)),
                    Decimal(0),
                )
                if path_length > 0:
                    result.append(_present(2, magnitude / path_length))
                else:
                    result.append(_missing(2, MissingReason.NOT_COMPUTED))
            else:
                result.extend((_missing(0), _missing(1), _missing(2)))

            highs = tuple(item.price for item in swings if item.swing_type is SwingType.HIGH)
            lows = tuple(item.price for item in swings if item.swing_type is SwingType.LOW)
            for index, pivots in ((3, highs), (4, lows)):
                required_pivots = max(2, swing_lookback // 2)
                if len(pivots) >= required_pivots:
                    comparisons = tuple(pairwise(pivots[-required_pivots:]))
                    if comparisons:
                        count = sum(
                            current > previous if index == 3 else current < previous
                            for previous, current in comparisons
                        )
                        result.append(_present(index, Decimal(count) / Decimal(len(comparisons))))
                    else:
                        result.append(_missing(index))
                else:
                    result.append(_missing(index))

            swing_range = _latest_range(swings, swing_lookback) if len(swings) >= swing_lookback else None
            if swing_range is None or not observations:
                result.extend(_missing(index) for index in range(5, 11))
                return tuple(result)

            width = (swing_range.high / swing_range.low).ln()
            latest_close = observations[-1].close
            result.append(_present(5, width))
            result.append(_present(6, (latest_close - swing_range.low) / (swing_range.high - swing_range.low)))
            distance = min(
                abs((latest_close / swing_range.low).ln()),
                abs((swing_range.high / latest_close).ln()),
            )
            result.append(_present(7, distance / width if width > 0 else Decimal(0)))

            if latest_close > swing_range.high:
                breakout = (latest_close / swing_range.high).ln()
            elif latest_close < swing_range.low:
                breakout = (swing_range.low / latest_close).ln()
            else:
                breakout = Decimal(0)
            if len(observations) >= breakout_lookback_bars:
                selected_observations = observations[-breakout_lookback_bars:]
                tolerance_distance = width * tolerance
                interactions = sum(
                    min(
                        abs((item.close / swing_range.low).ln()),
                        abs((swing_range.high / item.close).ln()),
                    ) <= tolerance_distance
                    for item in selected_observations
                )
                result.append(
                    _present(8, Decimal(interactions) / Decimal(breakout_lookback_bars))
                )
                result.append(_present(9, breakout))
                outside_count = sum(
                    item.close > swing_range.high or item.close < swing_range.low
                    for item in selected_observations
                )
                result.append(
                    _present(10, Decimal(outside_count) / Decimal(breakout_lookback_bars))
                )
            else:
                result.append(_missing(8))
                result.append(_present(9, breakout))
                result.append(_missing(10))
    except DecimalException as exc:
        raise MarketStructureFeatureError("Market Structure calculation failed") from exc

    return tuple(result)
