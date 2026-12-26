"""Causal Trend Strength features derived from confirmed swing structure."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from itertools import pairwise

from hats_api.layer1.contracts import FeatureEligibility, FeatureValue, MissingReason
from hats_api.layer1.swing_detection import (
    ConfirmedSwing,
    PriceObservation,
    SwingType,
)

TREND_STRUCTURE_FEATURE_VERSION = "1.0.0"
DEFAULT_RETRACEMENT_LOOKBACK_EPISODES = 10


class TrendStructureFeatureError(ValueError):
    """Raised when swing-derived Trend Strength inputs violate their contract."""


@dataclass(frozen=True, slots=True)
class TrendStructureFeatureDefinition:
    feature_id: str
    version: str
    unit: str
    description: str


TREND_STRUCTURE_FEATURE_DEFINITIONS: tuple[TrendStructureFeatureDefinition, ...] = (
    TrendStructureFeatureDefinition(
        "L1.TREND.RETRACEMENT_DEPTH",
        TREND_STRUCTURE_FEATURE_VERSION,
        "ratio",
        "Counter-leg log displacement divided by the preceding impulse log displacement.",
    ),
    TrendStructureFeatureDefinition(
        "L1.TREND.RETRACEMENT_FREQUENCY",
        TREND_STRUCTURE_FEATURE_VERSION,
        "ratio",
        "Fraction of the last N confirmed counter-legs whose retracement depth is below one.",
    ),
    TrendStructureFeatureDefinition(
        "L1.TREND.RETRACEMENT_DURATION",
        TREND_STRUCTURE_FEATURE_VERSION,
        "seconds",
        "Elapsed time from the impulse pivot to the confirmed counter pivot.",
    ),
    TrendStructureFeatureDefinition(
        "L1.TREND.RECOVERY_MAGNITUDE",
        TREND_STRUCTURE_FEATURE_VERSION,
        "log_return",
        "Maximum favorable log-price movement from the counter pivot to the latest observation.",
    ),
    TrendStructureFeatureDefinition(
        "L1.TREND.RECOVERY_TIME",
        TREND_STRUCTURE_FEATURE_VERSION,
        "seconds",
        "Elapsed time from the counter pivot to the first close reclaiming the prior impulse extreme.",
    ),
)


@dataclass(frozen=True, slots=True)
class RetracementEpisode:
    impulse_start: ConfirmedSwing
    impulse_end: ConfirmedSwing
    retracement_end: ConfirmedSwing
    impulse_direction: int
    depth: Decimal
    duration_seconds: Decimal


def _missing(
    definition: TrendStructureFeatureDefinition,
    reason: MissingReason = MissingReason.INSUFFICIENT_HISTORY,
) -> FeatureValue:
    return FeatureValue(
        feature_id=definition.feature_id,
        feature_version=definition.version,
        value=None,
        eligibility=FeatureEligibility.INSUFFICIENT_DATA,
        missing_reason=reason,
    )


def _present(
    definition: TrendStructureFeatureDefinition,
    value: Decimal,
) -> FeatureValue:
    if not value.is_finite():
        raise TrendStructureFeatureError(f"{definition.feature_id} is non-finite")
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


def _recovery_metrics(
    episode: RetracementEpisode,
    observations: Sequence[PriceObservation],
) -> tuple[Decimal, Decimal | None]:
    recovery_observations = observations[episode.retracement_end.occurrence_index :]
    pivot_price = episode.retracement_end.price
    with localcontext() as context:
        context.prec = 28
        if episode.impulse_direction > 0:
            recovery_extreme = max(item.close for item in recovery_observations)
            reclaimed = next(
                (
                    item for item in recovery_observations
                    if item.close >= episode.impulse_end.price
                ),
                None,
            )
            magnitude = (recovery_extreme / pivot_price).ln()
        else:
            recovery_extreme = min(item.close for item in recovery_observations)
            reclaimed = next(
                (
                    item for item in recovery_observations
                    if item.close <= episode.impulse_end.price
                ),
                None,
            )
            magnitude = (pivot_price / recovery_extreme).ln()

    if reclaimed is None:
        return magnitude, None
    return magnitude, _elapsed_seconds(
        episode.retracement_end.occurrence_time_utc,
        reclaimed.timestamp_utc,
    )


def _validate_inputs(
    swings: Sequence[ConfirmedSwing],
    observations: Sequence[PriceObservation],
) -> None:
    for previous, current in pairwise(swings):
        if current.occurrence_index <= previous.occurrence_index:
            raise TrendStructureFeatureError("swing occurrence indices must increase")
        if current.occurrence_index < previous.confirmation_index:
            raise TrendStructureFeatureError(
                "next swing cannot occur before the previous swing is confirmed"
            )
        if current.swing_type is previous.swing_type:
            raise TrendStructureFeatureError("confirmed swing types must alternate")
        if current.available_at_utc < previous.available_at_utc:
            raise TrendStructureFeatureError("swing availability must be non-decreasing")

    for previous, current in pairwise(observations):
        if current.timestamp_utc <= previous.timestamp_utc:
            raise TrendStructureFeatureError("observation timestamps must be strictly increasing")
        if current.available_at_utc < previous.available_at_utc:
            raise TrendStructureFeatureError("observation availability must be non-decreasing")

    for swing in swings:
        if swing.occurrence_index >= len(observations):
            raise TrendStructureFeatureError("swing occurrence index is outside observations")
        if swing.confirmation_index >= len(observations):
            raise TrendStructureFeatureError("swing confirmation index is outside observations")
        occurrence = observations[swing.occurrence_index]
        confirmation = observations[swing.confirmation_index]
        if (
            occurrence.timestamp_utc != swing.occurrence_time_utc
            or occurrence.close != swing.price
        ):
            raise TrendStructureFeatureError("swing occurrence does not match source observation")
        if (
            confirmation.timestamp_utc != swing.confirmed_at_utc
            or confirmation.available_at_utc != swing.available_at_utc
        ):
            raise TrendStructureFeatureError("swing confirmation does not match source observation")

    if swings and observations:
        latest = observations[-1]
        if latest.timestamp_utc < swings[-1].confirmed_at_utc:
            raise TrendStructureFeatureError("latest observation predates latest swing confirmation")
        if latest.available_at_utc < swings[-1].available_at_utc:
            raise TrendStructureFeatureError("latest observation predates swing availability")


def build_retracement_episodes(
    swings: Sequence[ConfirmedSwing],
) -> tuple[RetracementEpisode, ...]:
    """Build completed impulse/counter-leg episodes from alternating confirmed swings."""
    if any(not isinstance(item, ConfirmedSwing) for item in swings):
        raise TrendStructureFeatureError("all swings must be ConfirmedSwing instances")
    for previous, current in pairwise(swings):
        if current.occurrence_index < previous.confirmation_index:
            raise TrendStructureFeatureError(
                "next swing cannot occur before the previous swing is confirmed"
            )
    episodes: list[RetracementEpisode] = []
    with localcontext() as context:
        context.prec = 28
        for start, end, counter in zip(swings, swings[1:], swings[2:], strict=False):
            if start.swing_type is SwingType.LOW and end.swing_type is SwingType.HIGH:
                direction = 1
                if not start.price < end.price or not counter.price < end.price:
                    continue
                impulse = (end.price / start.price).ln()
                retracement = (end.price / counter.price).ln()
            elif start.swing_type is SwingType.HIGH and end.swing_type is SwingType.LOW:
                direction = -1
                if not start.price > end.price or not counter.price > end.price:
                    continue
                impulse = (start.price / end.price).ln()
                retracement = (counter.price / end.price).ln()
            else:
                continue
            if impulse <= 0:
                continue
            episodes.append(
                RetracementEpisode(
                    impulse_start=start,
                    impulse_end=end,
                    retracement_end=counter,
                    impulse_direction=direction,
                    depth=retracement / impulse,
                    duration_seconds=_elapsed_seconds(
                        end.occurrence_time_utc, counter.occurrence_time_utc
                    ),
                )
            )
    return tuple(episodes)


def calculate_trend_structure_features(
    swings: Sequence[ConfirmedSwing],
    observations: Sequence[PriceObservation],
    *,
    lookback_episodes: int = DEFAULT_RETRACEMENT_LOOKBACK_EPISODES,
) -> tuple[FeatureValue, ...]:
    """Calculate five causal retracement/recovery features.

    Swings and observations must originate from the same ordered observation
    sequence because swing indices are used to validate provenance. Retracement
    depth is never clipped at one. Recovery magnitude is the maximum favorable
    movement observed since the latest counter pivot; recovery time is available
    only after a close reclaims the preceding impulse extreme.
    """
    if (
        isinstance(lookback_episodes, bool)
        or not isinstance(lookback_episodes, int)
        or lookback_episodes < 1
    ):
        raise TrendStructureFeatureError("lookback_episodes must be a positive integer")
    _validate_inputs(swings, observations)
    episodes = build_retracement_episodes(swings)

    if not episodes:
        return tuple(
            _missing(definition)
            for definition in TREND_STRUCTURE_FEATURE_DEFINITIONS
        )

    latest = episodes[-1]
    values: list[FeatureValue] = [
        _present(TREND_STRUCTURE_FEATURE_DEFINITIONS[0], latest.depth)
    ]

    if len(episodes) >= lookback_episodes:
        recent = episodes[-lookback_episodes:]
        with localcontext() as context:
            context.prec = 28
            frequency = Decimal(sum(item.depth < 1 for item in recent)) / Decimal(
                lookback_episodes
            )
        values.append(_present(TREND_STRUCTURE_FEATURE_DEFINITIONS[1], frequency))
    else:
        values.append(_missing(TREND_STRUCTURE_FEATURE_DEFINITIONS[1]))

    values.append(
        _present(TREND_STRUCTURE_FEATURE_DEFINITIONS[2], latest.duration_seconds)
    )

    recovery_magnitude, recovery_time = _recovery_metrics(latest, observations)
    values.append(
        _present(TREND_STRUCTURE_FEATURE_DEFINITIONS[3], recovery_magnitude)
    )
    if recovery_time is None:
        values.append(
            _missing(
                TREND_STRUCTURE_FEATURE_DEFINITIONS[4],
                MissingReason.NOT_COMPUTED,
            )
        )
    else:
        values.append(
            _present(TREND_STRUCTURE_FEATURE_DEFINITIONS[4], recovery_time)
        )

    return tuple(values)
