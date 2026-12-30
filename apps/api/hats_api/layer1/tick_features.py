"""Deterministic tick-derived features for the completed Micro/1H observation."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from hats_api.layer1.contracts import FeatureEligibility, FeatureValue, MissingReason
from hats_api.layer1.hourly_aggregation import HourlyQuoteAggregate

TICK_FEATURE_VERSION = "1.0.0"


@dataclass(frozen=True, slots=True)
class TickFeatureDefinition:
    feature_id: str
    version: str
    unit: str
    description: str


TICK_FEATURE_DEFINITIONS: tuple[TickFeatureDefinition, ...] = (
    TickFeatureDefinition("L1.TICK.SPREAD.MEAN_TW", TICK_FEATURE_VERSION, "price", "Time-weighted mean quoted spread."),
    TickFeatureDefinition("L1.TICK.SPREAD.MEDIAN_TW", TICK_FEATURE_VERSION, "price", "Time-weighted median quoted spread."),
    TickFeatureDefinition("L1.TICK.SPREAD.P95_TW", TICK_FEATURE_VERSION, "price", "Time-weighted 95th percentile quoted spread."),
    TickFeatureDefinition("L1.TICK.SPREAD.MAX", TICK_FEATURE_VERSION, "price", "Maximum observed quoted spread."),
    TickFeatureDefinition("L1.TICK.SPREAD.SHOCK", TICK_FEATURE_VERSION, "ratio", "Maximum observed spread divided by a strictly prior spread baseline."),
    TickFeatureDefinition("L1.TICK.QUOTE.UPDATE_RATE", TICK_FEATURE_VERSION, "events_per_second", "Valid quote updates per elapsed second; not traded volume."),
    TickFeatureDefinition("L1.TICK.QUOTE.DIRECTION_IMBALANCE", TICK_FEATURE_VERSION, "ratio", "Up versus down midpoint quote-change imbalance."),
    TickFeatureDefinition("L1.TICK.QUOTE.UNCHANGED_FRACTION", TICK_FEATURE_VERSION, "ratio", "Fraction of consecutive midpoint quote changes equal to zero."),
    TickFeatureDefinition("L1.TICK.PATH.HIGH_MINUTE", TICK_FEATURE_VERSION, "minute", "Minute within the hour when midpoint high first occurred."),
    TickFeatureDefinition("L1.TICK.PATH.LOW_MINUTE", TICK_FEATURE_VERSION, "minute", "Minute within the hour when midpoint low first occurred."),
    TickFeatureDefinition("L1.TICK.PATH.HIGH_LOW_ORDER", TICK_FEATURE_VERSION, "category_code", "High first=1, low first=-1, same timestamp=0."),
    TickFeatureDefinition("L1.TICK.PATH.EFFICIENCY", TICK_FEATURE_VERSION, "ratio", "Absolute net midpoint movement divided by total absolute quote path."),
    TickFeatureDefinition("L1.TICK.PATH.REALIZED_VARIATION", TICK_FEATURE_VERSION, "log_return", "Square root of summed squared consecutive midpoint log returns."),
)


class TickFeatureError(ValueError):
    """Raised when a completed hourly aggregate cannot produce tick features."""


def _present(index: int, value: Decimal) -> FeatureValue:
    if not value.is_finite():
        raise TickFeatureError(f"{TICK_FEATURE_DEFINITIONS[index].feature_id} is non-finite")
    definition = TICK_FEATURE_DEFINITIONS[index]
    return FeatureValue(feature_id=definition.feature_id, feature_version=definition.version, value=value, eligibility=FeatureEligibility.ELIGIBLE)


def _missing(index: int) -> FeatureValue:
    definition = TICK_FEATURE_DEFINITIONS[index]
    return FeatureValue(feature_id=definition.feature_id, feature_version=definition.version, value=None, eligibility=FeatureEligibility.INSUFFICIENT_DATA, missing_reason=MissingReason.INSUFFICIENT_HISTORY)


def calculate_tick_features(
    aggregate: HourlyQuoteAggregate,
    *,
    prior_spread_baseline: Decimal | None,
) -> tuple[FeatureValue, ...]:
    """Calculate the fixed ordered tick family; baseline must end before this hour."""
    if not isinstance(aggregate, HourlyQuoteAggregate):
        raise TypeError("aggregate must be an HourlyQuoteAggregate")
    baseline_valid = isinstance(prior_spread_baseline, Decimal) and prior_spread_baseline.is_finite() and prior_spread_baseline > 0
    baseline_feature = _present(4, aggregate.spread_max_observed / prior_spread_baseline) if baseline_valid else _missing(4)
    high_minute = Decimal(str((aggregate.high_occurrence_time_utc - aggregate.open_time_utc).total_seconds())) / Decimal(60)
    low_minute = Decimal(str((aggregate.low_occurrence_time_utc - aggregate.open_time_utc).total_seconds())) / Decimal(60)
    order = Decimal(1) if aggregate.high_low_order == "high_first" else Decimal(-1) if aggregate.high_low_order == "low_first" else Decimal(0)
    return (
        _present(0, aggregate.spread_mean_time_weighted),
        _present(1, aggregate.spread_median_time_weighted),
        _present(2, aggregate.spread_p95_time_weighted),
        _present(3, aggregate.spread_max_observed),
        baseline_feature,
        _present(5, aggregate.quote_update_rate_per_second),
        _present(6, aggregate.quote_direction_imbalance),
        _present(7, aggregate.unchanged_midpoint_fraction),
        _present(8, high_minute),
        _present(9, low_minute),
        _present(10, order),
        _present(11, aggregate.path_efficiency),
        _present(12, aggregate.realized_variation),
    )
