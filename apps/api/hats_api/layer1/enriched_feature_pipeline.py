"""Join three causal timeframe projections into one 1H training observation."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import MappingProxyType
from collections.abc import Mapping

from hats_api.layer1.baselines import PriorBaseline
from hats_api.layer1.contracts import FeatureEligibility, Layer1Timeframe
from hats_api.layer1.feature_pipeline import Layer1FeatureBatch
from hats_api.layer1.hourly_aggregation import HourlyQuoteAggregate
from hats_api.layer1.tick_features import calculate_tick_features
from hats_api.layer1.training_schema import (
    ANALYTICAL_BAR_ALIGNMENT,
    ANALYTICAL_SOURCE_TIMEFRAMES,
    TRAINING_FEATURE_IDS,
    TRAINING_FEATURE_METADATA,
    TRAINING_FEATURE_SCHEMA_VERSION,
)


class EnrichedFeaturePipelineError(ValueError):
    """Raised when multi-timeframe inputs cannot form one point-in-time sample."""


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise EnrichedFeaturePipelineError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class Layer1TrainingFeatureVector:
    symbol: str
    source: str
    reference_time_utc: datetime
    available_at_utc: datetime
    feature_schema_version: str
    feature_schema_sha256: str
    features: Mapping[str, Decimal]
    tick_source_event_digest: str
    feed_coverage_ratio: Decimal
    prior_spread_baseline_end_utc: datetime


def build_training_feature_vector(
    *,
    macro: Layer1FeatureBatch,
    intermediate: Layer1FeatureBatch,
    micro: Layer1FeatureBatch,
    tick_aggregate: HourlyQuoteAggregate,
    prior_spread_baseline: PriorBaseline,
    reference_time_utc: datetime,
    evaluation_time_utc: datetime,
    maximum_macro_age_seconds: int,
    maximum_intermediate_age_seconds: int,
    minimum_feed_coverage: Decimal = Decimal("0.98"),
) -> Layer1TrainingFeatureVector:
    """Build 130 ordered columns; all projections must be available point-in-time."""
    reference = _utc(reference_time_utc, "reference_time_utc")
    evaluation = _utc(evaluation_time_utc, "evaluation_time_utc")
    if evaluation < reference:
        raise EnrichedFeaturePipelineError("evaluation time cannot precede the 1H reference time")
    for age, name in ((maximum_macro_age_seconds, "maximum_macro_age_seconds"), (maximum_intermediate_age_seconds, "maximum_intermediate_age_seconds")):
        if isinstance(age, bool) or not isinstance(age, int) or age <= 0:
            raise EnrichedFeaturePipelineError(f"{name} must be a non-negative integer")
    symbol, source = micro.symbol, micro.source
    values: dict[str, Decimal] = {}
    availability: list[datetime] = []
    projections = (
        (Layer1Timeframe.MACRO, macro, maximum_macro_age_seconds),
        (Layer1Timeframe.INTERMEDIATE, intermediate, maximum_intermediate_age_seconds),
        (Layer1Timeframe.MICRO, micro, 0),
    )
    for timeframe, batch, maximum_age in projections:
        if not isinstance(batch, Layer1FeatureBatch):
            raise TypeError("all projections must be Layer1FeatureBatch instances")
        if batch.symbol != symbol or batch.source != source or batch.timeframe is not timeframe:
            raise EnrichedFeaturePipelineError("timeframe projections must share symbol/source and correct timeframe")
        if batch.reference_time_utc is None or batch.available_at_utc is None:
            raise EnrichedFeaturePipelineError("unavailable timeframe projection cannot be used")
        batch_reference = _utc(batch.reference_time_utc, f"{timeframe.value} reference")
        batch_available = _utc(batch.available_at_utc, f"{timeframe.value} availability")
        if batch_reference > reference or batch_available > evaluation:
            raise EnrichedFeaturePipelineError("timeframe projection contains future/unavailable data")
        if (reference - batch_reference).total_seconds() > maximum_age:
            raise EnrichedFeaturePipelineError(f"{timeframe.value} projection is stale")
        if timeframe is Layer1Timeframe.MICRO and batch_reference != reference:
            raise EnrichedFeaturePipelineError("Micro projection must end at the 1H reference time")
        if len({item.feature_id for item in batch.feature_values}) != len(batch.feature_values):
            raise EnrichedFeaturePipelineError("duplicate feature IDs in timeframe projection")
        for feature in batch.feature_values:
            if feature.eligibility is not FeatureEligibility.ELIGIBLE or feature.value is None:
                raise EnrichedFeaturePipelineError(f"feature {feature.feature_id} is not eligible for training")
            values[f"{timeframe.value}.{feature.feature_id}"] = feature.value
        availability.append(batch_available)

    if not isinstance(tick_aggregate, HourlyQuoteAggregate):
        raise TypeError("tick_aggregate must be an HourlyQuoteAggregate")
    if (
        tick_aggregate.symbol != symbol or tick_aggregate.source != source
        or tick_aggregate.close_time_utc != reference
        or tick_aggregate.open_time_utc != reference - timedelta(hours=1)
    ):
        raise EnrichedFeaturePipelineError("tick aggregate does not align with the Micro 1H observation")
    if not isinstance(prior_spread_baseline, PriorBaseline):
        raise TypeError("prior_spread_baseline must be a PriorBaseline")
    baseline_end = _utc(prior_spread_baseline.window_end_utc, "prior_spread_baseline.window_end_utc")
    if baseline_end >= tick_aggregate.open_time_utc:
        raise EnrichedFeaturePipelineError("spread baseline must end strictly before the current hour")
    if tick_aggregate.last_received_at_utc > evaluation:
        raise EnrichedFeaturePipelineError("tick aggregate contains quotes not yet received at evaluation time")
    if (
        not isinstance(minimum_feed_coverage, Decimal)
        or not minimum_feed_coverage.is_finite()
        or not Decimal(0) < minimum_feed_coverage <= Decimal(1)
        or tick_aggregate.feed_coverage_ratio < minimum_feed_coverage
    ):
        raise EnrichedFeaturePipelineError("tick aggregate does not meet the feature-vector feed coverage policy")
    for feature in calculate_tick_features(tick_aggregate, prior_spread_baseline=prior_spread_baseline.value):
        if feature.eligibility is not FeatureEligibility.ELIGIBLE or feature.value is None:
            raise EnrichedFeaturePipelineError(f"tick feature {feature.feature_id} is unavailable")
        values[f"micro.{feature.feature_id}"] = feature.value

    if set(values) != set(TRAINING_FEATURE_IDS):
        missing, extra = set(TRAINING_FEATURE_IDS) - set(values), set(values) - set(TRAINING_FEATURE_IDS)
        raise EnrichedFeaturePipelineError(f"feature schema mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
    ordered = {feature_id: values[feature_id] for feature_id in TRAINING_FEATURE_IDS}
    schema_payload = json.dumps({
        "version": TRAINING_FEATURE_SCHEMA_VERSION,
        "source_timeframes": {key.value: value for key, value in ANALYTICAL_SOURCE_TIMEFRAMES.items()},
        "bar_alignment": {key.value: value for key, value in ANALYTICAL_BAR_ALIGNMENT.items()},
        "columns": TRAINING_FEATURE_METADATA,
        "categorical_metadata": ("symbol",),
    }, separators=(",", ":"), sort_keys=True)
    schema_digest = hashlib.sha256(schema_payload.encode("utf-8")).hexdigest()
    return Layer1TrainingFeatureVector(
        symbol=symbol, source=source, reference_time_utc=reference,
        available_at_utc=max((*availability, tick_aggregate.last_received_at_utc)),
        feature_schema_version=TRAINING_FEATURE_SCHEMA_VERSION,
        feature_schema_sha256=schema_digest,
        features=MappingProxyType(ordered),
        tick_source_event_digest=tick_aggregate.source_event_digest,
        feed_coverage_ratio=tick_aggregate.feed_coverage_ratio,
        prior_spread_baseline_end_utc=baseline_end,
    )
