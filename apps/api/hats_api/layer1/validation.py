"""Chronological quality gates for persisted Layer 1 feature histories."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from itertools import pairwise
from types import MappingProxyType

from hats_api.layer1.contracts import Layer1Timeframe
from hats_api.layer1.feature_pipeline import Layer1FeatureBatch


class Layer1ValidationError(ValueError):
    """Invalid inputs to chronological Layer 1 feature validation."""


class Layer1ValidationDisposition(StrEnum):
    ACCEPTED = "accepted"
    DEGRADED = "degraded"
    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class Layer1ChronologicalValidationPolicy:
    """Explicit acceptance limits; no market-quality thresholds are guessed."""

    minimum_batch_count: int
    minimum_feature_coverage: Decimal
    maximum_availability_lag_seconds: int
    maximum_evaluation_lag_seconds: int
    minimum_input_bar_count: int = 0
    minimum_input_spread_count: int = 0

    def __post_init__(self) -> None:
        for field in (
            "minimum_batch_count",
            "maximum_availability_lag_seconds",
            "maximum_evaluation_lag_seconds",
            "minimum_input_bar_count",
            "minimum_input_spread_count",
        ):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise Layer1ValidationError(f"{field} must be a non-negative integer")
        if self.minimum_batch_count < 1:
            raise Layer1ValidationError("minimum_batch_count must be at least one")
        if (
            isinstance(self.minimum_feature_coverage, (bool, float))
            or not isinstance(self.minimum_feature_coverage, Decimal)
            or not self.minimum_feature_coverage.is_finite()
            or not Decimal(0) <= self.minimum_feature_coverage <= Decimal(1)
        ):
            raise Layer1ValidationError(
                "minimum_feature_coverage must be a Decimal within [0, 1]"
            )


@dataclass(frozen=True, slots=True)
class Layer1ChronologicalValidationReport:
    """Coverage and causality report for one instrument and analytical timeframe."""

    symbol: str
    source: str
    timeframe: Layer1Timeframe
    disposition: Layer1ValidationDisposition
    batch_count: int
    first_reference_time_utc: datetime
    last_reference_time_utc: datetime
    chronological: bool
    maximum_availability_lag_seconds: Decimal
    maximum_evaluation_lag_seconds: Decimal
    feature_config_digest: str
    feature_versions_by_id: Mapping[str, str]
    feature_coverage_by_id: Mapping[str, Decimal]
    unavailable_counts_by_feature: Mapping[str, int]
    missing_reason_counts_by_feature: Mapping[str, Mapping[str, int]]
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "feature_versions_by_id",
            MappingProxyType(dict(self.feature_versions_by_id)),
        )
        object.__setattr__(
            self,
            "feature_coverage_by_id",
            MappingProxyType(dict(self.feature_coverage_by_id)),
        )
        object.__setattr__(
            self,
            "unavailable_counts_by_feature",
            MappingProxyType(dict(self.unavailable_counts_by_feature)),
        )
        object.__setattr__(
            self,
            "missing_reason_counts_by_feature",
            MappingProxyType(
                {
                    feature_id: MappingProxyType(dict(counts))
                    for feature_id, counts in self.missing_reason_counts_by_feature.items()
                }
            ),
        )
        object.__setattr__(self, "reasons", tuple(self.reasons))


def validate_layer1_feature_history(
    batches: Sequence[Layer1FeatureBatch],
    *,
    policy: Layer1ChronologicalValidationPolicy,
) -> Layer1ChronologicalValidationReport:
    """Measure causal chronology, input lag, and per-feature coverage.

    This validates feature data quality only. It does not fit models, approve
    labels/calibration, or establish trading eligibility.
    """
    history = tuple(batches)
    if not history:
        raise Layer1ValidationError("feature history must not be empty")
    if any(not isinstance(item, Layer1FeatureBatch) for item in history):
        raise TypeError("batches must contain Layer1FeatureBatch instances")
    if not isinstance(policy, Layer1ChronologicalValidationPolicy):
        raise TypeError("policy must be a Layer1ChronologicalValidationPolicy")

    symbol = history[0].symbol
    source = history[0].source
    timeframe = history[0].timeframe
    if any(
        item.symbol != symbol
        or item.source != source
        or item.timeframe is not timeframe
        for item in history
    ):
        raise Layer1ValidationError(
            "feature history must contain one symbol and one analytical timeframe, and exactly one source"
        )
    if any(
        item.reference_time_utc is None or item.available_at_utc is None
        for item in history
    ):
        raise Layer1ValidationError("feature history cannot contain unavailable batches")

    references = tuple(item.reference_time_utc for item in history)
    chronological = all(
        current > previous
        for previous, current in pairwise(references)
    )
    availability_lags = tuple(
        Decimal(str((item.available_at_utc - item.reference_time_utc).total_seconds()))
        for item in history
    )
    evaluation_lags = tuple(
        Decimal(str((item.evaluated_at_utc - item.reference_time_utc).total_seconds()))
        for item in history
    )
    maximum_availability_lag = max(availability_lags)
    maximum_evaluation_lag = max(evaluation_lags)

    config_digests = {item.feature_config_digest for item in history}
    if "0" * 64 in config_digests:
        raise Layer1ValidationError(
            "legacy feature batches lack feature configuration provenance"
        )
    if len(config_digests) != 1:
        raise Layer1ValidationError(
            "feature history must use one feature configuration"
        )
    feature_versions = {
        item.feature_id: item.feature_version
        for item in history[0].feature_values
    }
    expected_feature_ids = set(feature_versions)
    values_by_batch = tuple(
        {item.feature_id: item for item in batch.feature_values}
        for batch in history
    )
    if any(
        set(values) != expected_feature_ids
        or {
            feature_id: value.feature_version
            for feature_id, value in values.items()
        } != feature_versions
        for values in values_by_batch
    ):
        raise Layer1ValidationError(
            "feature history must use one consistent versioned feature schema"
        )

    coverage: dict[str, Decimal] = {}
    unavailable: dict[str, int] = {}
    missing_reasons: dict[str, dict[str, int]] = {}
    for feature_id in feature_versions:
        values = tuple(batch[feature_id] for batch in values_by_batch)
        present_count = sum(value.value is not None for value in values)
        coverage[feature_id] = Decimal(present_count) / Decimal(len(history))
        unavailable[feature_id] = len(history) - present_count
        reason_counts: dict[str, int] = {}
        for value in values:
            if value.missing_reason is not None:
                reason = value.missing_reason.value
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
        missing_reasons[feature_id] = reason_counts

    reasons: list[str] = []
    rejected = False
    degraded = False
    if len(history) < policy.minimum_batch_count:
        reasons.append("insufficient_batch_count")
        rejected = True
    if not chronological:
        reasons.append("non_chronological_reference_times")
        rejected = True
    if maximum_availability_lag > policy.maximum_availability_lag_seconds:
        reasons.append("maximum_availability_lag_exceeded")
        rejected = True
    if maximum_evaluation_lag > policy.maximum_evaluation_lag_seconds:
        reasons.append("maximum_evaluation_lag_exceeded")
        rejected = True
    if any(item.input_bar_count < policy.minimum_input_bar_count for item in history):
        reasons.append("insufficient_bar_inputs")
        degraded = True
    if any(
        item.input_spread_count < policy.minimum_input_spread_count
        for item in history
    ):
        reasons.append("insufficient_spread_inputs")
        degraded = True
    low_coverage = tuple(
        feature_id
        for feature_id, value in coverage.items()
        if value < policy.minimum_feature_coverage
    )
    if low_coverage:
        reasons.extend(f"low_feature_coverage:{feature_id}" for feature_id in low_coverage)
        degraded = True

    disposition = (
        Layer1ValidationDisposition.REJECTED
        if rejected
        else Layer1ValidationDisposition.DEGRADED
        if degraded
        else Layer1ValidationDisposition.ACCEPTED
    )
    return Layer1ChronologicalValidationReport(
        symbol=symbol,
        source=source,
        timeframe=timeframe,
        disposition=disposition,
        batch_count=len(history),
        first_reference_time_utc=references[0],
        last_reference_time_utc=references[-1],
        chronological=chronological,
        maximum_availability_lag_seconds=maximum_availability_lag,
        maximum_evaluation_lag_seconds=maximum_evaluation_lag,
        feature_config_digest=next(iter(config_digests)),
        feature_versions_by_id=feature_versions,
        feature_coverage_by_id=coverage,
        unavailable_counts_by_feature=unavailable,
        missing_reason_counts_by_feature=missing_reasons,
        reasons=tuple(reasons),
    )
