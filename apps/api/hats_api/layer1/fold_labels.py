"""Fold-local target calibration and 18-column label assembly."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from collections.abc import Mapping, Sequence
from types import MappingProxyType

from hats_api.layer1.labeling import (
    HORIZON_BARS,
    ForwardTargetMetrics,
    HorizonLabelCalibration,
    assign_horizon_labels,
    fit_horizon_calibration,
)
from hats_api.layer1.training_schema import TRAINING_LABEL_IDS


class FoldLabelError(ValueError):
    """Raised when fold target metrics or label availability are incomplete."""


@dataclass(frozen=True, slots=True)
class FoldLabelSet:
    calibrations_by_horizon: Mapping[str, HorizonLabelCalibration]
    labels_by_index: Mapping[int, Mapping[str, str]]
    label_available_at_by_index: Mapping[int, datetime]
    training_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]


def build_fold_labels(
    *,
    metrics_by_horizon: Mapping[str, Sequence[ForwardTargetMetrics]],
    availability_by_horizon: Mapping[str, Sequence[datetime]],
    training_indices: Sequence[int],
    validation_indices: Sequence[int],
) -> FoldLabelSet:
    """Fit thresholds only on training indices, then label train and validation.

    The caller must supply one metric/availability entry per original sample
    index for each horizon. Final holdout evaluation uses the same function
    with development data as training_indices and final holdout as
    validation_indices.
    """
    train = tuple(training_indices)
    validation = tuple(validation_indices)
    if not train or not validation:
        raise FoldLabelError("training and validation indices must both be non-empty")
    if len(set(train)) != len(train) or len(set(validation)) != len(validation):
        raise FoldLabelError("fold indices must be unique")
    if set(train) & set(validation):
        raise FoldLabelError("training and validation indices must not overlap")
    if set(metrics_by_horizon) != set(HORIZON_BARS) or set(availability_by_horizon) != set(HORIZON_BARS):
        raise FoldLabelError("metrics and availability must contain micro, intermediate, and macro horizons")
    selected = (*train, *validation)
    calibrations: dict[str, HorizonLabelCalibration] = {}
    labels_by_index: dict[int, dict[str, str]] = {index: {} for index in selected}
    availability_by_index: dict[int, list[datetime]] = {index: [] for index in selected}

    for horizon_name, horizon_bars in HORIZON_BARS.items():
        metrics = tuple(metrics_by_horizon[horizon_name])
        availability = tuple(availability_by_horizon[horizon_name])
        if len(metrics) != len(availability):
            raise FoldLabelError(f"{horizon_name} metrics and availability lengths differ")
        if any(index < 0 or index >= len(metrics) for index in selected):
            raise FoldLabelError("fold index is outside target metric history")
        if any(metrics[index].horizon_name != horizon_name or metrics[index].horizon_bars != horizon_bars for index in selected):
            raise FoldLabelError(f"{horizon_name} target metrics contain an incorrect horizon")
        if any(not isinstance(availability[index], datetime) or availability[index].tzinfo is None or availability[index].utcoffset() is None for index in selected):
            raise FoldLabelError(f"{horizon_name} label availability timestamps must be timezone-aware")

        calibration = fit_horizon_calibration(tuple(metrics[index] for index in train))
        calibrations[horizon_name] = calibration
        for index in selected:
            timestamp = availability[index].astimezone(UTC)
            result = assign_horizon_labels(
                metrics[index], calibration,
                label_available_at_utc=timestamp,
            )
            prefix = horizon_name
            labels_by_index[index].update({
                f"{prefix}.direction": result.direction,
                f"{prefix}.trend_strength": result.trend_strength,
                f"{prefix}.volatility_condition": result.volatility_condition,
                f"{prefix}.volatility_dynamics": result.volatility_dynamics,
                f"{prefix}.market_structure": result.market_structure,
                f"{prefix}.environmental_stability": result.environmental_stability,
            })
            availability_by_index[index].append(timestamp)

    for index, labels in labels_by_index.items():
        if set(labels) != set(TRAINING_LABEL_IDS):
            raise FoldLabelError(f"sample {index} did not produce the exact 18-target schema")
    frozen_labels = MappingProxyType({
        index: MappingProxyType(dict(labels))
        for index, labels in labels_by_index.items()
    })
    latest_availability = MappingProxyType({
        index: max(values) for index, values in availability_by_index.items()
    })
    return FoldLabelSet(
        calibrations_by_horizon=MappingProxyType(calibrations),
        labels_by_index=frozen_labels,
        label_available_at_by_index=latest_availability,
        training_indices=train,
        validation_indices=validation,
    )
