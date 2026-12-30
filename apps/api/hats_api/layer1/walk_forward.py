"""Purged, timestamp-grouped walk-forward folds for multi-symbol Layer 1 data."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Sequence
from datetime import UTC, datetime

from hats_api.layer1.training_dataset import TrainingExample


class WalkForwardError(ValueError):
    """Raised when walk-forward split constraints are invalid."""


@dataclass(frozen=True, slots=True)
class WalkForwardPolicy:
    initial_train_bars: int = 24 * 90
    test_bars: int = 24 * 7
    step_bars: int = 24 * 7
    purge_bars: int = 24
    embargo_bars: int = 24
    final_holdout_bars: int = 24 * 30

    def __post_init__(self) -> None:
        for field in ("initial_train_bars", "test_bars", "step_bars", "final_holdout_bars"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise WalkForwardError(f"{field} must be a positive integer")
        for field in ("purge_bars", "embargo_bars"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise WalkForwardError(f"{field} must be a non-negative integer")


@dataclass(frozen=True, slots=True)
class WalkForwardFold:
    fold_index: int
    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    train_cutoff_utc: datetime
    validation_start_utc: datetime
    validation_end_utc: datetime


@dataclass(frozen=True, slots=True)
class WalkForwardPlan:
    folds: tuple[WalkForwardFold, ...]
    final_holdout_indices: tuple[int, ...]
    final_holdout_start_utc: datetime
    final_holdout_end_utc: datetime


def build_walk_forward_plan(
    examples: Sequence[TrainingExample],
    *,
    policy: WalkForwardPolicy = WalkForwardPolicy(),
) -> WalkForwardPlan:
    """Create expanding folds; group all symbols at each timestamp together.

    Purge and embargo are measured in observed hourly bars, not wall-clock
    hours, so FX weekend closures do not distort the exclusion window. The
    final holdout is never used for fitting or calibration.
    """
    rows = tuple(examples)
    if not rows:
        raise WalkForwardError("examples must not be empty")
    for item in rows:
        for value, name in ((item.reference_time_utc, "reference_time_utc"), (item.label_available_at_utc, "label_available_at_utc")):
            if value.tzinfo is None or value.utcoffset() is None:
                raise WalkForwardError(f"{name} must be timezone-aware")
        if item.label_available_at_utc <= item.reference_time_utc:
            raise WalkForwardError("forward labels must end after their feature reference time")
    timestamps = sorted({item.reference_time_utc.astimezone(UTC) for item in rows})
    usable_end = len(timestamps) - policy.final_holdout_bars
    if usable_end < policy.initial_train_bars + policy.test_bars:
        raise WalkForwardError("not enough timestamps for training, validation, and final holdout")
    holdout_start = timestamps[usable_end]
    holdout_indices = tuple(index for index, item in enumerate(rows) if item.reference_time_utc.astimezone(UTC) >= holdout_start)
    folds: list[WalkForwardFold] = []
    start = policy.initial_train_bars
    fold_index = 0
    exclusion_bars = policy.purge_bars + policy.embargo_bars
    while start + policy.test_bars <= usable_end:
        validation_start = timestamps[start]
        validation_end = timestamps[start + policy.test_bars]
        cutoff_index = start - exclusion_bars
        if cutoff_index > 0:
            cutoff = timestamps[cutoff_index]
            train_indices = tuple(
                index for index, item in enumerate(rows)
                if item.reference_time_utc.astimezone(UTC) < validation_start
                and item.label_available_at_utc.astimezone(UTC) < cutoff
            )
            validation_indices = tuple(
                index for index, item in enumerate(rows)
                if validation_start <= item.reference_time_utc.astimezone(UTC) < validation_end
            )
            if train_indices and validation_indices:
                folds.append(WalkForwardFold(
                    fold_index=fold_index, train_indices=train_indices,
                    validation_indices=validation_indices, train_cutoff_utc=cutoff,
                    validation_start_utc=validation_start, validation_end_utc=validation_end,
                ))
                fold_index += 1
        start += policy.step_bars
    if not folds or not holdout_indices:
        raise WalkForwardError("no valid purged walk-forward folds or final holdout")
    return WalkForwardPlan(
        folds=tuple(folds), final_holdout_indices=holdout_indices,
        final_holdout_start_utc=holdout_start,
        final_holdout_end_utc=timestamps[-1],
    )
