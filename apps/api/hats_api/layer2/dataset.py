"""Leakage-resistant chronological splits for Layer 2 supervised datasets."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from decimal import Decimal
from itertools import pairwise

from hats_api.layer2.contracts import Layer2TrainingSample


class Layer2DatasetError(ValueError):
    """Invalid training data or chronological split policy."""


@dataclass(frozen=True, slots=True)
class Layer2SplitPolicy:
    validation_fraction: Decimal
    test_fraction: Decimal
    embargo: timedelta

    def __post_init__(self) -> None:
        for name in ("validation_fraction", "test_fraction"):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, float))
                or not isinstance(value, Decimal)
                or not value.is_finite()
                or not Decimal(0) < value < Decimal(1)
            ):
                raise Layer2DatasetError(f"{name} must be a finite Decimal within (0, 1)")
        if self.validation_fraction + self.test_fraction >= 1:
            raise Layer2DatasetError("validation and test fractions must sum to less than one")
        if not isinstance(self.embargo, timedelta) or self.embargo < timedelta(0):
            raise Layer2DatasetError("embargo must be a non-negative timedelta")


@dataclass(frozen=True, slots=True)
class Layer2DatasetSplit:
    train: tuple[Layer2TrainingSample, ...]
    validation: tuple[Layer2TrainingSample, ...]
    test: tuple[Layer2TrainingSample, ...]
    purged_train_count: int
    purged_validation_count: int

    def __post_init__(self) -> None:
        if not self.train or not self.validation or not self.test:
            raise Layer2DatasetError("each chronological split must contain samples")
        for name in ("train", "validation", "test"):
            values = getattr(self, name)
            references = tuple(item.features.reference_time_utc for item in values)
            if any(current <= previous for previous, current in pairwise(references)):
                raise Layer2DatasetError(f"{name} samples must be strictly chronological")


def split_layer2_dataset(
    samples: tuple[Layer2TrainingSample, ...] | list[Layer2TrainingSample],
    *,
    policy: Layer2SplitPolicy,
) -> Layer2DatasetSplit:
    """Split by reference time and purge labels overlapping later partitions.

    No shuffling is performed. A sample is purged from an earlier partition
    when its future label window reaches the next partition's reference time
    minus the configured embargo.
    """
    if not isinstance(policy, Layer2SplitPolicy):
        raise TypeError("policy must be a Layer2SplitPolicy")
    history = tuple(samples)
    if len(history) < 5:
        raise Layer2DatasetError("at least five samples are required for three splits")
    if any(not isinstance(item, Layer2TrainingSample) for item in history):
        raise TypeError("samples must contain Layer2TrainingSample instances")

    ordered = tuple(sorted(history, key=lambda item: item.features.reference_time_utc))
    symbols = {item.features.symbol for item in ordered}
    schemas = {item.features.schema_version for item in ordered}
    feature_sets = {item.features.layer1_feature_set_version for item in ordered}
    label_methods = {
        (
            item.label.method,
            item.label.version,
            item.label.target_window_bars,
            item.label.label_policy_digest,
        )
        for item in ordered
    }
    if len(symbols) != 1 or len(schemas) != 1 or len(feature_sets) != 1 or len(label_methods) != 1:
        raise Layer2DatasetError(
            "one dataset must use one symbol, feature schema, Layer 1 feature set, label method, policy digest, and forward horizon"
        )
    references = tuple(item.features.reference_time_utc for item in ordered)
    if any(current <= previous for previous, current in pairwise(references)):
        raise Layer2DatasetError("sample reference times must be unique")

    count = len(ordered)
    train_end = int(Decimal(count) * (Decimal(1) - policy.validation_fraction - policy.test_fraction))
    validation_end = int(Decimal(count) * (Decimal(1) - policy.test_fraction))
    if train_end < 1 or validation_end - train_end < 1 or count - validation_end < 1:
        raise Layer2DatasetError("split fractions produce an empty partition")

    raw_train = ordered[:train_end]
    raw_validation = ordered[train_end:validation_end]
    test = ordered[validation_end:]
    validation_start = raw_validation[0].features.reference_time_utc
    test_start = test[0].features.reference_time_utc
    train_cutoff = validation_start - policy.embargo
    validation_cutoff = test_start - policy.embargo

    train = tuple(
        item for item in raw_train
        if item.label.target_end_time_utc < train_cutoff
    )
    validation = tuple(
        item for item in raw_validation
        if item.label.target_end_time_utc < validation_cutoff
    )
    if not train or not validation or not test:
        raise Layer2DatasetError(
            "purging removed an entire partition; increase dataset size or reduce label horizon/embargo"
        )
    return Layer2DatasetSplit(
        train=train,
        validation=validation,
        test=test,
        purged_train_count=len(raw_train) - len(train),
        purged_validation_count=len(raw_validation) - len(validation),
    )
