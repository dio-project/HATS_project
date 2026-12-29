"""Chronological, purged Layer 3 dataset construction."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from datetime import timedelta

from pydantic import BaseModel, ConfigDict, Field

from hats_api.layer3.contracts import Layer3Side
from hats_api.layer3.training_data import Layer3TrainingSample


class Layer3DatasetError(ValueError):
    """Layer 3 dataset cannot satisfy its causal split requirements."""


class Layer3SplitPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    validation_fraction: Decimal = Field(gt=0, lt=Decimal("0.5"))
    test_fraction: Decimal = Field(gt=0, lt=Decimal("0.5"))
    minimum_train_samples_per_side: int = Field(ge=1)
    minimum_validation_samples_per_side: int = Field(ge=1)
    minimum_test_samples_per_side: int = Field(ge=1)
    minimum_filled_action_outcomes: int = Field(ge=1)
    minimum_unfilled_action_outcomes: int = Field(ge=1)

    @classmethod
    def research_default(cls) -> Layer3SplitPolicy:
        return cls(
            validation_fraction=Decimal("0.20"),
            test_fraction=Decimal("0.20"),
            minimum_train_samples_per_side=20,
            minimum_validation_samples_per_side=5,
            minimum_test_samples_per_side=5,
            minimum_filled_action_outcomes=50,
            minimum_unfilled_action_outcomes=50,
        )


@dataclass(frozen=True, slots=True)
class Layer3DatasetSplit:
    train: tuple[Layer3TrainingSample, ...]
    validation: tuple[Layer3TrainingSample, ...]
    test: tuple[Layer3TrainingSample, ...]
    symbol: str
    cost_model_version: str
    execution_source: str
    label_policy_digest: str
    label_method: str
    label_version: str
    feature_schema_version: str
    layer1_feature_set_version: str
    training_digest: str
    validation_digest: str
    test_digest: str


def _partition_digest(samples: tuple[Layer3TrainingSample, ...]) -> str:
    payload = json.dumps(
        [
            {
                "feature_vector_id": item.features.vector_id,
                "label_id": item.label.label_id,
            }
            for item in samples
        ],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _check_support(
    samples: tuple[Layer3TrainingSample, ...],
    *,
    minimum_per_side: int,
    partition_name: str,
) -> None:
    counts = Counter(item.label.side for item in samples)
    missing = [
        side.value
        for side in Layer3Side
        if counts.get(side, 0) < minimum_per_side
    ]
    if missing:
        raise Layer3DatasetError(
            f"{partition_name} partition lacks minimum support for: {', '.join(missing)}"
        )


def split_layer3_dataset(
    samples: tuple[Layer3TrainingSample, ...],
    *,
    policy: Layer3SplitPolicy,
) -> Layer3DatasetSplit:
    if not isinstance(samples, tuple) or not samples:
        raise TypeError("samples must be a non-empty tuple")
    if any(not isinstance(item, Layer3TrainingSample) for item in samples):
        raise TypeError("samples must contain Layer3TrainingSample values")
    if not isinstance(policy, Layer3SplitPolicy):
        raise TypeError("policy must be a Layer3SplitPolicy")

    ordered = tuple(sorted(samples, key=lambda item: item.label.reference_time_utc))
    ids = [item.label.source_assessment_id for item in ordered]
    if len(ids) != len(set(ids)):
        raise Layer3DatasetError("dataset cannot contain duplicate source assessments")
    if any(
        current.label.reference_time_utc <= previous.label.reference_time_utc
        for previous, current in zip(ordered, ordered[1:])
    ):
        raise Layer3DatasetError("dataset references must be strictly chronological")

    first = ordered[0]
    invariant_fields = (
        ("symbol", lambda item: item.label.symbol),
        ("cost model version", lambda item: item.label.cost_model_version),
        ("execution source", lambda item: item.label.execution_source),
        ("label policy digest", lambda item: item.label.label_policy_digest),
        ("label method", lambda item: item.label.label_method),
        ("label version", lambda item: item.label.label_version),
        ("feature schema version", lambda item: item.features.feature_schema_version),
        ("Layer 1 feature set version", lambda item: item.features.layer1_feature_set_version),
    )
    for name, getter in invariant_fields:
        if len({getter(item) for item in ordered}) != 1:
            raise Layer3DatasetError(f"dataset must use one {name}")

    count = len(ordered)
    validation_count = max(1, int(count * float(policy.validation_fraction)))
    test_count = max(1, int(count * float(policy.test_fraction)))
    train_count = count - validation_count - test_count
    if train_count < 1:
        raise Layer3DatasetError("dataset is too small for chronological partitions")

    raw_train = ordered[:train_count]
    raw_validation = ordered[train_count : train_count + validation_count]
    raw_test = ordered[train_count + validation_count :]

    validation_start = raw_validation[0].label.reference_time_utc
    test_start = raw_test[0].label.reference_time_utc
    train = tuple(
        item for item in raw_train if item.label.target_end_time_utc < validation_start
    )
    validation = tuple(
        item
        for item in raw_validation
        if item.label.target_end_time_utc < test_start
    )
    test = tuple(raw_test)
    if not train or not validation or not test:
        raise Layer3DatasetError("purged chronological partitions must all be non-empty")

    _check_support(
        train,
        minimum_per_side=policy.minimum_train_samples_per_side,
        partition_name="train",
    )
    _check_support(
        validation,
        minimum_per_side=policy.minimum_validation_samples_per_side,
        partition_name="validation",
    )
    _check_support(
        test,
        minimum_per_side=policy.minimum_test_samples_per_side,
        partition_name="test",
    )

    filled = sum(
        1
        for sample in train
        for outcome in sample.label.action_outcomes
        if outcome.filled
    )
    unfilled = sum(
        1
        for sample in train
        for outcome in sample.label.action_outcomes
        if not outcome.filled
    )
    if filled < policy.minimum_filled_action_outcomes:
        raise Layer3DatasetError("training partition lacks filled action outcomes")
    if unfilled < policy.minimum_unfilled_action_outcomes:
        raise Layer3DatasetError("training partition lacks unfilled action outcomes")

    train_digest = _partition_digest(train)
    validation_digest = _partition_digest(validation)
    test_digest = _partition_digest(test)
    return Layer3DatasetSplit(
        train=train,
        validation=validation,
        test=test,
        symbol=first.label.symbol,
        cost_model_version=first.label.cost_model_version,
        execution_source=first.label.execution_source,
        label_policy_digest=first.label.label_policy_digest,
        label_method=first.label.label_method,
        label_version=first.label.label_version,
        feature_schema_version=first.features.feature_schema_version,
        layer1_feature_set_version=first.features.layer1_feature_set_version,
        training_digest=train_digest,
        validation_digest=validation_digest,
        test_digest=test_digest,
    )
