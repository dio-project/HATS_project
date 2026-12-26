"""Leakage-resistant Layer 2 dataset assembly and chronological splitting."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from types import MappingProxyType

from hats_api.inference import ValidatedModelInput
from hats_api.layer2.contracts import MarketPhase, PhaseDirection
from hats_api.layer2.labels import PhaseLabelResult
from hats_api.layer2.model_contract import PHASE_FEATURES


class PhaseDatasetError(ValueError):
    """Raised when training examples or chronological splits are invalid."""


@dataclass(frozen=True, slots=True)
class PhaseTrainingExample:
    """One point-in-time model vector paired with a fully matured forward label."""

    symbol: str
    source: str
    session_id: str
    reference_time_utc: datetime
    label_end_utc: datetime
    features: Mapping[str, Decimal]
    label: MarketPhase
    direction: PhaseDirection

    def __post_init__(self) -> None:
        if (
            self.reference_time_utc.tzinfo is None
            or self.reference_time_utc.utcoffset() is None
            or self.label_end_utc.tzinfo is None
            or self.label_end_utc.utcoffset() is None
        ):
            raise PhaseDatasetError("training timestamps must be timezone-aware")
        if self.label_end_utc <= self.reference_time_utc:
            raise PhaseDatasetError("label horizon must end after the feature reference")
        symbol = self.symbol.strip().upper() if isinstance(self.symbol, str) else ""
        source = self.source.strip() if isinstance(self.source, str) else ""
        session = self.session_id.strip() if isinstance(self.session_id, str) else ""
        if len(symbol) < 3 or len(symbol) > 20 or not source or not session:
            raise PhaseDatasetError("training example requires a valid symbol and source")
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "session_id", session)
        if not isinstance(self.label, MarketPhase) or not isinstance(self.direction, PhaseDirection):
            raise PhaseDatasetError("training example label and direction must use Layer 2 enums")
        if set(self.features) != set(PHASE_FEATURES):
            raise PhaseDatasetError("training vector must match the canonical Layer 2 feature schema")
        if any(
            isinstance(value, (bool, float))
            or not isinstance(value, Decimal)
            or not value.is_finite()
            for value in self.features.values()
        ):
            raise PhaseDatasetError("training features must be finite Decimals")
        object.__setattr__(self, "features", MappingProxyType(dict(self.features)))


@dataclass(frozen=True, slots=True)
class PhaseDatasetSplit:
    train: tuple[PhaseTrainingExample, ...]
    validation: tuple[PhaseTrainingExample, ...]
    test: tuple[PhaseTrainingExample, ...]
    purged_train: int
    purged_validation: int
    train_label_counts: Mapping[MarketPhase, int]
    validation_label_counts: Mapping[MarketPhase, int]
    test_label_counts: Mapping[MarketPhase, int]


def build_phase_training_example(
    model_input: ValidatedModelInput,
    label: PhaseLabelResult,
) -> PhaseTrainingExample | None:
    """Join only matching reference-time features to a matured forward label."""
    if not isinstance(model_input, ValidatedModelInput):
        raise PhaseDatasetError("model_input must be ValidatedModelInput")
    if model_input.layer != "layer2_phase" or model_input.timeframe != "1h":
        raise PhaseDatasetError("training inputs must be validated Layer 2 1H vectors")
    if not isinstance(label, PhaseLabelResult):
        raise PhaseDatasetError("label must be PhaseLabelResult")
    if (
        model_input.candle_close_time_utc != label.reference_time_utc
        or model_input.symbol != label.symbol
        or model_input.source != label.source
    ):
        raise PhaseDatasetError(
            "feature and label symbol, source, and reference timestamp must match"
        )
    if label.phase is None or label.horizon_end_utc is None:
        return None
    return PhaseTrainingExample(
        symbol=model_input.symbol,
        source=model_input.source,
        session_id=label.session_id,
        reference_time_utc=label.reference_time_utc,
        label_end_utc=label.horizon_end_utc,
        features=model_input.features,
        label=label.phase,
        direction=label.direction,
    )


def _label_counts(
    examples: Sequence[PhaseTrainingExample],
) -> Mapping[MarketPhase, int]:
    counts = Counter(item.label for item in examples)
    return MappingProxyType({phase: counts.get(phase, 0) for phase in MarketPhase})


def split_phase_dataset(
    examples: Sequence[PhaseTrainingExample],
    *,
    train_fraction: Decimal = Decimal("0.70"),
    validation_fraction: Decimal = Decimal("0.15"),
) -> PhaseDatasetSplit:
    """Split by unique global timestamps and purge labels crossing each boundary.

    All instruments sharing a reference timestamp remain in the same partition.
    Training/validation rows whose forward-label horizon overlaps the next
    partition are purged, preventing look-ahead leakage across split boundaries.
    """
    for name, value in (
        ("train_fraction", train_fraction),
        ("validation_fraction", validation_fraction),
    ):
        if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
            raise PhaseDatasetError(f"{name} must be Decimal")
        if not value.is_finite() or not Decimal(0) < value < Decimal(1):
            raise PhaseDatasetError(f"{name} must be within (0, 1)")
    if train_fraction + validation_fraction >= Decimal(1):
        raise PhaseDatasetError("train and validation fractions must leave a test partition")
    materialized = tuple(examples)
    if not materialized:
        raise PhaseDatasetError("dataset must not be empty")
    if any(not isinstance(item, PhaseTrainingExample) for item in materialized):
        raise PhaseDatasetError("examples must contain PhaseTrainingExample values")
    keys = [
        (item.symbol, item.source, item.reference_time_utc)
        for item in materialized
    ]
    if len(keys) != len(set(keys)):
        raise PhaseDatasetError("dataset contains duplicate symbol/source/reference rows")

    timestamps = sorted({item.reference_time_utc for item in materialized})
    if len(timestamps) < 3:
        raise PhaseDatasetError("at least three unique reference timestamps are required")
    train_index = max(1, int(Decimal(len(timestamps)) * train_fraction))
    validation_index = max(train_index + 1, int(
        Decimal(len(timestamps)) * (train_fraction + validation_fraction)
    ))
    if validation_index >= len(timestamps):
        validation_index = len(timestamps) - 1
    if train_index >= validation_index:
        raise PhaseDatasetError("not enough unique timestamps for three chronological partitions")

    validation_start = timestamps[train_index]
    test_start = timestamps[validation_index]
    train_candidates = [
        item for item in materialized if item.reference_time_utc < validation_start
    ]
    validation_candidates = [
        item for item in materialized
        if validation_start <= item.reference_time_utc < test_start
    ]
    test = tuple(sorted(
        (item for item in materialized if item.reference_time_utc >= test_start),
        key=lambda item: (item.reference_time_utc, item.symbol, item.source),
    ))
    train = tuple(sorted(
        (item for item in train_candidates if item.label_end_utc < validation_start),
        key=lambda item: (item.reference_time_utc, item.symbol, item.source),
    ))
    validation = tuple(sorted(
        (item for item in validation_candidates if item.label_end_utc < test_start),
        key=lambda item: (item.reference_time_utc, item.symbol, item.source),
    ))
    purged_train = len(train_candidates) - len(train)
    purged_validation = len(validation_candidates) - len(validation)
    if not train or not validation or not test:
        raise PhaseDatasetError(
            "chronological split is empty after purging; collect more history"
        )

    return PhaseDatasetSplit(
        train=train,
        validation=validation,
        test=test,
        purged_train=purged_train,
        purged_validation=purged_validation,
        train_label_counts=_label_counts(train),
        validation_label_counts=_label_counts(validation),
        test_label_counts=_label_counts(test),
    )
