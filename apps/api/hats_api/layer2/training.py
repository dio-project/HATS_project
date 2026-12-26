"""Single-estimator CatBoost training for the Layer 2 tabular phase task.

CatBoost is an optional training dependency. The serving API depends only on
the adapter protocol and does not import CatBoost unless this module is used.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from hats_api.features import FEATURE_SCHEMA_VERSION, FEATURE_SET_VERSION
from hats_api.layer2.contracts import MarketPhase
from hats_api.layer2.dataset import PhaseDatasetSplit, PhaseTrainingExample
from hats_api.layer2.model_contract import PHASE_FEATURES


class PhaseTrainingError(RuntimeError):
    """Raised when training data, optional dependencies, or model output is invalid."""


PHASE_LABELS = tuple(item.value for item in MarketPhase)


@dataclass(frozen=True, slots=True)
class PhaseTrainingConfig:
    """Conservative CPU-first CatBoost settings for ten numeric tabular features."""

    iterations: int = 1200
    depth: int = 6
    learning_rate: float = 0.03
    l2_leaf_reg: float = 5.0
    early_stopping_rounds: int = 100
    random_seed: int = 42
    thread_count: int = -1
    minimum_calibration_examples_per_class: int = 5

    def __post_init__(self) -> None:
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int) or self.iterations < 100:
            raise PhaseTrainingError("iterations must be an integer of at least 100")
        if isinstance(self.depth, bool) or not isinstance(self.depth, int) or not 4 <= self.depth <= 8:
            raise PhaseTrainingError("depth must be between 4 and 8")
        if isinstance(self.learning_rate, bool) or not isinstance(self.learning_rate, float) or not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= 0.2:
            raise PhaseTrainingError("learning_rate must be a finite float within (0, 0.2]")
        if isinstance(self.l2_leaf_reg, bool) or not isinstance(self.l2_leaf_reg, float) or not math.isfinite(self.l2_leaf_reg) or self.l2_leaf_reg <= 0:
            raise PhaseTrainingError("l2_leaf_reg must be finite and positive")
        if isinstance(self.early_stopping_rounds, bool) or not isinstance(self.early_stopping_rounds, int) or self.early_stopping_rounds < 20:
            raise PhaseTrainingError("early_stopping_rounds must be an integer of at least 20")
        if isinstance(self.random_seed, bool) or not isinstance(self.random_seed, int) or self.random_seed < 0:
            raise PhaseTrainingError("random_seed must be a non-negative integer")
        if isinstance(self.thread_count, bool) or not isinstance(self.thread_count, int) or self.thread_count == 0 or self.thread_count < -1:
            raise PhaseTrainingError("thread_count must be -1 or a positive integer")
        if (
            isinstance(self.minimum_calibration_examples_per_class, bool)
            or not isinstance(self.minimum_calibration_examples_per_class, int)
            or self.minimum_calibration_examples_per_class < 2
        ):
            raise PhaseTrainingError(
                "minimum_calibration_examples_per_class must be at least 2"
            )


@dataclass(frozen=True, slots=True)
class PhaseTrainingReport:
    model_id: str
    model_version: str
    artifact_path: str
    metadata_path: str
    artifact_sha256: str
    calibration_temperature: float
    best_iteration: int
    train_count: int
    early_stopping_count: int
    calibration_count: int
    test_count: int
    test_accuracy: float
    test_macro_f1: float
    test_log_loss: float
    status: str = "candidate"


def _matrix(examples: tuple[PhaseTrainingExample, ...]) -> list[list[float]]:
    matrix = [
        [float(example.features[name]) for name in PHASE_FEATURES]
        for example in examples
    ]
    if any(not math.isfinite(value) for row in matrix for value in row):
        raise PhaseTrainingError("feature conversion to estimator floats overflowed")
    return matrix


def _targets(examples: tuple[PhaseTrainingExample, ...]) -> list[str]:
    return [example.label.value for example in examples]


def _class_counts(labels: list[str]) -> dict[str, int]:
    return {label: labels.count(label) for label in PHASE_LABELS}


def _require_class_support(
    labels: list[str],
    *,
    minimum: int,
    partition: str,
) -> None:
    counts = _class_counts(labels)
    missing = {
        label: count for label, count in counts.items() if count < minimum
    }
    if missing:
        raise PhaseTrainingError(
            f"{partition} must contain at least {minimum} examples per phase class; "
            f"observed {missing}"
        )


def _canonical_probability_rows(model: Any, matrix: list[list[float]]) -> list[list[float]]:
    model_class_order = tuple(str(value) for value in model.classes_)
    if set(model_class_order) != set(PHASE_LABELS) or len(model_class_order) != len(PHASE_LABELS):
        raise PhaseTrainingError("CatBoost model classes do not match the five phase labels")
    raw_rows = model.predict_proba(matrix)
    rows: list[list[float]] = []
    for raw in raw_rows:
        values = [float(raw[model_class_order.index(label)]) for label in PHASE_LABELS]
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in values):
            raise PhaseTrainingError("CatBoost produced invalid class probabilities")
        total = sum(values)
        if not math.isfinite(total) or total <= 0:
            raise PhaseTrainingError("CatBoost produced an invalid probability total")
        rows.append([value / total for value in values])
    if len(rows) != len(matrix):
        raise PhaseTrainingError("CatBoost returned an unexpected prediction row count")
    return rows


def _softmax(logits: list[float], temperature: float) -> list[float]:
    scaled = [value / temperature for value in logits]
    maximum = max(scaled)
    exponentials = [math.exp(value - maximum) for value in scaled]
    total = sum(exponentials)
    return [value / total for value in exponentials]


def _temperature_loss(
    temperature: float,
    rows: list[list[float]],
    labels: list[str],
) -> float:
    total_loss = 0.0
    for row, label in zip(rows, labels, strict=True):
        logits = [math.log(max(value, 1e-15)) for value in row]
        calibrated = _softmax(logits, temperature)
        total_loss -= math.log(max(calibrated[PHASE_LABELS.index(label)], 1e-15))
    return total_loss / len(labels)


def _fit_temperature(rows: list[list[float]], labels: list[str]) -> float:
    """Fit one scalar temperature by bounded golden-section NLL minimization."""
    if not rows or len(rows) != len(labels):
        raise PhaseTrainingError("calibration probabilities and labels must be non-empty and aligned")
    left, right = 0.05, 10.0
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = right - ratio * (right - left)
    x2 = left + ratio * (right - left)
    f1 = _temperature_loss(x1, rows, labels)
    f2 = _temperature_loss(x2, rows, labels)
    for _ in range(80):
        if f1 <= f2:
            right, x2, f2 = x2, x1, f1
            x1 = right - ratio * (right - left)
            f1 = _temperature_loss(x1, rows, labels)
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left + ratio * (right - left)
            f2 = _temperature_loss(x2, rows, labels)
    return (left + right) / 2.0


def _apply_temperature(rows: list[list[float]], temperature: float) -> list[list[float]]:
    return [
        _softmax([math.log(max(value, 1e-15)) for value in row], temperature)
        for row in rows
    ]


def _test_metrics(rows: list[list[float]], labels: list[str]) -> tuple[float, float, float]:
    if not rows or len(rows) != len(labels):
        raise PhaseTrainingError("test predictions and labels must be non-empty and aligned")
    predictions = [PHASE_LABELS[max(range(len(row)), key=row.__getitem__)] for row in rows]
    accuracy = sum(
        predicted == actual for predicted, actual in zip(predictions, labels, strict=True)
    ) / len(labels)
    log_loss = -sum(
        math.log(max(row[PHASE_LABELS.index(actual)], 1e-15))
        for row, actual in zip(rows, labels, strict=True)
    ) / len(labels)
    f1_values: list[float] = []
    for label in PHASE_LABELS:
        true_positive = sum(
            predicted == label and actual == label
            for predicted, actual in zip(predictions, labels, strict=True)
        )
        false_positive = sum(
            predicted == label and actual != label
            for predicted, actual in zip(predictions, labels, strict=True)
        )
        false_negative = sum(
            predicted != label and actual == label
            for predicted, actual in zip(predictions, labels, strict=True)
        )
        denominator = 2 * true_positive + false_positive + false_negative
        f1_values.append(2 * true_positive / denominator if denominator else 0.0)
    return accuracy, sum(f1_values) / len(f1_values), log_loss


def train_catboost_phase_model(
    split: PhaseDatasetSplit,
    *,
    model_id: str,
    model_version: str,
    artifact_path: str | Path,
    config: PhaseTrainingConfig = PhaseTrainingConfig(),
    model_factory: Callable[..., Any] | None = None,
) -> PhaseTrainingReport:
    """Train one candidate, calibrate on a later validation slice, and save immutably.

    The validation partition is split chronologically: its first half is used
    only for early stopping, and its later half only for temperature calibration.
    The test partition is not used for fitting or calibration.
    """
    if not isinstance(split, PhaseDatasetSplit):
        raise TypeError("split must be PhaseDatasetSplit")
    model_id = model_id.strip()
    model_version = model_version.strip()
    if not model_id or not model_version:
        raise PhaseTrainingError("model_id and model_version must be non-empty")
    if not isinstance(config, PhaseTrainingConfig):
        raise TypeError("config must be PhaseTrainingConfig")

    train = tuple(sorted(split.train, key=lambda item: item.reference_time_utc))
    validation = tuple(sorted(split.validation, key=lambda item: item.reference_time_utc))
    test = tuple(sorted(split.test, key=lambda item: item.reference_time_utc))
    if not train or not validation or not test:
        raise PhaseTrainingError("train, validation, and test partitions must be non-empty")
    if (
        max(item.label_end_utc for item in train)
        >= min(item.reference_time_utc for item in validation)
    ):
        raise PhaseTrainingError("training labels overlap the validation partition")
    if (
        max(item.label_end_utc for item in validation)
        >= min(item.reference_time_utc for item in test)
    ):
        raise PhaseTrainingError("validation labels overlap the test partition")
    if len(validation) < 4:
        raise PhaseTrainingError("validation partition is too small for temporal calibration split")
    calibration_start = validation[len(validation) // 2].reference_time_utc
    early_stop = tuple(
        item for item in validation[: len(validation) // 2]
        if item.label_end_utc < calibration_start
    )
    calibration = tuple(
        item for item in validation if item.reference_time_utc >= calibration_start
    )
    if not train or not early_stop or not calibration or not test:
        raise PhaseTrainingError("train, early-stop, calibration, and test partitions must be non-empty")

    train_labels = _targets(train)
    early_labels = _targets(early_stop)
    calibration_labels = _targets(calibration)
    test_labels = _targets(test)
    _require_class_support(train_labels, minimum=1, partition="training")
    _require_class_support(early_labels, minimum=1, partition="early stopping")
    _require_class_support(
        calibration_labels,
        minimum=config.minimum_calibration_examples_per_class,
        partition="calibration",
    )

    if model_factory is None:
        try:
            from catboost import CatBoostClassifier
        except ImportError as exc:
            raise PhaseTrainingError(
                "CatBoost is optional; install the 'ml' extra to train Layer 2"
            ) from exc
        model_factory = CatBoostClassifier

    model = model_factory(
        loss_function="MultiClass",
        eval_metric="MultiClass",
        iterations=config.iterations,
        depth=config.depth,
        learning_rate=config.learning_rate,
        l2_leaf_reg=config.l2_leaf_reg,
        random_seed=config.random_seed,
        thread_count=config.thread_count,
        class_names=list(PHASE_LABELS),
        allow_writing_files=False,
        verbose=False,
    )
    try:
        model.fit(
            _matrix(train),
            train_labels,
            eval_set=(_matrix(early_stop), early_labels),
            early_stopping_rounds=config.early_stopping_rounds,
            use_best_model=True,
            verbose=False,
        )
        calibration_rows = _canonical_probability_rows(model, _matrix(calibration))
        temperature = _fit_temperature(calibration_rows, calibration_labels)
        test_rows = _apply_temperature(
            _canonical_probability_rows(model, _matrix(test)),
            temperature,
        )
        accuracy, macro_f1, log_loss = _test_metrics(test_rows, test_labels)
        best_iteration_value = model.get_best_iteration()
        best_iteration = (
            int(best_iteration_value)
            if best_iteration_value is not None and int(best_iteration_value) >= 0
            else config.iterations
        )
    except PhaseTrainingError:
        raise
    except Exception as exc:
        raise PhaseTrainingError("CatBoost phase training or evaluation failed") from exc

    target = Path(artifact_path).expanduser().resolve()
    metadata_target = target.with_suffix(target.suffix + ".json")
    if target.exists() or metadata_target.exists():
        raise PhaseTrainingError("candidate artifact paths already exist; artifacts are immutable")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_artifact = target.with_suffix(target.suffix + ".tmp")
    temporary_metadata = metadata_target.with_suffix(metadata_target.suffix + ".tmp")
    try:
        model.save_model(str(temporary_artifact), format="cbm")
        artifact_digest = hashlib.sha256(temporary_artifact.read_bytes()).hexdigest()
        metadata = {
            "schema_version": 1,
            "status": "candidate",
            "model_family": "catboost",
            "model_id": model_id,
            "model_version": model_version,
            "artifact_sha256": artifact_digest,
            "feature_set_version": FEATURE_SET_VERSION,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_names": list(PHASE_FEATURES),
            "phase_labels": list(PHASE_LABELS),
            "model_class_order": [str(value) for value in model.classes_],
            "calibration_temperature": temperature,
            "training_config": asdict(config),
            "sample_counts": {
                "train": len(train),
                "early_stopping": len(early_stop),
                "calibration": len(calibration),
                "test": len(test),
            },
            "test_metrics": {
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "log_loss": log_loss,
            },
            "reference_ranges": {
                "train_start": min(item.reference_time_utc for item in train).isoformat(),
                "train_end": max(item.reference_time_utc for item in train).isoformat(),
                "early_stopping_start": min(
                    item.reference_time_utc for item in early_stop
                ).isoformat(),
                "early_stopping_end": max(
                    item.reference_time_utc for item in early_stop
                ).isoformat(),
                "calibration_start": min(
                    item.reference_time_utc for item in calibration
                ).isoformat(),
                "calibration_end": max(
                    item.reference_time_utc for item in calibration
                ).isoformat(),
                "test_start": min(item.reference_time_utc for item in test).isoformat(),
                "test_end": max(item.reference_time_utc for item in test).isoformat(),
            },
        }
        temporary_metadata.write_text(
            json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        os.replace(temporary_artifact, target)
        os.replace(temporary_metadata, metadata_target)
    except Exception as exc:
        temporary_artifact.unlink(missing_ok=True)
        temporary_metadata.unlink(missing_ok=True)
        target.unlink(missing_ok=True)
        metadata_target.unlink(missing_ok=True)
        if isinstance(exc, PhaseTrainingError):
            raise
        raise PhaseTrainingError("failed to persist immutable CatBoost candidate artifact") from exc

    return PhaseTrainingReport(
        model_id=model_id,
        model_version=model_version,
        artifact_path=str(target),
        metadata_path=str(metadata_target),
        artifact_sha256=artifact_digest,
        calibration_temperature=temperature,
        best_iteration=best_iteration,
        train_count=len(train),
        early_stopping_count=len(early_stop),
        calibration_count=len(calibration),
        test_count=len(test),
        test_accuracy=accuracy,
        test_macro_f1=macro_f1,
        test_log_loss=log_loss,
    )
