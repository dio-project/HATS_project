"""Deterministic LightGBM training, temperature calibration, and artifact loading.

Training is offline-only. A generated manifest always starts in CANDIDATE
state; this module never promotes a model or changes Layer 4 authorization.
"""
from __future__ import annotations

import hashlib
import json
import math
import pickle
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from collections.abc import Callable
from decimal import Decimal
from typing import Callable, Protocol

from hats_api.layer1.contracts import ModelFamily
from hats_api.layer2.artifact_store import Layer2LocalArtifactStore
from hats_api.layer2.contracts import (
    Layer2FeatureVector,
    Layer2PhasePrediction,
    Layer2TrainingSample,
    MarketPhase,
)
from hats_api.layer2.dataset import Layer2DatasetSplit
from hats_api.layer2.evaluation import (
    Layer2EvaluationReport,
    Layer2EvaluationSample,
    evaluate_layer2_predictions,
)
from hats_api.layer2.manifest import Layer2ModelManifest, Layer2ModelState
from hats_api.layer2.manifest_store import Layer2ModelManifestStore


class Layer2TrainingError(RuntimeError):
    """Training data, model runtime, or artifact compatibility is invalid."""


@dataclass(frozen=True, slots=True)
class Layer2LightGBMConfig:
    """Conservative single-model baseline; parameters are versioned in the artifact."""

    model_id: str
    model_version: str
    n_estimators: int = 500
    learning_rate: float = 0.03
    num_leaves: int = 15
    max_depth: int = 5
    min_child_samples: int = 30
    reg_lambda: float = 2.0
    colsample_bytree: float = 0.9
    random_state: int = 42
    minimum_train_samples_per_phase: int = 20
    minimum_validation_samples_per_phase: int = 10
    minimum_test_samples_per_phase: int = 10
    calibration_min_temperature: float = 0.25
    calibration_max_temperature: float = 4.0
    calibration_grid_points: int = 151
    calibration_bins: int = 10

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise Layer2TrainingError("model_id must be a non-empty string")
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise Layer2TrainingError("model_version must be a non-empty string")
        for name in (
            "n_estimators",
            "num_leaves",
            "max_depth",
            "min_child_samples",
            "random_state",
            "minimum_train_samples_per_phase",
            "minimum_validation_samples_per_phase",
            "minimum_test_samples_per_phase",
            "calibration_grid_points",
            "calibration_bins",
        ):
            value = getattr(self, name)
            minimum = 0 if name == "random_state" else 1
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise Layer2TrainingError(f"{name} must be an integer >= {minimum}")
        for name in (
            "learning_rate",
            "reg_lambda",
            "colsample_bytree",
            "calibration_min_temperature",
            "calibration_max_temperature",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise Layer2TrainingError(f"{name} must be a finite number")
            if not math.isfinite(value):
                raise Layer2TrainingError(f"{name} must be finite")
        if not 0 < self.learning_rate <= 1:
            raise Layer2TrainingError("learning_rate must be within (0, 1]")
        if self.reg_lambda < 0:
            raise Layer2TrainingError("reg_lambda must be non-negative")
        if not 0 < self.colsample_bytree <= 1:
            raise Layer2TrainingError("colsample_bytree must be within (0, 1]")
        if not 0 < self.calibration_min_temperature < self.calibration_max_temperature:
            raise Layer2TrainingError("calibration temperature bounds are invalid")
        if self.calibration_grid_points < 11:
            raise Layer2TrainingError("calibration_grid_points must be at least 11")
        if not 2 <= self.calibration_bins <= 100:
            raise Layer2TrainingError("calibration_bins must be between 2 and 100")


@dataclass(frozen=True, slots=True)
class Layer2TrainingResult:
    """Candidate artifact and immutable evaluation provenance."""

    artifact_bytes: bytes
    manifest: Layer2ModelManifest
    evaluation_report: Layer2EvaluationReport
    calibration_temperature: float


class Layer2HealthCheck(Protocol):
    def __call__(self) -> bool: ...


class Layer2DistributionShiftDetector(Protocol):
    def __call__(self, features: Layer2FeatureVector) -> bool: ...


def _canonical_digest(payload: object) -> str:
    serialized = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _sample_digest(samples: tuple[Layer2TrainingSample, ...]) -> str:
    return _canonical_digest([sample.model_dump(mode="json") for sample in samples])


def _report_payload(report: Layer2EvaluationReport) -> dict[str, object]:
    return {
        "symbol": report.symbol,
        "model_id": report.model_id,
        "model_version": report.model_version,
        "artifact_sha256": report.artifact_sha256,
        "label_method": report.label_method,
        "label_version": report.label_version,
        "label_policy_digest": report.label_policy_digest,
        "target_window_bars": report.target_window_bars,
        "sample_count": report.sample_count,
        "accuracy": str(report.accuracy),
        "macro_f1": str(report.macro_f1),
        "balanced_accuracy": str(report.balanced_accuracy),
        "multiclass_brier_score": str(report.multiclass_brier_score),
        "log_loss": str(report.log_loss),
        "expected_calibration_error": str(report.expected_calibration_error),
        "per_phase": {
            phase.value: {
                "support": metrics.support,
                "predicted_count": metrics.predicted_count,
                "precision": str(metrics.precision),
                "recall": str(metrics.recall),
                "f1": str(metrics.f1),
            }
            for phase, metrics in report.per_phase.items()
        },
        "confusion_matrix": {
            actual.value: {
                predicted.value: count
                for predicted, count in predicted_counts.items()
            }
            for actual, predicted_counts in report.confusion_matrix.items()
        },
    }


def _report_bytes(report: Layer2EvaluationReport) -> bytes:
    serialized = json.dumps(
        _report_payload(report),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return serialized.encode("utf-8")


def _report_digest(report: Layer2EvaluationReport) -> str:
    return hashlib.sha256(_report_bytes(report)).hexdigest()


def _phase_counts(samples: tuple[Layer2TrainingSample, ...]) -> Counter[MarketPhase]:
    return Counter(sample.label.phase for sample in samples)


def _validate_partition_support(
    samples: tuple[Layer2TrainingSample, ...],
    *,
    minimum_per_phase: int,
    partition_name: str,
) -> None:
    counts = _phase_counts(samples)
    missing = {
        phase.value: counts.get(phase, 0)
        for phase in MarketPhase
        if counts.get(phase, 0) < minimum_per_phase
    }
    if missing:
        raise Layer2TrainingError(
            f"{partition_name} partition lacks required phase support: {missing}"
        )


def _validate_split(split: Layer2DatasetSplit) -> tuple[str, ...]:
    if not isinstance(split, Layer2DatasetSplit):
        raise TypeError("split must be a Layer2DatasetSplit")
    all_samples = (*split.train, *split.validation, *split.test)
    if any(not isinstance(sample, Layer2TrainingSample) for sample in all_samples):
        raise TypeError("all partitions must contain Layer2TrainingSample instances")
    if (
        max(sample.label.target_end_time_utc for sample in split.train)
        >= min(sample.features.reference_time_utc for sample in split.validation)
        or max(sample.label.target_end_time_utc for sample in split.validation)
        >= min(sample.features.reference_time_utc for sample in split.test)
    ):
        raise Layer2TrainingError(
            "forward label windows must end before the next chronological partition"
        )
    symbols = {sample.features.symbol for sample in all_samples}
    schemas = {sample.features.schema_version for sample in all_samples}
    feature_sets = {sample.features.layer1_feature_set_version for sample in all_samples}
    label_methods = {
        (
            sample.label.method,
            sample.label.version,
            sample.label.target_window_bars,
            sample.label.label_policy_digest,
        )
        for sample in all_samples
    }
    if (
        len(symbols) != 1
        or len(schemas) != 1
        or len(feature_sets) != 1
        or len(label_methods) != 1
    ):
        raise Layer2TrainingError(
            "training partitions must share symbol, feature schema, Layer 1 feature set, label version, and forward horizon"
        )
    feature_order = tuple(sorted(split.train[0].features.values))
    expected = set(feature_order)
    if len(feature_order) != 63:
        raise Layer2TrainingError("Layer 2 v1 training requires exactly 63 features")
    if any(set(sample.features.values) != expected for sample in all_samples):
        raise Layer2TrainingError("training samples contain inconsistent feature identifiers")
    return feature_order


def _matrix(samples, feature_order, numpy):
    matrix = numpy.asarray(
        [
            [float(sample.features.values[key]) for key in feature_order]
            for sample in samples
        ],
        dtype=numpy.float64,
    )
    if matrix.ndim != 2 or matrix.shape[1] != len(feature_order):
        raise Layer2TrainingError("training matrix has an invalid shape")
    if not numpy.isfinite(matrix).all():
        raise Layer2TrainingError("training matrix contains non-finite values")
    return matrix


def _softmax_temperature(probabilities: tuple[float, ...], temperature: float) -> tuple[float, ...]:
    logits = tuple(math.log(max(value, 1e-15)) / temperature for value in probabilities)
    maximum = max(logits)
    exponentials = tuple(math.exp(value - maximum) for value in logits)
    total = sum(exponentials)
    return tuple(value / total for value in exponentials)


def _fit_temperature(
    probability_rows: tuple[tuple[float, ...], ...],
    labels: tuple[int, ...],
    *,
    minimum: float,
    maximum: float,
    grid_points: int,
) -> float:
    if not probability_rows or len(probability_rows) != len(labels):
        raise Layer2TrainingError("calibration probabilities and labels must be aligned")
    best_temperature = 1.0
    best_loss = math.inf
    log_min = math.log(minimum)
    log_max = math.log(maximum)
    for index in range(grid_points):
        temperature = math.exp(
            log_min + (log_max - log_min) * index / (grid_points - 1)
        )
        loss = 0.0
        for row, label in zip(probability_rows, labels, strict=True):
            calibrated = _softmax_temperature(row, temperature)
            loss -= math.log(max(calibrated[label], 1e-15))
        loss /= len(labels)
        if (loss, abs(math.log(temperature))) < (
            best_loss,
            abs(math.log(best_temperature)),
        ):
            best_loss = loss
            best_temperature = temperature
    tolerance = 1e-9
    if (
        best_temperature <= minimum * (1 + tolerance)
        or best_temperature >= maximum * (1 - tolerance)
    ):
        raise Layer2TrainingError(
            "temperature calibration optimum reached a search boundary; widen the grid or reject the candidate"
        )
    return best_temperature


def train_layer2_lightgbm(
    split: Layer2DatasetSplit,
    *,
    config: Layer2LightGBMConfig,
    clock: Callable[[], datetime] | None = None,
) -> Layer2TrainingResult:
    """Train one LightGBM candidate, calibrate on validation, and evaluate once on test.

    Test data is never used for fitting or calibration. This function returns
    candidate provenance only; shadow monitoring and explicit promotion remain
    separate lifecycle operations.
    """
    if not isinstance(config, Layer2LightGBMConfig):
        raise TypeError("config must be a Layer2LightGBMConfig")
    feature_order = _validate_split(split)
    _validate_partition_support(
        split.train,
        minimum_per_phase=config.minimum_train_samples_per_phase,
        partition_name="train",
    )
    _validate_partition_support(
        split.validation,
        minimum_per_phase=config.minimum_validation_samples_per_phase,
        partition_name="validation",
    )
    _validate_partition_support(
        split.test,
        minimum_per_phase=config.minimum_test_samples_per_phase,
        partition_name="test",
    )

    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError as exc:
        raise Layer2TrainingError(
            "LightGBM training requires the optional 'training' dependencies"
        ) from exc

    phases = tuple(MarketPhase)
    phase_to_index = {phase: index for index, phase in enumerate(phases)}
    train_matrix = _matrix(split.train, feature_order, np)
    validation_matrix = _matrix(split.validation, feature_order, np)
    test_matrix = _matrix(split.test, feature_order, np)
    train_labels = np.asarray(
        [phase_to_index[sample.label.phase] for sample in split.train],
        dtype=np.int32,
    )
    validation_labels = tuple(
        phase_to_index[sample.label.phase] for sample in split.validation
    )
    test_labels = tuple(phase_to_index[sample.label.phase] for sample in split.test)

    model = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=len(phases),
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        num_leaves=config.num_leaves,
        max_depth=config.max_depth,
        min_child_samples=config.min_child_samples,
        reg_lambda=config.reg_lambda,
        colsample_bytree=config.colsample_bytree,
        subsample=1.0,
        subsample_freq=0,
        random_state=config.random_state,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        verbosity=-1,
    )
    try:
        model.fit(
            train_matrix,
            train_labels,
            feature_name=list(feature_order),
        )
        validation_raw = model.predict_proba(validation_matrix)
        test_raw = model.predict_proba(test_matrix)
    except Exception as exc:
        raise Layer2TrainingError("LightGBM training or probability inference failed") from exc

    if tuple(int(value) for value in model.classes_) != tuple(range(len(phases))):
        raise Layer2TrainingError("LightGBM did not learn all six phases in canonical order")
    validation_rows = tuple(
        tuple(float(value) for value in row)
        for row in validation_raw
    )
    test_rows = tuple(
        tuple(float(value) for value in row)
        for row in test_raw
    )
    if any(
        len(row) != len(phases)
        or any(not math.isfinite(value) or value < 0 for value in row)
        or abs(sum(row) - 1.0) > 1e-6
        for row in (*validation_rows, *test_rows)
    ):
        raise Layer2TrainingError("LightGBM returned invalid multiclass probabilities")

    temperature = _fit_temperature(
        validation_rows,
        validation_labels,
        minimum=config.calibration_min_temperature,
        maximum=config.calibration_max_temperature,
        grid_points=config.calibration_grid_points,
    )
    train_digest = _sample_digest(split.train)
    validation_digest = _sample_digest(split.validation)
    test_digest = _sample_digest(split.test)
    calibration_digest = _canonical_digest(
        {
            "method": "temperature-scaling-grid-v1",
            "temperature": format(temperature, ".12g"),
            "validation_data_digest": validation_digest,
        }
    )
    calibration_version = f"temperature-v1-{calibration_digest[:16]}"
    config_payload = asdict(config)
    config_digest = _canonical_digest(config_payload)
    label_method, label_version = next(
        iter({(sample.label.method, sample.label.version) for sample in split.train})
    )
    label_policy_digest = split.train[0].label.label_policy_digest

    artifact_package = {
        "artifact_format_version": 1,
        "model_id": config.model_id,
        "model_version": config.model_version,
        "model": model,
        "feature_order": feature_order,
        "classes": tuple(phase.value for phase in phases),
        "temperature": temperature,
        "calibration_version": calibration_version,
        "feature_schema_version": split.train[0].features.schema_version,
        "layer1_feature_set_version": (
            split.train[0].features.layer1_feature_set_version
        ),
        "training_config": config_payload,
        "training_config_digest": config_digest,
        "label_method": label_method,
        "label_version": label_version,
        "label_policy_digest": label_policy_digest,
        "target_window_bars": split.train[0].label.target_window_bars,
        "training_data_digest": train_digest,
        "validation_data_digest": validation_digest,
        "test_data_digest": test_digest,
    }
    artifact_bytes = pickle.dumps(artifact_package, protocol=pickle.HIGHEST_PROTOCOL)
    artifact_digest = hashlib.sha256(artifact_bytes).hexdigest()

    evaluation_samples: list[Layer2EvaluationSample] = []
    for sample, raw_probabilities in zip(split.test, test_rows, strict=True):
        calibrated = _softmax_temperature(raw_probabilities, temperature)
        decimal_values = {
            phase: Decimal(str(calibrated[index]))
            for index, phase in enumerate(phases)
        }
        total = sum(decimal_values.values(), Decimal(0))
        normalized = {
            phase: value / total for phase, value in decimal_values.items()
        }
        prediction = Layer2PhasePrediction(
            symbol=sample.features.symbol,
            source_assessment_id=sample.features.source_assessment_id,
            feature_vector_id=sample.features.vector_id,
            reference_time_utc=sample.features.reference_time_utc,
            available_at_utc=sample.features.available_at_utc,
            model_family=ModelFamily.LIGHTGBM,
            model_id=config.model_id,
            model_version=config.model_version,
            artifact_sha256=artifact_digest,
            calibration_version=calibration_version,
            probabilities=normalized,
            model_disagreement=Decimal(0),
            model_healthy=True,
            distribution_shift_detected=False,
        )
        evaluation_samples.append(
            Layer2EvaluationSample(prediction=prediction, label=sample.label)
        )

    report = evaluate_layer2_predictions(
        evaluation_samples,
        calibration_bins=config.calibration_bins,
    )
    report_digest = _report_digest(report)
    training_end = max(
        sample.label.target_end_time_utc for sample in split.train
    )
    validation_start = min(
        sample.features.reference_time_utc for sample in split.validation
    )
    validation_end = max(
        sample.label.target_end_time_utc for sample in split.validation
    )
    test_start = min(sample.features.reference_time_utc for sample in split.test)
    test_end = max(sample.label.target_end_time_utc for sample in split.test)
    trained_at = (clock or (lambda: datetime.now(UTC)))()
    if trained_at.tzinfo is None or trained_at.utcoffset() is None:
        raise Layer2TrainingError("training clock must return a timezone-aware datetime")
    trained_at = trained_at.astimezone(UTC)
    if trained_at <= test_end:
        raise Layer2TrainingError("training timestamp must follow the complete test label window")

    manifest = Layer2ModelManifest(
        model_family=ModelFamily.LIGHTGBM,
        model_id=config.model_id,
        model_version=config.model_version,
        artifact_sha256=artifact_digest,
        feature_schema_version=split.train[0].features.schema_version,
        feature_count=len(feature_order),
        layer1_feature_set_version=split.train[0].features.layer1_feature_set_version,
        label_method=label_method,
        label_version=label_version,
        label_policy_digest=split.train[0].label.label_policy_digest,
        target_window_bars=split.train[0].label.target_window_bars,
        calibration_version=calibration_version,
        training_data_digest=train_digest,
        validation_data_digest=validation_digest,
        test_data_digest=test_digest,
        evaluation_report_digest=report_digest,
        training_config_digest=config_digest,
        training_sample_count=len(split.train),
        validation_sample_count=len(split.validation),
        test_sample_count=len(split.test),
        training_end_time_utc=training_end,
        validation_start_time_utc=validation_start,
        validation_end_time_utc=validation_end,
        test_start_time_utc=test_start,
        test_end_time_utc=test_end,
        trained_at_utc=trained_at,
        state=Layer2ModelState.CANDIDATE,
        classes=phases,
    )
    return Layer2TrainingResult(
        artifact_bytes=artifact_bytes,
        manifest=manifest,
        evaluation_report=report,
        calibration_temperature=temperature,
    )


class Layer2LightGBMPredictor:
    """Validated artifact adapter; missing health/drift monitors fail closed."""

    def __init__(
        self,
        *,
        manifest: Layer2ModelManifest,
        model,
        feature_order: tuple[str, ...],
        temperature: float,
        health_check: Layer2HealthCheck | None,
        shift_detector: Layer2DistributionShiftDetector | None,
    ) -> None:
        if not isinstance(manifest, Layer2ModelManifest):
            raise TypeError("manifest must be a Layer2ModelManifest")
        if manifest.model_family is not ModelFamily.LIGHTGBM:
            raise Layer2TrainingError("manifest is not a LightGBM model")
        if not callable(getattr(model, "predict_proba", None)):
            raise Layer2TrainingError("model must expose predict_proba")
        if (
            not isinstance(feature_order, tuple)
            or len(feature_order) != manifest.feature_count
            or len(set(feature_order)) != manifest.feature_count
            or any(not isinstance(key, str) or not key for key in feature_order)
        ):
            raise Layer2TrainingError("feature order does not match the model manifest")
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(temperature)
            or temperature <= 0
        ):
            raise Layer2TrainingError("calibration temperature must be finite and positive")
        if health_check is not None and not callable(health_check):
            raise TypeError("health_check must be callable or None")
        if shift_detector is not None and not callable(shift_detector):
            raise TypeError("shift_detector must be callable or None")
        if tuple(
            int(value) for value in getattr(model, "classes_", ())
        ) != tuple(range(len(MarketPhase))):
            raise Layer2TrainingError("model class order is incompatible with Layer 2")
        self.manifest = manifest
        self._model = model
        self._feature_order = feature_order
        self._temperature = float(temperature)
        self._health_check = health_check
        self._shift_detector = shift_detector

    def predict(self, features: Layer2FeatureVector) -> Layer2PhasePrediction:
        if not isinstance(features, Layer2FeatureVector):
            raise TypeError("features must be a Layer2FeatureVector")
        if (
            features.schema_version != self.manifest.feature_schema_version
            or features.layer1_feature_set_version
            != self.manifest.layer1_feature_set_version
            or set(features.values) != set(self._feature_order)
        ):
            raise Layer2TrainingError("feature vector does not match the loaded LightGBM artifact")
        row = [[float(features.values[key]) for key in self._feature_order]]
        try:
            raw = self._model.predict_proba(row)[0]
            raw_probabilities = tuple(float(value) for value in raw)
        except Exception as exc:
            raise Layer2TrainingError("LightGBM inference failed") from exc
        if (
            len(raw_probabilities) != len(MarketPhase)
            or any(not math.isfinite(value) or value < 0 for value in raw_probabilities)
            or abs(sum(raw_probabilities) - 1.0) > 1e-6
        ):
            raise Layer2TrainingError("LightGBM returned invalid phase probabilities")
        calibrated = _softmax_temperature(raw_probabilities, self._temperature)
        probabilities = {
            phase: Decimal(str(calibrated[index]))
            for index, phase in enumerate(MarketPhase)
        }
        total = sum(probabilities.values(), Decimal(0))
        probabilities = {
            phase: value / total for phase, value in probabilities.items()
        }

        model_healthy = False
        distribution_shift = True
        if self._health_check is not None:
            try:
                model_healthy = self._health_check() is True
            except Exception:  # noqa: BLE001 - monitor failures must fail closed
                model_healthy = False
        if self._shift_detector is not None:
            try:
                distribution_shift = self._shift_detector(features) is True
            except Exception:  # noqa: BLE001 - monitor failures must fail closed
                distribution_shift = True

        return Layer2PhasePrediction(
            symbol=features.symbol,
            source_assessment_id=features.source_assessment_id,
            feature_vector_id=features.vector_id,
            reference_time_utc=features.reference_time_utc,
            available_at_utc=features.available_at_utc,
            model_family=ModelFamily.LIGHTGBM,
            model_id=self.manifest.model_id,
            model_version=self.manifest.model_version,
            artifact_sha256=self.manifest.artifact_sha256,
            calibration_version=self.manifest.calibration_version,
            probabilities=probabilities,
            model_disagreement=Decimal(0),
            model_healthy=model_healthy,
            distribution_shift_detected=distribution_shift,
        )


def load_layer2_lightgbm_predictor(
    manifest: Layer2ModelManifest,
    *,
    artifact_store: Layer2LocalArtifactStore,
    health_check: Layer2HealthCheck | None = None,
    shift_detector: Layer2DistributionShiftDetector | None = None,
) -> Layer2LightGBMPredictor:
    """Load only digest-matching LightGBM artifacts from the trusted local store."""
    if not isinstance(manifest, Layer2ModelManifest):
        raise TypeError("manifest must be a Layer2ModelManifest")
    if manifest.model_family is not ModelFamily.LIGHTGBM:
        raise Layer2TrainingError("manifest is not a LightGBM model")
    if not isinstance(artifact_store, Layer2LocalArtifactStore):
        raise TypeError("artifact_store must be a Layer2LocalArtifactStore")
    load_layer2_evaluation_report(manifest, artifact_store=artifact_store)
    artifact_bytes = artifact_store.get(manifest.artifact_sha256)
    try:
        package = pickle.loads(artifact_bytes)
    except Exception as exc:
        raise Layer2TrainingError("stored LightGBM artifact could not be deserialized") from exc
    if not isinstance(package, dict) or package.get("artifact_format_version") != 1:
        raise Layer2TrainingError("unsupported LightGBM artifact format")
    feature_order = tuple(package.get("feature_order", ()))
    temperature = package.get("temperature")
    training_config = package.get("training_config")
    if not isinstance(training_config, dict) or _canonical_digest(training_config) != (
        manifest.training_config_digest
    ):
        raise Layer2TrainingError("artifact training configuration digest does not match manifest")
    if (
        package.get("model_id") != manifest.model_id
        or package.get("model_version") != manifest.model_version
        or package.get("training_config_digest") != manifest.training_config_digest
        or package.get("label_method") != manifest.label_method
        or package.get("label_version") != manifest.label_version
        or package.get("label_policy_digest") != manifest.label_policy_digest
        or package.get("target_window_bars") != manifest.target_window_bars
        or package.get("training_data_digest") != manifest.training_data_digest
        or package.get("validation_data_digest") != manifest.validation_data_digest
        or package.get("test_data_digest") != manifest.test_data_digest
        or len(feature_order) != manifest.feature_count
        or len(set(feature_order)) != manifest.feature_count
        or any(not isinstance(key, str) or not key for key in feature_order)
        or package.get("classes") != tuple(phase.value for phase in MarketPhase)
        or package.get("feature_schema_version") != manifest.feature_schema_version
        or package.get("layer1_feature_set_version")
        != manifest.layer1_feature_set_version
        or package.get("calibration_version") != manifest.calibration_version
        or isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise Layer2TrainingError("artifact metadata does not match its model manifest")
    model = package.get("model")
    if not callable(getattr(model, "predict_proba", None)):
        raise Layer2TrainingError("artifact does not contain a probability-capable model")
    if tuple(int(value) for value in model.classes_) != tuple(range(len(MarketPhase))):
        raise Layer2TrainingError("artifact class order is incompatible with Layer 2")
    return Layer2LightGBMPredictor(
        manifest=manifest,
        model=model,
        feature_order=feature_order,
        temperature=float(temperature),
        health_check=health_check,
        shift_detector=shift_detector,
    )



def load_layer2_evaluation_report(
    manifest: Layer2ModelManifest,
    *,
    artifact_store: Layer2LocalArtifactStore,
) -> dict[str, object]:
    """Load the immutable test report referenced by a registered model manifest."""
    if not isinstance(manifest, Layer2ModelManifest):
        raise TypeError("manifest must be a Layer2ModelManifest")
    if not isinstance(artifact_store, Layer2LocalArtifactStore):
        raise TypeError("artifact_store must be a Layer2LocalArtifactStore")
    report_bytes = artifact_store.get(manifest.evaluation_report_digest)
    try:
        report = json.loads(report_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Layer2TrainingError("stored evaluation report is not valid JSON") from exc
    if (
        not isinstance(report, dict)
        or report.get("model_id") != manifest.model_id
        or report.get("model_version") != manifest.model_version
        or report.get("artifact_sha256") != manifest.artifact_sha256
        or report.get("label_method") != manifest.label_method
        or report.get("label_version") != manifest.label_version
        or report.get("label_policy_digest") != manifest.label_policy_digest
        or report.get("target_window_bars") != manifest.target_window_bars
        or report.get("sample_count") != manifest.test_sample_count
    ):
        raise Layer2TrainingError("evaluation report provenance does not match manifest")
    return report


def register_layer2_training_result(
    result: Layer2TrainingResult,
    *,
    artifact_store: Layer2LocalArtifactStore,
    manifest_store: Layer2ModelManifestStore,
) -> tuple[str, str]:
    """Persist verified artifact bytes before registering its candidate manifest."""
    if not isinstance(result, Layer2TrainingResult):
        raise TypeError("result must be a Layer2TrainingResult")
    if not isinstance(artifact_store, Layer2LocalArtifactStore):
        raise TypeError("artifact_store must be a Layer2LocalArtifactStore")
    if not isinstance(manifest_store, Layer2ModelManifestStore):
        raise TypeError("manifest_store must be a Layer2ModelManifestStore")
    manifest = result.manifest
    report = result.evaluation_report
    if (
        manifest.state is not Layer2ModelState.CANDIDATE
        or manifest.model_family is not ModelFamily.LIGHTGBM
        or _report_digest(report) != manifest.evaluation_report_digest
        or report.artifact_sha256 != manifest.artifact_sha256
        or report.label_policy_digest != manifest.label_policy_digest
        or report.target_window_bars != manifest.target_window_bars
        or report.label_version != manifest.label_version
    ):
        raise Layer2TrainingError(
            "training result report and candidate manifest provenance do not match"
        )
    report_bytes = _report_bytes(report)
    report_digest = artifact_store.put(
        report_bytes,
        expected_sha256=manifest.evaluation_report_digest,
    )
    artifact_digest = artifact_store.put(
        result.artifact_bytes,
        expected_sha256=result.manifest.artifact_sha256,
    )
    manifest_status = manifest_store.register(result.manifest)
    if report_digest != manifest.evaluation_report_digest:
        raise Layer2TrainingError("evaluation report digest changed during registration")
    return artifact_digest, manifest_status
