"""Approved CatBoost artifact adapter for Layer 2 phase serving."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any

from hats_api.layer2.inference import PhaseInferenceError
from hats_api.layer2.model_contract import PHASE_FEATURES
from hats_api.layer2.training import PHASE_LABELS


class CatBoostPhaseModelAdapter:
    """Load only approved, checksum-verified candidate artifacts."""

    def __init__(
        self,
        model: Any,
        *,
        model_id: str,
        model_version: str,
        artifact_sha256: str,
        temperature: float,
        class_order: tuple[str, ...],
    ) -> None:
        if not model_id or not model_version:
            raise PhaseInferenceError("CatBoost artifact identity is incomplete")
        if not isinstance(artifact_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", artifact_sha256
        ):
            raise PhaseInferenceError("CatBoost artifact digest is invalid")
        if not math.isfinite(temperature) or temperature <= 0:
            raise PhaseInferenceError("CatBoost calibration temperature is invalid")
        if set(class_order) != set(PHASE_LABELS) or len(class_order) != len(PHASE_LABELS):
            raise PhaseInferenceError("CatBoost class order does not match phase labels")
        self._model = model
        self._model_id = model_id
        self._model_version = model_version
        self._artifact_sha256 = artifact_sha256
        self._temperature = temperature
        self._class_order = class_order
        self.approved = True

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def model_version(self) -> str:
        return self._model_version

    @property
    def artifact_sha256(self) -> str:
        return self._artifact_sha256

    @classmethod
    def load(cls, artifact_path: str | Path) -> CatBoostPhaseModelAdapter:
        artifact = Path(artifact_path).expanduser().resolve()
        metadata_path = artifact.with_suffix(artifact.suffix + ".json")
        if not artifact.is_file() or not metadata_path.is_file():
            raise PhaseInferenceError("CatBoost artifact or metadata file is missing")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("status") != "approved":
                raise PhaseInferenceError("CatBoost candidate artifact is not approved for serving")
            if metadata.get("model_family") != "catboost":
                raise PhaseInferenceError("artifact model family is not CatBoost")
            if metadata.get("schema_version") != 1:
                raise PhaseInferenceError("unsupported CatBoost artifact metadata schema")
            if metadata.get("feature_names") != list(PHASE_FEATURES):
                raise PhaseInferenceError("CatBoost feature schema is incompatible")
            if metadata.get("phase_labels") != list(PHASE_LABELS):
                raise PhaseInferenceError("CatBoost phase labels are incompatible")
            if metadata.get("feature_set_version") != "core-v1":
                raise PhaseInferenceError("CatBoost feature set version is incompatible")
            if metadata.get("feature_schema_version") != 1:
                raise PhaseInferenceError("CatBoost feature schema version is incompatible")
            artifact_digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
            if artifact_digest != metadata.get("artifact_sha256"):
                raise PhaseInferenceError("CatBoost artifact checksum does not match metadata")
            approved_digest = os.environ.get("HATS_LAYER2_APPROVED_ARTIFACT_SHA256", "")
            if approved_digest != artifact_digest:
                raise PhaseInferenceError(
                    "CatBoost artifact digest is not present in the deployment approval allowlist"
                )
            temperature = float(metadata["calibration_temperature"])
            class_order = tuple(metadata["model_class_order"])
            from catboost import CatBoostClassifier
            model = CatBoostClassifier()
            model.load_model(str(artifact))
            actual_class_order = tuple(str(value) for value in model.classes_)
            if actual_class_order != class_order:
                raise PhaseInferenceError("CatBoost model class order does not match metadata")
            return cls(
                model,
                model_id=str(metadata["model_id"]),
                model_version=str(metadata["model_version"]),
                artifact_sha256=artifact_digest,
                temperature=temperature,
                class_order=class_order,
            )
        except PhaseInferenceError:
            raise
        except (ImportError, KeyError, TypeError, ValueError, OSError, json.JSONDecodeError) as exc:
            raise PhaseInferenceError("failed to load approved CatBoost phase artifact") from exc

    def predict_calibrated_proba(
        self,
        features: Mapping[str, Decimal],
    ) -> dict[str, Decimal]:
        if set(features) != set(PHASE_FEATURES):
            raise PhaseInferenceError("phase feature vector does not match the artifact schema")
        values: list[float] = []
        for name in PHASE_FEATURES:
            value = features[name]
            if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
                raise PhaseInferenceError(f"feature {name} must be Decimal")
            if not value.is_finite():
                raise PhaseInferenceError(f"feature {name} must be finite")
            converted = float(value)
            if not math.isfinite(converted):
                raise PhaseInferenceError(f"feature {name} overflows estimator float range")
            values.append(converted)
        try:
            raw_rows = self._model.predict_proba([values])
            raw = raw_rows[0]
            by_label = {
                label: float(raw[self._class_order.index(label)])
                for label in PHASE_LABELS
            }
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in by_label.values()):
                raise PhaseInferenceError("CatBoost returned invalid probabilities")
            logits = {
                label: math.log(max(value, 1e-15)) / self._temperature
                for label, value in by_label.items()
            }
            maximum = max(logits.values())
            exponentials = {
                label: math.exp(value - maximum) for label, value in logits.items()
            }
            total = sum(exponentials.values())
            return {
                label: Decimal(str(value / total))
                for label, value in exponentials.items()
            }
        except PhaseInferenceError:
            raise
        except Exception as exc:
            raise PhaseInferenceError("CatBoost probability inference failed") from exc
