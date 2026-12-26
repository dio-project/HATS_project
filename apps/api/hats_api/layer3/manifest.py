"""Versioned Layer 3 model artifact compatibility and lifecycle contract."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hats_api.layer1.contracts import ModelFamily
from hats_api.layer3.contracts import (
    Layer3FeatureVector,
    Layer3ModelError,
    Layer3ModelState,
    Layer3Prediction,
    Layer3Side,
)


class Layer3ModelCompatibilityError(Layer3ModelError):
    """Layer 3 model artifact is not eligible for the supplied feature context."""


class Layer3ModelManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: Literal[1] = 1
    model_family: ModelFamily
    model_id: str = Field(min_length=1, max_length=100)
    model_version: str = Field(min_length=1, max_length=100)
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    feature_schema_version: str = "layer3-entry-v1"
    feature_count: int
    layer1_feature_set_version: str = Field(min_length=1, max_length=40)
    label_method: str = Field(min_length=1, max_length=80)
    label_version: str = Field(min_length=1, max_length=40)
    calibration_version: str = Field(min_length=1, max_length=100)
    cost_model_version: str = Field(min_length=1, max_length=100)
    training_data_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    validation_data_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    test_data_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    evaluation_report_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_sample_count: int
    validation_sample_count: int
    test_sample_count: int
    training_end_time_utc: datetime
    validation_start_time_utc: datetime
    validation_end_time_utc: datetime
    test_start_time_utc: datetime
    test_end_time_utc: datetime
    trained_at_utc: datetime
    state: Layer3ModelState
    approved_at_utc: datetime | None = None
    classes: tuple[Layer3Side, ...]

    @field_validator(
        "training_end_time_utc",
        "validation_start_time_utc",
        "validation_end_time_utc",
        "test_start_time_utc",
        "test_end_time_utc",
        "trained_at_utc",
        "approved_at_utc",
    )
    @classmethod
    def normalize_timestamps(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("manifest timestamps must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("feature_count")
    @classmethod
    def validate_feature_count(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value != 84:
            raise ValueError("Layer 3 v1 models must declare exactly 84 features")
        return value

    @field_validator("training_sample_count", "validation_sample_count", "test_sample_count")
    @classmethod
    def validate_sample_counts(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("manifest sample counts must be positive integers")
        return value

    @model_validator(mode="after")
    def validate_manifest(self) -> Layer3ModelManifest:
        if self.feature_schema_version != "layer3-entry-v1":
            raise ValueError("unsupported Layer 3 feature schema")
        if set(self.classes) != set(Layer3Side) or len(self.classes) != len(Layer3Side):
            raise ValueError("manifest must declare BUY, SELL, and ABSTAIN exactly once")
        if not (
            self.training_end_time_utc
            < self.validation_start_time_utc
            <= self.validation_end_time_utc
            < self.test_start_time_utc
            <= self.test_end_time_utc
            < self.trained_at_utc
        ):
            raise ValueError("model data windows must be strictly chronological")
        if self.state is Layer3ModelState.APPROVED:
            if self.approved_at_utc is None or self.approved_at_utc < self.trained_at_utc:
                raise ValueError("approved models require approval after training")
        elif self.approved_at_utc is not None:
            raise ValueError("only approved models may declare approved_at_utc")
        return self


def validate_layer3_model_compatibility(
    manifest: Layer3ModelManifest,
    features: Layer3FeatureVector,
    prediction: Layer3Prediction | None = None,
    *,
    allow_shadow: bool = False,
) -> None:
    if not isinstance(manifest, Layer3ModelManifest):
        raise TypeError("manifest must be a Layer3ModelManifest")
    if not isinstance(features, Layer3FeatureVector):
        raise TypeError("features must be a Layer3FeatureVector")
    if not isinstance(allow_shadow, bool):
        raise TypeError("allow_shadow must be boolean")
    allowed_states = {Layer3ModelState.APPROVED}
    if allow_shadow:
        allowed_states.add(Layer3ModelState.SHADOW)
    if manifest.state not in allowed_states:
        raise Layer3ModelCompatibilityError(
            f"model state {manifest.state.value} is not enabled for this inference mode"
        )
    if (
        features.schema_version != manifest.feature_schema_version
        or len(features.values) != manifest.feature_count
    ):
        raise Layer3ModelCompatibilityError("feature schema does not match model manifest")
    if features.layer1_feature_set_version != manifest.layer1_feature_set_version:
        raise Layer3ModelCompatibilityError("Layer 1 feature-set version mismatch")
    if prediction is None:
        return
    if not isinstance(prediction, Layer3Prediction):
        raise TypeError("prediction must be a Layer3Prediction")
    if (
        prediction.model_family is not manifest.model_family
        or prediction.model_id != manifest.model_id
        or prediction.model_version != manifest.model_version
        or prediction.artifact_sha256 != manifest.artifact_sha256
        or prediction.calibration_version != manifest.calibration_version
        or prediction.cost_model_version != manifest.cost_model_version
    ):
        raise Layer3ModelCompatibilityError("prediction model identity mismatch")
    if (
        prediction.feature_vector_id != features.vector_id
        or prediction.source_assessment_id != features.source_assessment_id
        or prediction.layer2_decision_id != features.layer2_decision_id
        or prediction.symbol != features.symbol
        or prediction.reference_time_utc != features.reference_time_utc
    ):
        raise Layer3ModelCompatibilityError("prediction provenance mismatch")
