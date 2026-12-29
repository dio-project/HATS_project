"""Versioned Layer 2 model artifact manifest and compatibility checks."""
from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hats_api.layer1.contracts import ModelFamily
from hats_api.layer2.contracts import (
    Layer2FeatureVector,
    Layer2PhasePrediction,
    MarketPhase,
)


class Layer2ModelCompatibilityError(ValueError):
    """Model artifact and live feature/prediction contracts are incompatible."""


class Layer2ModelState(StrEnum):
    CANDIDATE = "candidate"
    SHADOW = "shadow"
    APPROVED = "approved"
    RETIRED = "retired"


class Layer2ModelManifest(BaseModel):
    """Auditable provenance required to load and publish a Layer 2 model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_version: Literal[1] = 1
    model_family: ModelFamily
    model_id: str = Field(min_length=1, max_length=100)
    model_version: str = Field(min_length=1, max_length=100)
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    feature_schema_version: str = Field(min_length=1, max_length=40)
    feature_count: int
    layer1_feature_set_version: str = Field(min_length=1, max_length=40)
    label_method: str = Field(min_length=1, max_length=80)
    label_version: str = Field(min_length=1, max_length=40)
    label_policy_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_window_bars: int = Field(ge=2)
    calibration_version: str = Field(min_length=1, max_length=100)
    training_data_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    validation_data_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    test_data_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    evaluation_report_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_config_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_sample_count: int
    validation_sample_count: int
    test_sample_count: int
    training_end_time_utc: datetime
    validation_start_time_utc: datetime
    validation_end_time_utc: datetime
    test_start_time_utc: datetime
    test_end_time_utc: datetime
    trained_at_utc: datetime
    state: Layer2ModelState
    shadow_started_at_utc: datetime | None = None
    shadow_ended_at_utc: datetime | None = None
    shadow_sample_count: int | None = None
    shadow_evaluation_digest: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    approved_at_utc: datetime | None = None
    classes: tuple[MarketPhase, ...]

    @field_validator(
        "training_end_time_utc",
        "validation_start_time_utc",
        "validation_end_time_utc",
        "test_start_time_utc",
        "test_end_time_utc",
        "trained_at_utc",
        "shadow_started_at_utc",
        "shadow_ended_at_utc",
        "approved_at_utc",
    )
    @classmethod
    def normalize_timestamps(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("model manifest timestamps must be timezone-aware")
        return value.astimezone(UTC)

    @field_validator("training_sample_count", "validation_sample_count", "test_sample_count")
    @classmethod
    def validate_sample_counts(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("model manifest sample counts must be positive integers")
        return value

    @field_validator("shadow_sample_count")
    @classmethod
    def validate_shadow_sample_count(cls, value: int | None) -> int | None:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError("shadow_sample_count must be a positive integer")
        return value

    @field_validator("target_window_bars")
    @classmethod
    def validate_target_window_bars(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError("target_window_bars must be an integer of at least two")
        return value

    @field_validator("feature_count")
    @classmethod
    def validate_feature_count(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value != 63:
            raise ValueError("Layer 2 v1 models must declare exactly 63 input features")
        return value

    @model_validator(mode="after")
    def validate_lifecycle_and_time(self) -> Layer2ModelManifest:
        if self.feature_schema_version != "layer2-l1-context-v1":
            raise ValueError("unsupported Layer 2 feature schema version")
        if set(self.classes) != set(MarketPhase) or len(self.classes) != len(MarketPhase):
            raise ValueError("model manifest must declare all six phases exactly once")
        if not (
            self.training_end_time_utc
            < self.validation_start_time_utc
            <= self.validation_end_time_utc
            < self.test_start_time_utc
            <= self.test_end_time_utc
            < self.trained_at_utc
        ):
            raise ValueError("model dataset and training timestamps must be strictly chronological")
        shadow_fields = (
            self.shadow_started_at_utc,
            self.shadow_ended_at_utc,
            self.shadow_sample_count,
            self.shadow_evaluation_digest,
        )
        if self.state is Layer2ModelState.CANDIDATE:
            if any(value is not None for value in shadow_fields) or self.approved_at_utc is not None:
                raise ValueError("candidate models cannot declare shadow or approval evidence")
        elif self.state is Layer2ModelState.SHADOW:
            if (
                self.shadow_started_at_utc is None
                or self.shadow_started_at_utc < self.trained_at_utc
                or any(value is not None for value in shadow_fields[1:])
                or self.approved_at_utc is not None
            ):
                raise ValueError("shadow models require a start timestamp and no approval evidence")
        elif self.state is Layer2ModelState.APPROVED:
            if (
                self.shadow_started_at_utc is None
                or self.shadow_ended_at_utc is None
                or self.shadow_sample_count is None
                or self.shadow_evaluation_digest is None
                or self.approved_at_utc is None
                or self.shadow_started_at_utc < self.trained_at_utc
                or self.shadow_ended_at_utc < self.shadow_started_at_utc
                or self.approved_at_utc < self.shadow_ended_at_utc
            ):
                raise ValueError(
                    "approved models require completed shadow evidence and a later approval timestamp"
                )
        else:
            if self.approved_at_utc is not None:
                raise ValueError("retired models cannot declare an approval timestamp")
            if self.shadow_ended_at_utc is not None and (
                self.shadow_started_at_utc is None
                or self.shadow_sample_count is None
                or self.shadow_evaluation_digest is None
            ):
                raise ValueError("retired shadow evidence must be complete")
            if self.shadow_ended_at_utc is None and (
                self.shadow_sample_count is not None
                or self.shadow_evaluation_digest is not None
            ):
                raise ValueError("retired shadow evidence cannot be partial")
            if self.shadow_started_at_utc is None and any(
                value is not None for value in shadow_fields[1:]
            ):
                raise ValueError("retired model shadow evidence is incomplete")
        return self


def validate_layer2_model_compatibility(
    manifest: Layer2ModelManifest,
    features: Layer2FeatureVector,
    prediction: Layer2PhasePrediction | None = None,
    *,
    allow_shadow: bool = False,
) -> None:
    """Reject model lifecycle, schema, provenance, or prediction mismatches."""
    if not isinstance(manifest, Layer2ModelManifest):
        raise TypeError("manifest must be a Layer2ModelManifest")
    if not isinstance(features, Layer2FeatureVector):
        raise TypeError("features must be a Layer2FeatureVector")
    if not isinstance(allow_shadow, bool):
        raise TypeError("allow_shadow must be boolean")
    allowed_states = {Layer2ModelState.APPROVED}
    if allow_shadow:
        allowed_states.add(Layer2ModelState.SHADOW)
    if manifest.state not in allowed_states:
        raise Layer2ModelCompatibilityError(
            f"model state {manifest.state.value} is not enabled for this inference mode"
        )
    if features.schema_version != manifest.feature_schema_version:
        raise Layer2ModelCompatibilityError("feature schema version does not match model manifest")
    if features.layer1_feature_set_version != manifest.layer1_feature_set_version:
        raise Layer2ModelCompatibilityError(
            "Layer 1 feature-set version does not match model manifest"
        )
    if len(features.values) != manifest.feature_count:
        raise Layer2ModelCompatibilityError("feature count does not match model manifest")
    if prediction is None:
        return
    if not isinstance(prediction, Layer2PhasePrediction):
        raise TypeError("prediction must be a Layer2PhasePrediction")
    if (
        prediction.model_family is not manifest.model_family
        or prediction.model_id != manifest.model_id
        or prediction.model_version != manifest.model_version
        or prediction.artifact_sha256 != manifest.artifact_sha256
        or prediction.calibration_version != manifest.calibration_version
    ):
        raise Layer2ModelCompatibilityError(
            "prediction model identity does not match the loaded artifact manifest"
        )
    if (
        prediction.feature_vector_id != features.vector_id
        or prediction.source_assessment_id != features.source_assessment_id
        or prediction.symbol != features.symbol
        or prediction.reference_time_utc != features.reference_time_utc
    ):
        raise Layer2ModelCompatibilityError(
            "prediction provenance does not match the supplied feature vector"
        )
