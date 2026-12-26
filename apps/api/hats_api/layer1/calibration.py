"""Approved temperature-scaling artifacts for calibrated model probabilities."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, DecimalException, localcontext
from enum import StrEnum
from types import MappingProxyType

from hats_api.layer1.contracts import (
    Layer1Timeframe,
    MarketDimension,
    ModelFamily,
)
from hats_api.layer1.ensemble import (
    DIMENSION_CLASS_LABELS,
    CalibrationStatus,
    ModelPrediction,
)


class CalibrationError(ValueError):
    """Raised when calibration artifacts or raw model outputs are invalid."""


class CalibrationInputKind(StrEnum):
    LOGITS = "logits"
    PROBABILITIES = "probabilities"


class CalibrationArtifactStatus(StrEnum):
    CANDIDATE = "candidate"
    APPROVED = "approved"
    RETIRED = "retired"


@dataclass(frozen=True, slots=True)
class TemperatureCalibrationArtifact:
    """Versioned temperature scaler fitted and validated on chronological data."""

    calibration_version: str
    model_family: ModelFamily
    model_id: str
    dimension: MarketDimension
    timeframe: Layer1Timeframe
    temperature: Decimal
    input_kind: CalibrationInputKind
    fit_dataset_version: str
    fit_reference_start_utc: datetime
    fit_reference_end_utc: datetime
    status: CalibrationArtifactStatus = CalibrationArtifactStatus.CANDIDATE
    validation_dataset_version: str | None = None
    validation_reference_start_utc: datetime | None = None
    validation_reference_end_utc: datetime | None = None

    def __post_init__(self) -> None:
        for field in ("calibration_version", "model_id", "fit_dataset_version"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise CalibrationError(f"{field} must be a non-empty string")
            object.__setattr__(self, field, value.strip())
        if not isinstance(self.model_family, ModelFamily):
            raise CalibrationError("model_family must be a ModelFamily")
        if not isinstance(self.dimension, MarketDimension):
            raise CalibrationError("dimension must be a MarketDimension")
        if not isinstance(self.timeframe, Layer1Timeframe):
            raise CalibrationError("timeframe must be a Layer1Timeframe")
        if not isinstance(self.input_kind, CalibrationInputKind):
            raise CalibrationError("input_kind must be a CalibrationInputKind")
        if not isinstance(self.status, CalibrationArtifactStatus):
            raise CalibrationError("status must be a CalibrationArtifactStatus")
        if (
            isinstance(self.temperature, (bool, float))
            or not isinstance(self.temperature, Decimal)
            or not self.temperature.is_finite()
            or self.temperature <= 0
        ):
            raise CalibrationError("temperature must be a finite positive Decimal")

        start = _utc(self.fit_reference_start_utc, "fit reference start")
        end = _utc(self.fit_reference_end_utc, "fit reference end")
        if end <= start:
            raise CalibrationError("fit reference end must follow fit reference start")
        object.__setattr__(self, "fit_reference_start_utc", start)
        object.__setattr__(self, "fit_reference_end_utc", end)

        if self.validation_dataset_version is not None:
            if not isinstance(self.validation_dataset_version, str) or not self.validation_dataset_version.strip():
                raise CalibrationError("validation dataset version must be non-empty")
            object.__setattr__(
                self,
                "validation_dataset_version",
                self.validation_dataset_version.strip(),
            )
        if (
            self.validation_dataset_version is not None
            and self.validation_dataset_version == self.fit_dataset_version
        ):
            raise CalibrationError(
                "fit and validation dataset versions must be distinct"
            )

        if (self.validation_reference_start_utc is None) != (
            self.validation_reference_end_utc is None
        ):
            raise CalibrationError(
                "validation reference start and end must both be present or absent"
            )
        if self.validation_reference_start_utc is not None:
            validation_start = _utc(
                self.validation_reference_start_utc,
                "validation reference start",
            )
            validation_end = _utc(
                self.validation_reference_end_utc,
                "validation reference end",
            )
            if validation_end <= validation_start:
                raise CalibrationError(
                    "validation reference end must follow validation reference start"
                )
            if validation_start <= end:
                raise CalibrationError(
                    "validation reference range must begin strictly after the fit range"
                )
            object.__setattr__(self, "validation_reference_start_utc", validation_start)
            object.__setattr__(self, "validation_reference_end_utc", validation_end)

        if self.status is CalibrationArtifactStatus.APPROVED and (
            self.validation_dataset_version is None
            or self.validation_reference_start_utc is None
            or self.validation_reference_end_utc is None
        ):
            raise CalibrationError(
                "approved calibration requires a validation dataset version and independent chronological validation range"
            )


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise CalibrationError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _validate_scores(
    scores: Mapping[str, Decimal],
    artifact: TemperatureCalibrationArtifact,
) -> dict[str, Decimal]:
    if not isinstance(scores, Mapping):
        raise CalibrationError("scores must be a class-to-Decimal mapping")
    values = dict(scores)
    expected = set(DIMENSION_CLASS_LABELS[artifact.dimension])
    if set(values) != expected:
        raise CalibrationError("scores must contain every target class exactly")
    for label, score in values.items():
        if isinstance(score, (bool, float)) or not isinstance(score, Decimal):
            raise CalibrationError(f"score for {label} must be Decimal")
        if not score.is_finite():
            raise CalibrationError(f"score for {label} must be finite")
    if artifact.input_kind is CalibrationInputKind.PROBABILITIES:
        if any(not Decimal(0) <= value <= Decimal(1) for value in values.values()):
            raise CalibrationError("input probabilities must be within [0, 1]")
        if abs(sum(values.values(), Decimal(0)) - Decimal(1)) > Decimal("0.000001"):
            raise CalibrationError("input probabilities must sum to one")
    return values


def _temperature_scaled_probabilities(
    scores: Mapping[str, Decimal],
    artifact: TemperatureCalibrationArtifact,
) -> dict[str, Decimal]:
    labels = DIMENSION_CLASS_LABELS[artifact.dimension]
    with localcontext() as context:
        context.prec = 28
        logits: dict[str, Decimal | None] = {}
        for label, value in scores.items():
            if artifact.input_kind is CalibrationInputKind.LOGITS:
                logits[label] = value / artifact.temperature
            elif value == 0:
                logits[label] = None
            else:
                logits[label] = value.ln() / artifact.temperature

        maximum = max(value for value in logits.values() if value is not None)
        weights = {
            label: (
                Decimal(0)
                if value is None
                else (value - maximum).exp()
            )
            for label, value in logits.items()
        }
        total = sum(weights.values(), Decimal(0))
        if total <= 0:
            raise CalibrationError("temperature scaling produced zero normalization mass")
        probabilities = {
            label: weights[label] / total for label in labels
        }
        residual = Decimal(1) - sum(probabilities.values(), Decimal(0))
        if residual:
            largest_label = max(labels, key=probabilities.__getitem__)
            probabilities[largest_label] += residual
        return probabilities


def apply_temperature_calibration(
    scores: Mapping[str, Decimal],
    artifact: TemperatureCalibrationArtifact,
    *,
    model_healthy: bool = True,
    distribution_shift_detected: bool = False,
) -> ModelPrediction:
    """Apply an approved temperature scaler and emit calibrated model probabilities.

    Fitting the temperature is deliberately separate and requires chronological
    calibration data. This function only applies a previously approved artifact.
    """
    if not isinstance(artifact, TemperatureCalibrationArtifact):
        raise CalibrationError("artifact must be a TemperatureCalibrationArtifact")
    if artifact.status is not CalibrationArtifactStatus.APPROVED:
        raise CalibrationError("only approved calibration artifacts may be applied")
    if not isinstance(model_healthy, bool) or not isinstance(distribution_shift_detected, bool):
        raise CalibrationError("model health and shift flags must be boolean")

    values = _validate_scores(scores, artifact)
    try:
        with localcontext() as context:
            context.prec = 28
            probabilities = _temperature_scaled_probabilities(values, artifact)
    except DecimalException as exc:
        raise CalibrationError("temperature calibration failed") from exc

    return ModelPrediction(
        model_family=artifact.model_family,
        model_id=artifact.model_id,
        dimension=artifact.dimension,
        timeframe=artifact.timeframe,
        probabilities=MappingProxyType(probabilities),
        calibration_status=CalibrationStatus.CALIBRATED,
        calibration_version=artifact.calibration_version,
        model_healthy=model_healthy,
        distribution_shift_detected=distribution_shift_detected,
    )
