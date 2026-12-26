from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.calibration import (
    CalibrationArtifactStatus,
    CalibrationError,
    CalibrationInputKind,
    TemperatureCalibrationArtifact,
    apply_temperature_calibration,
)
from hats_api.layer1.contracts import Layer1Timeframe, MarketDimension, ModelFamily
from hats_api.layer1.ensemble import CalibrationStatus

START = datetime(2026, 1, 1, tzinfo=UTC)


def artifact(
    *,
    temperature=Decimal(1),
    input_kind=CalibrationInputKind.LOGITS,
    status=CalibrationArtifactStatus.APPROVED,
    validation_dataset_version="validation-v1",
    validation_reference_start_utc=START + timedelta(days=31),
    validation_reference_end_utc=START + timedelta(days=46),
    model_family=ModelFamily.CATBOOST,
    model_id="catboost-model",
):
    return TemperatureCalibrationArtifact(
        calibration_version="temperature-v1",
        model_family=model_family,
        model_id=model_id,
        dimension=MarketDimension.DIRECTION,
        timeframe=Layer1Timeframe.MICRO,
        temperature=temperature,
        input_kind=input_kind,
        fit_dataset_version="fit-v1",
        fit_reference_start_utc=START,
        fit_reference_end_utc=START + timedelta(days=30),
        status=status,
        validation_dataset_version=validation_dataset_version,
        validation_reference_start_utc=validation_reference_start_utc,
        validation_reference_end_utc=validation_reference_end_utc,
    )


def test_temperature_one_converts_equal_logits_to_uniform_probabilities():
    result = apply_temperature_calibration(
        {
            "bullish": Decimal(0),
            "bearish": Decimal(0),
            "neutral": Decimal(0),
        },
        artifact(),
    )
    assert result.calibration_status is CalibrationStatus.CALIBRATED
    assert result.calibration_version == "temperature-v1"
    assert all(abs(value - Decimal(1) / Decimal(3)) < Decimal("1e-24") for value in result.probabilities.values())
    assert abs(sum(result.probabilities.values()) - Decimal(1)) < Decimal("1e-24")


def test_temperature_scaling_sharpens_or_flattens_logits():
    scores = {
        "bullish": Decimal(2),
        "bearish": Decimal(1),
        "neutral": Decimal(0),
    }
    baseline = apply_temperature_calibration(scores, artifact(temperature=Decimal(1)))
    flatter = apply_temperature_calibration(scores, artifact(temperature=Decimal(2)))
    sharper = apply_temperature_calibration(scores, artifact(temperature=Decimal("0.5")))

    assert flatter.probabilities["bullish"] < baseline.probabilities["bullish"]
    assert sharper.probabilities["bullish"] > baseline.probabilities["bullish"]


def test_probability_input_at_temperature_one_preserves_distribution():
    expected = {
        "bullish": Decimal("0.7"),
        "bearish": Decimal("0.2"),
        "neutral": Decimal("0.1"),
    }
    result = apply_temperature_calibration(
        expected,
        artifact(
            temperature=Decimal(1),
            input_kind=CalibrationInputKind.PROBABILITIES,
        ),
    )
    assert all(
        abs(result.probabilities[label] - value) < Decimal("1e-24")
        for label, value in expected.items()
    )


def test_zero_probability_mass_remains_zero_after_temperature_scaling():
    result = apply_temperature_calibration(
        {
            "bullish": Decimal("0.8"),
            "bearish": Decimal("0.2"),
            "neutral": Decimal(0),
        },
        artifact(
            temperature=Decimal(2),
            input_kind=CalibrationInputKind.PROBABILITIES,
        ),
    )
    assert result.probabilities["neutral"] == 0
    assert abs(sum(result.probabilities.values()) - Decimal(1)) < Decimal("1e-24")


def test_extreme_logits_are_stable_and_do_not_overflow():
    result = apply_temperature_calibration(
        {
            "bullish": Decimal(10000),
            "bearish": Decimal(0),
            "neutral": Decimal(-10000),
        },
        artifact(),
    )
    assert result.probabilities["bullish"] == Decimal(1)
    assert all(value.is_finite() for value in result.probabilities.values())
    assert sum(result.probabilities.values()) == Decimal(1)


def test_model_health_and_distribution_shift_flags_are_propagated():
    result = apply_temperature_calibration(
        {
            "bullish": Decimal(2),
            "bearish": Decimal(1),
            "neutral": Decimal(0),
        },
        artifact(),
        model_healthy=False,
        distribution_shift_detected=True,
    )
    assert result.model_healthy is False
    assert result.distribution_shift_detected is True
    assert result.probabilities


@pytest.mark.parametrize(
    "status",
    [CalibrationArtifactStatus.CANDIDATE, CalibrationArtifactStatus.RETIRED],
)
def test_unapproved_or_retired_calibration_artifact_cannot_be_applied(status):
    with pytest.raises(CalibrationError, match="only approved"):
        apply_temperature_calibration(
            {
                "bullish": Decimal(2),
                "bearish": Decimal(1),
                "neutral": Decimal(0),
            },
            artifact(status=status),
        )


def test_approved_artifact_requires_validation_dataset_version():
    with pytest.raises(CalibrationError, match="validation dataset version"):
        artifact(validation_dataset_version=None)


@pytest.mark.parametrize(
    ("temperature", "message"),
    [
        (Decimal(0), "positive Decimal"),
        (Decimal(-1), "positive Decimal"),
        (1.0, "positive Decimal"),
    ],
)
def test_invalid_temperature_is_rejected(temperature, message):
    with pytest.raises(CalibrationError, match=message):
        artifact(temperature=temperature)


def test_calibration_artifact_requires_ordered_timezone_aware_fit_range():
    with pytest.raises(CalibrationError, match="must be timezone-aware"):
        TemperatureCalibrationArtifact(
            calibration_version="temperature-v1",
            model_family=ModelFamily.CATBOOST,
            model_id="catboost-model",
            dimension=MarketDimension.DIRECTION,
            timeframe=Layer1Timeframe.MICRO,
            temperature=Decimal(1),
            input_kind=CalibrationInputKind.LOGITS,
            fit_dataset_version="fit-v1",
            fit_reference_start_utc=datetime(2026, 1, 1),
            fit_reference_end_utc=START + timedelta(days=1),
            status=CalibrationArtifactStatus.APPROVED,
            validation_dataset_version="validation-v1",
        )
    with pytest.raises(CalibrationError, match="must follow"):
        TemperatureCalibrationArtifact(
            calibration_version="temperature-v1",
            model_family=ModelFamily.CATBOOST,
            model_id="catboost-model",
            dimension=MarketDimension.DIRECTION,
            timeframe=Layer1Timeframe.MICRO,
            temperature=Decimal(1),
            input_kind=CalibrationInputKind.LOGITS,
            fit_dataset_version="fit-v1",
            fit_reference_start_utc=START,
            fit_reference_end_utc=START,
            status=CalibrationArtifactStatus.APPROVED,
            validation_dataset_version="validation-v1",
        )


def test_model_identity_and_task_are_bound_to_calibration_artifact():
    calibration = artifact(model_family=ModelFamily.RIDGE, model_id="ridge-v2")
    result = apply_temperature_calibration(
        {
            "bullish": Decimal(2),
            "bearish": Decimal(1),
            "neutral": Decimal(0),
        },
        calibration,
    )
    assert result.model_family is ModelFamily.RIDGE
    assert result.model_id == "ridge-v2"
    assert result.dimension is MarketDimension.DIRECTION
    assert result.timeframe is Layer1Timeframe.MICRO


def test_probability_input_requires_valid_normalized_probabilities():
    probability_artifact = artifact(input_kind=CalibrationInputKind.PROBABILITIES)
    with pytest.raises(CalibrationError, match="within"):
        apply_temperature_calibration(
            {
                "bullish": Decimal("1.2"),
                "bearish": Decimal("-0.1"),
                "neutral": Decimal("-0.1"),
            },
            probability_artifact,
        )
    with pytest.raises(CalibrationError, match="sum to one"):
        apply_temperature_calibration(
            {
                "bullish": Decimal("0.7"),
                "bearish": Decimal("0.2"),
                "neutral": Decimal("0.2"),
            },
            probability_artifact,
        )


def test_score_input_requires_exact_class_labels_and_decimal_values():
    with pytest.raises(CalibrationError, match="every target class"):
        apply_temperature_calibration(
            {"bullish": Decimal(1)},
            artifact(),
        )
    with pytest.raises(CalibrationError, match="must be Decimal"):
        apply_temperature_calibration(
            {
                "bullish": 2.0,
                "bearish": Decimal(1),
                "neutral": Decimal(0),
            },
            artifact(),
        )


def test_calibration_artifact_requires_nonempty_versions_and_identity():
    with pytest.raises(CalibrationError, match="calibration_version"):
        TemperatureCalibrationArtifact(
            calibration_version=" ",
            model_family=ModelFamily.CATBOOST,
            model_id="catboost-model",
            dimension=MarketDimension.DIRECTION,
            timeframe=Layer1Timeframe.MICRO,
            temperature=Decimal(1),
            input_kind=CalibrationInputKind.LOGITS,
            fit_dataset_version="fit-v1",
            fit_reference_start_utc=START,
            fit_reference_end_utc=START + timedelta(days=1),
        )



def test_approved_calibration_requires_a_separate_non_overlapping_validation_range():
    with pytest.raises(CalibrationError, match="chronological validation range"):
        TemperatureCalibrationArtifact(
            calibration_version="temperature-v1",
            model_family=ModelFamily.CATBOOST,
            model_id="catboost-model",
            dimension=MarketDimension.DIRECTION,
            timeframe=Layer1Timeframe.MICRO,
            temperature=Decimal(1),
            input_kind=CalibrationInputKind.LOGITS,
            fit_dataset_version="fit-v1",
            fit_reference_start_utc=START,
            fit_reference_end_utc=START + timedelta(days=30),
            status=CalibrationArtifactStatus.APPROVED,
            validation_dataset_version="validation-v1",
        )
    with pytest.raises(CalibrationError, match="strictly after"):
        artifact(validation_reference_start_utc=START + timedelta(days=30))
    with pytest.raises(CalibrationError, match="strictly after"):
        artifact(validation_reference_start_utc=START + timedelta(days=29))
    with pytest.raises(CalibrationError, match="must be distinct"):
        artifact(validation_dataset_version="fit-v1")
