from decimal import Decimal

import pytest

from hats_api.layer1.contracts import (
    AssessmentAvailability,
    Layer1Timeframe,
    MarketDimension,
    ModelFamily,
)
from hats_api.layer1.ensemble import (
    CalibrationStatus,
    EnsembleError,
    EnsemblePolicy,
    ModelPrediction,
    calculate_probability_ensemble,
    equal_weight_ensemble_policy,
)

DIMENSION = MarketDimension.DIRECTION
TIMEFRAME = Layer1Timeframe.MICRO
PAIR = frozenset({ModelFamily.CATBOOST, ModelFamily.LIGHTGBM})


def prediction(
    family,
    probabilities=None,
    *,
    model_id=None,
    healthy=True,
    calibration=CalibrationStatus.CALIBRATED,
    calibration_version="temperature-v1",
    shifted=False,
    dimension=DIMENSION,
    timeframe=TIMEFRAME,
):
    if probabilities is None and healthy and calibration is CalibrationStatus.CALIBRATED and not shifted:
        probabilities = {
            "bullish": Decimal("0.7"),
            "bearish": Decimal("0.2"),
            "neutral": Decimal("0.1"),
        }
    return ModelPrediction(
        model_family=family,
        model_id=model_id or f"{family.value}-model",
        dimension=dimension,
        timeframe=timeframe,
        probabilities=probabilities,
        calibration_status=calibration,
        calibration_version=calibration_version,
        model_healthy=healthy,
        distribution_shift_detected=shifted,
    )


def policy(validated_pairs=(PAIR,)):
    return equal_weight_ensemble_policy(validated_pairs=validated_pairs)


def combine(predictions, *, ensemble_policy=None):
    return calculate_probability_ensemble(
        predictions,
        dimension=DIMENSION,
        timeframe=TIMEFRAME,
        policy=policy() if ensemble_policy is None else ensemble_policy,
    )


def test_three_healthy_calibrated_models_produce_full_ensemble():
    predictions = (
        prediction(ModelFamily.CATBOOST),
        prediction(ModelFamily.LIGHTGBM),
        prediction(ModelFamily.RIDGE),
    )
    result = combine(predictions)

    assert result.availability is AssessmentAvailability.FULL
    expected = {
        "bullish": Decimal("0.7"),
        "bearish": Decimal("0.2"),
        "neutral": Decimal("0.1"),
    }
    assert all(
        abs(result.probabilities[label] - probability) < Decimal("1e-24")
        for label, probability in expected.items()
    )
    assert result.model_disagreement == 0
    assert result.source_model_families == (
        ModelFamily.CATBOOST,
        ModelFamily.LIGHTGBM,
        ModelFamily.RIDGE,
    )
    assert len(result.calibration_versions) == 3


def test_ensemble_uses_exact_configured_weights():
    catboost = prediction(
        ModelFamily.CATBOOST,
        {"bullish": Decimal("0.8"), "bearish": Decimal("0.1"), "neutral": Decimal("0.1")},
    )
    lightgbm = prediction(
        ModelFamily.LIGHTGBM,
        {"bullish": Decimal("0.4"), "bearish": Decimal("0.4"), "neutral": Decimal("0.2")},
    )
    custom_policy = EnsemblePolicy(
        weights_by_member_set={
            PAIR: {
                ModelFamily.CATBOOST: Decimal("0.75"),
                ModelFamily.LIGHTGBM: Decimal("0.25"),
            }
        }
    )
    result = combine((catboost, lightgbm), ensemble_policy=custom_policy)
    assert result.availability is AssessmentAvailability.DEGRADED
    assert result.probabilities["bullish"] == Decimal("0.7")
    assert result.probabilities["bearish"] == Decimal("0.175")
    assert result.probabilities["neutral"] == Decimal("0.125")


def test_identical_model_distributions_have_zero_disagreement():
    result = combine(
        (
            prediction(ModelFamily.CATBOOST),
            prediction(ModelFamily.LIGHTGBM),
            prediction(ModelFamily.RIDGE),
        )
    )
    assert result.model_disagreement == 0


def test_different_model_distributions_produce_positive_normalized_js_divergence():
    result = combine(
        (
            prediction(
                ModelFamily.CATBOOST,
                {"bullish": Decimal("0.98"), "bearish": Decimal("0.01"), "neutral": Decimal("0.01")},
            ),
            prediction(
                ModelFamily.LIGHTGBM,
                {"bullish": Decimal("0.01"), "bearish": Decimal("0.98"), "neutral": Decimal("0.01")},
            ),
            prediction(
                ModelFamily.RIDGE,
                {"bullish": Decimal("0.01"), "bearish": Decimal("0.01"), "neutral": Decimal("0.98")},
            ),
        )
    )
    assert Decimal(0) < result.model_disagreement <= Decimal(1)


def test_two_model_output_is_degraded_only_for_an_explicitly_validated_pair():
    result = combine(
        (
            prediction(ModelFamily.CATBOOST),
            prediction(ModelFamily.LIGHTGBM),
        )
    )
    assert result.availability is AssessmentAvailability.DEGRADED
    assert len(result.source_model_ids) == 2


def test_unvalidated_two_model_subset_is_unavailable_without_weight_redistribution():
    result = combine(
        (
            prediction(ModelFamily.CATBOOST),
            prediction(ModelFamily.RIDGE),
        )
    )
    assert result.availability is AssessmentAvailability.UNAVAILABLE
    assert result.probabilities == {}
    assert result.model_disagreement is None
    assert "model_subset_not_validated" in result.abstention_reasons


@pytest.mark.parametrize(
    "predictions",
    [
        (),
        (prediction(ModelFamily.CATBOOST),),
    ],
)
def test_zero_or_one_valid_model_is_unavailable(predictions):
    result = combine(predictions)
    assert result.availability is AssessmentAvailability.UNAVAILABLE
    assert result.probabilities == {}
    assert result.model_disagreement is None
    assert "insufficient_healthy_calibrated_models" in result.abstention_reasons


def test_unhealthy_model_is_excluded_and_validated_pair_can_continue_degraded():
    validated_lightgbm_ridge = frozenset(
        {ModelFamily.LIGHTGBM, ModelFamily.RIDGE}
    )
    result = combine(
        (
            prediction(ModelFamily.CATBOOST, healthy=False),
            prediction(ModelFamily.LIGHTGBM),
            prediction(ModelFamily.RIDGE),
        ),
        ensemble_policy=equal_weight_ensemble_policy(
            validated_pairs=(PAIR, validated_lightgbm_ridge)
        ),
    )
    assert result.availability is AssessmentAvailability.DEGRADED
    assert "model_unhealthy:catboost" in result.abstention_reasons
    assert result.source_model_families == (ModelFamily.LIGHTGBM, ModelFamily.RIDGE)


def test_uncalibrated_ridge_scores_are_not_accepted_as_probabilities():
    raw_ridge = prediction(
        ModelFamily.RIDGE,
        probabilities=None,
        calibration=CalibrationStatus.UNCALIBRATED,
        calibration_version=None,
    )
    result = combine(
        (
            prediction(ModelFamily.CATBOOST),
            prediction(ModelFamily.LIGHTGBM),
            raw_ridge,
        )
    )
    assert result.availability is AssessmentAvailability.DEGRADED
    assert "calibration_not_valid:ridge" in result.abstention_reasons


def test_distribution_shifted_model_is_excluded():
    shifted = prediction(ModelFamily.RIDGE, shifted=True)
    result = combine(
        (
            prediction(ModelFamily.CATBOOST),
            prediction(ModelFamily.LIGHTGBM),
            shifted,
        )
    )
    assert result.availability is AssessmentAvailability.DEGRADED
    assert "distribution_shift:ridge" in result.abstention_reasons


def test_invalid_model_probability_distribution_is_rejected():
    with pytest.raises(EnsembleError, match="every target class"):
        prediction(
            ModelFamily.CATBOOST,
            {"bullish": Decimal("1")},
        )
    with pytest.raises(EnsembleError, match="must be Decimal"):
        prediction(
            ModelFamily.CATBOOST,
            {"bullish": 0.7, "bearish": Decimal("0.2"), "neutral": Decimal("0.1")},
        )
    with pytest.raises(EnsembleError, match="sum to one"):
        prediction(
            ModelFamily.CATBOOST,
            {
                "bullish": Decimal("0.7"),
                "bearish": Decimal("0.2"),
                "neutral": Decimal("0.2"),
            },
        )


def test_calibrated_model_requires_calibration_version_and_probabilities():
    with pytest.raises(EnsembleError, match="calibration version"):
        prediction(ModelFamily.CATBOOST, calibration_version=None)
    with pytest.raises(EnsembleError, match="requires probabilities"):
        ModelPrediction(
            model_family=ModelFamily.CATBOOST,
            model_id="catboost",
            dimension=DIMENSION,
            timeframe=TIMEFRAME,
            probabilities=None,
            calibration_status=CalibrationStatus.CALIBRATED,
            calibration_version="temperature-v1",
        )


def test_duplicate_model_family_and_mismatched_target_are_rejected():
    with pytest.raises(EnsembleError, match="at most one output"):
        combine(
            (
                prediction(ModelFamily.CATBOOST, model_id="catboost-a"),
                prediction(ModelFamily.CATBOOST, model_id="catboost-b"),
            )
        )
    with pytest.raises(EnsembleError, match="same dimension and timeframe"):
        combine(
            (
                prediction(ModelFamily.CATBOOST),
                prediction(
                    ModelFamily.LIGHTGBM,
                    timeframe=Layer1Timeframe.MACRO,
                ),
            )
        )


def test_ensemble_policy_rejects_invalid_weights_and_subsets():
    with pytest.raises(EnsembleError, match="summing to one"):
        EnsemblePolicy(
            weights_by_member_set={
                PAIR: {
                    ModelFamily.CATBOOST: Decimal("0.6"),
                    ModelFamily.LIGHTGBM: Decimal("0.3"),
                }
            }
        )
    with pytest.raises(EnsembleError, match="finite and positive"):
        EnsemblePolicy(
            weights_by_member_set={
                PAIR: {
                    ModelFamily.CATBOOST: Decimal("1"),
                    ModelFamily.LIGHTGBM: Decimal("0"),
                }
            }
        )
    with pytest.raises(EnsembleError, match="exactly two"):
        equal_weight_ensemble_policy(
            validated_pairs=(frozenset({ModelFamily.CATBOOST}),)
        )


def test_ensemble_outputs_are_immutable_and_provenance_complete():
    result = combine(
        (
            prediction(ModelFamily.CATBOOST),
            prediction(ModelFamily.LIGHTGBM),
            prediction(ModelFamily.RIDGE),
        )
    )
    with pytest.raises(TypeError):
        result.probabilities["bullish"] = Decimal(0)
    assert len(result.source_model_ids) == len(result.calibration_versions) == 3


def test_unavailable_ensemble_does_not_claim_model_disagreement():
    result = combine((prediction(ModelFamily.CATBOOST),))
    assert result.availability is AssessmentAvailability.UNAVAILABLE
    assert result.model_disagreement is None
