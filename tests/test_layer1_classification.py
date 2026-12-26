from decimal import Decimal

import pytest

from hats_api.layer1.classification import (
    ClassificationError,
    ClassificationPolicy,
    ClassificationThresholds,
    classify_dimension,
)
from hats_api.layer1.contracts import (
    AssessmentAvailability,
    DirectionClass,
    EnvironmentalStabilityClass,
    FeatureEligibility,
    Layer1Timeframe,
    MarketDimension,
    ModelFamily,
)
from hats_api.layer1.ensemble import EnsemblePrediction


def thresholds(
    *,
    entry_confidence="0.65",
    exit_confidence="0.35",
    entry_margin="0.20",
    exit_margin="-0.20",
    entry_entropy="0.80",
    exit_entropy="0.95",
    max_disagreement="0.30",
):
    return ClassificationThresholds(
        entry_min_confidence=Decimal(entry_confidence),
        exit_min_confidence=Decimal(exit_confidence),
        entry_min_margin=Decimal(entry_margin),
        exit_min_margin=Decimal(exit_margin),
        entry_max_entropy=Decimal(entry_entropy),
        exit_max_entropy=Decimal(exit_entropy),
        max_model_disagreement=Decimal(max_disagreement),
    )


def policy(
    *,
    allow_degraded_input=False,
    allow_degraded_ensemble=False,
    configured_thresholds=None,
):
    selected = thresholds() if configured_thresholds is None else configured_thresholds
    return ClassificationPolicy(
        thresholds_by_dimension={
            dimension: selected for dimension in MarketDimension
        },
        allow_degraded_input=allow_degraded_input,
        allow_degraded_ensemble=allow_degraded_ensemble,
    )


def make_ensemble(
    probabilities=None,
    *,
    availability=AssessmentAvailability.FULL,
    disagreement=Decimal("0.05"),
):
    distribution = probabilities or {
        "bullish": Decimal("0.8"),
        "bearish": Decimal("0.1"),
        "neutral": Decimal("0.1"),
    }
    if availability is AssessmentAvailability.UNAVAILABLE:
        return EnsemblePrediction(
            dimension=MarketDimension.DIRECTION,
            timeframe=Layer1Timeframe.MICRO,
            availability=availability,
            probabilities={},
            model_disagreement=None,
            source_model_ids=(),
            source_model_families=(),
            calibration_versions=(),
            abstention_reasons=("insufficient_healthy_calibrated_models",),
        )
    families = (
        (ModelFamily.CATBOOST, ModelFamily.LIGHTGBM, ModelFamily.RIDGE)
        if availability is AssessmentAvailability.FULL
        else (ModelFamily.CATBOOST, ModelFamily.LIGHTGBM)
    )
    return EnsemblePrediction(
        dimension=MarketDimension.DIRECTION,
        timeframe=Layer1Timeframe.MICRO,
        availability=availability,
        probabilities=distribution,
        model_disagreement=disagreement,
        source_model_ids=tuple(family.value for family in families),
        source_model_families=families,
        calibration_versions=tuple("temperature-v1" for _ in families),
        abstention_reasons=(),
    )


def classify(
    probabilities=None,
    *,
    input_quality=FeatureEligibility.ELIGIBLE,
    selected_policy=None,
    previous=None,
    disagreement=Decimal("0.05"),
    availability=AssessmentAvailability.FULL,
):
    return classify_dimension(
        make_ensemble(
            probabilities,
            availability=availability,
            disagreement=disagreement,
        ),
        input_quality=input_quality,
        policy=policy() if selected_policy is None else selected_policy,
        previous_published_class=previous,
    )


def test_high_confidence_candidate_is_published_with_metrics():
    result = classify()
    assert result.candidate_class is DirectionClass.BULLISH
    assert result.published_class is DirectionClass.BULLISH
    assert result.confidence == Decimal("0.8")
    assert result.candidate_margin == Decimal("0.7")
    assert result.input_quality is FeatureEligibility.ELIGIBLE
    assert Decimal(0) <= result.normalized_entropy <= Decimal(1)
    assert result.abstention_reasons == ()


def test_low_confidence_and_margin_abstain_without_previous_publication():
    result = classify(
        {
            "bullish": Decimal("0.4"),
            "bearish": Decimal("0.35"),
            "neutral": Decimal("0.25"),
        }
    )
    assert result.candidate_class is DirectionClass.BULLISH
    assert result.published_class is None
    assert "low_confidence" in result.abstention_reasons
    assert "low_margin" in result.abstention_reasons


def test_high_entropy_abstains_even_when_top_class_confidence_is_adequate():
    result = classify(
        {
            "bullish": Decimal("0.66"),
            "bearish": Decimal("0.20"),
            "neutral": Decimal("0.14"),
        },
        selected_policy=policy(
            configured_thresholds=thresholds(entry_entropy="0.45", exit_entropy="0.95")
        ),
    )
    assert result.published_class is None
    assert "high_entropy" in result.abstention_reasons


def test_degraded_input_is_recorded_and_abstained_by_default():
    result = classify(input_quality=FeatureEligibility.DEGRADED)
    assert result.input_quality is FeatureEligibility.DEGRADED
    assert result.candidate_class is DirectionClass.BULLISH
    assert result.published_class is None
    assert result.abstention_reasons == ("degraded_input",)


def test_degraded_input_can_be_enabled_by_explicit_policy():
    result = classify(
        input_quality=FeatureEligibility.DEGRADED,
        selected_policy=policy(allow_degraded_input=True),
    )
    assert result.published_class is DirectionClass.BULLISH
    assert result.input_quality is FeatureEligibility.DEGRADED


def test_insufficient_or_invalid_input_quality_abstains_before_model_publication():
    for quality in (
        FeatureEligibility.INSUFFICIENT_DATA,
        FeatureEligibility.INVALID_INPUT,
        FeatureEligibility.NOT_APPLICABLE,
    ):
        result = classify(input_quality=quality)
        assert result.candidate_class is None
        assert result.published_class is None
        assert result.class_probabilities == {}
        assert result.input_quality is quality
        assert result.abstention_reasons == (f"input_quality_{quality.value}",)


def test_degraded_ensemble_is_abstained_by_default_and_can_be_enabled():
    blocked = classify(availability=AssessmentAvailability.DEGRADED)
    assert blocked.published_class is None
    assert blocked.abstention_reasons == ("degraded_ensemble",)

    allowed = classify(
        availability=AssessmentAvailability.DEGRADED,
        selected_policy=policy(allow_degraded_ensemble=True),
    )
    assert allowed.published_class is DirectionClass.BULLISH


def test_unavailable_ensemble_abstains_without_candidate_probabilities():
    result = classify(availability=AssessmentAvailability.UNAVAILABLE)
    assert result.candidate_class is None
    assert result.published_class is None
    assert result.class_probabilities == {}
    assert "ensemble_unavailable" in result.abstention_reasons


def test_high_model_disagreement_abstains_even_with_high_confidence():
    result = classify(disagreement=Decimal("0.31"))
    assert result.candidate_class is DirectionClass.BULLISH
    assert result.published_class is None
    assert result.abstention_reasons == ("high_model_disagreement",)


def test_tied_top_probabilities_are_always_abstained():
    result = classify(
        {
            "bullish": Decimal("0.45"),
            "bearish": Decimal("0.45"),
            "neutral": Decimal("0.10"),
        },
        selected_policy=policy(
            configured_thresholds=thresholds(
                entry_confidence="0.40",
                exit_confidence="0.30",
                entry_margin="0",
                exit_margin="-0.20",
            )
        ),
    )
    assert result.candidate_margin == 0
    assert result.published_class is None
    assert "ambiguous_top_class" in result.abstention_reasons


def test_hysteresis_retains_previous_class_when_new_candidate_fails_entry():
    result = classify(
        {
            "bullish": Decimal("0.55"),
            "bearish": Decimal("0.40"),
            "neutral": Decimal("0.05"),
        },
        previous=DirectionClass.BEARISH,
    )
    assert result.candidate_class is DirectionClass.BULLISH
    assert result.published_class is DirectionClass.BEARISH
    assert result.abstention_reasons == ()


def test_hysteresis_switches_to_new_class_when_entry_boundaries_pass():
    result = classify(previous=DirectionClass.BEARISH)
    assert result.candidate_class is DirectionClass.BULLISH
    assert result.published_class is DirectionClass.BULLISH


def test_hysteresis_abstains_when_previous_class_fails_exit_boundary():
    result = classify(
        {
            "bullish": Decimal("0.55"),
            "bearish": Decimal("0.40"),
            "neutral": Decimal("0.05"),
        },
        previous=DirectionClass.BEARISH,
        selected_policy=policy(
            configured_thresholds=thresholds(
                exit_confidence="0.45",
                exit_margin="-0.05",
            )
        ),
    )
    assert result.published_class is None
    assert "previous_class_exit_threshold_failed" in result.abstention_reasons


def test_same_published_class_uses_exit_not_entry_boundaries():
    result = classify(
        {
            "bullish": Decimal("0.55"),
            "bearish": Decimal("0.40"),
            "neutral": Decimal("0.05"),
        },
        previous=DirectionClass.BULLISH,
    )
    assert result.published_class is DirectionClass.BULLISH


def test_previous_class_must_match_dimension():
    with pytest.raises(ClassificationError, match="does not match"):
        classify(previous=EnvironmentalStabilityClass.STABLE)


def test_policy_requires_all_dimensions_and_monotonic_hysteresis_boundaries():
    with pytest.raises(ClassificationError, match="cover all six"):
        ClassificationPolicy(
            thresholds_by_dimension={
                MarketDimension.DIRECTION: thresholds()
            }
        )
    with pytest.raises(ClassificationError, match="at least the exit threshold"):
        thresholds(entry_confidence="0.4", exit_confidence="0.5")
    with pytest.raises(ClassificationError, match="no greater than the exit"):
        thresholds(entry_entropy="0.9", exit_entropy="0.8")


def test_thresholds_reject_binary_float_and_out_of_range_values():
    with pytest.raises(ClassificationError, match="must be Decimal"):
        ClassificationThresholds(
            entry_min_confidence=0.7,
            exit_min_confidence=Decimal("0.5"),
            entry_min_margin=Decimal("0.2"),
            exit_min_margin=Decimal("0.0"),
            entry_max_entropy=Decimal("0.8"),
            exit_max_entropy=Decimal("0.9"),
            max_model_disagreement=Decimal("0.3"),
        )
    with pytest.raises(ClassificationError, match=r"within \[0, 1\]"):
        thresholds(entry_confidence="1.1")


def test_classification_preserves_ensemble_probabilities_and_separate_input_quality():
    result = classify(input_quality=FeatureEligibility.DEGRADED)
    assert result.class_probabilities["bullish"] == Decimal("0.8")
    assert result.input_quality is FeatureEligibility.DEGRADED
