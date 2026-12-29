from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from pydantic import ValidationError

from hats_api.layer1.contracts import (
    AssessmentAvailability,
    CrossTimeframeAssessment,
    CrossTimeframeRelationship,
    DimensionAssessment,
    DirectionClass,
    EnvironmentalStabilityClass,
    DisagreementSeverity,
    FeatureEligibility,
    FeatureValue,
    Layer1Assessment,
    Layer1Timeframe,
    MarketDimension,
    MissingReason,
    VolatilityConditionClass,
)


def test_feature_value_requires_explicit_missing_semantics():
    with pytest.raises(ValidationError, match="explicit missing reason"):
        FeatureValue(
            feature_id="L1.DIR.NET_DISPLACEMENT",
            feature_version="1",
            value=None,
            eligibility=FeatureEligibility.INSUFFICIENT_DATA,
        )

    missing = FeatureValue(
        feature_id="L1.DIR.NET_DISPLACEMENT",
        feature_version="1",
        value=None,
        eligibility=FeatureEligibility.INSUFFICIENT_DATA,
        missing_reason=MissingReason.INSUFFICIENT_HISTORY,
    )
    assert missing.value is None


def test_feature_value_rejects_nan_and_contradictory_eligibility():
    with pytest.raises(ValidationError, match="finite"):
        FeatureValue(
            feature_id="L1.DIR.NET_DISPLACEMENT",
            feature_version="1",
            value=Decimal("NaN"),
            eligibility=FeatureEligibility.ELIGIBLE,
        )

    with pytest.raises(ValidationError, match="must be present"):
        FeatureValue(
            feature_id="L1.DIR.NET_DISPLACEMENT",
            feature_version="1",
            value=None,
            eligibility=FeatureEligibility.ELIGIBLE,
        )


def test_dimension_assessment_validates_class_probability_semantics():
    assessment = DimensionAssessment(
        dimension=MarketDimension.DIRECTION,
        timeframe=Layer1Timeframe.MACRO,
        candidate_class=DirectionClass.BULLISH,
        class_probabilities={
            "bullish": Decimal("0.7"),
            "bearish": Decimal("0.2"),
            "neutral": Decimal("0.1"),
        },
        confidence=Decimal("0.7"),
    )
    assert assessment.candidate_class is DirectionClass.BULLISH

    with pytest.raises(ValidationError, match="selected dimension"):
        DimensionAssessment(
            dimension=MarketDimension.DIRECTION,
            timeframe=Layer1Timeframe.MACRO,
            candidate_class=DirectionClass.BULLISH,
            class_probabilities={
                "low": Decimal("0.7"),
                "normal": Decimal("0.2"),
                "high": Decimal("0.1"),
            },
            confidence=Decimal("0.7"),
        )


def test_dimension_assessment_requires_abstention_reason():
    with pytest.raises(ValidationError, match="explicit reason"):
        DimensionAssessment(
            dimension=MarketDimension.DIRECTION,
            timeframe=Layer1Timeframe.MACRO,
        )


def test_cross_timeframe_severity_is_not_fabricated_for_insufficient_data():
    assessment = CrossTimeframeAssessment(
        dimension=MarketDimension.DIRECTION,
        relationship=CrossTimeframeRelationship.INSUFFICIENT_DATA,
    )
    assert assessment.severity is None

    with pytest.raises(ValidationError, match="must not be assigned"):
        CrossTimeframeAssessment(
            dimension=MarketDimension.DIRECTION,
            relationship=CrossTimeframeRelationship.INSUFFICIENT_DATA,
            severity=DisagreementSeverity.LOW,
        )


def test_assessment_normalizes_offsets_to_utc_and_is_immutable():
    reference = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    assessment = Layer1Assessment(
        assessment_id="l1-test-1",
        symbol="eurusd",
        reference_time_utc=reference,
        available_at_utc=reference + timedelta(seconds=2),
        feature_set_version="l1-candidate-1",
        model_bundle_version="untrained",
        availability=AssessmentAvailability.UNAVAILABLE,
    )
    assert assessment.symbol == "EURUSD"
    assert assessment.reference_time_utc.tzinfo is UTC
    with pytest.raises(ValidationError):
        assessment.symbol = "GBPUSD"


def test_full_assessment_requires_all_dimension_timeframe_pairs():
    reference = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
    with pytest.raises(ValidationError, match="all six dimensions"):
        Layer1Assessment(
            assessment_id="l1-incomplete",
            symbol="EURUSD",
            reference_time_utc=reference,
            available_at_utc=reference,
            feature_set_version="l1-candidate-1",
            model_bundle_version="untrained",
            availability=AssessmentAvailability.FULL,
        )


def test_dimension_probabilities_are_normalized_and_confidence_is_top_probability():
    with pytest.raises(ValidationError, match="sum to 1"):
        DimensionAssessment(
            dimension=MarketDimension.VOLATILITY_CONDITION,
            timeframe=Layer1Timeframe.MICRO,
            candidate_class=VolatilityConditionClass.NORMAL,
            class_probabilities={"low": Decimal("0.4"), "normal": Decimal("0.4")},
            confidence=Decimal("0.4"),
        )

    with pytest.raises(ValidationError, match="maximum probability"):
        DimensionAssessment(
            dimension=MarketDimension.VOLATILITY_CONDITION,
            timeframe=Layer1Timeframe.MICRO,
            candidate_class=VolatilityConditionClass.LOW,
            class_probabilities={
                "low": Decimal("0.2"),
                "normal": Decimal("0.5"),
                "high": Decimal("0.2"),
                "extreme": Decimal("0.1"),
            },
            confidence=Decimal("0.5"),
        )



def test_dimension_classification_enum_is_disambiguated_by_dimension():
    assessment = DimensionAssessment(
        dimension=MarketDimension.ENVIRONMENTAL_STABILITY,
        timeframe=Layer1Timeframe.MACRO,
        candidate_class=EnvironmentalStabilityClass.STABLE,
        published_class=EnvironmentalStabilityClass.STABLE,
        class_probabilities={
            item.value: Decimal(1) if item is EnvironmentalStabilityClass.STABLE else Decimal(0)
            for item in EnvironmentalStabilityClass
        },
        confidence=Decimal(1),
        normalized_entropy=Decimal(0),
        candidate_margin=Decimal(1),
    )

    assert assessment.candidate_class is EnvironmentalStabilityClass.STABLE
    assert assessment.published_class is EnvironmentalStabilityClass.STABLE
