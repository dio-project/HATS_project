"""Causal Layer 1-to-Layer 2 feature projection."""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal

from hats_api.layer1.contracts import (
    AssessmentAvailability,
    DimensionAssessment,
    DirectionClass,
    EnvironmentalStabilityClass,
    FeatureEligibility,
    Layer1Assessment,
    Layer1Timeframe,
    MarketDimension,
    MarketStructureClass,
    TrendStrengthClass,
    VolatilityConditionClass,
    VolatilityDynamicsClass,
)
from hats_api.layer2.contracts import Layer2FeatureVector

_PHASE_INPUT_CLASSES = {
    MarketDimension.DIRECTION: tuple(DirectionClass),
    MarketDimension.TREND_STRENGTH: tuple(TrendStrengthClass),
    MarketDimension.VOLATILITY_CONDITION: tuple(VolatilityConditionClass),
    MarketDimension.VOLATILITY_DYNAMICS: tuple(VolatilityDynamicsClass),
    MarketDimension.MARKET_STRUCTURE: tuple(MarketStructureClass),
    MarketDimension.ENVIRONMENTAL_STABILITY: tuple(EnvironmentalStabilityClass),
}


class Layer2FeatureProjectionError(ValueError):
    """Layer 1 input cannot be safely projected into Layer 2 features."""


def _feature_id(
    timeframe: Layer1Timeframe,
    dimension: MarketDimension,
    class_name: str,
) -> str:
    return f"l1.{timeframe.value}.{dimension.value}.{class_name}"


def _assessment_dimensions(
    assessment: Layer1Assessment,
) -> dict[tuple[MarketDimension, Layer1Timeframe], DimensionAssessment]:
    return {
        (item.dimension, item.timeframe): item
        for item in assessment.dimensions
    }


def build_layer2_feature_vector(
    assessment: Layer1Assessment,
) -> Layer2FeatureVector:
    """Project the 18 published Layer 1 classifications into 63 calibrated inputs.

    Only complete, fully available, non-degraded Layer 1 assessments are accepted.
    This prevents Layer 2 from silently imputing missing classifications.
    """
    if not isinstance(assessment, Layer1Assessment):
        raise TypeError("assessment must be a Layer1Assessment")
    if assessment.availability is not AssessmentAvailability.FULL:
        raise Layer2FeatureProjectionError(
            "Layer 2 requires a fully available Layer 1 assessment"
        )

    dimensions = _assessment_dimensions(assessment)
    expected_keys = {
        (dimension, timeframe)
        for dimension in MarketDimension
        for timeframe in Layer1Timeframe
    }
    if set(dimensions) != expected_keys:
        raise Layer2FeatureProjectionError(
            "Layer 2 requires all six Layer 1 dimensions on all three timeframes"
        )

    values: dict[str, Decimal] = {}
    for timeframe in Layer1Timeframe:
        for dimension, expected_classes in _PHASE_INPUT_CLASSES.items():
            result = dimensions[(dimension, timeframe)]
            if result.published_class is None:
                raise Layer2FeatureProjectionError(
                    f"Layer 1 {dimension.value}/{timeframe.value} has no published class"
                )
            if result.input_quality is not FeatureEligibility.ELIGIBLE:
                raise Layer2FeatureProjectionError(
                    f"Layer 1 {dimension.value}/{timeframe.value} input is not eligible"
                )
            probabilities = result.class_probabilities
            expected_labels = {item.value for item in expected_classes}
            if set(probabilities) != expected_labels:
                raise Layer2FeatureProjectionError(
                    f"Layer 1 {dimension.value}/{timeframe.value} probabilities are incomplete"
                )
            for phase_class in expected_classes:
                probability = probabilities[phase_class.value]
                values[_feature_id(timeframe, dimension, phase_class.value)] = probability

    canonical = json.dumps(
        {
            "schema_version": "layer2-l1-context-v1",
            "assessment_id": assessment.assessment_id,
            "symbol": assessment.symbol,
            "reference_time_utc": assessment.reference_time_utc.isoformat(),
            "available_at_utc": assessment.available_at_utc.isoformat(),
            "feature_set_version": assessment.feature_set_version,
            "values": {
                key: format(value, "f") for key, value in sorted(values.items())
            },
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    vector_id = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return Layer2FeatureVector(
        vector_id=vector_id,
        schema_version="layer2-l1-context-v1",
        symbol=assessment.symbol,
        source_assessment_id=assessment.assessment_id,
        reference_time_utc=assessment.reference_time_utc,
        available_at_utc=assessment.available_at_utc,
        layer1_feature_set_version=assessment.feature_set_version,
        values=values,
    )
