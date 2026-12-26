from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.inference import ValidatedModelInput
from hats_api.layer1.contracts import DirectionClass
from hats_api.layer2.contracts import MarketPhase, PhasePublicationStatus
from hats_api.layer2.inference import Layer2InferenceService, PhaseInferenceError
from hats_api.layer2.classification import PhaseDecisionPolicy
from hats_api.layer2.model_contract import PHASE_FEATURES, build_phase_model_contract


NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)


class FakePhaseModel:
    model_id = "phase-model"
    model_version = "1.0.0"
    artifact_sha256 = "a" * 64
    approved = True

    def predict_calibrated_proba(self, features):
        return {
            MarketPhase.TREND_CONTINUATION.value: Decimal("0.80"),
            MarketPhase.TREND_PULLBACK.value: Decimal("0.05"),
            MarketPhase.RANGE_ROTATION.value: Decimal("0.05"),
            MarketPhase.BREAKOUT.value: Decimal("0.05"),
            MarketPhase.NO_TRADE.value: Decimal("0.05"),
        }


def make_input(**overrides):
    payload = {
        "layer": "layer2_phase",
        "model_id": "phase-model",
        "model_version": "1.0.0",
        "symbol": "EURUSD",
        "timeframe": "1h",
        "source": "feed-a",
        "feature_set_version": "core-v1",
        "feature_schema_version": 1,
        "candle_close_time_utc": NOW - timedelta(hours=1),
        "input_digest": "b" * 64,
        "feature_digest": "c" * 64,
        "features": {name: Decimal("0.1") for name in PHASE_FEATURES},
    }
    payload.update(overrides)
    return ValidatedModelInput(**payload)


def policy():
    return PhaseDecisionPolicy(
        minimum_confidence=Decimal("0.60"),
        minimum_margin=Decimal("0.15"),
        maximum_normalized_entropy=Decimal("0.80"),
    )


def test_model_contract_uses_exact_shared_layer2_projection():
    contract = build_phase_model_contract(
        model_id="phase-model",
        model_version="1.0.0",
        maximum_snapshot_age_seconds=5400,
    )
    assert contract.layer == "layer2_phase"
    assert contract.required_features == PHASE_FEATURES
    assert contract.minimum_input_count == 50
    assert contract.maximum_snapshot_age_seconds == 5400


def test_inference_service_validates_adapter_identity_and_publishes():
    service = Layer2InferenceService(FakePhaseModel(), policy())

    result = service.predict(
        make_input(),
        layer1_assessment=layer1_context(make_input()),
        available_at_utc=NOW,
    )

    assert result.publication_status is PhasePublicationStatus.PUBLISHED
    assert result.published_phase is MarketPhase.TREND_CONTINUATION


def test_inference_service_rejects_wrong_adapter_identity():
    service = Layer2InferenceService(FakePhaseModel(), policy())

    with pytest.raises(PhaseInferenceError, match="model_id"):
        service.predict(
            make_input(model_id="other-model"),
            layer1_assessment=layer1_context(make_input()),
            available_at_utc=NOW,
        )


def test_inference_service_fails_closed_on_invalid_model_output():
    class InvalidModel(FakePhaseModel):
        def predict_calibrated_proba(self, features):
            return {"trend_continuation": Decimal("1")}

    service = Layer2InferenceService(InvalidModel(), policy())

    with pytest.raises(PhaseInferenceError, match="invalid prediction"):
        service.predict(
            make_input(),
            layer1_assessment=layer1_context(make_input()),
            available_at_utc=NOW,
        )



def layer1_context(model_snapshot, direction=DirectionClass.BULLISH):
    from hats_api.layer1.contracts import (
        AssessmentAvailability,
        DimensionAssessment,
        EnvironmentalStabilityClass,
        FeatureEligibility,
        Layer1Assessment,
        Layer1Timeframe,
        MarketDimension,
        MarketStructureClass,
        TrendStrengthClass,
        VolatilityConditionClass,
    )

    selections = {
        MarketDimension.DIRECTION: direction,
        MarketDimension.MARKET_STRUCTURE: MarketStructureClass.TRENDING,
        MarketDimension.TREND_STRENGTH: TrendStrengthClass.MODERATE,
        MarketDimension.VOLATILITY_CONDITION: VolatilityConditionClass.NORMAL,
        MarketDimension.ENVIRONMENTAL_STABILITY: EnvironmentalStabilityClass.STABLE,
    }
    enum_by_dimension = {
        MarketDimension.DIRECTION: DirectionClass,
        MarketDimension.MARKET_STRUCTURE: MarketStructureClass,
        MarketDimension.TREND_STRENGTH: TrendStrengthClass,
        MarketDimension.VOLATILITY_CONDITION: VolatilityConditionClass,
        MarketDimension.ENVIRONMENTAL_STABILITY: EnvironmentalStabilityClass,
    }
    dimensions = []
    for dimension, selected in selections.items():
        enum_type = enum_by_dimension[dimension]
        remainder = Decimal("0.10")
        values = {item.value: remainder for item in enum_type}
        confidence = Decimal(1) - remainder * Decimal(len(values) - 1)
        values[selected.value] = confidence
        dimensions.append(
            DimensionAssessment(
                dimension=dimension,
                timeframe=Layer1Timeframe.MICRO,
                candidate_class=selected,
                published_class=selected,
                class_probabilities=values,
                confidence=confidence,
                candidate_margin=confidence - remainder,
                input_quality=FeatureEligibility.ELIGIBLE,
            )
        )
    return Layer1Assessment(
        assessment_id=f"layer1-{model_snapshot.symbol}-{model_snapshot.candle_close_time_utc.isoformat()}",
        symbol=model_snapshot.symbol,
        source=model_snapshot.source,
        reference_time_utc=model_snapshot.candle_close_time_utc,
        available_at_utc=NOW,
        feature_set_version="layer1-candidate-v1",
        model_bundle_version="layer1-bundle-1",
        availability=AssessmentAvailability.DEGRADED,
        dimensions=tuple(dimensions),
    )
