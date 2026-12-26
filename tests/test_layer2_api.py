from datetime import UTC, datetime, timedelta
from decimal import Decimal

from fastapi.testclient import TestClient

import hats_api.main as main
from hats_api.inference import ValidatedModelInput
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
)
from hats_api.layer2.classification import PhaseDecisionPolicy, classify_phase
from hats_api.layer2.contracts import MarketPhase
from hats_api.layer2.model_contract import PHASE_FEATURES
from hats_api.layer2.persistence import Layer2PhaseStore
from hats_api.storage import ConfigStore


NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)


def make_prediction():
    confidence = Decimal("0.80")
    probabilities = {
        MarketPhase.TREND_CONTINUATION.value: confidence,
        MarketPhase.TREND_PULLBACK.value: Decimal("0.05"),
        MarketPhase.RANGE_ROTATION.value: Decimal("0.05"),
        MarketPhase.BREAKOUT.value: Decimal("0.05"),
        MarketPhase.NO_TRADE.value: Decimal("0.05"),
    }
    model_input = ValidatedModelInput(
        layer="layer2_phase",
        model_id="phase-model",
        model_version="1.0.0",
        symbol="EURUSD",
        timeframe="1h",
        source="api-test",
        feature_set_version="core-v1",
        feature_schema_version=1,
        candle_close_time_utc=NOW - timedelta(hours=1),
        input_digest="a" * 64,
        feature_digest="b" * 64,
        features={name: Decimal("0.1") for name in PHASE_FEATURES},
    )
    layer1 = Layer1Assessment(
        assessment_id="layer1-api-test",
        symbol="EURUSD",
        source="api-test",
        reference_time_utc=model_input.candle_close_time_utc,
        available_at_utc=NOW,
        feature_set_version="layer1-candidate-v1",
        model_bundle_version="layer1-bundle-1",
        availability=AssessmentAvailability.DEGRADED,
        dimensions=(
            DimensionAssessment(
                dimension=MarketDimension.DIRECTION,
                timeframe=Layer1Timeframe.MICRO,
                candidate_class=DirectionClass.BULLISH,
                published_class=DirectionClass.BULLISH,
                class_probabilities={
                    "bullish": Decimal("0.80"),
                    "bearish": Decimal("0.10"),
                    "neutral": Decimal("0.10"),
                },
                confidence=Decimal("0.80"),
                candidate_margin=Decimal("0.70"),
                input_quality=FeatureEligibility.ELIGIBLE,
            ),
            DimensionAssessment(
                dimension=MarketDimension.MARKET_STRUCTURE,
                timeframe=Layer1Timeframe.MICRO,
                candidate_class=MarketStructureClass.TRENDING,
                published_class=MarketStructureClass.TRENDING,
                class_probabilities={
                    "trending": Decimal("0.80"),
                    "ranging": Decimal("0.10"),
                    "transitional": Decimal("0.10"),
                },
                confidence=Decimal("0.80"),
                candidate_margin=Decimal("0.70"),
                input_quality=FeatureEligibility.ELIGIBLE,
            ),
            DimensionAssessment(
                dimension=MarketDimension.TREND_STRENGTH,
                timeframe=Layer1Timeframe.MICRO,
                candidate_class=TrendStrengthClass.MODERATE,
                published_class=TrendStrengthClass.MODERATE,
                class_probabilities={
                    "strong": Decimal("0.10"),
                    "moderate": Decimal("0.70"),
                    "weak": Decimal("0.10"),
                    "absent": Decimal("0.10"),
                },
                confidence=Decimal("0.70"),
                candidate_margin=Decimal("0.60"),
                input_quality=FeatureEligibility.ELIGIBLE,
            ),
            DimensionAssessment(
                dimension=MarketDimension.VOLATILITY_CONDITION,
                timeframe=Layer1Timeframe.MICRO,
                candidate_class=VolatilityConditionClass.NORMAL,
                published_class=VolatilityConditionClass.NORMAL,
                class_probabilities={
                    "low": Decimal("0.10"),
                    "normal": Decimal("0.70"),
                    "high": Decimal("0.10"),
                    "extreme": Decimal("0.10"),
                },
                confidence=Decimal("0.70"),
                candidate_margin=Decimal("0.60"),
                input_quality=FeatureEligibility.ELIGIBLE,
            ),
            DimensionAssessment(
                dimension=MarketDimension.ENVIRONMENTAL_STABILITY,
                timeframe=Layer1Timeframe.MICRO,
                candidate_class=EnvironmentalStabilityClass.STABLE,
                published_class=EnvironmentalStabilityClass.STABLE,
                class_probabilities={
                    "stable": Decimal("0.70"),
                    "deteriorating": Decimal("0.10"),
                    "unstable": Decimal("0.10"),
                    "transitioning": Decimal("0.10"),
                },
                confidence=Decimal("0.70"),
                candidate_margin=Decimal("0.60"),
                input_quality=FeatureEligibility.ELIGIBLE,
            ),
        ),
    )
    return classify_phase(
        model_input,
        probabilities=probabilities,
        layer1_assessment=layer1,
        model_artifact_sha256="c" * 64,
        policy=PhaseDecisionPolicy(
            minimum_confidence=Decimal("0.60"),
            minimum_margin=Decimal("0.15"),
            maximum_normalized_entropy=Decimal("0.80"),
        ),
        available_at_utc=NOW,
    )


def test_layer2_phase_read_endpoints_are_source_scoped(monkeypatch, tmp_path):
    phase_store = Layer2PhaseStore(
        ConfigStore(f"sqlite:///{tmp_path / 'api-layer2.db'}")
    )
    monkeypatch.setattr(main, "layer2_phase_store", phase_store)
    client = TestClient(main.app)

    missing = client.get(
        "/api/layer2/phase/latest",
        params={"symbol": "EURUSD", "source": "api-test"},
    )
    assert missing.status_code == 404

    phase_store.persist(make_prediction())
    latest = client.get(
        "/api/layer2/phase/latest",
        params={"symbol": "EURUSD", "source": "api-test"},
    )
    history = client.get(
        "/api/layer2/phase/history",
        params={"symbol": "EURUSD", "source": "api-test", "limit": 10},
    )

    assert latest.status_code == 200
    assert latest.json()["published_phase"] == "trend_continuation"
    assert history.status_code == 200
    assert len(history.json()["assessments"]) == 1

    wrong_source = client.get(
        "/api/layer2/phase/latest",
        params={"symbol": "EURUSD", "source": "other-feed"},
    )
    assert wrong_source.status_code == 404
