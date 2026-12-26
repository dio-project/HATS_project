from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.inference import ValidatedModelInput
from hats_api.layer1.contracts import DirectionClass
from hats_api.layer2.classification import classify_phase, PhaseDecisionPolicy
from hats_api.layer2.contracts import MarketPhase
from hats_api.layer2.model_contract import PHASE_FEATURES
from hats_api.layer2.persistence import (
    Layer2PersistenceConflict,
    Layer2PhaseStore,
)
from hats_api.storage import ConfigStore


NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)


def make_prediction(confidence=Decimal("0.80")):
    remaining = (Decimal(1) - confidence) / Decimal(4)
    probabilities = {phase.value: remaining for phase in MarketPhase}
    probabilities[MarketPhase.TREND_CONTINUATION.value] = confidence
    model_input = ValidatedModelInput(
        layer="layer2_phase",
        model_id="phase-model",
        model_version="1.0.0",
        symbol="EURUSD",
        timeframe="1h",
        source="feed-a",
        feature_set_version="core-v1",
        feature_schema_version=1,
        candle_close_time_utc=NOW - timedelta(hours=1),
        input_digest="a" * 64,
        feature_digest="b" * 64,
        features={name: Decimal("0.1") for name in PHASE_FEATURES},
    )
    return classify_phase(
        model_input,
        probabilities=probabilities,
        layer1_assessment=layer1_context(model_input),
        model_artifact_sha256="c" * 64,
        policy=PhaseDecisionPolicy(
            minimum_confidence=Decimal("0.60"),
            minimum_margin=Decimal("0.15"),
            maximum_normalized_entropy=Decimal("0.80"),
        ),
        available_at_utc=NOW,
    )


@pytest.fixture
def phase_store(tmp_path):
    config_store = ConfigStore(f"sqlite:///{tmp_path / 'layer2.db'}")
    return Layer2PhaseStore(config_store)


def test_phase_store_persists_idempotently_and_restores_history(phase_store):
    prediction = make_prediction()

    first = phase_store.persist(prediction)
    second = phase_store.persist(prediction)

    assert first.status == "stored"
    assert second.status == "existing"
    assert first.record_id == second.record_id
    assert phase_store.get_latest("eurusd", "feed-a") == prediction
    assert phase_store.get_history("EURUSD", "feed-a") == [prediction]


def test_phase_store_rejects_same_model_identity_with_changed_payload(phase_store):
    phase_store.persist(make_prediction())

    with pytest.raises(Layer2PersistenceConflict, match="different payload"):
        phase_store.persist(make_prediction(Decimal("0.75")))


def test_phase_history_limit_is_validated(phase_store):
    with pytest.raises(ValueError, match="limit"):
        phase_store.get_history("EURUSD", "feed-a", limit=0)



def layer1_context(model_snapshot, direction=DirectionClass.BULLISH):
    from hats_api.layer1.contracts import (
        AssessmentAvailability,
        DimensionAssessment,
        FeatureEligibility,
        Layer1Assessment,
        Layer1Timeframe,
        MarketDimension,
    )

    confidence = Decimal("0.80")
    remainder = Decimal("0.10")
    values = {item.value: remainder for item in DirectionClass}
    values[direction.value] = confidence
    return Layer1Assessment(
        assessment_id=f"layer1-{model_snapshot.symbol}-{model_snapshot.candle_close_time_utc.isoformat()}",
        symbol=model_snapshot.symbol,
        source=model_snapshot.source,
        reference_time_utc=model_snapshot.candle_close_time_utc,
        available_at_utc=NOW,
        feature_set_version="layer1-candidate-v1",
        model_bundle_version="layer1-bundle-1",
        availability=AssessmentAvailability.DEGRADED,
        dimensions=(
            DimensionAssessment(
                dimension=MarketDimension.DIRECTION,
                timeframe=Layer1Timeframe.MICRO,
                candidate_class=direction,
                published_class=direction,
                class_probabilities=values,
                confidence=confidence,
                candidate_margin=Decimal("0.70"),
                input_quality=FeatureEligibility.ELIGIBLE,
            ),
        ),
    )
