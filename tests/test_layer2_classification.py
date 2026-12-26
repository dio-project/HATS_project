from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.inference import ValidatedModelInput
from hats_api.layer1.contracts import DirectionClass
from hats_api.layer2.classification import (
    PhaseClassificationError,
    PhaseDecisionPolicy,
    classify_phase,
)
from hats_api.layer2.contracts import (
    MarketPhase,
    PhaseDirection,
    PhasePublicationStatus,
)
from hats_api.layer2.model_contract import PHASE_FEATURES


NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)
ARTIFACT = "a" * 64
FEATURE_DIGEST = "b" * 64


def model_input(**overrides):
    payload = {
        "layer": "layer2_phase",
        "model_id": "phase-catboost",
        "model_version": "1.2.0",
        "symbol": "eurusd",
        "timeframe": "1h",
        "source": "test-feed",
        "feature_set_version": "core-v1",
        "feature_schema_version": 1,
        "candle_close_time_utc": NOW - timedelta(hours=1),
        "input_digest": "c" * 64,
        "feature_digest": FEATURE_DIGEST,
        "features": {name: Decimal("0.1") for name in PHASE_FEATURES},
    }
    payload.update(overrides)
    return ValidatedModelInput.model_validate(payload)


def policy(**overrides):
    payload = {
        "minimum_confidence": Decimal("0.60"),
        "minimum_margin": Decimal("0.15"),
        "maximum_normalized_entropy": Decimal("0.80"),
    }
    payload.update(overrides)
    return PhaseDecisionPolicy(**payload)


def probabilities(candidate=MarketPhase.TREND_CONTINUATION, confidence=Decimal("0.80")):
    remaining = (Decimal(1) - confidence) / Decimal(4)
    values = {phase.value: remaining for phase in MarketPhase}
    values[candidate.value] = confidence
    return values


def test_phase_classifier_publishes_confident_directional_phase():
    result = classify_phase(
        model_input(),
        probabilities=probabilities(),
        layer1_assessment=layer1_context(model_input()),
        model_artifact_sha256=ARTIFACT,
        policy=policy(),
        available_at_utc=NOW,
    )

    assert result.symbol == "EURUSD"
    assert result.timeframe == "1h"
    assert result.published_phase is MarketPhase.TREND_CONTINUATION
    assert result.direction is PhaseDirection.BULLISH
    assert result.publication_status is PhasePublicationStatus.PUBLISHED
    assert result.confidence == Decimal("0.80")
    assert len(result.feature_digest) == 64


def test_no_trade_class_is_published_even_when_other_gates_are_not_met():
    result = classify_phase(
        model_input(),
        probabilities=probabilities(MarketPhase.NO_TRADE, Decimal("0.30")),
        layer1_assessment=layer1_context(model_input(), DirectionClass.NEUTRAL),
        model_artifact_sha256=ARTIFACT,
        policy=policy(),
        available_at_utc=NOW,
    )

    assert result.published_phase is MarketPhase.NO_TRADE
    assert result.publication_status is PhasePublicationStatus.PUBLISHED


def test_low_confidence_and_low_margin_abstain():
    result = classify_phase(
        model_input(),
        probabilities=probabilities(confidence=Decimal("0.30")),
        layer1_assessment=layer1_context(model_input()),
        model_artifact_sha256=ARTIFACT,
        policy=policy(),
        available_at_utc=NOW,
    )

    assert result.published_phase is None
    assert result.publication_status is PhasePublicationStatus.ABSTAINED
    assert "below_minimum_confidence" in result.abstention_reasons
    assert "below_minimum_margin" in result.abstention_reasons


def test_directional_phase_abstains_without_directional_layer1_context():
    result = classify_phase(
        model_input(),
        probabilities=probabilities(),
        layer1_assessment=layer1_context(model_input(), DirectionClass.NEUTRAL),
        model_artifact_sha256=ARTIFACT,
        policy=policy(),
        available_at_utc=NOW,
    )

    assert result.published_phase is None
    assert result.abstention_reasons == ("directional_layer1_context_unavailable",)


@pytest.mark.parametrize(
    "values",
    [
        {"trend_continuation": Decimal("1")},
        {**probabilities(), "no_trade": Decimal("NaN")},
        {**probabilities(), "no_trade": Decimal("0.5")},
    ],
)
def test_classifier_rejects_incomplete_nonfinite_or_unnormalized_probabilities(values):
    with pytest.raises(PhaseClassificationError):
        classify_phase(
            model_input(),
            probabilities=values,
            layer1_assessment=layer1_context(model_input()),
            model_artifact_sha256=ARTIFACT,
            policy=policy(),
            available_at_utc=NOW,
        )


def test_classifier_rejects_non_1h_or_wrong_layer_inputs():
    with pytest.raises(PhaseClassificationError, match="1H"):
        classify_phase(
            model_input(timeframe="15m"),
            probabilities=probabilities(),
            layer1_assessment=layer1_context(model_input()),
            model_artifact_sha256=ARTIFACT,
            policy=policy(),
            available_at_utc=NOW,
        )
    with pytest.raises(PhaseClassificationError, match="Layer 2"):
        classify_phase(
            model_input(layer="layer1_environment"),
            probabilities=probabilities(),
            layer1_assessment=layer1_context(model_input()),
            model_artifact_sha256=ARTIFACT,
            policy=policy(),
            available_at_utc=NOW,
        )


def test_phase_policy_rejects_float_thresholds():
    with pytest.raises(PhaseClassificationError, match="Decimal"):
        PhaseDecisionPolicy(0.6, Decimal("0.1"), Decimal("0.8"))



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



def test_layer1_assessment_must_be_aligned_and_available():
    snapshot = model_input()
    mismatched = layer1_context(snapshot).model_copy(
        update={"reference_time_utc": snapshot.candle_close_time_utc - timedelta(hours=1)}
    )
    with pytest.raises(PhaseClassificationError, match="reference timestamp"):
        classify_phase(
            snapshot,
            probabilities=probabilities(),
            layer1_assessment=mismatched,
            model_artifact_sha256=ARTIFACT,
            policy=policy(),
            available_at_utc=NOW,
        )

    future_layer1 = layer1_context(snapshot).model_copy(
        update={"available_at_utc": NOW + timedelta(minutes=1)}
    )
    with pytest.raises(PhaseClassificationError, match="not yet available"):
        classify_phase(
            snapshot,
            probabilities=probabilities(),
            layer1_assessment=future_layer1,
            model_artifact_sha256=ARTIFACT,
            policy=policy(),
            available_at_utc=NOW,
        )


def test_classifier_rejects_noncanonical_feature_names():
    snapshot = model_input(features={"unexpected": Decimal("0.1")})
    with pytest.raises(PhaseClassificationError, match="canonical Layer 2 feature schema"):
        classify_phase(
            snapshot,
            probabilities=probabilities(),
            layer1_assessment=layer1_context(snapshot),
            model_artifact_sha256=ARTIFACT,
            policy=policy(),
            available_at_utc=NOW,
        )
