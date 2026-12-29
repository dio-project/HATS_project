from datetime import UTC, datetime, timedelta
import hashlib
import json
from decimal import Decimal

import pytest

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
    ModelFamily,
    TrendStrengthClass,
    VolatilityConditionClass,
    VolatilityDynamicsClass,
)
from hats_api.layer1.market_primitives import MidpointOHLC
from hats_api.layer1.persistence import Layer1AssessmentStore
from hats_api.layer2.contracts import (
    Layer2DecisionPolicy,
    Layer2FeatureVector,
    Layer2PhaseLabel,
    Layer2PhasePrediction,
    Layer2TrainingSample,
    MarketPhase,
    PhaseDecisionStatus,
)
from hats_api.layer2.dataset import (
    Layer2DatasetError,
    Layer2SplitPolicy,
    split_layer2_dataset,
)
from hats_api.layer2.decision import (
    decide_market_phase,
    layer2_decision_policy_digest,
    layer2_phase_decision_id,
)
from hats_api.layer2.feature_persistence import (
    Layer2FeaturePersistenceError,
    Layer2FeatureVectorStore,
)
from hats_api.layer2.service import (
    Layer2InferenceService,
    Layer2OutOfOrderAssessment,
    Layer2ProcessingError,
    Layer2ProcessingStatus,
)
from hats_api.layer2.evaluation import (
    Layer2EvaluationError,
    Layer2EvaluationSample,
    evaluate_layer2_predictions,
)
from hats_api.layer2.features import (
    Layer2FeatureProjectionError,
    build_layer2_feature_vector,
)
from hats_api.layer2.inference import infer_market_phase
from hats_api.layer2.labeling import (
    Layer2ForwardLabelPolicy,
    Layer2LabelingError,
    Layer2ForwardOutcome,
    label_forward_outcome,
    layer2_label_policy_digest,
)
from hats_api.layer2.manifest import (
    Layer2ModelCompatibilityError,
    Layer2ModelManifest,
    Layer2ModelState,
)
from hats_api.layer2.manifest_store import (
    Layer2ModelManifestStore,
    Layer2ModelRegistryConflict,
)
from hats_api.layer2.outcome import Layer2OutcomeError, measure_forward_outcome
from hats_api.layer2.persistence import (
    Layer2AssessmentNotFound,
    Layer2PersistenceConflict,
    Layer2PersistenceError,
    Layer2PhaseStore,
)
from hats_api.layer2.training import Layer2LightGBMPredictor
from hats_api.layer2.training_data import build_layer2_training_sample
from hats_api.storage import ConfigStore

START = datetime(2026, 1, 1, tzinfo=UTC)
CLASSES = {
    MarketDimension.DIRECTION: DirectionClass,
    MarketDimension.TREND_STRENGTH: TrendStrengthClass,
    MarketDimension.VOLATILITY_CONDITION: VolatilityConditionClass,
    MarketDimension.VOLATILITY_DYNAMICS: VolatilityDynamicsClass,
    MarketDimension.MARKET_STRUCTURE: MarketStructureClass,
    MarketDimension.ENVIRONMENTAL_STABILITY: EnvironmentalStabilityClass,
}
SELECTED = {
    MarketDimension.DIRECTION: DirectionClass.BULLISH,
    MarketDimension.TREND_STRENGTH: TrendStrengthClass.STRONG,
    MarketDimension.VOLATILITY_CONDITION: VolatilityConditionClass.NORMAL,
    MarketDimension.VOLATILITY_DYNAMICS: VolatilityDynamicsClass.STABLE,
    MarketDimension.MARKET_STRUCTURE: MarketStructureClass.TRENDING,
    MarketDimension.ENVIRONMENTAL_STABILITY: EnvironmentalStabilityClass.STABLE,
}


def make_assessment(
    index=0,
    *,
    availability=AssessmentAvailability.FULL,
    symbol="EURUSD",
):
    reference = START + timedelta(hours=index)
    dimensions = tuple(
        DimensionAssessment(
            dimension=dimension,
            timeframe=timeframe,
            candidate_class=SELECTED[dimension],
            published_class=SELECTED[dimension],
            class_probabilities={
                item.value: (
                    Decimal(1) if item is SELECTED[dimension] else Decimal(0)
                )
                for item in CLASSES[dimension]
            },
            confidence=Decimal(1),
            normalized_entropy=Decimal(0),
            model_disagreement=Decimal(0),
            candidate_margin=Decimal(1),
            input_quality=FeatureEligibility.ELIGIBLE,
        )
        for timeframe in Layer1Timeframe
        for dimension in MarketDimension
    )
    return Layer1Assessment(
        assessment_id=f"l1-assessment-{index}",
        symbol=symbol,
        reference_time_utc=reference,
        available_at_utc=reference + timedelta(seconds=2),
        feature_set_version="l1-feature-set-v1",
        model_bundle_version="l1-bundle-v1",
        availability=availability,
        dimensions=dimensions,
    )


def make_policy():
    return Layer2DecisionPolicy(
        entry_min_confidence=Decimal("0.65"),
        exit_min_confidence=Decimal("0.45"),
        entry_min_margin=Decimal("0.25"),
        exit_min_margin=Decimal("-0.05"),
        entry_max_entropy=Decimal("0.75"),
        exit_max_entropy=Decimal("0.90"),
        max_model_disagreement=Decimal("0.20"),
    )


def make_prediction(features, probabilities=None, **overrides):
    if probabilities is None:
        probabilities = {
            MarketPhase.TREND_IMPULSE: Decimal("0.05"),
            MarketPhase.TREND_PULLBACK: Decimal("0.85"),
            MarketPhase.RANGE_ROTATION: Decimal("0.03"),
            MarketPhase.BREAKOUT_TRANSITION: Decimal("0.03"),
            MarketPhase.REVERSAL_TRANSITION: Decimal("0.02"),
            MarketPhase.UNRESOLVED: Decimal("0.02"),
        }
    values = {
        "symbol": features.symbol,
        "source_assessment_id": features.source_assessment_id,
        "feature_vector_id": features.vector_id,
        "reference_time_utc": features.reference_time_utc,
        "available_at_utc": features.available_at_utc + timedelta(seconds=1),
        "model_family": ModelFamily.LIGHTGBM,
        "model_id": "layer2-phase",
        "model_version": "v1",
        "artifact_sha256": "a" * 64,
        "calibration_version": "cal-v1",
        "probabilities": probabilities,
        "model_disagreement": Decimal("0.05"),
        "model_healthy": True,
        "distribution_shift_detected": False,
    }
    values.update(overrides)
    return Layer2PhasePrediction(**values)


def make_sample(index, horizon=timedelta(minutes=30)):
    features = build_layer2_feature_vector(make_assessment(index))
    reference = features.reference_time_utc
    outcome_json = json.dumps(
        {
            "symbol": features.symbol,
            "source_assessment_id": features.source_assessment_id,
            "reference_time_utc": reference.isoformat(),
            "target_end_time_utc": (reference + horizon).isoformat(),
            "target_bar_count": 4,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    outcome_digest = hashlib.sha256(outcome_json.encode("utf-8")).hexdigest()
    label = Layer2PhaseLabel(
        label_id=f"label-{index}",
        symbol=features.symbol,
        source_assessment_id=features.source_assessment_id,
        reference_time_utc=reference,
        target_end_time_utc=reference + horizon,
        target_window_bars=4,
        outcome_digest=outcome_digest,
        outcome_json=outcome_json,
        label_policy_digest="b" * 64,
        phase=MarketPhase.TREND_PULLBACK,
        method="forward-path-outcome",
        version="v1",
    )
    return Layer2TrainingSample(features=features, label=label)


def test_layer2_projection_builds_complete_63_feature_vector():
    features = build_layer2_feature_vector(make_assessment())

    assert len(features.values) == 63
    assert features.schema_version == "layer2-l1-context-v1"
    assert features.values["l1.macro.direction.bullish"] == Decimal(1)
    assert features.values["l1.micro.market_structure.trending"] == Decimal(1)


def test_layer2_projection_rejects_degraded_layer1_assessment():
    with pytest.raises(Layer2FeatureProjectionError, match="fully available"):
        build_layer2_feature_vector(
            make_assessment(availability=AssessmentAvailability.DEGRADED)
        )


def test_layer2_projection_rejects_missing_dimension():
    assessment = make_assessment()
    incomplete = assessment.model_copy(
        update={"dimensions": assessment.dimensions[:-1]}
    )
    with pytest.raises(Layer2FeatureProjectionError, match="all six"):
        build_layer2_feature_vector(incomplete)


def test_layer2_decision_publishes_confident_calibrated_phase():
    features = build_layer2_feature_vector(make_assessment())
    decision = decide_market_phase(
        make_prediction(features),
        features=features,
        policy=make_policy(),
    )

    assert decision.status is PhaseDecisionStatus.PUBLISHED
    assert decision.published_phase is MarketPhase.TREND_PULLBACK
    assert decision.confidence == Decimal("0.85")
    assert decision.probabilities[MarketPhase.TREND_PULLBACK] == Decimal("0.85")
    assert decision.calibration_version == "cal-v1"
    assert decision.decision_policy_digest == layer2_decision_policy_digest(make_policy())
    assert decision.model_healthy is True
    assert decision.distribution_shift_detected is False
    assert decision.decision_id == layer2_phase_decision_id(
        decision.model_dump(mode="json", exclude={"decision_id"})
    )


def test_layer2_decision_abstains_on_distribution_shift():
    features = build_layer2_feature_vector(make_assessment())
    decision = decide_market_phase(
        make_prediction(features, distribution_shift_detected=True),
        features=features,
        policy=make_policy(),
    )

    assert decision.status is PhaseDecisionStatus.ABSTAINED
    assert decision.published_phase is None
    assert "distribution_shift_detected" in decision.reasons


def test_layer2_decision_abstains_on_high_model_disagreement():
    features = build_layer2_feature_vector(make_assessment())
    decision = decide_market_phase(
        make_prediction(features, model_disagreement=Decimal("0.50")),
        features=features,
        policy=make_policy(),
    )

    assert decision.status is PhaseDecisionStatus.ABSTAINED
    assert "model_disagreement_exceeded" in decision.reasons


def test_layer2_decision_retains_previous_phase_with_exit_hysteresis():
    features = build_layer2_feature_vector(make_assessment())
    probabilities = {
        MarketPhase.TREND_IMPULSE: Decimal("0.48"),
        MarketPhase.TREND_PULLBACK: Decimal("0.45"),
        MarketPhase.RANGE_ROTATION: Decimal("0.03"),
        MarketPhase.BREAKOUT_TRANSITION: Decimal("0.02"),
        MarketPhase.REVERSAL_TRANSITION: Decimal("0.01"),
        MarketPhase.UNRESOLVED: Decimal("0.01"),
    }
    decision = decide_market_phase(
        make_prediction(features, probabilities=probabilities),
        features=features,
        policy=make_policy(),
        previous_published_phase=MarketPhase.TREND_PULLBACK,
    )

    assert decision.candidate_phase is MarketPhase.TREND_IMPULSE
    assert decision.published_phase is MarketPhase.TREND_PULLBACK
    assert "hysteresis_retained_previous_phase" in decision.reasons


def test_layer2_decision_rejects_prediction_from_different_feature_vector():
    features = build_layer2_feature_vector(make_assessment())
    prediction = make_prediction(features).model_copy(
        update={"feature_vector_id": "b" * 64}
    )
    with pytest.raises(ValueError, match="provenance"):
        decide_market_phase(prediction, features=features, policy=make_policy())


def test_layer2_dataset_split_is_chronological_and_purged():
    samples = [make_sample(index) for index in range(20)]
    split = split_layer2_dataset(
        samples,
        policy=Layer2SplitPolicy(
            validation_fraction=Decimal("0.20"),
            test_fraction=Decimal("0.20"),
            embargo=timedelta(0),
        ),
    )

    assert len(split.train) == 12
    assert len(split.validation) == 4
    assert len(split.test) == 4
    assert split.purged_train_count == 0
    assert split.purged_validation_count == 0
    assert split.train[-1].label.target_end_time_utc < split.validation[0].features.reference_time_utc
    assert split.validation[-1].label.target_end_time_utc < split.test[0].features.reference_time_utc


def test_layer2_dataset_split_purges_overlapping_forward_label_windows():
    samples = [
        make_sample(index, horizon=timedelta(hours=3))
        for index in range(20)
    ]
    split = split_layer2_dataset(
        samples,
        policy=Layer2SplitPolicy(
            validation_fraction=Decimal("0.20"),
            test_fraction=Decimal("0.20"),
            embargo=timedelta(0),
        ),
    )

    assert split.purged_train_count > 0
    assert split.purged_validation_count > 0
    assert split.train[-1].label.target_end_time_utc < split.validation[0].features.reference_time_utc
    assert split.validation[-1].label.target_end_time_utc < split.test[0].features.reference_time_utc


def test_layer2_dataset_rejects_mixed_label_methods():
    samples = [make_sample(index) for index in range(10)]
    modified_label = samples[-1].label.model_copy(update={"method": "other-method"})
    samples[-1] = Layer2TrainingSample(
        features=samples[-1].features,
        label=modified_label,
    )
    with pytest.raises(Layer2DatasetError, match="label method"):
        split_layer2_dataset(
            samples,
            policy=Layer2SplitPolicy(
                validation_fraction=Decimal("0.20"),
                test_fraction=Decimal("0.20"),
                embargo=timedelta(0),
            ),
        )


def test_layer2_persistence_is_idempotent_and_source_linked():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        assessment = make_assessment()
        Layer1AssessmentStore(config).persist_assessment(assessment)
        features = build_layer2_feature_vector(assessment)
        decision = decide_market_phase(
            make_prediction(features),
            features=features,
            policy=make_policy(),
        )
        Layer2FeatureVectorStore(config).persist(features)
        store = Layer2PhaseStore(config)

        assert store.persist(decision) == "stored"
        assert store.persist(decision) == "existing"
        assert store.get(decision.decision_id) == decision
        assert store.get_history(symbol="EURUSD") == [decision]

        conflicting = decision.model_copy(update={"reasons": ("different",)})
        with pytest.raises(Layer2PersistenceConflict):
            store.persist(conflicting)
    finally:
        config.engine.dispose()


def test_layer2_persistence_requires_previously_persisted_feature_vector():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        assessment = make_assessment()
        Layer1AssessmentStore(config).persist_assessment(assessment)
        features = build_layer2_feature_vector(assessment)
        decision = decide_market_phase(
            make_prediction(features),
            features=features,
            policy=make_policy(),
        )

        with pytest.raises(Layer2PersistenceError, match="feature vector must be persisted"):
            Layer2PhaseStore(config).persist(decision)
    finally:
        config.engine.dispose()


def test_layer2_persistence_rejects_missing_layer1_assessment():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        features = build_layer2_feature_vector(make_assessment())
        decision = decide_market_phase(
            make_prediction(features),
            features=features,
            policy=make_policy(),
        )
        with pytest.raises(Layer2AssessmentNotFound):
            Layer2PhaseStore(config).persist(decision)
    finally:
        config.engine.dispose()



def make_label_policy():
    return Layer2ForwardLabelPolicy(
        version="forward-outcome-v1",
        target_window_bars=4,
        reversal_min_move_atr=Decimal("1.0"),
        reversal_min_efficiency=Decimal("0.55"),
        breakout_min_move_atr=Decimal("1.2"),
        breakout_min_expansion_ratio=Decimal("1.5"),
        pullback_min_depth_atr=Decimal("0.3"),
        pullback_max_depth_atr=Decimal("1.5"),
        pullback_min_continuation_atr=Decimal("0.8"),
        pullback_max_adverse_atr=Decimal("1.0"),
        impulse_min_move_atr=Decimal("1.5"),
        impulse_min_efficiency=Decimal("0.7"),
        impulse_max_adverse_atr=Decimal("0.5"),
        impulse_max_pullback_depth_atr=Decimal("0.25"),
        range_max_net_move_atr=Decimal("0.5"),
        range_min_excursion_atr=Decimal("0.4"),
        range_max_expansion_ratio=Decimal("1.2"),
    )


def make_forward_outcome(**overrides):
    values = {
        "symbol": "EURUSD",
        "source_assessment_id": "l1-assessment-0",
        "reference_time_utc": START,
        "reference_context_available_at_utc": START,
        "session_close_time_utc": START + timedelta(days=1),
        "session_schedule_version": "test-session-calendar-v1",
        "target_end_time_utc": START + timedelta(hours=8),
        "target_bar_count": 4,
        "atr_at_reference": Decimal(1),
        "trend_direction": DirectionClass.BULLISH,
        "trend_aligned_net_return_atr": Decimal("1.0"),
        "max_favorable_excursion_atr": Decimal("1.4"),
        "max_adverse_excursion_atr": Decimal("0.7"),
        "path_efficiency": Decimal("0.65"),
        "range_expansion_ratio": Decimal("1.0"),
        "pullback_depth_atr": Decimal("0.8"),
        "continuation_after_pullback_atr": Decimal("1.0"),
        "breakout_confirmed": False,
        "reversal_confirmed": False,
    }
    values.update(overrides)
    return Layer2ForwardOutcome(**values)


def test_forward_labeler_identifies_trend_pullback():
    label = label_forward_outcome(
        make_forward_outcome(),
        policy=make_label_policy(),
    )

    assert label.phase is MarketPhase.TREND_PULLBACK
    assert label.method == "forward-outcome"
    assert label.version == "forward-outcome-v1"


def test_forward_labeler_prioritizes_confirmed_reversal():
    label = label_forward_outcome(
        make_forward_outcome(
            trend_aligned_net_return_atr=Decimal("-1.4"),
            path_efficiency=Decimal("0.8"),
            reversal_confirmed=True,
            breakout_confirmed=True,
            range_expansion_ratio=Decimal("2.0"),
        ),
        policy=make_label_policy(),
    )

    assert label.phase is MarketPhase.REVERSAL_TRANSITION


def test_forward_labeler_identifies_breakout_transition():
    label = label_forward_outcome(
        make_forward_outcome(
            trend_aligned_net_return_atr=Decimal("1.4"),
            range_expansion_ratio=Decimal("1.8"),
            breakout_confirmed=True,
        ),
        policy=make_label_policy(),
    )

    assert label.phase is MarketPhase.BREAKOUT_TRANSITION


def test_forward_labeler_identifies_trend_impulse():
    label = label_forward_outcome(
        make_forward_outcome(
            trend_aligned_net_return_atr=Decimal("2.0"),
            max_adverse_excursion_atr=Decimal("0.2"),
            path_efficiency=Decimal("0.9"),
            pullback_depth_atr=Decimal("0.1"),
            continuation_after_pullback_atr=Decimal("0.1"),
        ),
        policy=make_label_policy(),
    )

    assert label.phase is MarketPhase.TREND_IMPULSE


def test_forward_labeler_identifies_range_rotation():
    label = label_forward_outcome(
        make_forward_outcome(
            trend_aligned_net_return_atr=Decimal("0.1"),
            max_favorable_excursion_atr=Decimal("0.8"),
            max_adverse_excursion_atr=Decimal("0.7"),
            range_expansion_ratio=Decimal("0.9"),
            pullback_depth_atr=Decimal("0.1"),
        ),
        policy=make_label_policy(),
    )

    assert label.phase is MarketPhase.RANGE_ROTATION


def test_forward_labeler_abstains_on_ambiguous_path():
    label = label_forward_outcome(
        make_forward_outcome(
            trend_aligned_net_return_atr=Decimal("0.6"),
            max_favorable_excursion_atr=Decimal("0.2"),
            max_adverse_excursion_atr=Decimal("0.2"),
            path_efficiency=Decimal("0.2"),
            pullback_depth_atr=Decimal("0.1"),
            continuation_after_pullback_atr=Decimal("0.1"),
        ),
        policy=make_label_policy(),
    )

    assert label.phase is MarketPhase.UNRESOLVED


def test_forward_labeler_rejects_non_decimal_thresholds():
    values = make_label_policy().model_dump()
    values["impulse_min_move_atr"] = 1.5
    with pytest.raises(ValueError, match="must be Decimal"):
        Layer2ForwardLabelPolicy(**values)



def make_evaluation_sample(index, actual_phase, predicted_phase=None):
    features = build_layer2_feature_vector(make_assessment(index))
    predicted_phase = predicted_phase or actual_phase
    probabilities = {
        phase: (
            Decimal("0.85") if phase is predicted_phase else Decimal("0.03")
        )
        for phase in MarketPhase
    }
    prediction = make_prediction(features, probabilities=probabilities)
    reference = features.reference_time_utc
    target_end = reference + timedelta(hours=4)
    outcome_json = json.dumps(
        {
            "symbol": features.symbol,
            "source_assessment_id": features.source_assessment_id,
            "reference_time_utc": reference.isoformat(),
            "target_end_time_utc": target_end.isoformat(),
            "target_bar_count": 4,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    label = Layer2PhaseLabel(
        label_id=f"evaluation-label-{index}",
        symbol=features.symbol,
        source_assessment_id=features.source_assessment_id,
        reference_time_utc=reference,
        target_end_time_utc=target_end,
        target_window_bars=4,
        outcome_digest=hashlib.sha256(outcome_json.encode("utf-8")).hexdigest(),
        outcome_json=outcome_json,
        label_policy_digest="b" * 64,
        phase=actual_phase,
        method="forward-outcome",
        version="v1",
    )
    return Layer2EvaluationSample(prediction=prediction, label=label)


def test_layer2_evaluation_reports_classification_and_calibration_metrics():
    samples = (
        make_evaluation_sample(0, MarketPhase.TREND_PULLBACK),
        make_evaluation_sample(1, MarketPhase.RANGE_ROTATION),
    )
    report = evaluate_layer2_predictions(samples, calibration_bins=10)

    assert report.sample_count == 2
    assert report.label_policy_digest == "b" * 64
    assert report.target_window_bars == 4
    assert report.accuracy == Decimal(1)
    assert report.balanced_accuracy == Decimal(1)
    assert report.macro_f1 == Decimal(1)
    assert report.multiclass_brier_score > 0
    assert report.log_loss > 0
    assert report.expected_calibration_error == Decimal("0.15")
    assert report.per_phase[MarketPhase.TREND_PULLBACK].support == 1
    assert report.confusion_matrix[MarketPhase.RANGE_ROTATION][
        MarketPhase.RANGE_ROTATION
    ] == 1


def test_layer2_evaluation_exposes_missed_phase_classes():
    samples = (
        make_evaluation_sample(
            0,
            MarketPhase.TREND_PULLBACK,
            predicted_phase=MarketPhase.TREND_IMPULSE,
        ),
        make_evaluation_sample(
            1,
            MarketPhase.RANGE_ROTATION,
            predicted_phase=MarketPhase.TREND_IMPULSE,
        ),
    )
    report = evaluate_layer2_predictions(samples, calibration_bins=5)

    assert report.accuracy == Decimal(0)
    assert report.per_phase[MarketPhase.TREND_PULLBACK].recall == Decimal(0)
    assert report.per_phase[MarketPhase.RANGE_ROTATION].recall == Decimal(0)
    assert report.per_phase[MarketPhase.TREND_IMPULSE].predicted_count == 2


def test_layer2_evaluation_rejects_non_chronological_samples():
    samples = (
        make_evaluation_sample(1, MarketPhase.TREND_PULLBACK),
        make_evaluation_sample(0, MarketPhase.TREND_PULLBACK),
    )
    with pytest.raises(Layer2EvaluationError, match="strictly chronological"):
        evaluate_layer2_predictions(samples, calibration_bins=10)


def test_layer2_evaluation_rejects_mixed_label_policies():
    first = make_evaluation_sample(0, MarketPhase.TREND_PULLBACK)
    second = make_evaluation_sample(1, MarketPhase.TREND_PULLBACK)
    changed_label = second.label.model_copy(
        update={"label_policy_digest": "c" * 64}
    )
    samples = (
        first,
        Layer2EvaluationSample(
            prediction=second.prediction,
            label=changed_label,
        ),
    )

    with pytest.raises(Layer2EvaluationError, match="one symbol"):
        evaluate_layer2_predictions(samples, calibration_bins=10)


def test_layer2_evaluation_rejects_mixed_model_artifacts():
    first = make_evaluation_sample(0, MarketPhase.TREND_PULLBACK)
    second = make_evaluation_sample(1, MarketPhase.TREND_PULLBACK)
    changed_prediction = second.prediction.model_copy(
        update={"artifact_sha256": "b" * 64}
    )
    samples = (
        first,
        Layer2EvaluationSample(
            prediction=changed_prediction,
            label=second.label,
        ),
    )
    with pytest.raises(Layer2EvaluationError, match="one symbol, model artifact"):
        evaluate_layer2_predictions(samples, calibration_bins=10)



def test_layer2_feature_and_prediction_contracts_round_trip_json():
    features = build_layer2_feature_vector(make_assessment())
    prediction = make_prediction(features)

    assert Layer2FeatureVector.model_validate_json(features.model_dump_json()) == features
    assert Layer2PhasePrediction.model_validate_json(
        prediction.model_dump_json()
    ) == prediction


def test_layer2_decision_policy_rejects_float_thresholds():
    with pytest.raises(ValueError, match="must be Decimal"):
        Layer2DecisionPolicy(
            entry_min_confidence=0.65,
            exit_min_confidence=Decimal("0.45"),
            entry_min_margin=Decimal("0.25"),
            exit_min_margin=Decimal("-0.05"),
            entry_max_entropy=Decimal("0.75"),
            exit_max_entropy=Decimal("0.90"),
            max_model_disagreement=Decimal("0.20"),
        )



def make_bar(index, open_price, high, low, close):
    start = START + timedelta(hours=index)
    return MidpointOHLC(
        open_time_utc=start,
        close_time_utc=start + timedelta(hours=1),
        open=Decimal(str(open_price)),
        high=Decimal(str(high)),
        low=Decimal(str(low)),
        close=Decimal(str(close)),
        observation_count=1,
    )


def test_forward_path_measurement_builds_pullback_label_metrics():
    bars = (
        make_bar(0, 100, 100.5, 99.5, 100.2),
        make_bar(1, 100.2, 100.5, 99.5, 99.8),
        make_bar(2, 99.8, 101.2, 99.5, 101),
        make_bar(3, 101, 102, 100.8, 101.8),
    )
    outcome = measure_forward_outcome(
        symbol="EURUSD",
        source_assessment_id="l1-assessment-0",
        reference_time_utc=START,
        trend_direction=DirectionClass.BULLISH,
        future_bars=bars,
        expected_interval=timedelta(hours=1),
        atr_at_reference=Decimal(1),
        reference_context_available_at_utc=START,
        session_close_time_utc=START + timedelta(days=1),
        session_schedule_version="test-session-calendar-v1",
        prior_range_high=Decimal(103),
        prior_range_low=Decimal(97),
        prior_structure_invalidation=Decimal(98),
    )

    assert outcome.trend_aligned_net_return_atr == Decimal("1.8")
    assert outcome.pullback_depth_atr == Decimal(1)
    assert outcome.continuation_after_pullback_atr == Decimal("2.5")
    assert outcome.breakout_confirmed is False
    assert outcome.reversal_confirmed is False
    assert label_forward_outcome(
        outcome,
        policy=make_label_policy(),
    ).phase is MarketPhase.TREND_PULLBACK


def test_forward_label_binds_exact_outcome_and_policy_provenance():
    bars = (
        make_bar(0, 100, 100.5, 99.5, 100.2),
        make_bar(1, 100.2, 100.5, 99.5, 99.8),
        make_bar(2, 99.8, 101.2, 99.5, 101),
        make_bar(3, 101, 102, 100.8, 101.8),
    )
    outcome = measure_forward_outcome(
        symbol="EURUSD",
        source_assessment_id="l1-assessment-0",
        reference_time_utc=START,
        trend_direction=DirectionClass.BULLISH,
        future_bars=bars,
        expected_interval=timedelta(hours=1),
        atr_at_reference=Decimal(1),
        reference_context_available_at_utc=START,
        session_close_time_utc=START + timedelta(days=1),
        session_schedule_version="test-session-calendar-v1",
        prior_range_high=Decimal(103),
        prior_range_low=Decimal(97),
        prior_structure_invalidation=Decimal(98),
    )
    policy = make_label_policy()
    label = label_forward_outcome(outcome, policy=policy)
    changed_policy = policy.model_copy(
        update={"reversal_min_move_atr": Decimal("1.1")}
    )
    changed_label = label_forward_outcome(outcome, policy=changed_policy)
    changed_outcome = outcome.model_copy(
        update={"atr_at_reference": Decimal("1.1")}
    )
    changed_outcome_label = label_forward_outcome(changed_outcome, policy=policy)

    assert label.target_window_bars == 4
    assert label.label_policy_digest == layer2_label_policy_digest(policy)
    assert label.label_policy_digest != changed_label.label_policy_digest
    assert label.outcome_digest != changed_outcome_label.outcome_digest
    assert label.label_id != changed_label.label_id
    assert label.label_id != changed_outcome_label.label_id


def test_forward_label_policy_rejects_mismatched_bar_horizon():
    bars = (
        make_bar(0, 100, 100.5, 99.5, 100.2),
        make_bar(1, 100.2, 100.5, 99.5, 99.8),
        make_bar(2, 99.8, 101.2, 99.5, 101),
        make_bar(3, 101, 102, 100.8, 101.8),
    )
    outcome = measure_forward_outcome(
        symbol="EURUSD",
        source_assessment_id="l1-assessment-0",
        reference_time_utc=START,
        trend_direction=DirectionClass.BULLISH,
        future_bars=bars,
        expected_interval=timedelta(hours=1),
        atr_at_reference=Decimal(1),
        reference_context_available_at_utc=START,
        session_close_time_utc=START + timedelta(days=1),
        session_schedule_version="test-session-calendar-v1",
    )
    wrong_horizon = make_label_policy().model_copy(
        update={"target_window_bars": 3}
    )

    with pytest.raises(Layer2LabelingError, match="bar count"):
        label_forward_outcome(outcome, policy=wrong_horizon)


def test_forward_path_measurement_detects_breakout_from_past_range():
    bars = (
        make_bar(0, 100, 100.5, 99.5, 100.2),
        make_bar(1, 100.2, 100.5, 99.5, 99.8),
        make_bar(2, 99.8, 101.8, 99.5, 101.6),
        make_bar(3, 101.6, 102, 100.8, 101.8),
    )
    outcome = measure_forward_outcome(
        symbol="EURUSD",
        source_assessment_id="l1-assessment-0",
        reference_time_utc=START,
        trend_direction=DirectionClass.BULLISH,
        future_bars=bars,
        expected_interval=timedelta(hours=1),
        atr_at_reference=Decimal(1),
        reference_context_available_at_utc=START,
        session_close_time_utc=START + timedelta(days=1),
        session_schedule_version="test-session-calendar-v1",
        prior_range_high=Decimal("101.5"),
        prior_range_low=Decimal(97),
    )

    assert outcome.breakout_confirmed is True
    policy = make_label_policy().model_copy(
        update={"breakout_min_expansion_ratio": Decimal("1.0")}
    )
    assert label_forward_outcome(
        outcome,
        policy=policy,
    ).phase is MarketPhase.BREAKOUT_TRANSITION


def test_forward_path_measurement_detects_reversal_transition():
    bars = (
        make_bar(0, 100, 100.2, 99.5, 99.8),
        make_bar(1, 99.8, 100, 98.8, 99),
        make_bar(2, 99, 99.1, 98, 98.3),
        make_bar(3, 98.3, 98.5, 97.8, 98),
    )
    outcome = measure_forward_outcome(
        symbol="EURUSD",
        source_assessment_id="l1-assessment-0",
        reference_time_utc=START,
        trend_direction=DirectionClass.BULLISH,
        future_bars=bars,
        expected_interval=timedelta(hours=1),
        atr_at_reference=Decimal(1),
        reference_context_available_at_utc=START,
        session_close_time_utc=START + timedelta(days=1),
        session_schedule_version="test-session-calendar-v1",
        prior_structure_invalidation=Decimal(99),
    )

    assert outcome.trend_aligned_net_return_atr == Decimal(-2)
    assert outcome.reversal_confirmed is True
    assert label_forward_outcome(
        outcome,
        policy=make_label_policy(),
    ).phase is MarketPhase.REVERSAL_TRANSITION


def test_forward_path_measurement_detects_clean_impulse():
    bars = (
        make_bar(0, 100, 100.8, 99.9, 100.7),
        make_bar(1, 100.7, 101.4, 100.6, 101.3),
        make_bar(2, 101.3, 102.1, 101.2, 102),
        make_bar(3, 102, 102.8, 101.9, 102.7),
    )
    outcome = measure_forward_outcome(
        symbol="EURUSD",
        source_assessment_id="l1-assessment-0",
        reference_time_utc=START,
        trend_direction=DirectionClass.BULLISH,
        future_bars=bars,
        expected_interval=timedelta(hours=1),
        atr_at_reference=Decimal(1),
        reference_context_available_at_utc=START,
        session_close_time_utc=START + timedelta(days=1),
        session_schedule_version="test-session-calendar-v1",
        prior_range_high=Decimal(104),
        prior_range_low=Decimal(96),
    )

    assert outcome.pullback_depth_atr <= Decimal("0.25")
    assert label_forward_outcome(
        outcome,
        policy=make_label_policy(),
    ).phase is MarketPhase.TREND_IMPULSE


def test_forward_path_measurement_detects_range_rotation():
    bars = (
        make_bar(0, 100, 101, 99, 100.5),
        make_bar(1, 100.5, 101.2, 99.4, 99.7),
        make_bar(2, 99.7, 100.6, 98.9, 99.4),
        make_bar(3, 99.4, 101, 99, 100),
    )
    outcome = measure_forward_outcome(
        symbol="EURUSD",
        source_assessment_id="l1-assessment-0",
        reference_time_utc=START,
        trend_direction=DirectionClass.NEUTRAL,
        future_bars=bars,
        expected_interval=timedelta(hours=1),
        atr_at_reference=Decimal(1),
        reference_context_available_at_utc=START,
        session_close_time_utc=START + timedelta(days=1),
        session_schedule_version="test-session-calendar-v1",
        prior_range_high=Decimal(102),
        prior_range_low=Decimal(98),
    )

    assert outcome.trend_aligned_net_return_atr == Decimal(0)
    assert outcome.max_favorable_excursion_atr >= Decimal("0.4")
    assert outcome.max_adverse_excursion_atr >= Decimal("0.4")
    assert label_forward_outcome(
        outcome,
        policy=make_label_policy(),
    ).phase is MarketPhase.RANGE_ROTATION


def test_forward_path_measurement_rejects_gaps_and_future_boundary_leakage():
    bars = (
        make_bar(0, 100, 101, 99, 100.5),
        make_bar(2, 100.5, 102, 100, 101.5),
    )
    with pytest.raises(Layer2OutcomeError, match="contiguous"):
        measure_forward_outcome(
            symbol="EURUSD",
            source_assessment_id="l1-assessment-0",
            reference_time_utc=START,
            trend_direction=DirectionClass.BULLISH,
            future_bars=bars,
            expected_interval=timedelta(hours=1),
            atr_at_reference=Decimal(1),
            reference_context_available_at_utc=START,
            session_close_time_utc=START + timedelta(days=1),
            session_schedule_version="test-session-calendar-v1",
        )



def test_forward_path_measurement_rejects_session_close_crossing():
    bars = (
        make_bar(0, 100, 101, 99, 100.5),
        make_bar(1, 100.5, 102, 100, 101.5),
        make_bar(2, 101.5, 103, 101, 102.5),
        make_bar(3, 102.5, 104, 102, 103.5),
    )
    with pytest.raises(Layer2OutcomeError, match="configured session close"):
        measure_forward_outcome(
            symbol="EURUSD",
            source_assessment_id="l1-assessment-0",
            reference_time_utc=START,
            trend_direction=DirectionClass.BULLISH,
            future_bars=bars,
            expected_interval=timedelta(hours=1),
            atr_at_reference=Decimal(1),
            reference_context_available_at_utc=START,
            session_close_time_utc=START + timedelta(hours=3),
            session_schedule_version="test-session-calendar-v1",
        )


def test_forward_path_measurement_rejects_non_1h_label_candles():
    bars = (
        make_bar(0, 100, 101, 99, 100.5),
        make_bar(1, 100.5, 102, 100, 101.5),
    )
    with pytest.raises(Layer2OutcomeError, match="completed 1H candles"):
        measure_forward_outcome(
            symbol="EURUSD",
            source_assessment_id="l1-assessment-0",
            reference_time_utc=START,
            trend_direction=DirectionClass.BULLISH,
            future_bars=bars,
            expected_interval=timedelta(minutes=15),
            atr_at_reference=Decimal(1),
            reference_context_available_at_utc=START,
            session_close_time_utc=START + timedelta(days=1),
            session_schedule_version="test-session-calendar-v1",
        )


def test_forward_path_measurement_rejects_future_reference_context():
    bars = (
        make_bar(0, 100, 101, 99, 100.5),
        make_bar(1, 100.5, 102, 100, 101.5),
    )
    with pytest.raises(Layer2OutcomeError, match="must be available by"):
        measure_forward_outcome(
            symbol="EURUSD",
            source_assessment_id="l1-assessment-0",
            reference_time_utc=START,
            trend_direction=DirectionClass.BULLISH,
            future_bars=bars,
            expected_interval=timedelta(hours=1),
            atr_at_reference=Decimal(1),
            reference_context_available_at_utc=START + timedelta(seconds=1),
            session_close_time_utc=START + timedelta(days=1),
            session_schedule_version="test-session-calendar-v1",
        )


def test_breakout_requires_two_consecutive_closes_outside_prior_range():
    bars = (
        make_bar(0, 100, 101, 99, 100.5),
        make_bar(1, 100.5, 101.6, 100, 101.4),
        make_bar(2, 101.4, 102, 101, 101.8),
    )
    outcome = measure_forward_outcome(
        symbol="EURUSD",
        source_assessment_id="l1-assessment-0",
        reference_time_utc=START,
        trend_direction=DirectionClass.BULLISH,
        future_bars=bars,
        expected_interval=timedelta(hours=1),
        atr_at_reference=Decimal(1),
        reference_context_available_at_utc=START,
        session_close_time_utc=START + timedelta(days=1),
        session_schedule_version="test-session-calendar-v1",
        prior_range_high=Decimal("101.5"),
        prior_range_low=Decimal(98),
    )

    assert outcome.breakout_confirmed is False


def test_forward_path_measurement_uses_bearish_trend_relative_excursions():
    bars = (
        make_bar(0, 100, 100.5, 99.5, 100.2),
        make_bar(1, 100.2, 101, 100, 100.8),
        make_bar(2, 100.8, 100.9, 99.5, 99.8),
        make_bar(3, 99.8, 100, 98.5, 98.8),
    )
    outcome = measure_forward_outcome(
        symbol="EURUSD",
        source_assessment_id="l1-assessment-0",
        reference_time_utc=START,
        trend_direction=DirectionClass.BEARISH,
        future_bars=bars,
        expected_interval=timedelta(hours=1),
        atr_at_reference=Decimal(1),
        reference_context_available_at_utc=START,
        session_close_time_utc=START + timedelta(days=1),
        session_schedule_version="test-session-calendar-v1",
        prior_range_high=Decimal(102),
        prior_range_low=Decimal(98),
    )

    assert outcome.trend_aligned_net_return_atr == Decimal("1.2")
    assert outcome.pullback_depth_atr == Decimal("1.5")
    assert outcome.continuation_after_pullback_atr == Decimal("2.5")
    assert label_forward_outcome(
        outcome,
        policy=make_label_policy(),
    ).phase is MarketPhase.TREND_PULLBACK



def make_model_manifest(**overrides):
    values = {
        "model_family": ModelFamily.LIGHTGBM,
        "model_id": "layer2-phase",
        "model_version": "v1",
        "artifact_sha256": "a" * 64,
        "feature_schema_version": "layer2-l1-context-v1",
        "feature_count": 63,
        "layer1_feature_set_version": "l1-feature-set-v1",
        "label_method": "forward-outcome",
        "label_version": "v1",
        "label_policy_digest": "b" * 64,
        "target_window_bars": 4,
        "calibration_version": "cal-v1",
        "training_data_digest": "1" * 64,
        "validation_data_digest": "2" * 64,
        "test_data_digest": "3" * 64,
        "evaluation_report_digest": "4" * 64,
        "training_config_digest": "5" * 64,
        "training_sample_count": 1000,
        "validation_sample_count": 200,
        "test_sample_count": 200,
        "training_end_time_utc": START + timedelta(days=1),
        "validation_start_time_utc": START + timedelta(days=2),
        "validation_end_time_utc": START + timedelta(days=3),
        "test_start_time_utc": START + timedelta(days=4),
        "test_end_time_utc": START + timedelta(days=5),
        "trained_at_utc": START + timedelta(days=6),
        "state": Layer2ModelState.APPROVED,
        "shadow_started_at_utc": START + timedelta(days=6),
        "shadow_ended_at_utc": START + timedelta(days=6, hours=12),
        "shadow_sample_count": 1000,
        "shadow_evaluation_digest": "c" * 64,
        "approved_at_utc": START + timedelta(days=7),
        "classes": tuple(MarketPhase),
    }
    values.update(overrides)
    if values["state"] is Layer2ModelState.CANDIDATE:
        values.update(
            shadow_started_at_utc=None,
            shadow_ended_at_utc=None,
            shadow_sample_count=None,
            shadow_evaluation_digest=None,
            approved_at_utc=None,
        )
    elif values["state"] is Layer2ModelState.SHADOW:
        values.update(
            shadow_started_at_utc=START + timedelta(days=6),
            shadow_ended_at_utc=None,
            shadow_sample_count=None,
            shadow_evaluation_digest=None,
            approved_at_utc=None,
        )
    return Layer2ModelManifest(**values)


class FakeLayer2Predictor:
    def __init__(self, manifest):
        self.manifest = manifest

    def predict(self, features):
        return make_prediction(
            features,
            model_family=self.manifest.model_family,
            model_id=self.manifest.model_id,
            model_version=self.manifest.model_version,
            artifact_sha256=self.manifest.artifact_sha256,
            calibration_version=self.manifest.calibration_version,
        )


class FakeLightGBMModel:
    classes_ = tuple(range(len(MarketPhase)))

    def predict_proba(self, rows):
        return [[0.05, 0.85, 0.03, 0.03, 0.02, 0.02] for _ in rows]


def test_layer2_lightgbm_adapter_fails_closed_without_health_and_shift_monitors():
    features = build_layer2_feature_vector(make_assessment())
    predictor = Layer2LightGBMPredictor(
        manifest=make_model_manifest(),
        model=FakeLightGBMModel(),
        feature_order=tuple(sorted(features.values)),
        temperature=1.0,
        health_check=None,
        shift_detector=None,
    )

    prediction = predictor.predict(features)

    assert prediction.model_healthy is False
    assert prediction.distribution_shift_detected is True
    decision = infer_market_phase(
        features,
        predictor=predictor,
        policy=make_policy(),
    )
    assert decision.status is PhaseDecisionStatus.ABSTAINED
    assert decision.published_phase is None


def test_layer2_lightgbm_adapter_publishes_only_with_explicit_monitors():
    features = build_layer2_feature_vector(make_assessment())
    predictor = Layer2LightGBMPredictor(
        manifest=make_model_manifest(),
        model=FakeLightGBMModel(),
        feature_order=tuple(sorted(features.values)),
        temperature=1.0,
        health_check=lambda: True,
        shift_detector=lambda _: False,
    )

    decision = infer_market_phase(
        features,
        predictor=predictor,
        policy=make_policy(),
    )

    assert decision.status is PhaseDecisionStatus.PUBLISHED
    assert decision.published_phase is MarketPhase.TREND_PULLBACK


def test_layer2_inference_requires_approved_compatible_model_manifest():
    features = build_layer2_feature_vector(make_assessment())
    predictor = FakeLayer2Predictor(make_model_manifest())

    decision = infer_market_phase(
        features,
        predictor=predictor,
        policy=make_policy(),
    )

    assert decision.status is PhaseDecisionStatus.PUBLISHED
    assert decision.published_phase is MarketPhase.TREND_PULLBACK


def test_layer2_inference_rejects_candidate_artifact():
    features = build_layer2_feature_vector(make_assessment())
    manifest = make_model_manifest(
        state=Layer2ModelState.CANDIDATE,
        approved_at_utc=None,
    )

    with pytest.raises(Layer2ModelCompatibilityError, match="not enabled"):
        infer_market_phase(
            features,
            predictor=FakeLayer2Predictor(manifest),
            policy=make_policy(),
        )


def test_layer2_inference_rejects_feature_set_mismatch():
    features = build_layer2_feature_vector(make_assessment())
    manifest = make_model_manifest(layer1_feature_set_version="other-feature-set")

    with pytest.raises(Layer2ModelCompatibilityError, match="feature-set version"):
        infer_market_phase(
            features,
            predictor=FakeLayer2Predictor(manifest),
            policy=make_policy(),
        )


def test_layer2_inference_supports_explicit_shadow_mode_only():
    features = build_layer2_feature_vector(make_assessment())
    manifest = make_model_manifest(
        state=Layer2ModelState.SHADOW,
        approved_at_utc=None,
    )
    predictor = FakeLayer2Predictor(manifest)

    with pytest.raises(Layer2ModelCompatibilityError, match="not enabled"):
        infer_market_phase(features, predictor=predictor, policy=make_policy())

    decision = infer_market_phase(
        features,
        predictor=predictor,
        policy=make_policy(),
        allow_shadow=True,
    )
    assert decision.status is PhaseDecisionStatus.ABSTAINED
    assert decision.published_phase is None
    assert "shadow_model_non_executable" in decision.reasons
    assert decision.decision_id == layer2_phase_decision_id(
        decision.model_dump(mode="json", exclude={"decision_id"})
    )



def transition_manifest(manifest, state, approved_at=None):
    values = manifest.model_dump()
    values["state"] = state
    values["approved_at_utc"] = approved_at
    if state is Layer2ModelState.SHADOW:
        values.update(
            shadow_started_at_utc=START + timedelta(days=6),
            shadow_ended_at_utc=None,
            shadow_sample_count=None,
            shadow_evaluation_digest=None,
        )
    elif state is Layer2ModelState.APPROVED:
        values.update(
            shadow_started_at_utc=(
                values["shadow_started_at_utc"] or START + timedelta(days=6)
            ),
            shadow_ended_at_utc=START + timedelta(days=6, hours=12),
            shadow_sample_count=1000,
            shadow_evaluation_digest="c" * 64,
        )
    return Layer2ModelManifest(**values)


def test_layer2_manifest_approval_requires_completed_shadow_evidence():
    values = make_model_manifest().model_dump()
    values.update(
        shadow_started_at_utc=None,
        shadow_ended_at_utc=None,
        shadow_sample_count=None,
        shadow_evaluation_digest=None,
    )

    with pytest.raises(ValueError, match="completed shadow evidence"):
        Layer2ModelManifest(**values)


def test_layer2_manifest_registry_enforces_append_only_lifecycle():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        store = Layer2ModelManifestStore(config)
        candidate = make_model_manifest(
            state=Layer2ModelState.CANDIDATE,
            approved_at_utc=None,
        )
        shadow = transition_manifest(candidate, Layer2ModelState.SHADOW)
        approved = transition_manifest(
            shadow,
            Layer2ModelState.APPROVED,
            approved_at=START + timedelta(days=7),
        )
        retired = transition_manifest(approved, Layer2ModelState.RETIRED)

        assert store.register(candidate) == "stored"
        assert store.register(candidate) == "existing"
        assert store.register(shadow) == "stored"
        assert store.register(approved) == "stored"
        assert store.get_approved(model_id="layer2-phase") == approved
        assert store.register(retired) == "stored"
        assert store.get_approved(model_id="layer2-phase") is None
        assert [item.state for item in store.get_history(model_id="layer2-phase")] == [
            Layer2ModelState.CANDIDATE,
            Layer2ModelState.SHADOW,
            Layer2ModelState.APPROVED,
            Layer2ModelState.RETIRED,
        ]
    finally:
        config.engine.dispose()


def test_layer2_manifest_registry_keeps_previous_approved_version_live():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        store = Layer2ModelManifestStore(config)
        version_one = make_model_manifest(
            state=Layer2ModelState.CANDIDATE,
            approved_at_utc=None,
        )
        shadow_one = transition_manifest(version_one, Layer2ModelState.SHADOW)
        approved_one = transition_manifest(
            shadow_one,
            Layer2ModelState.APPROVED,
            approved_at=START + timedelta(days=7),
        )
        version_two = make_model_manifest(
            model_version="v2",
            artifact_sha256="b" * 64,
            state=Layer2ModelState.CANDIDATE,
            approved_at_utc=None,
        )

        store.register(version_one)
        store.register(shadow_one)
        store.register(approved_one)
        store.register(version_two)

        assert store.get_approved(model_id="layer2-phase") == approved_one
    finally:
        config.engine.dispose()


def test_layer2_manifest_registry_rejects_artifact_reuse_with_changed_digest():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        store = Layer2ModelManifestStore(config)
        candidate = make_model_manifest(
            state=Layer2ModelState.CANDIDATE,
            approved_at_utc=None,
        )
        changed_artifact = make_model_manifest(
            artifact_sha256="b" * 64,
            state=Layer2ModelState.CANDIDATE,
            approved_at_utc=None,
        )
        store.register(candidate)
        with pytest.raises(Layer2ModelRegistryConflict, match="provenance are immutable"):
            store.register(changed_artifact)
    finally:
        config.engine.dispose()



def test_layer2_manifest_registry_rejects_lifecycle_regression():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        store = Layer2ModelManifestStore(config)
        candidate = make_model_manifest(
            state=Layer2ModelState.CANDIDATE,
            approved_at_utc=None,
        )
        approved = transition_manifest(
            candidate,
            Layer2ModelState.APPROVED,
            approved_at=START + timedelta(days=7),
        )
        shadow = transition_manifest(candidate, Layer2ModelState.SHADOW)

        store.register(candidate)
        with pytest.raises(Layer2ModelRegistryConflict, match="invalid model lifecycle"):
            store.register(approved)
        store.register(shadow)
        approved_after_shadow = transition_manifest(
            shadow,
            Layer2ModelState.APPROVED,
            approved_at=START + timedelta(days=7),
        )
        store.register(approved_after_shadow)
        shadow_after_approval_values = approved_after_shadow.model_dump()
        shadow_after_approval_values.update(
            state=Layer2ModelState.SHADOW,
            shadow_started_at_utc=START + timedelta(days=6, hours=1),
            shadow_ended_at_utc=None,
            shadow_sample_count=None,
            shadow_evaluation_digest=None,
            approved_at_utc=None,
        )
        shadow_after_approval = Layer2ModelManifest(**shadow_after_approval_values)
        with pytest.raises(Layer2ModelRegistryConflict, match="invalid model lifecycle"):
            store.register(shadow_after_approval)
    finally:
        config.engine.dispose()



def test_layer2_training_sample_joins_current_context_to_future_outcome():
    assessment = make_assessment()
    bars = (
        make_bar(0, 100, 100.5, 99.5, 100.2),
        make_bar(1, 100.2, 100.5, 99.5, 99.8),
        make_bar(2, 99.8, 101.2, 99.5, 101),
        make_bar(3, 101, 102, 100.8, 101.8),
    )
    sample = build_layer2_training_sample(
        assessment,
        future_bars=bars,
        expected_interval=timedelta(hours=1),
        atr_at_reference=Decimal(1),
        reference_context_available_at_utc=START,
        session_close_time_utc=START + timedelta(days=1),
        session_schedule_version="test-session-calendar-v1",
        label_policy=make_label_policy(),
        prior_range_high=Decimal(103),
        prior_range_low=Decimal(97),
        prior_structure_invalidation=Decimal(98),
    )

    assert sample.features.reference_time_utc == assessment.reference_time_utc
    assert sample.label.reference_time_utc == assessment.reference_time_utc
    assert sample.label.target_end_time_utc == bars[-1].close_time_utc
    assert sample.label.phase is MarketPhase.TREND_PULLBACK


def test_layer2_training_sample_rejects_future_path_not_starting_at_reference():
    assessment = make_assessment()
    bars = (
        make_bar(1, 100, 101, 99.5, 100.2),
        make_bar(2, 100.2, 101, 99, 100.5),
    )
    with pytest.raises(Layer2OutcomeError, match="open at the Layer 1 reference"):
        build_layer2_training_sample(
            assessment,
            future_bars=bars,
            expected_interval=timedelta(hours=1),
            atr_at_reference=Decimal(1),
            reference_context_available_at_utc=START,
            session_close_time_utc=START + timedelta(days=1),
            session_schedule_version="test-session-calendar-v1",
        label_policy=make_label_policy(),
        )



def make_layer2_service(config):
    manifests = Layer2ModelManifestStore(config)
    candidate = make_model_manifest(state=Layer2ModelState.CANDIDATE)
    manifests.register(candidate)
    shadow = transition_manifest(candidate, Layer2ModelState.SHADOW)
    manifests.register(shadow)
    approved = transition_manifest(
        shadow,
        Layer2ModelState.APPROVED,
        approved_at=START + timedelta(days=7),
    )
    manifests.register(approved)
    return Layer2InferenceService(
        assessments=Layer1AssessmentStore(config),
        feature_vectors=Layer2FeatureVectorStore(config),
        decisions=Layer2PhaseStore(config),
        manifests=manifests,
    )


def test_layer2_feature_vector_store_is_immutable_and_source_linked():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        assessment = make_assessment()
        Layer1AssessmentStore(config).persist_assessment(assessment)
        vector = build_layer2_feature_vector(assessment)
        store = Layer2FeatureVectorStore(config)

        assert store.persist(vector) == "stored"
        assert store.persist(vector) == "existing"
        assert store.get(vector.vector_id) == vector
        assert store.get_for_assessment(assessment.assessment_id) == vector

        conflicting = vector.model_copy(update={"layer1_feature_set_version": "other"})
        with pytest.raises(Layer2FeaturePersistenceError):
            store.persist(conflicting)
    finally:
        config.engine.dispose()


def test_layer2_service_persists_features_and_explicitly_abstains_without_model():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        assessment = make_assessment()
        Layer1AssessmentStore(config).persist_assessment(assessment)
        service = make_layer2_service(config)

        result = service.process(
            assessment.assessment_id,
            predictor=None,
            policy=None,
        )

        assert result.status is Layer2ProcessingStatus.MODEL_UNAVAILABLE
        assert result.decision is None
        assert result.feature_vector_status == "stored"
        assert Layer2FeatureVectorStore(config).get(result.feature_vector_id) is not None
        assert Layer2PhaseStore(config).get_history(symbol="EURUSD") == []
    finally:
        config.engine.dispose()


def test_layer2_service_is_idempotent_and_uses_only_immediate_model_history():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        assessments = Layer1AssessmentStore(config)
        first_assessment = make_assessment(0)
        second_assessment = make_assessment(1)
        assessments.persist_assessment(first_assessment)
        assessments.persist_assessment(second_assessment)
        service = make_layer2_service(config)
        predictor = FakeLayer2Predictor(make_model_manifest())
        policy = make_policy()

        first = service.process(
            first_assessment.assessment_id,
            predictor=predictor,
            policy=policy,
        )
        repeated = service.process(
            first_assessment.assessment_id,
            predictor=predictor,
            policy=policy,
        )
        second = service.process(
            second_assessment.assessment_id,
            predictor=predictor,
            policy=policy,
        )

        assert first.status is Layer2ProcessingStatus.DECISION_STORED
        assert repeated.status is Layer2ProcessingStatus.DECISION_EXISTING
        assert repeated.decision == first.decision
        assert second.decision is not None
        assert second.decision.previous_decision_id == first.decision.decision_id
        assert second.decision.previous_published_phase is MarketPhase.TREND_PULLBACK
        assert second.decision.decision_policy_digest == layer2_decision_policy_digest(policy)
        assert len(Layer2PhaseStore(config).get_history(symbol="EURUSD")) == 2
    finally:
        config.engine.dispose()



def test_layer2_service_shadow_mode_persists_abstention_only():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        assessment = make_assessment()
        Layer1AssessmentStore(config).persist_assessment(assessment)
        service = make_layer2_service(config)
        candidate = make_model_manifest(
            model_id="layer2-shadow",
            model_version="shadow-v1",
            state=Layer2ModelState.CANDIDATE,
        )
        shadow = transition_manifest(candidate, Layer2ModelState.SHADOW)
        service.manifests.register(candidate)
        service.manifests.register(shadow)

        result = service.process(
            assessment.assessment_id,
            predictor=FakeLayer2Predictor(shadow),
            policy=make_policy(),
            allow_shadow=True,
        )

        assert result.decision is not None
        assert result.decision.status is PhaseDecisionStatus.ABSTAINED
        assert result.decision.published_phase is None
    finally:
        config.engine.dispose()


def test_layer2_service_rejects_unregistered_approved_model_version():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        assessment = make_assessment()
        Layer1AssessmentStore(config).persist_assessment(assessment)
        service = make_layer2_service(config)
        unregistered_manifest = make_model_manifest(model_version="candidate-not-registered")
        predictor = FakeLayer2Predictor(unregistered_manifest)

        with pytest.raises(Layer2ProcessingError, match="not the current registered"):
            service.process(
                assessment.assessment_id,
                predictor=predictor,
                policy=make_policy(),
            )
    finally:
        config.engine.dispose()


def test_layer2_service_rejects_out_of_order_assessment_state_updates():
    config = ConfigStore("sqlite:///:memory:")
    config.initialize()
    try:
        assessments = Layer1AssessmentStore(config)
        earlier = make_assessment(0)
        later = make_assessment(1)
        assessments.persist_assessment(earlier)
        assessments.persist_assessment(later)
        service = make_layer2_service(config)
        predictor = FakeLayer2Predictor(make_model_manifest())
        policy = make_policy()

        service.process(later.assessment_id, predictor=predictor, policy=policy)

        with pytest.raises(Layer2OutOfOrderAssessment, match="strictly increasing"):
            service.process(earlier.assessment_id, predictor=predictor, policy=policy)
    finally:
        config.engine.dispose()
