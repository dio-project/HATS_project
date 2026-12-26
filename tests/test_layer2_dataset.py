from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.inference import ValidatedModelInput
from hats_api.layer2.contracts import MarketPhase, PhaseDirection
from hats_api.layer2.dataset import (
    build_phase_training_example,
    split_phase_dataset,
    PhaseDatasetError,
    PhaseTrainingExample,
)
from hats_api.layer2.labels import PhaseLabelResult
from hats_api.layer2.model_contract import PHASE_FEATURES


BASE = datetime(2026, 1, 1, tzinfo=UTC)


def model_input(reference):
    return ValidatedModelInput(
        layer="layer2_phase",
        model_id="phase-model",
        model_version="1.0.0",
        symbol="EURUSD",
        timeframe="1h",
        source="feed-a",
        feature_set_version="core-v1",
        feature_schema_version=1,
        candle_close_time_utc=reference,
        input_digest="a" * 64,
        feature_digest="b" * 64,
        features={name: Decimal("0.1") for name in PHASE_FEATURES},
    )


def label(reference, *, phase=MarketPhase.TREND_CONTINUATION, horizon_hours=4):
    return PhaseLabelResult(
        symbol="EURUSD",
        source="feed-a",
        session_id="broker-session",
        phase=phase,
        direction=PhaseDirection.BULLISH,
        reason="test_label",
        reference_time_utc=reference,
        horizon_end_utc=reference + timedelta(hours=horizon_hours),
        evaluated_future_bars=4,
        gross_target_distance=Decimal("0.001"),
        maximum_adverse_distance=Decimal("0.001"),
    )


def example(reference, *, label_end=None, phase=MarketPhase.TREND_CONTINUATION):
    return PhaseTrainingExample(
        symbol="EURUSD",
        source="feed-a",
        session_id="broker-session",
        reference_time_utc=reference,
        label_end_utc=label_end or reference + timedelta(hours=4),
        features={name: Decimal("0.1") for name in PHASE_FEATURES},
        label=phase,
        direction=PhaseDirection.BULLISH,
    )


def test_builder_joins_only_matching_matured_labels():
    reference = BASE + timedelta(days=1)
    built = build_phase_training_example(model_input(reference), label(reference))
    assert built is not None
    assert built.label is MarketPhase.TREND_CONTINUATION
    assert set(built.features) == set(PHASE_FEATURES)

    excluded = build_phase_training_example(
        model_input(reference),
        label(reference, phase=None),
    )
    assert excluded is None


def test_builder_rejects_feature_label_timestamp_mismatch():
    with pytest.raises(PhaseDatasetError, match="reference timestamp must match"):
        build_phase_training_example(
            model_input(BASE),
            label(BASE + timedelta(hours=1)),
        )


def test_chronological_split_purges_labels_crossing_partition_boundaries():
    examples = []
    for index in range(20):
        reference = BASE + timedelta(days=index)
        label_end = reference + timedelta(hours=4)
        if index == 13:
            label_end = BASE + timedelta(days=14, hours=1)
        examples.append(example(reference, label_end=label_end))

    split = split_phase_dataset(examples)

    assert split.train
    assert split.validation
    assert split.test
    assert split.purged_train == 1
    assert split.train[-1].reference_time_utc < split.validation[0].reference_time_utc
    assert split.validation[-1].label_end_utc < split.test[0].reference_time_utc
    assert split.train_label_counts[MarketPhase.TREND_CONTINUATION] == len(split.train)


def test_dataset_rejects_duplicate_keys_and_nonchronological_partitions():
    duplicate = example(BASE)
    with pytest.raises(PhaseDatasetError, match="duplicate"):
        split_phase_dataset([duplicate, duplicate])

    with pytest.raises(PhaseDatasetError, match="three unique"):
        split_phase_dataset(
            [example(BASE), example(BASE + timedelta(days=1))]
        )


def test_training_example_rejects_noncanonical_features():
    with pytest.raises(PhaseDatasetError, match="canonical"):
        PhaseTrainingExample(
            symbol="EURUSD",
            source="feed-a",
            session_id="broker-session",
            reference_time_utc=BASE,
            label_end_utc=BASE + timedelta(hours=4),
            features={"return_1": Decimal("0.1")},
            label=MarketPhase.NO_TRADE,
            direction=PhaseDirection.NEUTRAL,
        )



def test_builder_rejects_cross_symbol_or_source_label_join():
    reference = BASE + timedelta(days=1)
    foreign = label(reference)
    foreign = PhaseLabelResult(
        symbol="GBPUSD",
        source=foreign.source,
        session_id=foreign.session_id,
        phase=foreign.phase,
        direction=foreign.direction,
        reason=foreign.reason,
        reference_time_utc=foreign.reference_time_utc,
        horizon_end_utc=foreign.horizon_end_utc,
        evaluated_future_bars=foreign.evaluated_future_bars,
        gross_target_distance=foreign.gross_target_distance,
        maximum_adverse_distance=foreign.maximum_adverse_distance,
    )
    with pytest.raises(PhaseDatasetError, match="symbol, source"):
        build_phase_training_example(model_input(reference), foreign)
