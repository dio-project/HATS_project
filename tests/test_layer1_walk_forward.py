from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.training_dataset import TrainingExample
from hats_api.layer1.walk_forward import (
    WalkForwardError,
    WalkForwardPolicy,
    build_walk_forward_plan,
)

START = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)


def examples(count=150, symbols=("EURUSD", "GBPUSD", "USDJPY")):
    rows = []
    for index in range(count):
        reference = START + timedelta(hours=index)
        for symbol in symbols:
            rows.append(TrainingExample(
                symbol=symbol, reference_time_utc=reference,
                label_available_at_utc=reference + timedelta(hours=3),
                feature_schema_version="f1", label_schema_version="l1",
                features={"x": Decimal(index)}, labels={"y": "neutral"},
            ))
    return tuple(rows)


def test_walk_forward_groups_symbols_and_purges_overlapping_labels():
    plan = build_walk_forward_plan(
        examples(),
        policy=WalkForwardPolicy(
            initial_train_bars=50, test_bars=10, step_bars=10,
            purge_bars=3, embargo_bars=2, final_holdout_bars=20,
        ),
    )
    assert plan.folds
    fold = plan.folds[0]
    assert fold.train_cutoff_utc < fold.validation_start_utc
    train_times = {examples()[index].reference_time_utc for index in fold.train_indices}
    validation_times = {examples()[index].reference_time_utc for index in fold.validation_indices}
    assert train_times.isdisjoint(validation_times)
    assert len(validation_times) == 10
    for timestamp in validation_times:
        assert sum(examples()[index].reference_time_utc == timestamp for index in fold.validation_indices) == 3
    holdout_times = {examples()[index].reference_time_utc for index in plan.final_holdout_indices}
    assert len(holdout_times) == 20
    assert max(validation_times) < min(holdout_times)


def test_walk_forward_rejects_too_short_or_naive_timestamp_data():
    with pytest.raises(WalkForwardError, match="not enough timestamps"):
        build_walk_forward_plan(
            examples(30),
            policy=WalkForwardPolicy(
                initial_train_bars=20, test_bars=10, step_bars=10,
                purge_bars=1, embargo_bars=1, final_holdout_bars=10,
            ),
        )
    row = TrainingExample(
        symbol="EURUSD", reference_time_utc=datetime(2026, 1, 1),
        label_available_at_utc=datetime(2026, 1, 1, 1),
        feature_schema_version="f", label_schema_version="l",
        features={"x": 1}, labels={"y": "stable"},
    )
    with pytest.raises(WalkForwardError, match="timezone-aware"):
        build_walk_forward_plan((row,))
