from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.fold_labels import FoldLabelError, build_fold_labels
from hats_api.layer1.labeling import ForwardTargetMetrics, HORIZON_BARS

START = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)


def metric(horizon, horizon_bars, value):
    return ForwardTargetMetrics(
        horizon_name=horizon, horizon_bars=horizon_bars,
        forward_return_z=Decimal(value),
        first_half_return_z=Decimal(value),
        second_half_return_z=Decimal(value),
        trend_score=abs(Decimal(value)),
        forward_volatility_ratio=Decimal("1.0") + abs(Decimal(value)) / Decimal(10),
        volatility_change_log_ratio=Decimal("0.1"),
        path_efficiency=Decimal("0.5"),
        instability_score=Decimal("1.0") + abs(Decimal(value)),
        deterioration_score=Decimal("1.0") + abs(Decimal(value)) / Decimal(2),
    )


def test_fold_labels_fit_calibration_only_on_training_indices():
    metrics = {
        horizon: tuple(metric(horizon, bars, value) for value in ("1", "2", "3", "4"))
        for horizon, bars in HORIZON_BARS.items()
    }
    availability = {
        horizon: tuple(START + timedelta(hours=bars * (index + 1)) for index in range(4))
        for horizon, bars in HORIZON_BARS.items()
    }
    result = build_fold_labels(
        metrics_by_horizon=metrics,
        availability_by_horizon=availability,
        training_indices=(0, 1),
        validation_indices=(2, 3),
    )
    assert set(result.calibrations_by_horizon) == set(HORIZON_BARS)
    assert set(result.labels_by_index) == {0, 1, 2, 3}
    assert all(len(labels) == 18 for labels in result.labels_by_index.values())
    assert result.label_available_at_by_index[3] == availability["macro"][3]


def test_fold_labels_reject_overlap_and_incomplete_horizon_inputs():
    metrics = {
        horizon: tuple(metric(horizon, bars, "1") for _ in range(3))
        for horizon, bars in HORIZON_BARS.items()
    }
    availability = {
        horizon: tuple(START + timedelta(hours=bars) for _ in range(3))
        for horizon, bars in HORIZON_BARS.items()
    }
    with pytest.raises(FoldLabelError, match="must not overlap"):
        build_fold_labels(
            metrics_by_horizon=metrics, availability_by_horizon=availability,
            training_indices=(0, 1), validation_indices=(1, 2),
        )
    incomplete = dict(metrics)
    incomplete.pop("macro")
    with pytest.raises(FoldLabelError, match="must contain"):
        build_fold_labels(
            metrics_by_horizon=incomplete, availability_by_horizon=availability,
            training_indices=(0, 1), validation_indices=(2,),
        )
