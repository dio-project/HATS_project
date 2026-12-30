from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.labeling import (
    ForwardTargetMetrics,
    Layer1LabelError,
    assign_horizon_labels,
    calculate_forward_target_metrics,
    fit_horizon_calibration,
)
from hats_api.layer1.market_primitives import MidpointOHLC

START = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)


def bars(count):
    result = []
    previous = Decimal("1.1000")
    for index in range(count):
        open_time = START + timedelta(hours=index)
        close = previous + (Decimal("0.0001") if index % 3 else Decimal("-0.00005"))
        result.append(MidpointOHLC(
            open_time_utc=open_time,
            close_time_utc=open_time + timedelta(hours=1),
            open=previous, high=max(previous, close) + Decimal("0.0001"),
            low=min(previous, close) - Decimal("0.0001"),
            close=close, observation_count=10,
        ))
        previous = close
    return tuple(result)


def test_forward_targets_exclude_reference_bar_and_require_complete_spread_horizon():
    history = bars(30)
    metrics = calculate_forward_target_metrics(
        history, reference_index=0, horizon_name="micro",
        past_volatility_per_bar=Decimal("0.0002"),
        past_spread_baseline=Decimal("0.0002"),
        future_spread_medians=[Decimal("0.0002")] * 3,
    )
    assert metrics.horizon_bars == 3
    assert metrics.forward_volatility_ratio >= 0
    assert Decimal(0) <= metrics.path_efficiency <= Decimal(1)

    with pytest.raises(Layer1LabelError, match="complete target horizon"):
        calculate_forward_target_metrics(
            history, reference_index=0, horizon_name="micro",
            past_volatility_per_bar=Decimal("0.0002"),
            past_spread_baseline=Decimal("0.0002"),
            future_spread_medians=[Decimal("0.0002")],
        )


def test_fold_calibration_and_label_assignment_use_fixed_class_vocabularies():
    samples = tuple(
        ForwardTargetMetrics(
            horizon_name="micro", horizon_bars=3,
            forward_return_z=Decimal(index - 5) / Decimal(3),
            first_half_return_z=Decimal(index - 5) / Decimal(5),
            second_half_return_z=Decimal(5 - index) / Decimal(6),
            trend_score=Decimal(index + 1) / Decimal(10),
            forward_volatility_ratio=Decimal(index + 1) / Decimal(8),
            volatility_change_log_ratio=Decimal(index - 5) / Decimal(10),
            path_efficiency=Decimal(index + 1) / Decimal(12),
            instability_score=Decimal(index + 1) / Decimal(5),
            deterioration_score=Decimal(index + 1) / Decimal(4),
        )
        for index in range(10)
    )
    calibration = fit_horizon_calibration(samples)
    labels = assign_horizon_labels(
        samples[-1], calibration,
        label_available_at_utc=START + timedelta(hours=3),
    )
    assert labels.direction in {"bullish", "bearish", "neutral"}
    assert labels.trend_strength in {"strong", "moderate", "weak", "absent"}
    assert labels.volatility_condition in {"low", "normal", "high", "extreme"}
    assert labels.volatility_dynamics in {"expanding", "stable", "contracting"}
    assert labels.market_structure in {"trending", "ranging", "transitional"}
    assert labels.environmental_stability in {"stable", "deteriorating", "unstable", "transitioning"}


def test_calibration_rejects_mixed_horizons_and_empty_samples():
    with pytest.raises(Layer1LabelError, match="training-fold"):
        fit_horizon_calibration(())
    samples = (
        ForwardTargetMetrics("micro", 3, *([Decimal(0)] * 9)),
        ForwardTargetMetrics("macro", 24, *([Decimal(0)] * 9)),
    )
    with pytest.raises(Layer1LabelError, match="share one horizon"):
        fit_horizon_calibration(samples)
