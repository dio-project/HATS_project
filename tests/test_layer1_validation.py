from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import Layer1Timeframe
from hats_api.layer1.feature_pipeline import (
    Layer1FeatureConfig,
    calculate_layer1_feature_batch,
)
from hats_api.layer1.swing_detection import PriceObservation
from hats_api.layer1.validation import (
    Layer1ChronologicalValidationPolicy,
    Layer1ValidationDisposition,
    Layer1ValidationError,
    validate_layer1_feature_history,
)

START = datetime(2026, 1, 1, tzinfo=UTC)


def make_batch(
    *,
    start=START,
    timeframe=Layer1Timeframe.MICRO,
    source="dukascopy",
    available_delay=0,
    evaluation_delay=0,
    config=None,
):
    observations = tuple(
        PriceObservation(
            timestamp_utc=start + timedelta(hours=index + 1),
            close=Decimal(100 + index),
            available_at_utc=(
                start + timedelta(hours=index + 1, seconds=available_delay)
            ),
        )
        for index in range(12)
    )
    return calculate_layer1_feature_batch(
        symbol="EURUSD",
        source=source,
        timeframe=timeframe,
        evaluated_at_utc=observations[-1].timestamp_utc
        + timedelta(seconds=evaluation_delay),
        price_observations=observations,
        midpoint_bars=(),
        config=config
        or Layer1FeatureConfig(
            direction_lookback_bars=2,
            trend_lookback_bars=2,
            retracement_lookback_episodes=1,
            volatility_short_lookback=2,
            volatility_long_lookback=3,
            volatility_reference_lookback=2,
            structure_swing_lookback=4,
            structure_breakout_lookback_bars=2,
            stability_lookback=2,
            stability_reference_lookback=2,
            stability_volatility_window=2,
            stability_volatility_lookback=2,
            stability_volatility_reference_lookback=2,
        ),
    )


def policy(**overrides):
    values = {
        "minimum_batch_count": 2,
        "minimum_feature_coverage": Decimal(0),
        "maximum_availability_lag_seconds": 0,
        "maximum_evaluation_lag_seconds": 0,
    }
    values.update(overrides)
    return Layer1ChronologicalValidationPolicy(**values)


def test_chronological_feature_history_passes_explicit_quality_policy():
    batches = (
        make_batch(),
        make_batch(start=START + timedelta(days=1)),
    )

    report = validate_layer1_feature_history(batches, policy=policy())

    assert report.disposition is Layer1ValidationDisposition.ACCEPTED
    assert report.source == "dukascopy"
    assert report.chronological is True
    assert report.batch_count == 2
    assert len(report.feature_coverage_by_id) == 39
    assert len(report.feature_versions_by_id) == 39
    assert len(report.feature_config_digest) == 64
    assert report.maximum_availability_lag_seconds == 0
    assert report.maximum_evaluation_lag_seconds == 0


def test_feature_history_degrades_when_required_spread_inputs_are_absent():
    batches = (
        make_batch(),
        make_batch(start=START + timedelta(days=1)),
    )

    report = validate_layer1_feature_history(
        batches,
        policy=policy(minimum_input_spread_count=1),
    )

    assert report.disposition is Layer1ValidationDisposition.DEGRADED
    assert "insufficient_spread_inputs" in report.reasons


def test_non_chronological_feature_history_is_rejected():
    batches = (
        make_batch(start=START + timedelta(days=1)),
        make_batch(),
    )

    report = validate_layer1_feature_history(batches, policy=policy())

    assert report.disposition is Layer1ValidationDisposition.REJECTED
    assert report.chronological is False
    assert "non_chronological_reference_times" in report.reasons


def test_feature_history_rejects_excessive_availability_lag():
    batches = (
        make_batch(available_delay=5, evaluation_delay=5),
        make_batch(
            start=START + timedelta(days=1),
            available_delay=5,
            evaluation_delay=5,
        ),
    )

    report = validate_layer1_feature_history(
        batches,
        policy=policy(maximum_availability_lag_seconds=2),
    )

    assert report.disposition is Layer1ValidationDisposition.REJECTED
    assert "maximum_availability_lag_exceeded" in report.reasons


def test_feature_history_requires_one_symbol_and_analytical_timeframe():
    batches = (
        make_batch(),
        make_batch(start=START + timedelta(days=1), timeframe=Layer1Timeframe.MACRO),
    )

    with pytest.raises(Layer1ValidationError, match="one symbol and one analytical timeframe"):
        validate_layer1_feature_history(batches, policy=policy())


def test_validation_policy_rejects_implicit_or_invalid_thresholds():
    with pytest.raises(Layer1ValidationError, match="minimum_batch_count"):
        policy(minimum_batch_count=0)
    with pytest.raises(Layer1ValidationError, match="minimum_feature_coverage"):
        policy(minimum_feature_coverage=0.5)



def test_feature_history_rejects_mixed_feature_configurations():
    batches = (
        make_batch(),
        make_batch(
            start=START + timedelta(days=1),
            config=Layer1FeatureConfig(direction_lookback_bars=3),
        ),
    )

    with pytest.raises(Layer1ValidationError, match="one feature configuration"):
        validate_layer1_feature_history(batches, policy=policy())



def test_feature_history_rejects_mixed_sources():
    batches = (
        make_batch(),
        make_batch(start=START + timedelta(days=1), source="oanda"),
    )

    with pytest.raises(Layer1ValidationError, match="exactly one source"):
        validate_layer1_feature_history(batches, policy=policy())
