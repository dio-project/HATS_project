from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext

import pytest

from hats_api.layer1.contracts import FeatureEligibility, MissingReason
from hats_api.layer1.environmental_stability_features import (
    ENVIRONMENTAL_STABILITY_FEATURE_DEFINITIONS,
    EnvironmentalStabilityFeatureError,
    SpreadObservation,
    calculate_environmental_stability_features,
)
from hats_api.layer1.swing_detection import PriceObservation

START = datetime(2026, 1, 1, tzinfo=UTC)
FACTORS = ["1.001", "1.001", "1.001", "1.001", "1.05", "1.10", "1.15", "1.20"]


def make_observations(factors=FACTORS):
    prices = [Decimal("100")]
    for factor in factors:
        prices.append(prices[-1] * Decimal(factor))
    return tuple(
        PriceObservation(
            timestamp_utc=START + timedelta(hours=index),
            close=price,
            available_at_utc=START + timedelta(hours=index),
        )
        for index, price in enumerate(prices)
    )


def make_spreads(observations, values=None):
    if values is None:
        values = ["0.001"] * (len(observations) - 2) + ["0.004", "0.006"]
    return tuple(
        SpreadObservation(
            timestamp_utc=item.timestamp_utc,
            median_spread=Decimal(value),
            available_at_utc=item.available_at_utc,
            quote_count=10,
        )
        for item, value in zip(observations, values, strict=True)
    )


def calculate(observations=None, spreads=None, **kwargs):
    source = make_observations() if observations is None else observations
    spread_source = make_spreads(source) if spreads is None else spreads
    return calculate_environmental_stability_features(
        source,
        spread_source,
        lookback=2,
        reference_lookback=2,
        volatility_window=2,
        volatility_lookback=2,
        volatility_reference_lookback=2,
        shock_multiplier=1,
        **kwargs,
    )


def feature_map(values):
    return {value.feature_id: value for value in values}


def test_environmental_stability_feature_inventory_is_six_stable_ids():
    assert [item.feature_id for item in ENVIRONMENTAL_STABILITY_FEATURE_DEFINITIONS] == [
        "L1.STABILITY.RETURN_DISPERSION",
        "L1.STABILITY.RETURN_SHOCK_FREQUENCY",
        "L1.STABILITY.VOLATILITY_DISPERSION",
        "L1.STABILITY.VOLATILITY_SHOCK_FREQUENCY",
        "L1.STABILITY.SPREAD_DISPERSION",
        "L1.STABILITY.SPREAD_SHOCK_FREQUENCY",
    ]


def test_calculates_all_six_robust_stability_features():
    result = feature_map(calculate())

    assert len(result) == 6
    assert result["L1.STABILITY.RETURN_DISPERSION"].value is not None
    assert result["L1.STABILITY.RETURN_SHOCK_FREQUENCY"].value == Decimal(1)
    assert result["L1.STABILITY.VOLATILITY_DISPERSION"].value is not None
    assert result["L1.STABILITY.VOLATILITY_SHOCK_FREQUENCY"].value == Decimal(1)
    assert result["L1.STABILITY.SPREAD_DISPERSION"].value == Decimal("0.2")
    assert result["L1.STABILITY.SPREAD_SHOCK_FREQUENCY"].value == Decimal(1)


def test_output_order_matches_feature_inventory():
    result = calculate()
    assert tuple(item.feature_id for item in result) == tuple(
        item.feature_id for item in ENVIRONMENTAL_STABILITY_FEATURE_DEFINITIONS
    )


def test_missing_spread_reference_is_explicit_and_price_features_remain_available():
    source = make_observations()
    result = feature_map(
        calculate_environmental_stability_features(
            source,
            lookback=2,
            reference_lookback=2,
            volatility_window=2,
            volatility_lookback=2,
            volatility_reference_lookback=2,
            shock_multiplier=1,
        )
    )
    assert result["L1.STABILITY.RETURN_DISPERSION"].value is not None
    assert result["L1.STABILITY.SPREAD_DISPERSION"].missing_reason is MissingReason.REFERENCE_UNAVAILABLE
    assert result["L1.STABILITY.SPREAD_SHOCK_FREQUENCY"].missing_reason is MissingReason.REFERENCE_UNAVAILABLE


def test_insufficient_price_history_is_not_shortened_or_filled():
    source = make_observations(FACTORS[:3])
    result = feature_map(
        calculate_environmental_stability_features(
            source,
            lookback=2,
            reference_lookback=2,
            volatility_window=2,
            volatility_lookback=2,
            volatility_reference_lookback=2,
            shock_multiplier=1,
        )
    )
    assert result["L1.STABILITY.RETURN_DISPERSION"].value is not None
    assert result["L1.STABILITY.RETURN_SHOCK_FREQUENCY"].missing_reason is MissingReason.INSUFFICIENT_HISTORY
    assert result["L1.STABILITY.VOLATILITY_DISPERSION"].missing_reason is MissingReason.INSUFFICIENT_HISTORY


def test_spread_history_requires_exact_current_and_prior_windows():
    source = make_observations(FACTORS[:2])
    short_spreads = make_spreads(source, ["0.001"] * len(source))
    result = feature_map(calculate(source, short_spreads))
    assert result["L1.STABILITY.SPREAD_DISPERSION"].missing_reason is MissingReason.INSUFFICIENT_HISTORY
    assert result["L1.STABILITY.SPREAD_SHOCK_FREQUENCY"].missing_reason is MissingReason.INSUFFICIENT_HISTORY


def test_spread_observations_must_be_timestamp_aligned():
    source = make_observations()
    spreads = make_spreads(source)
    invalid = (spreads[0], *spreads[2:], spreads[1])
    with pytest.raises(EnvironmentalStabilityFeatureError, match="timestamps must strictly increase"):
        calculate_environmental_stability_features(source, invalid)


def test_spread_summary_cannot_become_available_after_its_price_bar():
    source = make_observations()
    spreads = list(make_spreads(source))
    spreads[-1] = SpreadObservation(
        timestamp_utc=source[-1].timestamp_utc,
        median_spread=Decimal("0.01"),
        available_at_utc=source[-1].available_at_utc + timedelta(seconds=1),
        quote_count=10,
    )
    with pytest.raises(EnvironmentalStabilityFeatureError, match="cannot be available before"):
        calculate_environmental_stability_features(source, spreads)


@pytest.mark.parametrize(
    ("spread", "quote_count", "message"),
    [
        ("-0.1", 1, "non-negative"),
        ("NaN", 1, "non-negative"),
        ("0.1", 0, "positive integer"),
        ("0.1", True, "positive integer"),
    ],
)
def test_invalid_spread_observation_is_rejected(spread, quote_count, message):
    with pytest.raises(EnvironmentalStabilityFeatureError, match=message):
        SpreadObservation(
            timestamp_utc=START,
            median_spread=Decimal(spread),
            available_at_utc=START,
            quote_count=quote_count,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"lookback": 1}, "lookback must be an integer of at least 2"),
        ({"reference_lookback": True}, "reference_lookback"),
        ({"volatility_window": 1}, "volatility_window"),
        ({"volatility_lookback": 1}, "volatility_lookback"),
        ({"volatility_reference_lookback": 1}, "volatility_reference_lookback"),
        ({"shock_multiplier": 0}, "strictly positive"),
        ({"shock_multiplier": -1}, "strictly positive"),
        ({"shock_multiplier": 1.0}, "not float"),
    ],
)
def test_invalid_configuration_is_rejected(kwargs, message):
    with pytest.raises(EnvironmentalStabilityFeatureError, match=message):
        calculate_environmental_stability_features(make_observations(), **kwargs)


def test_zero_return_and_zero_spread_denominators_are_not_computed():
    source = make_observations(["1"] * 8)
    spreads = make_spreads(source, ["0"] * len(source))
    result = feature_map(
        calculate_environmental_stability_features(
            source,
            spreads,
            lookback=2,
            reference_lookback=2,
            volatility_window=2,
            volatility_lookback=2,
            volatility_reference_lookback=2,
            shock_multiplier=1,
        )
    )
    assert result["L1.STABILITY.RETURN_DISPERSION"].missing_reason is MissingReason.NOT_COMPUTED
    assert result["L1.STABILITY.VOLATILITY_DISPERSION"].missing_reason is MissingReason.NOT_COMPUTED
    assert result["L1.STABILITY.SPREAD_DISPERSION"].missing_reason is MissingReason.NOT_COMPUTED


def test_results_are_independent_of_caller_decimal_context():
    source = make_observations()
    spreads = make_spreads(source)
    arguments = {
        "lookback": 2,
        "reference_lookback": 2,
        "volatility_window": 2,
        "volatility_lookback": 2,
        "volatility_reference_lookback": 2,
        "shock_multiplier": 1,
    }
    baseline = calculate_environmental_stability_features(
        source, spreads, **arguments
    )
    with localcontext() as context:
        context.prec = 6
        constrained = calculate_environmental_stability_features(
            source, spreads, **arguments
        )
    assert constrained == baseline
