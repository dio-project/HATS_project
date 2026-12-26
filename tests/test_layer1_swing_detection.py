from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.swing_detection import (
    PriceObservation,
    SwingDetectionError,
    SwingType,
    detect_confirmed_swings,
)

START = datetime(2026, 1, 1, tzinfo=UTC)


def observations(prices: list[str]) -> tuple[PriceObservation, ...]:
    return tuple(
        PriceObservation(
            START + timedelta(minutes=index),
            Decimal(price),
            START + timedelta(minutes=index),
        )
        for index, price in enumerate(prices)
    )


def test_initial_up_move_confirms_low_only_after_threshold():
    result = detect_confirmed_swings(
        observations(["100", "100.2", "101", "102"]), reversal_threshold="0.009"
    )
    assert len(result) == 1
    swing = result[0]
    assert swing.swing_type is SwingType.LOW
    assert swing.price == Decimal(100)
    assert swing.occurrence_index == 0
    assert swing.confirmation_index == 2
    assert swing.occurrence_time_utc < swing.confirmed_at_utc
    assert swing.available_at_utc == swing.confirmed_at_utc


def test_uptrend_pivot_high_is_not_available_until_reversal():
    result = detect_confirmed_swings(
        observations(["100", "102", "104", "103.5", "102", "101"]),
        reversal_threshold="0.019",
    )
    assert [item.swing_type for item in result] == [SwingType.LOW, SwingType.HIGH]
    high = result[1]
    assert high.price == Decimal(104)
    assert high.occurrence_index == 2
    assert high.confirmation_index == 4


def test_swings_alternate_and_unconfirmed_final_extreme_is_omitted():
    result = detect_confirmed_swings(
        observations(["100", "103", "99", "104", "101", "102"]),
        reversal_threshold="0.02",
    )
    assert [item.swing_type for item in result] == [
        SwingType.LOW,
        SwingType.HIGH,
        SwingType.LOW,
        SwingType.HIGH,
    ]
    assert result[-1].price == Decimal(104)
    assert result[-1].confirmation_index == 4


def test_initialization_tracks_the_actual_extreme_before_direction_is_known():
    result = detect_confirmed_swings(
        observations(["100", "99", "99.5", "101"]),
        reversal_threshold="0.015",
    )
    assert len(result) == 1
    assert result[0].swing_type is SwingType.LOW
    assert result[0].price == Decimal(99)
    assert result[0].occurrence_index == 1
    assert result[0].confirmation_index == 3


def test_no_pivot_is_emitted_without_threshold_reversal():
    assert detect_confirmed_swings(
        observations(["100", "100.2", "100.4", "100.6"]),
        reversal_threshold="0.01",
    ) == ()


@pytest.mark.parametrize(
    "prices",
    [
        ["100", "101", "101"],
        ["100", "101", "99"],
    ],
)
def test_timestamp_order_must_be_strictly_increasing(prices):
    items = list(observations(prices))
    items[2] = PriceObservation(
        items[1].timestamp_utc, items[2].close, items[2].available_at_utc
    )
    with pytest.raises(SwingDetectionError, match="strictly increasing"):
        detect_confirmed_swings(items, reversal_threshold="0.01")


@pytest.mark.parametrize("threshold", ["0", "-0.1", "NaN", "Infinity", 0.01])
def test_invalid_reversal_threshold_is_rejected(threshold):
    with pytest.raises(SwingDetectionError):
        detect_confirmed_swings(observations(["100", "102"]), reversal_threshold=threshold)


def test_delayed_feed_availability_is_not_collapsed_into_confirmation_time():
    event_time = START + timedelta(minutes=1)
    available_time = event_time + timedelta(seconds=3)
    items = (
        PriceObservation(START, Decimal(100), START + timedelta(seconds=1)),
        PriceObservation(event_time, Decimal(102), available_time),
    )
    result = detect_confirmed_swings(items, reversal_threshold="0.01")
    assert len(result) == 1
    assert result[0].confirmed_at_utc == event_time
    assert result[0].available_at_utc == available_time


def test_observation_availability_must_be_monotonic():
    items = (
        PriceObservation(START, Decimal(100), START + timedelta(minutes=2)),
        PriceObservation(
            START + timedelta(minutes=1),
            Decimal(102),
            START + timedelta(minutes=1, seconds=1),
        ),
    )
    with pytest.raises(SwingDetectionError, match="availability must be non-decreasing"):
        detect_confirmed_swings(items, reversal_threshold="0.01")


def test_price_observation_rejects_invalid_close():
    with pytest.raises(SwingDetectionError):
        PriceObservation(START, Decimal(0), START)


def test_insufficient_observations_produce_no_synthetic_swings():
    assert detect_confirmed_swings(
        observations(["100"]), reversal_threshold="0.01"
    ) == ()
