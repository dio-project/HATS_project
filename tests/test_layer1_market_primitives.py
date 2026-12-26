from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from hats_api.layer1.market_primitives import (
    MarketPrimitiveError,
    Quote,
    build_midpoint_ohlc,
    calculate_log_returns,
    validate_quote_order,
)


T0 = datetime(2026, 1, 1, tzinfo=UTC)


def quote(seconds: int, bid: str, ask: str, sequence: int | None = None) -> Quote:
    return Quote(T0 + timedelta(seconds=seconds), Decimal(bid), Decimal(ask), sequence)


def test_quote_midpoint_and_locked_quote_are_valid():
    assert quote(0, "1.1000", "1.1002").midpoint == Decimal("1.1001")
    assert quote(1, "1.1000", "1.1000").midpoint == Decimal("1.1000")


@pytest.mark.parametrize(
    ("bid", "ask"),
    [("0", "1"), ("-1", "1"), ("1", "NaN"), ("1.1", "1.0")],
)
def test_invalid_and_crossed_quotes_are_rejected(bid: str, ask: str):
    with pytest.raises(MarketPrimitiveError):
        quote(0, bid, ask)


def test_float_prices_are_rejected():
    with pytest.raises(MarketPrimitiveError, match="Decimal, string, or integer"):
        Quote(T0, 1.1, Decimal("1.2"))


def test_quote_timestamp_is_normalized_to_utc():
    local = datetime(2026, 1, 1, 1, tzinfo=timezone(timedelta(hours=1)))
    assert Quote(local, Decimal("1"), Decimal("1")).timestamp_utc == T0


def test_same_timestamp_events_are_preserved_in_sequence_order():
    events = (quote(0, "1.0", "1.2", 4), quote(0, "1.2", "1.4", 5))
    assert validate_quote_order(events) == events
    bar = build_midpoint_ohlc(
        events, open_time_utc=T0, close_time_utc=T0 + timedelta(minutes=1)
    )
    assert bar.observation_count == 2
    assert bar.open == Decimal("1.1")
    assert bar.close == Decimal("1.3")


@pytest.mark.parametrize(
    "events",
    [
        (quote(0, "1", "1.1"), quote(0, "1", "1.1")),
        (quote(0, "1", "1.1", 2), quote(0, "1", "1.1", 2)),
        (quote(1, "1", "1.1"), quote(0, "1", "1.1")),
    ],
)
def test_ambiguous_or_out_of_order_quotes_are_rejected(events):
    with pytest.raises(MarketPrimitiveError):
        validate_quote_order(events)


def test_midpoint_ohlc_uses_half_open_interval_and_source_order():
    events = (
        quote(-1, "1.0", "1.2"),
        quote(0, "1.1", "1.3"),
        quote(10, "1.3", "1.5"),
        quote(59, "1.0", "1.2"),
        quote(60, "1.8", "2.0"),
    )
    bar = build_midpoint_ohlc(
        events, open_time_utc=T0, close_time_utc=T0 + timedelta(seconds=60)
    )
    assert (bar.open, bar.high, bar.low, bar.close) == (
        Decimal("1.2"), Decimal("1.4"), Decimal("1.1"), Decimal("1.1")
    )
    assert bar.observation_count == 3


def test_empty_interval_is_not_fabricated():
    with pytest.raises(MarketPrimitiveError, match="empty interval"):
        build_midpoint_ohlc(
            [quote(60, "1", "1.1")],
            open_time_utc=T0,
            close_time_utc=T0 + timedelta(seconds=60),
        )


def test_log_returns_are_consecutive_and_decimal():
    result = calculate_log_returns(["1", "2", "4"])
    assert len(result) == 2
    assert result[0] == result[1]
    assert abs(result[0] - Decimal(2).ln()) < Decimal("1e-26")


@pytest.mark.parametrize("prices", [[], ["1"], ["1", "0"], ["1", "NaN"]])
def test_log_returns_reject_insufficient_or_invalid_prices(prices):
    with pytest.raises(MarketPrimitiveError):
        calculate_log_returns(prices)
