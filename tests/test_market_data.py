from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from hats_api.main import app, configured_quote_staleness_seconds, store
from hats_api.market_data import CandleEvent, MarketDataService, QuoteTickEvent

client = TestClient(app)


def candle(
    *,
    open_time: datetime | None = None,
    close_time: datetime | None = None,
    close: str = "1.1000",
    source: str = "test-provider",
    is_closed: bool = True,
) -> CandleEvent:
    now = datetime.now(UTC)
    return CandleEvent(
        symbol="eurusd",
        timeframe="1h",
        open_time_utc=open_time or now - timedelta(minutes=59),
        close_time_utc=close_time or now - timedelta(seconds=10),
        open="1.0990",
        high="1.1010",
        low="1.0980",
        close=close,
        volume=100,
        is_closed=is_closed,
        source=source,
        source_timestamp="2026-10-25T12:00:00",
        source_timezone="Europe/London",
    )


@pytest.fixture(autouse=True)
def clean_store():
    store.reset_for_tests()


def test_candle_normalizes_offsets_to_utc_and_normalizes_symbol():
    value = candle(
        open_time=datetime.fromisoformat("2026-01-01T10:00:00+02:00"),
        close_time=datetime.fromisoformat("2026-01-01T11:00:00+02:00"),
    )
    assert value.symbol == "EURUSD"
    assert value.open_time_utc == datetime.fromisoformat("2026-01-01T08:00:00+00:00")
    assert value.close_time_utc == datetime.fromisoformat("2026-01-01T09:00:00+00:00")


def test_naive_timestamp_and_invalid_ohlc_are_rejected():
    with pytest.raises(ValidationError, match="UTC offset"):
        candle(open_time=datetime(2026, 1, 1, 10), close_time=datetime.now(UTC))
    with pytest.raises(ValidationError, match="high must be"):
        candle(close="1.1020")


def test_ingest_is_idempotent_and_conflicting_duplicate_is_not_overwritten():
    service = MarketDataService(store)
    original = candle()
    first = service.ingest(original)
    duplicate = service.ingest(original)
    conflict = service.ingest(
        candle(
            open_time=original.open_time_utc,
            close_time=original.close_time_utc,
            close="1.1005",
        )
    )

    assert first.status == "accepted"
    assert duplicate.status == "duplicate"
    assert conflict.status == "conflict"
    rows = service.get_candles("EURUSD", "1h")
    assert len(rows) == 1
    assert rows[0]["close"] == "1.1000"
    assert [event["event_type"] for event in service.get_quality_events()] == [
        "duplicate_candle", "duplicate_conflict"
    ]


def test_duplicate_decimal_formatting_is_compared_numerically():
    service = MarketDataService(store)
    original = candle()
    service.ingest(original)
    payload = original.model_dump()
    payload.update(
        open=Decimal("1.099"),
        high=Decimal("1.101"),
        low=Decimal("1.098"),
        close=Decimal("1.1"),
        volume=Decimal("100.0"),
    )
    equivalent = CandleEvent.model_validate(payload)

    result = service.ingest(equivalent)

    assert result.status == "duplicate"
    assert len(service.get_candles("EURUSD", "1h")) == 1


def test_stale_and_out_of_order_bars_generate_quality_events():
    service = MarketDataService(store, max_staleness_seconds=30)
    now = datetime.now(UTC)
    newer = candle(
        open_time=now - timedelta(minutes=59),
        close_time=now - timedelta(seconds=10),
    )
    older = candle(
        open_time=now - timedelta(hours=3),
        close_time=now - timedelta(hours=2, minutes=1),
    )

    service.ingest(newer)
    result = service.ingest(older)

    assert result.status == "accepted"
    assert set(result.quality_events) == {"stale_candle", "out_of_order_candle"}
    types = {event["event_type"] for event in service.get_quality_events()}
    assert {"stale_candle", "out_of_order_candle"} <= types


def test_closed_bar_and_health_status_are_explicit():
    service = MarketDataService(store)
    assert service.health()["trading_input_eligible"] is False
    result = service.ingest(candle(is_closed=False))
    assert result.status == "accepted"
    assert service.get_candles("EURUSD", "1h")[0]["is_closed"] is False
    health = service.health()
    assert health["trading_input_eligible"] is False
    assert health["status"] == "degraded"
    assert health["reason"] == "Latest candle is still forming."


def test_market_data_api_ingests_lists_and_reports_health():
    payload = candle().model_dump(mode="json")
    accepted = client.post("/api/market-data/candles", json=payload)
    assert accepted.status_code == 200
    assert accepted.json()["status"] == "accepted"

    fetched = client.get(
        "/api/market-data/candles", params={"symbol": "EURUSD", "timeframe": "1h"}
    )
    assert fetched.status_code == 200
    assert len(fetched.json()["candles"]) == 1
    assert fetched.json()["candles"][0]["open_time_utc"].endswith("+00:00")

    health = client.get("/api/market-data/health")
    assert health.status_code == 200
    assert health.json()["trading_input_eligible"] is True


def test_market_data_api_rejects_naive_timestamp():
    payload = candle().model_dump(mode="json")
    payload["open_time_utc"] = "2026-01-01T10:00:00"
    response = client.post("/api/market-data/candles", json=payload)
    assert response.status_code == 422


def test_non_finite_ohlc_values_are_rejected():
    payload = candle().model_dump()
    payload["open"] = Decimal("Infinity")
    with pytest.raises(ValidationError) as exc_info:
        CandleEvent.model_validate(payload)

    assert any(
        error["loc"] == ("open",) and error["type"] == "finite_number"
        for error in exc_info.value.errors()
    )


def test_future_dated_candle_is_rejected_and_recorded():
    service = MarketDataService(store)
    now = datetime.now(UTC)
    candidate = candle(
        open_time=now - timedelta(minutes=59),
        close_time=now + timedelta(minutes=10),
    )

    result = service.ingest(candidate)

    assert result.status == "rejected"
    assert result.quality_events == ["future_timestamp"]
    assert service.get_candles("EURUSD", "1h") == []
    assert service.get_quality_events()[-1]["event_type"] == "future_timestamp"



def test_four_hour_analysis_candles_are_supported():
    payload = candle().model_dump()
    payload["timeframe"] = "4h"
    value = CandleEvent.model_validate(payload)
    assert value.timeframe == "4h"



def quote(
    *,
    timestamp: datetime | None = None,
    bid: str = "1.1000",
    ask: str = "1.1002",
    sequence: int | None = None,
    source: str = "test-provider",
) -> QuoteTickEvent:
    return QuoteTickEvent(
        symbol="eurusd",
        timestamp_utc=timestamp or datetime.now(UTC) - timedelta(seconds=1),
        bid=bid,
        ask=ask,
        source=source,
        sequence=sequence,
        source_timestamp="2026-10-25T12:00:00",
        source_timezone="Europe/London",
    )


def test_quote_normalizes_symbol_and_timestamp_and_allows_locked_market():
    value = quote(
        timestamp=datetime.fromisoformat("2026-01-01T10:00:00+02:00"),
        bid="1.1000",
        ask="1.1000",
    )
    assert value.symbol == "EURUSD"
    assert value.timestamp_utc == datetime.fromisoformat("2026-01-01T08:00:00+00:00")
    assert value.bid == value.ask


def test_crossed_quote_naive_timestamp_and_non_finite_prices_are_rejected():
    with pytest.raises(ValidationError, match="greater than or equal"):
        quote(bid="1.1002", ask="1.1000")
    with pytest.raises(ValidationError, match="UTC offset"):
        quote(timestamp=datetime(2026, 1, 1, 10))
    payload = quote().model_dump()
    payload["bid"] = Decimal("Infinity")
    with pytest.raises(ValidationError):
        QuoteTickEvent.model_validate(payload)


def test_quote_ingestion_is_idempotent_and_conflicting_identity_is_not_overwritten():
    service = MarketDataService(store)
    original = quote(sequence=7)
    first = service.ingest_quote(original)
    duplicate = service.ingest_quote(original)
    conflict = service.ingest_quote(
        quote(
            timestamp=original.timestamp_utc,
            bid="1.1001",
            ask="1.1003",
            sequence=7,
        )
    )

    assert first.status == "accepted"
    assert duplicate.status == "duplicate"
    assert duplicate.quality_events == []
    assert conflict.status == "conflict"
    rows = service.get_quotes(
        "EURUSD",
        "test-provider",
        original.timestamp_utc - timedelta(seconds=1),
        original.timestamp_utc + timedelta(seconds=1),
    )
    assert len(rows) == 1
    assert rows[0]["bid"] == "1.1000"
    assert rows[0]["sequence"] == 7


def test_duplicate_timestamp_requires_explicit_sequence_ordering():
    service = MarketDataService(store)
    timestamp = datetime.now(UTC) - timedelta(seconds=1)
    service.ingest_quote(quote(timestamp=timestamp))
    rejected = service.ingest_quote(
        quote(timestamp=timestamp, bid="1.1001", ask="1.1003", sequence=1)
    )
    assert rejected.status == "rejected"
    assert rejected.quality_events == ["duplicate_timestamp_missing_sequence"]


def test_multiple_updates_at_same_timestamp_are_ordered_by_sequence():
    service = MarketDataService(store)
    timestamp = datetime.now(UTC) - timedelta(seconds=1)
    service.ingest_quote(quote(timestamp=timestamp, sequence=1))
    service.ingest_quote(
        quote(timestamp=timestamp, bid="1.1001", ask="1.1003", sequence=2)
    )
    rows = service.get_quotes(
        "EURUSD",
        "test-provider",
        timestamp - timedelta(seconds=1),
        timestamp + timedelta(seconds=1),
    )
    assert [row["sequence"] for row in rows] == [1, 2]


def test_out_of_order_quote_sequence_is_preserved_and_flagged():
    service = MarketDataService(store)
    timestamp = datetime.now(UTC) - timedelta(seconds=1)
    service.ingest_quote(quote(timestamp=timestamp, sequence=2))
    result = service.ingest_quote(
        quote(timestamp=timestamp, bid="1.1001", ask="1.1003", sequence=1)
    )
    assert result.status == "accepted"
    assert result.quality_events == ["out_of_order_quote"]


def test_stale_and_future_quotes_are_explicit_quality_events():
    service = MarketDataService(
        store,
        max_quote_staleness_seconds=30,
    )
    stale = service.ingest_quote(
        quote(timestamp=datetime.now(UTC) - timedelta(minutes=5))
    )
    future = service.ingest_quote(
        quote(timestamp=datetime.now(UTC) + timedelta(minutes=2))
    )
    assert stale.status == "accepted"
    assert stale.quality_events == ["stale_quote"]
    assert future.status == "rejected"
    assert future.quality_events == ["future_quote_timestamp"]


def test_quote_range_query_is_half_open_and_returns_chronological_order():
    service = MarketDataService(store)
    start = datetime.now(UTC) - timedelta(seconds=10)
    first = quote(timestamp=start + timedelta(seconds=1), sequence=1)
    second = quote(timestamp=start + timedelta(seconds=2), sequence=1)
    boundary = quote(timestamp=start + timedelta(seconds=5), sequence=1)
    for item in (second, boundary, first):
        service.ingest_quote(item)

    rows = service.get_quotes(
        "eurusd",
        "test-provider",
        start,
        start + timedelta(seconds=5),
    )
    assert [row["timestamp_utc"] for row in rows] == [
        first.timestamp_utc.isoformat(),
        second.timestamp_utc.isoformat(),
    ]


def test_quote_health_reports_unavailable_then_fresh_quote():
    service = MarketDataService(store, max_quote_staleness_seconds=30)
    assert service.quote_health()["trading_input_eligible"] is False
    service.ingest_quote(quote())
    health = service.quote_health(symbol="EURUSD")
    assert health["status"] == "ok"
    assert health["symbol"] == "EURUSD"
    assert health["trading_input_eligible"] is True
    other_symbol = service.quote_health(symbol="GBPUSD")
    assert other_symbol["status"] == "unavailable"
    assert other_symbol["trading_input_eligible"] is False


def test_quote_api_ingests_and_retrieves_bid_ask_ticks():
    payload = quote().model_dump(mode="json")
    accepted = client.post("/api/market-data/quotes", json=payload)
    assert accepted.status_code == 200
    assert accepted.json()["status"] == "accepted"

    timestamp = datetime.fromisoformat(payload["timestamp_utc"])
    fetched = client.get(
        "/api/market-data/quotes",
        params={
            "symbol": "EURUSD",
            "source": "test-provider",
            "start_time_utc": (timestamp - timedelta(seconds=1)).isoformat(),
            "end_time_utc": (timestamp + timedelta(seconds=1)).isoformat(),
        },
    )
    assert fetched.status_code == 200
    assert len(fetched.json()["quotes"]) == 1
    assert fetched.json()["quotes"][0]["ask"] == "1.1002"

    health = client.get(
        "/api/market-data/quotes/health",
        params={"symbol": "EURUSD", "source": "test-provider"},
    )
    assert health.status_code == 200
    assert health.json()["status"] == "unconfigured"
    assert health.json()["trading_input_eligible"] is False


def test_market_data_api_accepts_four_hour_analysis_candles():
    payload = candle().model_dump(mode="json")
    payload["timeframe"] = "4h"
    response = client.post("/api/market-data/candles", json=payload)
    assert response.status_code == 200
    assert response.json()["status"] == "accepted"



def test_quote_staleness_threshold_must_be_an_explicit_positive_integer():
    with pytest.raises(ValueError, match="positive integer"):
        MarketDataService(store, max_quote_staleness_seconds=0)
    with pytest.raises(ValueError, match="positive integer"):
        MarketDataService(store, max_quote_staleness_seconds=True)



def test_quote_sequence_rejects_boolean_and_float_values():
    payload = quote().model_dump()
    payload["sequence"] = True
    with pytest.raises(ValidationError, match="must be an integer"):
        QuoteTickEvent.model_validate(payload)
    payload["sequence"] = 1.5
    with pytest.raises(ValidationError, match="must be an integer"):
        QuoteTickEvent.model_validate(payload)



def test_quote_range_query_rejects_silent_truncation():
    service = MarketDataService(store)
    start = datetime.now(UTC) - timedelta(seconds=10)
    for index in range(3):
        service.ingest_quote(
            quote(
                timestamp=start + timedelta(seconds=index + 1),
                sequence=1,
            )
        )
    with pytest.raises(ValueError, match="exceeds the requested limit"):
        service.get_quotes(
            "EURUSD",
            "test-provider",
            start,
            start + timedelta(seconds=5),
            limit=2,
        )


def test_quote_range_limit_requires_a_positive_integer():
    service = MarketDataService(store)
    start = datetime.now(UTC) - timedelta(seconds=10)
    for invalid_limit in (0, True, 1.5):
        with pytest.raises(ValueError, match="integer between"):
            service.get_quotes(
                "EURUSD",
                "test-provider",
                start,
                start + timedelta(seconds=5),
                limit=invalid_limit,
            )



def test_quote_keyset_pagination_preserves_total_order_and_returns_all_pages():
    service = MarketDataService(store)
    start = datetime.now(UTC) - timedelta(minutes=1)
    timestamps = (
        start + timedelta(seconds=1),
        start + timedelta(seconds=1),
        start + timedelta(seconds=2),
        start + timedelta(seconds=3),
        start + timedelta(seconds=4),
    )
    for index, timestamp in enumerate(timestamps, start=1):
        service.ingest_quote(
            quote(
                timestamp=timestamp,
                sequence=index if timestamp == timestamps[0] else 1,
                bid=f"1.10{index}",
                ask=f"1.10{index + 2}",
            )
        )

    first = service.get_quotes_page(
        "EURUSD",
        "test-provider",
        start,
        start + timedelta(minutes=1),
        page_size=2,
    )
    assert len(first["quotes"]) == 2
    assert first["has_more"] is True
    assert first["next_cursor"] == first["quotes"][-1]["quote_key"]

    second = service.get_quotes_page(
        "EURUSD",
        "test-provider",
        start,
        start + timedelta(minutes=1),
        page_size=2,
        cursor=first["next_cursor"],
    )
    third = service.get_quotes_page(
        "EURUSD",
        "test-provider",
        start,
        start + timedelta(minutes=1),
        page_size=2,
        cursor=second["next_cursor"],
    )
    assert len(second["quotes"]) == 2
    assert len(third["quotes"]) == 1
    assert third["has_more"] is False
    paged_keys = [
        row["quote_key"]
        for page in (first, second, third)
        for row in page["quotes"]
    ]
    streamed_keys = [
        row["quote_key"]
        for row in service.iter_quotes(
            "EURUSD",
            "test-provider",
            start,
            start + timedelta(minutes=1),
            page_size=2,
        )
    ]
    assert paged_keys == streamed_keys
    assert len(paged_keys) == 5
    assert len(set(paged_keys)) == 5


def test_quote_keyset_cursor_is_bound_to_query_scope():
    service = MarketDataService(store)
    start = datetime.now(UTC) - timedelta(minutes=1)
    service.ingest_quote(quote(timestamp=start + timedelta(seconds=1), sequence=1))
    first = service.get_quotes_page(
        "EURUSD",
        "test-provider",
        start,
        start + timedelta(minutes=1),
        page_size=1,
    )
    with pytest.raises(ValueError, match="does not belong"):
        service.get_quotes_page(
            "GBPUSD",
            "test-provider",
            start,
            start + timedelta(minutes=1),
            page_size=1,
            cursor=first["quotes"][0]["quote_key"],
        )


def test_quote_page_api_exposes_keyset_cursor():
    timestamp = datetime.now(UTC) - timedelta(seconds=5)
    for index in range(3):
        client.post(
            "/api/market-data/quotes",
            json=quote(
                timestamp=timestamp + timedelta(seconds=index),
                sequence=1,
            ).model_dump(mode="json"),
        )
    response = client.get(
        "/api/market-data/quotes/page",
        params={
            "symbol": "EURUSD",
            "source": "test-provider",
            "start_time_utc": (timestamp - timedelta(seconds=1)).isoformat(),
            "end_time_utc": (timestamp + timedelta(seconds=5)).isoformat(),
            "page_size": 2,
        },
    )
    assert response.status_code == 200
    assert len(response.json()["quotes"]) == 2
    assert response.json()["has_more"] is True
    assert response.json()["next_cursor"]



def test_quote_staleness_configuration_requires_explicit_positive_integer(monkeypatch):
    monkeypatch.delenv("HATS_MAX_QUOTE_STALENESS_SECONDS", raising=False)
    assert configured_quote_staleness_seconds() is None

    monkeypatch.setenv("HATS_MAX_QUOTE_STALENESS_SECONDS", "45")
    assert configured_quote_staleness_seconds() == 45

    for invalid in ("", "0", "-1", "1.5", "045", "+45"):
        monkeypatch.setenv("HATS_MAX_QUOTE_STALENESS_SECONDS", invalid)
        with pytest.raises(RuntimeError, match="positive integer"):
            configured_quote_staleness_seconds()


def test_completed_candle_handler_runs_after_acceptance_and_on_duplicate_retry():
    handled = []
    service = MarketDataService(store, completed_candle_handler=handled.append)
    item = candle(is_closed=True)

    accepted = service.ingest(item)
    duplicate = service.ingest(item)

    assert accepted.status == "accepted"
    assert duplicate.status == "duplicate"
    assert handled == [item]


def test_completed_candle_handler_ignores_open_candles_and_conflicts():
    handled = []
    service = MarketDataService(store, completed_candle_handler=handled.append)
    open_item = candle(is_closed=False)
    service.ingest(open_item)
    closed_item = candle(is_closed=True)
    service.ingest(closed_item)
    conflicting = candle(
        open_time=closed_item.open_time_utc,
        close_time=closed_item.close_time_utc,
        close="1.1005",
    )
    result = service.ingest(conflicting)

    assert result.status == "conflict"
    assert handled == [closed_item]



def test_completed_candle_outbox_is_durable_and_dispatchable():
    from hats_api.market_data import CompletedCandleOutboxRecord

    service = MarketDataService(store)
    item = candle(is_closed=True)
    result = service.ingest(item)

    assert result.status == "accepted"
    with store.session() as session:
        rows = session.query(CompletedCandleOutboxRecord).all()
        assert len(rows) == 1
        assert rows[0].status == "pending"
        assert rows[0].attempts == 0

    handled = []
    assert service.dispatch_completed_candles(handled.append) == 1
    assert handled == [item]
    assert service.dispatch_completed_candles(handled.append) == 0

    duplicate = service.ingest(item)
    assert duplicate.status == "duplicate"
    assert handled == [item]


def test_completed_candle_outbox_retries_after_handler_failure():
    from hats_api.market_data import CompletedCandleOutboxRecord

    attempts = []

    def handler(item):
        attempts.append(item)
        if len(attempts) == 1:
            raise RuntimeError("temporary worker failure")

    service = MarketDataService(store, completed_candle_handler=handler)
    item = candle(is_closed=True)
    with pytest.raises(RuntimeError, match="temporary worker failure"):
        service.ingest(item)

    with store.session() as session:
        record = session.query(CompletedCandleOutboxRecord).one()
        assert record.status == "pending"
        assert record.attempts == 1
        assert "temporary worker failure" in record.last_error
        record.available_at_utc = "2000-01-01T00:00:00+00:00"

    retried = service.ingest(item)

    assert retried.status == "duplicate"
    assert attempts == [item, item]
    with store.session() as session:
        record = session.query(CompletedCandleOutboxRecord).one()
        assert record.status == "delivered"
        assert record.attempts == 2
        assert record.delivered_at_utc is not None


def test_completed_candle_outbox_recovers_expired_worker_lease():
    from hats_api.market_data import CompletedCandleOutboxRecord

    service = MarketDataService(store)
    service.ingest(candle(is_closed=True))
    with store.session() as session:
        record = session.query(CompletedCandleOutboxRecord).one()
        record.status = "processing"
        record.lease_token = "expired-worker"
        record.lease_until_utc = "2000-01-01T00:00:00+00:00"

    handled = []
    assert service.dispatch_completed_candles(handled.append) == 1
    assert len(handled) == 1
    with store.session() as session:
        record = session.query(CompletedCandleOutboxRecord).one()
        assert record.status == "delivered"
        assert record.lease_token is None



def test_outbox_dispatch_filters_source_timeframes():
    service = MarketDataService(store)
    one_hour = candle(is_closed=True)
    four_hour = CandleEvent(
        symbol="EURUSD",
        timeframe="4h",
        open_time_utc=one_hour.close_time_utc - timedelta(hours=4),
        close_time_utc=one_hour.close_time_utc,
        open="1.0990",
        high="1.1010",
        low="1.0980",
        close="1.1000",
        is_closed=True,
        source="test-provider",
    )
    service.ingest(one_hour)
    service.ingest(four_hour)

    handled = []
    assert service.dispatch_completed_candles(
        handled.append,
        timeframes=("1h",),
    ) == 1
    assert [item.timeframe for item in handled] == ["1h"]
    assert service.dispatch_completed_candles(
        handled.append,
        timeframes=("4h",),
    ) == 1
    assert [item.timeframe for item in handled] == ["1h", "4h"]



def test_completed_candle_outbox_status_reports_backlog_and_delivery():
    service = MarketDataService(store)
    service.ingest(candle(is_closed=True))

    pending = service.completed_candle_outbox_status()
    assert pending["pending"] == 1
    assert pending["processing"] == 0
    assert pending["delivered"] == 0
    assert pending["oldest_pending_age_seconds"] is not None

    service.dispatch_completed_candles(lambda _: None)
    delivered = service.completed_candle_outbox_status()
    assert delivered["pending"] == 0
    assert delivered["delivered"] == 1
    assert delivered["oldest_pending_age_seconds"] is None



def test_source_scoped_candle_range_is_half_open_and_fails_on_truncation():
    service = MarketDataService(store, max_staleness_seconds=10**9)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    for index in range(3):
        open_time = start + timedelta(hours=index)
        service.ingest(
            candle(
                open_time=open_time,
                close_time=open_time + timedelta(hours=1),
                source="feed-a",
            )
        )
    service.ingest(
        candle(
            open_time=start,
            close_time=start + timedelta(hours=1),
            source="feed-b",
        )
    )

    rows = service.get_candles_range(
        "EURUSD",
        "1h",
        "feed-a",
        start,
        start + timedelta(hours=2),
        limit=2,
    )

    assert len(rows) == 2
    assert [item["source"] for item in rows] == ["feed-a", "feed-a"]
    assert rows[0]["open_time_utc"] == start.isoformat()
    with pytest.raises(ValueError, match="exceeds"):
        service.get_candles_range(
            "EURUSD",
            "1h",
            "feed-a",
            start,
            start + timedelta(hours=3),
            limit=2,
        )


def test_source_scoped_candle_range_rejects_naive_or_invalid_bounds():
    service = MarketDataService(store)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    with pytest.raises(ValueError, match="timezone-aware"):
        service.get_candles_range(
            "EURUSD",
            "1h",
            "feed-a",
            datetime(2026, 1, 1),
            start + timedelta(hours=1),
        )
    with pytest.raises(ValueError, match="must follow"):
        service.get_candles_range(
            "EURUSD",
            "1h",
            "feed-a",
            start,
            start,
        )
