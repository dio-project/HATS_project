from datetime import UTC, datetime, timedelta

import pytest

from hats_api.layer1.scheduling import (
    CandleJobStatus,
    CandleScheduleError,
    CompletedCandle,
    CompletedCandleJob,
    CompletedCandleScheduler,
)
from hats_api.storage import ConfigStore


NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def scheduler():
    store = ConfigStore("sqlite:///:memory:")
    store.initialize()
    instance = CompletedCandleScheduler(store)
    yield instance
    store.engine.dispose()


def candle(**overrides):
    values = {
        "symbol": "EURUSD",
        "timeframe": "1h",
        "source": "dukascopy",
        "open_time_utc": NOW - timedelta(hours=1),
        "close_time_utc": NOW,
        "is_closed": True,
    }
    values.update(overrides)
    return CompletedCandle(**values)


def test_processes_completed_candle_once(scheduler):
    calls = []
    item = candle()

    first = scheduler.process(item, calls.append, now_utc=NOW)
    second = scheduler.process(item, calls.append, now_utc=NOW)

    assert first.status is CandleJobStatus.PROCESSED
    assert first.attempts == 1
    assert second.status is CandleJobStatus.SUCCEEDED
    assert second.attempts == 1
    assert calls == [item]
    assert scheduler.get_status(item.job_key).status is CandleJobStatus.SUCCEEDED


def test_failed_job_can_be_retried(scheduler):
    item = candle()

    def fail(_):
        raise RuntimeError("temporary downstream failure")

    with pytest.raises(RuntimeError, match="temporary downstream failure"):
        scheduler.process(item, fail, now_utc=NOW)

    assert scheduler.get_status(item.job_key).status is CandleJobStatus.FAILED

    result = scheduler.process(item, lambda _: None, now_utc=NOW)
    assert result.status is CandleJobStatus.PROCESSED
    assert result.attempts == 2


def test_expired_lease_can_be_reclaimed(scheduler):
    item = candle()
    scheduler.process(
        item,
        lambda _: (_ for _ in ()).throw(RuntimeError("simulate failed worker")),
        now_utc=NOW,
    ) if False else None

    with scheduler.store.session() as session:
        session.add(
            CompletedCandleJob(
                job_key=item.job_key,
                symbol=item.symbol,
                timeframe=item.timeframe,
                source=item.source,
                open_time_utc=item.open_time_utc.isoformat(),
                close_time_utc=item.close_time_utc.isoformat(),
                status="processing",
                attempts=1,
                lease_token="expired-worker",
                lease_until_utc=(NOW - timedelta(seconds=1)).isoformat(),
                created_at_utc=NOW.isoformat(),
            )
        )

    result = scheduler.process(item, lambda _: None, now_utc=NOW)
    assert result.status is CandleJobStatus.PROCESSED
    assert result.attempts == 2


def test_rejects_open_or_future_candles(scheduler):
    with pytest.raises(CandleScheduleError, match="completed"):
        candle(is_closed=False)

    future = candle(close_time_utc=NOW + timedelta(minutes=1))
    with pytest.raises(CandleScheduleError, match="before its close"):
        scheduler.process(future, lambda _: None, now_utc=NOW)


def test_candle_identity_includes_source_and_interval():
    original = candle()
    another_source = candle(source="ftmo-mt5")
    another_interval = candle(
        open_time_utc=NOW - timedelta(hours=2),
        close_time_utc=NOW - timedelta(hours=1),
    )

    assert len({original.job_key, another_source.job_key, another_interval.job_key}) == 3
