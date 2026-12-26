"""Durable, at-least-once processing for completed market candles.

The scheduler is event-driven: market-data ingestion calls it only after a
closed candle is persisted. A lease and deterministic candle key prevent
concurrent duplicate work. Callbacks must remain idempotent because a process
can crash after its side effect and before marking the job complete.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from uuid import uuid4

from sqlalchemy import Index, Integer, String, Text, or_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.storage import Base, ConfigStore


class CandleScheduleError(ValueError):
    """Invalid completed-candle scheduling input."""


class CandleJobStatus(StrEnum):
    SUCCEEDED = "succeeded"
    IN_PROGRESS = "in_progress"
    PROCESSED = "processed"
    FAILED = "failed"
    PENDING = "pending"


@dataclass(frozen=True, slots=True)
class CompletedCandle:
    symbol: str
    timeframe: str
    source: str
    open_time_utc: datetime
    close_time_utc: datetime
    is_closed: bool

    def __post_init__(self) -> None:
        symbol = self.symbol.strip().upper() if isinstance(self.symbol, str) else ""
        timeframe = self.timeframe.strip().lower() if isinstance(self.timeframe, str) else ""
        source = self.source.strip() if isinstance(self.source, str) else ""
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", symbol):
            raise CandleScheduleError("symbol must be a normalized instrument identifier")
        if not re.fullmatch(r"[1-9][0-9]*(m|h|d)", timeframe):
            raise CandleScheduleError("timeframe must be a positive minute/hour/day interval")
        if not source or len(source) > 100:
            raise CandleScheduleError("source must contain 1 to 100 characters")
        opened = _utc(self.open_time_utc, "open_time_utc")
        closed = _utc(self.close_time_utc, "close_time_utc")
        if closed <= opened:
            raise CandleScheduleError("candle close must follow candle open")
        if not isinstance(self.is_closed, bool) or not self.is_closed:
            raise CandleScheduleError("only explicitly completed candles may be scheduled")
        object.__setattr__(self, "symbol", symbol)
        object.__setattr__(self, "timeframe", timeframe)
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "open_time_utc", opened)
        object.__setattr__(self, "close_time_utc", closed)

    @property
    def job_key(self) -> str:
        identity = "|".join((
            self.symbol,
            self.timeframe,
            self.source,
            self.open_time_utc.isoformat(),
            self.close_time_utc.isoformat(),
        ))
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()


class CompletedCandleJob(Base):
    __tablename__ = "completed_candle_jobs"
    __table_args__ = (
        Index("ix_completed_candle_jobs_status_lease", "status", "lease_until_utc"),
        Index("ix_completed_candle_jobs_symbol_close", "symbol", "close_time_utc"),
    )

    job_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(12), nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    open_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    close_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lease_token: Mapped[str | None] = mapped_column(String(36), nullable=True)
    lease_until_utc: Mapped[str | None] = mapped_column(String(40), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    completed_at_utc: Mapped[str | None] = mapped_column(String(40), nullable=True)


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise CandleScheduleError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class CandleJobResult:
    status: CandleJobStatus
    job_key: str
    attempts: int


class CompletedCandleScheduler:
    """Claim and execute completed-candle work with recoverable leases."""

    def __init__(self, store: ConfigStore, *, lease_duration: timedelta = timedelta(minutes=5)):
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        if not isinstance(lease_duration, timedelta) or lease_duration <= timedelta(0):
            raise ValueError("lease_duration must be a positive timedelta")
        self.store = store
        self.lease_duration = lease_duration
        Base.metadata.create_all(store.engine)

    def process(
        self,
        candle: CompletedCandle,
        callback: Callable[[CompletedCandle], object],
        *,
        now_utc: datetime | None = None,
    ) -> CandleJobResult:
        """Run one callback; expired/failed jobs are retried at least once."""
        if not isinstance(candle, CompletedCandle):
            raise TypeError("candle must be a CompletedCandle")
        if not callable(callback):
            raise TypeError("callback must be callable")
        now = _utc(now_utc or datetime.now(UTC), "now_utc")
        if candle.close_time_utc > now:
            raise CandleScheduleError("a candle cannot be scheduled before its close time")

        token = str(uuid4())
        key = candle.job_key
        close_iso = candle.close_time_utc.isoformat()
        now_iso = now.isoformat()
        lease_until = (now + self.lease_duration).isoformat()

        with self.store.session() as session:
            record = session.get(CompletedCandleJob, key)
            if record is None:
                candidate = CompletedCandleJob(
                    job_key=key,
                    symbol=candle.symbol,
                    timeframe=candle.timeframe,
                    source=candle.source,
                    open_time_utc=candle.open_time_utc.isoformat(),
                    close_time_utc=close_iso,
                    status="pending",
                    attempts=0,
                    created_at_utc=now_iso,
                )
                try:
                    with session.begin_nested():
                        session.add(candidate)
                        session.flush()
                except IntegrityError:
                    pass

            claimed = session.execute(
                update(CompletedCandleJob)
                .where(
                    CompletedCandleJob.job_key == key,
                    CompletedCandleJob.status != "succeeded",
                    or_(
                        CompletedCandleJob.lease_until_utc.is_(None),
                        CompletedCandleJob.lease_until_utc <= now_iso,
                    ),
                )
                .values(
                    status="processing",
                    attempts=CompletedCandleJob.attempts + 1,
                    lease_token=token,
                    lease_until_utc=lease_until,
                    last_error=None,
                )
            )
            if claimed.rowcount != 1:
                record = session.get(CompletedCandleJob, key)
                if record is None:
                    raise RuntimeError("candle job disappeared during claim")
                status = (
                    CandleJobStatus.SUCCEEDED
                    if record.status == "succeeded"
                    else CandleJobStatus.IN_PROGRESS
                )
                return CandleJobResult(status, key, record.attempts)
            record = session.get(CompletedCandleJob, key)
            attempts = record.attempts if record is not None else 1

        try:
            callback(candle)
        except Exception as exc:
            with self.store.session() as session:
                session.execute(
                    update(CompletedCandleJob)
                    .where(
                        CompletedCandleJob.job_key == key,
                        CompletedCandleJob.lease_token == token,
                    )
                    .values(
                        status="failed",
                        lease_token=None,
                        lease_until_utc=None,
                        last_error=f"{type(exc).__name__}: {exc}"[:4000],
                    )
                )
            raise

        with self.store.session() as session:
            completed = session.execute(
                update(CompletedCandleJob)
                .where(
                    CompletedCandleJob.job_key == key,
                    CompletedCandleJob.lease_token == token,
                )
                .values(
                    status="succeeded",
                    lease_token=None,
                    lease_until_utc=None,
                    last_error=None,
                    completed_at_utc=datetime.now(UTC).isoformat(),
                )
            )
            if completed.rowcount != 1:
                raise RuntimeError(
                    "candle job lease was lost before completion; callback must be idempotent"
                )
        return CandleJobResult(CandleJobStatus.PROCESSED, key, attempts)

    def get_status(self, job_key: str) -> CandleJobResult | None:
        if not isinstance(job_key, str) or not re.fullmatch(r"[0-9a-f]{64}", job_key):
            raise ValueError("job_key must be a SHA-256 hex digest")
        with self.store.session() as session:
            record = session.get(CompletedCandleJob, job_key)
            if record is None:
                return None
            status = {
                "succeeded": CandleJobStatus.SUCCEEDED,
                "processing": CandleJobStatus.IN_PROGRESS,
                "pending": CandleJobStatus.PENDING,
                "failed": CandleJobStatus.FAILED,
            }[record.status]
            return CandleJobResult(status, job_key, record.attempts)
