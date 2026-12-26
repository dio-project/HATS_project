"""Canonical, provider-independent market-data contracts and persistence.

Provider adapters should translate vendor payloads into CandleEvent and
QuoteTickEvent. This module never silently repairs OHLC values or assumes a
provider's timestamp convention.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Literal
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import (
    Boolean,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    and_,
    func,
    or_,
    select,
    update,
)
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.storage import Base, ConfigStore, utc_now

Timeframe = Literal["5m", "15m", "30m", "1h", "4h", "5h", "12h", "1d"]


class CandleEvent(BaseModel):
    """Versioned canonical candle. Datetimes are instants, normalized to UTC."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    symbol: str = Field(min_length=3, max_length=20)
    timeframe: Timeframe
    open_time_utc: datetime
    close_time_utc: datetime
    open: Decimal = Field(gt=0)
    high: Decimal = Field(gt=0)
    low: Decimal = Field(gt=0)
    close: Decimal = Field(gt=0)
    volume: Decimal | None = Field(default=None, ge=0)
    is_closed: bool
    source: str = Field(min_length=1, max_length=100)
    sequence: int | None = Field(default=None, ge=0)
    source_timestamp: str | None = Field(default=None, max_length=100)
    source_timezone: str | None = Field(default=None, max_length=100)

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("Symbol must not be empty")
        return normalized

    @field_validator("source")
    @classmethod
    def normalize_source(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Source must not be empty")
        return normalized

    @field_validator("open", "high", "low", "close", "volume")
    @classmethod
    def require_finite_numeric_values(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and not value.is_finite():
            raise ValueError("OHLC and volume values must be finite decimals")
        return value

    @field_validator("open_time_utc", "close_time_utc")
    @classmethod
    def require_aware_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Candle timestamps must include a UTC offset")
        return value.astimezone(UTC)

    @field_validator("source_timezone")
    @classmethod
    def validate_source_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Unknown IANA source time zone: {value}") from exc
        return value

    @model_validator(mode="after")
    def validate_ohlc_and_times(self) -> CandleEvent:
        if self.close_time_utc <= self.open_time_utc:
            raise ValueError("Candle close time must be later than open time")
        if self.high < max(self.open, self.close, self.low):
            raise ValueError("Candle high must be >= open, close, and low")
        if self.low > min(self.open, self.close, self.high):
            raise ValueError("Candle low must be <= open, close, and high")
        return self


class CandleIngestResult(BaseModel):
    status: Literal["accepted", "duplicate", "conflict", "rejected"]
    candle_id: int | None = None
    quality_events: list[str] = Field(default_factory=list)


class QuoteTickEvent(BaseModel):
    """Canonical bid/ask quote tick; locked quotes are valid, crossed quotes are not."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    symbol: str = Field(min_length=3, max_length=20)
    timestamp_utc: datetime
    bid: Decimal = Field(gt=0)
    ask: Decimal = Field(gt=0)
    source: str = Field(min_length=1, max_length=100)
    sequence: int | None = Field(default=None, ge=0)
    source_timestamp: str | None = Field(default=None, max_length=100)
    source_timezone: str | None = Field(default=None, max_length=100)

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("Symbol must not be empty")
        return normalized

    @field_validator("source")
    @classmethod
    def normalize_source(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Source must not be empty")
        return normalized

    @field_validator("timestamp_utc")
    @classmethod
    def require_aware_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Quote timestamp must include a UTC offset")
        return value.astimezone(UTC)

    @field_validator("sequence", mode="before")
    @classmethod
    def require_integer_sequence(cls, value: object) -> object:
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise ValueError("Quote sequence must be an integer")
        return value

    @field_validator("bid", "ask")
    @classmethod
    def require_finite_prices(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("Quote prices must be finite decimals")
        return value

    @field_validator("source_timezone")
    @classmethod
    def validate_source_timezone(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"Unknown IANA source time zone: {value}") from exc
        return value

    @model_validator(mode="after")
    def validate_quote(self) -> QuoteTickEvent:
        if self.ask < self.bid:
            raise ValueError("Ask must be greater than or equal to bid")
        return self


class QuoteIngestResult(BaseModel):
    status: Literal["accepted", "duplicate", "conflict", "rejected"]
    quote_key: str | None = None
    quality_events: list[str] = Field(default_factory=list)


class MarketCandle(Base):
    __tablename__ = "market_candles"
    __table_args__ = (
        UniqueConstraint(
            "symbol", "timeframe", "source", "open_time_utc",
            name="uq_market_candle_source_bar",
        ),
        Index("ix_market_candles_symbol_time", "symbol", "timeframe", "open_time_utc"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(8), nullable=False)
    open_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    close_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    open: Mapped[str] = mapped_column(String(40), nullable=False)
    high: Mapped[str] = mapped_column(String(40), nullable=False)
    low: Mapped[str] = mapped_column(String(40), nullable=False)
    close: Mapped[str] = mapped_column(String(40), nullable=False)
    volume: Mapped[str | None] = mapped_column(String(40), nullable=True)
    is_closed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    sequence: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_timestamp: Mapped[str | None] = mapped_column(String(100), nullable=True)
    source_timezone: Mapped[str | None] = mapped_column(String(100), nullable=True)
    ingested_at: Mapped[str] = mapped_column(String(40), nullable=False)


class MarketQuote(Base):
    __tablename__ = "market_quotes"
    __table_args__ = (
        Index("ix_market_quotes_symbol_time", "symbol", "timestamp_utc"),
        Index("ix_market_quotes_source_time", "symbol", "source", "timestamp_utc"),
    )

    quote_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    schema_version: Mapped[int] = mapped_column(Integer, nullable=False)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    timestamp_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    bid: Mapped[str] = mapped_column(String(40), nullable=False)
    ask: Mapped[str] = mapped_column(String(40), nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    sequence: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source_timestamp: Mapped[str | None] = mapped_column(String(100), nullable=True)
    source_timezone: Mapped[str | None] = mapped_column(String(100), nullable=True)
    ingested_at: Mapped[str] = mapped_column(String(40), nullable=False)


class MarketDataQualityEvent(Base):
    __tablename__ = "market_data_quality_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_at: Mapped[str] = mapped_column(String(40), nullable=False)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(8), nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    event_type: Mapped[str] = mapped_column(String(40), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    details_json: Mapped[str] = mapped_column(Text, nullable=False)


class CompletedCandleOutboxRecord(Base):
    """Durable delivery record for accepted, explicitly closed candles."""

    __tablename__ = "completed_candle_outbox"
    __table_args__ = (
        Index("ix_completed_candle_outbox_status_available", "status", "available_at_utc", "created_at_utc"),
    )

    event_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    created_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    available_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(8), nullable=False)
    lease_token: Mapped[str | None] = mapped_column(String(32), nullable=True)
    lease_until_utc: Mapped[str | None] = mapped_column(String(40), nullable=True)
    delivered_at_utc: Mapped[str | None] = mapped_column(String(40), nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)


class MarketDataService:
    """Persist candles and explicit quality observations using the configured SQL store."""

    def __init__(
        self,
        store: ConfigStore,
        max_staleness_seconds: int = 7200,
        max_quote_staleness_seconds: int | None = None,
        completed_candle_handler: Callable[[CandleEvent], object] | None = None,
    ):
        if (
            isinstance(max_staleness_seconds, bool)
            or not isinstance(max_staleness_seconds, int)
            or max_staleness_seconds <= 0
        ):
            raise ValueError("max_staleness_seconds must be a positive integer")
        if max_quote_staleness_seconds is not None and (
            isinstance(max_quote_staleness_seconds, bool)
            or not isinstance(max_quote_staleness_seconds, int)
            or max_quote_staleness_seconds <= 0
        ):
            raise ValueError(
                "max_quote_staleness_seconds must be a positive integer when set"
            )
        self.store = store
        self.max_staleness_seconds = max_staleness_seconds
        if completed_candle_handler is not None and not callable(completed_candle_handler):
            raise TypeError("completed_candle_handler must be callable")
        self.max_quote_staleness_seconds = max_quote_staleness_seconds
        self.completed_candle_handler = completed_candle_handler
        Base.metadata.create_all(self.store.engine)

    @staticmethod
    def _iso(value: datetime) -> str:
        return value.astimezone(UTC).isoformat()

    def _quality(
        self, session, candle: CandleEvent, event_type: str, severity: str, details: dict
    ) -> None:
        session.add(
            MarketDataQualityEvent(
                event_at=self._iso(utc_now()),
                symbol=candle.symbol,
                timeframe=candle.timeframe,
                source=candle.source,
                event_type=event_type,
                severity=severity,
                details_json=json.dumps(details, sort_keys=True),
            )
        )

    def _quote_quality(
        self,
        session,
        quote: QuoteTickEvent,
        event_type: str,
        severity: str,
        details: dict,
    ) -> None:
        session.add(
            MarketDataQualityEvent(
                event_at=self._iso(utc_now()),
                symbol=quote.symbol,
                timeframe="tick",
                source=quote.source,
                event_type=event_type,
                severity=severity,
                details_json=json.dumps(details, sort_keys=True),
            )
        )

    @staticmethod
    def _quote_key(quote: QuoteTickEvent) -> str:
        identity = "|".join(
            (
                quote.symbol,
                quote.source,
                quote.timestamp_utc.isoformat(),
                str(quote.sequence) if quote.sequence is not None else "no-sequence",
            )
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def ingest_quote(self, quote: QuoteTickEvent) -> QuoteIngestResult:
        """Persist a quote without guessing the order of duplicate timestamps."""
        if not isinstance(quote, QuoteTickEvent):
            raise TypeError("quote must be a QuoteTickEvent")
        quote_key = self._quote_key(quote)
        with self.store.session() as session:
            existing = session.get(MarketQuote, quote_key)
            if existing is not None:
                same = (
                    Decimal(existing.bid) == quote.bid
                    and Decimal(existing.ask) == quote.ask
                )
                if same:
                    return QuoteIngestResult(
                        status="duplicate",
                        quote_key=existing.quote_key,
                    )
                self._quote_quality(
                    session,
                    quote,
                    "duplicate_quote_conflict",
                    "error",
                    {"existing_quote_key": existing.quote_key},
                )
                return QuoteIngestResult(
                    status="conflict",
                    quote_key=existing.quote_key,
                    quality_events=["duplicate_quote_conflict"],
                )

            same_timestamp = session.scalars(
                select(MarketQuote).where(
                    MarketQuote.symbol == quote.symbol,
                    MarketQuote.source == quote.source,
                    MarketQuote.timestamp_utc == self._iso(quote.timestamp_utc),
                )
            ).all()
            if same_timestamp and (
                quote.sequence is None
                or any(item.sequence is None for item in same_timestamp)
            ):
                self._quote_quality(
                    session,
                    quote,
                    "duplicate_timestamp_missing_sequence",
                    "error",
                    {
                        "existing_quote_keys": [item.quote_key for item in same_timestamp],
                        "incoming_sequence": quote.sequence,
                    },
                )
                return QuoteIngestResult(
                    status="rejected",
                    quality_events=["duplicate_timestamp_missing_sequence"],
                )

            now = utc_now()
            if quote.timestamp_utc > now + timedelta(seconds=60):
                self._quote_quality(
                    session,
                    quote,
                    "future_quote_timestamp",
                    "error",
                    {
                        "timestamp_utc": self._iso(quote.timestamp_utc),
                        "allowed_future_skew_seconds": 60,
                    },
                )
                return QuoteIngestResult(
                    status="rejected",
                    quality_events=["future_quote_timestamp"],
                )

            quality_events: list[str] = []
            age = (now - quote.timestamp_utc).total_seconds()
            if (
                self.max_quote_staleness_seconds is not None
                and age > self.max_quote_staleness_seconds
            ):
                quality_events.append("stale_quote")
                self._quote_quality(
                    session,
                    quote,
                    "stale_quote",
                    "warning",
                    {
                        "age_seconds": round(age, 3),
                        "max_staleness_seconds": self.max_quote_staleness_seconds,
                    },
                )

            latest = session.scalar(
                select(MarketQuote)
                .where(
                    MarketQuote.symbol == quote.symbol,
                    MarketQuote.source == quote.source,
                )
                .order_by(
                    MarketQuote.timestamp_utc.desc(),
                    MarketQuote.sequence.desc(),
                )
                .limit(1)
            )
            if latest is not None:
                latest_time = datetime.fromisoformat(latest.timestamp_utc)
                out_of_order = quote.timestamp_utc < latest_time
                if quote.timestamp_utc == latest_time:
                    out_of_order = (
                        quote.sequence is not None
                        and latest.sequence is not None
                        and quote.sequence < latest.sequence
                    )
                if out_of_order:
                    quality_events.append("out_of_order_quote")
                    self._quote_quality(
                        session,
                        quote,
                        "out_of_order_quote",
                        "warning",
                        {
                            "latest_timestamp_utc": latest.timestamp_utc,
                            "latest_sequence": latest.sequence,
                            "incoming_sequence": quote.sequence,
                        },
                    )

            row = MarketQuote(
                quote_key=quote_key,
                schema_version=quote.schema_version,
                symbol=quote.symbol,
                timestamp_utc=self._iso(quote.timestamp_utc),
                bid=str(quote.bid),
                ask=str(quote.ask),
                source=quote.source,
                sequence=quote.sequence,
                source_timestamp=quote.source_timestamp,
                source_timezone=quote.source_timezone,
                ingested_at=self._iso(now),
            )
            session.add(row)
            session.flush()
            return QuoteIngestResult(
                status="accepted",
                quote_key=quote_key,
                quality_events=quality_events,
            )

    @staticmethod
    def _completed_candle_event_key(candle: CandleEvent) -> str:
        identity = json.dumps(
            (
                candle.symbol,
                candle.timeframe,
                candle.source,
                candle.open_time_utc.isoformat(),
            ),
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def _enqueue_completed_candle(self, session, candle: CandleEvent) -> None:
        event_key = self._completed_candle_event_key(candle)
        if session.get(CompletedCandleOutboxRecord, event_key) is not None:
            return
        payload = json.dumps(
            candle.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        session.add(
            CompletedCandleOutboxRecord(
                event_key=event_key,
                payload_json=payload,
                status="pending",
                attempts=0,
                created_at_utc=self._iso(utc_now()),
                available_at_utc=self._iso(utc_now()),
                timeframe=candle.timeframe,
            )
        )

    def dispatch_completed_candles(
        self,
        handler: Callable[[CandleEvent], object],
        *,
        limit: int = 100,
        lease_seconds: int = 60,
        event_key: str | None = None,
        timeframes: tuple[str, ...] | None = None,
    ) -> int:
        """Deliver pending outbox events at least once and recover expired leases.

        The handler must be idempotent. A process crash after the handler's
        side effect but before acknowledgement can cause redelivery.
        """
        if not callable(handler):
            raise TypeError("handler must be callable")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be an integer between 1 and 1000")
        if (
            isinstance(lease_seconds, bool)
            or not isinstance(lease_seconds, int)
            or not 1 <= lease_seconds <= 3600
        ):
            raise ValueError("lease_seconds must be an integer between 1 and 3600")
        if event_key is not None and (
            not isinstance(event_key, str) or len(event_key) != 64
        ):
            raise ValueError("event_key must be a SHA-256 hex digest")
        if timeframes is not None and (
            not timeframes
            or any(
                not isinstance(item, str) or item not in Timeframe.__args__
                for item in timeframes
            )
        ):
            raise ValueError("timeframes must contain supported source intervals")

        delivered = 0
        for _ in range(limit):
            now = utc_now()
            now_iso = self._iso(now)
            lease_until = self._iso(now + timedelta(seconds=lease_seconds))
            lease_token = uuid4().hex
            with self.store.session() as session:
                statement = select(CompletedCandleOutboxRecord).where(
                    or_(
                        and_(
                            CompletedCandleOutboxRecord.status == "pending",
                            CompletedCandleOutboxRecord.available_at_utc <= now_iso,
                        ),
                        and_(
                            CompletedCandleOutboxRecord.status == "processing",
                            CompletedCandleOutboxRecord.lease_until_utc <= now_iso,
                        ),
                    )
                )
                if timeframes is not None:
                    statement = statement.where(
                        CompletedCandleOutboxRecord.timeframe.in_(timeframes)
                    )
                if event_key is not None:
                    statement = statement.where(
                        CompletedCandleOutboxRecord.event_key == event_key
                    )
                candidate = session.scalar(
                    statement.order_by(
                        CompletedCandleOutboxRecord.created_at_utc.asc(),
                        CompletedCandleOutboxRecord.event_key.asc(),
                    ).limit(1)
                )
                if candidate is None:
                    break
                claimed = session.execute(
                    update(CompletedCandleOutboxRecord)
                    .where(
                        CompletedCandleOutboxRecord.event_key == candidate.event_key,
                        or_(
                            and_(
                                CompletedCandleOutboxRecord.status == "pending",
                                CompletedCandleOutboxRecord.available_at_utc <= now_iso,
                            ),
                            and_(
                                CompletedCandleOutboxRecord.status == "processing",
                                CompletedCandleOutboxRecord.lease_until_utc <= now_iso,
                            ),
                        ),
                    )
                    .values(
                        status="processing",
                        attempts=CompletedCandleOutboxRecord.attempts + 1,
                        lease_token=lease_token,
                        lease_until_utc=lease_until,
                        last_error=None,
                    )
                )
                if claimed.rowcount != 1:
                    continue
                claimed_key = candidate.event_key
                payload_json = candidate.payload_json
                claimed_attempts = candidate.attempts + 1

            try:
                handler(CandleEvent.model_validate_json(payload_json))
            except Exception as exc:
                retry_delay = min(2 ** min(claimed_attempts, 8), 300)
                retry_at = self._iso(utc_now() + timedelta(seconds=retry_delay))
                with self.store.session() as session:
                    session.execute(
                        update(CompletedCandleOutboxRecord)
                        .where(
                            CompletedCandleOutboxRecord.event_key == claimed_key,
                            CompletedCandleOutboxRecord.lease_token == lease_token,
                        )
                        .values(
                            status="pending",
                            available_at_utc=retry_at,
                            lease_token=None,
                            lease_until_utc=None,
                            last_error=f"{type(exc).__name__}: {exc}"[:4000],
                        )
                    )
                raise

            with self.store.session() as session:
                acknowledged = session.execute(
                    update(CompletedCandleOutboxRecord)
                    .where(
                        CompletedCandleOutboxRecord.event_key == claimed_key,
                        CompletedCandleOutboxRecord.lease_token == lease_token,
                    )
                    .values(
                        status="delivered",
                        lease_token=None,
                        lease_until_utc=None,
                        delivered_at_utc=self._iso(utc_now()),
                        last_error=None,
                    )
                )
            if acknowledged.rowcount == 1:
                delivered += 1
        return delivered

    def completed_candle_outbox_status(self) -> dict:
        """Return bounded operational counters for the completed-candle outbox."""
        with self.store.session() as session:
            counts = session.execute(
                select(
                    CompletedCandleOutboxRecord.status,
                    func.count(CompletedCandleOutboxRecord.event_key),
                ).group_by(CompletedCandleOutboxRecord.status)
            ).all()
            oldest_pending = session.scalar(
                select(func.min(CompletedCandleOutboxRecord.created_at_utc)).where(
                    CompletedCandleOutboxRecord.status == "pending"
                )
            )
            failed_pending = session.scalar(
                select(func.count(CompletedCandleOutboxRecord.event_key)).where(
                    CompletedCandleOutboxRecord.status == "pending",
                    CompletedCandleOutboxRecord.last_error.is_not(None),
                )
            )
        status_counts = {status: count for status, count in counts}
        oldest_age = None
        if oldest_pending is not None:
            oldest_age = max(
                0.0,
                (utc_now() - datetime.fromisoformat(oldest_pending)).total_seconds(),
            )
        return {
            "pending": status_counts.get("pending", 0),
            "processing": status_counts.get("processing", 0),
            "delivered": status_counts.get("delivered", 0),
            "pending_with_errors": failed_pending or 0,
            "oldest_pending_created_at_utc": oldest_pending,
            "oldest_pending_age_seconds": oldest_age,
        }

    def ingest(self, candle: CandleEvent) -> CandleIngestResult:
        """Persist the candle and its outbox event before optional dispatch."""
        if not isinstance(candle, CandleEvent):
            raise TypeError("candle must be a CandleEvent")
        result = self._ingest(candle)
        if (
            candle.is_closed
            and result.status in {"accepted", "duplicate"}
            and self.completed_candle_handler is not None
        ):
            self.dispatch_completed_candles(
                self.completed_candle_handler,
                limit=1,
                event_key=self._completed_candle_event_key(candle),
            )
        return result

    def _ingest(self, candle: CandleEvent) -> CandleIngestResult:
        """Idempotently ingest a bar; never overwrite a conflicting existing bar."""
        with self.store.session() as session:
            existing = session.scalar(
                select(MarketCandle).where(
                    MarketCandle.symbol == candle.symbol,
                    MarketCandle.timeframe == candle.timeframe,
                    MarketCandle.source == candle.source,
                    MarketCandle.open_time_utc == self._iso(candle.open_time_utc),
                )
            )
            if existing is not None:
                try:
                    same_prices = all(
                        (
                            getattr(candle, key) == Decimal(getattr(existing, key))
                            if getattr(existing, key) is not None
                            else getattr(candle, key) is None
                        )
                        for key in ("open", "high", "low", "close", "volume")
                    )
                except InvalidOperation:
                    same_prices = False
                same = same_prices and existing.is_closed == candle.is_closed
                event_type = "duplicate_candle" if same else "duplicate_conflict"
                self._quality(
                    session, candle, event_type, "info" if same else "error",
                    {"existing_candle_id": existing.id},
                )
                if same and candle.is_closed:
                    self._enqueue_completed_candle(session, candle)
                return CandleIngestResult(
                    status="duplicate" if same else "conflict",
                    candle_id=existing.id,
                    quality_events=[event_type],
                )

            now = utc_now()
            if candle.close_time_utc > now + timedelta(seconds=60):
                self._quality(
                    session, candle, "future_timestamp", "error",
                    {"close_time_utc": self._iso(candle.close_time_utc),
                     "allowed_future_skew_seconds": 60},
                )
                return CandleIngestResult(
                    status="rejected", quality_events=["future_timestamp"]
                )

            quality_events: list[str] = []
            age = (now - candle.close_time_utc).total_seconds()
            if age > self.max_staleness_seconds:
                quality_events.append("stale_candle")
                self._quality(
                    session, candle, "stale_candle", "warning",
                    {"age_seconds": round(age, 3),
                     "max_staleness_seconds": self.max_staleness_seconds},
                )

            latest = session.scalar(
                select(MarketCandle)
                .where(
                    MarketCandle.symbol == candle.symbol,
                    MarketCandle.timeframe == candle.timeframe,
                    MarketCandle.source == candle.source,
                )
                .order_by(MarketCandle.open_time_utc.desc())
                .limit(1)
            )
            if latest is not None and candle.open_time_utc < datetime.fromisoformat(
                latest.open_time_utc
            ):
                quality_events.append("out_of_order_candle")
                self._quality(
                    session, candle, "out_of_order_candle", "warning",
                    {"latest_open_time_utc": latest.open_time_utc},
                )

            row = MarketCandle(
                schema_version=candle.schema_version,
                symbol=candle.symbol,
                timeframe=candle.timeframe,
                open_time_utc=self._iso(candle.open_time_utc),
                close_time_utc=self._iso(candle.close_time_utc),
                open=str(candle.open), high=str(candle.high), low=str(candle.low),
                close=str(candle.close),
                volume=str(candle.volume) if candle.volume is not None else None,
                is_closed=candle.is_closed,
                source=candle.source,
                sequence=candle.sequence,
                source_timestamp=candle.source_timestamp,
                source_timezone=candle.source_timezone,
                ingested_at=self._iso(now),
            )
            session.add(row)
            session.flush()
            if candle.is_closed:
                self._enqueue_completed_candle(session, candle)
            return CandleIngestResult(
                status="accepted", candle_id=row.id, quality_events=quality_events
            )

    def get_candles_range(
        self,
        symbol: str,
        timeframe: str,
        source: str,
        start_time_utc: datetime,
        end_time_utc: datetime,
        *,
        limit: int = 1000,
    ) -> list[dict]:
        """Return closed, source-specific candles in the half-open open-time range."""
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        if not isinstance(timeframe, str) or not timeframe.strip() or len(timeframe) > 8:
            raise ValueError("timeframe must be a non-empty identifier of at most 8 characters")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string")
        if not isinstance(start_time_utc, datetime) or not isinstance(end_time_utc, datetime):
            raise TypeError("candle range bounds must be datetimes")
        if (
            start_time_utc.tzinfo is None
            or start_time_utc.utcoffset() is None
            or end_time_utc.tzinfo is None
            or end_time_utc.utcoffset() is None
        ):
            raise ValueError("candle range bounds must be timezone-aware")
        start = start_time_utc.astimezone(UTC)
        end = end_time_utc.astimezone(UTC)
        if end <= start:
            raise ValueError("end_time_utc must follow start_time_utc")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10_000:
            raise ValueError("limit must be between 1 and 10000")
        with self.store.session() as session:
            rows = session.scalars(
                select(MarketCandle)
                .where(
                    MarketCandle.symbol == symbol.strip().upper(),
                    MarketCandle.timeframe == timeframe.strip(),
                    MarketCandle.source == source.strip(),
                    MarketCandle.is_closed.is_(True),
                    MarketCandle.open_time_utc >= self._iso(start),
                    MarketCandle.open_time_utc < self._iso(end),
                )
                .order_by(MarketCandle.open_time_utc.asc())
                .limit(limit + 1)
            ).all()
        if len(rows) > limit:
            raise ValueError("candle range exceeds the configured result limit")
        return [
            {
                "schema_version": row.schema_version,
                "symbol": row.symbol,
                "timeframe": row.timeframe,
                "open_time_utc": row.open_time_utc,
                "close_time_utc": row.close_time_utc,
                "open": row.open,
                "high": row.high,
                "low": row.low,
                "close": row.close,
                "volume": row.volume,
                "is_closed": row.is_closed,
                "source": row.source,
                "sequence": row.sequence,
                "source_timestamp": row.source_timestamp,
                "source_timezone": row.source_timezone,
                "ingested_at": row.ingested_at,
            }
            for row in rows
        ]

    def get_candles(
        self, symbol: str, timeframe: str, limit: int = 500
    ) -> list[dict]:
        if not 1 <= limit <= 5000:
            raise ValueError("limit must be between 1 and 5000")
        with self.store.session() as session:
            rows = session.scalars(
                select(MarketCandle)
                .where(
                    MarketCandle.symbol == symbol.strip().upper(),
                    MarketCandle.timeframe == timeframe,
                )
                .order_by(MarketCandle.open_time_utc.desc())
                .limit(limit)
            ).all()
            return [
                {
                    "schema_version": row.schema_version, "symbol": row.symbol,
                    "timeframe": row.timeframe, "open_time_utc": row.open_time_utc,
                    "close_time_utc": row.close_time_utc, "open": row.open,
                    "high": row.high, "low": row.low, "close": row.close,
                    "volume": row.volume, "is_closed": row.is_closed,
                    "source": row.source, "sequence": row.sequence,
                    "source_timestamp": row.source_timestamp,
                    "source_timezone": row.source_timezone, "ingested_at": row.ingested_at,
                }
                for row in reversed(rows)
            ]

    def get_quotes(
        self,
        symbol: str,
        source: str,
        start_time_utc: datetime,
        end_time_utc: datetime,
        limit: int = 100000,
    ) -> list[dict]:
        """Return one source's ordered quotes from the half-open interval [start, end)."""
        if not isinstance(symbol, str):
            raise TypeError("symbol must be a string")
        normalized_symbol = symbol.strip().upper()
        if not normalized_symbol:
            raise ValueError("symbol must not be empty")
        if not isinstance(source, str):
            raise TypeError("source must be a string")
        normalized_source = source.strip()
        if not normalized_source:
            raise ValueError("source must not be empty")
        if not isinstance(start_time_utc, datetime) or not isinstance(end_time_utc, datetime):
            raise TypeError("quote range bounds must be datetimes")
        start = start_time_utc
        end = end_time_utc
        if start.tzinfo is None or start.utcoffset() is None:
            raise ValueError("start_time_utc must be timezone-aware")
        if end.tzinfo is None or end.utcoffset() is None:
            raise ValueError("end_time_utc must be timezone-aware")
        start_iso = self._iso(start)
        end_iso = self._iso(end)
        if end <= start:
            raise ValueError("end_time_utc must follow start_time_utc")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500000:
            raise ValueError("limit must be an integer between 1 and 500000")
        with self.store.session() as session:
            rows = session.scalars(
                select(MarketQuote)
                .where(
                    MarketQuote.symbol == normalized_symbol,
                    MarketQuote.source == normalized_source,
                    MarketQuote.timestamp_utc >= start_iso,
                    MarketQuote.timestamp_utc < end_iso,
                )
                .order_by(
                    MarketQuote.timestamp_utc.asc(),
                    MarketQuote.sequence.asc(),
                    MarketQuote.quote_key.asc(),
                )
                .limit(limit + 1)
            ).all()
            if len(rows) > limit:
                raise ValueError(
                    "quote range exceeds the requested limit; increase the limit "
                    "or split the range before aggregation"
                )
            return [
                {
                    "quote_key": row.quote_key,
                    "schema_version": row.schema_version,
                    "symbol": row.symbol,
                    "timestamp_utc": row.timestamp_utc,
                    "bid": row.bid,
                    "ask": row.ask,
                    "source": row.source,
                    "sequence": row.sequence,
                    "source_timestamp": row.source_timestamp,
                    "source_timezone": row.source_timezone,
                    "ingested_at": row.ingested_at,
                }
                for row in rows
            ]

    def get_quotes_page(
        self,
        symbol: str,
        source: str,
        start_time_utc: datetime,
        end_time_utc: datetime,
        *,
        page_size: int = 100000,
        cursor: str | None = None,
    ) -> dict:
        """Return a deterministic quote page and an opaque keyset cursor.

        The cursor is the last quote's immutable primary key. Keyset pagination
        remains stable when late-arriving quotes are inserted before the cursor;
        callers must still treat a multi-page read as a best-effort snapshot
        unless ingestion is paused or an explicit ingestion watermark is used.
        """
        if not isinstance(symbol, str) or not symbol.strip():
            raise ValueError("symbol must be a non-empty string")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source must be a non-empty string")
        if not isinstance(start_time_utc, datetime) or not isinstance(end_time_utc, datetime):
            raise TypeError("quote range bounds must be datetimes")
        if (
            start_time_utc.tzinfo is None
            or start_time_utc.utcoffset() is None
            or end_time_utc.tzinfo is None
            or end_time_utc.utcoffset() is None
        ):
            raise ValueError("quote range bounds must be timezone-aware")
        start = start_time_utc.astimezone(UTC)
        end = end_time_utc.astimezone(UTC)
        if end <= start:
            raise ValueError("end_time_utc must follow start_time_utc")
        if (
            isinstance(page_size, bool)
            or not isinstance(page_size, int)
            or not 1 <= page_size <= 500000
        ):
            raise ValueError("page_size must be an integer between 1 and 500000")

        normalized_symbol = symbol.strip().upper()
        normalized_source = source.strip()
        start_iso = self._iso(start)
        end_iso = self._iso(end)
        sequence_order = func.coalesce(MarketQuote.sequence, -1)

        with self.store.session() as session:
            statement = select(MarketQuote).where(
                MarketQuote.symbol == normalized_symbol,
                MarketQuote.source == normalized_source,
                MarketQuote.timestamp_utc >= start_iso,
                MarketQuote.timestamp_utc < end_iso,
            )
            if cursor is not None:
                if not isinstance(cursor, str) or not cursor.strip():
                    raise ValueError("cursor must be a non-empty quote key")
                cursor_row = session.get(MarketQuote, cursor)
                if (
                    cursor_row is None
                    or cursor_row.symbol != normalized_symbol
                    or cursor_row.source != normalized_source
                    or not start_iso <= cursor_row.timestamp_utc < end_iso
                ):
                    raise ValueError("cursor does not belong to this quote query")
                cursor_sequence = (
                    cursor_row.sequence if cursor_row.sequence is not None else -1
                )
                statement = statement.where(
                    or_(
                        MarketQuote.timestamp_utc > cursor_row.timestamp_utc,
                        and_(
                            MarketQuote.timestamp_utc == cursor_row.timestamp_utc,
                            sequence_order > cursor_sequence,
                        ),
                        and_(
                            MarketQuote.timestamp_utc == cursor_row.timestamp_utc,
                            sequence_order == cursor_sequence,
                            MarketQuote.quote_key > cursor_row.quote_key,
                        ),
                    )
                )

            rows = session.scalars(
                statement.order_by(
                    MarketQuote.timestamp_utc.asc(),
                    sequence_order.asc(),
                    MarketQuote.quote_key.asc(),
                ).limit(page_size + 1)
            ).all()
            has_more = len(rows) > page_size
            page_rows = rows[:page_size]
            quotes = [
                {
                    "quote_key": row.quote_key,
                    "schema_version": row.schema_version,
                    "symbol": row.symbol,
                    "timestamp_utc": row.timestamp_utc,
                    "bid": row.bid,
                    "ask": row.ask,
                    "source": row.source,
                    "sequence": row.sequence,
                    "source_timestamp": row.source_timestamp,
                    "source_timezone": row.source_timezone,
                    "ingested_at": row.ingested_at,
                }
                for row in page_rows
            ]
            return {
                "quotes": quotes,
                "next_cursor": page_rows[-1].quote_key if has_more and page_rows else None,
                "has_more": has_more,
            }

    def iter_quotes(
        self,
        symbol: str,
        source: str,
        start_time_utc: datetime,
        end_time_utc: datetime,
        *,
        page_size: int = 100000,
    ):
        """Stream a quote range across bounded keyset pages."""
        cursor = None
        while True:
            page = self.get_quotes_page(
                symbol,
                source,
                start_time_utc,
                end_time_utc,
                page_size=page_size,
                cursor=cursor,
            )
            yield from page["quotes"]
            cursor = page["next_cursor"]
            if cursor is None:
                return

    def quote_health(
        self,
        symbol: str | None = None,
        source: str | None = None,
    ) -> dict:
        statement = select(MarketQuote)
        normalized_symbol = None
        normalized_source = None
        if symbol is not None:
            if not isinstance(symbol, str):
                raise TypeError("symbol must be a string")
            normalized_symbol = symbol.strip().upper()
            if not normalized_symbol:
                raise ValueError("symbol must not be empty")
            statement = statement.where(MarketQuote.symbol == normalized_symbol)
        if source is not None:
            if not isinstance(source, str):
                raise TypeError("source must be a string")
            normalized_source = source.strip()
            if not normalized_source:
                raise ValueError("source must not be empty")
            statement = statement.where(MarketQuote.source == normalized_source)
        with self.store.session() as session:
            latest = session.scalar(
                statement.order_by(
                    MarketQuote.timestamp_utc.desc(),
                    MarketQuote.sequence.desc(),
                    MarketQuote.quote_key.desc(),
                ).limit(1)
            )
            if latest is None:
                return {
                    "status": "unavailable",
                    "symbol": normalized_symbol,
                    "source": normalized_source,
                    "latest_quote_at_utc": None,
                    "age_seconds": None,
                    "trading_input_eligible": False,
                    "reason": "No bid/ask quotes have been ingested.",
                }
            age = max(
                0.0,
                (
                    utc_now() - datetime.fromisoformat(latest.timestamp_utc)
                ).total_seconds(),
            )
            if self.max_quote_staleness_seconds is None:
                return {
                    "status": "unconfigured",
                    "symbol": latest.symbol,
                    "source": latest.source,
                    "latest_quote_at_utc": latest.timestamp_utc,
                    "age_seconds": round(age, 3),
                    "max_staleness_seconds": None,
                    "trading_input_eligible": False,
                    "reason": "Quote freshness threshold is not configured.",
                }
            stale = age > self.max_quote_staleness_seconds
            return {
                "status": "degraded" if stale else "ok",
                "symbol": latest.symbol,
                "source": latest.source,
                "latest_quote_at_utc": latest.timestamp_utc,
                "age_seconds": round(age, 3),
                "max_staleness_seconds": self.max_quote_staleness_seconds,
                "trading_input_eligible": not stale,
                "reason": (
                    "Latest quote is stale."
                    if stale
                    else "Latest quote is within the configured freshness threshold."
                ),
            }

    def get_quality_events(self, limit: int = 100) -> list[dict]:
        if not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        with self.store.session() as session:
            rows = session.scalars(
                select(MarketDataQualityEvent)
                .order_by(MarketDataQualityEvent.id.desc())
                .limit(limit)
            ).all()
            return [
                {
                    "id": row.id, "event_at": row.event_at, "symbol": row.symbol,
                    "timeframe": row.timeframe, "source": row.source,
                    "event_type": row.event_type, "severity": row.severity,
                    "details": json.loads(row.details_json),
                }
                for row in reversed(rows)
            ]

    def health(self) -> dict:
        with self.store.session() as session:
            latest = session.scalar(
                select(MarketCandle).order_by(MarketCandle.ingested_at.desc()).limit(1)
            )
            error_cutoff = self._iso(utc_now() - timedelta(minutes=5))
            recent_errors = session.scalar(
                select(MarketDataQualityEvent)
                .where(
                    MarketDataQualityEvent.severity == "error",
                    MarketDataQualityEvent.event_at >= error_cutoff,
                )
                .order_by(MarketDataQualityEvent.id.desc())
                .limit(1)
            )
            if latest is None:
                return {
                    "status": "unavailable", "latest_candle_at_utc": None,
                    "age_seconds": None, "max_staleness_seconds": self.max_staleness_seconds,
                    "trading_input_eligible": False,
                    "reason": "No market candles have been ingested.",
                }
            age = max(0.0, (utc_now() - datetime.fromisoformat(latest.close_time_utc)).total_seconds())
            stale = age > self.max_staleness_seconds
            forming = not latest.is_closed
            degraded = stale or forming or recent_errors is not None
            return {
                "status": "degraded" if degraded else "ok",
                "latest_candle_at_utc": latest.close_time_utc,
                "age_seconds": round(age, 3),
                "max_staleness_seconds": self.max_staleness_seconds,
                "trading_input_eligible": not stale and not forming and not recent_errors,
                "reason": (
                    "Latest candle is stale." if stale else
                    "Latest candle is still forming." if forming else
                    "A market-data quality error has been recorded." if recent_errors else
                    "Latest candle is closed and within the freshness threshold."
                ),
            }
