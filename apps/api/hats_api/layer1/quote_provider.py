"""Provider adapter boundary for canonical live and historical quote events."""
from __future__ import annotations

import hashlib
from datetime import datetime
from decimal import Decimal, DecimalException
from collections.abc import Mapping, Sequence
from typing import Literal, Protocol, runtime_checkable

from hats_api.layer1.hourly_aggregation import (
    CanonicalQuoteEnvelope,
    HourlyQuoteAggregate,
    HourlyQuoteAggregator,
)
from hats_api.market_data import QuoteTickEvent

from hats_api.layer1.hourly_aggregation import CanonicalQuoteEnvelope


@runtime_checkable
class QuoteProviderAdapter(Protocol):
    """Translate provider payloads without computing features or repairing quotes."""

    @property
    def source_id(self) -> str:
        """Stable provider/source identifier."""

    def normalize(
        self,
        payload: Mapping[str, object],
        *,
        received_at_utc: datetime,
        stream_epoch: str,
    ) -> CanonicalQuoteEnvelope:
        """Return a validated canonical event or raise a provider validation error."""



def canonical_envelopes_from_records(
    records: Sequence[Mapping[str, object]],
    *,
    stream_epoch: str,
    availability_mode: Literal["event_time", "ingestion_time"] = "event_time",
) -> tuple[CanonicalQuoteEnvelope, ...]:
    """Convert persisted quotes without changing order. Historical imports default to event-time availability because the database ingestion timestamp may be the later backfill time, not original feed receipt time. Use ingestion_time only when that timestamp is genuine source receipt metadata."""
    if availability_mode not in {"event_time", "ingestion_time"}:
        raise ValueError("availability_mode must be event_time or ingestion_time")
    envelopes: list[CanonicalQuoteEnvelope] = []
    for record in records:
        try:
            timestamp = datetime.fromisoformat(str(record["timestamp_utc"]))
            received = timestamp if availability_mode == "event_time" else datetime.fromisoformat(str(record["ingested_at"]))
            quote = QuoteTickEvent(
                symbol=str(record["symbol"]),
                timestamp_utc=timestamp,
                bid=Decimal(str(record["bid"])),
                ask=Decimal(str(record["ask"])),
                source=str(record["source"]),
                sequence=record.get("sequence"),
                source_timestamp=str(record["source_timestamp"]) if record.get("source_timestamp") is not None else None,
                source_timezone=str(record["source_timezone"]) if record.get("source_timezone") is not None else None,
            )
            identity = "|".join((
                quote.symbol, quote.source, quote.timestamp_utc.isoformat(),
                str(quote.sequence), str(quote.bid), str(quote.ask), stream_epoch,
            ))
            event_id = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            envelopes.append(CanonicalQuoteEnvelope(
                quote=quote,
                received_at_utc=received,
                stream_epoch=stream_epoch,
                event_id=event_id,
            ))
        except (KeyError, TypeError, ValueError, DecimalException) as exc:
            raise ValueError("invalid persisted canonical quote record") from exc
    return tuple(envelopes)


def replay_completed_hour(
    events: Sequence[CanonicalQuoteEnvelope],
    *,
    symbol: str,
    source: str,
    stream_epoch: str,
    close_time_utc: datetime,
    feed_coverage_ratio: Decimal,
    alignment_offset_seconds: int = 0,
    maximum_events_per_hour: int = 250_000,
    minimum_events_per_hour: int = 2,
    minimum_feed_coverage: Decimal = Decimal("0.98"),
) -> HourlyQuoteAggregate:
    """Replay historical or live envelopes through the same hourly aggregator."""
    aggregator = HourlyQuoteAggregator(
        symbol=symbol,
        source=source,
        stream_epoch=stream_epoch,
        alignment_offset_seconds=alignment_offset_seconds,
        maximum_events_per_hour=maximum_events_per_hour,
        minimum_events_per_hour=minimum_events_per_hour,
        minimum_feed_coverage=minimum_feed_coverage,
    )
    for event in events:
        aggregator.add(event)
    return aggregator.finalize(
        close_time_utc=close_time_utc,
        feed_coverage_ratio=feed_coverage_ratio,
    )
