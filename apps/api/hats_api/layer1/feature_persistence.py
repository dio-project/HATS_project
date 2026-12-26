"""Append-only persistence for deterministic Layer 1 feature batches."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import Index, String, Text, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.layer1.contracts import FeatureValue, Layer1Timeframe
from hats_api.layer1.feature_pipeline import Layer1FeatureBatch
from hats_api.storage import Base, ConfigStore, utc_now


class Layer1FeaturePersistenceConflict(RuntimeError):
    """A deterministic feature-batch identity already has a different payload."""


class Layer1FeatureBatchRecord(Base):
    __tablename__ = "layer1_feature_batches"
    __table_args__ = (
        Index(
            "ix_layer1_feature_batches_source_reference",
            "symbol",
            "timeframe",
            "source",
            "reference_time_utc",
        ),
    )

    batch_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(20), nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    reference_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    available_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    evaluated_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


@dataclass(frozen=True, slots=True)
class Layer1FeaturePersistenceResult:
    batch_id: str
    status: str


def _payload(batch: Layer1FeatureBatch) -> tuple[str, str, str]:
    serialized = json.dumps(
        {
            "symbol": batch.symbol,
            "timeframe": batch.timeframe.value,
            "source": batch.source,
            "evaluated_at_utc": batch.evaluated_at_utc.isoformat(),
            "reference_time_utc": (
                batch.reference_time_utc.isoformat()
                if batch.reference_time_utc is not None
                else None
            ),
            "available_at_utc": (
                batch.available_at_utc.isoformat()
                if batch.available_at_utc is not None
                else None
            ),
            "feature_values": [
                value.model_dump(mode="json") for value in batch.feature_values
            ],
            "feature_config_digest": batch.feature_config_digest,
            "swing_count": batch.swing_count,
            "input_bar_count": batch.input_bar_count,
            "input_spread_count": batch.input_spread_count,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return serialized, digest, digest


def _restore(payload_json: str, *, source: str) -> Layer1FeatureBatch:
    payload = json.loads(payload_json)
    payload_source = payload.get("source", source)
    if payload_source != source:
        raise Layer1FeaturePersistenceConflict(
            "Feature batch payload source does not match its indexed source"
        )
    return Layer1FeatureBatch(
        symbol=payload["symbol"],
        timeframe=Layer1Timeframe(payload["timeframe"]),
        source=payload_source,
        evaluated_at_utc=datetime.fromisoformat(payload["evaluated_at_utc"]),
        reference_time_utc=(
            datetime.fromisoformat(payload["reference_time_utc"])
            if payload["reference_time_utc"] is not None
            else None
        ),
        available_at_utc=(
            datetime.fromisoformat(payload["available_at_utc"])
            if payload["available_at_utc"] is not None
            else None
        ),
        feature_values=tuple(
            FeatureValue.model_validate(item) for item in payload["feature_values"]
        ),
        feature_config_digest=payload.get("feature_config_digest", "0" * 64),
        swing_count=payload["swing_count"],
        input_bar_count=payload["input_bar_count"],
        input_spread_count=payload["input_spread_count"],
    )


class Layer1FeatureBatchStore:
    """Immutable feature-batch store; identical retries are idempotent."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        self.store = store
        Base.metadata.create_all(store.engine)

    def persist(self, batch: Layer1FeatureBatch) -> Layer1FeaturePersistenceResult:
        if not isinstance(batch, Layer1FeatureBatch):
            raise TypeError("batch must be a Layer1FeatureBatch")
        if batch.reference_time_utc is None or batch.available_at_utc is None:
            raise ValueError("unavailable empty feature batches are not persisted")
        payload_json, digest, batch_id = _payload(batch)
        try:
            with self.store.session() as session:
                existing = session.get(Layer1FeatureBatchRecord, batch_id)
                if existing is not None:
                    if existing.payload_digest != digest:
                        raise Layer1FeaturePersistenceConflict(
                            f"Feature batch {batch_id} has a different payload"
                        )
                    return Layer1FeaturePersistenceResult(batch_id, "existing")
                session.add(
                    Layer1FeatureBatchRecord(
                        batch_id=batch_id,
                        symbol=batch.symbol,
                        timeframe=batch.timeframe.value,
                        source=batch.source,
                        reference_time_utc=batch.reference_time_utc.isoformat(),
                        available_at_utc=batch.available_at_utc.isoformat(),
                        evaluated_at_utc=batch.evaluated_at_utc.isoformat(),
                        payload_json=payload_json,
                        payload_digest=digest,
                        persisted_at_utc=utc_now().astimezone(UTC).isoformat(),
                    )
                )
            return Layer1FeaturePersistenceResult(batch_id, "stored")
        except IntegrityError as exc:
            raise Layer1FeaturePersistenceConflict(
                f"Concurrent feature batch insert conflict for {batch_id}"
            ) from exc

    def get(self, batch_id: str) -> Layer1FeatureBatch | None:
        if not isinstance(batch_id, str) or len(batch_id) != 64:
            raise ValueError("batch_id must be a SHA-256 hex digest")
        with self.store.session() as session:
            record = session.get(Layer1FeatureBatchRecord, batch_id)
        return (
            _restore(record.payload_json, source=record.source)
            if record is not None
            else None
        )

    def get_history(
        self,
        *,
        symbol: str,
        timeframe: Layer1Timeframe,
        source: str,
        limit: int = 1000,
    ) -> list[Layer1FeatureBatch]:
        if not isinstance(symbol, str):
            raise TypeError("symbol must be a string")
        normalized_symbol = symbol.strip().upper()
        if not normalized_symbol:
            raise ValueError("symbol must not be empty")
        if not isinstance(timeframe, Layer1Timeframe):
            raise TypeError("timeframe must be a Layer1Timeframe")
        if not isinstance(source, str):
            raise TypeError("source must be a string")
        normalized_source = source.strip()
        if not normalized_source or len(normalized_source) > 100:
            raise ValueError("source must be a non-empty identifier of at most 100 characters")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")
        with self.store.session() as session:
            records = session.scalars(
                select(Layer1FeatureBatchRecord)
                .where(
                    Layer1FeatureBatchRecord.symbol == normalized_symbol,
                    Layer1FeatureBatchRecord.timeframe == timeframe.value,
                    Layer1FeatureBatchRecord.source == normalized_source,
                )
                .order_by(
                    Layer1FeatureBatchRecord.reference_time_utc.desc(),
                    Layer1FeatureBatchRecord.available_at_utc.desc(),
                    Layer1FeatureBatchRecord.batch_id.desc(),
                )
                .limit(limit)
            ).all()
        return [
            _restore(record.payload_json, source=record.source)
            for record in reversed(records)
        ]
