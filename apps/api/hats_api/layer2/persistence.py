"""Append-only, idempotent persistence for Layer 2 phase assessments."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import Index, Integer, String, Text, UniqueConstraint, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.layer2.contracts import Layer2PhasePrediction
from hats_api.storage import Base, ConfigStore, utc_now


class Layer2PersistenceError(RuntimeError):
    """Base class for Layer 2 persistence failures."""


class Layer2PersistenceConflict(Layer2PersistenceError):
    """One immutable assessment identity was reused with different content."""


@dataclass(frozen=True, slots=True)
class Layer2PersistenceResult:
    status: str
    payload_sha256: str
    record_id: int


class Layer2PhaseAssessmentRecord(Base):
    __tablename__ = "layer2_phase_assessments"
    __table_args__ = (
        UniqueConstraint(
            "symbol",
            "source",
            "timeframe",
            "reference_time_utc",
            "model_id",
            "model_version",
            "model_artifact_sha256",
            name="uq_layer2_phase_assessment_identity",
        ),
        Index(
            "ix_layer2_phase_assessments_lookup",
            "symbol",
            "source",
            "timeframe",
            "reference_time_utc",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    timeframe: Mapped[str] = mapped_column(String(8), nullable=False)
    reference_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    available_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    model_id: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    model_artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    feature_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    publication_status: Mapped[str] = mapped_column(String(20), nullable=False)
    published_phase: Mapped[str | None] = mapped_column(String(40), nullable=True)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _payload(prediction: Layer2PhasePrediction) -> tuple[str, str]:
    serialized = json.dumps(
        prediction.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return serialized, digest


class Layer2PhaseStore:
    """Persist immutable phase results; never overwrite a published assessment."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    @staticmethod
    def _identity(prediction: Layer2PhasePrediction) -> tuple:
        return (
            Layer2PhaseAssessmentRecord.symbol == prediction.symbol,
            Layer2PhaseAssessmentRecord.source == prediction.source,
            Layer2PhaseAssessmentRecord.timeframe == prediction.timeframe,
            Layer2PhaseAssessmentRecord.reference_time_utc
            == prediction.reference_time_utc.isoformat(),
            Layer2PhaseAssessmentRecord.model_id == prediction.model_id,
            Layer2PhaseAssessmentRecord.model_version == prediction.model_version,
            Layer2PhaseAssessmentRecord.model_artifact_sha256
            == prediction.model_artifact_sha256,
        )

    def persist(self, prediction: Layer2PhasePrediction) -> Layer2PersistenceResult:
        if not isinstance(prediction, Layer2PhasePrediction):
            raise TypeError("prediction must be Layer2PhasePrediction")
        payload_json, digest = _payload(prediction)
        try:
            with self.store.session() as session:
                existing = session.scalar(
                    select(Layer2PhaseAssessmentRecord).where(
                        *self._identity(prediction)
                    )
                )
                if existing is not None:
                    if existing.payload_sha256 != digest:
                        raise Layer2PersistenceConflict(
                            "phase assessment identity already exists with a different payload"
                        )
                    return Layer2PersistenceResult("existing", digest, existing.id)
                record = Layer2PhaseAssessmentRecord(
                    symbol=prediction.symbol,
                    source=prediction.source,
                    timeframe=prediction.timeframe,
                    reference_time_utc=prediction.reference_time_utc.isoformat(),
                    available_at_utc=prediction.available_at_utc.isoformat(),
                    model_id=prediction.model_id,
                    model_version=prediction.model_version,
                    model_artifact_sha256=prediction.model_artifact_sha256,
                    feature_digest=prediction.feature_digest,
                    publication_status=prediction.publication_status.value,
                    published_phase=(
                        prediction.published_phase.value
                        if prediction.published_phase is not None
                        else None
                    ),
                    payload_json=payload_json,
                    payload_sha256=digest,
                    persisted_at_utc=utc_now().isoformat(),
                )
                session.add(record)
                session.flush()
                return Layer2PersistenceResult("stored", digest, record.id)
        except IntegrityError:
            # A concurrent worker may have inserted the same immutable key.
            with self.store.session() as session:
                existing = session.scalar(
                    select(Layer2PhaseAssessmentRecord).where(
                        *self._identity(prediction)
                    )
                )
                if existing is None:
                    raise
                if existing.payload_sha256 != digest:
                    raise Layer2PersistenceConflict(
                        "concurrent phase assessment used the same identity with different content"
                    )
                return Layer2PersistenceResult("existing", digest, existing.id)

    def get_latest(self, symbol: str, source: str) -> Layer2PhasePrediction | None:
        normalized_symbol = symbol.strip().upper()
        normalized_source = source.strip()
        with self.store.session() as session:
            record = session.scalar(
                select(Layer2PhaseAssessmentRecord)
                .where(
                    Layer2PhaseAssessmentRecord.symbol == normalized_symbol,
                    Layer2PhaseAssessmentRecord.source == normalized_source,
                    Layer2PhaseAssessmentRecord.timeframe == "1h",
                )
                .order_by(
                    Layer2PhaseAssessmentRecord.reference_time_utc.desc(),
                    Layer2PhaseAssessmentRecord.id.desc(),
                )
                .limit(1)
            )
            return (
                Layer2PhasePrediction.model_validate(json.loads(record.payload_json))
                if record is not None
                else None
            )

    def get_history(
        self,
        symbol: str,
        source: str,
        *,
        limit: int = 100,
    ) -> list[Layer2PhasePrediction]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10_000:
            raise ValueError("limit must be an integer between 1 and 10000")
        normalized_symbol = symbol.strip().upper()
        normalized_source = source.strip()
        with self.store.session() as session:
            records = session.scalars(
                select(Layer2PhaseAssessmentRecord)
                .where(
                    Layer2PhaseAssessmentRecord.symbol == normalized_symbol,
                    Layer2PhaseAssessmentRecord.source == normalized_source,
                    Layer2PhaseAssessmentRecord.timeframe == "1h",
                )
                .order_by(
                    Layer2PhaseAssessmentRecord.reference_time_utc.desc(),
                    Layer2PhaseAssessmentRecord.id.desc(),
                )
                .limit(limit)
            ).all()
            return [
                Layer2PhasePrediction.model_validate(json.loads(item.payload_json))
                for item in reversed(records)
            ]
