"""Append-only persistence for deterministic Layer 3 feature vectors."""
from __future__ import annotations

import hashlib
import json
import re

from sqlalchemy import ForeignKey, Index, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.layer1.persistence import Layer1AssessmentRecord
from hats_api.layer2.contracts import Layer2PhaseDecision
from hats_api.layer2.persistence import Layer2PhaseDecisionRecord
from hats_api.layer3.contracts import Layer3FeatureVector
from hats_api.storage import Base, ConfigStore, utc_now


class Layer3FeaturePersistenceError(RuntimeError):
    """Base class for Layer 3 feature persistence errors."""


class Layer3FeaturePersistenceConflict(Layer3FeaturePersistenceError):
    """A feature vector ID is reused with a different immutable payload."""


class Layer3FeatureSourceNotFound(Layer3FeaturePersistenceError):
    """A feature vector references missing or incompatible Layer 1/2 data."""


class Layer3FeatureVectorRecord(Base):
    __tablename__ = "layer3_feature_vectors"
    __table_args__ = (
        Index(
            "ix_layer3_feature_vectors_symbol_reference",
            "symbol",
            "reference_time_utc",
        ),
        Index(
            "ix_layer3_feature_vectors_layer2",
            "layer2_decision_id",
        ),
    )

    vector_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_assessment_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("layer1_assessments.assessment_id"),
        nullable=False,
    )
    layer2_decision_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("layer2_phase_decisions.decision_id"),
        nullable=False,
    )
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(40), nullable=False)
    layer1_feature_set_version: Mapped[str] = mapped_column(String(40), nullable=False)
    reference_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    available_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    quote_source: Mapped[str] = mapped_column(String(100), nullable=False)
    quote_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _canonical_payload(features: Layer3FeatureVector) -> tuple[str, str]:
    payload = json.dumps(
        features.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return payload, hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Layer3FeatureVectorStore:
    """Persist causal feature vectors before their associated model decisions."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    def persist(self, features: Layer3FeatureVector) -> str:
        if not isinstance(features, Layer3FeatureVector):
            raise TypeError("features must be a Layer3FeatureVector")
        payload_json, digest = _canonical_payload(features)
        with self.store.session() as session:
            assessment = session.get(
                Layer1AssessmentRecord,
                features.source_assessment_id,
            )
            phase_record = session.get(
                Layer2PhaseDecisionRecord,
                features.layer2_decision_id,
            )
            if assessment is None or phase_record is None:
                raise Layer3FeatureSourceNotFound(
                    "Layer 3 features require persisted Layer 1 assessment and Layer 2 decision"
                )
            phase_decision = Layer2PhaseDecision.model_validate_json(
                phase_record.payload_json
            )
            if (
                assessment.symbol != features.symbol
                or assessment.reference_time_utc != features.reference_time_utc.isoformat()
                or assessment.feature_set_version != features.layer1_feature_set_version
                or phase_record.symbol != features.symbol
                or phase_record.source_assessment_id != features.source_assessment_id
                or phase_record.reference_time_utc != features.reference_time_utc.isoformat()
                or phase_record.status != "published"
                or phase_record.available_at_utc > features.available_at_utc.isoformat()
                or phase_decision.published_phase is None
                or phase_decision.available_at_utc > features.quote_time_utc
            ):
                raise Layer3FeatureSourceNotFound(
                    "Layer 3 feature provenance does not match published Layer 1/2 sources"
                )
            existing = session.get(Layer3FeatureVectorRecord, features.vector_id)
            if existing is not None:
                if existing.payload_digest != digest:
                    raise Layer3FeaturePersistenceConflict(
                        f"Feature vector ID {features.vector_id} has a different payload"
                    )
                return "existing"
            session.add(
                Layer3FeatureVectorRecord(
                    vector_id=features.vector_id,
                    source_assessment_id=features.source_assessment_id,
                    layer2_decision_id=features.layer2_decision_id,
                    symbol=features.symbol,
                    schema_version=features.schema_version,
                    layer1_feature_set_version=features.layer1_feature_set_version,
                    reference_time_utc=features.reference_time_utc.isoformat(),
                    available_at_utc=features.available_at_utc.isoformat(),
                    quote_source=features.quote_source,
                    quote_time_utc=features.quote_time_utc.isoformat(),
                    payload_json=payload_json,
                    payload_digest=digest,
                    persisted_at_utc=utc_now().isoformat(),
                )
            )
            return "stored"

    def get(self, vector_id: str) -> Layer3FeatureVector | None:
        if not isinstance(vector_id, str) or not re.fullmatch(r"[0-9a-f]{64}", vector_id):
            raise ValueError("vector_id must be a SHA-256 hex digest")
        with self.store.session() as session:
            record = session.get(Layer3FeatureVectorRecord, vector_id)
            return (
                Layer3FeatureVector.model_validate_json(record.payload_json)
                if record is not None
                else None
            )

    def get_history(
        self,
        *,
        symbol: str,
        limit: int = 1000,
    ) -> list[Layer3FeatureVector]:
        normalized_symbol = symbol.strip().upper() if isinstance(symbol, str) else ""
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized_symbol):
            raise ValueError("symbol must be a normalized instrument identifier")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer between 1 and 10000")
        with self.store.session() as session:
            records = session.scalars(
                select(Layer3FeatureVectorRecord)
                .where(Layer3FeatureVectorRecord.symbol == normalized_symbol)
                .order_by(
                    Layer3FeatureVectorRecord.reference_time_utc.desc(),
                    Layer3FeatureVectorRecord.vector_id.desc(),
                )
                .limit(limit)
            ).all()
        return [
            Layer3FeatureVector.model_validate_json(record.payload_json)
            for record in reversed(records)
        ]
