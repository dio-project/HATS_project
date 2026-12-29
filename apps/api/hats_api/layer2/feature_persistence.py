"""Append-only persistence for causal Layer 2 feature vectors."""
from __future__ import annotations

import hashlib
import json

from sqlalchemy import ForeignKey, Index, String, Text, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.layer1.persistence import Layer1AssessmentRecord
from hats_api.layer2.contracts import Layer2FeatureVector
from hats_api.storage import Base, ConfigStore, utc_now


class Layer2FeaturePersistenceError(RuntimeError):
    """Base class for Layer 2 feature persistence failures."""


class Layer2FeatureSourceNotFound(Layer2FeaturePersistenceError):
    """The source Layer 1 assessment is not persisted."""


class Layer2FeaturePersistenceConflict(Layer2FeaturePersistenceError):
    """An immutable feature-vector identity conflicts with a stored payload."""


class Layer2FeatureVectorRecord(Base):
    __tablename__ = "layer2_feature_vectors"
    __table_args__ = (
        Index(
            "ix_layer2_feature_vectors_symbol_reference",
            "symbol",
            "reference_time_utc",
        ),
        Index(
            "ix_layer2_feature_vectors_source_assessment",
            "source_assessment_id",
        ),
    )

    vector_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_assessment_id: Mapped[str] = mapped_column(
        ForeignKey("layer1_assessments.assessment_id", ondelete="RESTRICT"),
        nullable=False,
    )
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(40), nullable=False)
    layer1_feature_set_version: Mapped[str] = mapped_column(String(40), nullable=False)
    reference_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    available_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _canonical_payload(vector: Layer2FeatureVector) -> tuple[str, str]:
    serialized = json.dumps(
        vector.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return serialized, hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class Layer2FeatureVectorStore:
    """Persist exact Layer 1 projections before model inference."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    def persist(self, vector: Layer2FeatureVector) -> str:
        if not isinstance(vector, Layer2FeatureVector):
            raise TypeError("vector must be a Layer2FeatureVector")
        payload_json, digest = _canonical_payload(vector)
        try:
            with self.store.session() as session:
                source = session.get(
                    Layer1AssessmentRecord,
                    vector.source_assessment_id,
                )
                if source is None:
                    raise Layer2FeatureSourceNotFound(
                        f"Layer 1 assessment {vector.source_assessment_id} is not persisted"
                    )
                if (
                    source.symbol != vector.symbol
                    or source.reference_time_utc != vector.reference_time_utc.isoformat()
                    or source.available_at_utc != vector.available_at_utc.isoformat()
                    or source.feature_set_version != vector.layer1_feature_set_version
                ):
                    raise Layer2FeaturePersistenceError(
                        "feature vector provenance does not match its persisted Layer 1 assessment"
                    )
                existing = session.get(Layer2FeatureVectorRecord, vector.vector_id)
                if existing is not None:
                    if existing.payload_digest != digest:
                        raise Layer2FeaturePersistenceConflict(
                            "feature vector ID is already bound to a different payload"
                        )
                    return "existing"
                session.add(
                    Layer2FeatureVectorRecord(
                        vector_id=vector.vector_id,
                        source_assessment_id=vector.source_assessment_id,
                        symbol=vector.symbol,
                        schema_version=vector.schema_version,
                        layer1_feature_set_version=vector.layer1_feature_set_version,
                        reference_time_utc=vector.reference_time_utc.isoformat(),
                        available_at_utc=vector.available_at_utc.isoformat(),
                        payload_json=payload_json,
                        payload_digest=digest,
                        persisted_at_utc=utc_now().isoformat(),
                    )
                )
                session.flush()
                return "stored"
        except IntegrityError as exc:
            existing = self.get(vector.vector_id)
            if existing is not None and _canonical_payload(existing)[1] == digest:
                return "existing"
            raise Layer2FeaturePersistenceConflict(
                f"Concurrent feature-vector persistence conflict for {vector.vector_id}"
            ) from exc

    def get(self, vector_id: str) -> Layer2FeatureVector | None:
        if not isinstance(vector_id, str) or len(vector_id) != 64 or any(
            character not in "0123456789abcdef" for character in vector_id
        ):
            raise ValueError("vector_id must be a SHA-256 hex digest")
        with self.store.session() as session:
            record = session.get(Layer2FeatureVectorRecord, vector_id)
            return (
                Layer2FeatureVector.model_validate_json(record.payload_json)
                if record is not None
                else None
            )

    def get_for_assessment(self, assessment_id: str) -> Layer2FeatureVector | None:
        if not isinstance(assessment_id, str) or not assessment_id.strip():
            raise ValueError("assessment_id must be a non-empty string")
        with self.store.session() as session:
            record = session.scalar(
                select(Layer2FeatureVectorRecord)
                .where(Layer2FeatureVectorRecord.source_assessment_id == assessment_id.strip())
                .order_by(Layer2FeatureVectorRecord.persisted_at_utc.desc())
                .limit(1)
            )
        return (
            Layer2FeatureVector.model_validate_json(record.payload_json)
            if record is not None
            else None
        )
