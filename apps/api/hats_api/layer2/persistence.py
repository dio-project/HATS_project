"""Append-only persistence for Layer 2 market-phase decisions."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime

from sqlalchemy import ForeignKey, Index, String, Text, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.layer1.persistence import Layer1AssessmentRecord
from hats_api.layer2.contracts import Layer2PhaseDecision
from hats_api.layer2.decision import layer2_phase_decision_id
from hats_api.layer2.feature_persistence import Layer2FeatureVectorRecord
from hats_api.storage import Base, ConfigStore, utc_now


class Layer2PersistenceError(RuntimeError):
    """Base class for Layer 2 persistence failures."""


class Layer2AssessmentNotFound(Layer2PersistenceError):
    """The source Layer 1 assessment has not been persisted."""


class Layer2PersistenceConflict(Layer2PersistenceError):
    """An immutable decision ID already exists with a different payload."""


class Layer2PhaseDecisionRecord(Base):
    __tablename__ = "layer2_phase_decisions"
    __table_args__ = (
        Index(
            "ix_layer2_phase_symbol_reference",
            "symbol",
            "reference_time_utc",
        ),
        Index(
            "ix_layer2_phase_source_assessment",
            "source_assessment_id",
        ),
    )

    decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_assessment_id: Mapped[str] = mapped_column(
        ForeignKey("layer1_assessments.assessment_id", ondelete="RESTRICT"),
        nullable=False,
    )
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    reference_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    available_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    published_phase: Mapped[str | None] = mapped_column(String(32), nullable=True)
    model_id: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _canonical_payload(decision: Layer2PhaseDecision) -> tuple[str, str]:
    serialized = json.dumps(
        decision.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return serialized, hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class Layer2PhaseStore:
    """Append-only phase decision store linked to its persisted Layer 1 source."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    def persist(self, decision: Layer2PhaseDecision) -> str:
        if not isinstance(decision, Layer2PhaseDecision):
            raise TypeError("decision must be a Layer2PhaseDecision")
        if decision.probabilities is not None:
            expected_decision_id = layer2_phase_decision_id(
                decision.model_dump(mode="json", exclude={"decision_id"})
            )
            if decision.decision_id != expected_decision_id:
                raise Layer2PersistenceConflict(
                    "decision ID does not match its complete immutable payload"
                )
        payload_json, digest = _canonical_payload(decision)
        try:
            with self.store.session() as session:
                source = session.get(
                    Layer1AssessmentRecord,
                    decision.source_assessment_id,
                )
                if source is None:
                    raise Layer2AssessmentNotFound(
                        f"Layer 1 assessment {decision.source_assessment_id} is not persisted"
                    )
                if (
                    source.symbol != decision.symbol
                    or source.reference_time_utc != decision.reference_time_utc.isoformat()
                    or source.available_at_utc > decision.available_at_utc.isoformat()
                ):
                    raise Layer2PersistenceError(
                        "Layer 2 decision identity/timestamps do not match its Layer 1 source"
                    )
                if decision.probabilities is None:
                    raise Layer2PersistenceError(
                        "new Layer 2 decisions require complete prediction provenance"
                    )
                feature_vector = session.get(
                    Layer2FeatureVectorRecord,
                    decision.feature_vector_id,
                )
                if feature_vector is None:
                    raise Layer2PersistenceError(
                        "Layer 2 feature vector must be persisted before its decision"
                    )
                if (
                    feature_vector.source_assessment_id != decision.source_assessment_id
                    or feature_vector.symbol != decision.symbol
                    or feature_vector.reference_time_utc != decision.reference_time_utc.isoformat()
                ):
                    raise Layer2PersistenceError(
                        "Layer 2 decision feature vector does not match its source assessment"
                    )
                existing = session.get(Layer2PhaseDecisionRecord, decision.decision_id)
                if existing is not None:
                    if existing.payload_digest != digest:
                        raise Layer2PersistenceConflict(
                            "The same assessment/model/policy identity produced a different decision"
                        )
                    return "existing"
                session.add(
                    Layer2PhaseDecisionRecord(
                        decision_id=decision.decision_id,
                        source_assessment_id=decision.source_assessment_id,
                        symbol=decision.symbol,
                        reference_time_utc=decision.reference_time_utc.isoformat(),
                        available_at_utc=decision.available_at_utc.isoformat(),
                        status=decision.status.value,
                        published_phase=(
                            decision.published_phase.value
                            if decision.published_phase is not None
                            else None
                        ),
                        model_id=decision.model_id,
                        model_version=decision.model_version,
                        payload_json=payload_json,
                        payload_digest=digest,
                        persisted_at_utc=utc_now().isoformat(),
                    )
                )
                return "stored"
    
        except IntegrityError as exc:
            existing = self.get(decision.decision_id)
            if existing == decision:
                return "existing"
            raise Layer2PersistenceConflict(
                f"Concurrent decision persistence conflict for {decision.decision_id}"
            ) from exc

    def get(self, decision_id: str) -> Layer2PhaseDecision | None:
        if not isinstance(decision_id, str) or not re.fullmatch(r"[0-9a-f]{64}", decision_id):
            raise ValueError("decision_id must be a SHA-256 hex digest")
        with self.store.session() as session:
            record = session.get(Layer2PhaseDecisionRecord, decision_id)
            return (
                Layer2PhaseDecision.model_validate_json(record.payload_json)
                if record is not None
                else None
            )

    def get_history(
        self,
        *,
        symbol: str,
        limit: int = 1000,
    ) -> list[Layer2PhaseDecision]:
        normalized_symbol = symbol.strip().upper() if isinstance(symbol, str) else ""
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized_symbol):
            raise ValueError("symbol must be a normalized instrument identifier")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer between 1 and 10000")
        with self.store.session() as session:
            records = session.scalars(
                select(Layer2PhaseDecisionRecord)
                .where(Layer2PhaseDecisionRecord.symbol == normalized_symbol)
                .order_by(
                    Layer2PhaseDecisionRecord.reference_time_utc.desc(),
                    Layer2PhaseDecisionRecord.decision_id.desc(),
                )
                .limit(limit)
            ).all()
        return [
            Layer2PhaseDecision.model_validate_json(record.payload_json)
            for record in reversed(records)
        ]

    def get_latest_decision_for_policy(
        self,
        *,
        symbol: str,
        model_id: str,
        model_version: str,
        artifact_sha256: str,
        decision_policy_digest: str,
    ) -> Layer2PhaseDecision | None:
        """Return the latest decision for one immutable model and policy."""
        normalized_symbol = symbol.strip().upper() if isinstance(symbol, str) else ""
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized_symbol):
            raise ValueError("symbol must be a normalized instrument identifier")
        for name, value in (("model_id", model_id), ("model_version", model_version)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name, value in (
            ("artifact_sha256", artifact_sha256),
            ("decision_policy_digest", decision_policy_digest),
        ):
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"{name} must be a SHA-256 hex digest")
        with self.store.session() as session:
            records = session.scalars(
                select(Layer2PhaseDecisionRecord)
                .where(
                    Layer2PhaseDecisionRecord.symbol == normalized_symbol,
                    Layer2PhaseDecisionRecord.model_id == model_id.strip(),
                    Layer2PhaseDecisionRecord.model_version == model_version.strip(),
                )
                .order_by(
                    Layer2PhaseDecisionRecord.reference_time_utc.desc(),
                    Layer2PhaseDecisionRecord.persisted_at_utc.desc(),
                )
            ).all()
        for record in records:
            decision = Layer2PhaseDecision.model_validate_json(record.payload_json)
            if (
                decision.artifact_sha256 == artifact_sha256
                and decision.decision_policy_digest == decision_policy_digest
            ):
                return decision
        return None

    def get_previous_decision(
        self,
        *,
        symbol: str,
        reference_time_utc: datetime,
        model_id: str,
        model_version: str,
        artifact_sha256: str,
        decision_policy_digest: str,
    ) -> Layer2PhaseDecision | None:
        """Return the immediately preceding decision for this model and policy."""
        normalized_symbol = symbol.strip().upper() if isinstance(symbol, str) else ""
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized_symbol):
            raise ValueError("symbol must be a normalized instrument identifier")
        if not isinstance(reference_time_utc, datetime) or reference_time_utc.tzinfo is None:
            raise ValueError("reference_time_utc must be timezone-aware")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(model_version, str) or not model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        if not re.fullmatch(r"[0-9a-f]{64}", artifact_sha256):
            raise ValueError("artifact_sha256 must be a SHA-256 hex digest")
        if not re.fullmatch(r"[0-9a-f]{64}", decision_policy_digest):
            raise ValueError("decision_policy_digest must be a SHA-256 hex digest")
        with self.store.session() as session:
            record = session.scalar(
                select(Layer2PhaseDecisionRecord)
                .where(
                    Layer2PhaseDecisionRecord.symbol == normalized_symbol,
                    Layer2PhaseDecisionRecord.model_id == model_id.strip(),
                    Layer2PhaseDecisionRecord.model_version == model_version.strip(),
                    Layer2PhaseDecisionRecord.reference_time_utc
                    < reference_time_utc.astimezone(UTC).isoformat(),
                )
                .order_by(
                    Layer2PhaseDecisionRecord.reference_time_utc.desc(),
                    Layer2PhaseDecisionRecord.persisted_at_utc.desc(),
                )
                .limit(1)
            )
        if record is None:
            return None
        decision = Layer2PhaseDecision.model_validate_json(record.payload_json)
        if (
            decision.artifact_sha256 != artifact_sha256
            or decision.decision_policy_digest != decision_policy_digest
        ):
            return None
        return decision

    def get_for_assessment(
        self,
        *,
        source_assessment_id: str,
        model_id: str,
        model_version: str,
        artifact_sha256: str,
        decision_policy_digest: str,
    ) -> Layer2PhaseDecision | None:
        """Find an immutable result for an already processed assessment/model/policy."""
        if not isinstance(source_assessment_id, str) or not source_assessment_id.strip():
            raise ValueError("source_assessment_id must be a non-empty string")
        for name, value in (
            ("model_id", model_id),
            ("model_version", model_version),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name, value in (
            ("artifact_sha256", artifact_sha256),
            ("decision_policy_digest", decision_policy_digest),
        ):
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"{name} must be a SHA-256 hex digest")
        with self.store.session() as session:
            records = session.scalars(
                select(Layer2PhaseDecisionRecord).where(
                    Layer2PhaseDecisionRecord.source_assessment_id
                    == source_assessment_id.strip(),
                    Layer2PhaseDecisionRecord.model_id == model_id.strip(),
                    Layer2PhaseDecisionRecord.model_version == model_version.strip(),
                ).order_by(Layer2PhaseDecisionRecord.persisted_at_utc.desc())
            ).all()
        for record in records:
            decision = Layer2PhaseDecision.model_validate_json(record.payload_json)
            if (
                decision.artifact_sha256 == artifact_sha256
                and decision.decision_policy_digest == decision_policy_digest
            ):
                return decision
        return None
