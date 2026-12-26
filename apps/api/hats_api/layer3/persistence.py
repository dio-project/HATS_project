"""Append-only Layer 3 decision/proposal persistence linked to Layer 2."""
from __future__ import annotations

import hashlib
import json
import re

from sqlalchemy import ForeignKey, Index, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.layer1.persistence import Layer1AssessmentRecord
from hats_api.layer2.contracts import Layer2PhaseDecision
from hats_api.layer2.persistence import Layer2PhaseDecisionRecord
from hats_api.layer3.contracts import Layer3Decision, Layer3DecisionStatus
from hats_api.layer3.feature_persistence import Layer3FeatureVectorRecord
from hats_api.storage import Base, ConfigStore, utc_now


class Layer3PersistenceError(RuntimeError):
    """Base class for Layer 3 persistence errors."""


class Layer3PersistenceConflict(Layer3PersistenceError):
    """A Layer 3 decision ID is reused with a different immutable payload."""


class Layer3SourceNotFound(Layer3PersistenceError):
    """A referenced Layer 1 assessment or Layer 2 decision is not persisted."""


class Layer3DecisionRecord(Base):
    __tablename__ = "layer3_entry_decisions"
    __table_args__ = (
        Index(
            "ix_layer3_entry_decisions_symbol_reference",
            "symbol",
            "reference_time_utc",
        ),
        Index(
            "ix_layer3_entry_decisions_layer2",
            "layer2_decision_id",
        ),
    )

    decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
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
    proposal_id: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    feature_vector_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("layer3_feature_vectors.vector_id"),
        nullable=True,
    )
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    reference_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    available_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _canonical_payload(decision: Layer3Decision) -> tuple[str, str]:
    payload_json = json.dumps(
        decision.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return payload_json, hashlib.sha256(payload_json.encode("utf-8")).hexdigest()


class Layer3DecisionStore:
    """Persist all proposal/abstention decisions; never submits broker orders."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    def persist(self, decision: Layer3Decision) -> str:
        if not isinstance(decision, Layer3Decision):
            raise TypeError("decision must be a Layer3Decision")
        payload_json, digest = _canonical_payload(decision)
        proposal_id = (
            decision.proposal.proposal_id
            if decision.status is Layer3DecisionStatus.PROPOSED
            else None
        )
        with self.store.session() as session:
            assessment = session.get(
                Layer1AssessmentRecord,
                decision.source_assessment_id,
            )
            phase_decision = session.get(
                Layer2PhaseDecisionRecord,
                decision.layer2_decision_id,
            )
            feature_record = session.get(
                Layer3FeatureVectorRecord,
                decision.feature_vector_id,
            )
            if assessment is None or phase_decision is None or feature_record is None:
                raise Layer3SourceNotFound(
                    "Layer 3 requires persisted Layer 1/2 sources and feature vector"
                )
            phase_decision_payload = Layer2PhaseDecision.model_validate_json(
                phase_decision.payload_json
            )
            if (
                assessment.symbol != decision.symbol
                or assessment.reference_time_utc != decision.reference_time_utc.isoformat()
                or phase_decision.source_assessment_id != decision.source_assessment_id
                or phase_decision.symbol != decision.symbol
                or phase_decision.reference_time_utc != decision.reference_time_utc.isoformat()
                or phase_decision.available_at_utc > decision.available_at_utc.isoformat()
                or feature_record.symbol != decision.symbol
                or feature_record.source_assessment_id != decision.source_assessment_id
                or feature_record.layer2_decision_id != decision.layer2_decision_id
                or feature_record.reference_time_utc != decision.reference_time_utc.isoformat()
                or feature_record.available_at_utc > decision.available_at_utc.isoformat()
                or phase_decision.status != "published"
                or (
                    proposal_id is not None
                    and (
                        phase_decision.published_phase != decision.proposal.phase.value
                        or assessment.feature_set_version
                        != decision.proposal.layer1_feature_set_version
                        or assessment.model_bundle_version
                        != decision.proposal.layer1_model_bundle_version
                        or phase_decision.model_id != decision.proposal.layer2_model_id
                        or phase_decision.model_version != decision.proposal.layer2_model_version
                        or phase_decision_payload.artifact_sha256
                        != decision.proposal.layer2_artifact_sha256
                    )
                )
            ):
                raise Layer3PersistenceError(
                    "Layer 3 decision provenance does not match persisted Layer 1/2 sources"
                )
            existing = session.get(Layer3DecisionRecord, decision.decision_id)
            if existing is not None:
                if existing.payload_digest != digest:
                    raise Layer3PersistenceConflict(
                        f"Decision ID {decision.decision_id} has a different payload"
                    )
                return "existing"
            session.add(
                Layer3DecisionRecord(
                    decision_id=decision.decision_id,
                    source_assessment_id=decision.source_assessment_id,
                    layer2_decision_id=decision.layer2_decision_id,
                    proposal_id=proposal_id,
                    feature_vector_id=decision.feature_vector_id,
                    symbol=decision.symbol,
                    reference_time_utc=decision.reference_time_utc.isoformat(),
                    available_at_utc=decision.available_at_utc.isoformat(),
                    status=decision.status.value,
                    payload_json=payload_json,
                    payload_digest=digest,
                    persisted_at_utc=utc_now().isoformat(),
                )
            )
            return "stored"

    def get(self, decision_id: str) -> Layer3Decision | None:
        if not isinstance(decision_id, str) or not re.fullmatch(r"[0-9a-f]{64}", decision_id):
            raise ValueError("decision_id must be a SHA-256 hex digest")
        with self.store.session() as session:
            record = session.get(Layer3DecisionRecord, decision_id)
            return (
                Layer3Decision.model_validate_json(record.payload_json)
                if record is not None
                else None
            )

    def get_proposal(self, proposal_id: str) -> Layer3Decision | None:
        if not isinstance(proposal_id, str) or not re.fullmatch(r"[0-9a-f]{64}", proposal_id):
            raise ValueError("proposal_id must be a SHA-256 hex digest")
        with self.store.session() as session:
            record = session.scalar(
                select(Layer3DecisionRecord).where(
                    Layer3DecisionRecord.proposal_id == proposal_id
                )
            )
            return (
                Layer3Decision.model_validate_json(record.payload_json)
                if record is not None
                else None
            )

    def get_history(
        self,
        *,
        symbol: str,
        limit: int = 1000,
    ) -> list[Layer3Decision]:
        normalized_symbol = symbol.strip().upper() if isinstance(symbol, str) else ""
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized_symbol):
            raise ValueError("symbol must be a normalized instrument identifier")
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be an integer between 1 and 10000")
        with self.store.session() as session:
            records = session.scalars(
                select(Layer3DecisionRecord)
                .where(Layer3DecisionRecord.symbol == normalized_symbol)
                .order_by(
                    Layer3DecisionRecord.reference_time_utc.desc(),
                    Layer3DecisionRecord.decision_id.desc(),
                )
                .limit(limit)
            ).all()
        return [
            Layer3Decision.model_validate_json(record.payload_json)
            for record in reversed(records)
        ]
