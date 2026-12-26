"""Append-only persistence for Layer 4 risk decisions and authorizations."""
from __future__ import annotations

import hashlib
import json

from sqlalchemy import ForeignKey, Index, String, Text, select
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.layer3.contracts import Layer3Decision
from hats_api.layer3.persistence import Layer3DecisionRecord
from hats_api.layer4.risk import (
    Layer4Authorization,
    Layer4RiskDecision,
    Layer4RiskStatus,
)
from hats_api.storage import Base, ConfigStore, utc_now


class Layer4PersistenceError(RuntimeError):
    """Base class for Layer 4 persistence failures."""


class Layer4PersistenceConflict(Layer4PersistenceError):
    """A content-addressed Layer 4 identity conflicts with persisted content."""


class Layer4ProposalNotFound(Layer4PersistenceError):
    """A Layer 4 decision references a proposal that is not persisted."""


class Layer4AuthorizationRecord(Base):
    __tablename__ = "layer4_authorizations"
    __table_args__ = (
        Index("ix_layer4_authorizations_symbol_created", "symbol", "created_at_utc"),
    )

    authorization_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    proposal_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("layer3_entry_decisions.proposal_id"),
        nullable=False,
        unique=True,
    )
    account_snapshot_id: Mapped[str] = mapped_column(String(150), nullable=False)
    policy_version: Mapped[str] = mapped_column(String(100), nullable=False)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    side: Mapped[str] = mapped_column(String(8), nullable=False)
    quantity: Mapped[str] = mapped_column(String(80), nullable=False)
    limit_price: Mapped[str] = mapped_column(String(80), nullable=False)
    stop_loss_price: Mapped[str] = mapped_column(String(80), nullable=False)
    take_profit_price: Mapped[str] = mapped_column(String(80), nullable=False)
    risk_amount_account: Mapped[str] = mapped_column(String(80), nullable=False)
    notional_amount_account: Mapped[str] = mapped_column(String(80), nullable=False)
    margin_required_account: Mapped[str] = mapped_column(String(80), nullable=False)
    created_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    expires_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


class Layer4RiskDecisionRecord(Base):
    __tablename__ = "layer4_risk_decisions"
    __table_args__ = (
        Index("ix_layer4_risk_decisions_proposal_time", "proposal_id", "evaluated_at_utc"),
    )

    decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    proposal_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("layer3_entry_decisions.proposal_id"),
        nullable=False,
    )
    authorization_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("layer4_authorizations.authorization_id"),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    evaluated_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _canonical_payload(value: Layer4Authorization | Layer4RiskDecision) -> tuple[str, str]:
    payload = json.dumps(
        value.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return payload, hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Layer4RiskStore:
    """Persist vetoes and authorizations; never performs broker operations."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    def persist(self, decision: Layer4RiskDecision) -> str:
        if not isinstance(decision, Layer4RiskDecision):
            raise TypeError("decision must be a Layer4RiskDecision")
        decision_json, decision_digest = _canonical_payload(decision)
        authorization = decision.authorization
        authorization_json = None
        authorization_digest = None
        if authorization is not None:
            authorization_json, authorization_digest = _canonical_payload(authorization)

        with self.store.session() as session:
            proposal_record = session.scalar(
                select(Layer3DecisionRecord).where(
                    Layer3DecisionRecord.proposal_id == decision.proposal_id
                )
            )
            if proposal_record is None:
                raise Layer4ProposalNotFound(
                    "Layer 4 requires a persisted Layer 3 proposal"
                )
            proposal_decision = Layer3Decision.model_validate_json(
                proposal_record.payload_json
            )
            proposal = proposal_decision.proposal
            if (
                proposal_decision.status.value != "proposed"
                or proposal is None
            ):
                raise Layer4PersistenceError(
                    "Layer 4 decision does not reference an executable Layer 3 proposal"
                )
            if authorization is not None:
                if (
                    decision.status is not Layer4RiskStatus.AUTHORIZED
                    or decision.intraday_close_decision.block_new_entries
                    or authorization.proposal_id != proposal.proposal_id
                    or authorization.account_snapshot_id != decision.account_snapshot_id
                    or authorization.policy_version != decision.policy_version
                    or authorization.risk_evidence_digest != decision.evidence.digest()
                    or authorization.created_at_utc != decision.evaluated_at_utc
                    or authorization.symbol != proposal.symbol
                    or authorization.side is not proposal.side
                    or authorization.limit_price != proposal.limit_price
                    or authorization.tick_size != proposal.tick_size
                    or authorization.created_at_utc < proposal.created_at_utc
                    or authorization.created_at_utc >= proposal.expires_at_utc
                    or authorization.expires_at_utc > proposal.expires_at_utc
                    or authorization.session_close_utc != proposal.session_close_utc
                ):
                    raise Layer4PersistenceError(
                        "Layer 4 authorization does not match a live Layer 3 proposal"
                    )

            existing = session.get(Layer4RiskDecisionRecord, decision.decision_id)
            if existing is not None:
                if existing.payload_digest != decision_digest:
                    raise Layer4PersistenceConflict(
                        f"Risk decision ID {decision.decision_id} has a different payload"
                    )
                if authorization is not None:
                    auth_record = session.get(
                        Layer4AuthorizationRecord,
                        authorization.authorization_id,
                    )
                    if auth_record is None or auth_record.payload_digest != authorization_digest:
                        raise Layer4PersistenceConflict(
                            "persisted authorization is missing or has a different payload"
                        )
                return "existing"

            if authorization is not None:
                existing_auth = session.get(
                    Layer4AuthorizationRecord,
                    authorization.authorization_id,
                )
                if existing_auth is not None:
                    if existing_auth.payload_digest != authorization_digest:
                        raise Layer4PersistenceConflict(
                            "authorization ID has a different payload"
                        )
                else:
                    proposal_auth = session.scalar(
                        select(Layer4AuthorizationRecord).where(
                            Layer4AuthorizationRecord.proposal_id == proposal.proposal_id
                        )
                    )
                    if proposal_auth is not None:
                        raise Layer4PersistenceConflict(
                            "proposal already has a different Layer 4 authorization"
                        )
                    session.add(
                        Layer4AuthorizationRecord(
                            authorization_id=authorization.authorization_id,
                            proposal_id=authorization.proposal_id,
                            account_snapshot_id=authorization.account_snapshot_id,
                            policy_version=authorization.policy_version,
                            symbol=authorization.symbol,
                            side=authorization.side.value,
                            quantity=format(authorization.quantity, "f"),
                            limit_price=format(authorization.limit_price, "f"),
                            stop_loss_price=format(authorization.stop_loss_price, "f"),
                            take_profit_price=format(authorization.take_profit_price, "f"),
                            risk_amount_account=format(authorization.risk_amount_account, "f"),
                            notional_amount_account=format(authorization.notional_amount_account, "f"),
                            margin_required_account=format(authorization.margin_required_account, "f"),
                            created_at_utc=authorization.created_at_utc.isoformat(),
                            expires_at_utc=authorization.expires_at_utc.isoformat(),
                            payload_json=authorization_json,
                            payload_digest=authorization_digest,
                            persisted_at_utc=utc_now().isoformat(),
                        )
                    )
            session.add(
                Layer4RiskDecisionRecord(
                    decision_id=decision.decision_id,
                    proposal_id=decision.proposal_id,
                    authorization_id=(
                        authorization.authorization_id if authorization is not None else None
                    ),
                    status=decision.status.value,
                    evaluated_at_utc=decision.evaluated_at_utc.isoformat(),
                    payload_json=decision_json,
                    payload_digest=decision_digest,
                    persisted_at_utc=utc_now().isoformat(),
                )
            )
            return "stored"

    def get_authorization(self, authorization_id: str) -> Layer4Authorization | None:
        with self.store.session() as session:
            record = session.get(Layer4AuthorizationRecord, authorization_id)
            return (
                Layer4Authorization.model_validate_json(record.payload_json)
                if record is not None
                else None
            )

    def get_decision(self, decision_id: str) -> Layer4RiskDecision | None:
        with self.store.session() as session:
            record = session.get(Layer4RiskDecisionRecord, decision_id)
            return (
                Layer4RiskDecision.model_validate_json(record.payload_json)
                if record is not None
                else None
            )
