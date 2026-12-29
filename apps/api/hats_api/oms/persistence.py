"""Append-only persistence for OMS state snapshots and fill ledgers."""
from __future__ import annotations

import hashlib
import json

from sqlalchemy import ForeignKey, Index, Integer, String, Text, UniqueConstraint, select
from sqlalchemy.orm import Mapped, mapped_column

from hats_api.layer3.contracts import Layer3Decision, Layer3DecisionStatus
from hats_api.layer3.persistence import Layer3DecisionRecord
from hats_api.layer4.persistence import (
    Layer4AuthorizationRecord,
    Layer4RiskDecisionRecord,
)
from hats_api.layer4.risk import (
    Layer4Authorization,
    Layer4RiskDecision,
    Layer4RiskStatus,
)
from hats_api.oms.lifecycle import OrderExecution, OrderExecutionState
from hats_api.storage import Base, ConfigStore, utc_now


class OMSOrderStoreError(RuntimeError):
    """Base class for OMS persistence failures."""


class OMSOrderStoreConflict(OMSOrderStoreError):
    """An order event conflicts with its immutable execution history."""


_ALLOWED_STATE_TRANSITIONS = {
    OrderExecutionState.AUTHORIZED: {
        OrderExecutionState.SUBMITTED,
        OrderExecutionState.REJECTED,
    },
    OrderExecutionState.SUBMITTED: {
        OrderExecutionState.WORKING,
        OrderExecutionState.PARTIALLY_FILLED,
        OrderExecutionState.CANCEL_PENDING,
        OrderExecutionState.REJECTED,
        OrderExecutionState.UNKNOWN,
    },
    OrderExecutionState.WORKING: {
        OrderExecutionState.PARTIALLY_FILLED,
        OrderExecutionState.CANCEL_PENDING,
        OrderExecutionState.EXPIRED,
        OrderExecutionState.UNKNOWN,
        OrderExecutionState.REJECTED,
    },
    OrderExecutionState.PARTIALLY_FILLED: {
        OrderExecutionState.PARTIALLY_FILLED,
        OrderExecutionState.CANCEL_PENDING,
        OrderExecutionState.EXPIRED,
        OrderExecutionState.UNKNOWN,
        OrderExecutionState.FILLED,
    },
    OrderExecutionState.CANCEL_PENDING: {
        OrderExecutionState.CANCEL_PENDING,
        OrderExecutionState.PARTIALLY_FILLED,
        OrderExecutionState.WORKING,
        OrderExecutionState.FILLED,
        OrderExecutionState.CANCELLED,
        OrderExecutionState.UNKNOWN,
    },
    OrderExecutionState.UNKNOWN: {
        OrderExecutionState.UNKNOWN,
        OrderExecutionState.WORKING,
        OrderExecutionState.PARTIALLY_FILLED,
        OrderExecutionState.FILLED,
        OrderExecutionState.CANCELLED,
        OrderExecutionState.REJECTED,
    },
    OrderExecutionState.FILLED: {OrderExecutionState.FILLED},
    OrderExecutionState.CANCELLED: {OrderExecutionState.CANCELLED},
    OrderExecutionState.REJECTED: {OrderExecutionState.REJECTED},
    OrderExecutionState.EXPIRED: {OrderExecutionState.EXPIRED},
}


class Layer3OrderExecutionEventRecord(Base):
    __tablename__ = "layer3_order_execution_events"
    __table_args__ = (
        Index(
            "ix_layer3_order_events_authorization_sequence",
            "authorization_id",
            "sequence_id",
        ),
        UniqueConstraint("event_digest"),
        Index(
            "ix_layer3_order_events_proposal",
            "proposal_id",
        ),
    )

    sequence_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    authorization_id: Mapped[str] = mapped_column(String(150), nullable=False)
    proposal_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("layer3_entry_decisions.proposal_id"),
        nullable=False,
    )
    broker_order_id: Mapped[str | None] = mapped_column(String(150), nullable=True)
    state: Mapped[str] = mapped_column(String(24), nullable=False)
    filled_quantity: Mapped[str] = mapped_column(String(80), nullable=False)
    updated_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_digest: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _payload(order: OrderExecution) -> tuple[str, str]:
    serialized = json.dumps(
        order.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return serialized, hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _validate_append_only(previous: OrderExecution, current: OrderExecution) -> None:
    immutable_fields = (
        "proposal_id",
        "authorization_id",
        "symbol",
        "side",
        "limit_price",
        "tick_size",
        "authorized_quantity",
        "stop_loss_price",
        "take_profit_price",
        "max_slippage_ticks",
        "policy_version",
        "account_snapshot_id",
        "risk_evidence_digest",
        "authorization_expires_at_utc",
        "created_at_utc",
    )
    if any(
        getattr(previous, field) != getattr(current, field)
        for field in immutable_fields
    ):
        raise OMSOrderStoreConflict(
            "authorized order identity and quantity are immutable"
        )
    if (
        previous.broker_order_id is not None
        and previous.broker_order_id != current.broker_order_id
    ):
        raise OMSOrderStoreConflict("broker order ID cannot change")
    previous_fills = {fill.fill_id: fill for fill in previous.fills}
    current_fills = {fill.fill_id: fill for fill in current.fills}
    if any(current_fills.get(fill_id) != fill for fill_id, fill in previous_fills.items()):
        raise OMSOrderStoreConflict("previously accepted fill events cannot be changed or removed")
    if current.updated_at_utc < previous.updated_at_utc:
        raise OMSOrderStoreConflict("order event timestamps must be monotonic")
    if current.state not in _ALLOWED_STATE_TRANSITIONS[previous.state]:
        raise OMSOrderStoreConflict(
            f"invalid OMS state transition: {previous.state.value} -> {current.state.value}"
        )


class OMSOrderExecutionStore:
    """Append-only event snapshots; no broker API or risk authorization logic."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be a ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    def append(self, order: OrderExecution) -> str:
        if not isinstance(order, OrderExecution):
            raise TypeError("order must be an OrderExecution")
        payload_json, digest = _payload(order)
        with self.store.session() as session:
            existing = session.scalar(
                select(Layer3OrderExecutionEventRecord).where(
                    Layer3OrderExecutionEventRecord.event_digest == digest
                )
            )
            if existing is not None:
                if existing.payload_digest != digest:
                    raise OMSOrderStoreConflict(
                        "OMS event digest is bound to a different payload"
                    )
                return "existing"
            previous_record = session.scalar(
                select(Layer3OrderExecutionEventRecord)
                .where(
                    Layer3OrderExecutionEventRecord.authorization_id
                    == order.authorization_id
                )
                .order_by(
                    Layer3OrderExecutionEventRecord.sequence_id.desc(),
                )
                .limit(1)
            )
            if previous_record is None:
                if order.state is not OrderExecutionState.AUTHORIZED:
                    raise OMSOrderStoreConflict(
                        "OMS event history must begin with Layer 4 authorized state"
                    )
                authorization_record = session.get(
                    Layer4AuthorizationRecord,
                    order.authorization_id,
                )
                if authorization_record is None:
                    raise OMSOrderStoreConflict(
                        "Layer 4 authorization must be persisted before OMS order creation"
                    )
                authorization = Layer4Authorization.model_validate_json(
                    authorization_record.payload_json
                )
                risk_decision_record = session.scalar(
                    select(Layer4RiskDecisionRecord).where(
                        Layer4RiskDecisionRecord.authorization_id
                        == order.authorization_id,
                        Layer4RiskDecisionRecord.status
                        == Layer4RiskStatus.AUTHORIZED.value,
                    )
                )
                if risk_decision_record is None:
                    raise OMSOrderStoreConflict(
                        "OMS order requires a persisted Layer 4 authorized risk decision"
                    )
                risk_decision = Layer4RiskDecision.model_validate_json(
                    risk_decision_record.payload_json
                )
                if (
                    risk_decision.status is not Layer4RiskStatus.AUTHORIZED
                    or risk_decision.authorization != authorization
                    or risk_decision_record.decision_id != risk_decision.decision_id
                    or risk_decision.proposal_id != order.proposal_id
                    or risk_decision.evidence.digest()
                    != authorization.risk_evidence_digest
                    or risk_decision.evaluated_at_utc != authorization.created_at_utc
                    or risk_decision.account_snapshot_id != order.account_snapshot_id
                    or risk_decision.policy_version != order.policy_version
                    or risk_decision.intraday_close_decision.block_new_entries
                    or authorization.authorization_id != order.authorization_id
                    or authorization.proposal_id != order.proposal_id
                    or authorization.symbol != order.symbol
                    or authorization.side is not order.side
                    or authorization.quantity != order.authorized_quantity
                    or authorization.limit_price != order.limit_price
                    or authorization.tick_size != order.tick_size
                    or authorization.stop_loss_price != order.stop_loss_price
                    or authorization.take_profit_price != order.take_profit_price
                    or authorization.max_slippage_ticks != order.max_slippage_ticks
                    or authorization.policy_version != order.policy_version
                    or authorization.account_snapshot_id != order.account_snapshot_id
                    or authorization.risk_evidence_digest != order.risk_evidence_digest
                    or authorization.expires_at_utc != order.authorization_expires_at_utc
                    or order.created_at_utc < authorization.created_at_utc
                    or order.created_at_utc >= authorization.expires_at_utc
                ):
                    raise OMSOrderStoreConflict(
                        "OMS order does not match its persisted Layer 4 authorization"
                    )
                proposal_record = session.scalar(
                    select(Layer3DecisionRecord).where(
                        Layer3DecisionRecord.proposal_id == order.proposal_id
                    )
                )
                if proposal_record is None:
                    raise OMSOrderStoreConflict(
                        "authorized order must reference a persisted Layer 3 proposal"
                    )
                decision = Layer3Decision.model_validate_json(
                    proposal_record.payload_json
                )
                proposal = decision.proposal
                if (
                    decision.status is not Layer3DecisionStatus.PROPOSED
                    or proposal is None
                    or proposal.symbol != order.symbol
                    or proposal.side is not order.side
                    or proposal.limit_price != order.limit_price
                    or proposal.tick_size != order.tick_size
                    or order.created_at_utc < proposal.created_at_utc
                    or order.created_at_utc >= proposal.expires_at_utc
                ):
                    raise OMSOrderStoreConflict(
                        "authorized order does not match a live persisted proposal"
                    )
            else:
                previous = OrderExecution.model_validate_json(
                    previous_record.payload_json
                )
                _validate_append_only(previous, order)
            session.add(
                Layer3OrderExecutionEventRecord(
                    event_digest=digest,
                    authorization_id=order.authorization_id,
                    proposal_id=order.proposal_id,
                    broker_order_id=order.broker_order_id,
                    state=order.state.value,
                    filled_quantity=format(order.filled_quantity, "f"),
                    updated_at_utc=order.updated_at_utc.isoformat(),
                    payload_json=payload_json,
                    payload_digest=digest,
                    persisted_at_utc=utc_now().isoformat(),
                )
            )
            return "stored"

    def get_latest(self, *, authorization_id: str) -> OrderExecution | None:
        if not isinstance(authorization_id, str) or not authorization_id.strip():
            raise ValueError("authorization_id must be a non-empty string")
        with self.store.session() as session:
            record = session.scalar(
                select(Layer3OrderExecutionEventRecord)
                .where(
                    Layer3OrderExecutionEventRecord.authorization_id
                    == authorization_id.strip()
                )
                .order_by(
                    Layer3OrderExecutionEventRecord.sequence_id.desc(),
                )
                .limit(1)
            )
        return (
            OrderExecution.model_validate_json(record.payload_json)
            if record is not None
            else None
        )

    def get_history(self, *, authorization_id: str) -> list[OrderExecution]:
        if not isinstance(authorization_id, str) or not authorization_id.strip():
            raise ValueError("authorization_id must be a non-empty string")
        with self.store.session() as session:
            records = session.scalars(
                select(Layer3OrderExecutionEventRecord)
                .where(
                    Layer3OrderExecutionEventRecord.authorization_id
                    == authorization_id.strip()
                )
                .order_by(
                    Layer3OrderExecutionEventRecord.sequence_id.asc(),
                )
            ).all()
        return [
            OrderExecution.model_validate_json(record.payload_json)
            for record in records
        ]

    def get_latest_by_proposal(self, *, proposal_id: str) -> OrderExecution | None:
        if not isinstance(proposal_id, str) or len(proposal_id) != 64:
            raise ValueError("proposal_id must be a SHA-256 digest")
        with self.store.session() as session:
            record = session.scalar(
                select(Layer3OrderExecutionEventRecord)
                .where(Layer3OrderExecutionEventRecord.proposal_id == proposal_id)
                .order_by(
                    Layer3OrderExecutionEventRecord.updated_at_utc.desc(),
                    Layer3OrderExecutionEventRecord.event_digest.desc(),
                )
                .limit(1)
            )
        return (
            OrderExecution.model_validate_json(record.payload_json)
            if record is not None
            else None
        )
