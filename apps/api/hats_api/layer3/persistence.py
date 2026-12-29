"""Durable idempotent Layer 3 proposals and OMS-fed partial-fill state."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import (
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    select,
    update,
)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column

from hats_api.layer3.contracts import Layer3LimitOrderProposal
from hats_api.layer3.lifecycle import (
    ExecutionFill,
    OrderLifecycle,
    OrderLifecycleStatus,
)
from hats_api.storage import Base, ConfigStore, utc_now


class Layer3PersistenceError(RuntimeError):
    """Base class for Layer 3 persistence failures."""


class Layer3PersistenceConflict(Layer3PersistenceError):
    """An immutable identity or concurrent order update conflicted."""


@dataclass(frozen=True, slots=True)
class Layer3PersistenceResult:
    status: str
    payload_sha256: str
    record_id: int


class Layer3ProposalRecord(Base):
    __tablename__ = "layer3_entry_proposals"
    __table_args__ = (
        Index(
            "ix_layer3_entry_proposals_lookup",
            "symbol",
            "source",
            "reference_time_utc",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    proposal_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    source: Mapped[str] = mapped_column(String(100), nullable=False)
    reference_time_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    model_id: Mapped[str] = mapped_column(String(100), nullable=False)
    model_version: Mapped[str] = mapped_column(String(100), nullable=False)
    model_artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    payload_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    persisted_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


class Layer3OrderLifecycleRecord(Base):
    __tablename__ = "layer3_order_lifecycles"
    __table_args__ = (
        UniqueConstraint("proposal_id", name="uq_layer3_order_proposal"),
        UniqueConstraint(
            "risk_authorization_id",
            name="uq_layer3_order_risk_authorization",
        ),
        Index("ix_layer3_order_status_updated", "status", "updated_at_utc"),
    )

    client_order_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    proposal_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("layer3_entry_proposals.proposal_id"),
        nullable=False,
    )
    risk_authorization_id: Mapped[str] = mapped_column(String(128), nullable=False)
    risk_authorization_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    requested_quantity: Mapped[str] = mapped_column(String(80), nullable=False)
    filled_quantity: Mapped[str] = mapped_column(String(80), nullable=False)
    average_fill_price: Mapped[str | None] = mapped_column(String(80), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    execution_ids_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class Layer3ExecutionFillRecord(Base):
    __tablename__ = "layer3_execution_fills"

    execution_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    client_order_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("layer3_order_lifecycles.client_order_id"),
        nullable=False,
    )
    quantity: Mapped[str] = mapped_column(String(80), nullable=False)
    price: Mapped[str] = mapped_column(String(80), nullable=False)
    executed_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _serialized_proposal(
    proposal: Layer3LimitOrderProposal,
) -> tuple[str, str]:
    serialized = json.dumps(
        proposal.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return serialized, hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _lifecycle_from_record(record: Layer3OrderLifecycleRecord) -> OrderLifecycle:
    return OrderLifecycle(
        client_order_id=record.client_order_id,
        proposal_id=record.proposal_id,
        risk_authorization_id=record.risk_authorization_id,
        risk_authorization_sha256=record.risk_authorization_sha256,
        requested_quantity=Decimal(record.requested_quantity),
        filled_quantity=Decimal(record.filled_quantity),
        average_fill_price=(
            Decimal(record.average_fill_price)
            if record.average_fill_price is not None
            else None
        ),
        status=OrderLifecycleStatus(record.status),
        execution_ids=frozenset(json.loads(record.execution_ids_json)),
        updated_at_utc=datetime.fromisoformat(record.updated_at_utc),
    )


class Layer3Store:
    """Persist proposals and order transitions without submitting broker commands."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    def persist_proposal(
        self,
        proposal: Layer3LimitOrderProposal,
    ) -> Layer3PersistenceResult:
        if not isinstance(proposal, Layer3LimitOrderProposal):
            raise TypeError("proposal must be Layer3LimitOrderProposal")
        payload, digest = _serialized_proposal(proposal)
        try:
            with self.store.session() as session:
                existing = session.scalar(
                    select(Layer3ProposalRecord).where(
                        Layer3ProposalRecord.proposal_id == proposal.proposal_id
                    )
                )
                if existing is not None:
                    if existing.payload_sha256 != digest:
                        raise Layer3PersistenceConflict(
                            "proposal identity already exists with different content"
                        )
                    return Layer3PersistenceResult("existing", digest, existing.id)
                record = Layer3ProposalRecord(
                    proposal_id=proposal.proposal_id,
                    symbol=proposal.symbol,
                    source=proposal.source,
                    reference_time_utc=proposal.reference_time_utc.isoformat(),
                    model_id=proposal.model_id,
                    model_version=proposal.model_version,
                    model_artifact_sha256=proposal.model_artifact_sha256,
                    payload_json=payload,
                    payload_sha256=digest,
                    persisted_at_utc=utc_now().isoformat(),
                )
                session.add(record)
                session.flush()
                return Layer3PersistenceResult("stored", digest, record.id)
        except IntegrityError:
            with self.store.session() as session:
                existing = session.scalar(
                    select(Layer3ProposalRecord).where(
                        Layer3ProposalRecord.proposal_id == proposal.proposal_id
                    )
                )
                if existing is None:
                    raise
                if existing.payload_sha256 != digest:
                    raise Layer3PersistenceConflict(
                        "concurrent proposal used an existing identity with different content"
                    )
                return Layer3PersistenceResult("existing", digest, existing.id)

    def get_proposal(self, proposal_id: str) -> Layer3LimitOrderProposal | None:
        with self.store.session() as session:
            record = session.scalar(
                select(Layer3ProposalRecord).where(
                    Layer3ProposalRecord.proposal_id == proposal_id
                )
            )
            return (
                Layer3LimitOrderProposal.model_validate(json.loads(record.payload_json))
                if record is not None
                else None
            )

    def _create_authorized_order_in_session(
        self,
        session: Session,
        *,
        client_order_id: str,
        proposal_id: str,
        authorized_quantity: Decimal,
        risk_authorization_id: str,
        risk_authorization_sha256: str,
        submitted_at_utc: datetime,
    ) -> OrderLifecycle:
        """Persist a lifecycle within Layer 4's receipt-consumption transaction."""
        if not isinstance(session, Session):
            raise TypeError("session must be a SQLAlchemy Session")
        if session.get_bind() is not self.store.engine:
            raise ValueError("session must use this Layer 3 store's database engine")
        if (
            not isinstance(client_order_id, str)
            or not client_order_id.strip()
            or len(client_order_id) > 128
        ):
            raise Layer3PersistenceError(
                "client_order_id must contain 1 to 128 non-whitespace characters"
            )
        if not isinstance(submitted_at_utc, datetime):
            raise Layer3PersistenceError("submission timestamp must be a datetime")
        proposal_record = session.scalar(
            select(Layer3ProposalRecord).where(
                Layer3ProposalRecord.proposal_id == proposal_id
            )
        )
        if proposal_record is None:
            raise Layer3PersistenceError("cannot submit an unknown proposal")
        existing = session.scalar(
            select(Layer3OrderLifecycleRecord).where(
                Layer3OrderLifecycleRecord.client_order_id == client_order_id
            )
        )
        if existing is None:
            existing_risk_authorization = session.scalar(
                select(Layer3OrderLifecycleRecord).where(
                    Layer3OrderLifecycleRecord.risk_authorization_id
                    == risk_authorization_id
                )
            )
            if existing_risk_authorization is not None:
                raise Layer3PersistenceConflict(
                    "risk authorization receipt has already been consumed"
                )
            existing_proposal_order = session.scalar(
                select(Layer3OrderLifecycleRecord).where(
                    Layer3OrderLifecycleRecord.proposal_id == proposal_id
                )
            )
            if existing_proposal_order is not None:
                raise Layer3PersistenceConflict(
                    "a lifecycle already exists for this proposal"
                )
        if existing is not None:
            lifecycle = _lifecycle_from_record(existing)
            if (
                lifecycle.proposal_id != proposal_id
                or lifecycle.requested_quantity != authorized_quantity
                or lifecycle.risk_authorization_id != risk_authorization_id
                or lifecycle.risk_authorization_sha256 != risk_authorization_sha256
            ):
                raise Layer3PersistenceConflict(
                    "client order identity already exists with different authorization"
                )
            return lifecycle
        proposal = Layer3LimitOrderProposal.model_validate(
            json.loads(proposal_record.payload_json)
        )
        if (
            submitted_at_utc.tzinfo is None
            or submitted_at_utc.utcoffset() is None
            or submitted_at_utc.astimezone(UTC) >= proposal.expires_at_utc
            or submitted_at_utc.astimezone(UTC) >= proposal.session_close_at_utc
        ):
            raise Layer3PersistenceError(
                "proposal is expired or outside its intraday session"
            )
        lifecycle = OrderLifecycle.submitted(
            client_order_id=client_order_id,
            proposal=proposal,
            authorized_quantity=authorized_quantity,
            risk_authorization_id=risk_authorization_id,
            risk_authorization_sha256=risk_authorization_sha256,
            submitted_at_utc=submitted_at_utc,
        )
        record = Layer3OrderLifecycleRecord(
            client_order_id=lifecycle.client_order_id,
            proposal_id=lifecycle.proposal_id,
            risk_authorization_id=lifecycle.risk_authorization_id,
            risk_authorization_sha256=lifecycle.risk_authorization_sha256,
            requested_quantity=str(lifecycle.requested_quantity),
            filled_quantity=str(lifecycle.filled_quantity),
            average_fill_price=None,
            status=lifecycle.status.value,
            execution_ids_json="[]",
            updated_at_utc=lifecycle.updated_at_utc.isoformat(),
            version=0,
        )
        session.add(record)
        session.flush()
        return lifecycle

    @staticmethod
    def _save_lifecycle(
        session,
        record: Layer3OrderLifecycleRecord,
        lifecycle: OrderLifecycle,
    ) -> None:
        result = session.execute(
            update(Layer3OrderLifecycleRecord)
            .where(
                Layer3OrderLifecycleRecord.client_order_id == record.client_order_id,
                Layer3OrderLifecycleRecord.version == record.version,
            )
            .values(
                filled_quantity=str(lifecycle.filled_quantity),
                average_fill_price=(
                    str(lifecycle.average_fill_price)
                    if lifecycle.average_fill_price is not None
                    else None
                ),
                status=lifecycle.status.value,
                execution_ids_json=json.dumps(
                    sorted(lifecycle.execution_ids),
                    separators=(",", ":"),
                ),
                updated_at_utc=lifecycle.updated_at_utc.isoformat(),
                version=record.version + 1,
            )
        )
        if result.rowcount != 1:
            raise Layer3PersistenceConflict(
                "concurrent order lifecycle update; reload and retry the event"
            )

    def apply_fill(
        self,
        client_order_id: str,
        fill: ExecutionFill,
    ) -> OrderLifecycle:
        if not isinstance(fill, ExecutionFill):
            raise TypeError("fill must be ExecutionFill")
        try:
            with self.store.session() as session:
                record = session.scalar(
                    select(Layer3OrderLifecycleRecord)
                    .where(Layer3OrderLifecycleRecord.client_order_id == client_order_id)
                    .with_for_update()
                )
                if record is None:
                    raise Layer3PersistenceError("unknown client order")
                duplicate = session.scalar(
                    select(Layer3ExecutionFillRecord).where(
                        Layer3ExecutionFillRecord.execution_id == fill.execution_id
                    )
                )
                if duplicate is not None:
                    if (
                        duplicate.client_order_id != client_order_id
                        or duplicate.quantity != str(fill.quantity)
                        or duplicate.price != str(fill.price)
                        or duplicate.executed_at_utc != fill.executed_at_utc.isoformat()
                    ):
                        raise Layer3PersistenceConflict(
                            "execution id was reused with different fill content"
                        )
                    return _lifecycle_from_record(record)
                lifecycle = _lifecycle_from_record(record)
                updated = lifecycle.apply_fill(fill)
                session.add(
                    Layer3ExecutionFillRecord(
                        execution_id=fill.execution_id,
                        client_order_id=client_order_id,
                        quantity=str(fill.quantity),
                        price=str(fill.price),
                        executed_at_utc=fill.executed_at_utc.isoformat(),
                    )
                )
                self._save_lifecycle(session, record, updated)
                session.flush()
                return updated
        except IntegrityError:
            with self.store.session() as session:
                record = session.scalar(
                    select(Layer3OrderLifecycleRecord).where(
                        Layer3OrderLifecycleRecord.client_order_id == client_order_id
                    )
                )
                duplicate = session.scalar(
                    select(Layer3ExecutionFillRecord).where(
                        Layer3ExecutionFillRecord.execution_id == fill.execution_id
                    )
                )
                if record is None or duplicate is None:
                    raise
                if (
                    duplicate.client_order_id != client_order_id
                    or duplicate.quantity != str(fill.quantity)
                    or duplicate.price != str(fill.price)
                    or duplicate.executed_at_utc != fill.executed_at_utc.isoformat()
                ):
                    raise Layer3PersistenceConflict(
                        "concurrent execution id conflict"
                    )
                return _lifecycle_from_record(record)

    def _transition(self, client_order_id: str, transition) -> OrderLifecycle:
        with self.store.session() as session:
            record = session.scalar(
                select(Layer3OrderLifecycleRecord)
                .where(Layer3OrderLifecycleRecord.client_order_id == client_order_id)
                .with_for_update()
            )
            if record is None:
                raise Layer3PersistenceError("unknown client order")
            lifecycle = _lifecycle_from_record(record)
            updated = transition(lifecycle)
            if updated is not lifecycle:
                self._save_lifecycle(session, record, updated)
                session.flush()
            return updated

    def request_cancel(self, client_order_id: str, *, requested_at_utc) -> OrderLifecycle:
        return self._transition(
            client_order_id,
            lambda lifecycle: lifecycle.request_cancel(
                requested_at_utc=requested_at_utc
            ),
        )

    def confirm_cancel(self, client_order_id: str, *, confirmed_at_utc) -> OrderLifecycle:
        return self._transition(
            client_order_id,
            lambda lifecycle: lifecycle.confirm_cancel(
                confirmed_at_utc=confirmed_at_utc
            ),
        )

    def mark_submitted(self, client_order_id: str, *, submitted_at_utc) -> OrderLifecycle:
        """Record an authoritative broker acknowledgement for a queued submission."""
        return self._transition(
            client_order_id,
            lambda lifecycle: lifecycle.mark_submitted(
                submitted_at_utc=submitted_at_utc
            ),
        )

    def mark_submission_unknown(
        self,
        client_order_id: str,
        *,
        observed_at_utc,
    ) -> OrderLifecycle:
        """Fail closed when submission outcome is ambiguous pending reconciliation."""
        return self._transition(
            client_order_id,
            lambda lifecycle: lifecycle.mark_submission_unknown(
                observed_at_utc=observed_at_utc
            ),
        )

    def mark_expired(self, client_order_id: str, *, expired_at_utc) -> OrderLifecycle:
        return self._transition(
            client_order_id,
            lambda lifecycle: lifecycle.mark_expired(expired_at_utc=expired_at_utc),
        )

    def mark_rejected(self, client_order_id: str, *, rejected_at_utc) -> OrderLifecycle:
        return self._transition(
            client_order_id,
            lambda lifecycle: lifecycle.mark_rejected(rejected_at_utc=rejected_at_utc),
        )

    def get_history(
        self,
        symbol: str,
        source: str,
        *,
        limit: int = 100,
    ) -> list[Layer3LimitOrderProposal]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 10_000:
            raise ValueError("limit must be an integer between 1 and 10000")
        normalized_symbol = symbol.strip().upper()
        normalized_source = source.strip()
        with self.store.session() as session:
            records = session.scalars(
                select(Layer3ProposalRecord)
                .where(
                    Layer3ProposalRecord.symbol == normalized_symbol,
                    Layer3ProposalRecord.source == normalized_source,
                )
                .order_by(
                    Layer3ProposalRecord.reference_time_utc.desc(),
                    Layer3ProposalRecord.id.desc(),
                )
                .limit(limit)
            ).all()
            return [
                Layer3LimitOrderProposal.model_validate(json.loads(item.payload_json))
                for item in reversed(records)
            ]

    def get_order(self, client_order_id: str) -> OrderLifecycle | None:
        with self.store.session() as session:
            record = session.scalar(
                select(Layer3OrderLifecycleRecord).where(
                    Layer3OrderLifecycleRecord.client_order_id == client_order_id
                )
            )
            return _lifecycle_from_record(record) if record is not None else None
