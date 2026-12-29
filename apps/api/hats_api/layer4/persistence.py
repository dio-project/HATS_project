"""Durable one-time Layer 4 risk authorization receipts."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime

from sqlalchemy import Index, Integer, String, Text, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Mapped, Session, mapped_column

from hats_api.layer4.contracts import (
    Layer4RiskAuthorization,
    ManualBlackoutConfiguration,
)
from hats_api.storage import Base, ConfigStore


class Layer4RiskPersistenceError(RuntimeError):
    """Base class for risk receipt persistence failures."""


class Layer4RiskPersistenceConflict(Layer4RiskPersistenceError):
    """Receipt identity, digest, or one-time consumption conflicted."""


class Layer4RiskAuthorizationRecord(Base):
    __tablename__ = "layer4_risk_authorizations"

    authorization_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    authorization_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    proposal_id: Mapped[str] = mapped_column(String(64), nullable=False)
    account_id: Mapped[str] = mapped_column(String(128), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    issued_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    expires_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)
    consumed_at_utc: Mapped[str | None] = mapped_column(String(40), nullable=True)
    consumed_by_order_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=0)


class Layer4BlackoutConfigurationRecord(Base):
    __tablename__ = "layer4_manual_blackout_configurations"
    __table_args__ = (
        Index(
            "ix_layer4_manual_blackout_configurations_updated",
            "updated_at_utc",
        ),
    )

    version: Mapped[int] = mapped_column(Integer, primary_key=True)
    config_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at_utc: Mapped[str] = mapped_column(String(40), nullable=False)


def _verify_authorization(authorization: Layer4RiskAuthorization) -> None:
    payload = authorization.model_dump(mode="json")
    claimed_digest = payload.pop("authorization_sha256")
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    expected_digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if claimed_digest != expected_digest:
        raise Layer4RiskPersistenceConflict(
            "risk authorization digest does not match its immutable payload"
        )


def _verify_record_binding(
    record: Layer4RiskAuthorizationRecord,
    authorization: Layer4RiskAuthorization,
) -> None:
    if (
        authorization.authorization_id != record.authorization_id
        or authorization.proposal_id != record.proposal_id
        or authorization.account_id != record.account_id
        or authorization.issued_at_utc.isoformat() != record.issued_at_utc
        or authorization.expires_at_utc.isoformat() != record.expires_at_utc
    ):
        raise Layer4RiskPersistenceConflict(
            "risk authorization row metadata does not match its immutable receipt"
        )


def _serialize(
    authorization: Layer4RiskAuthorization,
) -> tuple[str, str]:
    payload = json.dumps(
        authorization.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return payload, hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Layer4RiskStore:
    """Persist receipts and atomically consume each receipt at most once."""

    def __init__(self, store: ConfigStore) -> None:
        if not isinstance(store, ConfigStore):
            raise TypeError("store must be ConfigStore")
        self.store = store
        Base.metadata.create_all(self.store.engine)

    def persist_authorization(
        self,
        authorization: Layer4RiskAuthorization,
    ) -> str:
        if not isinstance(authorization, Layer4RiskAuthorization):
            raise TypeError("authorization must be Layer4RiskAuthorization")
        _verify_authorization(authorization)
        payload, _ = _serialize(authorization)
        try:
            with self.store.session() as session:
                existing = session.get(
                    Layer4RiskAuthorizationRecord,
                    authorization.authorization_id,
                )
                if existing is not None:
                    if (
                        existing.authorization_sha256 != authorization.authorization_sha256
                        or existing.payload_json != payload
                    ):
                        raise Layer4RiskPersistenceConflict(
                            "authorization ID already exists with different receipt content"
                        )
                    return "existing"
                session.add(
                    Layer4RiskAuthorizationRecord(
                        authorization_id=authorization.authorization_id,
                        authorization_sha256=authorization.authorization_sha256,
                        proposal_id=authorization.proposal_id,
                        account_id=authorization.account_id,
                        payload_json=payload,
                        issued_at_utc=authorization.issued_at_utc.isoformat(),
                        expires_at_utc=authorization.expires_at_utc.isoformat(),
                        consumed_at_utc=None,
                        consumed_by_order_id=None,
                        version=0,
                    )
                )
                session.flush()
                return "stored"
        except IntegrityError:
            with self.store.session() as session:
                existing = session.get(
                    Layer4RiskAuthorizationRecord,
                    authorization.authorization_id,
                )
                if existing is None:
                    raise
                if (
                    existing.authorization_sha256 != authorization.authorization_sha256
                    or existing.payload_json != payload
                ):
                    raise Layer4RiskPersistenceConflict(
                        "concurrent authorization ID conflict"
                    )
                return "existing"

    def get_authorization(
        self,
        authorization_id: str,
    ) -> Layer4RiskAuthorization | None:
        with self.store.session() as session:
            record = session.get(Layer4RiskAuthorizationRecord, authorization_id)
            if record is None:
                return None
            authorization = Layer4RiskAuthorization.model_validate(
                json.loads(record.payload_json)
            )
            _verify_authorization(authorization)
            _verify_record_binding(record, authorization)
            if authorization.authorization_sha256 != record.authorization_sha256:
                raise Layer4RiskPersistenceConflict(
                    "risk authorization database digest does not match receipt payload"
                )
            return authorization

    def consume_authorization(
        self,
        authorization_id: str,
        authorization_sha256: str,
        *,
        client_order_id: str,
        consumed_at_utc: datetime,
    ) -> Layer4RiskAuthorization:
        with self.store.session() as session:
            return self.consume_authorization_in_session(
                session,
                authorization_id,
                authorization_sha256,
                client_order_id=client_order_id,
                consumed_at_utc=consumed_at_utc,
            )

    def consume_authorization_in_session(
        self,
        session: Session,
        authorization_id: str,
        authorization_sha256: str,
        *,
        client_order_id: str,
        consumed_at_utc: datetime,
    ) -> Layer4RiskAuthorization:
        """Consume a receipt inside the caller's transaction."""
        if not isinstance(session, Session):
            raise TypeError("session must be a SQLAlchemy Session")
        if session.get_bind() is not self.store.engine:
            raise ValueError("session must use this Layer 4 store's database engine")
        if consumed_at_utc.tzinfo is None or consumed_at_utc.utcoffset() is None:
            raise ValueError("consumed_at_utc must be timezone-aware")
        if (
            not isinstance(client_order_id, str)
            or not client_order_id.strip()
            or len(client_order_id) > 128
        ):
            raise ValueError("client_order_id must contain 1 to 128 characters")
        if not re.fullmatch(r"[0-9a-f]{32}", authorization_id):
            raise ValueError("authorization_id must be a 32-character lowercase hex ID")
        if not re.fullmatch(r"[0-9a-f]{64}", authorization_sha256):
            raise ValueError("authorization_sha256 must be a 64-character lowercase hex digest")
        now = consumed_at_utc.astimezone(UTC)
        record = session.scalar(
            select(Layer4RiskAuthorizationRecord)
            .where(Layer4RiskAuthorizationRecord.authorization_id == authorization_id)
            .with_for_update()
        )
        if record is None:
            raise Layer4RiskPersistenceError("unknown risk authorization")
        if record.authorization_sha256 != authorization_sha256:
            raise Layer4RiskPersistenceConflict("risk authorization digest mismatch")
        stored_authorization = Layer4RiskAuthorization.model_validate(
            json.loads(record.payload_json)
        )
        _verify_authorization(stored_authorization)
        _verify_record_binding(record, stored_authorization)
        if stored_authorization.authorization_sha256 != record.authorization_sha256:
            raise Layer4RiskPersistenceConflict(
                "risk authorization database digest does not match receipt payload"
            )
        if now < stored_authorization.issued_at_utc:
            raise Layer4RiskPersistenceError("risk authorization is not yet valid")
        if record.consumed_at_utc is not None:
            if record.consumed_by_order_id == client_order_id:
                return stored_authorization
            raise Layer4RiskPersistenceConflict("risk authorization already consumed")
        if now >= stored_authorization.expires_at_utc:
            raise Layer4RiskPersistenceError("risk authorization has expired")
        result = session.execute(
            update(Layer4RiskAuthorizationRecord)
            .where(
                Layer4RiskAuthorizationRecord.authorization_id == authorization_id,
                Layer4RiskAuthorizationRecord.version == record.version,
                Layer4RiskAuthorizationRecord.consumed_at_utc.is_(None),
            )
            .values(
                consumed_at_utc=now.isoformat(),
                consumed_by_order_id=client_order_id,
                version=record.version + 1,
            )
        )
        if result.rowcount != 1:
            raise Layer4RiskPersistenceConflict(
                "concurrent risk authorization consumption; reload and retry"
            )
        session.flush()
        return stored_authorization

    def persist_blackout_configuration(
        self,
        configuration: ManualBlackoutConfiguration,
    ) -> str:
        if not isinstance(configuration, ManualBlackoutConfiguration):
            raise TypeError("configuration must be ManualBlackoutConfiguration")
        payload = json.dumps(
            configuration.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        try:
            with self.store.session() as session:
                existing = session.get(
                    Layer4BlackoutConfigurationRecord,
                    configuration.version,
                )
                if existing is not None:
                    if (
                        existing.config_sha256 != configuration.sha256
                        or existing.payload_json != payload
                    ):
                        raise Layer4RiskPersistenceConflict(
                            "blackout configuration version already exists with different content"
                        )
                    return "existing"
                latest_version = session.scalar(
                    select(Layer4BlackoutConfigurationRecord.version)
                    .order_by(Layer4BlackoutConfigurationRecord.version.desc())
                    .limit(1)
                )
                if latest_version is not None and configuration.version <= latest_version:
                    raise Layer4RiskPersistenceConflict(
                        "blackout configuration version must increase monotonically"
                    )
                session.add(
                    Layer4BlackoutConfigurationRecord(
                        version=configuration.version,
                        config_sha256=configuration.sha256,
                        payload_json=payload,
                        updated_at_utc=configuration.updated_at_utc.isoformat(),
                    )
                )
                session.flush()
                return "stored"
        except IntegrityError:
            with self.store.session() as session:
                existing = session.get(
                    Layer4BlackoutConfigurationRecord,
                    configuration.version,
                )
                if existing is None:
                    raise
                if (
                    existing.config_sha256 != configuration.sha256
                    or existing.payload_json != payload
                ):
                    raise Layer4RiskPersistenceConflict(
                        "concurrent blackout configuration version conflict"
                    )
                return "existing"

    def get_blackout_configuration(
        self,
        version: int | None = None,
    ) -> ManualBlackoutConfiguration | None:
        with self.store.session() as session:
            if version is None:
                record = session.scalar(
                    select(Layer4BlackoutConfigurationRecord)
                    .order_by(Layer4BlackoutConfigurationRecord.version.desc())
                    .limit(1)
                )
            else:
                record = session.get(Layer4BlackoutConfigurationRecord, version)
            if record is None:
                return None
            configuration = ManualBlackoutConfiguration.model_validate(
                json.loads(record.payload_json)
            )
            if (
                configuration.sha256 != record.config_sha256
                or configuration.version != record.version
                or configuration.updated_at_utc.isoformat() != record.updated_at_utc
            ):
                raise Layer4RiskPersistenceConflict(
                    "persisted blackout configuration digest or metadata mismatch"
                )
            return configuration

    def is_consumed(self, authorization_id: str) -> bool:
        with self.store.session() as session:
            record = session.get(Layer4RiskAuthorizationRecord, authorization_id)
            if record is None:
                raise Layer4RiskPersistenceError("unknown risk authorization")
            return record.consumed_at_utc is not None
