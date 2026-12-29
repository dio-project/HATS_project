"""Trusted orchestration between Layer 4 authorization and the Layer 3 OMS state."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime

from hats_api.layer3.contracts import Layer3LimitOrderProposal
from hats_api.layer3.lifecycle import OrderLifecycle
from hats_api.layer3.persistence import Layer3Store
from hats_api.layer4.contracts import (
    ManualBlackoutConfiguration,
    RiskAccountSnapshot,
    RiskInstrumentMetadata,
    RiskMarketSnapshot,
)
from hats_api.layer4.engine import Layer4RiskDecision, Layer4RiskEngine
from hats_api.layer4.intraday_close import TradingSessionWindow
from hats_api.layer4.persistence import Layer4RiskStore


class Layer4OrderAuthorizationError(RuntimeError):
    """Trusted inputs or persisted authorization could not be reconciled."""


@dataclass(frozen=True, slots=True)
class Layer4AuthorizationResult:
    decision: Layer4RiskDecision
    persistence_status: str | None


def _proposal_digest(proposal: Layer3LimitOrderProposal) -> str:
    payload = json.dumps(
        proposal.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


class Layer4OrderAuthorizationService:
    """Authorize immutable Layer 3 proposals and gate OMS lifecycle creation.

    Broker snapshots, instrument metadata and session windows must come from
    trusted broker adapters. This service never accepts client-supplied broker
    state and never submits, amends or cancels broker orders.
    """

    def __init__(
        self,
        engine: Layer4RiskEngine,
        risk_store: Layer4RiskStore,
        layer3_store: Layer3Store,
    ) -> None:
        if not isinstance(engine, Layer4RiskEngine):
            raise TypeError("engine must be Layer4RiskEngine")
        if not isinstance(risk_store, Layer4RiskStore):
            raise TypeError("risk_store must be Layer4RiskStore")
        if not isinstance(layer3_store, Layer3Store):
            raise TypeError("layer3_store must be Layer3Store")
        if risk_store.store is not layer3_store.store:
            raise ValueError("Layer 3 and Layer 4 stores must share one ConfigStore")
        self.engine = engine
        self.risk_store = risk_store
        self.layer3_store = layer3_store

    def authorize_proposal(
        self,
        proposal_id: str,
        account: RiskAccountSnapshot,
        instrument: RiskInstrumentMetadata,
        market: RiskMarketSnapshot,
        *,
        session: TradingSessionWindow | None,
        blackout_configuration: ManualBlackoutConfiguration | None,
        now_utc: datetime,
    ) -> Layer4AuthorizationResult:
        proposal = self.layer3_store.get_proposal(proposal_id)
        if proposal is None:
            raise Layer4OrderAuthorizationError("cannot authorize an unknown Layer 3 proposal")
        if (
            blackout_configuration is not None
            and not isinstance(blackout_configuration, ManualBlackoutConfiguration)
        ):
            raise TypeError(
                "blackout_configuration must be ManualBlackoutConfiguration or None"
            )
        persisted_blackout = self.risk_store.get_blackout_configuration()
        if persisted_blackout is None:
            effective_blackout = None
        elif (
            blackout_configuration is not None
            and (
                blackout_configuration.version != persisted_blackout.version
                or blackout_configuration.sha256 != persisted_blackout.sha256
            )
        ):
            return Layer4AuthorizationResult(
                Layer4RiskDecision(None, ("manual_blackout_configuration_mismatch",)),
                None,
            )
        else:
            effective_blackout = persisted_blackout
        decision = self.engine.authorize(
            proposal,
            account,
            instrument,
            market,
            session=session,
            blackout_configuration=effective_blackout,
            now_utc=now_utc,
        )
        if not decision.authorized:
            return Layer4AuthorizationResult(decision, None)
        authorization = decision.authorization
        if authorization is None:
            raise Layer4OrderAuthorizationError(
                "risk engine returned authorized without an authorization receipt"
            )
        status = self.risk_store.persist_authorization(authorization)
        return Layer4AuthorizationResult(decision, status)

    def create_submitted_order(
        self,
        authorization_id: str,
        authorization_sha256: str,
        *,
        client_order_id: str,
        submitted_at_utc: datetime,
    ) -> OrderLifecycle:
        submitted_at = _utc(submitted_at_utc, "submitted_at_utc")
        authorization = self.risk_store.get_authorization(authorization_id)
        if authorization is None:
            raise Layer4OrderAuthorizationError("unknown Layer 4 authorization receipt")
        if authorization.authorization_sha256 != authorization_sha256:
            raise Layer4OrderAuthorizationError("risk authorization digest mismatch")
        existing_order = self.layer3_store.get_order(client_order_id)
        if existing_order is not None:
            if (
                existing_order.proposal_id != authorization.proposal_id
                or existing_order.risk_authorization_id != authorization.authorization_id
                or existing_order.risk_authorization_sha256
                != authorization.authorization_sha256
                or existing_order.requested_quantity != authorization.authorized_quantity
            ):
                raise Layer4OrderAuthorizationError(
                    "client order ID already exists with different authorization content"
                )
            return existing_order
        if submitted_at >= authorization.expires_at_utc:
            raise Layer4OrderAuthorizationError("risk authorization has expired")
        proposal = self.layer3_store.get_proposal(authorization.proposal_id)
        if proposal is None:
            raise Layer4OrderAuthorizationError(
                "authorization references a missing Layer 3 proposal"
            )
        if _proposal_digest(proposal) != authorization.proposal_sha256:
            raise Layer4OrderAuthorizationError(
                "persisted Layer 3 proposal does not match the authorized proposal digest"
            )
        if (
            proposal.symbol != authorization.symbol
            or proposal.source != authorization.source
            or proposal.side != authorization.side
            or proposal.limit_price != authorization.entry_price
        ):
            raise Layer4OrderAuthorizationError(
                "authorization fields do not match the persisted Layer 3 proposal"
            )

        with self.layer3_store.store.session() as db_session:
            consumed = self.risk_store.consume_authorization_in_session(
                db_session,
                authorization_id,
                authorization_sha256,
                client_order_id=client_order_id,
                consumed_at_utc=submitted_at,
            )
            if consumed != authorization:
                raise Layer4OrderAuthorizationError(
                    "consumed authorization receipt changed during OMS handoff"
                )
            return self.layer3_store._create_authorized_order_in_session(
                db_session,
                client_order_id=client_order_id,
                proposal_id=authorization.proposal_id,
                authorized_quantity=authorization.authorized_quantity,
                risk_authorization_id=authorization.authorization_id,
                risk_authorization_sha256=authorization.authorization_sha256,
                submitted_at_utc=submitted_at,
            )
