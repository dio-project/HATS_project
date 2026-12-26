"""Deterministic intraday session-close guardrail for Layer 4."""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum


class IntradayGuardError(ValueError):
    """Raised when broker session or account-state inputs are invalid."""


class AccountStateStatus(StrEnum):
    RECONCILED = "reconciled"
    UNKNOWN = "unknown"
    MISMATCH = "mismatch"


class PendingOrderRole(StrEnum):
    ENTRY = "entry"
    EXIT = "exit"
    PROTECTIVE_STOP = "protective_stop"
    TAKE_PROFIT = "take_profit"


class IntradayCloseStatus(StrEnum):
    NORMAL = "normal"
    OUTSIDE_SESSION = "outside_session"
    PRE_CLOSE_CUTOFF = "pre_close_cutoff"
    CLOSE_REQUIRED = "close_required"
    SESSION_CLOSED = "session_closed"
    CLOSE_UNCONFIRMED = "close_unconfirmed"
    SCHEDULE_UNAVAILABLE = "schedule_unavailable"
    ACCOUNT_STATE_UNRECONCILED = "account_state_unreconciled"
    CARRIED_POSITION = "carried_position"
    SESSION_WINDOW_TOO_SHORT = "session_window_too_short"


class IntradayEscalation(StrEnum):
    NONE = "none"
    SESSION_SCHEDULE_UNAVAILABLE = "session_schedule_unavailable"
    ACCOUNT_STATE_UNRECONCILED = "account_state_unreconciled"
    POSITION_CARRIED_IN = "position_carried_in"
    POSITION_OPEN_AT_SESSION_CLOSE = "position_open_at_session_close"
    SESSION_WINDOW_TOO_SHORT = "session_window_too_short"


@dataclass(frozen=True, slots=True)
class TradingSessionWindow:
    """Exact broker/instrument session interval supplied by the schedule adapter.

    The supplied interval must represent one broker trading day, not a weekly
    or continuously open market window. The schedule adapter owns timezone,
    DST, weekend, holiday, and maintenance-break interpretation. The guard
    consumes UTC boundaries only.
    """

    symbol: str
    session_id: str
    schedule_version: str
    session_open_utc: datetime
    session_close_utc: datetime

    def __post_init__(self) -> None:
        symbol = _normalize_symbol(self.symbol)
        object.__setattr__(self, "symbol", symbol)
        for field in ("session_id", "schedule_version"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise IntradayGuardError(f"{field} must be a non-empty string")
            object.__setattr__(self, field, value.strip())
        open_time = _utc(self.session_open_utc, "session open")
        close_time = _utc(self.session_close_utc, "session close")
        if close_time <= open_time:
            raise IntradayGuardError("session close must follow session open")
        object.__setattr__(self, "session_open_utc", open_time)
        object.__setattr__(self, "session_close_utc", close_time)


@dataclass(frozen=True, slots=True)
class OpenPosition:
    position_id: str
    symbol: str
    opened_at_utc: datetime
    quantity: Decimal

    def __post_init__(self) -> None:
        if not isinstance(self.position_id, str) or not self.position_id.strip():
            raise IntradayGuardError("position_id must be non-empty")
        object.__setattr__(self, "position_id", self.position_id.strip())
        object.__setattr__(self, "symbol", _normalize_symbol(self.symbol))
        object.__setattr__(
            self,
            "opened_at_utc",
            _utc(self.opened_at_utc, "position open time"),
        )
        if (
            isinstance(self.quantity, (bool, float))
            or not isinstance(self.quantity, Decimal)
            or not self.quantity.is_finite()
            or self.quantity <= 0
        ):
            raise IntradayGuardError("position quantity must be a finite positive Decimal")


@dataclass(frozen=True, slots=True)
class PendingOrder:
    order_id: str
    symbol: str
    role: PendingOrderRole
    submitted_at_utc: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.order_id, str) or not self.order_id.strip():
            raise IntradayGuardError("order_id must be non-empty")
        object.__setattr__(self, "order_id", self.order_id.strip())
        object.__setattr__(self, "symbol", _normalize_symbol(self.symbol))
        if not isinstance(self.role, PendingOrderRole):
            raise IntradayGuardError("role must be a PendingOrderRole")
        object.__setattr__(
            self,
            "submitted_at_utc",
            _utc(self.submitted_at_utc, "order submission time"),
        )


@dataclass(frozen=True, slots=True)
class IntradayClosePolicy:
    """No-overnight policy; new entries stop 90 minutes before session close."""

    preclose_cutoff: timedelta = timedelta(minutes=90)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.preclose_cutoff, timedelta)
            or self.preclose_cutoff <= timedelta(0)
        ):
            raise IntradayGuardError("preclose_cutoff must be a positive timedelta")


@dataclass(frozen=True, slots=True)
class IntradayCloseDecision:
    status: IntradayCloseStatus
    block_new_entries: bool
    cancel_pending_entry_ids: tuple[str, ...]
    close_position_ids: tuple[str, ...]
    reconcile_required: bool
    close_deadline_utc: datetime | None
    escalation: IntradayEscalation
    reason: str


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise IntradayGuardError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _normalize_symbol(value: str) -> str:
    if not isinstance(value, str):
        raise IntradayGuardError("symbol must be a string")
    normalized = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized):
        raise IntradayGuardError("symbol must be a normalized instrument identifier")
    return normalized


def _validate_account_snapshot(
    symbol: str,
    now: datetime,
    positions: Sequence[OpenPosition],
    pending_orders: Sequence[PendingOrder],
) -> tuple[tuple[OpenPosition, ...], tuple[PendingOrder, ...]]:
    try:
        position_tuple = tuple(positions)
        order_tuple = tuple(pending_orders)
    except TypeError as exc:
        raise IntradayGuardError(
            "positions and pending_orders must be iterable snapshots"
        ) from exc
    if any(not isinstance(item, OpenPosition) for item in position_tuple):
        raise IntradayGuardError("positions must contain OpenPosition instances")
    if any(not isinstance(item, PendingOrder) for item in order_tuple):
        raise IntradayGuardError("pending orders must contain PendingOrder instances")
    position_ids = [item.position_id for item in position_tuple]
    order_ids = [item.order_id for item in order_tuple]
    if len(position_ids) != len(set(position_ids)):
        raise IntradayGuardError("position IDs must be unique")
    if len(order_ids) != len(set(order_ids)):
        raise IntradayGuardError("pending order IDs must be unique")
    for position in position_tuple:
        if position.symbol != symbol:
            raise IntradayGuardError("position symbol does not match guard symbol")
        if position.opened_at_utc > now:
            raise IntradayGuardError("position open time cannot be in the future")
    for order in order_tuple:
        if order.symbol != symbol:
            raise IntradayGuardError("pending order symbol does not match guard symbol")
        if order.submitted_at_utc > now:
            raise IntradayGuardError("order submission time cannot be in the future")
    return position_tuple, order_tuple


def evaluate_intraday_close(
    *,
    symbol: str,
    now_utc: datetime,
    session: TradingSessionWindow | None,
    positions: Sequence[OpenPosition],
    pending_orders: Sequence[PendingOrder],
    account_state: AccountStateStatus,
    policy: IntradayClosePolicy = IntradayClosePolicy(),
) -> IntradayCloseDecision:
    """Apply the mandatory no-overnight rule without relying on ML outputs.

    The function emits semantic close intents, not broker orders. It never
    selects an exit order type or silently falls back to a market order.
    """
    normalized_symbol = _normalize_symbol(symbol)
    now = _utc(now_utc, "evaluation time")
    if not isinstance(account_state, AccountStateStatus):
        raise IntradayGuardError("account_state must be an AccountStateStatus")
    if not isinstance(policy, IntradayClosePolicy):
        raise IntradayGuardError("policy must be an IntradayClosePolicy")

    position_tuple, order_tuple = _validate_account_snapshot(
        normalized_symbol,
        now,
        positions,
        pending_orders,
    )
    entry_order_ids = tuple(
        sorted(
            order.order_id
            for order in order_tuple
            if order.role is PendingOrderRole.ENTRY
        )
    )
    position_ids = tuple(sorted(position.position_id for position in position_tuple))

    if account_state is not AccountStateStatus.RECONCILED:
        return IntradayCloseDecision(
            status=IntradayCloseStatus.ACCOUNT_STATE_UNRECONCILED,
            block_new_entries=True,
            cancel_pending_entry_ids=(),
            close_position_ids=(),
            reconcile_required=True,
            close_deadline_utc=None,
            escalation=IntradayEscalation.ACCOUNT_STATE_UNRECONCILED,
            reason="Broker positions and orders are not fully reconciled.",
        )

    if session is not None and not isinstance(session, TradingSessionWindow):
        raise IntradayGuardError("session must be a TradingSessionWindow or None")
    if session is not None and session.symbol != normalized_symbol:
        raise IntradayGuardError("session symbol does not match guard symbol")

    if session is None:
        return IntradayCloseDecision(
            status=IntradayCloseStatus.SCHEDULE_UNAVAILABLE,
            block_new_entries=True,
            cancel_pending_entry_ids=entry_order_ids,
            close_position_ids=position_ids,
            reconcile_required=False,
            close_deadline_utc=now if position_ids else None,
            escalation=IntradayEscalation.SESSION_SCHEDULE_UNAVAILABLE,
            reason="Session schedule is unavailable; entries are blocked and open positions require immediate closure.",
        )

    cutoff = session.session_close_utc - policy.preclose_cutoff
    if cutoff <= session.session_open_utc:
        return IntradayCloseDecision(
            status=IntradayCloseStatus.SESSION_WINDOW_TOO_SHORT,
            block_new_entries=True,
            cancel_pending_entry_ids=entry_order_ids,
            close_position_ids=position_ids,
            reconcile_required=False,
            close_deadline_utc=session.session_close_utc if position_ids else None,
            escalation=IntradayEscalation.SESSION_WINDOW_TOO_SHORT,
            reason="Session duration does not exceed the mandatory pre-close cutoff.",
        )

    carried_positions = tuple(
        position
        for position in position_tuple
        if position.opened_at_utc < session.session_open_utc
    )
    if carried_positions:
        return IntradayCloseDecision(
            status=IntradayCloseStatus.CARRIED_POSITION,
            block_new_entries=True,
            cancel_pending_entry_ids=entry_order_ids,
            close_position_ids=position_ids,
            reconcile_required=False,
            close_deadline_utc=now,
            escalation=IntradayEscalation.POSITION_CARRIED_IN,
            reason="A position predates the current trading session and must be closed immediately.",
        )

    if now < session.session_open_utc:
        return IntradayCloseDecision(
            status=IntradayCloseStatus.OUTSIDE_SESSION,
            block_new_entries=True,
            cancel_pending_entry_ids=entry_order_ids,
            close_position_ids=(),
            reconcile_required=False,
            close_deadline_utc=None,
            escalation=IntradayEscalation.NONE,
            reason="Trading session has not opened.",
        )

    if now >= session.session_close_utc:
        return IntradayCloseDecision(
            status=(
                IntradayCloseStatus.CLOSE_UNCONFIRMED
                if position_ids
                else IntradayCloseStatus.SESSION_CLOSED
            ),
            block_new_entries=True,
            cancel_pending_entry_ids=entry_order_ids,
            close_position_ids=position_ids,
            reconcile_required=False,
            close_deadline_utc=session.session_close_utc if position_ids else None,
            escalation=(
                IntradayEscalation.POSITION_OPEN_AT_SESSION_CLOSE
                if position_ids
                else IntradayEscalation.NONE
            ),
            reason=(
                "Open position remains at session close; immediate escalation is required."
                if position_ids
                else "Trading session is closed and the account is flat."
            ),
        )

    if now >= cutoff:
        return IntradayCloseDecision(
            status=(
                IntradayCloseStatus.CLOSE_REQUIRED
                if position_ids
                else IntradayCloseStatus.PRE_CLOSE_CUTOFF
            ),
            block_new_entries=True,
            cancel_pending_entry_ids=entry_order_ids,
            close_position_ids=position_ids,
            reconcile_required=False,
            close_deadline_utc=session.session_close_utc if position_ids else None,
            escalation=IntradayEscalation.NONE,
            reason=(
                "Pre-close cutoff reached; cancel entries and close every open position."
                if position_ids
                else "Pre-close cutoff reached; no new entries are permitted."
            ),
        )

    return IntradayCloseDecision(
        status=IntradayCloseStatus.NORMAL,
        block_new_entries=False,
        cancel_pending_entry_ids=(),
        close_position_ids=(),
        reconcile_required=False,
        close_deadline_utc=None,
        escalation=IntradayEscalation.NONE,
        reason="Inside the active trading session and before the pre-close cutoff.",
    )
