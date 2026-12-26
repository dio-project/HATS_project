"""Pure OMS lifecycle reducer for authorized limit orders and partial fills."""
from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hats_api.layer3.contracts import Layer3Side
from hats_api.layer4.risk import Layer4Authorization


class OrderLifecycleError(ValueError):
    """Invalid order lifecycle transition or fill event."""


class OrderLifecycleConflict(RuntimeError):
    """A duplicate broker event conflicts with an already accepted event."""


class OrderReconciliationRequired(RuntimeError):
    """Broker cumulative state differs from the locally observed fill ledger."""


class OrderExecutionState(StrEnum):
    AUTHORIZED = "authorized"
    SUBMITTED = "submitted"
    WORKING = "working"
    PARTIALLY_FILLED = "partially_filled"
    CANCEL_PENDING = "cancel_pending"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"
    UNKNOWN = "unknown"


class BrokerOrderState(StrEnum):
    WORKING = "working"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _decimal(value: Decimal, field: str) -> Decimal:
    if isinstance(value, str):
        try:
            value = Decimal(value)
        except InvalidOperation as exc:
            raise ValueError(f"{field} must be Decimal") from exc
    if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
        raise ValueError(f"{field} must be Decimal")  # noqa: TRY004
    if not value.is_finite():
        raise ValueError(f"{field} must be finite")
    return value


class ImmutableOrderModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OrderFill(ImmutableOrderModel):
    fill_id: str = Field(min_length=1, max_length=150)
    quantity: Decimal = Field(gt=0)
    price: Decimal = Field(gt=0)
    filled_at_utc: datetime

    @field_validator("quantity", "price", mode="before")
    @classmethod
    def validate_fill_decimals(cls, value: Decimal) -> Decimal:
        return _decimal(value, "fill value")

    @field_validator("filled_at_utc")
    @classmethod
    def normalize_fill_time(cls, value: datetime) -> datetime:
        return _utc(value, "fill timestamp")


class OrderExecution(ImmutableOrderModel):
    """OMS state; quantity exists only after a Layer 4 authorization."""

    proposal_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    authorization_id: str = Field(min_length=1, max_length=150)
    symbol: str = Field(min_length=3, max_length=20)
    side: Layer3Side
    limit_price: Decimal = Field(gt=0)
    tick_size: Decimal = Field(gt=0)
    authorized_quantity: Decimal = Field(gt=0)
    stop_loss_price: Decimal = Field(gt=0)
    take_profit_price: Decimal = Field(gt=0)
    max_slippage_ticks: int = Field(ge=1)
    policy_version: str = Field(min_length=1, max_length=100)
    account_snapshot_id: str = Field(min_length=1, max_length=150)
    risk_evidence_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    authorization_expires_at_utc: datetime
    broker_order_id: str | None = Field(default=None, max_length=150)
    state: OrderExecutionState
    fills: tuple[OrderFill, ...] = ()
    created_at_utc: datetime
    updated_at_utc: datetime

    @field_validator(
        "limit_price",
        "tick_size",
        "authorized_quantity",
        "stop_loss_price",
        "take_profit_price",
        mode="before",
    )
    @classmethod
    def validate_order_decimals(cls, value: Decimal) -> Decimal:
        return _decimal(value, "order value")

    @field_validator(
        "created_at_utc",
        "updated_at_utc",
        "authorization_expires_at_utc",
    )
    @classmethod
    def normalize_order_times(cls, value: datetime) -> datetime:
        return _utc(value, "order timestamp")

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("symbol must not be empty")
        return normalized

    @model_validator(mode="after")
    def validate_order_state(self) -> OrderExecution:
        if self.side is Layer3Side.ABSTAIN:
            raise ValueError("authorized order side must be BUY or SELL")
        if any(
            price % self.tick_size != 0
            for price in (self.limit_price, self.stop_loss_price, self.take_profit_price)
        ):
            raise ValueError("authorized entry, stop, and target must align to tick size")
        if self.side is Layer3Side.BUY and not (
            self.stop_loss_price < self.limit_price < self.take_profit_price
        ):
            raise ValueError("BUY stop and target must bracket entry")
        if self.side is Layer3Side.SELL and not (
            self.take_profit_price < self.limit_price < self.stop_loss_price
        ):
            raise ValueError("SELL stop and target must bracket entry")
        if self.created_at_utc >= self.authorization_expires_at_utc:
            raise ValueError("order cannot be created after authorization expiry")
        if self.updated_at_utc < self.created_at_utc:
            raise ValueError("order update time cannot precede creation")
        fill_ids = [fill.fill_id for fill in self.fills]
        if len(fill_ids) != len(set(fill_ids)):
            raise ValueError("fill IDs must be unique")
        if tuple(sorted(self.fills, key=lambda fill: (fill.filled_at_utc, fill.fill_id))) != self.fills:
            raise ValueError("fills must be ordered by broker fill timestamp")
        if any(fill.filled_at_utc < self.created_at_utc for fill in self.fills):
            raise ValueError("fill timestamp cannot precede order creation")
        if any(fill.filled_at_utc > self.updated_at_utc for fill in self.fills):
            raise ValueError("fill timestamp cannot follow order update time")
        if any(fill.price % self.tick_size != 0 for fill in self.fills):
            raise ValueError("fill prices must align to tick size")
        if any(
            (self.side is Layer3Side.BUY and fill.price > self.limit_price)
            or (self.side is Layer3Side.SELL and fill.price < self.limit_price)
            for fill in self.fills
        ):
            raise ValueError("limit order fill cannot execute at a worse price than its limit")
        filled = self.filled_quantity
        if filled > self.authorized_quantity:
            raise ValueError("cumulative fills cannot exceed authorized quantity")
        if self.state is OrderExecutionState.AUTHORIZED:
            if self.broker_order_id is not None or filled:
                raise ValueError("authorized state cannot have broker ID or fills")
        elif self.state is OrderExecutionState.SUBMITTED:
            if not self.broker_order_id or filled:
                raise ValueError("submitted state requires broker ID and zero fills")
        elif self.state is OrderExecutionState.WORKING:
            if not self.broker_order_id or filled:
                raise ValueError("working state requires broker ID and zero fills")
        elif self.state is OrderExecutionState.PARTIALLY_FILLED:
            if not self.broker_order_id or not Decimal(0) < filled < self.authorized_quantity:
                raise ValueError("partially filled state requires a partial fill ledger")
        elif self.state is OrderExecutionState.CANCEL_PENDING:
            if not self.broker_order_id or filled >= self.authorized_quantity:
                raise ValueError("cancel pending requires a live unfilled remainder")
        elif self.state is OrderExecutionState.FILLED:
            if not self.broker_order_id or filled != self.authorized_quantity:
                raise ValueError("filled state requires the full authorized quantity")
        elif self.state is OrderExecutionState.CANCELLED:
            if not self.broker_order_id or filled >= self.authorized_quantity:
                raise ValueError("cancelled state requires an unfilled remainder")
        elif self.state is OrderExecutionState.REJECTED:
            if filled:
                raise ValueError("rejected state cannot contain fills")
        elif self.state is OrderExecutionState.EXPIRED:
            if not self.broker_order_id or filled >= self.authorized_quantity:
                raise ValueError("expired state requires an unfilled remainder")
        elif self.state is OrderExecutionState.UNKNOWN and not self.broker_order_id:
            raise ValueError("unknown state requires a broker order ID")
        return self

    @property
    def filled_quantity(self) -> Decimal:
        return sum((fill.quantity for fill in self.fills), Decimal(0))

    @property
    def remaining_quantity(self) -> Decimal:
        return self.authorized_quantity - self.filled_quantity

    @property
    def average_fill_price(self) -> Decimal | None:
        if not self.fills:
            return None
        notional = sum(
            (fill.quantity * fill.price for fill in self.fills),
            Decimal(0),
        )
        return notional / self.filled_quantity


class BrokerOrderSnapshot(ImmutableOrderModel):
    broker_order_id: str = Field(min_length=1, max_length=150)
    state: BrokerOrderState
    cumulative_filled_quantity: Decimal = Field(ge=0)
    average_fill_price: Decimal | None = Field(default=None, gt=0)
    observed_at_utc: datetime

    @field_validator("cumulative_filled_quantity", "average_fill_price", mode="before")
    @classmethod
    def validate_snapshot_decimals(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        return _decimal(value, "broker snapshot quantity/price")

    @field_validator("observed_at_utc")
    @classmethod
    def normalize_snapshot_time(cls, value: datetime) -> datetime:
        return _utc(value, "broker snapshot timestamp")


def _updated(order: OrderExecution, **changes) -> OrderExecution:
    updated_at = changes.get("updated_at_utc")
    if updated_at is not None and _utc(updated_at, "order update timestamp") < order.updated_at_utc:
        raise OrderLifecycleError("order lifecycle timestamps must be monotonic")
    values = order.model_dump()
    values.update(changes)
    return OrderExecution.model_validate(values)


def create_authorized_execution(
    authorization: Layer4Authorization,
    *,
    now_utc: datetime,
) -> OrderExecution:
    """Create OMS state only from a complete Layer 4 authorization object."""
    if not isinstance(authorization, Layer4Authorization):
        raise TypeError("authorization must be a Layer4Authorization")
    now = _utc(now_utc, "authorization timestamp")
    if now < authorization.created_at_utc or now >= authorization.expires_at_utc:
        raise OrderLifecycleError("authorization is not valid at order creation time")
    return OrderExecution(
        proposal_id=authorization.proposal_id,
        authorization_id=authorization.authorization_id,
        symbol=authorization.symbol,
        side=authorization.side,
        limit_price=authorization.limit_price,
        tick_size=authorization.tick_size,
        authorized_quantity=authorization.quantity,
        stop_loss_price=authorization.stop_loss_price,
        take_profit_price=authorization.take_profit_price,
        max_slippage_ticks=authorization.max_slippage_ticks,
        policy_version=authorization.policy_version,
        account_snapshot_id=authorization.account_snapshot_id,
        risk_evidence_digest=authorization.risk_evidence_digest,
        authorization_expires_at_utc=authorization.expires_at_utc,
        state=OrderExecutionState.AUTHORIZED,
        created_at_utc=now,
        updated_at_utc=now,
    )


def mark_submitted(
    order: OrderExecution,
    *,
    broker_order_id: str,
    now_utc: datetime,
) -> OrderExecution:
    if order.state is OrderExecutionState.SUBMITTED:
        if order.broker_order_id == broker_order_id:
            return order
        raise OrderLifecycleConflict("submitted order cannot change broker order ID")
    if order.state is not OrderExecutionState.AUTHORIZED:
        raise OrderLifecycleError("only an authorized order can be submitted")
    if not broker_order_id.strip():
        raise OrderLifecycleError("broker_order_id must not be empty")
    return _updated(
        order,
        broker_order_id=broker_order_id,
        state=OrderExecutionState.SUBMITTED,
        updated_at_utc=_utc(now_utc, "submission timestamp"),
    )


def mark_working(order: OrderExecution, *, now_utc: datetime) -> OrderExecution:
    if order.state is OrderExecutionState.WORKING:
        return order
    if order.state is not OrderExecutionState.SUBMITTED:
        raise OrderLifecycleError("only a submitted order can become working")
    return _updated(
        order,
        state=OrderExecutionState.WORKING,
        updated_at_utc=_utc(now_utc, "working timestamp"),
    )


def apply_fill(
    order: OrderExecution,
    fill: OrderFill,
    *,
    received_at_utc: datetime,
) -> OrderExecution:
    existing = next((item for item in order.fills if item.fill_id == fill.fill_id), None)
    if existing is not None:
        if existing != fill:
            raise OrderLifecycleConflict("fill ID was reused with a different payload")
        return order
    if order.state not in (
        OrderExecutionState.SUBMITTED,
        OrderExecutionState.WORKING,
        OrderExecutionState.PARTIALLY_FILLED,
        OrderExecutionState.CANCEL_PENDING,
        OrderExecutionState.UNKNOWN,
    ):
        raise OrderLifecycleError("order is not in a state that can accept fills")
    received = _utc(received_at_utc, "fill receipt timestamp")
    if fill.filled_at_utc > received:
        raise OrderLifecycleError("fill cannot be received before its execution timestamp")
    if order.filled_quantity + fill.quantity > order.authorized_quantity:
        raise OrderLifecycleError("fill would exceed authorized quantity")
    fills = tuple(
        sorted((*order.fills, fill), key=lambda item: (item.filled_at_utc, item.fill_id))
    )
    filled = order.filled_quantity + fill.quantity
    if filled == order.authorized_quantity:
        state = OrderExecutionState.FILLED
    elif order.state in (
        OrderExecutionState.CANCEL_PENDING,
        OrderExecutionState.UNKNOWN,
    ):
        state = order.state
    else:
        state = OrderExecutionState.PARTIALLY_FILLED
    return _updated(
        order,
        fills=fills,
        state=state,
        updated_at_utc=max(order.updated_at_utc, received, fill.filled_at_utc),
    )


def request_cancel(order: OrderExecution, *, now_utc: datetime) -> OrderExecution:
    if order.state is OrderExecutionState.CANCEL_PENDING:
        return order
    if order.state not in (
        OrderExecutionState.SUBMITTED,
        OrderExecutionState.WORKING,
        OrderExecutionState.PARTIALLY_FILLED,
    ):
        raise OrderLifecycleError("order is not in a cancellable working state")
    return _updated(
        order,
        state=OrderExecutionState.CANCEL_PENDING,
        updated_at_utc=_utc(now_utc, "cancel request timestamp"),
    )


def acknowledge_cancel(order: OrderExecution, *, now_utc: datetime) -> OrderExecution:
    if order.state is OrderExecutionState.CANCELLED:
        return order
    if order.state is not OrderExecutionState.CANCEL_PENDING:
        raise OrderLifecycleError("cancel acknowledgement requires CANCEL_PENDING")
    return _updated(
        order,
        state=OrderExecutionState.CANCELLED,
        updated_at_utc=_utc(now_utc, "cancel acknowledgement timestamp"),
    )


def mark_unknown(order: OrderExecution, *, now_utc: datetime) -> OrderExecution:
    if order.state is OrderExecutionState.UNKNOWN:
        return order
    if order.state not in (
        OrderExecutionState.SUBMITTED,
        OrderExecutionState.WORKING,
        OrderExecutionState.PARTIALLY_FILLED,
        OrderExecutionState.CANCEL_PENDING,
    ):
        raise OrderLifecycleError("only active broker orders can become UNKNOWN")
    return _updated(
        order,
        state=OrderExecutionState.UNKNOWN,
        updated_at_utc=_utc(now_utc, "unknown state timestamp"),
    )


def mark_expired(order: OrderExecution, *, now_utc: datetime) -> OrderExecution:
    if order.state is OrderExecutionState.EXPIRED:
        return order
    if order.state not in (
        OrderExecutionState.WORKING,
        OrderExecutionState.PARTIALLY_FILLED,
    ):
        raise OrderLifecycleError("only working orders can expire")
    return _updated(
        order,
        state=OrderExecutionState.EXPIRED,
        updated_at_utc=_utc(now_utc, "expiry timestamp"),
    )


def mark_rejected(order: OrderExecution, *, now_utc: datetime) -> OrderExecution:
    if order.state is OrderExecutionState.REJECTED:
        return order
    if order.state not in (
        OrderExecutionState.AUTHORIZED,
        OrderExecutionState.SUBMITTED,
    ):
        raise OrderLifecycleError("order cannot be rejected from its current state")
    if order.filled_quantity:
        raise OrderLifecycleError("partially filled order cannot be rejected")
    return _updated(
        order,
        state=OrderExecutionState.REJECTED,
        updated_at_utc=_utc(now_utc, "rejection timestamp"),
    )


def reconcile_order(
    order: OrderExecution,
    snapshot: BrokerOrderSnapshot,
) -> OrderExecution:
    """Reconcile state only when broker and local fill ledgers agree exactly."""
    if not isinstance(snapshot, BrokerOrderSnapshot):
        raise TypeError("snapshot must be a BrokerOrderSnapshot")
    if order.broker_order_id != snapshot.broker_order_id:
        raise OrderLifecycleConflict("broker order ID does not match local execution")
    if snapshot.observed_at_utc < order.updated_at_utc:
        raise OrderLifecycleConflict("stale broker snapshot cannot update local order state")
    if snapshot.cumulative_filled_quantity != order.filled_quantity:
        raise OrderReconciliationRequired(
            "broker cumulative fill quantity differs from local fill ledger"
        )
    local_average = order.average_fill_price
    if local_average is None:
        if snapshot.average_fill_price is not None:
            raise OrderReconciliationRequired(
                "broker reports an average fill price without local fill events"
            )
    elif (
        snapshot.average_fill_price is None
        or abs(snapshot.average_fill_price - local_average) > order.tick_size / Decimal(2)
    ):
        raise OrderReconciliationRequired(
            "broker average fill price differs from local fill ledger"
        )

    filled = order.filled_quantity
    terminal_states = {
        OrderExecutionState.FILLED: BrokerOrderState.FILLED,
        OrderExecutionState.CANCELLED: BrokerOrderState.CANCELLED,
        OrderExecutionState.REJECTED: BrokerOrderState.REJECTED,
    }
    if order.state in terminal_states:
        if snapshot.state is not terminal_states[order.state]:
            raise OrderLifecycleConflict("broker snapshot conflicts with terminal local state")
        return order
    if order.state is OrderExecutionState.EXPIRED:
        if snapshot.state is not BrokerOrderState.CANCELLED:
            raise OrderLifecycleConflict("expired local order must remain broker-cancelled")
        return order
    if snapshot.state is BrokerOrderState.FILLED:
        if filled != order.authorized_quantity:
            raise OrderReconciliationRequired("broker reports FILLED before full local quantity")
        state = OrderExecutionState.FILLED
    elif snapshot.state is BrokerOrderState.CANCELLED:
        state = (
            OrderExecutionState.FILLED
            if filled == order.authorized_quantity
            else OrderExecutionState.CANCELLED
        )
    elif snapshot.state is BrokerOrderState.REJECTED:
        if filled:
            raise OrderReconciliationRequired("broker rejection conflicts with existing fills")
        state = OrderExecutionState.REJECTED
    elif snapshot.state is BrokerOrderState.PARTIALLY_FILLED:
        if not Decimal(0) < filled < order.authorized_quantity:
            raise OrderReconciliationRequired("broker partial state conflicts with fill quantity")
        state = OrderExecutionState.PARTIALLY_FILLED
    else:
        if filled == order.authorized_quantity:
            state = OrderExecutionState.FILLED
        elif filled:
            state = OrderExecutionState.PARTIALLY_FILLED
        else:
            state = OrderExecutionState.WORKING

    return _updated(
        order,
        state=state,
        updated_at_utc=max(order.updated_at_utc, snapshot.observed_at_utc),
    )
