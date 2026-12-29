"""Pending-order cancellation and idempotent partial-fill lifecycle primitives."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum

from hats_api.layer2.contracts import (
    Layer2PhasePrediction,
    PhasePublicationStatus,
)
from hats_api.layer3.contracts import Layer3LimitOrderProposal
from hats_api.layer3.inference import (
    Layer3ProposalPolicy,
    Layer3Quote,
)


class Layer3LifecycleError(RuntimeError):
    """Raised when a broker execution event violates order lifecycle invariants."""


class OrderLifecycleStatus(StrEnum):
    PENDING_SUBMISSION = "pending_submission"
    SUBMISSION_UNKNOWN = "submission_unknown"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELLED = "cancelled"
    EXPIRED = "expired"
    REJECTED = "rejected"


class OrderCancellationReason(StrEnum):
    EXPIRED = "expired"
    SESSION_CLOSE = "session_close"
    PHASE_INVALIDATED = "phase_invalidated"
    SIGNAL_STALE = "signal_stale"
    SIGNAL_DECAYED = "signal_decayed"
    QUOTE_STALE = "quote_stale"
    PRICE_DRIFT = "price_drift"


@dataclass(frozen=True, slots=True)
class ExecutionFill:
    execution_id: str
    quantity: Decimal
    price: Decimal
    executed_at_utc: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.execution_id, str) or not self.execution_id.strip():
            raise Layer3LifecycleError("execution_id must be non-empty")
        if (
            not isinstance(self.quantity, Decimal)
            or not self.quantity.is_finite()
            or self.quantity <= 0
        ):
            raise Layer3LifecycleError("fill quantity must be a finite positive Decimal")
        if (
            not isinstance(self.price, Decimal)
            or not self.price.is_finite()
            or self.price <= 0
        ):
            raise Layer3LifecycleError("fill price must be a finite positive Decimal")
        if (
            not isinstance(self.executed_at_utc, datetime)
            or self.executed_at_utc.tzinfo is None
            or self.executed_at_utc.utcoffset() is None
        ):
            raise Layer3LifecycleError("fill timestamp must be timezone-aware")
        object.__setattr__(
            self,
            "executed_at_utc",
            self.executed_at_utc.astimezone(UTC),
        )


@dataclass(frozen=True, slots=True)
class OrderLifecycle:
    """OMS-fed aggregate; requested quantity must originate from Layer 4 authorization."""

    client_order_id: str
    proposal_id: str
    risk_authorization_id: str
    risk_authorization_sha256: str
    requested_quantity: Decimal
    filled_quantity: Decimal
    average_fill_price: Decimal | None
    status: OrderLifecycleStatus
    execution_ids: frozenset[str]
    updated_at_utc: datetime

    def __post_init__(self) -> None:
        if (
            not self.client_order_id.strip()
            or not self.proposal_id.strip()
            or not self.risk_authorization_id.strip()
        ):
            raise Layer3LifecycleError("order, proposal and risk authorization identifiers must be non-empty")
        if (
            len(self.risk_authorization_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.risk_authorization_sha256)
        ):
            raise Layer3LifecycleError("risk authorization digest must be lowercase SHA-256")
        if (
            not isinstance(self.requested_quantity, Decimal)
            or not self.requested_quantity.is_finite()
            or self.requested_quantity <= 0
        ):
            raise Layer3LifecycleError("requested quantity must be finite and positive")
        if (
            not isinstance(self.filled_quantity, Decimal)
            or not self.filled_quantity.is_finite()
            or not Decimal(0) <= self.filled_quantity <= self.requested_quantity
        ):
            raise Layer3LifecycleError("filled quantity must be within [0, requested]")
        if self.filled_quantity == 0 and self.average_fill_price is not None:
            raise Layer3LifecycleError("zero filled quantity cannot have an average fill price")
        if self.filled_quantity > 0 and (
            not isinstance(self.average_fill_price, Decimal)
            or not self.average_fill_price.is_finite()
            or self.average_fill_price <= 0
        ):
            raise Layer3LifecycleError("filled quantity requires a finite positive average price")
        if self.updated_at_utc.tzinfo is None or self.updated_at_utc.utcoffset() is None:
            raise Layer3LifecycleError("updated_at_utc must be timezone-aware")
        if not isinstance(self.status, OrderLifecycleStatus):
            raise Layer3LifecycleError("status must be OrderLifecycleStatus")
        if (
            self.status in {
                OrderLifecycleStatus.PENDING_SUBMISSION,
                OrderLifecycleStatus.SUBMISSION_UNKNOWN,
                OrderLifecycleStatus.SUBMITTED,
            }
            and self.filled_quantity != 0
        ):
            raise Layer3LifecycleError("SUBMITTED orders cannot contain fills")
        if (
            self.status is OrderLifecycleStatus.PARTIALLY_FILLED
            and not Decimal(0) < self.filled_quantity < self.requested_quantity
        ):
            raise Layer3LifecycleError("PARTIALLY_FILLED orders require a partial quantity")
        if (
            self.status is OrderLifecycleStatus.FILLED
            and self.filled_quantity != self.requested_quantity
        ):
            raise Layer3LifecycleError("FILLED orders must equal the authorized quantity")
        if not isinstance(self.execution_ids, frozenset):
            object.__setattr__(self, "execution_ids", frozenset(self.execution_ids))
        object.__setattr__(self, "updated_at_utc", self.updated_at_utc.astimezone(UTC))

    @classmethod
    def submitted(
        cls,
        *,
        client_order_id: str,
        proposal: Layer3LimitOrderProposal,
        authorized_quantity: Decimal,
        risk_authorization_id: str,
        risk_authorization_sha256: str,
        submitted_at_utc: datetime,
    ) -> OrderLifecycle:
        """Create only after OMS receives Layer 4 authorization."""
        return cls(
            client_order_id=client_order_id,
            proposal_id=proposal.proposal_id,
            risk_authorization_id=risk_authorization_id,
            risk_authorization_sha256=risk_authorization_sha256,
            requested_quantity=authorized_quantity,
            filled_quantity=Decimal(0),
            average_fill_price=None,
            status=OrderLifecycleStatus.PENDING_SUBMISSION,
            execution_ids=frozenset(),
            updated_at_utc=submitted_at_utc,
        )

    def apply_fill(self, fill: ExecutionFill) -> OrderLifecycle:
        if not isinstance(fill, ExecutionFill):
            raise TypeError("fill must be ExecutionFill")
        if fill.execution_id in self.execution_ids:
            return self
        fillable_states = {
            OrderLifecycleStatus.PENDING_SUBMISSION,
            OrderLifecycleStatus.SUBMISSION_UNKNOWN,
            OrderLifecycleStatus.SUBMITTED,
            OrderLifecycleStatus.PARTIALLY_FILLED,
            OrderLifecycleStatus.CANCEL_REQUESTED,
            OrderLifecycleStatus.CANCELLED,
            OrderLifecycleStatus.EXPIRED,
        }
        if self.status not in fillable_states:
            raise Layer3LifecycleError("fills are not accepted for a rejected order")
        if (
            self.status in {OrderLifecycleStatus.CANCELLED, OrderLifecycleStatus.EXPIRED}
            and fill.executed_at_utc > self.updated_at_utc
        ):
            raise Layer3LifecycleError(
                "fill timestamp is later than the broker's terminal order acknowledgement"
            )
        new_filled = self.filled_quantity + fill.quantity
        if new_filled > self.requested_quantity:
            raise Layer3LifecycleError("execution would overfill the authorized quantity")
        if self.filled_quantity == 0:
            average = fill.price
        else:
            average = (
                self.average_fill_price * self.filled_quantity
                + fill.price * fill.quantity
            ) / new_filled
        if new_filled == self.requested_quantity:
            new_status = OrderLifecycleStatus.FILLED
        elif self.status in {
            OrderLifecycleStatus.CANCEL_REQUESTED,
            OrderLifecycleStatus.CANCELLED,
            OrderLifecycleStatus.EXPIRED,
        }:
            new_status = self.status
        else:
            new_status = OrderLifecycleStatus.PARTIALLY_FILLED
        return replace(
            self,
            filled_quantity=new_filled,
            average_fill_price=average,
            status=new_status,
            execution_ids=self.execution_ids | {fill.execution_id},
            updated_at_utc=max(self.updated_at_utc, fill.executed_at_utc),
        )

    def request_cancel(self, *, requested_at_utc: datetime) -> OrderLifecycle:
        if requested_at_utc.tzinfo is None or requested_at_utc.utcoffset() is None:
            raise Layer3LifecycleError("cancel timestamp must be timezone-aware")
        if self.status is OrderLifecycleStatus.CANCEL_REQUESTED:
            return self
        if self.status not in {
            OrderLifecycleStatus.PENDING_SUBMISSION,
            OrderLifecycleStatus.SUBMISSION_UNKNOWN,
            OrderLifecycleStatus.SUBMITTED,
            OrderLifecycleStatus.PARTIALLY_FILLED,
        }:
            return self
        return replace(
            self,
            status=OrderLifecycleStatus.CANCEL_REQUESTED,
            updated_at_utc=max(
                self.updated_at_utc,
                requested_at_utc.astimezone(UTC),
            ),
        )

    def confirm_cancel(self, *, confirmed_at_utc: datetime) -> OrderLifecycle:
        if confirmed_at_utc.tzinfo is None or confirmed_at_utc.utcoffset() is None:
            raise Layer3LifecycleError("cancel confirmation timestamp must be timezone-aware")
        if self.status in {
            OrderLifecycleStatus.CANCELLED,
            OrderLifecycleStatus.EXPIRED,
            OrderLifecycleStatus.FILLED,
        }:
            return self
        if self.status is not OrderLifecycleStatus.CANCEL_REQUESTED:
            raise Layer3LifecycleError("cancel confirmation requires CANCEL_REQUESTED state")
        return replace(
            self,
            status=OrderLifecycleStatus.CANCELLED,
            updated_at_utc=max(
                self.updated_at_utc,
                confirmed_at_utc.astimezone(UTC),
            ),
        )

    def mark_submitted(self, *, submitted_at_utc: datetime) -> OrderLifecycle:
        if submitted_at_utc.tzinfo is None or submitted_at_utc.utcoffset() is None:
            raise Layer3LifecycleError("submission timestamp must be timezone-aware")
        if self.status in {
            OrderLifecycleStatus.SUBMITTED,
            OrderLifecycleStatus.PARTIALLY_FILLED,
            OrderLifecycleStatus.FILLED,
            OrderLifecycleStatus.CANCEL_REQUESTED,
        }:
            return self
        if self.status not in {
            OrderLifecycleStatus.PENDING_SUBMISSION,
            OrderLifecycleStatus.SUBMISSION_UNKNOWN,
        }:
            raise Layer3LifecycleError("only a pending or unknown submission can be confirmed")
        return replace(
            self,
            status=OrderLifecycleStatus.SUBMITTED,
            updated_at_utc=max(
                self.updated_at_utc,
                submitted_at_utc.astimezone(UTC),
            ),
        )

    def mark_submission_unknown(self, *, observed_at_utc: datetime) -> OrderLifecycle:
        if observed_at_utc.tzinfo is None or observed_at_utc.utcoffset() is None:
            raise Layer3LifecycleError("submission observation timestamp must be timezone-aware")
        if self.status in {
            OrderLifecycleStatus.SUBMISSION_UNKNOWN,
            OrderLifecycleStatus.SUBMITTED,
            OrderLifecycleStatus.PARTIALLY_FILLED,
            OrderLifecycleStatus.FILLED,
            OrderLifecycleStatus.CANCEL_REQUESTED,
        }:
            return self
        if self.status is not OrderLifecycleStatus.PENDING_SUBMISSION:
            raise Layer3LifecycleError("only a pending submission can become unknown")
        return replace(
            self,
            status=OrderLifecycleStatus.SUBMISSION_UNKNOWN,
            updated_at_utc=max(
                self.updated_at_utc,
                observed_at_utc.astimezone(UTC),
            ),
        )

    def mark_rejected(self, *, rejected_at_utc: datetime) -> OrderLifecycle:
        if rejected_at_utc.tzinfo is None or rejected_at_utc.utcoffset() is None:
            raise Layer3LifecycleError("rejection timestamp must be timezone-aware")
        if self.status is OrderLifecycleStatus.REJECTED:
            return self
        if self.status not in {
            OrderLifecycleStatus.PENDING_SUBMISSION,
            OrderLifecycleStatus.SUBMISSION_UNKNOWN,
            OrderLifecycleStatus.SUBMITTED,
            OrderLifecycleStatus.CANCEL_REQUESTED,
        } or self.filled_quantity != 0:
            raise Layer3LifecycleError("only an unfilled order can be rejected")
        return replace(
            self,
            status=OrderLifecycleStatus.REJECTED,
            updated_at_utc=max(
                self.updated_at_utc,
                rejected_at_utc.astimezone(UTC),
            ),
        )

    def mark_expired(self, *, expired_at_utc: datetime) -> OrderLifecycle:
        if expired_at_utc.tzinfo is None or expired_at_utc.utcoffset() is None:
            raise Layer3LifecycleError("expiry timestamp must be timezone-aware")
        if self.status in {
            OrderLifecycleStatus.EXPIRED,
            OrderLifecycleStatus.CANCELLED,
            OrderLifecycleStatus.FILLED,
        }:
            return self
        if self.status not in {
            OrderLifecycleStatus.PENDING_SUBMISSION,
            OrderLifecycleStatus.SUBMISSION_UNKNOWN,
            OrderLifecycleStatus.SUBMITTED,
            OrderLifecycleStatus.PARTIALLY_FILLED,
            OrderLifecycleStatus.CANCEL_REQUESTED,
        }:
            return self
        return replace(
            self,
            status=OrderLifecycleStatus.EXPIRED,
            updated_at_utc=max(
                self.updated_at_utc,
                expired_at_utc.astimezone(UTC),
            ),
        )


def evaluate_pending_order_cancellation(
    proposal: Layer3LimitOrderProposal,
    *,
    now_utc: datetime,
    current_quote: Layer3Quote,
    current_phase: Layer2PhasePrediction | None,
    policy: Layer3ProposalPolicy,
) -> OrderCancellationReason | None:
    """Return the first deterministic reason to cancel an unfilled order remainder."""
    if not isinstance(proposal, Layer3LimitOrderProposal):
        raise TypeError("proposal must be Layer3LimitOrderProposal")
    if not isinstance(current_quote, Layer3Quote):
        raise TypeError("current_quote must be Layer3Quote")
    if not isinstance(policy, Layer3ProposalPolicy):
        raise TypeError("policy must be Layer3ProposalPolicy")
    if now_utc.tzinfo is None or now_utc.utcoffset() is None:
        raise Layer3LifecycleError("now_utc must be timezone-aware")
    now = now_utc.astimezone(UTC)
    if now >= proposal.expires_at_utc:
        return OrderCancellationReason.EXPIRED
    if now >= proposal.session_close_at_utc - timedelta(
        seconds=policy.session_close_buffer_seconds
    ):
        return OrderCancellationReason.SESSION_CLOSE
    age = (now - proposal.reference_time_utc).total_seconds()
    if age > policy.maximum_signal_age_seconds:
        return OrderCancellationReason.SIGNAL_STALE
    signal_strength = Decimal(str(math.pow(
        0.5,
        max(0.0, age) / proposal.signal_half_life_seconds,
    )))
    if signal_strength < policy.minimum_remaining_signal_strength:
        return OrderCancellationReason.SIGNAL_DECAYED
    if (
        current_phase is not None
        and current_phase.available_at_utc <= now
        and current_phase.reference_time_utc >= proposal.reference_time_utc
        and (
            current_phase.symbol != proposal.symbol
            or current_phase.source != proposal.source
            or current_phase.publication_status != PhasePublicationStatus.PUBLISHED
            or current_phase.published_phase != proposal.phase
            or current_phase.direction != proposal.direction
        )
    ):
        return OrderCancellationReason.PHASE_INVALIDATED
    if (
        current_quote.symbol.strip().upper() != proposal.symbol
        or current_quote.source.strip() != proposal.source
    ):
        return OrderCancellationReason.QUOTE_STALE
    quote_time = current_quote.available_at_utc.astimezone(UTC)
    quote_age = (now - quote_time).total_seconds()
    if quote_age < 0 or quote_age > policy.maximum_quote_age_seconds:
        return OrderCancellationReason.QUOTE_STALE
    midpoint = (current_quote.bid + current_quote.ask) / Decimal(2)
    drift_atr = abs(midpoint - proposal.reference_mid_price) / proposal.atr
    if drift_atr > policy.maximum_quote_drift_atr:
        return OrderCancellationReason.PRICE_DRIFT
    return None
