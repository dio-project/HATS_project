"""Deterministic Layer 4 risk authorization and position sizing."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, InvalidOperation
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hats_api.layer3.contracts import Layer3OrderProposal, Layer3QuoteSnapshot, Layer3Side
from hats_api.layer4.intraday_close import (
    AccountStateStatus,
    IntradayCloseDecision,
    IntradayClosePolicy,
    OpenPosition,
    PendingOrder,
    PendingOrderRole,
    TradingSessionWindow,
    evaluate_intraday_close,
)


class Layer4RiskError(ValueError):
    """Invalid Layer 4 risk input or policy."""


class Layer4VetoReason(StrEnum):
    ACCOUNT_UNRECONCILED = "account_unreconciled"
    ACCOUNT_SNAPSHOT_STALE = "account_snapshot_stale"
    ACCOUNT_SNAPSHOT_FUTURE = "account_snapshot_future"
    SESSION_SCHEDULE_UNAVAILABLE = "session_schedule_unavailable"
    SESSION_NOT_ELIGIBLE = "session_not_eligible"
    SESSION_IDENTITY_MISMATCH = "session_identity_mismatch"
    PROPOSAL_EXPIRED = "proposal_expired"
    PROPOSAL_FUTURE = "proposal_future"
    PROPOSAL_SESSION_MISMATCH = "proposal_session_mismatch"
    QUOTE_STALE = "quote_stale"
    QUOTE_FUTURE = "quote_future"
    QUOTE_SOURCE_CHANGED = "quote_source_changed"
    SPREAD_EXCEEDED = "spread_exceeded"
    LIMIT_NO_LONGER_PASSIVE = "limit_no_longer_passive"
    NET_EDGE_INSUFFICIENT = "net_edge_insufficient"
    DAILY_LOSS_LIMIT = "daily_loss_limit"
    DAILY_DRAWDOWN_LIMIT = "daily_drawdown_limit"
    DAILY_TRADE_LIMIT = "daily_trade_limit"
    OPEN_POSITION_LIMIT = "open_position_limit"
    PENDING_ENTRY_LIMIT = "pending_entry_limit"
    PER_TRADE_RISK_LIMIT = "per_trade_risk_limit"
    TOTAL_OPEN_RISK_LIMIT = "total_open_risk_limit"
    ORDER_NOTIONAL_LIMIT = "order_notional_limit"
    TOTAL_LEVERAGE_LIMIT = "total_leverage_limit"
    FREE_MARGIN_LIMIT = "free_margin_limit"
    MINIMUM_QUANTITY_NOT_MET = "minimum_quantity_not_met"
    INVALID_PROTECTIVE_PRICE = "invalid_protective_price"


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise Layer4RiskError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _decimal(value: Decimal, field: str) -> Decimal:
    if isinstance(value, str):
        try:
            value = Decimal(value)
        except InvalidOperation as exc:
            raise Layer4RiskError(f"{field} must be Decimal") from exc
    if isinstance(value, (bool, float)) or not isinstance(value, Decimal):
        raise Layer4RiskError(f"{field} must be Decimal")  # noqa: TRY004
    if not value.is_finite():
        raise Layer4RiskError(f"{field} must be finite")
    return value


def _symbol(value: str) -> str:
    if not isinstance(value, str):
        raise Layer4RiskError("symbol must be a string")
    normalized = value.strip().upper()
    if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized):
        raise Layer4RiskError("symbol must be a valid instrument identifier")
    return normalized


def _round_to_tick(value: Decimal, tick_size: Decimal, rounding: str) -> Decimal:
    return (value / tick_size).to_integral_value(rounding=rounding) * tick_size


class ImmutableLayer4Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Layer4InstrumentSpec(ImmutableLayer4Model):
    symbol: str
    tick_size: Decimal = Field(gt=0)
    contract_size: Decimal = Field(gt=0)
    quantity_step: Decimal = Field(gt=0)
    minimum_quantity: Decimal = Field(gt=0)
    quote_to_account_rate: Decimal = Field(gt=0)
    margin_rate: Decimal = Field(gt=0, le=1)
    conversion_rate_as_of_utc: datetime

    @field_validator("conversion_rate_as_of_utc")
    @classmethod
    def normalize_conversion_time(cls, value: datetime) -> datetime:
        return _utc(value, "conversion rate timestamp")

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return _symbol(value)

    @field_validator(
        "tick_size",
        "contract_size",
        "quantity_step",
        "minimum_quantity",
        "quote_to_account_rate",
        "margin_rate",
        mode="before",
    )
    @classmethod
    def validate_instrument_decimals(cls, value: Decimal) -> Decimal:
        return _decimal(value, "instrument specification")

    @model_validator(mode="after")
    def validate_spec(self) -> Layer4InstrumentSpec:
        if self.minimum_quantity % self.quantity_step != 0:
            raise Layer4RiskError("minimum quantity must align to quantity step")
        return self


class Layer4AccountSnapshot(ImmutableLayer4Model):
    account_snapshot_id: str = Field(min_length=1, max_length=150)
    account_currency: str = Field(min_length=3, max_length=10)
    status: AccountStateStatus
    as_of_utc: datetime
    equity: Decimal = Field(gt=0)
    free_margin: Decimal = Field(ge=0)
    daily_start_equity: Decimal = Field(gt=0)
    daily_peak_equity: Decimal = Field(gt=0)
    daily_realized_pnl: Decimal
    daily_unrealized_pnl: Decimal
    daily_trade_count: int = Field(ge=0)
    open_risk_amount: Decimal = Field(ge=0)
    open_notional_amount: Decimal = Field(ge=0)
    positions: tuple[OpenPosition, ...] = ()
    pending_orders: tuple[PendingOrder, ...] = ()

    @field_validator("as_of_utc")
    @classmethod
    def normalize_account_time(cls, value: datetime) -> datetime:
        return _utc(value, "account snapshot time")

    @field_validator(
        "equity",
        "free_margin",
        "daily_start_equity",
        "daily_peak_equity",
        "daily_realized_pnl",
        "daily_unrealized_pnl",
        "open_risk_amount",
        "open_notional_amount",
        mode="before",
    )
    @classmethod
    def validate_account_decimals(cls, value: Decimal) -> Decimal:
        return _decimal(value, "account value")

    @field_validator("daily_trade_count", mode="before")
    @classmethod
    def validate_trade_count(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise Layer4RiskError("daily_trade_count must be a non-negative integer")
        return value

    @field_validator("account_currency")
    @classmethod
    def normalize_account_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"[A-Z]{3,10}", normalized):
            raise Layer4RiskError("account_currency must be an ISO-style currency code")
        return normalized

    @model_validator(mode="after")
    def validate_snapshot(self) -> Layer4AccountSnapshot:
        if not isinstance(self.status, AccountStateStatus):
            raise Layer4RiskError("status must be an AccountStateStatus")
        if any(not isinstance(item, OpenPosition) for item in self.positions):
            raise Layer4RiskError("positions must contain OpenPosition instances")
        if self.daily_peak_equity < self.daily_start_equity:
            raise Layer4RiskError("daily peak equity cannot be below start-of-day equity")
        if self.daily_peak_equity < self.equity:
            raise Layer4RiskError("daily peak equity cannot be below current equity")
        if any(not isinstance(item, PendingOrder) for item in self.pending_orders):
            raise Layer4RiskError("pending_orders must contain PendingOrder instances")
        if len({item.position_id for item in self.positions}) != len(self.positions):
            raise Layer4RiskError("position IDs must be unique")
        if len({item.order_id for item in self.pending_orders}) != len(self.pending_orders):
            raise Layer4RiskError("pending order IDs must be unique")
        return self


class Layer4MarketSnapshot(ImmutableLayer4Model):
    instrument: Layer4InstrumentSpec
    quote: Layer3QuoteSnapshot
    atr: Decimal = Field(gt=0)
    session: TradingSessionWindow | None

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    @field_validator("atr", mode="before")
    @classmethod
    def validate_atr(cls, value: Decimal) -> Decimal:
        return _decimal(value, "ATR")

    @model_validator(mode="after")
    def validate_market(self) -> Layer4MarketSnapshot:
        if self.instrument.symbol != self.quote.symbol:
            raise Layer4RiskError("instrument and quote symbols must match")
        if (
            self.quote.bid % self.instrument.tick_size != 0
            or self.quote.ask % self.instrument.tick_size != 0
        ):
            raise Layer4RiskError("bid and ask must align to instrument tick size")
        if self.session is not None and self.session.symbol != self.quote.symbol:
            raise Layer4RiskError("session and quote symbols must match")
        return self


class Layer4RiskPolicy(ImmutableLayer4Model):
    policy_version: str = Field(min_length=1, max_length=100)
    max_daily_trades: int
    max_daily_loss_fraction: Decimal
    max_risk_per_trade_fraction: Decimal
    max_total_open_risk_fraction: Decimal
    max_single_order_notional_fraction: Decimal
    max_total_leverage: Decimal
    minimum_free_margin_fraction: Decimal
    max_open_positions: int
    max_pending_entry_orders: int
    max_spread_ticks: Decimal
    max_quote_age_seconds: int
    max_account_age_seconds: int
    max_slippage_ticks: int
    minimum_expected_net_edge_atr: Decimal
    stop_loss_atr_multiple: Decimal
    reward_to_risk: Decimal

    @field_validator(
        "max_daily_loss_fraction",
        "max_risk_per_trade_fraction",
        "max_total_open_risk_fraction",
        "max_single_order_notional_fraction",
        "max_total_leverage",
        "minimum_free_margin_fraction",
        "max_spread_ticks",
        "minimum_expected_net_edge_atr",
        "stop_loss_atr_multiple",
        "reward_to_risk",
        mode="before",
    )
    @classmethod
    def validate_policy_decimals(cls, value: Decimal) -> Decimal:
        return _decimal(value, "risk policy threshold")

    @field_validator(
        "max_daily_trades",
        "max_open_positions",
        "max_pending_entry_orders",
        "max_quote_age_seconds",
        "max_account_age_seconds",
        "max_slippage_ticks",
        mode="before",
    )
    @classmethod
    def validate_policy_integers(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise Layer4RiskError("risk policy integer limits must be positive")
        return value

    @model_validator(mode="after")
    def validate_policy(self) -> Layer4RiskPolicy:
        fractions = (
            self.max_daily_loss_fraction,
            self.max_risk_per_trade_fraction,
            self.max_total_open_risk_fraction,
        )
        if any(not Decimal(0) < value <= Decimal(1) for value in fractions):
            raise Layer4RiskError("risk and drawdown fractions must be within (0, 1]")
        if (
            self.max_single_order_notional_fraction <= 0
            or self.max_single_order_notional_fraction > self.max_total_leverage
        ):
            raise Layer4RiskError(
                "single-order notional cap must be positive and no greater than total leverage"
            )
        if not Decimal(0) <= self.minimum_free_margin_fraction <= Decimal(1):
            raise Layer4RiskError("minimum free margin fraction must be within [0, 1]")
        if self.max_total_leverage <= 0 or self.max_spread_ticks <= 0:
            raise Layer4RiskError("leverage and spread limits must be positive")
        if self.minimum_expected_net_edge_atr <= 0:
            raise Layer4RiskError("minimum expected net edge must be positive")
        if self.stop_loss_atr_multiple <= 0 or self.reward_to_risk < 1:
            raise Layer4RiskError("stop multiple must be positive and reward/risk at least 1")
        return self


class Layer4RiskEvidence(ImmutableLayer4Model):
    account_snapshot: Layer4AccountSnapshot
    market_snapshot: Layer4MarketSnapshot
    policy: Layer4RiskPolicy

    def digest(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Layer4Authorization(ImmutableLayer4Model):
    authorization_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    proposal_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    account_snapshot_id: str
    policy_version: str
    risk_evidence_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    symbol: str
    side: Layer3Side
    account_currency: str
    authorized_quote_source: str
    authorized_quote_time_utc: datetime
    authorized_bid: Decimal = Field(gt=0)
    authorized_ask: Decimal = Field(gt=0)
    quote_to_account_rate: Decimal = Field(gt=0)
    conversion_rate_as_of_utc: datetime
    contract_size: Decimal = Field(gt=0)
    margin_rate: Decimal = Field(gt=0, le=1)
    limit_price: Decimal = Field(gt=0)
    tick_size: Decimal = Field(gt=0)
    quantity: Decimal = Field(gt=0)
    stop_loss_price: Decimal = Field(gt=0)
    take_profit_price: Decimal = Field(gt=0)
    risk_amount_account: Decimal = Field(gt=0)
    notional_amount_account: Decimal = Field(gt=0)
    margin_required_account: Decimal = Field(gt=0)
    max_slippage_ticks: int = Field(ge=1)
    created_at_utc: datetime
    expires_at_utc: datetime
    session_close_utc: datetime

    @field_validator(
        "authorized_bid",
        "authorized_ask",
        "quote_to_account_rate",
        "contract_size",
        "margin_rate",
        "limit_price",
        "tick_size",
        "quantity",
        "stop_loss_price",
        "take_profit_price",
        "risk_amount_account",
        "notional_amount_account",
        "margin_required_account",
        mode="before",
    )
    @classmethod
    def validate_authorization_decimals(cls, value: Decimal) -> Decimal:
        return _decimal(value, "authorization value")

    @field_validator(
        "authorized_quote_time_utc",
        "conversion_rate_as_of_utc",
        "created_at_utc",
        "expires_at_utc",
        "session_close_utc",
    )
    @classmethod
    def normalize_authorization_times(cls, value: datetime) -> datetime:
        return _utc(value, "authorization timestamp")

    @field_validator("max_slippage_ticks", mode="before")
    @classmethod
    def validate_slippage_ticks(cls, value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise Layer4RiskError("max_slippage_ticks must be a positive integer")
        return value

    @field_validator("symbol")
    @classmethod
    def normalize_authorization_symbol(cls, value: str) -> str:
        return _symbol(value)

    @field_validator("account_currency")
    @classmethod
    def normalize_authorization_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"[A-Z]{3,10}", normalized):
            raise Layer4RiskError("account_currency must be a currency code")
        return normalized

    @model_validator(mode="after")
    def validate_authorization(self) -> Layer4Authorization:
        if self.side is Layer3Side.ABSTAIN:
            raise Layer4RiskError("authorization side must be BUY or SELL")
        if self.max_slippage_ticks < 1:
            raise Layer4RiskError("max_slippage_ticks must be positive")
        if self.expires_at_utc <= self.created_at_utc:
            raise Layer4RiskError("authorization must expire after creation")
        if self.authorized_ask < self.authorized_bid:
            raise Layer4RiskError("authorized ask must not be below bid")
        if not self.authorized_quote_source:
            raise Layer4RiskError("authorized quote source must be non-empty")
        if self.authorized_quote_time_utc > self.created_at_utc:
            raise Layer4RiskError("authorized quote cannot be in the future")
        if self.conversion_rate_as_of_utc > self.created_at_utc:
            raise Layer4RiskError("conversion rate cannot be in the future")
        if self.expires_at_utc > self.session_close_utc:
            raise Layer4RiskError("authorization cannot outlive broker session")
        if any(
            value % self.tick_size != 0
            for value in (
                self.limit_price,
                self.stop_loss_price,
                self.take_profit_price,
            )
        ):
            raise Layer4RiskError("entry, stop, and target prices must align to tick size")
        expected_notional = (
            self.quantity
            * self.limit_price
            * self.contract_size
            * self.quote_to_account_rate
        )
        expected_risk = (
            self.quantity
            * abs(self.limit_price - self.stop_loss_price)
            * self.contract_size
            * self.quote_to_account_rate
        )
        expected_margin = expected_notional * self.margin_rate
        if (
            self.notional_amount_account != expected_notional
            or self.risk_amount_account != expected_risk
            or self.margin_required_account != expected_margin
        ):
            raise Layer4RiskError(
                "authorization risk, notional, and margin must match instrument sizing inputs"
            )
        if self.side is Layer3Side.BUY and not (
            self.stop_loss_price < self.limit_price < self.take_profit_price
        ):
            raise Layer4RiskError("BUY stop and target must bracket entry")
        if self.side is Layer3Side.SELL and not (
            self.take_profit_price < self.limit_price < self.stop_loss_price
        ):
            raise Layer4RiskError("SELL stop and target must bracket entry")
        identity = self.identity_payload()
        expected_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if expected_id != self.authorization_id:
            raise Layer4RiskError("authorization ID does not match its immutable payload")
        return self

    def identity_payload(self) -> dict[str, object]:
        return {
            "proposal_id": self.proposal_id,
            "account_snapshot_id": self.account_snapshot_id,
            "policy_version": self.policy_version,
            "risk_evidence_digest": self.risk_evidence_digest,
            "symbol": self.symbol,
            "side": self.side.value,
            "account_currency": self.account_currency,
            "authorized_quote_source": self.authorized_quote_source,
            "authorized_quote_time_utc": self.authorized_quote_time_utc.isoformat(),
            "authorized_bid": format(self.authorized_bid, "f"),
            "authorized_ask": format(self.authorized_ask, "f"),
            "quote_to_account_rate": format(self.quote_to_account_rate, "f"),
            "conversion_rate_as_of_utc": self.conversion_rate_as_of_utc.isoformat(),
            "contract_size": format(self.contract_size, "f"),
            "margin_rate": format(self.margin_rate, "f"),
            "limit_price": format(self.limit_price, "f"),
            "tick_size": format(self.tick_size, "f"),
            "quantity": format(self.quantity, "f"),
            "stop_loss_price": format(self.stop_loss_price, "f"),
            "take_profit_price": format(self.take_profit_price, "f"),
            "risk_amount_account": format(self.risk_amount_account, "f"),
            "notional_amount_account": format(self.notional_amount_account, "f"),
            "margin_required_account": format(self.margin_required_account, "f"),
            "max_slippage_ticks": self.max_slippage_ticks,
            "created_at_utc": self.created_at_utc.isoformat(),
            "expires_at_utc": self.expires_at_utc.isoformat(),
            "session_close_utc": self.session_close_utc.isoformat(),
        }

    @classmethod
    def create(cls, **values: object) -> Layer4Authorization:
        candidate = cls.model_construct(authorization_id="0" * 64, **values)
        authorization_id = hashlib.sha256(
            json.dumps(
                candidate.identity_payload(),
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return cls(authorization_id=authorization_id, **values)


class Layer4RiskStatus(StrEnum):
    AUTHORIZED = "authorized"
    VETOED = "vetoed"


def _close_identity(value: IntradayCloseDecision) -> dict[str, object]:
    return {
        "status": value.status.value,
        "block_new_entries": value.block_new_entries,
        "cancel_pending_entry_ids": value.cancel_pending_entry_ids,
        "close_position_ids": value.close_position_ids,
        "reconcile_required": value.reconcile_required,
        "close_deadline_utc": (
            value.close_deadline_utc.isoformat()
            if value.close_deadline_utc is not None
            else None
        ),
        "escalation": value.escalation.value,
        "reason": value.reason,
    }


class Layer4RiskDecision(ImmutableLayer4Model):
    decision_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    proposal_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    account_snapshot_id: str = Field(min_length=1, max_length=150)
    policy_version: str = Field(min_length=1, max_length=100)
    evidence: Layer4RiskEvidence
    status: Layer4RiskStatus
    authorization: Layer4Authorization | None
    reasons: tuple[Layer4VetoReason, ...]
    evaluated_at_utc: datetime
    intraday_close_decision: IntradayCloseDecision

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    @field_validator("evaluated_at_utc")
    @classmethod
    def normalize_decision_time(cls, value: datetime) -> datetime:
        return _utc(value, "risk evaluation time")

    @model_validator(mode="after")
    def validate_decision(self) -> Layer4RiskDecision:
        if (
            self.evidence.account_snapshot.account_snapshot_id
            != self.account_snapshot_id
            or self.evidence.policy.policy_version != self.policy_version
        ):
            raise Layer4RiskError("risk evidence identity does not match decision")
        if self.status is Layer4RiskStatus.AUTHORIZED:
            if self.authorization is None or self.reasons:
                raise Layer4RiskError("authorized decision requires authorization and no veto reasons")
            if self.authorization.proposal_id != self.proposal_id:
                raise Layer4RiskError("authorization proposal ID mismatch")
        elif self.authorization is not None or not self.reasons:
            raise Layer4RiskError("vetoed decision requires reasons and no authorization")
        identity = {
            "proposal_id": self.proposal_id,
            "account_snapshot_id": self.account_snapshot_id,
            "policy_version": self.policy_version,
            "evidence_digest": self.evidence.digest(),
            "status": self.status.value,
            "authorization_id": (
                self.authorization.authorization_id
                if self.authorization is not None
                else None
            ),
            "reasons": tuple(reason.value for reason in self.reasons),
            "evaluated_at_utc": self.evaluated_at_utc.isoformat(),
            "intraday_close_decision": _close_identity(self.intraday_close_decision),
        }
        expected_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if expected_id != self.decision_id:
            raise Layer4RiskError("risk decision ID does not match immutable payload")
        return self


def _decision(
    *,
    proposal: Layer3OrderProposal,
    status: Layer4RiskStatus,
    authorization: Layer4Authorization | None,
    reasons: tuple[Layer4VetoReason, ...],
    now: datetime,
    close_decision: IntradayCloseDecision,
    account_snapshot_id: str,
    policy_version: str,
    account: Layer4AccountSnapshot,
    market: Layer4MarketSnapshot,
    policy: Layer4RiskPolicy,
) -> Layer4RiskDecision:
    evidence = Layer4RiskEvidence(
        account_snapshot=account,
        market_snapshot=market,
        policy=policy,
    )
    identity = {
        "proposal_id": proposal.proposal_id,
        "account_snapshot_id": account_snapshot_id,
        "policy_version": policy_version,
        "evidence_digest": evidence.digest(),
        "status": status.value,
        "authorization_id": authorization.authorization_id if authorization else None,
        "reasons": tuple(reason.value for reason in reasons),
        "evaluated_at_utc": now.isoformat(),
        "intraday_close_decision": _close_identity(close_decision),
    }
    decision_id = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return Layer4RiskDecision(
        decision_id=decision_id,
        proposal_id=proposal.proposal_id,
        account_snapshot_id=account_snapshot_id,
        policy_version=policy_version,
        evidence=evidence,
        status=status,
        authorization=authorization,
        reasons=reasons,
        evaluated_at_utc=now,
        intraday_close_decision=close_decision,
    )


def evaluate_layer4_risk(
    proposal: Layer3OrderProposal,
    *,
    account: Layer4AccountSnapshot,
    market: Layer4MarketSnapshot,
    policy: Layer4RiskPolicy,
    now_utc: datetime,
    close_policy: IntradayClosePolicy | None = None,
) -> Layer4RiskDecision:
    """Veto or size a proposal using deterministic account, market, and session data."""
    if not isinstance(proposal, Layer3OrderProposal):
        raise TypeError("proposal must be a Layer3OrderProposal")
    if not isinstance(account, Layer4AccountSnapshot):
        raise TypeError("account must be a Layer4AccountSnapshot")
    if not isinstance(market, Layer4MarketSnapshot):
        raise TypeError("market must be a Layer4MarketSnapshot")
    if not isinstance(policy, Layer4RiskPolicy):
        raise TypeError("policy must be a Layer4RiskPolicy")
    if close_policy is None:
        close_policy = IntradayClosePolicy()
    elif not isinstance(close_policy, IntradayClosePolicy):
        raise TypeError("close_policy must be an IntradayClosePolicy")
    now = _utc(now_utc, "risk evaluation time")
    quote = market.quote
    instrument = market.instrument
    session = market.session

    symbol_positions = tuple(item for item in account.positions if item.symbol == proposal.symbol)
    symbol_orders = tuple(item for item in account.pending_orders if item.symbol == proposal.symbol)
    close_decision = evaluate_intraday_close(
        symbol=proposal.symbol,
        now_utc=now,
        session=session,
        positions=symbol_positions,
        pending_orders=symbol_orders,
        account_state=account.status,
        policy=close_policy,
    )

    reasons: list[Layer4VetoReason] = []
    if account.status is not AccountStateStatus.RECONCILED:
        reasons.append(Layer4VetoReason.ACCOUNT_UNRECONCILED)
    account_age = now - account.as_of_utc
    if account.as_of_utc > now:
        reasons.append(Layer4VetoReason.ACCOUNT_SNAPSHOT_FUTURE)
    elif account_age.total_seconds() > policy.max_account_age_seconds:
        reasons.append(Layer4VetoReason.ACCOUNT_SNAPSHOT_STALE)
    if session is None:
        reasons.append(Layer4VetoReason.SESSION_SCHEDULE_UNAVAILABLE)
    elif close_decision.block_new_entries:
        reasons.append(Layer4VetoReason.SESSION_NOT_ELIGIBLE)
    if (
        proposal.symbol != quote.symbol
        or proposal.symbol != instrument.symbol
        or proposal.tick_size != instrument.tick_size
        or (session is not None and session.symbol != proposal.symbol)
    ):
        reasons.append(Layer4VetoReason.SESSION_IDENTITY_MISMATCH)
    if session is not None:
        if proposal.session_close_utc != session.session_close_utc:
            reasons.append(Layer4VetoReason.PROPOSAL_SESSION_MISMATCH)
        if proposal.expires_at_utc > session.session_close_utc:
            reasons.append(Layer4VetoReason.PROPOSAL_SESSION_MISMATCH)
    if proposal.created_at_utc > now:
        reasons.append(Layer4VetoReason.PROPOSAL_FUTURE)
    if now >= proposal.expires_at_utc:
        reasons.append(Layer4VetoReason.PROPOSAL_EXPIRED)
    if quote.timestamp_utc > now or instrument.conversion_rate_as_of_utc > now:
        reasons.append(Layer4VetoReason.QUOTE_FUTURE)
    else:
        quote_age = now - quote.timestamp_utc
        if (
            quote_age.total_seconds() > policy.max_quote_age_seconds
            or (now - instrument.conversion_rate_as_of_utc).total_seconds()
            > policy.max_quote_age_seconds
        ):
            reasons.append(Layer4VetoReason.QUOTE_STALE)
    if quote.source != proposal.quote_source:
        reasons.append(Layer4VetoReason.QUOTE_SOURCE_CHANGED)
    if quote.timestamp_utc < proposal.quote_time_utc:
        reasons.append(Layer4VetoReason.QUOTE_STALE)
    spread_ticks = quote.spread / instrument.tick_size
    if spread_ticks > policy.max_spread_ticks:
        reasons.append(Layer4VetoReason.SPREAD_EXCEEDED)
    if (
        proposal.side is Layer3Side.BUY and proposal.limit_price >= quote.ask
    ) or (
        proposal.side is Layer3Side.SELL and proposal.limit_price <= quote.bid
    ):
        reasons.append(Layer4VetoReason.LIMIT_NO_LONGER_PASSIVE)
    if proposal.expected_net_edge_atr < policy.minimum_expected_net_edge_atr:
        reasons.append(Layer4VetoReason.NET_EDGE_INSUFFICIENT)

    daily_pnl = account.daily_realized_pnl + account.daily_unrealized_pnl
    daily_loss = max(Decimal(0), -daily_pnl)
    daily_loss_fraction = daily_loss / account.daily_start_equity
    daily_drawdown_fraction = max(
        Decimal(0),
        (account.daily_peak_equity - account.equity) / account.daily_peak_equity,
    )
    if daily_loss_fraction >= policy.max_daily_loss_fraction:
        reasons.append(Layer4VetoReason.DAILY_LOSS_LIMIT)
    if daily_drawdown_fraction >= policy.max_daily_loss_fraction:
        reasons.append(Layer4VetoReason.DAILY_DRAWDOWN_LIMIT)
    if account.daily_trade_count >= policy.max_daily_trades:
        reasons.append(Layer4VetoReason.DAILY_TRADE_LIMIT)
    if len(account.positions) >= policy.max_open_positions:
        reasons.append(Layer4VetoReason.OPEN_POSITION_LIMIT)
    pending_entries = sum(
        order.role is PendingOrderRole.ENTRY for order in account.pending_orders
    )
    if pending_entries >= policy.max_pending_entry_orders:
        reasons.append(Layer4VetoReason.PENDING_ENTRY_LIMIT)

    if reasons:
        return _decision(
            proposal=proposal,
            status=Layer4RiskStatus.VETOED,
            authorization=None,
            reasons=tuple(dict.fromkeys(reasons)),
            now=now,
            close_decision=close_decision,
            account_snapshot_id=account.account_snapshot_id,
            policy_version=policy.policy_version,
            account=account,
            market=market,
            policy=policy,
        )

    stop_distance = market.atr * policy.stop_loss_atr_multiple
    if proposal.side is Layer3Side.BUY:
        stop_price = _round_to_tick(
            proposal.limit_price - stop_distance,
            instrument.tick_size,
            ROUND_FLOOR,
        )
        target_price = _round_to_tick(
            proposal.limit_price + stop_distance * policy.reward_to_risk,
            instrument.tick_size,
            ROUND_CEILING,
        )
    else:
        stop_price = _round_to_tick(
            proposal.limit_price + stop_distance,
            instrument.tick_size,
            ROUND_CEILING,
        )
        target_price = _round_to_tick(
            proposal.limit_price - stop_distance * policy.reward_to_risk,
            instrument.tick_size,
            ROUND_FLOOR,
        )
    if stop_price <= 0 or target_price <= 0:
        reasons.append(Layer4VetoReason.INVALID_PROTECTIVE_PRICE)
        return _decision(
            proposal=proposal,
            status=Layer4RiskStatus.VETOED,
            authorization=None,
            reasons=tuple(reasons),
            now=now,
            close_decision=close_decision,
            account_snapshot_id=account.account_snapshot_id,
            policy_version=policy.policy_version,
            account=account,
            market=market,
            policy=policy,
        )

    actual_stop_distance = abs(proposal.limit_price - stop_price)
    risk_per_unit = (
        actual_stop_distance
        * instrument.contract_size
        * instrument.quote_to_account_rate
    )
    notional_per_unit = (
        proposal.limit_price
        * instrument.contract_size
        * instrument.quote_to_account_rate
    )
    margin_per_unit = notional_per_unit * instrument.margin_rate
    equity = account.equity
    per_trade_risk_budget = equity * policy.max_risk_per_trade_fraction
    total_risk_budget = (
        equity * policy.max_total_open_risk_fraction - account.open_risk_amount
    )
    risk_budget = min(per_trade_risk_budget, total_risk_budget)
    notional_budget = min(
        equity * policy.max_single_order_notional_fraction,
        equity * policy.max_total_leverage - account.open_notional_amount,
    )
    margin_budget = (
        account.free_margin - equity * policy.minimum_free_margin_fraction
    )

    if risk_budget <= 0:
        reasons.append(Layer4VetoReason.TOTAL_OPEN_RISK_LIMIT)
    if notional_budget <= 0:
        reasons.append(Layer4VetoReason.TOTAL_LEVERAGE_LIMIT)
    if margin_budget <= 0:
        reasons.append(Layer4VetoReason.FREE_MARGIN_LIMIT)
    if reasons:
        return _decision(
            proposal=proposal,
            status=Layer4RiskStatus.VETOED,
            authorization=None,
            reasons=tuple(dict.fromkeys(reasons)),
            now=now,
            close_decision=close_decision,
            account_snapshot_id=account.account_snapshot_id,
            policy_version=policy.policy_version,
            account=account,
            market=market,
            policy=policy,
        )

    max_quantity = min(
        risk_budget / risk_per_unit,
        notional_budget / notional_per_unit,
        margin_budget / margin_per_unit,
    )
    quantity = (
        (max_quantity / instrument.quantity_step).to_integral_value(rounding=ROUND_FLOOR)
        * instrument.quantity_step
    )
    if quantity < instrument.minimum_quantity:
        reasons.append(Layer4VetoReason.MINIMUM_QUANTITY_NOT_MET)
        return _decision(
            proposal=proposal,
            status=Layer4RiskStatus.VETOED,
            authorization=None,
            reasons=tuple(reasons),
            now=now,
            close_decision=close_decision,
            account_snapshot_id=account.account_snapshot_id,
            policy_version=policy.policy_version,
            account=account,
            market=market,
            policy=policy,
        )

    risk_amount = quantity * risk_per_unit
    notional_amount = quantity * notional_per_unit
    margin_required = quantity * margin_per_unit
    if risk_amount > per_trade_risk_budget:
        reasons.append(Layer4VetoReason.PER_TRADE_RISK_LIMIT)
    if account.open_risk_amount + risk_amount > equity * policy.max_total_open_risk_fraction:
        reasons.append(Layer4VetoReason.TOTAL_OPEN_RISK_LIMIT)
    if notional_amount > equity * policy.max_single_order_notional_fraction:
        reasons.append(Layer4VetoReason.ORDER_NOTIONAL_LIMIT)
    if account.open_notional_amount + notional_amount > equity * policy.max_total_leverage:
        reasons.append(Layer4VetoReason.TOTAL_LEVERAGE_LIMIT)
    if account.free_margin - margin_required < equity * policy.minimum_free_margin_fraction:
        reasons.append(Layer4VetoReason.FREE_MARGIN_LIMIT)
    if reasons:
        return _decision(
            proposal=proposal,
            status=Layer4RiskStatus.VETOED,
            authorization=None,
            reasons=tuple(dict.fromkeys(reasons)),
            now=now,
            close_decision=close_decision,
            account_snapshot_id=account.account_snapshot_id,
            policy_version=policy.policy_version,
            account=account,
            market=market,
            policy=policy,
        )

    evidence_digest = Layer4RiskEvidence(
        account_snapshot=account,
        market_snapshot=market,
        policy=policy,
    ).digest()
    authorization = Layer4Authorization.create(
        proposal_id=proposal.proposal_id,
        account_snapshot_id=account.account_snapshot_id,
        policy_version=policy.policy_version,
        risk_evidence_digest=evidence_digest,
        symbol=proposal.symbol,
        side=proposal.side,
        account_currency=account.account_currency,
        authorized_quote_source=quote.source,
        authorized_quote_time_utc=quote.timestamp_utc,
        authorized_bid=quote.bid,
        authorized_ask=quote.ask,
        quote_to_account_rate=instrument.quote_to_account_rate,
        conversion_rate_as_of_utc=instrument.conversion_rate_as_of_utc,
        contract_size=instrument.contract_size,
        margin_rate=instrument.margin_rate,
        limit_price=proposal.limit_price,
        tick_size=instrument.tick_size,
        quantity=quantity,
        stop_loss_price=stop_price,
        take_profit_price=target_price,
        risk_amount_account=risk_amount,
        notional_amount_account=notional_amount,
        margin_required_account=margin_required,
        max_slippage_ticks=policy.max_slippage_ticks,
        created_at_utc=now,
        expires_at_utc=min(proposal.expires_at_utc, session.session_close_utc),
        session_close_utc=session.session_close_utc,
    )
    return _decision(
        proposal=proposal,
        status=Layer4RiskStatus.AUTHORIZED,
        authorization=authorization,
        reasons=(),
        now=now,
        close_decision=close_decision,
        account_snapshot_id=account.account_snapshot_id,
        policy_version=policy.policy_version,
        account=account,
        market=market,
        policy=policy,
    )
