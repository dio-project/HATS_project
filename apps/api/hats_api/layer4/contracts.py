"""Deterministic Layer 4 risk inputs, policy and authorization contracts."""
from __future__ import annotations

import os
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from hats_api.layer3.contracts import EntrySide


def _finite_decimal(value: Decimal, name: str) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError(f"{name} must be a finite Decimal")
    return value


def _utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


class AccountReconciliationStatus(StrEnum):
    RECONCILED = "reconciled"
    UNRECONCILED = "unreconciled"


class Layer4RiskPolicy(BaseModel):
    """Every monetary and exposure threshold is mandatory; no implicit defaults."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_risk_per_trade_fraction: Decimal = Field(gt=0, lt=1)
    max_daily_drawdown_fraction: Decimal = Field(gt=0, lt=1)
    max_daily_trades: int = Field(ge=1)
    max_open_positions: int = Field(ge=1)
    max_open_orders: int = Field(ge=1)
    max_leverage: Decimal = Field(gt=0)
    max_notional_account_currency: Decimal = Field(gt=0)
    max_spread_price: Decimal = Field(gt=0)
    max_quote_age_seconds: int = Field(ge=1)
    max_account_state_age_seconds: int = Field(ge=1)
    max_signal_age_seconds: int = Field(ge=1)
    authorization_ttl_seconds: int = Field(ge=1)
    stop_loss_atr: Decimal = Field(gt=0)
    take_profit_atr: Decimal = Field(gt=0)
    minimum_reward_risk_ratio: Decimal = Field(gt=0)
    max_entry_drift_atr: Decimal = Field(gt=0)

    @field_validator(
        "max_daily_trades",
        "max_open_positions",
        "max_open_orders",
        "max_quote_age_seconds",
        "max_account_state_age_seconds",
        "max_signal_age_seconds",
        "authorization_ttl_seconds",
        mode="before",
    )
    @classmethod
    def reject_boolean_limits(cls, value):
        if isinstance(value, bool):
            raise ValueError("risk policy counts and durations must be integers, not booleans")
        return value

    @field_validator(
        "max_risk_per_trade_fraction",
        "max_daily_drawdown_fraction",
        "max_leverage",
        "max_notional_account_currency",
        "max_spread_price",
        "stop_loss_atr",
        "take_profit_atr",
        "minimum_reward_risk_ratio",
        "max_entry_drift_atr",
    )
    @classmethod
    def finite_policy_decimals(cls, value: Decimal, info) -> Decimal:
        return _finite_decimal(value, info.field_name)

    @model_validator(mode="after")
    def validate_reward_risk(self) -> Layer4RiskPolicy:
        if self.take_profit_atr / self.stop_loss_atr < self.minimum_reward_risk_ratio:
            raise ValueError(
                "Layer 4 take-profit/stop-loss ratio is below minimum_reward_risk_ratio"
            )
        return self

    @classmethod
    def from_env(cls) -> Layer4RiskPolicy:
        """Load all hard limits explicitly; missing environment values fail closed."""
        decimal_fields = (
            "max_risk_per_trade_fraction",
            "max_daily_drawdown_fraction",
            "max_leverage",
            "max_notional_account_currency",
            "max_spread_price",
            "stop_loss_atr",
            "take_profit_atr",
            "minimum_reward_risk_ratio",
            "max_entry_drift_atr",
        )
        integer_fields = (
            "max_daily_trades",
            "max_open_positions",
            "max_open_orders",
            "max_quote_age_seconds",
            "max_account_state_age_seconds",
            "max_signal_age_seconds",
            "authorization_ttl_seconds",
        )
        values: dict[str, object] = {}
        for name in decimal_fields:
            env_name = f"HATS_L4_{name.upper()}"
            raw = os.environ.get(env_name)
            if raw is None or not raw.strip():
                raise ValueError(f"required Layer 4 setting {env_name} is missing")
            try:
                values[name] = Decimal(raw)
            except Exception as exc:
                raise ValueError(f"Layer 4 setting {env_name} must be Decimal") from exc
        for name in integer_fields:
            env_name = f"HATS_L4_{name.upper()}"
            raw = os.environ.get(env_name)
            if raw is None or not raw.strip():
                raise ValueError(f"required Layer 4 setting {env_name} is missing")
            try:
                values[name] = int(raw)
            except ValueError as exc:
                raise ValueError(f"Layer 4 setting {env_name} must be an integer") from exc
        return cls.model_validate(values)


class RiskAccountSnapshot(BaseModel):
    """Broker snapshot; leverage/margin must include all live positions and orders."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    account_id: str = Field(min_length=1, max_length=128)
    account_currency: str = Field(min_length=3, max_length=8)
    session_id: str = Field(min_length=1, max_length=128)
    session_schedule_version: str = Field(min_length=1, max_length=128)
    balance: Decimal
    equity: Decimal
    session_start_equity: Decimal
    available_margin: Decimal
    current_leverage: Decimal
    daily_trade_count: int = Field(ge=0)
    open_position_count: int = Field(ge=0)
    open_order_count: int = Field(ge=0)
    reconciliation_status: AccountReconciliationStatus
    broker_connected: bool
    as_of_utc: datetime

    @field_validator(
        "daily_trade_count",
        "open_position_count",
        "open_order_count",
        mode="before",
    )
    @classmethod
    def reject_boolean_counters(cls, value):
        if isinstance(value, bool):
            raise ValueError("account counters must be integers, not booleans")
        return value

    @field_validator(
        "balance",
        "equity",
        "session_start_equity",
        "available_margin",
        "current_leverage",
    )
    @classmethod
    def validate_account_decimals(cls, value: Decimal, info) -> Decimal:
        return _finite_decimal(value, info.field_name)

    @field_validator("session_id", "session_schedule_version")
    @classmethod
    def normalize_session_identifiers(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("session identifiers must not be empty")
        return normalized

    @field_validator("account_id")
    @classmethod
    def normalize_account_id(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("account_id must not be empty")
        return normalized

    @field_validator("account_currency")
    @classmethod
    def normalize_account_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("account_currency must not be empty")
        return normalized

    @field_validator("as_of_utc")
    @classmethod
    def normalize_account_timestamp(cls, value: datetime) -> datetime:
        return _utc(value, "as_of_utc")


class RiskInstrumentMetadata(BaseModel):
    """Broker-sourced account-currency conversion and quantity increments."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=3, max_length=20)
    account_currency: str = Field(min_length=3, max_length=8)
    tick_size: Decimal = Field(gt=0)
    quantity_step: Decimal = Field(gt=0)
    minimum_quantity: Decimal = Field(gt=0)
    maximum_quantity: Decimal = Field(gt=0)
    risk_value_per_price_unit: Decimal = Field(gt=0)
    notional_value_per_unit: Decimal = Field(gt=0)
    margin_required_per_unit: Decimal = Field(gt=0)
    round_trip_cost_per_unit: Decimal = Field(ge=0)

    @field_validator(
        "tick_size",
        "quantity_step",
        "minimum_quantity",
        "maximum_quantity",
        "risk_value_per_price_unit",
        "notional_value_per_unit",
        "margin_required_per_unit",
        "round_trip_cost_per_unit",
    )
    @classmethod
    def finite_instrument_decimals(cls, value: Decimal, info) -> Decimal:
        return _finite_decimal(value, info.field_name)

    @field_validator("account_currency")
    @classmethod
    def normalize_instrument_currency(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("account_currency must not be empty")
        return normalized

    @field_validator("symbol")
    @classmethod
    def normalize_instrument_symbol(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", normalized):
            raise ValueError("symbol must be a normalized instrument identifier")
        return normalized

    @model_validator(mode="after")
    def validate_quantity_bounds(self) -> RiskInstrumentMetadata:
        if self.maximum_quantity < self.minimum_quantity:
            raise ValueError("maximum_quantity must be >= minimum_quantity")
        if self.minimum_quantity % self.quantity_step != 0:
            raise ValueError("minimum_quantity must align to quantity_step")
        if self.maximum_quantity % self.quantity_step != 0:
            raise ValueError("maximum_quantity must align to quantity_step")
        return self


class RiskMarketSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    symbol: str = Field(min_length=3, max_length=20)
    source: str = Field(min_length=1, max_length=100)
    bid: Decimal = Field(gt=0)
    ask: Decimal = Field(gt=0)
    quote_available_at_utc: datetime

    @field_validator("bid", "ask")
    @classmethod
    def finite_quote_decimals(cls, value: Decimal, info) -> Decimal:
        return _finite_decimal(value, info.field_name)

    @field_validator("symbol")
    @classmethod
    def normalize_market_symbol(cls, value: str) -> str:
        return value.strip().upper()

    @field_validator("source")
    @classmethod
    def normalize_market_source(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("source must not be empty")
        return normalized

    @field_validator("quote_available_at_utc")
    @classmethod
    def normalize_market_timestamps(cls, value: datetime, info) -> datetime:
        return _utc(value, info.field_name)

    @model_validator(mode="after")
    def validate_market_quote(self) -> RiskMarketSnapshot:
        if self.ask <= self.bid:
            raise ValueError("market ask must exceed bid")
        return self


class Layer4RiskAuthorization(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    authorization_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    authorization_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    proposal_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    account_id: str = Field(min_length=1, max_length=128)
    symbol: str = Field(min_length=3, max_length=20)
    source: str = Field(min_length=1, max_length=100)
    side: EntrySide
    authorized_quantity: Decimal = Field(gt=0)
    entry_price: Decimal = Field(gt=0)
    stop_loss_price: Decimal = Field(gt=0)
    take_profit_price: Decimal = Field(gt=0)
    risk_budget: Decimal = Field(gt=0)
    expected_max_loss: Decimal = Field(gt=0)
    notional_account_currency: Decimal = Field(gt=0)
    projected_leverage: Decimal = Field(gt=0)
    issued_at_utc: datetime
    expires_at_utc: datetime
    session_close_at_utc: datetime
    session_id: str = Field(min_length=1, max_length=128)
    session_schedule_version: str = Field(min_length=1, max_length=128)
    policy_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    proposal_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    account_snapshot_at_utc: datetime
    market_snapshot_at_utc: datetime

    @field_validator(
        "authorized_quantity",
        "entry_price",
        "stop_loss_price",
        "take_profit_price",
        "risk_budget",
        "expected_max_loss",
        "notional_account_currency",
        "projected_leverage",
    )
    @classmethod
    def finite_authorization_decimals(cls, value: Decimal, info) -> Decimal:
        return _finite_decimal(value, info.field_name)

    @field_validator(
        "issued_at_utc",
        "expires_at_utc",
        "session_close_at_utc",
        "account_snapshot_at_utc",
        "market_snapshot_at_utc",
    )
    @classmethod
    def normalize_authorization_timestamps(cls, value: datetime, info) -> datetime:
        return _utc(value, info.field_name)

    @model_validator(mode="after")
    def validate_authorization_lifetime(self) -> Layer4RiskAuthorization:
        if self.expires_at_utc <= self.issued_at_utc:
            raise ValueError("authorization expiry must follow issue time")
        if self.expires_at_utc >= self.session_close_at_utc:
            raise ValueError("authorization must expire before broker session close")
        if self.expected_max_loss > self.risk_budget:
            raise ValueError("authorized loss exceeds risk budget")
        return self
