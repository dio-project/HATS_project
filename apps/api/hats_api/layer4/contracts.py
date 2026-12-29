"""Deterministic Layer 4 risk inputs, policy and authorization contracts."""
from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Literal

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
    max_blackout_config_age_seconds: int = Field(ge=1)
    authorization_ttl_seconds: int = Field(ge=1)
    stop_loss_atr: Decimal = Field(gt=0)
    take_profit_atr: Decimal = Field(gt=0)
    minimum_reward_risk_ratio: Decimal = Field(gt=0)
    max_entry_drift_atr: Decimal = Field(gt=0)
    max_limit_offset_atr: Decimal = Field(gt=0)

    @field_validator(
        "max_daily_trades",
        "max_open_positions",
        "max_open_orders",
        "max_quote_age_seconds",
        "max_account_state_age_seconds",
        "max_signal_age_seconds",
        "max_blackout_config_age_seconds",
        "authorization_ttl_seconds",
        mode="before",
    )
    @classmethod
    def reject_boolean_limits(cls, value):
        if isinstance(value, bool):
            raise TypeError("risk policy counts and durations must be integers, not booleans")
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
        "max_limit_offset_atr",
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
            "max_limit_offset_atr",
        )
        integer_fields = (
            "max_daily_trades",
            "max_open_positions",
            "max_open_orders",
            "max_quote_age_seconds",
            "max_account_state_age_seconds",
            "max_signal_age_seconds",
            "max_blackout_config_age_seconds",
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
    aggregate_open_risk_account_currency: Decimal = Field(ge=0)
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
            raise TypeError("account counters must be integers, not booleans")
        return value

    @field_validator(
        "balance",
        "equity",
        "session_start_equity",
        "aggregate_open_risk_account_currency",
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


class PositionSide(StrEnum):
    LONG = "long"
    SHORT = "short"


class ExitTrigger(StrEnum):
    SESSION_CLOSE = "session_close"
    DAILY_DRAWDOWN = "daily_drawdown"
    EMERGENCY_RISK = "emergency_risk"


class ExitOrderType(StrEnum):
    MARKETABLE_LIMIT_IOC = "marketable_limit_ioc"
    MARKET_IOC = "market_ioc"


class Layer4PositionSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    position_id: str = Field(min_length=1, max_length=128)
    symbol: str = Field(min_length=3, max_length=20)
    side: PositionSide
    quantity: Decimal = Field(gt=0)
    opened_at_utc: datetime

    @field_validator("position_id", "symbol")
    @classmethod
    def normalize_position_identifiers(cls, value: str) -> str:
        normalized = value.strip().upper()
        if not normalized:
            raise ValueError("position identifiers must not be empty")
        return normalized

    @field_validator("quantity")
    @classmethod
    def validate_position_quantity(cls, value: Decimal) -> Decimal:
        return _finite_decimal(value, "quantity")

    @field_validator("opened_at_utc")
    @classmethod
    def normalize_position_opened_at(cls, value: datetime) -> datetime:
        return _utc(value, "opened_at_utc")


class Layer4ExitPolicy(BaseModel):
    """Normal exits are marketable IOC limits; emergency fallback is market IOC."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    maximum_slippage_price: Decimal = Field(gt=0)
    emergency_market_exit_lead_seconds: int = Field(ge=1)
    emergency_market_exit_enabled: bool

    @field_validator("maximum_slippage_price")
    @classmethod
    def validate_maximum_slippage(cls, value: Decimal) -> Decimal:
        return _finite_decimal(value, "maximum_slippage_price")

    @field_validator("emergency_market_exit_lead_seconds", mode="before")
    @classmethod
    def reject_boolean_exit_deadline(cls, value):
        if isinstance(value, bool):
            raise TypeError("emergency market exit lead must be an integer")
        return value

    @field_validator("emergency_market_exit_enabled")
    @classmethod
    def require_emergency_market_exit(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError(
                "emergency market exit must be enabled to enforce no-overnight policy"
            )
        return value

    @classmethod
    def from_env(cls) -> Layer4ExitPolicy:
        decimal_name = "HATS_L4_EXIT_MAXIMUM_SLIPPAGE_PRICE"
        seconds_name = "HATS_L4_EXIT_EMERGENCY_MARKET_EXIT_LEAD_SECONDS"
        enabled_name = "HATS_L4_EXIT_EMERGENCY_MARKET_EXIT_ENABLED"
        raw_slippage = os.environ.get(decimal_name)
        raw_seconds = os.environ.get(seconds_name)
        raw_enabled = os.environ.get(enabled_name)
        for name, raw in (
            (decimal_name, raw_slippage),
            (seconds_name, raw_seconds),
            (enabled_name, raw_enabled),
        ):
            if raw is None or not raw.strip():
                raise ValueError(f"required Layer 4 exit setting {name} is missing")
        if raw_enabled.strip().lower() not in {"true", "1", "yes"}:
            raise ValueError("emergency market exit must be explicitly enabled")
        try:
            slippage = Decimal(raw_slippage)
            seconds = int(raw_seconds)
        except Exception as exc:
            raise ValueError("Layer 4 exit settings have invalid numeric values") from exc
        return cls(
            maximum_slippage_price=slippage,
            emergency_market_exit_lead_seconds=seconds,
            emergency_market_exit_enabled=True,
        )


class Layer4ExitOrderPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    position_id: str = Field(min_length=1, max_length=128)
    symbol: str = Field(min_length=3, max_length=20)
    side: EntrySide
    quantity: Decimal = Field(gt=0)
    order_type: ExitOrderType
    limit_price: Decimal | None = Field(default=None, gt=0)
    time_in_force: str = Field(default="IOC", pattern=r"^IOC$")
    trigger: ExitTrigger
    emergency: bool
    retain_protective_orders_until_flat: Literal[True] = True
    reduce_only: Literal[True] = True
    issued_at_utc: datetime
    session_close_at_utc: datetime

    @field_validator("quantity", "limit_price")
    @classmethod
    def validate_exit_decimals(cls, value: Decimal | None, info):
        return _finite_decimal(value, info.field_name) if value is not None else None

    @field_validator("issued_at_utc", "session_close_at_utc")
    @classmethod
    def normalize_exit_timestamps(cls, value: datetime, info) -> datetime:
        return _utc(value, info.field_name)

    @model_validator(mode="after")
    def validate_exit_order_type(self) -> Layer4ExitOrderPlan:
        if (
            self.order_type is ExitOrderType.MARKETABLE_LIMIT_IOC
            and (self.limit_price is None or self.emergency)
        ):
            raise ValueError("normal close requires a non-emergency limit price")
        if (
            self.order_type is ExitOrderType.MARKET_IOC
            and (self.limit_price is not None or not self.emergency)
        ):
            raise ValueError("emergency market close must not carry a limit price")
        return self


class ManualBlackoutWindow(BaseModel):
    """Operator-authored UTC blackout; symbols=None applies to every instrument."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    window_id: str = Field(min_length=1, max_length=128)
    starts_at_utc: datetime
    ends_at_utc: datetime
    reason: str = Field(min_length=1, max_length=500)
    symbols: tuple[str, ...] | None = None

    @field_validator("window_id", "reason")
    @classmethod
    def normalize_blackout_text(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("blackout window identifiers and reason must not be empty")
        return normalized

    @field_validator("symbols")
    @classmethod
    def normalize_blackout_symbols(
        cls,
        value: tuple[str, ...] | None,
    ) -> tuple[str, ...] | None:
        if value is None:
            return None
        normalized = tuple(sorted({item.strip().upper() for item in value if item.strip()}))
        if not normalized:
            raise ValueError("symbols must be None or contain at least one symbol")
        return normalized

    @field_validator("starts_at_utc", "ends_at_utc")
    @classmethod
    def normalize_blackout_timestamps(cls, value: datetime, info) -> datetime:
        return _utc(value, info.field_name)

    @model_validator(mode="after")
    def validate_blackout_interval(self) -> ManualBlackoutWindow:
        if self.ends_at_utc <= self.starts_at_utc:
            raise ValueError("blackout end must follow blackout start")
        return self

    def applies_to(self, symbol: str, now_utc: datetime) -> bool:
        now = _utc(now_utc, "now_utc")
        return (
            self.starts_at_utc <= now < self.ends_at_utc
            and (self.symbols is None or symbol.strip().upper() in self.symbols)
        )


class ManualBlackoutConfiguration(BaseModel):
    """Versioned, manually maintained blackout schedule; no external calendar feed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(ge=1)
    windows: tuple[ManualBlackoutWindow, ...]
    updated_at_utc: datetime

    @field_validator("version", mode="before")
    @classmethod
    def reject_boolean_version(cls, value):
        if isinstance(value, bool):
            raise TypeError("blackout config version must be an integer")
        return value

    @field_validator("updated_at_utc")
    @classmethod
    def normalize_blackout_config_timestamp(cls, value: datetime) -> datetime:
        return _utc(value, "updated_at_utc")

    @model_validator(mode="after")
    def validate_unique_window_ids(self) -> ManualBlackoutConfiguration:
        ids = [window.window_id for window in self.windows]
        if len(ids) != len(set(ids)):
            raise ValueError("blackout window IDs must be unique")
        return self

    @property
    def sha256(self) -> str:
        payload = json.dumps(
            {
                "version": self.version,
                "updated_at_utc": self.updated_at_utc.isoformat(),
                "windows": [
                    item.model_dump(mode="json") for item in self.windows
                ],
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def active_windows(
        self,
        symbol: str,
        now_utc: datetime,
    ) -> tuple[ManualBlackoutWindow, ...]:
        return tuple(
            window for window in self.windows if window.applies_to(symbol, now_utc)
        )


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
    blackout_config_version: int = Field(ge=1)
    blackout_config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    policy_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    proposal_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    account_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    market_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    instrument_metadata_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    session_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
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
