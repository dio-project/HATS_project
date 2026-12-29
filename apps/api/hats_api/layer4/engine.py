"""Deterministic Layer 4 veto, position sizing and intraday position guard."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from hats_api.layer3.contracts import EntrySide, Layer3LimitOrderProposal
from hats_api.layer4.contracts import (
    AccountReconciliationStatus,
    ExitOrderType,
    ExitTrigger,
    Layer4ExitOrderPlan,
    Layer4ExitPolicy,
    Layer4PositionSnapshot,
    Layer4RiskAuthorization,
    Layer4RiskPolicy,
    ManualBlackoutConfiguration,
    PositionSide,
    RiskAccountSnapshot,
    RiskInstrumentMetadata,
    RiskMarketSnapshot,
)
from hats_api.layer4.intraday_close import (
    AccountStateStatus,
    IntradayClosePolicy,
    IntradayCloseStatus,
    OpenPosition,
    PendingOrder,
    PendingOrderRole,
    TradingSessionWindow,
    evaluate_intraday_close,
)


@dataclass(frozen=True, slots=True)
class Layer4RiskDecision:
    authorization: Layer4RiskAuthorization | None
    veto_reasons: tuple[str, ...]

    @property
    def authorized(self) -> bool:
        return self.authorization is not None


@dataclass(frozen=True, slots=True)
class Layer4PositionGuardDecision:
    halt_new_entries: bool
    force_flatten: bool
    manual_intervention_required: bool
    cancel_pending_entry_ids: tuple[str, ...]
    close_position_ids: tuple[str, ...]
    reconcile_required: bool
    close_deadline_utc: datetime | None
    intraday_status: IntradayCloseStatus
    reasons: tuple[str, ...]


def _utc(value: datetime, name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be timezone-aware")
    return value.astimezone(UTC)


def _digest(value: object) -> str:
    serialized = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _floor_step(value: Decimal, step: Decimal) -> Decimal:
    return (value / step).to_integral_value(rounding=ROUND_FLOOR) * step


def _round_stop_price(
    entry: Decimal,
    distance: Decimal,
    tick: Decimal,
    side: EntrySide,
) -> Decimal:
    raw = entry - distance if side is EntrySide.BUY else entry + distance
    rounding = ROUND_FLOOR if side is EntrySide.BUY else ROUND_CEILING
    return (raw / tick).to_integral_value(rounding=rounding) * tick


def _round_target_price(
    entry: Decimal,
    distance: Decimal,
    tick: Decimal,
    side: EntrySide,
) -> Decimal:
    raw = entry + distance if side is EntrySide.BUY else entry - distance
    rounding = ROUND_CEILING if side is EntrySide.BUY else ROUND_FLOOR
    return (raw / tick).to_integral_value(rounding=rounding) * tick


@dataclass(frozen=True, slots=True)
class Layer4ExitPlanDecision:
    plan: Layer4ExitOrderPlan | None
    manual_intervention_required: bool
    retry_after_utc: datetime | None
    reason: str


class Layer4ExitPlanner:
    """Plan bounded IOC exits and a mandatory market-IOC emergency fallback."""

    def __init__(
        self,
        exit_policy: Layer4ExitPolicy,
        risk_policy: Layer4RiskPolicy,
        intraday_close_policy: IntradayClosePolicy | None = None,
    ) -> None:
        if intraday_close_policy is None:
            intraday_close_policy = IntradayClosePolicy()
        if not isinstance(exit_policy, Layer4ExitPolicy):
            raise TypeError("exit_policy must be Layer4ExitPolicy")
        if not isinstance(risk_policy, Layer4RiskPolicy):
            raise TypeError("risk_policy must be Layer4RiskPolicy")
        if not isinstance(intraday_close_policy, IntradayClosePolicy):
            raise TypeError("intraday_close_policy must be IntradayClosePolicy")
        if (
            exit_policy.emergency_market_exit_lead_seconds
            >= intraday_close_policy.preclose_cutoff.total_seconds()
        ):
            raise ValueError(
                "emergency market exit deadline must follow the normal pre-close cutoff"
            )
        self.exit_policy = exit_policy
        self.risk_policy = risk_policy
        self.intraday_close_policy = intraday_close_policy

    def plan(
        self,
        position: Layer4PositionSnapshot,
        market: RiskMarketSnapshot,
        instrument: RiskInstrumentMetadata,
        session: TradingSessionWindow | None,
        *,
        trigger: ExitTrigger,
        now_utc: datetime,
        broker_market_ioc_supported: bool,
    ) -> Layer4ExitPlanDecision:
        if not isinstance(position, Layer4PositionSnapshot):
            raise TypeError("position must be Layer4PositionSnapshot")
        if not isinstance(market, RiskMarketSnapshot):
            raise TypeError("market must be RiskMarketSnapshot")
        if not isinstance(instrument, RiskInstrumentMetadata):
            raise TypeError("instrument must be RiskInstrumentMetadata")
        if not isinstance(trigger, ExitTrigger):
            raise TypeError("trigger must be ExitTrigger")
        if not isinstance(broker_market_ioc_supported, bool):
            raise TypeError("broker_market_ioc_supported must be bool")
        now = _utc(now_utc, "now_utc")
        if session is None:
            return Layer4ExitPlanDecision(
                None,
                True,
                None,
                "broker_session_schedule_unavailable",
            )
        if not isinstance(session, TradingSessionWindow):
            raise TypeError("session must be TradingSessionWindow or None")
        if (
            position.symbol != market.symbol
            or position.symbol != instrument.symbol
            or position.symbol != session.symbol
        ):
            return Layer4ExitPlanDecision(None, True, None, "exit_instrument_mismatch")
        if position.opened_at_utc > now or position.quantity <= 0:
            return Layer4ExitPlanDecision(None, True, None, "invalid_open_position_snapshot")
        if position.quantity % instrument.quantity_step != 0:
            return Layer4ExitPlanDecision(
                None,
                True,
                None,
                "position_quantity_not_aligned_to_broker_step",
            )
        if now < session.session_open_utc:
            return Layer4ExitPlanDecision(
                None,
                False,
                session.session_open_utc,
                "wait_for_session_open_to_close_carried_position",
            )
        if now >= session.session_close_utc:
            return Layer4ExitPlanDecision(
                None,
                True,
                None,
                "session_closed_with_open_position",
            )

        emergency_cutoff = (
            session.session_close_utc
            - timedelta(seconds=self.exit_policy.emergency_market_exit_lead_seconds)
        )
        emergency = (
            trigger in {ExitTrigger.DAILY_DRAWDOWN, ExitTrigger.EMERGENCY_RISK}
            or now >= emergency_cutoff
        )
        if emergency:
            if not self.exit_policy.emergency_market_exit_enabled:
                return Layer4ExitPlanDecision(
                    None,
                    True,
                    None,
                    "emergency_market_exit_disabled",
                )
            if not broker_market_ioc_supported:
                return Layer4ExitPlanDecision(
                    None,
                    True,
                    None,
                    "broker_market_ioc_unsupported",
                )
            return Layer4ExitPlanDecision(
                Layer4ExitOrderPlan(
                    position_id=position.position_id,
                    symbol=position.symbol,
                    side=(
                        EntrySide.SELL
                        if position.side is PositionSide.LONG
                        else EntrySide.BUY
                    ),
                    quantity=position.quantity,
                    order_type=ExitOrderType.MARKET_IOC,
                    limit_price=None,
                    trigger=trigger,
                    emergency=True,
                    issued_at_utc=now,
                    session_close_at_utc=session.session_close_utc,
                ),
                False,
                None,
                "emergency_market_ioc",
            )

        quote_age = (now - market.quote_available_at_utc).total_seconds()
        if quote_age < 0 or quote_age > self.risk_policy.max_quote_age_seconds:
            return Layer4ExitPlanDecision(
                None,
                False,
                now + timedelta(seconds=1),
                "exit_quote_stale_retry",
            )
        if market.ask <= market.bid:
            return Layer4ExitPlanDecision(
                None,
                False,
                now + timedelta(seconds=1),
                "exit_quote_invalid_retry",
            )

        if position.side is PositionSide.LONG:
            close_side = EntrySide.SELL
            limit_price = (
                market.bid / instrument.tick_size
            ).to_integral_value(rounding=ROUND_FLOOR) * instrument.tick_size
            minimum_acceptable_price = (
                market.bid - self.exit_policy.maximum_slippage_price
            )
            if limit_price < minimum_acceptable_price:
                return Layer4ExitPlanDecision(
                    None,
                    False,
                    now + timedelta(seconds=1),
                    "exit_price_collar_has_no_marketable_tick",
                )
        else:
            close_side = EntrySide.BUY
            limit_price = (
                market.ask / instrument.tick_size
            ).to_integral_value(rounding=ROUND_CEILING) * instrument.tick_size
            maximum_acceptable_price = (
                market.ask + self.exit_policy.maximum_slippage_price
            )
            if limit_price > maximum_acceptable_price:
                return Layer4ExitPlanDecision(
                    None,
                    False,
                    now + timedelta(seconds=1),
                    "exit_price_collar_has_no_marketable_tick",
                )
        if limit_price <= 0:
            return Layer4ExitPlanDecision(
                None,
                True,
                None,
                "exit_price_collar_invalid",
            )
        return Layer4ExitPlanDecision(
            Layer4ExitOrderPlan(
                position_id=position.position_id,
                symbol=position.symbol,
                side=close_side,
                quantity=position.quantity,
                order_type=ExitOrderType.MARKETABLE_LIMIT_IOC,
                limit_price=limit_price,
                trigger=trigger,
                emergency=False,
                issued_at_utc=now,
                session_close_at_utc=session.session_close_utc,
            ),
            False,
            None,
            "marketable_limit_ioc",
        )


class Layer4RiskEngine:
    """Hard-coded veto authority; no predictive model or broker command is invoked."""

    def __init__(
        self,
        policy: Layer4RiskPolicy,
        intraday_close_policy: IntradayClosePolicy | None = None,
    ) -> None:
        if intraday_close_policy is None:
            intraday_close_policy = IntradayClosePolicy()
        if not isinstance(policy, Layer4RiskPolicy):
            raise TypeError("policy must be Layer4RiskPolicy")
        if not isinstance(intraday_close_policy, IntradayClosePolicy):
            raise TypeError("intraday_close_policy must be IntradayClosePolicy")
        self.policy = policy
        self.intraday_close_policy = intraday_close_policy

    def authorize(
        self,
        proposal: Layer3LimitOrderProposal,
        account: RiskAccountSnapshot,
        instrument: RiskInstrumentMetadata,
        market: RiskMarketSnapshot,
        *,
        session: TradingSessionWindow | None,
        blackout_configuration: ManualBlackoutConfiguration | None,
        now_utc: datetime,
    ) -> Layer4RiskDecision:
        if not isinstance(proposal, Layer3LimitOrderProposal):
            raise TypeError("proposal must be Layer3LimitOrderProposal")
        if not isinstance(account, RiskAccountSnapshot):
            raise TypeError("account must be RiskAccountSnapshot")
        if not isinstance(instrument, RiskInstrumentMetadata):
            raise TypeError("instrument must be RiskInstrumentMetadata")
        if not isinstance(market, RiskMarketSnapshot):
            raise TypeError("market must be RiskMarketSnapshot")
        if blackout_configuration is None:
            return Layer4RiskDecision(
                None,
                ("manual_blackout_configuration_unavailable",),
            )
        if not isinstance(blackout_configuration, ManualBlackoutConfiguration):
            raise TypeError(
                "blackout_configuration must be ManualBlackoutConfiguration or None"
            )
        if session is None:
            return Layer4RiskDecision(None, ("broker_session_schedule_unavailable",))
        if not isinstance(session, TradingSessionWindow):
            raise TypeError("session must be TradingSessionWindow or None")
        now = _utc(now_utc, "now_utc")
        reasons: list[str] = []

        account_age = (now - account.as_of_utc).total_seconds()
        quote_age = (now - market.quote_available_at_utc).total_seconds()
        signal_age = (now - proposal.reference_time_utc).total_seconds()
        drawdown = max(Decimal(0), account.session_start_equity - account.equity)
        daily_loss_limit = (
            account.session_start_equity * self.policy.max_daily_drawdown_fraction
        )
        remaining_daily_loss = (
            daily_loss_limit
            - drawdown
            - account.aggregate_open_risk_account_currency
        )
        close_cutoff = (
            session.session_close_utc
            - self.intraday_close_policy.preclose_cutoff
        )

        if not account.broker_connected:
            reasons.append("broker_disconnected")
        if account.reconciliation_status != AccountReconciliationStatus.RECONCILED:
            reasons.append("account_not_reconciled")
        if account_age < 0 or account_age > self.policy.max_account_state_age_seconds:
            reasons.append("account_snapshot_stale")
        if (
            account.balance <= 0
            or account.equity <= 0
            or account.session_start_equity <= 0
        ):
            reasons.append("account_equity_invalid")
        if account.available_margin <= 0:
            reasons.append("available_margin_exhausted")
        if account.current_leverage < 0:
            reasons.append("account_leverage_invalid")
        if account.daily_trade_count >= self.policy.max_daily_trades:
            reasons.append("maximum_daily_trades_reached")
        if account.open_position_count >= self.policy.max_open_positions:
            reasons.append("maximum_open_positions_reached")
        if account.open_order_count >= self.policy.max_open_orders:
            reasons.append("maximum_open_orders_reached")
        if remaining_daily_loss <= 0:
            reasons.append("daily_drawdown_limit_reached")
        if account.current_leverage >= self.policy.max_leverage:
            reasons.append("maximum_leverage_reached")

        if session.symbol != proposal.symbol or session.symbol != market.symbol:
            reasons.append("broker_session_symbol_mismatch")
        blackout_config_age = (
            now - blackout_configuration.updated_at_utc
        ).total_seconds()
        if (
            blackout_config_age < 0
            or blackout_config_age > self.policy.max_blackout_config_age_seconds
        ):
            reasons.append("manual_blackout_configuration_stale")
        elif blackout_configuration.active_windows(proposal.symbol, now):
            reasons.append("manual_blackout_active")
        if (
            account.session_id != session.session_id
            or account.session_schedule_version != session.schedule_version
        ):
            reasons.append("account_session_mismatch")
        if proposal.session_close_at_utc != session.session_close_utc:
            reasons.append("broker_session_mismatch")
        if now < session.session_open_utc:
            reasons.append("outside_broker_session")
        if now >= session.session_close_utc:
            reasons.append("broker_session_closed")
        if now >= close_cutoff:
            reasons.append("intraday_close_buffer_reached")
        if proposal.expires_at_utc > close_cutoff:
            reasons.append("proposal_expiry_exceeds_intraday_cutoff")

        if proposal.symbol != instrument.symbol or proposal.symbol != market.symbol:
            reasons.append("instrument_symbol_mismatch")
        if proposal.source != market.source:
            reasons.append("market_source_mismatch")
        if proposal.tick_size != instrument.tick_size:
            reasons.append("instrument_tick_size_mismatch")
        if account.account_currency != instrument.account_currency:
            reasons.append("instrument_account_currency_mismatch")
        if quote_age < 0 or quote_age > self.policy.max_quote_age_seconds:
            reasons.append("market_quote_stale")
        if market.ask <= market.bid:
            reasons.append("invalid_market_quote")
        elif market.ask - market.bid > self.policy.max_spread_price:
            reasons.append("maximum_spread_exceeded")
        if signal_age < 0 or signal_age > self.policy.max_signal_age_seconds:
            reasons.append("phase_signal_stale")
        if proposal.created_at_utc > now or proposal.expires_at_utc <= now:
            reasons.append("proposal_expired_or_not_yet_active")
        if (
            proposal.side is EntrySide.BUY
            and proposal.limit_price >= market.ask
        ):
            reasons.append("buy_limit_is_marketable")
        if (
            proposal.side is EntrySide.SELL
            and proposal.limit_price <= market.bid
        ):
            reasons.append("sell_limit_is_marketable")
        if market.bid > 0 and market.ask > market.bid:
            midpoint = (market.bid + market.ask) / Decimal(2)
            drift = abs(midpoint - proposal.reference_mid_price) / proposal.atr
            limit_offset = abs(midpoint - proposal.limit_price) / proposal.atr
            if drift > self.policy.max_entry_drift_atr:
                reasons.append("entry_price_drift_exceeded")
            if limit_offset > self.policy.max_limit_offset_atr:
                reasons.append("maximum_limit_offset_exceeded")

        if reasons:
            return Layer4RiskDecision(None, tuple(dict.fromkeys(reasons)))

        stop_distance = self.policy.stop_loss_atr * proposal.atr
        target_distance = self.policy.take_profit_atr * proposal.atr
        stop_price = _round_stop_price(
            proposal.limit_price,
            stop_distance,
            instrument.tick_size,
            proposal.side,
        )
        target_price = _round_target_price(
            proposal.limit_price,
            target_distance,
            instrument.tick_size,
            proposal.side,
        )
        if (
            stop_price <= 0
            or target_price <= 0
            or (
                proposal.side is EntrySide.BUY
                and not stop_price < proposal.limit_price < target_price
            )
            or (
                proposal.side is EntrySide.SELL
                and not target_price < proposal.limit_price < stop_price
            )
        ):
            return Layer4RiskDecision(None, ("protective_price_geometry_invalid",))

        actual_stop_distance = abs(proposal.limit_price - stop_price)
        actual_target_distance = abs(proposal.limit_price - target_price)
        risk_per_unit = (
            actual_stop_distance * instrument.risk_value_per_price_unit
            + instrument.round_trip_cost_per_unit
        )
        net_reward_per_unit = (
            actual_target_distance * instrument.risk_value_per_price_unit
            - instrument.round_trip_cost_per_unit
        )
        if (
            net_reward_per_unit <= 0
            or net_reward_per_unit / risk_per_unit
            < self.policy.minimum_reward_risk_ratio
        ):
            return Layer4RiskDecision(
                None,
                ("protective_net_reward_risk_below_policy_after_costs",),
            )
        risk_budget = min(
            account.equity * self.policy.max_risk_per_trade_fraction,
            remaining_daily_loss,
        )
        if risk_per_unit <= 0 or risk_budget <= 0:
            return Layer4RiskDecision(None, ("risk_budget_unavailable",))

        quantity_by_risk = _floor_step(
            risk_budget / risk_per_unit,
            instrument.quantity_step,
        )
        remaining_leverage_notional = max(
            Decimal(0),
            account.equity * (self.policy.max_leverage - account.current_leverage),
        )
        notional_capacity = min(
            self.policy.max_notional_account_currency,
            remaining_leverage_notional,
        )
        quantity_by_notional = _floor_step(
            notional_capacity / instrument.notional_value_per_unit,
            instrument.quantity_step,
        )
        quantity_by_margin = _floor_step(
            account.available_margin / instrument.margin_required_per_unit,
            instrument.quantity_step,
        )
        quantity = min(
            quantity_by_risk,
            quantity_by_notional,
            quantity_by_margin,
            instrument.maximum_quantity,
        )
        if quantity < instrument.minimum_quantity:
            return Layer4RiskDecision(
                None,
                ("authorized_quantity_below_instrument_minimum",),
            )

        expected_max_loss = quantity * risk_per_unit
        notional = quantity * instrument.notional_value_per_unit
        projected_leverage = account.current_leverage + notional / account.equity
        if expected_max_loss > risk_budget:
            return Layer4RiskDecision(None, ("risk_budget_exceeded_after_rounding",))
        if notional > self.policy.max_notional_account_currency:
            return Layer4RiskDecision(None, ("maximum_notional_exceeded",))
        if projected_leverage > self.policy.max_leverage:
            return Layer4RiskDecision(None, ("maximum_leverage_exceeded",))
        if quantity * instrument.margin_required_per_unit > account.available_margin:
            return Layer4RiskDecision(None, ("available_margin_exceeded",))

        expires_at = min(
            proposal.expires_at_utc,
            now + timedelta(seconds=self.policy.authorization_ttl_seconds),
            close_cutoff,
        )
        if expires_at <= now:
            return Layer4RiskDecision(None, ("authorization_has_no_valid_lifetime",))

        policy_digest = _digest(
            {
                "risk_policy": self.policy.model_dump(mode="json"),
                "intraday_preclose_cutoff_seconds": int(
                    self.intraday_close_policy.preclose_cutoff.total_seconds()
                ),
            }
        )
        proposal_digest = _digest(proposal.model_dump(mode="json"))
        account_digest = _digest(account.model_dump(mode="json"))
        market_digest = _digest(market.model_dump(mode="json"))
        instrument_digest = _digest(instrument.model_dump(mode="json"))
        session_digest = _digest(
            {
                "symbol": session.symbol,
                "session_id": session.session_id,
                "schedule_version": session.schedule_version,
                "session_open_utc": session.session_open_utc.isoformat(),
                "session_close_utc": session.session_close_utc.isoformat(),
            }
        )
        authorization_id = _digest(
            {
                "proposal_sha256": proposal_digest,
                "account_snapshot_sha256": account_digest,
                "market_snapshot_sha256": market_digest,
                "instrument_metadata_sha256": instrument_digest,
                "session_sha256": session_digest,
                "blackout_config_sha256": blackout_configuration.sha256,
                "policy_sha256": policy_digest,
                "issued_at_utc": now.isoformat(),
            }
        )[:32]
        authorization = Layer4RiskAuthorization(
            authorization_id=authorization_id,
            authorization_sha256="0" * 64,
            proposal_id=proposal.proposal_id,
            account_id=account.account_id,
            symbol=proposal.symbol,
            source=proposal.source,
            side=proposal.side,
            authorized_quantity=quantity,
            entry_price=proposal.limit_price,
            stop_loss_price=stop_price,
            take_profit_price=target_price,
            risk_budget=risk_budget,
            expected_max_loss=expected_max_loss,
            notional_account_currency=notional,
            projected_leverage=projected_leverage,
            issued_at_utc=now,
            expires_at_utc=expires_at,
            session_close_at_utc=session.session_close_utc,
            session_id=session.session_id,
            session_schedule_version=session.schedule_version,
            blackout_config_version=blackout_configuration.version,
            blackout_config_sha256=blackout_configuration.sha256,
            policy_sha256=policy_digest,
            proposal_sha256=proposal_digest,
            account_snapshot_sha256=account_digest,
            market_snapshot_sha256=market_digest,
            instrument_metadata_sha256=instrument_digest,
            session_sha256=session_digest,
            account_snapshot_at_utc=account.as_of_utc,
            market_snapshot_at_utc=market.quote_available_at_utc,
        )
        authorization_payload = authorization.model_dump(mode="json")
        authorization_payload.pop("authorization_sha256")
        authorization = authorization.model_copy(
            update={"authorization_sha256": _digest(authorization_payload)}
        )
        return Layer4RiskDecision(authorization, ())


def evaluate_open_position_guard(
    account: RiskAccountSnapshot,
    symbol: str,
    session: TradingSessionWindow | None,
    positions: Sequence[OpenPosition],
    pending_orders: Sequence[PendingOrder],
    policy: Layer4RiskPolicy,
    *,
    now_utc: datetime,
    blackout_configuration: ManualBlackoutConfiguration | None,
    intraday_close_policy: IntradayClosePolicy | None = None,
) -> Layer4PositionGuardDecision:
    """Combine account-level loss limits with the existing broker-session guard."""
    if not isinstance(account, RiskAccountSnapshot):
        raise TypeError("account must be RiskAccountSnapshot")
    if not isinstance(policy, Layer4RiskPolicy):
        raise TypeError("policy must be Layer4RiskPolicy")
    if intraday_close_policy is None:
        intraday_close_policy = IntradayClosePolicy()
    if (
        blackout_configuration is not None
        and not isinstance(blackout_configuration, ManualBlackoutConfiguration)
    ):
        raise TypeError("blackout_configuration must be ManualBlackoutConfiguration or None")
    if not isinstance(intraday_close_policy, IntradayClosePolicy):
        raise TypeError("intraday_close_policy must be IntradayClosePolicy")
    now = _utc(now_utc, "now_utc")
    position_tuple = tuple(positions)
    order_tuple = tuple(pending_orders)
    account_age = (now - account.as_of_utc).total_seconds()
    count_mismatch = (
        account.open_position_count != len(position_tuple)
        or account.open_order_count != len(order_tuple)
    )
    account_state = (
        AccountStateStatus.RECONCILED
        if account.reconciliation_status == AccountReconciliationStatus.RECONCILED
        and account.broker_connected
        and 0 <= account_age <= policy.max_account_state_age_seconds
        and (
            session is None
            or (
                account.session_id == session.session_id
                and account.session_schedule_version == session.schedule_version
            )
        )
        and not count_mismatch
        else AccountStateStatus.MISMATCH
    )
    close_decision = evaluate_intraday_close(
        symbol=symbol,
        now_utc=now,
        session=session,
        positions=position_tuple,
        pending_orders=order_tuple,
        account_state=account_state,
        policy=intraday_close_policy,
    )

    reasons: list[str] = []
    manual = close_decision.reconcile_required
    if not account.broker_connected:
        reasons.append("broker_disconnected")
        manual = True
    if account_age < 0 or account_age > policy.max_account_state_age_seconds:
        reasons.append("account_snapshot_stale")
        manual = True
    if count_mismatch:
        reasons.append("account_position_order_count_mismatch")
        manual = True
    if session is not None and (
        account.session_id != session.session_id
        or account.session_schedule_version != session.schedule_version
    ):
        reasons.append("account_session_mismatch")
        manual = True
    if account.reconciliation_status != AccountReconciliationStatus.RECONCILED:
        reasons.append("account_not_reconciled")
        manual = True

    drawdown = max(Decimal(0), account.session_start_equity - account.equity)
    daily_loss_limit = account.session_start_equity * policy.max_daily_drawdown_fraction
    daily_limit_reached = (
        account.session_start_equity <= 0
        or drawdown + account.aggregate_open_risk_account_currency >= daily_loss_limit
    )
    close_position_ids = set(close_decision.close_position_ids)
    cancel_entry_ids = set(close_decision.cancel_pending_entry_ids)
    if daily_limit_reached:
        reasons.append("daily_drawdown_limit_reached")
        close_position_ids.update(item.position_id for item in position_tuple)
        cancel_entry_ids.update(
            item.order_id
            for item in order_tuple
            if item.role is PendingOrderRole.ENTRY
        )
    if blackout_configuration is None:
        reasons.append("manual_blackout_configuration_unavailable")
        cancel_entry_ids.update(
            item.order_id
            for item in order_tuple
            if item.role is PendingOrderRole.ENTRY
        )
        manual = True
    else:
        blackout_config_age = (
            now - blackout_configuration.updated_at_utc
        ).total_seconds()
        if (
            blackout_config_age < 0
            or blackout_config_age > policy.max_blackout_config_age_seconds
        ):
            reasons.append("manual_blackout_configuration_stale")
            cancel_entry_ids.update(
                item.order_id
                for item in order_tuple
                if item.role is PendingOrderRole.ENTRY
            )
            manual = True
        elif blackout_configuration.active_windows(symbol, now):
            reasons.append("manual_blackout_active")
            cancel_entry_ids.update(
                item.order_id
                for item in order_tuple
                if item.role is PendingOrderRole.ENTRY
            )
    if close_decision.status is not IntradayCloseStatus.NORMAL:
        reasons.append(f"intraday_{close_decision.status.value}")
    if close_decision.escalation.value == "session_schedule_unavailable":
        manual = True

    close_deadline = close_decision.close_deadline_utc
    if daily_limit_reached and close_position_ids:
        close_deadline = now

    return Layer4PositionGuardDecision(
        halt_new_entries=close_decision.block_new_entries or bool(reasons),
        force_flatten=bool(close_position_ids),
        manual_intervention_required=manual,
        cancel_pending_entry_ids=tuple(sorted(cancel_entry_ids)),
        close_position_ids=tuple(sorted(close_position_ids)),
        reconcile_required=close_decision.reconcile_required or count_mismatch,
        close_deadline_utc=close_deadline,
        intraday_status=close_decision.status,
        reasons=tuple(dict.fromkeys(reasons)),
    )
