from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer2.contracts import MarketPhase, PhaseDirection
from hats_api.layer3.contracts import EntrySide, Layer3LimitOrderProposal
from hats_api.layer3.persistence import Layer3PersistenceError, Layer3Store
from hats_api.layer4.contracts import (
    AccountReconciliationStatus,
    ExitOrderType,
    ExitTrigger,
    Layer4ExitPolicy,
    Layer4PositionSnapshot,
    Layer4RiskPolicy,
    ManualBlackoutConfiguration,
    ManualBlackoutWindow,
    PositionSide,
    RiskAccountSnapshot,
    RiskInstrumentMetadata,
    RiskMarketSnapshot,
)
from hats_api.layer4.engine import (
    Layer4ExitPlanner,
    Layer4RiskEngine,
    evaluate_open_position_guard,
)
from hats_api.layer4.intraday_close import (
    IntradayCloseStatus,
    OpenPosition,
    PendingOrder,
    PendingOrderRole,
    TradingSessionWindow,
)
from hats_api.layer4.persistence import (
    Layer4RiskPersistenceConflict,
    Layer4RiskPersistenceError,
    Layer4RiskStore,
)
from hats_api.layer4.service import (
    Layer4OrderAuthorizationError,
    Layer4OrderAuthorizationService,
)
from hats_api.storage import ConfigStore

NOW = datetime(2026, 12, 26, 12, 0, tzinfo=UTC)
SYMBOL = "EURUSD"
SOURCE = "broker-feed"
SESSION = TradingSessionWindow(
    symbol=SYMBOL,
    session_id="EURUSD-2026-12-26",
    schedule_version="broker-calendar-v1",
    session_open_utc=NOW - timedelta(hours=4),
    session_close_utc=NOW + timedelta(hours=6),
)



def blackout_configuration(windows=()):
    return ManualBlackoutConfiguration(
        version=1,
        windows=tuple(windows),
        updated_at_utc=NOW - timedelta(seconds=1),
    )


def policy():
    return Layer4RiskPolicy(
        max_risk_per_trade_fraction=Decimal("0.01"),
        max_daily_drawdown_fraction=Decimal("0.03"),
        max_daily_trades=5,
        max_open_positions=2,
        max_open_orders=3,
        max_leverage=Decimal(3),
        max_notional_account_currency=Decimal(100000),
        max_spread_price=Decimal("0.00030"),
        max_quote_age_seconds=5,
        max_account_state_age_seconds=30,
        max_signal_age_seconds=3600,
        max_blackout_config_age_seconds=86400,
        authorization_ttl_seconds=60,
        stop_loss_atr=Decimal("1.0"),
        take_profit_atr=Decimal("2.0"),
        minimum_reward_risk_ratio=Decimal("1.5"),
        max_entry_drift_atr=Decimal("0.5"),
        max_limit_offset_atr=Decimal("0.75"),
    )


def account(**overrides):
    values = {
        "account_id": "paper-account-1",
        "account_currency": "USD",
        "session_id": SESSION.session_id,
        "session_schedule_version": SESSION.schedule_version,
        "balance": Decimal(10000),
        "equity": Decimal(10000),
        "session_start_equity": Decimal(10000),
        "aggregate_open_risk_account_currency": Decimal(0),
        "available_margin": Decimal(5000),
        "current_leverage": Decimal(0),
        "daily_trade_count": 0,
        "open_position_count": 0,
        "open_order_count": 0,
        "reconciliation_status": AccountReconciliationStatus.RECONCILED,
        "broker_connected": True,
        "as_of_utc": NOW - timedelta(seconds=1),
    }
    values.update(overrides)
    return RiskAccountSnapshot(**values)


def instrument(**overrides):
    values = {
        "symbol": SYMBOL,
        "account_currency": "USD",
        "tick_size": Decimal("0.00001"),
        "quantity_step": Decimal(1000),
        "minimum_quantity": Decimal(1000),
        "maximum_quantity": Decimal(1000000),
        "risk_value_per_price_unit": Decimal(1),
        "notional_value_per_unit": Decimal(1),
        "margin_required_per_unit": Decimal("0.02"),
        "round_trip_cost_per_unit": Decimal("0.0001"),
    }
    values.update(overrides)
    return RiskInstrumentMetadata(**values)


def market(**overrides):
    values = {
        "symbol": SYMBOL,
        "source": SOURCE,
        "bid": Decimal("1.10000"),
        "ask": Decimal("1.10020"),
        "quote_available_at_utc": NOW - timedelta(seconds=1),
    }
    values.update(overrides)
    return RiskMarketSnapshot(**values)


def proposal(**overrides):
    values = {
        "proposal_id": "a" * 64,
        "symbol": SYMBOL,
        "source": SOURCE,
        "side": EntrySide.BUY,
        "phase": MarketPhase.TREND_CONTINUATION,
        "direction": PhaseDirection.BULLISH,
        "reference_time_utc": NOW - timedelta(minutes=5),
        "created_at_utc": NOW - timedelta(seconds=1),
        "expires_at_utc": NOW + timedelta(hours=1),
        "session_close_at_utc": SESSION.session_close_utc,
        "reference_mid_price": Decimal("1.10010"),
        "limit_price": Decimal("1.09985"),
        "tick_size": Decimal("0.00001"),
        "atr": Decimal("0.001"),
        "limit_offset_atr": Decimal("0.25"),
        "stop_distance_atr": Decimal("1.0"),
        "target_distance_atr": Decimal("2.0"),
        "expected_fill_probability": Decimal("0.75"),
        "expected_net_r": Decimal("0.25"),
        "signal_half_life_seconds": 1800,
        "layer1_assessment_id": "layer1-risk-test",
        "phase_prediction_digest": "b" * 64,
        "feature_digest": "c" * 64,
        "model_id": "entry-model",
        "model_version": "1.0.0",
        "model_artifact_sha256": "d" * 64,
    }
    values.update(overrides)
    return Layer3LimitOrderProposal(**values)


def test_layer4_authorizes_bounded_quantity_and_owns_protective_prices():
    decision = Layer4RiskEngine(policy()).authorize(
        proposal(),
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )

    assert decision.authorized is True
    assert decision.veto_reasons == ()
    authorization = decision.authorization
    assert authorization is not None
    assert authorization.side is EntrySide.BUY
    assert authorization.authorized_quantity == Decimal(30000)
    assert authorization.stop_loss_price == Decimal("1.09885")
    assert authorization.take_profit_price == Decimal("1.10185")
    assert authorization.risk_budget == Decimal("100.00")
    assert authorization.expected_max_loss == Decimal("33.000000")
    assert authorization.notional_account_currency == Decimal(30000)
    assert authorization.projected_leverage == Decimal(3)
    assert authorization.expires_at_utc == NOW + timedelta(seconds=60)
    assert authorization.session_id == SESSION.session_id
    assert authorization.session_schedule_version == SESSION.schedule_version


@pytest.mark.parametrize(
    ("account_overrides", "reason"),
    [
        ({"broker_connected": False}, "broker_disconnected"),
        (
            {"reconciliation_status": AccountReconciliationStatus.UNRECONCILED},
            "account_not_reconciled",
        ),
        ({"daily_trade_count": 5}, "maximum_daily_trades_reached"),
        ({"open_position_count": 2}, "maximum_open_positions_reached"),
        ({"open_order_count": 3}, "maximum_open_orders_reached"),
        (
            {"equity": Decimal(9700)},
            "daily_drawdown_limit_reached",
        ),
        (
            {"aggregate_open_risk_account_currency": Decimal(300)},
            "daily_drawdown_limit_reached",
        ),
        ({"current_leverage": Decimal(3)}, "maximum_leverage_reached"),
    ],
)
def test_layer4_account_state_has_absolute_veto(account_overrides, reason):
    decision = Layer4RiskEngine(policy()).authorize(
        proposal(),
        account(**account_overrides),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    assert decision.authorized is False
    assert reason in decision.veto_reasons


def test_layer4_vetoes_stale_wide_or_mismatched_market_data():
    engine = Layer4RiskEngine(policy())
    stale = engine.authorize(
        proposal(),
        account(),
        instrument(),
        market(quote_available_at_utc=NOW - timedelta(seconds=10)),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    wide = engine.authorize(
        proposal(),
        account(),
        instrument(),
        market(ask=Decimal("1.10050")),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    mismatched = engine.authorize(
        proposal(),
        account(),
        instrument(),
        market(source="other-feed"),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    assert "market_quote_stale" in stale.veto_reasons
    assert "maximum_spread_exceeded" in wide.veto_reasons
    assert "market_source_mismatch" in mismatched.veto_reasons


def test_layer4_requires_exact_broker_session_and_preclose_cutoff():
    engine = Layer4RiskEngine(policy())
    no_schedule = engine.authorize(
        proposal(),
        account(),
        instrument(),
        market(),
        session=None,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    assert no_schedule.veto_reasons == ("broker_session_schedule_unavailable",)

    late = NOW + timedelta(hours=4, minutes=30)
    late_session = TradingSessionWindow(
        symbol=SYMBOL,
        session_id=SESSION.session_id,
        schedule_version=SESSION.schedule_version,
        session_open_utc=SESSION.session_open_utc,
        session_close_utc=SESSION.session_close_utc,
    )
    close_decision = engine.authorize(
        proposal(
            created_at_utc=late - timedelta(seconds=1),
            expires_at_utc=SESSION.session_close_utc - timedelta(minutes=30),
        ),
        account(as_of_utc=late - timedelta(seconds=1)),
        instrument(),
        market(quote_available_at_utc=late - timedelta(seconds=1)),
        session=late_session,
        blackout_configuration=blackout_configuration(),
        now_utc=late,
    )
    assert "intraday_close_buffer_reached" in close_decision.veto_reasons
    assert "proposal_expiry_exceeds_intraday_cutoff" in close_decision.veto_reasons


def test_layer4_requires_minimum_executable_quantity_and_margin():
    decision = Layer4RiskEngine(policy()).authorize(
        proposal(),
        account(available_margin=Decimal(1)),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    assert decision.authorized is False
    assert "authorized_quantity_below_instrument_minimum" in decision.veto_reasons


def test_layer4_position_guard_uses_same_session_close_policy():
    position = OpenPosition(
        position_id="position-1",
        symbol=SYMBOL,
        opened_at_utc=SESSION.session_open_utc + timedelta(hours=1),
        quantity=Decimal(1000),
    )
    entry = PendingOrder(
        order_id="entry-1",
        symbol=SYMBOL,
        role=PendingOrderRole.ENTRY,
        submitted_at_utc=NOW - timedelta(minutes=1),
    )
    stop = PendingOrder(
        order_id="stop-1",
        symbol=SYMBOL,
        role=PendingOrderRole.PROTECTIVE_STOP,
        submitted_at_utc=NOW - timedelta(minutes=1),
    )
    cutoff = SESSION.session_close_utc - timedelta(minutes=90)
    decision = evaluate_open_position_guard(
        account(
            open_position_count=1,
            open_order_count=2,
            as_of_utc=cutoff - timedelta(seconds=1),
        ),
        SYMBOL,
        SESSION,
        (position,),
        (entry, stop),
        policy(),
        now_utc=cutoff,
        blackout_configuration=blackout_configuration(),
    )
    assert decision.halt_new_entries is True
    assert decision.force_flatten is True
    assert decision.cancel_pending_entry_ids == ("entry-1",)
    assert decision.close_position_ids == ("position-1",)
    assert decision.intraday_status is IntradayCloseStatus.CLOSE_REQUIRED


def test_daily_loss_guard_flattens_positions_and_cancels_entry_orders():
    position = OpenPosition(
        position_id="position-2",
        symbol=SYMBOL,
        opened_at_utc=SESSION.session_open_utc + timedelta(hours=1),
        quantity=Decimal(1000),
    )
    entry = PendingOrder(
        order_id="entry-2",
        symbol=SYMBOL,
        role=PendingOrderRole.ENTRY,
        submitted_at_utc=NOW - timedelta(minutes=1),
    )
    decision = evaluate_open_position_guard(
        account(
            equity=Decimal(9700),
            open_position_count=1,
            open_order_count=1,
        ),
        SYMBOL,
        SESSION,
        (position,),
        (entry,),
        policy(),
        now_utc=NOW,
        blackout_configuration=blackout_configuration(),
    )
    assert decision.force_flatten is True
    assert decision.cancel_pending_entry_ids == ("entry-2",)
    assert decision.close_deadline_utc == NOW
    assert "daily_drawdown_limit_reached" in decision.reasons


def test_position_guard_fails_closed_on_unreconciled_state():
    position = OpenPosition(
        position_id="position-3",
        symbol=SYMBOL,
        opened_at_utc=SESSION.session_open_utc + timedelta(hours=1),
        quantity=Decimal(1000),
    )
    decision = evaluate_open_position_guard(
        account(
            reconciliation_status=AccountReconciliationStatus.UNRECONCILED,
            open_position_count=1,
        ),
        SYMBOL,
        SESSION,
        (position,),
        (),
        policy(),
        now_utc=NOW,
        blackout_configuration=blackout_configuration(),
    )
    assert decision.halt_new_entries is True
    assert decision.force_flatten is False
    assert decision.manual_intervention_required is True
    assert decision.reconcile_required is True
    assert decision.intraday_status is IntradayCloseStatus.ACCOUNT_STATE_UNRECONCILED


def test_risk_policy_requires_explicit_environment_configuration(monkeypatch):
    names = (
        "MAX_RISK_PER_TRADE_FRACTION",
        "MAX_DAILY_DRAWDOWN_FRACTION",
        "MAX_LEVERAGE",
        "MAX_NOTIONAL_ACCOUNT_CURRENCY",
        "MAX_SPREAD_PRICE",
        "STOP_LOSS_ATR",
        "TAKE_PROFIT_ATR",
        "MINIMUM_REWARD_RISK_RATIO",
        "MAX_ENTRY_DRIFT_ATR",
        "MAX_DAILY_TRADES",
        "MAX_OPEN_POSITIONS",
        "MAX_OPEN_ORDERS",
        "MAX_QUOTE_AGE_SECONDS",
        "MAX_ACCOUNT_STATE_AGE_SECONDS",
        "MAX_SIGNAL_AGE_SECONDS",
        "MAX_BLACKOUT_CONFIG_AGE_SECONDS",
        "AUTHORIZATION_TTL_SECONDS",
    )
    for name in names:
        monkeypatch.delenv(f"HATS_L4_{name}", raising=False)
    with pytest.raises(ValueError, match="required Layer 4 setting"):
        Layer4RiskPolicy.from_env()


def test_risk_policy_rejects_invalid_stop_target_ratio():
    with pytest.raises(ValueError, match="below minimum_reward_risk_ratio"):
        Layer4RiskPolicy(
            max_risk_per_trade_fraction=Decimal("0.01"),
            max_daily_drawdown_fraction=Decimal("0.03"),
            max_daily_trades=5,
            max_open_positions=2,
            max_open_orders=3,
            max_leverage=Decimal(3),
            max_notional_account_currency=Decimal(100000),
            max_spread_price=Decimal("0.0003"),
            max_quote_age_seconds=5,
            max_account_state_age_seconds=30,
            max_signal_age_seconds=3600,
            max_blackout_config_age_seconds=86400,
            authorization_ttl_seconds=60,
            stop_loss_atr=Decimal(2),
            take_profit_atr=Decimal(2),
            minimum_reward_risk_ratio=Decimal("1.5"),
            max_entry_drift_atr=Decimal("0.5"),
            max_limit_offset_atr=Decimal("0.75"),
        )



def authorized_receipt():
    decision = Layer4RiskEngine(policy()).authorize(
        proposal(),
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    assert decision.authorization is not None
    return decision.authorization


def test_layer4_risk_receipt_is_durable_and_single_use(tmp_path):
    store = Layer4RiskStore(ConfigStore(f"sqlite:///{tmp_path / 'layer4-risk.db'}"))
    receipt = authorized_receipt()

    assert store.persist_authorization(receipt) == "stored"
    assert store.persist_authorization(receipt) == "existing"
    assert store.get_authorization(receipt.authorization_id) == receipt
    assert store.is_consumed(receipt.authorization_id) is False

    consumed = store.consume_authorization(
        receipt.authorization_id,
        receipt.authorization_sha256,
        client_order_id="oms-order-1",
        consumed_at_utc=NOW + timedelta(seconds=1),
    )
    assert consumed == receipt
    assert store.is_consumed(receipt.authorization_id) is True

    retry = store.consume_authorization(
        receipt.authorization_id,
        receipt.authorization_sha256,
        client_order_id="oms-order-1",
        consumed_at_utc=NOW + timedelta(seconds=2),
    )
    assert retry == receipt

    with pytest.raises(Layer4RiskPersistenceConflict, match="already consumed"):
        store.consume_authorization(
            receipt.authorization_id,
            receipt.authorization_sha256,
            client_order_id="oms-order-2",
            consumed_at_utc=NOW + timedelta(seconds=2),
        )


def test_layer4_risk_receipt_rejects_wrong_digest_unknown_and_expired(tmp_path):
    store = Layer4RiskStore(ConfigStore(f"sqlite:///{tmp_path / 'layer4-risk-errors.db'}"))
    receipt = authorized_receipt()
    store.persist_authorization(receipt)

    with pytest.raises(Layer4RiskPersistenceConflict, match="digest mismatch"):
        store.consume_authorization(
            receipt.authorization_id,
            "0" * 64,
            client_order_id="oms-order-bad-digest",
            consumed_at_utc=NOW + timedelta(seconds=1),
        )
    with pytest.raises(Layer4RiskPersistenceError, match="unknown"):
        store.consume_authorization(
            "0" * 32,
            "0" * 64,
            client_order_id="oms-order-unknown",
            consumed_at_utc=NOW + timedelta(seconds=1),
        )
    with pytest.raises(Layer4RiskPersistenceError, match="not yet valid"):
        store.consume_authorization(
            receipt.authorization_id,
            receipt.authorization_sha256,
            client_order_id="oms-order-early",
            consumed_at_utc=NOW - timedelta(seconds=1),
        )
    with pytest.raises(Layer4RiskPersistenceError, match="expired"):
        store.consume_authorization(
            receipt.authorization_id,
            receipt.authorization_sha256,
            client_order_id="oms-order-expired",
            consumed_at_utc=NOW + timedelta(seconds=61),
        )



def test_layer4_rejects_instrument_currency_and_account_session_mismatch():
    engine = Layer4RiskEngine(policy())
    currency_mismatch = engine.authorize(
        proposal(),
        account(),
        instrument(account_currency="EUR"),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    session_mismatch = engine.authorize(
        proposal(),
        account(session_id="previous-session"),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    assert "instrument_account_currency_mismatch" in currency_mismatch.veto_reasons
    assert "account_session_mismatch" in session_mismatch.veto_reasons



def test_position_guard_requests_immediate_flatten_when_session_schedule_missing():
    position = OpenPosition(
        position_id="position-schedule-missing",
        symbol=SYMBOL,
        opened_at_utc=SESSION.session_open_utc + timedelta(hours=1),
        quantity=Decimal(1000),
    )
    entry = PendingOrder(
        order_id="entry-schedule-missing",
        symbol=SYMBOL,
        role=PendingOrderRole.ENTRY,
        submitted_at_utc=NOW - timedelta(minutes=1),
    )
    decision = evaluate_open_position_guard(
        account(open_position_count=1, open_order_count=1),
        SYMBOL,
        None,
        (position,),
        (entry,),
        policy(),
        now_utc=NOW,
        blackout_configuration=blackout_configuration(),
    )
    assert decision.intraday_status is IntradayCloseStatus.SCHEDULE_UNAVAILABLE
    assert decision.force_flatten is True
    assert decision.cancel_pending_entry_ids == ("entry-schedule-missing",)
    assert decision.manual_intervention_required is True



def test_layer4_policy_loads_only_explicit_deployment_thresholds(monkeypatch):
    values = {
        "MAX_RISK_PER_TRADE_FRACTION": "0.01",
        "MAX_DAILY_DRAWDOWN_FRACTION": "0.03",
        "MAX_LEVERAGE": "3",
        "MAX_NOTIONAL_ACCOUNT_CURRENCY": "100000",
        "MAX_SPREAD_PRICE": "0.00030",
        "STOP_LOSS_ATR": "1.0",
        "TAKE_PROFIT_ATR": "2.0",
        "MINIMUM_REWARD_RISK_RATIO": "1.5",
        "MAX_ENTRY_DRIFT_ATR": "0.5",
        "MAX_LIMIT_OFFSET_ATR": "0.75",
        "MAX_DAILY_TRADES": "5",
        "MAX_OPEN_POSITIONS": "2",
        "MAX_OPEN_ORDERS": "3",
        "MAX_QUOTE_AGE_SECONDS": "5",
        "MAX_ACCOUNT_STATE_AGE_SECONDS": "30",
        "MAX_SIGNAL_AGE_SECONDS": "3600",
        "MAX_BLACKOUT_CONFIG_AGE_SECONDS": "86400",
        "AUTHORIZATION_TTL_SECONDS": "60",
    }
    for name, value in values.items():
        monkeypatch.setenv(f"HATS_L4_{name}", value)

    loaded = Layer4RiskPolicy.from_env()
    assert loaded == policy()



def test_manual_blackout_vetoes_entries_and_cancels_pending_entries_only():
    window = ManualBlackoutWindow(
        window_id="manual-event-1",
        starts_at_utc=NOW - timedelta(minutes=1),
        ends_at_utc=NOW + timedelta(minutes=10),
        reason="Operator-declared high-impact event",
        symbols=(SYMBOL,),
    )
    configuration = blackout_configuration((window,))
    decision = Layer4RiskEngine(policy()).authorize(
        proposal(),
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=configuration,
        now_utc=NOW,
    )
    assert decision.authorized is False
    assert "manual_blackout_active" in decision.veto_reasons

    position = OpenPosition(
        position_id="blackout-position",
        symbol=SYMBOL,
        opened_at_utc=SESSION.session_open_utc + timedelta(hours=1),
        quantity=Decimal(1000),
    )
    entry = PendingOrder(
        order_id="blackout-entry",
        symbol=SYMBOL,
        role=PendingOrderRole.ENTRY,
        submitted_at_utc=NOW - timedelta(minutes=1),
    )
    guard = evaluate_open_position_guard(
        account(open_position_count=1, open_order_count=1),
        SYMBOL,
        SESSION,
        (position,),
        (entry,),
        policy(),
        now_utc=NOW,
        blackout_configuration=configuration,
    )
    assert guard.halt_new_entries is True
    assert guard.cancel_pending_entry_ids == ("blackout-entry",)
    assert guard.force_flatten is False
    assert guard.close_position_ids == ()


@pytest.mark.parametrize(
    "updated_at_utc",
    [
        NOW - timedelta(days=2),
        NOW + timedelta(seconds=1),
    ],
)
def test_stale_or_future_blackout_configuration_fails_closed(updated_at_utc):
    configuration = ManualBlackoutConfiguration(
        version=1,
        windows=(),
        updated_at_utc=updated_at_utc,
    )
    decision = Layer4RiskEngine(policy()).authorize(
        proposal(),
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=configuration,
        now_utc=NOW,
    )
    assert decision.authorized is False
    assert decision.veto_reasons == ("manual_blackout_configuration_stale",)

    entry = PendingOrder(
        order_id="stale-blackout-entry",
        symbol=SYMBOL,
        role=PendingOrderRole.ENTRY,
        submitted_at_utc=NOW - timedelta(seconds=1),
    )
    guard = evaluate_open_position_guard(
        account(open_order_count=1),
        SYMBOL,
        SESSION,
        (),
        (entry,),
        policy(),
        now_utc=NOW,
        blackout_configuration=configuration,
    )
    assert guard.halt_new_entries is True
    assert guard.cancel_pending_entry_ids == ("stale-blackout-entry",)
    assert guard.manual_intervention_required is True
    assert "manual_blackout_configuration_stale" in guard.reasons


def test_missing_manual_blackout_configuration_fails_closed():
    decision = Layer4RiskEngine(policy()).authorize(
        proposal(),
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=None,
        now_utc=NOW,
    )
    assert decision.authorized is False
    assert decision.veto_reasons == ("manual_blackout_configuration_unavailable",)



def test_manual_blackout_configuration_is_versioned_and_persisted(tmp_path):
    store = Layer4RiskStore(ConfigStore(f"sqlite:///{tmp_path / 'blackouts.db'}"))
    assert store.get_blackout_configuration() is None

    initial = blackout_configuration()
    assert store.persist_blackout_configuration(initial) == "stored"
    assert store.persist_blackout_configuration(initial) == "existing"
    assert store.get_blackout_configuration() == initial

    refreshed_same_windows = ManualBlackoutConfiguration(
        version=1,
        windows=initial.windows,
        updated_at_utc=NOW,
    )
    assert refreshed_same_windows.sha256 != initial.sha256

    updated = ManualBlackoutConfiguration(
        version=2,
        windows=(
            ManualBlackoutWindow(
                window_id="manual-event-2",
                starts_at_utc=NOW + timedelta(hours=1),
                ends_at_utc=NOW + timedelta(hours=2),
                reason="Operator-maintained event window",
                symbols=(SYMBOL,),
            ),
        ),
        updated_at_utc=NOW,
    )
    assert store.persist_blackout_configuration(updated) == "stored"
    assert store.get_blackout_configuration() == updated
    assert store.get_blackout_configuration(version=1) == initial

    conflicting = ManualBlackoutConfiguration(
        version=1,
        windows=(),
        updated_at_utc=NOW,
    )
    with pytest.raises(Layer4RiskPersistenceConflict, match="different content"):
        store.persist_blackout_configuration(conflicting)



def exit_policy():
    return Layer4ExitPolicy(
        maximum_slippage_price=Decimal("0.00020"),
        emergency_market_exit_lead_seconds=300,
        emergency_market_exit_enabled=True,
    )


def open_position(side=PositionSide.LONG, quantity=Decimal(1000)):
    return Layer4PositionSnapshot(
        position_id="position-exit-1",
        symbol=SYMBOL,
        side=side,
        quantity=quantity,
        opened_at_utc=NOW - timedelta(hours=1),
    )


def test_exit_planner_uses_marketable_ioc_limit_with_price_collar():
    planner = Layer4ExitPlanner(exit_policy(), policy())
    long_exit = planner.plan(
        open_position(PositionSide.LONG),
        market(),
        instrument(),
        SESSION,
        trigger=ExitTrigger.SESSION_CLOSE,
        now_utc=NOW,
        broker_market_ioc_supported=True,
    )
    assert long_exit.plan is not None
    assert long_exit.plan.order_type is ExitOrderType.MARKETABLE_LIMIT_IOC
    assert long_exit.plan.side is EntrySide.SELL
    assert long_exit.plan.limit_price == Decimal("1.10000")
    assert long_exit.plan.time_in_force == "IOC"
    assert long_exit.plan.reduce_only is True
    assert long_exit.plan.retain_protective_orders_until_flat is True

    short_exit = planner.plan(
        open_position(PositionSide.SHORT),
        market(),
        instrument(),
        SESSION,
        trigger=ExitTrigger.SESSION_CLOSE,
        now_utc=NOW,
        broker_market_ioc_supported=True,
    )
    assert short_exit.plan is not None
    assert short_exit.plan.side is EntrySide.BUY
    assert short_exit.plan.limit_price == Decimal("1.10020")


def test_exit_planner_uses_market_ioc_at_emergency_deadline():
    planner = Layer4ExitPlanner(exit_policy(), policy())
    emergency_time = SESSION.session_close_utc - timedelta(seconds=300)
    decision = planner.plan(
        open_position(),
        market(quote_available_at_utc=emergency_time - timedelta(minutes=1)),
        instrument(),
        SESSION,
        trigger=ExitTrigger.SESSION_CLOSE,
        now_utc=emergency_time,
        broker_market_ioc_supported=True,
    )
    assert decision.plan is not None
    assert decision.plan.order_type is ExitOrderType.MARKET_IOC
    assert decision.plan.limit_price is None
    assert decision.plan.emergency is True

    unsupported = planner.plan(
        open_position(),
        market(),
        instrument(),
        SESSION,
        trigger=ExitTrigger.EMERGENCY_RISK,
        now_utc=NOW,
        broker_market_ioc_supported=False,
    )
    assert unsupported.plan is None
    assert unsupported.manual_intervention_required is True
    assert unsupported.reason == "broker_market_ioc_unsupported"


def test_exit_planner_retries_stale_quotes_and_escalates_closed_sessions():
    planner = Layer4ExitPlanner(exit_policy(), policy())
    stale = planner.plan(
        open_position(),
        market(quote_available_at_utc=NOW - timedelta(seconds=10)),
        instrument(),
        SESSION,
        trigger=ExitTrigger.SESSION_CLOSE,
        now_utc=NOW,
        broker_market_ioc_supported=True,
    )
    assert stale.plan is None
    assert stale.retry_after_utc == NOW + timedelta(seconds=1)

    closed = planner.plan(
        open_position(),
        market(),
        instrument(),
        SESSION,
        trigger=ExitTrigger.SESSION_CLOSE,
        now_utc=SESSION.session_close_utc,
        broker_market_ioc_supported=True,
    )
    assert closed.plan is None
    assert closed.manual_intervention_required is True
    assert closed.reason == "session_closed_with_open_position"


def test_exit_planner_rejects_disabled_emergency_market_fallback():
    with pytest.raises(ValueError, match="must be enabled"):
        Layer4ExitPolicy(
            maximum_slippage_price=Decimal("0.0002"),
            emergency_market_exit_lead_seconds=300,
            emergency_market_exit_enabled=False,
        )



def test_layer4_independently_caps_limit_offset():
    decision = Layer4RiskEngine(policy()).authorize(
        proposal(limit_price=Decimal("1.09900")),
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    assert decision.authorized is False
    assert "maximum_limit_offset_exceeded" in decision.veto_reasons



def test_exit_policy_requires_explicit_slippage_and_emergency_fallback(monkeypatch):
    monkeypatch.setenv("HATS_L4_EXIT_MAXIMUM_SLIPPAGE_PRICE", "0.00020")
    monkeypatch.setenv("HATS_L4_EXIT_EMERGENCY_MARKET_EXIT_LEAD_SECONDS", "300")
    monkeypatch.setenv("HATS_L4_EXIT_EMERGENCY_MARKET_EXIT_ENABLED", "true")
    assert Layer4ExitPolicy.from_env() == exit_policy()

    monkeypatch.setenv("HATS_L4_EXIT_EMERGENCY_MARKET_EXIT_ENABLED", "false")
    with pytest.raises(ValueError, match="explicitly enabled"):
        Layer4ExitPolicy.from_env()



def test_exit_planner_never_rounds_beyond_slippage_collar():
    tight_policy = Layer4ExitPolicy(
        maximum_slippage_price=Decimal("0.00001"),
        emergency_market_exit_lead_seconds=300,
        emergency_market_exit_enabled=True,
    )
    planner = Layer4ExitPlanner(tight_policy, policy())
    coarse_tick = instrument(tick_size=Decimal("0.0001"))
    long_exit = planner.plan(
        open_position(PositionSide.LONG),
        market(bid=Decimal("1.10009"), ask=Decimal("1.10019")),
        coarse_tick,
        SESSION,
        trigger=ExitTrigger.SESSION_CLOSE,
        now_utc=NOW,
        broker_market_ioc_supported=True,
    )
    assert long_exit.plan is None
    assert long_exit.reason == "exit_price_collar_has_no_marketable_tick"
    assert long_exit.retry_after_utc == NOW + timedelta(seconds=1)

    short_exit = planner.plan(
        open_position(PositionSide.SHORT),
        market(bid=Decimal("1.10001"), ask=Decimal("1.10011")),
        coarse_tick,
        SESSION,
        trigger=ExitTrigger.SESSION_CLOSE,
        now_utc=NOW,
        broker_market_ioc_supported=True,
    )
    assert short_exit.plan is None
    assert short_exit.reason == "exit_price_collar_has_no_marketable_tick"


def test_exit_planner_rejects_non_boolean_broker_capability():
    planner = Layer4ExitPlanner(exit_policy(), policy())
    with pytest.raises(TypeError, match="must be bool"):
        planner.plan(
            open_position(),
            market(),
            instrument(),
            SESSION,
            trigger=ExitTrigger.SESSION_CLOSE,
            now_utc=NOW,
            broker_market_ioc_supported=1,
        )



def test_layer4_service_gates_oms_lifecycle_with_single_use_receipt(tmp_path):
    config_store = ConfigStore(f"sqlite:///{tmp_path / 'layer4-oms.db'}")
    layer3_store = Layer3Store(config_store)
    layer4_store = Layer4RiskStore(config_store)
    layer4_store.persist_blackout_configuration(blackout_configuration())
    candidate = proposal()
    layer3_store.persist_proposal(candidate)
    service = Layer4OrderAuthorizationService(
        Layer4RiskEngine(policy()),
        layer4_store,
        layer3_store,
    )

    result = service.authorize_proposal(
        candidate.proposal_id,
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    assert result.decision.authorized is True
    assert result.persistence_status == "stored"
    authorization = result.decision.authorization
    assert authorization is not None

    retried_authorization = service.authorize_proposal(
        candidate.proposal_id,
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    assert retried_authorization.persistence_status == "existing"
    assert retried_authorization.decision.authorization == authorization

    order = service.create_submitted_order(
        authorization.authorization_id,
        authorization.authorization_sha256,
        client_order_id="client-order-1",
        submitted_at_utc=NOW + timedelta(seconds=1),
    )
    assert order.client_order_id == "client-order-1"
    assert order.proposal_id == candidate.proposal_id
    assert order.requested_quantity == authorization.authorized_quantity
    assert order.risk_authorization_id == authorization.authorization_id

    retried = service.create_submitted_order(
        authorization.authorization_id,
        authorization.authorization_sha256,
        client_order_id="client-order-1",
        submitted_at_utc=NOW + timedelta(seconds=90),
    )
    assert retried == order

    with pytest.raises(Layer4RiskPersistenceConflict, match="already consumed"):
        service.create_submitted_order(
            authorization.authorization_id,
            authorization.authorization_sha256,
            client_order_id="client-order-2",
            submitted_at_utc=NOW + timedelta(seconds=2),
        )


def test_layer4_service_rolls_back_receipt_when_lifecycle_creation_fails(
    tmp_path,
    monkeypatch,
):
    config_store = ConfigStore(f"sqlite:///{tmp_path / 'layer4-oms-atomic.db'}")
    layer3_store = Layer3Store(config_store)
    layer4_store = Layer4RiskStore(config_store)
    layer4_store.persist_blackout_configuration(blackout_configuration())
    candidate = proposal()
    layer3_store.persist_proposal(candidate)
    service = Layer4OrderAuthorizationService(
        Layer4RiskEngine(policy()),
        layer4_store,
        layer3_store,
    )
    result = service.authorize_proposal(
        candidate.proposal_id,
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=None,
        now_utc=NOW,
    )
    authorization = result.decision.authorization
    assert authorization is not None

    def fail_lifecycle_creation(*args, **kwargs):
        raise Layer3PersistenceError("forced lifecycle persistence failure")

    with monkeypatch.context() as patch:
        patch.setattr(
            layer3_store,
            "_create_authorized_order_in_session",
            fail_lifecycle_creation,
        )
        with pytest.raises(Layer3PersistenceError, match="forced lifecycle"):
            service.create_submitted_order(
                authorization.authorization_id,
                authorization.authorization_sha256,
                client_order_id="client-order-atomic",
                submitted_at_utc=NOW + timedelta(seconds=1),
            )

    assert layer4_store.is_consumed(authorization.authorization_id) is False
    assert layer3_store.get_order("") is None

    order = service.create_submitted_order(
        authorization.authorization_id,
        authorization.authorization_sha256,
        client_order_id="client-order-atomic",
        submitted_at_utc=NOW + timedelta(seconds=2),
    )
    assert order.client_order_id == "client-order-atomic"
    assert layer4_store.is_consumed(authorization.authorization_id) is True


def test_layer4_service_uses_persisted_blackout_configuration_as_authority(tmp_path):
    config_store = ConfigStore(f"sqlite:///{tmp_path / 'layer4-blackout-authority.db'}")
    layer3_store = Layer3Store(config_store)
    layer4_store = Layer4RiskStore(config_store)
    layer4_store.persist_blackout_configuration(blackout_configuration())
    candidate = proposal()
    layer3_store.persist_proposal(candidate)
    service = Layer4OrderAuthorizationService(
        Layer4RiskEngine(policy()),
        layer4_store,
        layer3_store,
    )
    mismatched = ManualBlackoutConfiguration(
        version=2,
        windows=(),
        updated_at_utc=NOW,
    )
    rejected = service.authorize_proposal(
        candidate.proposal_id,
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=mismatched,
        now_utc=NOW,
    )
    assert rejected.decision.authorized is False
    assert rejected.decision.veto_reasons == (
        "manual_blackout_configuration_mismatch",
    )

    accepted = service.authorize_proposal(
        candidate.proposal_id,
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=None,
        now_utc=NOW,
    )
    assert accepted.decision.authorized is True


def test_layer4_service_rejects_stores_with_different_database_handles(tmp_path):
    layer3_store = Layer3Store(ConfigStore(f"sqlite:///{tmp_path / 'layer3.db'}"))
    layer4_store = Layer4RiskStore(ConfigStore(f"sqlite:///{tmp_path / 'layer4.db'}"))
    with pytest.raises(ValueError, match="share one ConfigStore"):
        Layer4OrderAuthorizationService(
            Layer4RiskEngine(policy()),
            layer4_store,
            layer3_store,
        )



def test_layer4_vetoes_when_execution_costs_destroy_net_reward_risk():
    decision = Layer4RiskEngine(policy()).authorize(
        proposal(),
        account(),
        instrument(round_trip_cost_per_unit=Decimal("0.0006")),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    assert decision.authorized is False
    assert decision.veto_reasons == (
        "protective_net_reward_risk_below_policy_after_costs",
    )



def test_layer4_service_does_not_create_new_lifecycle_from_expired_consumed_receipt(
    tmp_path,
):
    config_store = ConfigStore(f"sqlite:///{tmp_path / 'layer4-expired-retry.db'}")
    layer3_store = Layer3Store(config_store)
    layer4_store = Layer4RiskStore(config_store)
    layer4_store.persist_blackout_configuration(blackout_configuration())
    candidate = proposal()
    layer3_store.persist_proposal(candidate)
    service = Layer4OrderAuthorizationService(
        Layer4RiskEngine(policy()),
        layer4_store,
        layer3_store,
    )
    result = service.authorize_proposal(
        candidate.proposal_id,
        account(),
        instrument(),
        market(),
        session=SESSION,
        blackout_configuration=blackout_configuration(),
        now_utc=NOW,
    )
    authorization = result.decision.authorization
    assert authorization is not None
    layer4_store.consume_authorization(
        authorization.authorization_id,
        authorization.authorization_sha256,
        client_order_id="client-order-expired",
        consumed_at_utc=NOW + timedelta(seconds=1),
    )

    with pytest.raises(Layer4OrderAuthorizationError, match="has expired"):
        service.create_submitted_order(
            authorization.authorization_id,
            authorization.authorization_sha256,
            client_order_id="client-order-expired",
            submitted_at_utc=NOW + timedelta(seconds=90),
        )
    assert layer3_store.get_order("client-order-expired") is None
