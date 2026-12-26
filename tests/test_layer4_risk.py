from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import DirectionClass
from hats_api.layer2.contracts import MarketPhase
from hats_api.layer3.contracts import Layer3OrderProposal, Layer3QuoteSnapshot, Layer3Side
from hats_api.layer4.intraday_close import (
    AccountStateStatus,
    OpenPosition,
    PendingOrder,
    PendingOrderRole,
    TradingSessionWindow,
)
from hats_api.layer4.risk import (
    Layer4AccountSnapshot,
    Layer4InstrumentSpec,
    Layer4MarketSnapshot,
    Layer4RiskDecision,
    Layer4RiskPolicy,
    Layer4RiskStatus,
    Layer4VetoReason,
    evaluate_layer4_risk,
)

OPEN = datetime(2026, 12, 26, 8, 0, tzinfo=UTC)
CLOSE = datetime(2026, 12, 26, 22, 0, tzinfo=UTC)
REFERENCE = OPEN + timedelta(hours=4)
NOW = REFERENCE + timedelta(seconds=20)
SESSION = TradingSessionWindow(
    symbol="EURUSD",
    session_id="EURUSD-2026-12-26",
    schedule_version="broker-calendar-v1",
    session_open_utc=OPEN,
    session_close_utc=CLOSE,
)


def make_proposal(*, side=Layer3Side.BUY, limit_price="1.0998", quote_time=None):
    return Layer3OrderProposal.create(
        symbol="EURUSD",
        side=side,
        phase=(
            MarketPhase.TREND_PULLBACK
            if side is Layer3Side.BUY
            else MarketPhase.RANGE_ROTATION
        ),
        limit_price=Decimal(limit_price),
        tick_size=Decimal("0.0001"),
        limit_offset_ticks=2,
        created_at_utc=REFERENCE + timedelta(seconds=10),
        expires_at_utc=REFERENCE + timedelta(minutes=15),
        session_close_utc=CLOSE,
        reference_time_utc=REFERENCE,
        quote_time_utc=quote_time or REFERENCE + timedelta(seconds=5),
        quote_source="provider-a",
        source_assessment_id="layer1-assessment",
        layer1_feature_set_version="layer1-feature-set-v1",
        layer1_model_bundle_version="layer1-bundle-v1",
        intermediate_direction=DirectionClass.BULLISH,
        layer2_decision_id="b" * 64,
        layer2_model_id="layer2-phase",
        layer2_model_version="v1",
        layer2_artifact_sha256="c" * 64,
        feature_vector_id="d" * 64,
        model_id="layer3-entry",
        model_version="v1",
        artifact_sha256="e" * 64,
        calibration_version="cal-v1",
        cost_model_version="cost-v1",
        expected_net_edge_atr=Decimal("0.50"),
        estimated_fill_probability=Decimal("0.70"),
        signal_strength=Decimal("0.80"),
    )


def make_account(**overrides):
    values = {
        "account_snapshot_id": "account-snapshot-001",
        "account_currency": "USD",
        "status": AccountStateStatus.RECONCILED,
        "as_of_utc": NOW - timedelta(seconds=2),
        "equity": Decimal("100000"),
        "free_margin": Decimal("90000"),
        "daily_start_equity": Decimal("100000"),
        "daily_peak_equity": Decimal("100000"),
        "daily_realized_pnl": Decimal(0),
        "daily_unrealized_pnl": Decimal(0),
        "daily_trade_count": 2,
        "open_risk_amount": Decimal("500"),
        "open_notional_amount": Decimal("20000"),
        "positions": (),
        "pending_orders": (),
    }
    values.update(overrides)
    return Layer4AccountSnapshot(**values)


def make_market(
    *,
    bid="1.1000",
    ask="1.1002",
    quote_time=None,
    conversion_time=None,
    session=SESSION,
):
    quote_time = quote_time or NOW - timedelta(seconds=1)
    conversion_time = conversion_time or NOW - timedelta(seconds=1)
    return Layer4MarketSnapshot(
        instrument=Layer4InstrumentSpec(
            symbol="EURUSD",
            tick_size=Decimal("0.0001"),
            contract_size=Decimal("100000"),
            quantity_step=Decimal("0.01"),
            minimum_quantity=Decimal("0.01"),
            quote_to_account_rate=Decimal(1),
            margin_rate=Decimal("0.02"),
            conversion_rate_as_of_utc=conversion_time,
        ),
        quote=Layer3QuoteSnapshot(
            symbol="EURUSD",
            source="provider-a",
            timestamp_utc=quote_time,
            bid=Decimal(bid),
            ask=Decimal(ask),
        ),
        atr=Decimal("0.0010"),
        session=session,
    )


def make_policy(**overrides):
    values = {
        "policy_version": "risk-policy-v1",
        "max_daily_trades": 10,
        "max_daily_loss_fraction": Decimal("0.05"),
        "max_risk_per_trade_fraction": Decimal("0.01"),
        "max_total_open_risk_fraction": Decimal("0.03"),
        "max_single_order_notional_fraction": Decimal("0.50"),
        "max_total_leverage": Decimal(5),
        "minimum_free_margin_fraction": Decimal("0.10"),
        "max_open_positions": 5,
        "max_pending_entry_orders": 3,
        "max_spread_ticks": Decimal(3),
        "max_quote_age_seconds": 15,
        "max_account_age_seconds": 30,
        "max_slippage_ticks": 2,
        "minimum_expected_net_edge_atr": Decimal("0.20"),
        "stop_loss_atr_multiple": Decimal("1.50"),
        "reward_to_risk": Decimal("1.50"),
    }
    values.update(overrides)
    return Layer4RiskPolicy(**values)


def evaluate(*, proposal=None, account=None, market=None, policy=None, now=NOW):
    return evaluate_layer4_risk(
        proposal or make_proposal(),
        account=account or make_account(),
        market=market or make_market(),
        policy=policy or make_policy(),
        now_utc=now,
    )


def test_layer4_authorizes_sized_limit_order_with_protective_prices():
    result = evaluate()

    assert result.status is Layer4RiskStatus.AUTHORIZED
    assert result.reasons == ()
    authorization = result.authorization
    assert authorization is not None
    assert authorization.quantity == Decimal("0.45")
    assert authorization.stop_loss_price == Decimal("1.0983")
    assert authorization.take_profit_price == Decimal("1.1021")
    assert authorization.limit_price == Decimal("1.0998")
    assert authorization.risk_amount_account == Decimal("67.50000")
    assert authorization.contract_size == Decimal("100000")
    assert authorization.margin_rate == Decimal("0.02")
    assert authorization.notional_amount_account == Decimal("49491.000000")
    assert authorization.margin_required_account == Decimal("989.82000000")
    assert authorization.expires_at_utc <= CLOSE
    assert authorization.max_slippage_ticks == 2


def test_layer4_authorizes_sell_with_stop_and_target_on_correct_sides():
    proposal = make_proposal(side=Layer3Side.SELL, limit_price="1.1004")
    result = evaluate(proposal=proposal)

    assert result.status is Layer4RiskStatus.AUTHORIZED
    assert result.authorization.stop_loss_price > proposal.limit_price
    assert result.authorization.take_profit_price < proposal.limit_price


@pytest.mark.parametrize(
    ("account_overrides", "reason"),
    [
        (
            {"status": AccountStateStatus.UNKNOWN},
            Layer4VetoReason.ACCOUNT_UNRECONCILED,
        ),
        (
            {"daily_realized_pnl": Decimal("-6000")},
            Layer4VetoReason.DAILY_LOSS_LIMIT,
        ),
        (
            {"daily_peak_equity": Decimal("110000")},
            Layer4VetoReason.DAILY_DRAWDOWN_LIMIT,
        ),
        (
            {"daily_trade_count": 10},
            Layer4VetoReason.DAILY_TRADE_LIMIT,
        ),
        (
            {"open_risk_amount": Decimal("3000")},
            Layer4VetoReason.TOTAL_OPEN_RISK_LIMIT,
        ),
        (
            {"open_notional_amount": Decimal("500000")},
            Layer4VetoReason.TOTAL_LEVERAGE_LIMIT,
        ),
        (
            {"free_margin": Decimal("1000")},
            Layer4VetoReason.FREE_MARGIN_LIMIT,
        ),
    ],
)
def test_layer4_vetoes_account_risk_limit_breaches(account_overrides, reason):
    result = evaluate(account=make_account(**account_overrides))

    assert result.status is Layer4RiskStatus.VETOED
    assert result.authorization is None
    assert reason in result.reasons


def test_layer4_vetoes_daily_position_and_pending_entry_limits():
    result = evaluate(
        account=make_account(
            positions=tuple(
                OpenPosition(
                    position_id=f"position-{index}",
                    symbol="USDJPY",
                    opened_at_utc=OPEN + timedelta(hours=1),
                    quantity=Decimal("0.1"),
                )
                for index in range(5)
            ),
            pending_orders=tuple(
                PendingOrder(
                    order_id=f"entry-{index}",
                    symbol="USDJPY",
                    role=PendingOrderRole.ENTRY,
                    submitted_at_utc=OPEN + timedelta(hours=1),
                )
                for index in range(3)
            ),
        )
    )

    assert Layer4VetoReason.OPEN_POSITION_LIMIT in result.reasons
    assert Layer4VetoReason.PENDING_ENTRY_LIMIT in result.reasons

def test_layer4_fails_closed_on_stale_quote_conversion_and_account_snapshots():
    stale_quote = make_market(quote_time=NOW - timedelta(seconds=30))
    result = evaluate(market=stale_quote)
    assert Layer4VetoReason.QUOTE_STALE in result.reasons

    stale_conversion = make_market(conversion_time=NOW - timedelta(seconds=30))
    result = evaluate(market=stale_conversion)
    assert Layer4VetoReason.QUOTE_STALE in result.reasons

    stale_account = make_account(as_of_utc=NOW - timedelta(seconds=60))
    result = evaluate(account=stale_account)
    assert Layer4VetoReason.ACCOUNT_SNAPSHOT_STALE in result.reasons


def test_layer4_fails_closed_on_spread_source_and_non_passive_limit():
    wide = make_market(ask="1.1005")
    assert Layer4VetoReason.SPREAD_EXCEEDED in evaluate(market=wide).reasons

    wrong_source = make_market()
    wrong_source = wrong_source.model_copy(
        update={
            "quote": Layer3QuoteSnapshot(
                symbol="EURUSD",
                source="provider-b",
                timestamp_utc=NOW - timedelta(seconds=1),
                bid=Decimal("1.1000"),
                ask=Decimal("1.1002"),
            )
        }
    )
    assert Layer4VetoReason.QUOTE_SOURCE_CHANGED in evaluate(market=wrong_source).reasons

    marketable = make_market(bid="1.0996", ask="1.0997")
    assert Layer4VetoReason.LIMIT_NO_LONGER_PASSIVE in evaluate(market=marketable).reasons


def test_layer4_rejects_preclose_and_missing_session():
    preclose_now = CLOSE - timedelta(minutes=30)
    result = evaluate(now=preclose_now)
    assert result.status is Layer4RiskStatus.VETOED
    assert Layer4VetoReason.SESSION_NOT_ELIGIBLE in result.reasons
    assert result.intraday_close_decision.block_new_entries

    result = evaluate(market=make_market(session=None))
    assert Layer4VetoReason.SESSION_SCHEDULE_UNAVAILABLE in result.reasons
    assert result.authorization is None


def test_layer4_vetoes_when_quantity_is_below_broker_minimum():
    result = evaluate(
        policy=make_policy(max_single_order_notional_fraction=Decimal("0.00001"))
    )
    assert result.status is Layer4RiskStatus.VETOED
    assert Layer4VetoReason.MINIMUM_QUANTITY_NOT_MET in result.reasons


def test_layer4_authorization_identity_is_content_addressed():
    authorization = evaluate().authorization
    values = authorization.model_dump()
    values["quantity"] = Decimal("0.46")
    values["risk_amount_account"] = (
        Decimal("0.46")
        * abs(authorization.limit_price - authorization.stop_loss_price)
        * authorization.contract_size
        * authorization.quote_to_account_rate
    )
    values["notional_amount_account"] = (
        Decimal("0.46")
        * authorization.limit_price
        * authorization.contract_size
        * authorization.quote_to_account_rate
    )
    values["margin_required_account"] = (
        values["notional_amount_account"] * authorization.margin_rate
    )

    with pytest.raises(ValueError, match="authorization ID"):
        type(authorization)(**values)
