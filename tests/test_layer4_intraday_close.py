from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer4.intraday_close import (
    AccountStateStatus,
    IntradayClosePolicy,
    IntradayCloseStatus,
    IntradayEscalation,
    IntradayGuardError,
    OpenPosition,
    PendingOrder,
    PendingOrderRole,
    TradingSessionWindow,
    evaluate_intraday_close,
)

OPEN = datetime(2026, 12, 26, 8, 0, tzinfo=UTC)
CLOSE = datetime(2026, 12, 26, 22, 0, tzinfo=UTC)
SESSION = TradingSessionWindow(
    symbol="eurusd",
    session_id="EURUSD-2026-12-26",
    schedule_version="broker-calendar-v1",
    session_open_utc=OPEN,
    session_close_utc=CLOSE,
)
POLICY = IntradayClosePolicy()


def position(
    position_id="position-1",
    *,
    opened_at=OPEN + timedelta(hours=1),
    symbol="EURUSD",
):
    return OpenPosition(
        position_id=position_id,
        symbol=symbol,
        opened_at_utc=opened_at,
        quantity=Decimal("0.10"),
    )


def pending_orders():
    return (
        PendingOrder(
            order_id="entry-1",
            symbol="EURUSD",
            role=PendingOrderRole.ENTRY,
            submitted_at_utc=OPEN + timedelta(hours=1),
        ),
        PendingOrder(
            order_id="exit-1",
            symbol="EURUSD",
            role=PendingOrderRole.EXIT,
            submitted_at_utc=OPEN + timedelta(hours=1),
        ),
        PendingOrder(
            order_id="stop-1",
            symbol="EURUSD",
            role=PendingOrderRole.PROTECTIVE_STOP,
            submitted_at_utc=OPEN + timedelta(hours=1),
        ),
        PendingOrder(
            order_id="tp-1",
            symbol="EURUSD",
            role=PendingOrderRole.TAKE_PROFIT,
            submitted_at_utc=OPEN + timedelta(hours=1),
        ),
    )


def evaluate(
    now,
    *,
    session=SESSION,
    positions=(),
    orders=(),
    account_state=AccountStateStatus.RECONCILED,
    policy=POLICY,
):
    return evaluate_intraday_close(
        symbol="EURUSD",
        now_utc=now,
        session=session,
        positions=positions,
        pending_orders=orders,
        account_state=account_state,
        policy=policy,
    )


def test_normal_session_allows_entries_before_cutoff():
    result = evaluate(
        OPEN + timedelta(hours=2),
        positions=(position(),),
        orders=pending_orders(),
    )
    assert result.status is IntradayCloseStatus.NORMAL
    assert result.block_new_entries is False
    assert result.cancel_pending_entry_ids == ()
    assert result.close_position_ids == ()
    assert result.escalation is IntradayEscalation.NONE


def test_preclose_cutoff_cancels_entries_and_closes_every_position():
    now = CLOSE - timedelta(minutes=90)
    result = evaluate(
        now,
        positions=(position("position-b"), position("position-a")),
        orders=pending_orders(),
    )
    assert result.status is IntradayCloseStatus.CLOSE_REQUIRED
    assert result.block_new_entries is True
    assert result.cancel_pending_entry_ids == ("entry-1",)
    assert result.close_position_ids == ("position-a", "position-b")
    assert result.close_deadline_utc == CLOSE
    assert result.escalation is IntradayEscalation.NONE


def test_preclose_cutoff_blocks_new_entries_even_when_flat():
    result = evaluate(
        CLOSE - timedelta(minutes=90),
        orders=pending_orders(),
    )
    assert result.status is IntradayCloseStatus.PRE_CLOSE_CUTOFF
    assert result.block_new_entries is True
    assert result.cancel_pending_entry_ids == ("entry-1",)
    assert result.close_position_ids == ()


def test_exit_and_protective_orders_are_not_cancelled_at_cutoff():
    result = evaluate(
        CLOSE - timedelta(minutes=90),
        orders=pending_orders(),
    )
    assert result.cancel_pending_entry_ids == ("entry-1",)
    assert "exit-1" not in result.cancel_pending_entry_ids
    assert "stop-1" not in result.cancel_pending_entry_ids
    assert "tp-1" not in result.cancel_pending_entry_ids


def test_open_position_at_session_close_escalates_as_unconfirmed():
    result = evaluate(
        CLOSE,
        positions=(position(),),
        orders=pending_orders(),
    )
    assert result.status is IntradayCloseStatus.CLOSE_UNCONFIRMED
    assert result.block_new_entries is True
    assert result.cancel_pending_entry_ids == ("entry-1",)
    assert result.close_position_ids == ("position-1",)
    assert result.escalation is IntradayEscalation.POSITION_OPEN_AT_SESSION_CLOSE


def test_closed_session_with_flat_account_has_no_escalation():
    result = evaluate(CLOSE)
    assert result.status is IntradayCloseStatus.SESSION_CLOSED
    assert result.block_new_entries is True
    assert result.escalation is IntradayEscalation.NONE


def test_position_carried_into_current_session_is_closed_immediately():
    carried = position(opened_at=OPEN - timedelta(seconds=1))
    result = evaluate(
        OPEN + timedelta(minutes=5),
        positions=(carried,),
        orders=(
            PendingOrder(
                order_id="entry-carried",
                symbol="EURUSD",
                role=PendingOrderRole.ENTRY,
                submitted_at_utc=OPEN + timedelta(minutes=1),
            ),
        ),
    )
    assert result.status is IntradayCloseStatus.CARRIED_POSITION
    assert result.block_new_entries is True
    assert result.close_position_ids == ("position-1",)
    assert result.cancel_pending_entry_ids == ("entry-carried",)
    assert result.close_deadline_utc == OPEN + timedelta(minutes=5)
    assert result.escalation is IntradayEscalation.POSITION_CARRIED_IN


def test_missing_session_schedule_fails_closed_and_requests_immediate_flattening():
    result = evaluate(
        OPEN + timedelta(hours=2),
        session=None,
        positions=(position(),),
        orders=pending_orders(),
    )
    assert result.status is IntradayCloseStatus.SCHEDULE_UNAVAILABLE
    assert result.block_new_entries is True
    assert result.cancel_pending_entry_ids == ("entry-1",)
    assert result.close_position_ids == ("position-1",)
    assert result.escalation is IntradayEscalation.SESSION_SCHEDULE_UNAVAILABLE


@pytest.mark.parametrize(
    "account_state",
    [AccountStateStatus.UNKNOWN, AccountStateStatus.MISMATCH],
)
def test_unreconciled_account_blocks_entries_and_requires_reconciliation(account_state):
    result = evaluate(
        CLOSE - timedelta(minutes=30),
        positions=(position(),),
        orders=pending_orders(),
        account_state=account_state,
    )
    assert result.status is IntradayCloseStatus.ACCOUNT_STATE_UNRECONCILED
    assert result.block_new_entries is True
    assert result.reconcile_required is True
    assert result.cancel_pending_entry_ids == ()
    assert result.close_position_ids == ()
    assert result.escalation is IntradayEscalation.ACCOUNT_STATE_UNRECONCILED


def test_outside_session_blocks_entries_and_cancels_pending_entries():
    result = evaluate(
        OPEN - timedelta(minutes=5),
        orders=(
            PendingOrder(
                order_id="entry-before-open",
                symbol="EURUSD",
                role=PendingOrderRole.ENTRY,
                submitted_at_utc=OPEN - timedelta(minutes=10),
            ),
        ),
    )
    assert result.status is IntradayCloseStatus.OUTSIDE_SESSION
    assert result.block_new_entries is True
    assert result.cancel_pending_entry_ids == ("entry-before-open",)
    assert result.close_position_ids == ()


def test_session_shorter_than_cutoff_never_allows_entries():
    short_session = TradingSessionWindow(
        symbol="EURUSD",
        session_id="short-session",
        schedule_version="calendar-v1",
        session_open_utc=OPEN,
        session_close_utc=OPEN + timedelta(minutes=60),
    )
    result = evaluate(
        OPEN + timedelta(minutes=10),
        session=short_session,
        positions=(position(opened_at=OPEN + timedelta(minutes=5)),),
        orders=(),
    )
    assert result.status is IntradayCloseStatus.SESSION_WINDOW_TOO_SHORT
    assert result.block_new_entries is True
    assert result.close_position_ids == ("position-1",)
    assert result.escalation is IntradayEscalation.SESSION_WINDOW_TOO_SHORT


def test_schedule_can_span_utc_midnight_without_hardcoded_timezone_assumptions():
    overnight_utc_window = TradingSessionWindow(
        symbol="EURUSD",
        session_id="session-crossing-utc-date",
        schedule_version="dst-aware-broker-schedule",
        session_open_utc=datetime(2026, 12, 25, 22, 0, tzinfo=UTC),
        session_close_utc=datetime(2026, 12, 26, 22, 0, tzinfo=UTC),
    )
    result = evaluate(
        CLOSE - timedelta(minutes=90),
        session=overnight_utc_window,
        positions=(position(),),
    )
    assert result.status is IntradayCloseStatus.CLOSE_REQUIRED
    assert result.block_new_entries is True


def test_policy_rejects_nonpositive_cutoff():
    with pytest.raises(IntradayGuardError, match="positive timedelta"):
        IntradayClosePolicy(preclose_cutoff=timedelta(0))


def test_session_requires_ordered_utc_boundaries_and_matching_symbol():
    with pytest.raises(IntradayGuardError, match="must follow"):
        TradingSessionWindow(
            symbol="EURUSD",
            session_id="bad-session",
            schedule_version="calendar-v1",
            session_open_utc=CLOSE,
            session_close_utc=OPEN,
        )
    with pytest.raises(IntradayGuardError, match="does not match"):
        evaluate(
            OPEN + timedelta(hours=1),
            session=TradingSessionWindow(
                symbol="GBPUSD",
                session_id="other-symbol",
                schedule_version="calendar-v1",
                session_open_utc=OPEN,
                session_close_utc=CLOSE,
            ),
        )


def test_invalid_account_snapshots_are_rejected():
    with pytest.raises(IntradayGuardError, match="symbol does not match"):
        evaluate(
            OPEN + timedelta(hours=1),
            positions=(position(symbol="GBPUSD"),),
        )
    with pytest.raises(IntradayGuardError, match="future"):
        evaluate(
            OPEN,
            positions=(position(opened_at=OPEN + timedelta(minutes=1)),),
        )
    with pytest.raises(IntradayGuardError, match="unique"):
        evaluate(
            OPEN + timedelta(hours=1),
            positions=(position(), position()),
        )
    with pytest.raises(IntradayGuardError, match="finite positive Decimal"):
        OpenPosition(
            position_id="bad-quantity",
            symbol="EURUSD",
            opened_at_utc=OPEN,
            quantity=Decimal(0),
        )


def test_guard_requires_explicit_reconciliation_and_policy_types():
    with pytest.raises(IntradayGuardError, match="AccountStateStatus"):
        evaluate(
            OPEN,
            account_state="reconciled",
        )
    with pytest.raises(IntradayGuardError, match="IntradayClosePolicy"):
        evaluate(
            OPEN,
            policy=None,
        )
