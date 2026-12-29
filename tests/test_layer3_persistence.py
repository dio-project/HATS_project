from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer2.contracts import MarketPhase, PhaseDirection
from hats_api.layer3.contracts import EntrySide, Layer3LimitOrderProposal
from hats_api.layer3.lifecycle import ExecutionFill, OrderLifecycleStatus
from hats_api.layer3.persistence import (
    Layer3PersistenceConflict,
    Layer3PersistenceError,
    Layer3Store,
)
from hats_api.storage import ConfigStore

NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)


def proposal():
    return Layer3LimitOrderProposal(
        proposal_id="a" * 64,
        symbol="EURUSD",
        source="persist-feed",
        side=EntrySide.BUY,
        phase=MarketPhase.TREND_CONTINUATION,
        direction=PhaseDirection.BULLISH,
        reference_time_utc=NOW - timedelta(minutes=1),
        created_at_utc=NOW,
        expires_at_utc=NOW + timedelta(hours=1),
        session_close_at_utc=NOW + timedelta(hours=2),
        reference_mid_price=Decimal("1.10010"),
        limit_price=Decimal("1.09985"),
        tick_size=Decimal("0.00001"),
        atr=Decimal("0.001"),
        limit_offset_atr=Decimal("0.25"),
        stop_distance_atr=Decimal("1.0"),
        target_distance_atr=Decimal("2.0"),
        expected_fill_probability=Decimal("0.75"),
        expected_net_r=Decimal("0.25"),
        signal_half_life_seconds=1800,
        layer1_assessment_id="layer1-assessment",
        phase_prediction_digest="b" * 64,
        feature_digest="c" * 64,
        model_id="entry-model",
        model_version="1.0.0",
        model_artifact_sha256="d" * 64,
    )


@pytest.fixture
def layer3_store(tmp_path):
    return Layer3Store(ConfigStore(f"sqlite:///{tmp_path / 'layer3.db'}"))


def create_order(layer3_store, **values):
    with layer3_store.store.session() as session:
        return layer3_store._create_authorized_order_in_session(session, **values)


def test_proposal_persistence_is_append_only_and_idempotent(layer3_store):
    entry = proposal()
    first = layer3_store.persist_proposal(entry)
    second = layer3_store.persist_proposal(entry)

    assert first.status == "stored"
    assert second.status == "existing"
    assert first.payload_sha256 == second.payload_sha256
    assert layer3_store.get_proposal(entry.proposal_id) == entry

    changed = entry.model_copy(update={"expected_net_r": Decimal("0.30")})
    with pytest.raises(Layer3PersistenceConflict, match="different content"):
        layer3_store.persist_proposal(changed)


def test_order_lifecycle_requires_receipt_and_persists_partial_fills(layer3_store):
    entry = proposal()
    layer3_store.persist_proposal(entry)

    with pytest.raises(Layer3PersistenceError, match="unknown proposal"):
        create_order(layer3_store,
            client_order_id="unknown",
            proposal_id="f" * 64,
            authorized_quantity=Decimal(1),
            risk_authorization_id="risk-auth-1",
            risk_authorization_sha256="e" * 64,
            submitted_at_utc=NOW,
        )

    order = create_order(layer3_store,
        client_order_id="client-1",
        proposal_id=entry.proposal_id,
        authorized_quantity=Decimal("1.0"),
        risk_authorization_id="risk-auth-1",
        risk_authorization_sha256="e" * 64,
        submitted_at_utc=NOW,
    )
    assert order.status is OrderLifecycleStatus.PENDING_SUBMISSION
    order = layer3_store.mark_submission_unknown(
        "client-1",
        observed_at_utc=NOW + timedelta(seconds=1),
    )
    assert order.status is OrderLifecycleStatus.SUBMISSION_UNKNOWN
    order = layer3_store.mark_submitted(
        "client-1",
        submitted_at_utc=NOW + timedelta(seconds=2),
    )
    assert order.status is OrderLifecycleStatus.SUBMITTED

    fill = ExecutionFill(
        execution_id="execution-1",
        quantity=Decimal("0.4"),
        price=Decimal("1.09985"),
        executed_at_utc=NOW + timedelta(seconds=1),
    )
    partial = layer3_store.apply_fill("client-1", fill)
    duplicate = layer3_store.apply_fill("client-1", fill)
    assert partial.status is OrderLifecycleStatus.PARTIALLY_FILLED
    assert duplicate == partial
    assert layer3_store.get_order("client-1") == partial

    layer3_store.request_cancel(
        "client-1",
        requested_at_utc=NOW + timedelta(seconds=2),
    )
    cancelled = layer3_store.confirm_cancel(
        "client-1",
        confirmed_at_utc=NOW + timedelta(seconds=3),
    )
    assert cancelled.status is OrderLifecycleStatus.CANCELLED
    assert cancelled.filled_quantity == Decimal("0.4")


def test_execution_id_reuse_with_different_payload_is_a_conflict(layer3_store):
    entry = proposal()
    layer3_store.persist_proposal(entry)
    create_order(layer3_store,
        client_order_id="client-2",
        proposal_id=entry.proposal_id,
        authorized_quantity=Decimal(1),
        risk_authorization_id="risk-auth-2",
        risk_authorization_sha256="f" * 64,
        submitted_at_utc=NOW,
    )
    layer3_store.mark_submitted("client-2", submitted_at_utc=NOW)
    fill = ExecutionFill(
        execution_id="execution-2",
        quantity=Decimal("0.2"),
        price=Decimal("1.09985"),
        executed_at_utc=NOW + timedelta(seconds=1),
    )
    layer3_store.apply_fill("client-2", fill)
    conflicting = ExecutionFill(
        execution_id="execution-2",
        quantity=Decimal("0.3"),
        price=Decimal("1.09985"),
        executed_at_utc=NOW + timedelta(seconds=1),
    )
    with pytest.raises(Layer3PersistenceConflict, match="reused"):
        layer3_store.apply_fill("client-2", conflicting)


def test_one_proposal_cannot_create_multiple_order_lifecycles(layer3_store):
    entry = proposal()
    layer3_store.persist_proposal(entry)
    create_order(layer3_store,
        client_order_id="client-3",
        proposal_id=entry.proposal_id,
        authorized_quantity=Decimal(1),
        risk_authorization_id="risk-auth-3",
        risk_authorization_sha256="a" * 64,
        submitted_at_utc=NOW,
    )
    with pytest.raises(Layer3PersistenceConflict, match="already exists"):
        create_order(layer3_store,
            client_order_id="client-4",
            proposal_id=entry.proposal_id,
            authorized_quantity=Decimal(1),
            risk_authorization_id="risk-auth-4",
            risk_authorization_sha256="b" * 64,
            submitted_at_utc=NOW,
        )


def test_order_submission_after_proposal_expiry_is_rejected(layer3_store):
    entry = proposal()
    layer3_store.persist_proposal(entry)
    with pytest.raises(Layer3PersistenceError, match="expired"):
        create_order(layer3_store,
            client_order_id="client-late",
            proposal_id=entry.proposal_id,
            authorized_quantity=Decimal(1),
            risk_authorization_id="risk-auth-late",
            risk_authorization_sha256="c" * 64,
            submitted_at_utc=NOW + timedelta(hours=1),
        )



def test_layer4_authorization_receipt_is_single_use(layer3_store):
    first = proposal()
    second = first.model_copy(
        update={
            "proposal_id": "b" * 64,
            "feature_digest": "f" * 64,
        }
    )
    layer3_store.persist_proposal(first)
    layer3_store.persist_proposal(second)
    create_order(layer3_store,
        client_order_id="client-auth-1",
        proposal_id=first.proposal_id,
        authorized_quantity=Decimal(1),
        risk_authorization_id="single-use-risk-receipt",
        risk_authorization_sha256="e" * 64,
        submitted_at_utc=NOW,
    )

    with pytest.raises(Layer3PersistenceConflict, match="already been consumed"):
        create_order(layer3_store,
            client_order_id="client-auth-2",
            proposal_id=second.proposal_id,
            authorized_quantity=Decimal(1),
            risk_authorization_id="single-use-risk-receipt",
            risk_authorization_sha256="e" * 64,
            submitted_at_utc=NOW,
        )
