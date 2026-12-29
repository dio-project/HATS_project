from datetime import UTC, datetime, timedelta
from decimal import Decimal

from fastapi.testclient import TestClient

from hats_api import main
from hats_api.layer2.contracts import MarketPhase, PhaseDirection
from hats_api.layer3.contracts import EntrySide, Layer3LimitOrderProposal
from hats_api.layer3.persistence import Layer3Store
from hats_api.storage import ConfigStore

NOW = datetime(2026, 1, 5, 12, tzinfo=UTC)


def make_proposal():
    return Layer3LimitOrderProposal(
        proposal_id="a" * 64,
        symbol="EURUSD",
        source="api-feed",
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
        layer1_assessment_id="layer1-api",
        phase_prediction_digest="b" * 64,
        feature_digest="c" * 64,
        model_id="entry-model",
        model_version="1.0.0",
        model_artifact_sha256="d" * 64,
    )


def test_layer3_read_api_exposes_proposals_and_order_lifecycle(monkeypatch, tmp_path):
    store = Layer3Store(ConfigStore(f"sqlite:///{tmp_path / 'layer3-api.db'}"))
    monkeypatch.setattr(main, "layer3_store", store)
    client = TestClient(main.app)
    proposal = make_proposal()

    missing = client.get("/api/layer3/proposals")
    assert missing.status_code == 422

    store.persist_proposal(proposal)
    history = client.get(
        "/api/layer3/proposals",
        params={"symbol": "EURUSD", "source": "api-feed", "limit": 10},
    )
    detail = client.get(f"/api/layer3/proposals/{proposal.proposal_id}")
    assert history.status_code == 200
    assert len(history.json()["proposals"]) == 1
    assert detail.status_code == 200
    assert detail.json()["proposal_id"] == proposal.proposal_id

    with store.store.session() as session:
        store._create_authorized_order_in_session(
            session,
            client_order_id="api-client-order",
            proposal_id=proposal.proposal_id,
            authorized_quantity=Decimal("1.0"),
            risk_authorization_id="risk-auth-api",
            risk_authorization_sha256="e" * 64,
            submitted_at_utc=NOW,
        )
    order = client.get("/api/layer3/orders/api-client-order")
    assert order.status_code == 200
    assert order.json()["status"] == "pending_submission"
    assert order.json()["requested_quantity"] == "1.0"

    store.mark_submitted("api-client-order", submitted_at_utc=NOW)
    acknowledged = client.get("/api/layer3/orders/api-client-order")
    assert acknowledged.status_code == 200
    assert acknowledged.json()["status"] == "submitted"

    assert client.get("/api/layer3/proposals/missing").status_code == 404
    assert client.get("/api/layer3/orders/missing").status_code == 404
