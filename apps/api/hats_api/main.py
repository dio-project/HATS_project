"""HATS configuration, health, and market-data API."""
import os
from datetime import UTC, datetime
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from hats_api.config import ConfirmRequest, DraftRequest
from hats_api.features import (
    FeatureError,
    FeaturePipeline,
    FeatureSnapshotConflict,
    NoClosedCandles,
)
from hats_api.layer2.persistence import Layer2PhaseStore
from hats_api.layer3.persistence import Layer3Store
from hats_api.market_data import CandleEvent, MarketDataService, QuoteTickEvent
from hats_api.storage import (
    ConfigStore,
    DraftNotFound,
    InvalidConfirmation,
    VersionConflict,
)

app = FastAPI(title="HATS API", version="0.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

store = ConfigStore()
store.initialize()
def configured_quote_staleness_seconds() -> int | None:
    """Read the operator-supplied quote freshness threshold without guessing."""
    raw_value = os.getenv("HATS_MAX_QUOTE_STALENESS_SECONDS")
    if raw_value is None:
        return None
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(
            "HATS_MAX_QUOTE_STALENESS_SECONDS must be a positive integer"
        ) from exc
    if value <= 0 or str(value) != raw_value.strip():
        raise RuntimeError(
            "HATS_MAX_QUOTE_STALENESS_SECONDS must be a positive integer"
        )
    return value


market_data = MarketDataService(
    store,
    max_quote_staleness_seconds=configured_quote_staleness_seconds(),
)
feature_pipeline = FeaturePipeline(store)
layer2_phase_store = Layer2PhaseStore(store)
layer3_store = Layer3Store(store)


def utc_now():
    return datetime.now(UTC)


def validate_timezone(name: str):
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise HTTPException(
            status_code=422, detail=f"Unknown IANA time zone: {name}"
        ) from exc


@app.get("/health")
def health():
    active = store.get_active()
    return {"status": "ok", "execution_mode": active.layer4.execution_mode, "utc": utc_now()}


@app.get("/api/config")
def get_config():
    return {"active": store.get_active().model_dump(mode="json"), "drafts_require_confirmation": True}


@app.get("/api/audit")
def get_audit():
    return {"events": store.get_audit(limit=100)}


@app.get("/api/config/history")
def get_config_history():
    return store.get_history()


@app.get("/api/config/history/{version}")
def get_config_version(version: int):
    item = store.get_version(version)
    if item is None:
        raise HTTPException(status_code=404, detail="Configuration version not found")
    return item


@app.post("/api/config/history/clear")
def clear_config_history(payload: dict):
    if payload.get("confirmation_phrase") != "CLEAR HISTORY":
        raise HTTPException(status_code=400, detail="Confirmation phrase does not match")
    retained_version = store.clear_history()
    return {"status": "cleared", "active_version_retained": retained_version}


@app.post("/api/config/drafts")
def create_draft(request: DraftRequest):
    candidate = request.proposed_config
    validate_timezone(candidate.layer4.daily_reset_timezone)
    if candidate.layer3.rules.get("entry_order_type", "limit") != "limit":
        raise HTTPException(status_code=422, detail="Entry order type must remain limit")
    if candidate.layer3.rules.get("market_order_fallback", False) is not False:
        raise HTTPException(status_code=422, detail="Market-order fallback is prohibited")
    try:
        return store.create_draft(
            expected_version=request.expected_version,
            candidate=candidate,
            draft_id=str(uuid4()),
        )
    except VersionConflict as exc:
        raise HTTPException(
            status_code=409,
            detail={
                "message": "Active configuration changed; reload before editing.",
                "active_version": exc.active_version,
            },
        ) from exc


@app.post("/api/config/confirm")
def confirm_draft(request: ConfirmRequest):
    try:
        return store.confirm_draft(request.draft_id, request.confirmation_phrase)
    except InvalidConfirmation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DraftNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except VersionConflict as exc:
        raise HTTPException(
            status_code=409,
            detail=f"Active config changed to version {exc.active_version}; create a new draft",
        ) from exc


@app.get("/api/time/now")
def time_now(timezone_name: str = "UTC"):
    validate_timezone(timezone_name)
    instant = utc_now()
    return {
        "utc": instant.isoformat(),
        "timezone": timezone_name,
        "local": instant.astimezone(ZoneInfo(timezone_name)).isoformat(),
        "unix_ms": int(instant.timestamp() * 1000),
    }


@app.post("/api/market-data/candles")
def ingest_market_candle(candle: CandleEvent):
    result = market_data.ingest(candle)
    if result.status == "conflict":
        raise HTTPException(
            status_code=409,
            detail={
                "message": "A different candle already exists for this source and interval.",
                **result.model_dump(),
            },
        )
    if result.status == "rejected":
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Candle timestamp is too far in the future.",
                **result.model_dump(),
            },
        )
    return result.model_dump()


@app.get("/api/market-data/candles")
def get_market_candles(
    symbol: str = Query(min_length=3, max_length=20),
    timeframe: str = Query(pattern="^(5m|15m|30m|1h|4h|5h|12h|1d)$"),
    limit: int = Query(default=500, ge=1, le=5000),
):
    return {"candles": market_data.get_candles(symbol, timeframe, limit)}


@app.post("/api/market-data/quotes")
def ingest_market_quote(quote: QuoteTickEvent):
    result = market_data.ingest_quote(quote)
    if result.status == "conflict":
        raise HTTPException(
            status_code=409,
            detail={
                "message": "A different quote already exists for this source timestamp and sequence.",
                **result.model_dump(),
            },
        )
    if result.status == "rejected":
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Quote timestamp or sequence is invalid for canonical ordering.",
                **result.model_dump(),
            },
        )
    return result.model_dump()


@app.get("/api/market-data/quotes")
def get_market_quotes(
    start_time_utc: datetime,
    end_time_utc: datetime,
    symbol: str = Query(min_length=3, max_length=20),
    source: str = Query(min_length=1, max_length=100),
    limit: int = Query(default=100000, ge=1, le=500000),
):
    try:
        quotes = market_data.get_quotes(
            symbol,
            source,
            start_time_utc,
            end_time_utc,
            limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"quotes": quotes}


@app.get("/api/market-data/quotes/page")
def get_market_quote_page(
    start_time_utc: datetime,
    end_time_utc: datetime,
    symbol: str = Query(min_length=3, max_length=20),
    source: str = Query(min_length=1, max_length=100),
    page_size: int = Query(default=100000, ge=1, le=500000),
    cursor: str | None = Query(default=None, min_length=1, max_length=64),
):
    try:
        return market_data.get_quotes_page(
            symbol,
            source,
            start_time_utc,
            end_time_utc,
            page_size=page_size,
            cursor=cursor,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/market-data/quotes/health")
def get_market_quote_health(
    symbol: str | None = Query(default=None, min_length=3, max_length=20),
    source: str | None = Query(default=None, min_length=1, max_length=100),
):
    return market_data.quote_health(symbol, source)


@app.get("/api/market-data/quality")
def get_market_data_quality(limit: int = Query(default=100, ge=1, le=1000)):
    return {"events": market_data.get_quality_events(limit)}


@app.get("/api/market-data/health")
def get_market_data_health():
    return market_data.health()


@app.get("/api/market-data/candles/outbox/status")
def get_completed_candle_outbox_status():
    return market_data.completed_candle_outbox_status()


@app.post("/api/features/compute")
def compute_latest_features(
    symbol: str = Query(min_length=3, max_length=20),
    timeframe: str = Query(pattern="^(5m|15m|30m|1h|4h|5h|12h|1d)$"),
    source: str = Query(min_length=1, max_length=100),
):
    try:
        result = feature_pipeline.compute_latest(symbol, timeframe, source)
        return result.model_dump(mode="json")
    except NoClosedCandles as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FeatureSnapshotConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FeatureError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/features/latest")
def get_latest_features(
    symbol: str = Query(min_length=3, max_length=20),
    timeframe: str = Query(pattern="^(5m|15m|30m|1h|4h|5h|12h|1d)$"),
    source: str = Query(min_length=1, max_length=100),
):
    result = feature_pipeline.get_latest(symbol, timeframe, source)
    if result is None:
        raise HTTPException(status_code=404, detail="No feature snapshot exists for this source")
    return result.model_dump(mode="json")


@app.get("/api/system/status")
def system_status():
    active = store.get_active()
    return {
        "execution_mode": active.layer4.execution_mode,
        "pipeline": ["market_data", "features", "layer1", "layer2", "layer3", "layer4_risk"],
        "broker_connected": False,
        "trading_enabled": False,
        "layer4_risk_engine_wired": False,
        "oms_adapter_available": False,
        "broker_reconciliation_active": False,
        "note": (
            "Market-data and feature snapshots are available, but predictive "
            "inference, Layer 4 authorization, OMS submission, and broker "
            "reconciliation are not wired. Trading remains disabled."
        ),
    }



@app.get("/api/layer2/phase/latest")
def get_latest_layer2_phase(
    symbol: str = Query(min_length=3, max_length=20),
    source: str = Query(min_length=1, max_length=100),
):
    prediction = layer2_phase_store.get_latest(symbol, source)
    if prediction is None:
        raise HTTPException(
            status_code=404,
            detail="No Layer 2 phase assessment exists for this symbol and source",
        )
    return prediction.model_dump(mode="json")


@app.get("/api/layer2/phase/history")
def get_layer2_phase_history(
    symbol: str = Query(min_length=3, max_length=20),
    source: str = Query(min_length=1, max_length=100),
    limit: int = Query(default=100, ge=1, le=1000),
):
    return {
        "assessments": [
            item.model_dump(mode="json")
            for item in layer2_phase_store.get_history(symbol, source, limit=limit)
        ]
    }



@app.get("/api/layer3/proposals")
def get_layer3_proposal_history(
    symbol: str = Query(min_length=3, max_length=20),
    source: str = Query(min_length=1, max_length=100),
    limit: int = Query(default=100, ge=1, le=1000),
):
    return {
        "proposals": [
            item.model_dump(mode="json")
            for item in layer3_store.get_history(symbol, source, limit=limit)
        ]
    }


@app.get("/api/layer3/proposals/{proposal_id}")
def get_layer3_proposal(proposal_id: str):
    proposal = layer3_store.get_proposal(proposal_id)
    if proposal is None:
        raise HTTPException(status_code=404, detail="Layer 3 proposal not found")
    return proposal.model_dump(mode="json")


@app.get("/api/layer3/orders/{client_order_id}")
def get_layer3_order(client_order_id: str):
    order = layer3_store.get_order(client_order_id)
    if order is None:
        raise HTTPException(status_code=404, detail="Layer 3 order lifecycle not found")
    return {
        "client_order_id": order.client_order_id,
        "proposal_id": order.proposal_id,
        "risk_authorization_id": order.risk_authorization_id,
        "risk_authorization_sha256": order.risk_authorization_sha256,
        "requested_quantity": str(order.requested_quantity),
        "filled_quantity": str(order.filled_quantity),
        "average_fill_price": (
            str(order.average_fill_price)
            if order.average_fill_price is not None
            else None
        ),
        "status": order.status.value,
        "execution_ids": sorted(order.execution_ids),
        "updated_at_utc": order.updated_at_utc.isoformat(),
    }
