# HATS — Hierarchical Automated Trading System

HATS is a modular, paper-first intraday FX system under development. The foundation includes a React control plane, a validated configuration API, explicit confirmation before activation, UTC/time-zone utilities, canonical market-data contracts and persistence, and automated tests. It is NOT ready for live trading.

## Current decisions

- Predictive Layer 1 (environment), Layer 2 (phase), and Layer 3 (entry proposal).
- Layer 4 is deterministic risk authorization with absolute veto authority.
- News feeds, economic-event calendars, news sentiment, and news-driven trading controls are excluded from HATS.
- Paper mode by default. Canonical candle/quote ingestion and persistence are implemented, but no live market-data provider or broker adapter is active.
- Execution timeframe is 1H; HATS is intraday-only and must not carry positions into the next broker trading day. The broker-session close guard uses a 90-minute pre-close cutoff and emits entry-cancel/position-close intents. These intents are not operational until an OMS dispatcher and broker adapter are connected.
- Entry orders are limit-only; unfilled entries expire. Market-order fallback is prohibited for entries. Layer 4 independently plans reduce-only marketable-limit IOC routine exits and market IOC emergency exits; protective orders must remain active until broker-confirmed flatness. Exit plans are not yet dispatched.
- Layer 4 contains deterministic risk authorization, single-use persisted receipts, transactional receipt-to-lifecycle creation, versioned manual blackout configuration, and explicit configuration freshness checks. The manual blackout schedule is the only event restriction source; no external news/calendar service is included.
- Layer 4 risk thresholds are loaded from mandatory deployment environment settings. The frontend configuration plane is not yet wired to the Layer 4 risk engine, and frontend configuration changes must not be treated as active trading-risk policy.
- Active configuration, version snapshots, pending drafts, audit records, market candles/quotes, Layer 1 feature batches, Layer 2 assessments, Layer 3 proposals/order lifecycles and Layer 4 authorization/blackout records are stored in a database. SQLite is the local default; PostgreSQL is supported.

## Run in Codespaces or locally

Python 3.12+, Node 20+.

    python -m pip install -e ".[dev]"
    alembic upgrade head
    uvicorn hats_api.main:app --reload --app-dir apps/api

In another terminal:

    cd apps/web
    npm install
    npm run dev

Open forwarded port 5173. The API runs on port 8000; Vite proxies API requests to it by default, which is compatible with Codespaces. Set VITE_API_BASE_URL only when the API is hosted at a separate base URL. Run backend tests with python -m pytest; run lint with python -m ruff check apps/api tests; build the frontend with cd apps/web && npm run build.

By default, local development uses .hats/hats.db. Set HATS_DATABASE_URL to override the database URL. For PostgreSQL, install the project dependencies and set a URL such as postgresql+psycopg://user:password@host:5432/hats. Do not commit credentials or database files.

The frontend's initial risk values (including 1% default trade risk, 0.5% drawdown throttle and 2% daily equity loss lockout) are provisional configuration values, not the active Layer 4 policy and not validated trading recommendations. The Layer 4 engine requires its own explicit deployment thresholds and is not yet wired into the runtime authorization path. Codespaces is a development environment, not a live execution host.

Market-data contracts and quality semantics are documented in docs/market-data.md. The Broker & Data UI reads candle, health, and quality endpoints; Overview reads system status and backend time; configuration and audit views use their respective APIs. The endpoint-to-screen mapping is documented in docs/frontend-api.md. Market data is not yet wired to Layers 1–4. Do not expose development endpoints publicly.

See docs/architecture.md, docs/time-semantics.md, docs/market-data.md, docs/features.md, docs/frontend-api.md, and docs/operations.md.


- Layer 1 production model family: CatBoost + LightGBM + Ridge. XGBoost is excluded. The ensemble is promoted only if purged chronological out-of-sample evaluation beats the best individual model on the approved objectives.
- Layer 1 model observations are completed 1H tabular rows enriched with causally aggregated bid/ask tick features. Raw ticks are retained for replay and aggregation, not fed as individual model rows. Live serving must use the same versioned feature pipeline as historical training; M1-only inputs require a separately validated profile or abstention.


### Layer 1 research/training status

Layer 1's approved training design uses CatBoost + LightGBM + Ridge (XGBoost
excluded), one completed 1H decision sample per symbol, and three aligned
analytical projections (Macro 1D, Intermediate 4H, Micro 1H). The v1 research
schema contains 130 numeric features and 18 forward targets. Tick-derived
features are attached to Micro/1H only. Target thresholds are fitted within
purged chronological training folds.

The repository contains target-label, tick aggregation, feature-vector,
dataset-join/CSV, and walk-forward split primitives. The historical raw-data
reader/orchestrator, selected live provider adapter, feed coverage monitor,
fold-aware calibration orchestration, and model training/evaluation are not
yet complete. Layer 1 is not training-ready or enabled for live trading.

See [Layer 1 training specification](docs/layer1-training-spec.md) and
[Layer 1 data pipeline](docs/layer1-data-pipeline.md).


Additional Layer 1 research primitives now include the FTMO MT5 side-specific
bid/ask reconstruction importer, session-calendar-aware historical coverage
report, fold-local 18-target calibration/label assembly, and multiclass
probability evaluation metrics. The original FTMO CSV bytes are not currently
available in the conversation Library, so the importer has unit-test coverage
but has not yet been run against the real source files.


Layer 1 multi-timeframe candle alignment is New York 17:00 close, DST-aware.
Raw ticks are aggregated once into 1H observations; 4H and 1D feature
projections are derived from the same hourly aggregates rather than repeatedly
scanning raw tick history. The historical and live paths are designed to share
the same aggregator and feature-vector functions.


Layer 1 research datasets can be exported as deterministic CSV or optional
Zstandard-compressed Parquet with embedded feature/label schema metadata.
PyArrow is part of the optional ML dependency group only.
