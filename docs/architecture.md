# Architecture baseline

Layer 1 predicts environment/regime. Layer 2 classifies five mutually exclusive 1H tactical phases (trend continuation, trend pullback, range rotation, breakout, no-trade) using the aligned Layer 1 Micro direction. Layer 3 produces a passive, expiring limit-order proposal, tracks OMS-fed partial fills and signal-decay cancellations, and never issues a broker command. Layer 4 is deterministic risk authorization with absolute veto authority.

## Explicit scope exclusions

HATS has no external news/events intelligence subsystem. Do not add news-feed ingestion, economic-event calendars, event-impact scoring, news sentiment, or news-derived model features. Layer 4 still enforces manually configured blackout windows as deterministic policy; these are not populated by external calendars or news feeds. Invalid or unavailable required blackout configuration fails closed for new entries. A news blackout cancels pending entries but does not independently force-close existing positions. Predictive and risk decisions use validated market, account, and execution data only. Market-derived volatility and environmental instability remain in scope.

This exclusion applies to external news and scheduled economic events. It does not prohibit internal software events, market-data quality records, configuration audit records, or replayable processing messages; those are operational infrastructure, not a trading news/events layer.

## Execution boundary

The broker adapter must accept only an authorized command produced after Layer 4 checks. This scaffold has no broker execution implementation. Paper mode is the default. HATS executes on completed 1H candles and is a day-trading system: no position may remain open into the next broker trading day. Layer 4 uses broker/instrument-specific schedules and a 90-minute pre-close cutoff to block new entries, cancel pending entry intents and emit close intents for open positions. It does not yet dispatch those intents or verify flat state; that requires the OMS close dispatcher, broker adapter and reconciliation loop. Unfilled limit entries expire; market-order fallback is prohibited for entries. Protective exits are separate from entry-order type. The exit planner produces reduce-only marketable IOC limits with a bounded slippage collar for routine exits; the emergency deadline and hard daily-drawdown breach produce reduce-only market IOC plans. Protective orders must remain active until the broker confirms the position is flat.

## Frontend configuration lifecycle

1. Load active config/version.
2. Edit typed settings in the frontend.
3. Backend validates a draft against the expected active version.
4. UI shows a digest and requires the user to type APPLY CONFIG.
5. Backend rechecks the version, activates the new config and records an audit event.
6. Stale drafts return a conflict and must be reviewed again.

The current backend persists configuration, market data and layer records through SQLAlchemy (SQLite for local development; PostgreSQL is supported). Production still requires authentication, authorization, secret management, monitoring and rollback. The frontend configuration lifecycle controls the general SystemConfig snapshot; Layer 4 risk thresholds are separately loaded from mandatory deployment environment settings and are not yet wired to frontend activation. Layer 1–3 rule JSON is data only; model-specific schemas and compatibility checks must be implemented before live use.

Fail closed for new entries if market data, account/risk state or required model output is stale/unknown. Unknown broker order state is unresolved, not failed; reconcile before retrying. Pausing strategy means disable new entries, not abandon positions or cancel protective orders. Daily loss lockout must persist across restart in production.

Planned boundaries: apps/web (control plane), apps/api (configuration/orchestration), packages/contracts, packages/market-data, packages/model-adapters, packages/broker-adapters, crates/hats-risk (Rust deterministic risk), tests (unit/contract/integration/property/end-to-end). Start as a modular monolith. PostgreSQL is durable source of truth; cache/event infrastructure is not authoritative.

## Feature pipeline

The shared feature pipeline consumes source-specific, closed canonical candles and persists immutable, versioned snapshots. Layer 1, Layer 2, and Layer 3 receive separate projections over the same deterministic core calculations. Feature availability is not a strategy decision or risk authorization. A model adapter must validate feature-set version, warm-up, freshness, nullability, and training/serving compatibility before inference. Layer 4 remains isolated from feature calculations and retains absolute veto authority.

Feature computation is currently an explicit development API operation, not an automatic ingestion side effect. Production should use a durable event/outbox or equivalent replayable work queue and an idempotent feature worker; ingestion must not depend on model/feature latency. Worker restart, duplicate delivery, poison messages, backpressure, and dead-letter recovery require explicit operational policies before live use.


See [Layer 2 phase identification](layer2.md) for the taxonomy, forward-label methodology, cost treatment, dataset leakage controls, serving contract and persistence semantics.


## Layer 1 training and live feature parity

Layer 1's target production input is a versioned tick-enriched 1H tabular observation. A provider adapter normalizes live bid/ask events, a bounded session-aware aggregator finalizes each completed hour, and a durable worker computes the same feature functions used by offline historical dataset generation. Feature schema, source profile, units, ordering, nullability, aggregation version, and availability rules are artifact-bound. Raw tick rows are retained for replay and feature generation, not passed directly to the tabular estimators. M1-only data requires a separately validated feature profile/model or an explicit degraded/abstain result; it is not silently mixed with tick-derived columns.

The existing generic `core-v1` candle feature snapshots remain the shared baseline for Layers 2 and 3. They are not, by themselves, the complete Layer 1 tick-enriched model input. Layer 1's dedicated high-resolution feature contract is specified in [docs/layer1-data-pipeline.md](layer1-data-pipeline.md). Training and serving must use the same pure feature implementation; ingestion remains asynchronous and independent of model latency.


### Layer 1 historical/live data parity

Layer 1's approved research input is a 130-column tick-enriched 1H tabular
observation per symbol and completed decision timestamp. Canonical quote events
are aggregated once into 1H observations; 4H and 1D analytical projections are
derived from those same hourly aggregates. All timeframes use a DST-aware
New York 17:00 FX close calendar. Historical replay and live inference share
the same aggregation and feature-vector functions. The implementation status
and outstanding provider/persistence integration are tracked in
[docs/layer1-training-spec.md](layer1-training-spec.md).
