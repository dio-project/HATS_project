# Architecture baseline

Layer 1 predicts environment/regime. Layer 2 identifies the tactical market phase from a complete Layer 1 assessment. Layer 3 produces a tactical entry proposal and never issues a broker command. Layer 4 is deterministic risk authorization with absolute veto authority. OMS order creation requires the matching persisted Layer 4 authorized risk decision and authorization, and revalidates the authorized proposal, quantity, prices, policy, account snapshot, evidence digest, and expiry before accepting the initial order event.

## Explicit scope exclusions

HATS has no external news/events intelligence subsystem. Do not add news-feed ingestion, economic-event calendars, event-impact scoring, news sentiment, or news-derived model features. Layer 4 still enforces manually configured blackout windows as deterministic policy; these are not populated by external calendars or news feeds. Invalid or unavailable required blackout configuration fails closed for new entries. A news blackout cancels pending entries but does not independently force-close existing positions. Predictive and risk decisions use validated market, account, and execution data only. Market-derived volatility and environmental instability remain in scope.

This exclusion applies to external news and scheduled economic events. It does not prohibit internal software events, market-data quality records, configuration audit records, or replayable processing messages; those are operational infrastructure, not a trading news/events layer.

## Execution boundary

The broker adapter must accept only an authorized command produced after Layer 4 checks. This scaffold has no broker execution implementation. Paper mode is the default. HATS executes on completed 1H candles and is a day-trading system: no position may remain open into the next broker trading day. Layer 4 uses broker/instrument-specific schedules and a 90-minute pre-close cutoff, stops new entries, cancels pending entries, closes open positions, and verifies flat state by broker reconciliation. Unfilled limit entries expire; market-order fallback is prohibited for entries. Protective exits are separate from entry-order type and should use supported broker protection mechanisms where possible. The exact daily-close exit order and emergency fallback policy remains an explicit design decision; it must not weaken the no-overnight invariant.

## Frontend configuration lifecycle

1. Load active config/version.
2. Edit typed settings in the frontend.
3. Backend validates a draft against the expected active version.
4. UI shows a digest and requires the user to type APPLY CONFIG.
5. Backend rechecks the version, activates the new config and records an audit event.
6. Stale drafts return a conflict and must be reviewed again.

The initial backend uses in-memory state. Production requires PostgreSQL transactions, durable configuration history/audit, authentication, authorization, secret management and rollback. Layer 1–3 rule JSON is data only; model-specific schemas and compatibility checks must be implemented before live use.

Fail closed for new entries if market data, account/risk state or required model output is stale/unknown. Unknown broker order state is unresolved, not failed; reconcile before retrying. Pausing strategy means disable new entries, not abandon positions or cancel protective orders. Daily loss lockout must persist across restart in production.

Planned boundaries: apps/web (control plane), apps/api (configuration/orchestration), packages/contracts, packages/market-data, packages/model-adapters, packages/broker-adapters, crates/hats-risk (Rust deterministic risk), tests (unit/contract/integration/property/end-to-end). Start as a modular monolith. PostgreSQL is durable source of truth; cache/event infrastructure is not authoritative.

## Feature pipeline

The shared feature pipeline consumes source-specific, closed canonical candles and persists immutable, versioned snapshots. Layer 1, Layer 2, and Layer 3 receive separate projections over the same deterministic core calculations. Feature availability is not a strategy decision or risk authorization. A model adapter must validate feature-set version, warm-up, freshness, nullability, and training/serving compatibility before inference. Layer 4 remains isolated from feature calculations and retains absolute veto authority.

Layer 1 feature computation is dispatched through a durable completed-candle outbox and a separately supervised, idempotent worker. Delivery is at-least-once; duplicate processing is handled by deterministic job identity and immutable feature persistence. Layer 2 exposes the causal Layer 1 projection, persisted feature vectors, forward-outcome labels, calibrated phase decision contract, probability-aware evaluation, append-only decision and model-manifest registries, artifact compatibility checks, leakage-resistant dataset splits, and an idempotent inference service. Offline LightGBM candidate training, validation-only temperature calibration, test-only evaluation, and content-addressed artifact storage/loading are implemented. No model is production-eligible until it passes shadow monitoring with explicit health and distribution-shift monitors; these monitors fail closed when absent.

Layer 3 now exposes the 1H execution-context feature vector, phase-gated passive limit proposal builder, model compatibility contract, signal-decay cancellation evaluator, append-only feature-vector and proposal persistence. OMS is a separate downstream package with a pure state reducer and durable partial-fill history. It does not set quantity or protective orders and cannot submit broker commands. A trained entry model, broker adapter/reconciliation worker, and Layer 4 authorization are still required before live execution.


## Layer 2 market-phase taxonomy

Layer 2 uses six mutually exclusive states: trend impulse, trend pullback,
range rotation, breakout transition, reversal transition, and unresolved.
Trend pullback is the primary context for trend-aligned limit-entry research;
range rotation is a separate mean-reversion context. Impulses and transitions
are not automatic entry signals. Unresolved inputs or predictions cause
abstention. See `docs/layer2.md` for feature, model, label, and validation
contracts.


Layer 4 now includes deterministic proposal authorization, account-level risk
and daily-loss vetoes, quantity sizing bounded by risk/notional/leverage/margin,
tick-aligned protective prices, and content-addressed authorization records.
The 90-minute pre-close guard remains mandatory. Numerical account risk limits
are required deployment policy and intentionally have no guessed defaults.
