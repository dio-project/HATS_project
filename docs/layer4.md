# Layer 4 — Deterministic Risk Authority

## Authority and isolation

Layer 4 is deterministic, model-free and has absolute veto authority. It
consumes a Layer 3 proposal but does not call, trust, or import predictive
model logic. It never sends broker commands.

Layer 3's suggested stop/target distances are not authoritative. Layer 4
recomputes absolute protective stop and take-profit prices from its own
mandatory policy. It also computes the only authorized quantity. A Layer 3
proposal contains no quantity and cannot authorize itself.

## Mandatory risk policy

`Layer4RiskPolicy` has no numeric defaults. `Layer4RiskPolicy.from_env()`
requires every deployment threshold:

- `HATS_L4_MAX_RISK_PER_TRADE_FRACTION`
- `HATS_L4_MAX_DAILY_DRAWDOWN_FRACTION`
- `HATS_L4_MAX_DAILY_TRADES`
- `HATS_L4_MAX_OPEN_POSITIONS`
- `HATS_L4_MAX_OPEN_ORDERS`
- `HATS_L4_MAX_LEVERAGE`
- `HATS_L4_MAX_NOTIONAL_ACCOUNT_CURRENCY`
- `HATS_L4_MAX_SPREAD_PRICE`
- `HATS_L4_MAX_QUOTE_AGE_SECONDS`
- `HATS_L4_MAX_ACCOUNT_STATE_AGE_SECONDS`
- `HATS_L4_MAX_SIGNAL_AGE_SECONDS`
- `HATS_L4_MAX_BLACKOUT_CONFIG_AGE_SECONDS`
- `HATS_L4_AUTHORIZATION_TTL_SECONDS`
- `HATS_L4_STOP_LOSS_ATR`
- `HATS_L4_TAKE_PROFIT_ATR`
- `HATS_L4_MINIMUM_REWARD_RISK_RATIO`
- `HATS_L4_MAX_ENTRY_DRIFT_ATR`
- `HATS_L4_MAX_LIMIT_OFFSET_ATR`

A versioned manual blackout configuration is also mandatory. Its update time
must be current and no older than the configured maximum age; a missing,
future-dated or stale configuration blocks new entries and requires operator
intervention. An explicit, current empty configuration means no
operator-declared blackout windows. Active windows block new entries and cancel
pending entry orders, but do not independently close existing positions.
There is no external news/calendar dependency.

Missing, malformed, non-finite or internally inconsistent thresholds prevent
policy construction. Stop/target geometry must meet the configured minimum
reward/risk ratio. No risk percentage, daily loss, leverage or trade-count
limit is invented in application code.

The no-overnight cutoff is shared with the existing
`IntradayClosePolicy` (90 minutes before the broker session close). It is not
duplicated as a second Layer 4 numeric setting.

## Inputs and fail-closed checks

Authorization requires:

- A current, reconciled broker account snapshot with the active session ID and
  schedule version, including aggregate worst-case risk from all open positions
  and pending entry orders.
- Current bid/ask quote data for the proposal's exact symbol and source.
- Broker/instrument metadata for tick size, quantity step, account-currency
  price value, notional value, margin requirement and round-trip costs.
- The exact broker `TradingSessionWindow`, including session ID, schedule
  version, open and close times.

Unknown, stale, disconnected, unreconciled, mismatched, or non-finite state
vetoes new entries. The engine also checks daily trade count, open positions,
open orders, daily drawdown, leverage, spread, quote age, signal age, price
drift, passive-limit validity, instrument tick size, currency conversion
metadata, session identity and pre-close cutoff.

All instrument valuation fields are denominated in the account currency.
Broker adapters must provide conversion-aware metadata; the engine does not
guess pip values or currency conversion rates.

## Position sizing and protective levels

The risk budget is the lesser of the configured per-trade equity budget and
the remaining daily drawdown allowance after subtracting both realized/current
equity drawdown and aggregate worst-case risk on existing positions and pending
entry orders. Per-unit risk includes Layer 4's
stop distance and round-trip execution costs. Quantity is rounded down to the
instrument step and capped independently by risk budget, notional limit,
remaining leverage, available margin and maximum instrument quantity. If the
result is below minimum quantity, the trade is vetoed.

Layer 4 computes stop-loss and take-profit prices using its own configured ATR
distances, rounds protective prices conservatively to tick size, and checks
their geometry. Minimum reward/risk is recalculated after tick rounding and
round-trip costs; trades that fail the net ratio are vetoed. The authorization
contains the final quantity, entry, stop, target, expected maximum loss,
notional, leverage, policy/proposal digests, full account/quote/instrument/
session snapshot digests and broker session identity.

## One-time authorization receipt

`Layer4RiskStore` persists immutable authorization receipts and verifies
their SHA-256 digest. A receipt can be consumed once for one OMS client order
ID. Retrying the same client order ID is idempotent; reusing the receipt for a
different order is rejected.

The blackout configuration is persisted with a monotonic version and digest.
The selected version and digest are embedded in every authorization receipt.

The intended OMS sequence is:

1. Reconcile account positions and pending orders.
2. Run the intraday position guard.
3. Obtain a Layer 4 authorization.
4. Persist and consume its one-time receipt for a client order ID.
5. Create the Layer 3 order lifecycle using the receipt ID, digest and
   authorized quantity.
6. Submit the broker command and reconcile the broker response.

The persisted lifecycle distinguishes locally queued submissions from broker-
accepted orders. An authoritative fill event can arrive before a REST submission
acknowledgement; that fill itself confirms acceptance. Later acknowledgements
cannot regress a partially or fully filled lifecycle. Delayed fills received
after cancel/expiry confirmation are accepted only when their broker execution
timestamp is no later than the terminal acknowledgement timestamp. Later
execution timestamps are rejected for reconciliation.

The OMS and broker adapter are not yet implemented. The stores do not submit
orders, cancel orders or close positions.

## Exit-order policy and no-overnight guard

The exit-order policy is explicit:

- Routine session-close exits use reduce-only marketable limit orders with
  IOC time-in-force and a configured maximum price collar. Partial fills are
  reconciled and the remaining position quantity is retried against a fresh
  quote.
- A hard daily-drawdown breach or emergency risk trigger immediately uses a
  reduce-only market IOC order; the loss limit has priority over slippage.
- At the configured emergency deadline before session close, any remaining
  position is closed with a reduce-only market IOC order.
- Broker support for market IOC exits is mandatory for live activation. If
  unsupported, the planner emits a manual-intervention requirement instead
  of pretending the position was closed.
- Protective stop and take-profit orders remain active until the position is
  confirmed flat. The OMS must cancel them only after broker reconciliation.

`Layer4ExitPolicy` requires
`HATS_L4_EXIT_MAXIMUM_SLIPPAGE_PRICE`,
`HATS_L4_EXIT_EMERGENCY_MARKET_EXIT_LEAD_SECONDS`, and
`HATS_L4_EXIT_EMERGENCY_MARKET_EXIT_ENABLED=true`. These are explicit
deployment settings; no slippage or emergency deadline is invented.

The existing `evaluate_intraday_close` remains the authoritative session
close guard. It uses broker-supplied UTC session windows, blocks entries at
the pre-close cutoff, cancels pending entry orders, and emits close intents
for every open position. It does not cancel protective stops, take-profit or
exit orders. Missing schedules fail closed; carried positions and positions
still open at session close escalate explicitly. Unreconciled account state
blocks entries and requires reconciliation rather than blindly closing an
unknown position set.

`evaluate_open_position_guard` combines that session guard with daily
drawdown enforcement and account snapshot freshness. It emits semantic
flatten/cancel intents only. Operational no-overnight enforcement still
requires the OMS close dispatcher, broker confirmations and reconciliation.

## OMS authorization handoff

`Layer4OrderAuthorizationService` is the trusted orchestration boundary
between the persisted Layer 3 proposal, Layer 4 risk engine, one-time risk
receipt store and Layer 3 order-lifecycle store.

- It loads proposals from the Layer 3 store; callers cannot substitute a
  different proposal payload at authorization time.
- It persists only successful Layer 4 authorizations. Receipt identity is
  deterministic for the same immutable proposal, account/quote/instrument/
  session snapshots, policy, blackout version and evaluation timestamp, so
  retrying the same authorization request returns the existing receipt.
- Each receipt hashes the exact proposal, account, market, instrument and
  broker-session inputs used for the decision, in addition to policy and
  blackout configuration digests.
- Before lifecycle creation it reloads and verifies the immutable proposal
  digest and receipt identity, then consumes the receipt and creates the
  lifecycle in one database transaction.
- If lifecycle creation fails, receipt consumption rolls back with it. A retry
  using the same client order ID can safely repeat the complete transaction;
  a different ID cannot consume the same receipt. Once a lifecycle exists,
  later reads/retries return that same lifecycle without creating another one.
- Layer 3 and Layer 4 stores must share the same `ConfigStore` database
  handle. The service creates an OMS lifecycle only; it does not submit a
  broker command.

Broker account snapshots, instrument conversion metadata, quotes, session
windows and market-order capabilities must be supplied by trusted broker
adapters. They must never be accepted as authoritative facts from browser/API
clients. The broker execution adapter and reconciliation loop remain separate
operational components.

## Operational status

The risk policy, deterministic authorization engine, one-time receipt store,
versioned manual blackout configuration, account/session validation,
reduce-only IOC exit planner, cost-aware net reward/risk checks,
snapshot-auditable deterministic authorization receipts, and the idempotent
OMS authorization handoff are implemented.
No production policy values are configured, no broker adapter is active, and
live trading is not enabled.
