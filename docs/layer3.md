# Layer 3 — Tactical Limit-Order Entry

## Responsibility and boundary

Layer 3 consumes one completed 1H Layer 1 assessment, its published Layer 2
phase decision, a fresh bid/ask quote, instrument tick size, and the broker
session close supplied by the market/session adapters. It produces a
versioned, immutable limit-order proposal or an explicit abstention.

Layer 3 does not choose order quantity, leverage, stop loss, take profit,
portfolio exposure, daily risk, or broker authorization. Those are Layer 4
responsibilities. A proposal is not an order and cannot be submitted directly
to a broker. The OMS reducer accepts an authorization_id and quantity only
after an external Layer 4 authorization has occurred.

There is no news/event subsystem in this layer.

## Entry feature context

The feature builder creates an 84-feature vector:

- 63 Layer 1 class probabilities across Macro, Intermediate, and Micro.
- 6 one-hot Layer 2 phase indicators.
- Layer 2 confidence, margin, normalized entropy, and model disagreement.
- 11 market/execution context features: spread in ticks, quote age, quote delay,
  midpoint displacement from the completed 1H close in ATR, candle body/range/
  wick measurements in ATR, close location, tick-size/ATR, and seconds to
  broker session close.

The feature vector is bound to the Layer 1 assessment, Layer 2 decision,
feature-set version, quote source/timestamp, and session close. Its canonical
SHA-256 identity is verified on construction. Prices are not fed to the model
as unnormalized absolute values.

The context requires a completed 1H candle, matching Layer 1/2 provenance,
a quote no earlier than Layer 2 availability, valid tick-aligned prices, and a
timezone-aware broker session close. New proposals are rejected when the
prediction arrives at or after the next 1H reference boundary or after session
close.

## Entry policy

The initial policy intentionally permits only two phase/entry combinations:

- TREND_PULLBACK: trade only in the published Intermediate Layer 1 direction.
- RANGE_ROTATION: either side may be proposed, subject to model confidence and
  expected net edge.

TREND_IMPULSE, BREAKOUT_TRANSITION, REVERSAL_TRANSITION, and UNRESOLVED do not
produce new proposals. Breakout retests and reversal continuations require
separate evidence and dedicated labels before being enabled. This reduces
chasing, transition noise, and low-quality fills.

The model predicts BUY/SELL/ABSTAIN probabilities, a non-negative passive
limit offset in ticks, expected net edge in ATR, estimated fill probability,
signal strength, and model-health diagnostics. Expected net edge must be
after the versioned transaction-cost model. The decision policy independently
checks probability/margin, edge, fill probability, signal strength, model
disagreement, quote freshness, spread, and offset.

Limit prices are deterministic:

- BUY: current bid minus the predicted tick offset.
- SELL: current ask plus the predicted tick offset.

The proposal is bound to the exact Layer 1 feature/model versions, Intermediate
direction, Layer 2 model artifact, quote source, and cost/calibration versions.
A changed Layer 1 feature set, upstream model artifact, or Intermediate trend
direction invalidates a working trend-pullback proposal.

The proposal expires no later than both its configured lifetime (at most one
hour) and the supplied broker session close. It contains no quantity or
protective-order parameters. Layer 4 remains responsible for its pre-close
entry cutoff, authorization, sizing, protective orders, and absolute veto.

## Signal decay and partial fills

The cancellation evaluator recommends cancellation of the unfilled remainder
when the proposal expires, the broker session closes or changes, the Layer 2
phase changes, signal strength decays, quote source changes, quote data becomes
stale, spread widens, price moves too far from the limit, or instrument tick
size changes.

The separate OMS package models authorization, submission, working, partial
fill, cancel pending, filled, cancelled, rejected, expired, and unknown states.
Fill events are idempotent by broker fill ID, weighted average fill price is
derived from the immutable fill ledger, overfills and worse-than-limit fills
are rejected, and a fill arriving during a cancel race is retained. Unknown
broker state cannot be treated as cancelled or resubmitted; reconciliation
must agree with the local fill ledger before state is resolved.

The proposal store persists proposals/abstentions linked to their exact
persisted Layer 1 assessment, Layer 2 decision, and Layer 3 feature vector.
The standalone OMS event store persists append-only execution snapshots with
monotonic sequence IDs.

## Not yet live

Approved-model inference can create proposals. Candidate models are rejected;
shadow models run for observation but are forcibly converted to non-executable
abstentions. An upstream Layer 2 abstention also prevents new Layer 3 inference
and causes existing working proposals to be cancelled.

The model contracts, inference adapter, proposal builder, cancellation
evaluator, and Layer 3 persistence are implemented. OMS execution state is
implemented in its own downstream package. The Layer 3 model is
not trained or approved; no broker adapter, live order submission, broker
reconciliation worker, or Layer 4 authorization implementation exists yet.
Those components must be completed and tested before any proposal can become
a live order.
