# Layer 3 — Tactical Limit-Order Entry

## Objective and authority boundary

Layer 3 converts an eligible, published Layer 2 phase into a tactical passive
limit-order proposal. It does not size positions, authorize risk, submit broker
commands, or define authoritative stop-loss/take-profit levels. Those operations
belong to the OMS and Layer 4. No Layer 3 module imports or implements Layer 4.

A proposal contains no quantity and carries only suggested stop/target
distances in ATR units. Layer 4 independently determines or validates the
actual protective levels and position size. The OMS may create a submitted
order lifecycle only when supplied an opaque Layer 4 authorization identifier
and SHA-256 receipt. Each authorization receipt is single-use and is
consumed atomically when the OMS creates the order lifecycle.

## Entry model and proposal construction

The model consumes the canonical `layer3_entry` projection from a completed
1H feature snapshot. It predicts:

- Passive limit offset in ATR units.
- Suggested stop and target distances in ATR units.
- Expected fill probability and expected net R after execution costs.
- Order time-to-live and signal half-life.

The service joins exact symbol, source and reference timestamps across the
feature snapshot, Layer 1 assessment and published Layer 2 phase. It requires
the Layer 1 Micro direction to agree with Layer 2. Missing, stale, mismatched,
or non-published inputs fail closed.

For a bullish phase, the entry is a buy limit below the current midpoint; for a
bearish phase, it is a sell limit above the midpoint. Buy prices are rounded
down and sell prices up to the instrument tick size, preserving passivity.
The proposal is rejected if its model output fails the explicit economic
policy: minimum fill probability, minimum expected net R, maximum offset,
maximum TTL, maximum signal half-life, and minimum reward/risk ratio.

Proposal expiry is the earlier of model TTL and the broker session close minus
a configured buffer. The broker session close must come from an instrument-
specific session calendar. There is no UTC-day fallback and no overnight
proposal lifetime.

Proposal identity is deterministic over the input/phase/model digests, quote
timestamp, model output, rounded price, evaluation time and expiry. Repeated
processing of the same immutable inputs therefore produces the same proposal
ID.

## Pending order lifecycle

The lifecycle aggregate supports:

- Submitted, partially filled, filled, cancel requested, cancelled, expired,
  and rejected states.
- Execution-ID deduplication.
- Weighted-average fill-price calculation.
- Strict prevention of overfilling the authorized quantity.
- Late partial fills while cancellation is pending, until broker cancellation
  confirmation arrives.

Cancellation evaluation is deterministic and checks, in order, expiry,
session-close buffer, signal age, signal half-life decay, newer phase
invalidation, quote freshness and price drift. A changed phase or direction
invalidates the outstanding order remainder.

The persistence layer stores proposals append-only and applies execution
events transactionally. Optimistic version checks prevent lost concurrent
updates; execution IDs are unique. The database does not send broker commands.

## OMS and Layer 4 integration

`Layer3Store.create_submitted_order` requires a proposal, authorized quantity,
and opaque risk-authorization ID/digest. The caller is expected to be the OMS
after Layer 4 approval. This module records the receipt but cannot validate or
replace Layer 4's independent veto.

The API exposes read-only proposal history/detail and order lifecycle state.
There is no public proposal-generation, authorization, submit, cancel, or
broker execution endpoint.

## Deliberately pending production work

- The Layer 3 model adapter is a protocol; no trained entry model is bundled.
- Training labels require a chronological replay that simulates limit-order
  queue/fill probability, partial fills, spread, commission, slippage and
  adverse selection. Candle-touch alone is not a valid fill assumption.
- Model thresholds and output distributions must be selected using
  walk-forward net expectancy, fill rate, drawdown and trade-count evidence.
- A concrete broker session calendar, OMS broker adapter, reconciliation
  worker, durable cancellation dispatcher and end-to-end Layer 4 authorization
  integration are not implemented.
- No live trading is activated by this layer.

These boundaries are intentional: Layer 3 can propose; only the independently
implemented Layer 4 can authorize; only the OMS can communicate with a broker.
