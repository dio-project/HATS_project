# Layer 4 — Deterministic Risk Authorization

## Authority and isolation

Layer 4 is the only component allowed to authorize a Layer 3 proposal for OMS
execution. It is deterministic and independent of model confidence. It may
veto any proposal, including one with positive expected net edge.

Layer 4 owns account-level risk limits, daily loss/trade limits, position and
pending-entry limits, margin/leverage constraints, position sizing, stop loss,
take profit, session cutoff, and authorization identity. Layer 3 never receives
these controls and never chooses quantity or protective-order prices.

The existing intraday-close guard remains mandatory: new entries are blocked
90 minutes before the broker session close; pending entry orders are cancelled;
open positions receive close intents; carried positions are escalated
immediately. The schedule adapter owns broker timezone, DST, holidays,
weekends, and maintenance breaks. Unknown schedule or unreconciled account
state fails closed.

## Required deployment policy

Risk thresholds are explicit required configuration, not hidden defaults.
The policy requires maximum daily trades, maximum daily loss fraction,
per-trade and aggregate open-risk fractions, single-order notional cap,
maximum account leverage, minimum post-trade free margin, maximum open
positions, maximum pending entries, spread/quote/account freshness limits,
maximum slippage, minimum net edge, stop-loss ATR multiple, and reward/risk.

The engine does not invent account-specific drawdown, trade-count, leverage,
or per-trade risk values. A deployment cannot authorize orders until an
operator supplies and versions those values.

## Deterministic sizing

Sizing uses the current proposal limit price, ATR-derived stop distance,
instrument contract size, quantity increment, minimum quantity, quote-to-
account-currency conversion rate, margin rate, equity, free margin, existing
open risk, and existing notional exposure.

The authorized quantity is rounded down to the broker quantity increment and
is bounded simultaneously by:

- Per-trade risk budget.
- Remaining aggregate open-risk budget.
- Single-order notional cap.
- Remaining account leverage capacity.
- Free-margin reserve.

If the rounded quantity is below the broker minimum, the proposal is vetoed.
No fallback sizing or market-order conversion is permitted.

Stop and target prices are tick-aligned and placed on the correct side of the
entry. BUY stops round down and targets round up; SELL stops round up and
targets round down. The reward/risk multiple cannot be below 1.0.

Every risk decision (veto or authorization) persists the complete immutable
account snapshot, market snapshot, policy, and intraday-close decision as
content-addressed evidence. The authorization additionally records the
evidence digest, exact market quote, conversion rate, position quantity, stop,
target, risk, notional, margin, slippage cap, and session expiry.

## Execution boundary

The risk engine returns either a veto with explicit reasons or a
Layer4Authorization. It does not call a broker. The OMS accepts quantity and
authorization identity only from this output and verifies the persisted
authorization, evidence digest, protective prices, policy version, account
snapshot, and expiry before creating execution state. Broker submission, acknowledgments,
fill reconciliation, protective-order placement, and emergency close execution
remain separate supervised adapters.

The account snapshot must include total open risk and notional across existing
positions and working entry orders. These aggregates must be reconciled from
the broker before authorization; unknown aggregates are not interpreted as
zero.
