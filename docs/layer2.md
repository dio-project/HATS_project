# Layer 2 — Market Phase Identification

## Objective and boundary

Layer 2 classifies the tactical state of a completed 1H market candle. It
consumes the canonical `core-v1` feature projection and an exactly aligned
Layer 1 assessment. It does not construct orders, choose limit prices, size
positions, authorize trades, or apply risk limits.

The pipeline remains strictly hierarchical:

1. Layer 1 assesses environment and publishes its Micro direction only when
   that result is eligible.
2. Layer 2 classifies the tactical phase using the 1H feature snapshot and the
   same-symbol, same-source, same-reference-time Layer 1 assessment.
3. Layer 3 may consider an entry proposal only for a published, non-`NO_TRADE`
   phase and must still evaluate its own execution conditions.
4. Layer 4 independently authorizes or vetoes every order.

A missing, stale, misaligned, neutral, or degraded required Layer 1 Micro
dimension cannot support a directional Layer 2 phase. Trend phases require a
trending structure and at least moderate trend strength; range rotation
requires a ranging structure and non-high volatility; breakout requires a
transitional structure. Deteriorating/unstable environments and extreme
volatility veto every directional phase. Such predictions abstain.
Abstention is never permission to trade.

## Phase taxonomy

The model has five mutually exclusive classes:

| Class | Meaning |
| --- | --- |
| `trend_continuation` | Directional structure remains intact and the forward path supports continuation. |
| `trend_pullback` | A material retracement is present within a directional structure, followed by a cost-adjusted continuation outcome. |
| `range_rotation` | Price is near a range edge and the forward path reverts toward the range midpoint. |
| `breakout` | Price has crossed a prior structural boundary and follow-through is confirmed. |
| `no_trade` | No setup has sufficient evidence of a cost-adjusted forward edge. |

Direction is not duplicated into phase labels. All directional phases,
including range rotation, must align with the eligible Layer 1 Micro direction.
The labeler infers the expected side from the breakout boundary or range edge
and emits `no_trade` when that side conflicts with Layer 1 or the required
environmental filters are not satisfied. The model never has a separate
unconstrained direction head.

## Features and serving

The fixed feature vector is the existing `layer2_phase` projection in
`hats_api.features.LAYER_FEATURES`, versioned by `core-v1`:

- EMA 20 and EMA 50
- RSI 14
- 20-bar range position
- candle body, upper wick, lower wick and close-location ratios
- one-bar return
- ATR percentage

The serving contract requires at least 50 closed 1H bars, the exact feature
schema/version, valid input/output digests, and an operator-supplied maximum
snapshot age. Model adapters must return calibrated probabilities for all
five classes. Invalid output, model identity mismatch, or unavailable Layer 1
context fails closed.

Publication requires out-of-sample-selected minimum confidence, minimum
top-two margin, and maximum normalized entropy. These thresholds have no
unvalidated defaults. `NO_TRADE` is published whenever it is the most likely
class; uncertain predictions abstain. The initial estimator decision is one CatBoost multiclass model. It is a
strong fit for the small, nonlinear tabular feature set and avoids the added
complexity and correlated errors of an ensemble. No neural network or second
estimator is added unless walk-forward evidence shows a material net-utility
improvement. CatBoost is an optional training dependency (`pip install -e ".[ml]"`); the API runtime remains free of that dependency.

## Forward labels and cost treatment

`label_market_phase` uses a point-in-time context and a fixed forward horizon
of four completed 1H bars. The initial research configuration uses:

- minimum net edge target: 0.75 ATR after costs
- maximum adverse excursion: 0.75 ATR
- pullback depth: 0.35 ATR
- breakout buffer: 0.10 ATR
- range edge: outer 20% of the prior range

Spread, commission and slippage are supplied in absolute price units and are
included in the target barrier. A target hit must precede the adverse barrier.
If both barriers are touched in one OHLC bar, the label is conservatively
`no_trade`; intrabar ordering is unknowable from OHLC data. If neither barrier
is reached within the horizon, the label is `no_trade`.

The entire label horizon must contain four contiguous 1H bars inside the same
broker session as the reference candle. Label provenance includes symbol,
source and broker session; dataset assembly rejects cross-symbol or cross-feed
joins. Incomplete, missing-bar, misaligned, or cross-session horizons are
excluded rather than converted into `no_trade`. This prevents overnight and
weekend gaps from contaminating intraday targets. The broker session identifier must come from
the canonical broker/instrument schedule, not from a guessed UTC date.

These initial label parameters are research starting points, not claims of
profitability or live strategy thresholds. They must be evaluated and tuned
only on purged chronological validation data, with realistic source-specific
transaction costs and fill assumptions. The final objective is net expectancy
after costs subject to drawdown and minimum sample-size constraints—not raw
classification accuracy or trade count.

## Dataset construction and validation

`PhaseLabelingService` assembles labels directly from source-scoped persisted
1H candles, a validated Layer 2 feature snapshot, and the exactly aligned
Layer 1 Micro assessment. It requires 20 contiguous prior bars, a 4-bar
forward horizon, and an injected broker session resolver. The session resolver
is deliberately an interface: session boundaries must come from the actual
broker/instrument calendar and are never guessed from UTC dates.
`build_phase_training_example` joins only an exact symbol/source/reference
timestamp and excludes labels whose forward horizon is incomplete. The
chronological splitter groups all instruments at each timestamp and purges
training/validation rows whose label horizons overlap the next partition.
This avoids random-shuffle leakage and cross-symbol timestamp leakage.

Training examples retain Decimal feature values and canonical feature names.
The CatBoost trainer converts to finite estimator floats only at the training
boundary. It uses a chronological early-stopping slice, a later disjoint
calibration slice, and an untouched test partition. One scalar temperature is
fitted by minimizing calibration negative log-likelihood. The saved model and
metadata are immutable and marked `candidate`; the serving adapter refuses
to load candidate artifacts and accepts only checksum-verified artifacts
explicitly marked `approved` and whose SHA-256 digest is explicitly
allowlisted through `HATS_LAYER2_APPROVED_ARTIFACT_SHA256` in the deployment
environment. Hyperparameter selection, calibration, and decision-threshold selection must
use walk-forward folds; the final test partition remains untouched until
model selection is complete. Test accuracy, macro-F1 and log loss are diagnostics,
not the optimization objective. Live phase thresholds still require a
separate Layer 3 execution replay with actual limit-order fill assumptions,
spread, commission, slippage and drawdown constraints.

## Persistence and operations

The source-scoped market-data API also provides bounded half-open candle
range retrieval, used by the label builder to avoid cross-feed and truncated
history errors.

The read-only API exposes `GET /api/layer2/phase/latest` and
`GET /api/layer2/phase/history`, both scoped by symbol and source. No
prediction endpoint is activated until an approved model artifact and
chronologically validated decision policy are available.

`Layer2PhaseStore` is append-only and idempotent by symbol, source, 1H
reference timestamp, model identity/version and artifact digest. Reusing that
identity with different content is a conflict; published assessments are
never overwritten. History is source-scoped and returned in chronological
order.

No trained artifact is bundled or promoted by this implementation. Until a
trained, calibrated, independently validated artifact and cost-aware
decision policy are approved, Layer 2 must not publish operational phases. The interfaces, labels, dataset
builder, CatBoost trainer, inference boundary and persistence are implemented.
A production training run, model registry/approval, shadow deployment and live
monitoring remain model-lifecycle tasks.
