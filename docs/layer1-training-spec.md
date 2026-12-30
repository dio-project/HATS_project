# Layer 1 — Training targets, feature schema, and evaluation protocol

## Status and decision record

This is the canonical research contract for Layer 1. The production estimator
family is CatBoost + LightGBM + Ridge. XGBoost is excluded from the candidate
set. All thresholds below are fitted from the training partition of each
chronological fold; the quantile probabilities are fixed protocol parameters,
not market-pip thresholds.

The Layer 1 output contract remains six independent dimensions on each of
Macro, Intermediate, and Micro (18 classification tasks). Direction has three
classes; trend strength has four; volatility condition has four; volatility
dynamics has three; market structure has three; environmental stability has
four. These dimensions and cross-timeframe alignment are not collapsed into
a single regime label.

## 1. Analytical timeframes and one-row cadence

Each supervised observation is keyed by one completed 1H decision timestamp
and one symbol. Its feature vector contains the latest fully completed,
point-in-time-aligned projections:

| Layer 1 timeframe | Source candle | Forward target horizon |
|---|---:|---:|
| Macro | 1D | Next 24 observed 1H bars |
| Intermediate | 4H | Next 8 observed 1H bars |
| Micro | 1H | Next 3 observed 1H bars |

These source mappings are now the canonical research mapping. They are not
inferred from the 1H execution timeframe. All three candle families use the
New York 17:00 FX close as their session anchor: 1D bars close at 17:00
America/New_York, 4H bars are four elapsed hours anchored from that close,
and 1H bars are hourly intervals (equivalent to UTC-hour boundaries). The
IANA America/New_York timezone supplies DST transitions; weekends are omitted
rather than filled. The latest completed 1D and 4H observations may be reused
across several hourly samples, but must pass explicit age/freshness checks. A
still-forming higher-timeframe candle is never eligible.

One training row contains three 39-feature projections (Macro, Intermediate,
Micro) plus 13 tick-derived features attached only to Micro/1H: 130 numeric
features total. The same 130-column vector is supplied to each of the 18
classification tasks so each target can learn useful cross-timeframe context.
The instrument symbol is retained as categorical metadata/model input:
CatBoost receives a categorical feature; LightGBM uses a consistent categorical
or one-hot representation; Ridge uses fold-fitted one-hot encoding. The symbol
mapping is fitted only on the training fold.

## 2. Target/label definitions

Labels are calculated only from bars strictly after the feature reference
timestamp. The target horizon is counted in observed completed 1H bars; FX
weekend/holiday closures do not create synthetic bars. The label availability
timestamp is the actual time the final required future observation became
available, not merely the nominal close time.

For each horizon, calculate these forward metrics:

- Forward directional return: sum of forward log returns divided by
  (past per-bar realised volatility multiplied by square root of horizon).
- Forward path efficiency: absolute sum of forward log returns divided by the
  sum of their absolute values, with zero when the path is flat.
- Trend score: absolute normalized directional return multiplied by
  path efficiency.
- Forward volatility ratio: forward realised volatility divided by the
  strictly prior per-bar volatility baseline.
- Volatility dynamics: logarithm of second-half forward realised volatility
  divided by first-half forward realised volatility. A zero-to-positive or
  positive-to-zero transition is represented explicitly rather than silently
  imputed.
- Spread shock: maximum future hourly median spread divided by the strictly
  prior spread baseline.
- Instability score: maximum of forward volatility ratio, maximum absolute
  single-bar return divided by prior per-bar volatility, and spread shock.
- Deterioration score: maximum of second-half/first-half volatility and
  second-half/first-half spread ratios, with zero-denominator cases handled
  using the prior baseline.

The labels are:

| Dimension | Classes | Fold-fitted assignment |
|---|---|---|
| Direction | bullish, bearish, neutral | normalized return above q35(abs(return)) is bullish; below its negative is bearish; otherwise neutral |
| Trend strength | strong, moderate, weak, absent | Score cut points q40 and q80. Below/equal q40 is weak when direction is active and absent when direction is neutral; q40–q80 moderate; above q80 strong |
| Volatility condition | low, normal, high, extreme | Forward volatility ratio cut points q20, q75, q95 |
| Volatility dynamics | expanding, stable, contracting | Stable inside q60(abs(log second-half/first-half volatility change)); otherwise sign determines expanding/contracting |
| Market structure | ranging, transitional, trending | Path-efficiency cut points q30 and q70 |
| Environmental stability | stable, deteriorating, unstable, transitioning | Unstable above q98 of instability score; transitioning when first/second-half normalized directional returns have opposite signs and each exceeds the fold-fitted direction deadband; deteriorating above max(1, q75) of deterioration score; stable otherwise |

Quantile notation refers to the empirical quantile computed from the training
partition only. Quantiles are fitted separately for each horizon. The resulting
calibration object is versioned and persisted with the fold/model artifacts.
The same thresholds are applied to that fold's validation observations. They
must not be refitted on validation or final holdout data.

The target horizon does not represent a trade holding period. It is a
supervised horizon for market-environment recognition. HATS remains an
intraday 1H execution system and Layer 4 independently enforces flatness before
the next broker trading day.

The 18 label columns are the Cartesian product of three analytical timeframes
and six dimensions. Label schema version: l1-targets-1.0.0.

## 3. Feature schema

Feature schema version: l1-tick-enriched-1h-v1.

The 130 columns are:

- macro.<feature_id>: all 39 existing Layer 1 candidate features calculated
  from the 1D projection;
- intermediate.<feature_id>: the same 39 feature definitions on the 4H
  projection;
- micro.<feature_id>: the same 39 feature definitions on the 1H projection;
- micro.<tick_feature_id>: the 13 tick-derived features below.

The existing 39 feature IDs are defined in feature_catalog.py; their
readiness remains CANDIDATE until ablation and out-of-sample testing approve
them. The tick feature IDs are defined in tick_features.py:

1. Time-weighted mean spread.
2. Time-weighted median spread.
3. Time-weighted 95th-percentile spread.
4. Maximum observed spread.
5. Maximum spread / strictly prior spread baseline.
6. Quote updates per second (not traded volume).
7. Quote-direction imbalance from consecutive midpoint changes.
8. Fraction of unchanged midpoint quote updates.
9. Minute of first hourly high.
10. Minute of first hourly low.
11. Ordering of high and low (high first, low first, or same event).
12. Intrahour midpoint path efficiency.
13. Intrahour realised variation.

The time-weighted spread statistics weight each quote by the duration for
which it remained the latest valid quote. The mean uses observed quote-covered
duration; the independent feed-health gate verifies whether coverage is
sufficient. Quote update intensity is not centralised FX trade volume and is
not interpreted as aggressor flow.

High/low occurrence order uses source event ordering, including sequence IDs
when timestamps tie. M1 OHLC cannot establish intraminute extreme ordering.
Wick rejection-speed is not included in v1 because it needs a separately
validated event trigger/retracement definition; it can be added under a new
schema version after ablation.

No feature is silently imputed. A training row must have the exact 130
required finite numeric features. Missing feature inputs result in row
exclusion with a recorded reason, not zero substitution. The training/serving
schema digest binds feature names and order.

## 4. Source ingestion and aggregation

The canonical provider-neutral input is the existing QuoteTickEvent
contract: symbol, event timestamp, bid, ask, source, and optional provider
sequence. Provider adapters implement QuoteProviderAdapter and wrap each
canonical event with receive timestamp, stream epoch, and replay event ID.

HourlyQuoteAggregator:
- accepts one symbol/source/stream epoch at a time;
- requires chronological event time and non-decreasing receive time;
- requires increasing provider sequence IDs for same-timestamp updates;
- deduplicates identical replay event IDs and rejects conflicting replays;
- uses half-open hourly intervals with an explicit UTC alignment offset;
- has bounded per-hour event capacity;
- computes midpoint OHLC, duration-weighted spread summaries, quote activity,
  quote direction, intrahour extremes/order, path efficiency and variation;
- refuses finalization below its configured external feed-coverage threshold;
- emits a source-event digest for reproducibility.

The current default capacity and coverage threshold are operational defaults
for development, not universal market-quality thresholds. A provider-specific
heartbeat/sequence coverage monitor and the broker/provider session calendar
must supply the coverage ratio and bar alignment. The aggregator does not
infer that missing quote events mean a quiet market. It must be replayed with
the same provider event semantics in both historical dataset construction and
live inference.

MarketDataService already persists canonical bid/ask quote events and their
ingestion timestamps. The new provider adapter is an interface, not a selected
vendor integration. No concrete live provider is selected or implemented.

## 5. Training dataset and model task layout

There are 18 independent multiclass target tasks. For each target, train
CatBoost, LightGBM, and Ridge independently, resulting in up to 54 candidate
estimators per model bundle. Ridge outputs must be calibrated; raw Ridge
decision scores are never treated as probabilities.

All 18 tasks receive the same 130 numeric features plus the categorical
instrument identity. Each target gets its own model/calibration artifact bound
to its dimension, timeframe, target horizon, feature schema, and label
calibration version. The probability ensemble is constructed independently
for each target. A three-model ensemble is promoted only when it improves
out-of-sample performance and calibration over the best individual estimator.
A two-model fallback is allowed only under the existing explicitly configured
pair-specific ensemble policy; weights are not silently redistributed.

Feature and label joins use exact (symbol, reference_time_utc) keys. Duplicate
keys, schema mismatches, incomplete feature sets, non-finite values, or labels
available before their forward window ends are rejected. CSV is the portable
Kaggle interchange format; raw tick archives remain immutable source data.

## 6. Walk-forward evaluation

Default research split policy (all counts are observed 1H bars, not wall-clock
hours):

- Initial expanding training window: 2,160 bars (90 x 24).
- Validation window: 168 bars (7 x 24).
- Step: 168 bars.
- Purge: 24 bars (maximum target horizon).
- Embargo: 24 additional bars.
- Final untouched holdout: 720 bars (30 x 24).

All currency pairs sharing a reference timestamp remain in the same fold.
Training rows are retained only if their forward label availability is
strictly before the purge/embargo cutoff. The final holdout is not used for
feature selection, threshold fitting, calibration, hyperparameter selection,
ensemble weighting, or model selection.

Within each fold, fit preprocessing, category encoding, feature selection,
target thresholds, probability calibration, and ensemble weights using only
the training partition. Evaluate on the immediately following validation
window. Preserve an untouched final holdout for the final model comparison.

Report, per dimension/timeframe and per currency pair:
- balanced accuracy and macro F1;
- class-wise precision and recall;
- multiclass log loss and Brier score;
- probability calibration error and reliability curves;
- confusion matrices and class support;
- performance by session and market regime;
- missing-feature coverage and abstention rates;
- temporal degradation and pair-to-pair variance.

Accuracy alone is not a promotion criterion. Model and feature selection use
robustness, calibrated class probabilities, and downstream usefulness in
Layer 2/Layer 3 replay. No live trading is enabled by research metrics.

## 7. Current implementation versus remaining integration

Implemented on this branch:
- forward-only target metric calculation, fold-fitted threshold assignment, and fold-local 18-target label assembly;
- bounded canonical quote-envelope to completed-hour aggregation, plus historical replay through the same aggregator;
- DST-aware New York-close session calendar for 1H/4H/1D intervals;
- derivation of 4H and 1D OHLC/spread feature inputs from the same completed 1H aggregates, avoiding repeated raw-tick scans;
- MT5 tab-delimited CSV import with bid/ask state reconstruction from FLAGS 2/4/6 and explicit source-timezone offset;
- session-calendar-aware historical quote coverage and gap reporting;
- 13 deterministic tick-derived feature calculations;
- explicit 130-column, 18-label schema;
- point-in-time multi-timeframe feature-vector assembly;
- strict feature/label join and CSV export;
- timestamp-grouped purged walk-forward fold/holdout planning;
- multiclass class-wise, log-loss, Brier, and reliability/ECE metrics;
- provider adapter protocol.

Still required before training readiness:
1. A broader historical CSV/Parquet reader and normalizer for selected
   provider formats. The FTMO MT5 tab-separated export importer is implemented.
2. A historical/live orchestrator that replays imported quote records through
   replay_completed_hour, persists/replays hourly aggregates, invokes
   Layer1HourlyAggregateBatchFactory for all three aligned projections, and
   emits the exact feature snapshots used by live inference.
3. Provider heartbeat/session coverage calculation and durable streaming
   worker integration for live events.
4. Persistence of fold-local calibration and dataset lineage, plus a complete
   orchestration joining fold labels, feature snapshots, and walk-forward plans.
5. Model training, fold-internal preprocessing, probability calibration,
   ensemble comparison, metrics, and final holdout evaluation.
6. Historical data coverage and integrity report for EURUSD, GBPUSD, USDJPY.

The feature/label primitives are implemented, but the complete end-to-end
historical dataset builder and live provider worker are not yet implemented.
Do not declare Layer 1 training-ready until all remaining steps are tested on
real historical data and training/serving parity is verified.


## FTMO MT5 export handling

The previously inspected FTMO MT5 export format is tab-delimited with columns
<DATE>, <TIME>, <BID>, <ASK>, <LAST>, <VOLUME>, and <FLAGS>. The flags observed
in those files are 2 (bid update), 4 (ask update), and 6 (both sides updated).
The importer reconstructs the current bid/ask state across side-specific rows,
waits until both sides are known, preserves same-millisecond rows using their
file sequence, and rejects unsupported flags, crossed quotes, out-of-order
timestamps, and a side value that changes without the corresponding flag.
LAST and VOLUME are deliberately not interpreted as executed FX trades.

The source timezone offset is mandatory per file. The known FTMO sample dated
26–27 November 2026 uses MetaTrader platform time GMT+2; this is encoded as a
specific import constant for that sample date only. FTMO platform time changes
between GMT+2 and GMT+3 around daylight-saving transitions, so the importer
does not apply that offset globally. Each future file must carry its verified
offset or an explicit source-specific timezone resolver.

For historical imports with no original receive timestamp, the canonical
envelope uses event time as the availability assumption. Persisted database
ingestion time is not used as historical quote availability by default because
it may represent the later backfill time and would create look-ahead leakage.
Actual live events retain their true receive timestamp.

The historical coverage validator requires an explicit provider/session
calendar to supply expected trading-hour intervals. It does not treat
weekends, holidays, or scheduled market closures as missing data, and it does
not infer a feed outage solely from low quote activity. Per-hour quote counts,
coverage fraction, unexpected events, and maximum event gaps are reported
under an explicit source policy.

The actual historical CSV bytes are not currently present in the accessible
conversation Library, so no new file-level coverage report or training dataset
has yet been generated. The earlier inspection of the three one-day FTMO
exports recorded 80,897 EURUSD rows, 92,636 GBPUSD rows, and 55,397 USDJPY
rows, with no invalid or out-of-order timestamps and a small number of
same-timestamp groups. Those source files must be made available again for
the new importer and coverage validator to produce a reproducible report.


## FX session alignment and multi-timeframe aggregation

The canonical source-bar alignment is the New York 17:00 close. This matches
the standard FX trading day and is DST-aware through America/New_York. The
1H intervals are hourly UTC intervals; 4H intervals are anchored at the
17:00 New York close; 1D intervals run from one 17:00 New York close to the
next active session close. The weekly session opens Sunday 17:00 New York and
closes Friday 17:00 New York. The calendar omits the weekend. Provider-specific
holidays or early closes must be supplied through an explicit session calendar;
they are never inferred from absent ticks.

Raw quote ticks are aggregated once into completed 1H observations. The 4H
and 1D OHLC/spread projections are then derived from those same hourly
aggregates: open from the first hour, high/low across hourly extrema, close
from the final hour, and the median of hourly median spreads. This preserves
the price OHLC exactly while avoiding repeated scans of millions of raw ticks.
Tick-derived path/spread/quote features remain attached to the Micro/1H row.
The shared Layer1HourlyAggregateBatchFactory implements this projection path.


## 8. Estimator and probability protocol

The estimator implementations are CatBoostClassifier (multiclass), LightGBM
LGBMClassifier (multiclass), and scikit-learn RidgeClassifier. XGBoost is not
installed or evaluated. RidgeClassifier decision scores are not probabilities.
All three estimators are trained independently for each of the 18 targets.

Instrument identity is categorical: CatBoost receives the symbol column as a
categorical feature; LightGBM uses a fold-fitted categorical encoding; Ridge
uses fold-fitted one-hot encoding. Encoders and any numeric preprocessing are
fitted only on the training partition.

Probability calibration is fitted from chronological out-of-fold predictions
generated entirely inside the training partition. Use multiclass temperature
scaling as the common calibration method; validation predictions must never
fit the calibrator. Ensemble comparison starts with equal weights. More complex
weights are not introduced unless a separate, regularized out-of-fold
experiment proves stable improvement. If a component is unavailable, the
existing explicit ensemble policy determines whether a configured two-model
fallback is permitted; weights are never silently redistributed.

We do not download a pretrained Forex regime model. The target definitions,
feature schema, quote source, and HATS decision contract are specific to this
system, so the estimators are trained from scratch. The optional ml dependency
group contains CatBoost, LightGBM, scikit-learn, Pandas, and PyArrow. Parquet is
the preferred intermediate dataset format; CSV is retained for portable
Kaggle interchange. These packages remain optional and are not required by the
ordinary API runtime.


## Tick feature v1 scope and deferred candidates

The fixed tick feature family contains exactly 13 columns: time-weighted mean,
median and P95 spread; maximum spread; maximum-spread shock versus the prior
24 completed hourly spread medians; quote update rate; quote-direction
imbalance; unchanged-midpoint fraction; first high/low minute; high/low
ordering; intrahour path efficiency; and realised variation. These are the
only tick-derived columns in schema v1.

Wick-rejection speed and time-above-spread-threshold are deliberately deferred.
Their definitions depend on calibrated retracement and spread thresholds, and
they may duplicate existing path/spread features. They must demonstrate
incremental out-of-sample value in a separately versioned ablation before
being added. The v1 schema therefore remains 39 features per analytical
timeframe plus 13 tick features (130 total).
