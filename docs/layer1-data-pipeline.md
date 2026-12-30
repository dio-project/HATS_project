# Layer 1 — Tick-enriched 1H training and serving data contract

## Status

This document records the approved target architecture and distinguishes implemented research primitives from outstanding end-to-end integration. The repository now contains canonical quote envelopes, a bounded hourly quote aggregator, 13 tick-derived feature calculations, a 130-column multi-timeframe feature schema, forward-target label primitives, strict dataset joins/CSV export, and purged walk-forward split planning. The concrete provider adapter, historical raw-data orchestration, live worker wiring, fold-aware calibration orchestration, and model training/evaluation remain outstanding. The existing QuoteBackedLayer1BatchFactory still generates only the 39-feature candidate batches; the new enriched vector builder composes those batches with tick aggregates.

## Decisions

- Layer 1 model observation cadence remains one completed 1H observation per
  symbol and reference time. No model consumes raw tick rows as independent
  training examples.
- Historical ticks are retained as source data and deterministically reduced
  into 1H feature observations. M1 data is an alternate feature source only
  when its required fields and semantics are available.
- Model inputs use valid bid/ask midpoint prices. Bid and ask are also retained
  separately for spread and market-quality features.
- Training and live inference MUST use the same versioned aggregation and
  feature-engineering implementation, feature names, units, ordering,
  nullability, time alignment, and availability rules.
- The production model family remains CatBoost + LightGBM + Ridge. XGBoost is
  removed from the candidate set. The three estimators are trained
  independently; their ensemble is retained only if purged chronological
  out-of-sample evaluation demonstrates material improvement over the best
  individual estimator.
- Model inputs are tabular. Raw tick sequences are not fed directly into these
  estimators.
- A completed-hour prediction uses only data available by that hour's close.
  No forming-hour values or future observations may enter the feature vector.
- Layer 1's existing classification dimensions, three analytical timeframes,
  four stability states, directional states, separate trend-strength output,
  and separate cross-timeframe alignment remain unchanged.

## Live data path

1. A provider adapter receives streaming bid/ask quote events (or M1 bid/ask
   bars when that is the selected source).
2. The adapter validates provider timestamps, symbol mapping, sequence/revision
   semantics, quote validity, and source identity, then emits canonical
   timestamped quote events.
3. A stateful, bounded aggregator maintains the current hourly bucket per
   symbol and source. It derives midpoint OHLC, bid/ask spread observations,
   quote-update counts, and the ordered intrahour price path needed by the
   approved feature definitions.
4. At the authoritative 1H boundary, the aggregator finalizes the bucket.
   It does not finalize a bucket with an unresolved data gap, invalid quotes,
   clock ambiguity, or incomplete source coverage.
5. The feature worker computes the versioned Layer 1 feature vector using the
   same pure feature package used by offline dataset generation.
6. A schema/quality gate validates feature-set version, schema version,
   required fields, nullability, provenance, freshness, source consistency,
   and input-availability time.
7. The model adapter loads the approved, checksum-verified artifact and runs
   inference on the validated completed-hour vector.
8. The Layer 1 assessment is persisted with model, feature, data-source, and
   input-window provenance. Layer 2 may consume only an eligible, aligned
   assessment. Layer 4 remains independent and retains absolute veto authority.

Market-data ingestion must not wait for feature computation or model inference.
Use a durable outbox/queue and idempotent workers. Persist raw source events or
a replayable immutable archive so feature snapshots can be rebuilt after
feature-definition changes or provider corrections.

## Canonical hourly observation

Each training/serving observation is keyed by at least:

- symbol / instrument identity;
- provider source and source-feed identity;
- 1H open and close timestamps in UTC;
- broker/instrument session identity where available;
- feature-set version and schema version;
- source-data digest and feature-output digest.

The observation contains:
- midpoint 1H OHLC;
- bid/ask spread distribution summaries;
- causal intrahour path summaries;
- approved 1H and higher-timeframe market-structure features;
- symbol identity and only those session/context fields approved by the
  training contract.

The 1H candle and all derived fields must be computed from the same source
scope. Do not silently join candles from one provider with ticks from another.

## Approved tick-derived feature candidates

These are candidate feature definitions, not yet approved training columns.
They must pass feature stability, redundancy, missingness, and out-of-sample
ablation tests before inclusion.

### Spread and quote quality

- spread median, mean, maximum, and high percentile within the hour;
- spread shock relative to a strictly prior rolling baseline conditioned on
  symbol and time-of-week/session where sufficient history exists;
- fraction of valid observation time above a calibrated spread threshold;
- quote update intensity, measured as a count/rate and not misrepresented as
  traded volume;
- quote-direction imbalance from consecutive valid midpoint changes:
  (positive changes - negative changes) / (positive + negative changes),
  with unchanged updates reported separately.

Raw tick counts are not time-weighted spread observations. Use elapsed-time
weighting or explicitly defined sampling when computing time-in-market spread
statistics. FX broker tick volume is quote-update activity, not consolidated
exchange-traded volume or verified aggressor flow.

### Intrahour path and structure

- minute-of-hour of first occurrence of the hourly high and low;
- ordering of the two extrema when the source resolution can establish it;
- elapsed time between extrema;
- path efficiency and realised variation from the ordered midpoint path;
- high/low rejection magnitude and duration under a precisely specified,
  volatility-normalised retracement rule;
- close location and path asymmetry.

M1 OHLC cannot establish the ordering of high and low when both occur inside
the same M1 candle. Exact tick ordering is available only from valid ordered
ticks. Tied extrema require deterministic first-occurrence semantics.

A rejection-speed feature must define its trigger, retracement threshold,
reference price, event timestamp, and timeout. It must not use future data
beyond the completed hour.

## M1 fallback policy

M1 is not silently interchangeable with ticks. It can produce a separate
feature-source profile only when its available fields support the required
feature definitions. Tick-only features must be explicitly unavailable rather
than fabricated from M1 OHLC or ordinary OHLCV bars.

Do not train one model with mixed, undocumented feature semantics. The
preferred production contract is tick-enriched. If live provider coverage is
M1-only, either:
- deploy a separately trained and validated M1 feature-profile artifact; or
- mark the Layer 1 input degraded/unavailable and abstain.

Never fill unavailable tick-derived features with zero unless zero is their
genuine, semantically valid value and the contract explicitly permits it.

## Training/serving parity and versioning

The offline training dataset builder and live feature worker must call the same
pure aggregation/feature functions. Provider adapters translate provider
messages into canonical events; they do not implement model features.

Every artifact records:
- estimator family and version;
- feature-set and schema versions;
- ordered feature names, types, units, and nullability;
- aggregation algorithm version and source profile;
- label/target definition version;
- training-data time range and source lineage;
- validation folds, metrics, calibration parameters, and artifact digest.

Any change to feature definitions, units, aggregation, timestamp anchoring,
null handling, or source profile creates a new feature-set/schema version and
requires retraining or explicit compatibility validation. Never reinterpret
old snapshots in place.

The live adapter rejects incompatible schema, missing required features,
non-finite values, stale/future timestamps, insufficient coverage, mismatched
source provenance, or an unapproved artifact. It must not silently reorder,
rename, impute, or drop model features.

## Data-quality and operational safeguards

- Do not synthesize missing ticks, interpolate prices, or fabricate M1 bars.
- Detect out-of-order, duplicate, corrected, crossed, stale, and invalid quotes.
- Apply deterministic duplicate/revision handling and preserve raw provenance.
- Track feed gaps against provider-specific trading-session calendars, not a
  naive 24/7 clock.
- Use bounded in-memory aggregation state, durable checkpoints, idempotent
  finalization, and replay after worker restart.
- Do not publish an eligible Layer 1 assessment when source coverage or
  feature availability is below the approved contract.
- A provider outage or incompatible feed profile results in explicit degraded
  or unavailable status, never a synthetic normal market state.

## Evaluation requirements

Compare CatBoost, LightGBM, Ridge, and the approved ensemble using the same
point-in-time dataset and feature contract. XGBoost is not a candidate.
Evaluate tick-enriched features against a 1H-only baseline and an M1-enriched
profile through ablation, not assumption.

Use purged chronological walk-forward evaluation, grouped by reference time
across currency pairs, with a final untouched test period. Fit scaling,
imputation (only where explicitly allowed), calibration, feature selection,
and ensemble weights inside training folds only. Report per-class metrics,
probability calibration, performance by pair/session/regime, feature coverage,
and temporal degradation. Select features and models on net downstream utility
and robustness, not accuracy alone.

## Implementation gap

Before Layer 1 can be considered training-ready, implement and test:
1. canonical tick/quote event contract and provider adapter protocol;
2. deterministic tick/M1-to-1H aggregator with session-aware boundaries;
3. versioned tick-enriched feature schema and pure shared feature package;
4. offline historical dataset builder using the exact shared functions;
5. live streaming aggregation and completed-hour worker;
6. coverage, provenance, parity, and fail-closed inference validation;
7. target/label definitions and purged walk-forward evaluation pipeline.

A real provider and historical source must be selected and checked for coverage,
timestamp quality, bid/ask availability, and continuity before the data
contract can be declared operational.


## Analytical timeframe alignment

“One row per 1H candle” means one supervised training/inference example per
completed 1H decision timestamp; it does not collapse Layer 1's established
Macro, Intermediate, and Micro analytical timeframes into a single timeframe.
Each row contains separately identified, causally aligned feature projections
for all configured analytical timeframes. At an hourly decision boundary,
each projection may use only the latest fully completed source interval that
was available by that boundary. The timeframe mapping is explicit, versioned,
and identical between historical dataset generation and live serving. Do not
infer timeframe mappings from the execution timeframe or use a still-forming
higher-timeframe candle. The model contract must bind the mapping and each
projection's reference/availability timestamps.


## Implementation status update

The detailed target and schema contract is now in
[Layer 1 training specification](layer1-training-spec.md). The selected
analytical source mapping is Macro=1D, Intermediate=4H, Micro=1H. A supervised
row is one completed 1H decision timestamp with all three completed,
point-in-time-aligned projections. Tick-derived features are attached only to
the Micro/1H projection.

The repository implements the pure aggregation, tick-feature, multi-timeframe
vector, label-metric/calibration, dataset-join/export, and walk-forward
primitives. The historical CSV/Parquet reader and orchestrator must replay
historical events through the same HourlyQuoteAggregator and
build_training_feature_vector functions used by live inference. The provider
adapter is currently a protocol only; no vendor has been selected. The
external feed monitor must calculate provider/session-aware coverage and pass
that evidence to hourly finalization. A 0.98 coverage threshold and event
capacity are development defaults, not universal production acceptance
criteria.

Do not treat the 130-feature schema as fully training-ready until the actual
historical files have been inspected, missingness and feed continuity measured,
the fold-aware label pipeline implemented, and train/serve parity tested.


The current implementation also includes an MT5 tab-delimited importer that
reconstructs full bid/ask quotes from side-specific FLAGS 2/4/6 updates,
preserves same-millisecond sequence, and requires an explicit per-file source
timezone offset. Historical backfill replay defaults to event-time availability
rather than database import time. A session-calendar-aware coverage validator
reports per-hour quote coverage and gaps. Fold-local calibration assembles all
18 labels without fitting thresholds on validation rows, and classification
evaluation reports class-wise metrics, log loss, Brier score, and reliability
error. See [docs/layer1-training-spec.md](layer1-training-spec.md).

The original one-day FTMO files are not currently accessible as Library files.
Prior inspection metadata is documented, but the new importer and coverage
report have not yet been run against the original bytes. The actual data
inspection remains a prerequisite for declaring the dataset training-ready.


The canonical timeframe alignment is now implemented in
ForexSessionCalendar: 1H hourly UTC-equivalent intervals, 4H intervals anchored
to the New York 17:00 close, and 1D New York-close sessions, with DST handled
through the IANA America/New_York timezone and weekends omitted. The
Layer1HourlyAggregateBatchFactory derives 4H/1D OHLC and spread inputs from
the same completed 1H quote aggregates. This avoids repeatedly scanning raw
ticks for every analytical timeframe and keeps historical/live projections
consistent. The existing QuoteBackedLayer1BatchFactory remains a quote-history
compatibility path; the hourly-aggregate factory is the target path for the
tick-enriched architecture.


The dataset assembler now exports both deterministic CSV and optional
Zstandard-compressed Parquet. Parquet carries feature/label schema versions,
row count, and sort-order metadata; PyArrow remains in the optional ML
dependency group and is not required by the API runtime. The full streaming
historical orchestrator and persistence of completed hourly aggregates remain
outstanding.
