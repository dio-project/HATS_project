# Layer 1 implementation

## Scope and boundary

Layer 1 classifies the market environment. It does not generate entries, issue
broker commands, or authorize trading. Layer 2 consumes Layer 1 assessments;
Layer 3 consumes the permitted Layer 2 output; Layer 4 independently retains
deterministic veto authority.

The news/events intelligence subsystem is out of scope. Layer 1 uses market
data and market-derived features only.

The execution system trades on the 1H timeframe and is intraday-only: no
position may remain open into the next broker trading day. This is a hard
Layer 4 invariant, independent of Layer 1–3 predictions. Layer 4 must use the
broker/instrument trading schedule, stop new entries before the configured
pre-close cutoff, cancel pending entries, close open positions, and reconcile
broker state. The 1H execution constraint does not collapse Layer 1's separate
Macro, Intermediate, and Micro analytical timeframes.

## Classification dimensions

Layer 1 maintains six independent tasks on each of three timeframes
(Macro, Intermediate, Micro):

| Dimension | Classes |
| --- | --- |
| Direction | bullish, bearish, neutral |
| Trend strength | strong, moderate, weak, absent |
| Volatility condition | low, normal, high, extreme |
| Volatility dynamics | expanding, stable, contracting |
| Market structure | trending, ranging, transitional |
| Environmental stability | stable, deteriorating, unstable, transitioning |

This yields 18 dimension/timeframe outputs. No consolidated regime label is
introduced. Volatility condition and volatility dynamics remain separate.

## Domain contracts delivered

The hats_api.layer1.contracts module defines immutable, extra-forbid Pydantic
contracts for feature eligibility, missing-value semantics, model artifact
provenance, dimension classifications, cross-timeframe relationships, and
the Layer 1 assessment envelope.

Key invariants:

- Missing feature values carry an explicit reason; NaN and infinity are rejected.
- ELIGIBLE and DEGRADED feature values must be present.
- Class probabilities must be finite, normalized, and dimension-specific.
- Confidence equals the maximum class probability.
- An abstained classification has an explicit reason.
- A full assessment contains all 18 dimension/timeframe pairs.
- An unavailable assessment publishes no dimension classifications.
- Insufficient cross-timeframe data has no fabricated severity.
- Timestamps are timezone-aware and normalized to UTC.
- Assessment and model provenance records are immutable.

## Direction feature family

The hats_api.layer1.direction_features module implements six pure Decimal
calculations:

| Feature ID | Definition |
| --- | --- |
| L1.DIR.NET_DISPLACEMENT | Sum of log returns over the configured lookback. |
| L1.DIR.NORMALIZED_DISPLACEMENT | Net displacement / root sum of squared returns. |
| L1.DIR.PATH_EFFICIENCY | Absolute net displacement / total absolute path length. |
| L1.DIR.CONSISTENCY | Fraction of non-zero returns aligned with net displacement sign. |
| L1.DIR.PERSISTENCE | Longest uninterrupted same-sign run / all returns. |
| L1.DIR.REVERSAL_FREQUENCY | Sign changes among non-zero returns / adjacent non-zero pairs. |

The default lookback is 20 bars. This is a research default, not a selected
strategy parameter, and is configurable per call. A complete window requires
21 closes. Short histories produce six explicit INSUFFICIENT_DATA values;
there is no shortened-window fallback. Prices must be positive finite Decimal,
string, or integer values. Binary floats are rejected.

Zero returns are excluded from consistency and reversal denominators and
break persistence runs. A fully flat window yields zero for all six numeric
features. Feature definitions are versioned independently from existing
core-v1 feature snapshots; those snapshots are not reinterpreted in place.

## Volatility feature family

The volatility module calculates eight continuous features from midpoint OHLC:

- Realized volatility: square root of the sum of squared log close returns.
- Range-based volatility: Parkinson estimator over midpoint high/low ranges.
- True range: mean logarithmic true range, including gaps from the previous
  midpoint close.
- Relative volatility: current realized volatility divided by the median of a
  strictly prior rolling realized-volatility distribution.
- Volatility percentile: midrank empirical percentile against that same prior
  distribution; ties receive half weight.
- Volatility ratio: short-window realized volatility divided by long-window
  realized volatility using the same estimator.
- Volatility change: logarithmic change from the preceding realized-volatility
  window.
- Volatility acceleration: difference between consecutive logarithmic changes.

Reference windows end strictly before the current window. Missing history is
not shortened or filled. Zero-denominator ratios and undefined log changes are
explicitly marked NOT_COMPUTED. Values are neither annualized nor clipped.
Spread widening remains a separate market-quality measure, not price volatility.

## Trend Strength structural retracement and recovery features

The structural feature module consumes confirmed swings and the exact source
observation sequence from which they were detected. It validates swing indices,
occurrence prices, confirmation timestamps, and availability timestamps before
calculating outputs.

- Retracement depth is the counter-leg log displacement divided by the prior
  impulse log displacement. Values above one are preserved; they indicate the
  counter-leg exceeded the impulse origin.
- Retracement frequency is the fraction of the last configured N confirmed
  counter-legs whose depth is below one. It remains unavailable until N full
  episodes exist; no shortened denominator is used.
- Retracement duration is elapsed seconds from impulse pivot occurrence to
  counter-pivot occurrence.
- Recovery magnitude is the maximum favorable log-price movement since the
  counter pivot, measured through the latest available observation.
- Structural recovery time is elapsed seconds until the first completed close
  reclaims the prior impulse extreme. It remains explicitly NOT_COMPUTED until
  that reclaim occurs.

## Market Structure features

The `market_structure_features` module implements eleven candidate features
from the same causal confirmed-swing stream and its exact source observations:

- Latest swing-leg magnitude, elapsed duration, and path efficiency.
- Higher-high and lower-low frequencies over complete pivot-comparison windows.
- Confirmed swing-range width and latest-close position within that range.
- Normalized proximity to the nearest range boundary and the frequency of
  recent closes interacting with either boundary.
- Breakout magnitude beyond the confirmed range and persistence of closes
  outside that range.

Range boundaries are derived only from confirmed pivots in the configured
swing window. A range is unavailable until the complete pivot window contains
both a high and a low. Pivot-comparison frequencies also require their full
comparison windows. Breakout persistence uses the configured number of recent
observations and does not synthesize missing market intervals. Range position
and breakout measurements are not clipped, preserving overshoots. The default
lookbacks and boundary tolerance are provisional research defaults, not
validated strategy thresholds. These are candidate features, not approved
training inputs.

## Environmental Stability features

The `environmental_stability_features` module implements six robust candidate
features:

- Return dispersion: current return MAD normalized by median absolute return.
- Return shock frequency: fraction of current absolute returns above a
  strictly prior median-plus-MAD threshold.
- Volatility dispersion: MAD of current non-overlapping realized-volatility
  blocks normalized by their median.
- Volatility shock frequency: fraction of current volatility blocks above a
  strictly prior robust threshold.
- Spread dispersion: current per-bar median-spread MAD normalized by its median.
- Spread shock frequency: fraction of current per-bar median spreads above a
  strictly prior robust threshold.

Spread summaries are timestamp-aligned one-per-bar inputs. Raw tick counts are
not treated as time-weighted spread observations. Volatility blocks are
non-overlapping, and all shock reference samples end before their current
measurement windows. Exact sample counts are required; no shortened windows
or synthetic observations are used. Zero denominators are explicitly marked
NOT_COMPUTED, while unavailable spread inputs are marked
REFERENCE_UNAVAILABLE. The default lookbacks and 3-MAD shock multiplier are
provisional research settings, not validated classification or trading
thresholds.

## Causal directional-change swing detector

The swing detector uses a configured natural-log reversal threshold. It emits
a pivot only after a subsequent close confirms a reversal; each immutable
swing carries occurrence, confirmation, and availability timestamps plus
source observation indices. Initial direction discovery tracks both running
extremes, and the final unconfirmed extreme is omitted. Structural features
must use confirmation/availability time—not pivot occurrence time—as the
earliest point at which the swing can influence a model input.

## Trend Strength base features

The Trend Strength family comprises three base and five structural
features. The base calculations are:

- Directional magnitude: absolute net log-price displacement over the exact
  trailing lookback.
- Movement consistency: fraction of total absolute log-return magnitude
  aligned with the net displacement direction. This is magnitude-weighted,
  not a count of up/down bars.
- Persistence: longest uninterrupted same-sign run divided by the number of
  returns, reusing the Direction feature's canonical calculation.

The three base features and five causal structural retracement/recovery
features together form the complete eight-feature Trend Strength family.
Structural features use confirmed swings and never approximate pivots with
retrospective extrema.

## Rolling statistics primitives

The hats_api.layer1.rolling_primitives module provides exact-window Decimal
statistics for causal feature calculations:

- Complete trailing windows only; insufficient history raises an explicit
  error and no shortened window is emitted.
- Median uses the middle order statistic or the arithmetic mean of the middle
  pair.
- Median absolute deviation is the unscaled MAD about the sample median.
- Population standard deviation uses ddof=0.
- Rolling median, MAD, and standard deviation return one value per complete
  trailing window. Inputs reject binary floats and non-finite values.

## Canonical market-data primitives

The hats_api.layer1.market_primitives module provides immutable quote and
midpoint-OHLC records plus deterministic log-return calculations.

- Quotes require positive finite Decimal-compatible bid/ask values; binary
  floats are rejected. Locked quotes are valid; crossed quotes are rejected.
- Quote timestamps must be timezone-aware and are normalized to UTC.
- Observations must arrive in chronological order. Equal timestamps are
  preserved only when both events carry strictly increasing source sequence
  IDs; ambiguous duplicates are rejected rather than silently deduplicated.
- Midpoint OHLC uses the first, maximum, minimum, and last midpoint in the
  half-open interval [open, close). Empty intervals are errors, not synthetic
  flat bars.
- Log returns are consecutive natural-log price changes at Decimal precision
  28 and require at least two positive finite prices.

These primitives are Layer 1 calculation inputs. They do not mutate the
existing shared market-data persistence schema or core-v1 feature snapshots.

## Feature catalog and dependency graph

The `feature_catalog` module registers all 39 candidate features with stable
IDs, versions, units, descriptions, target classification dimensions, and
primitive dependencies. Every feature remains explicitly marked CANDIDATE;
implementation does not imply training approval. The dependency graph includes
canonical price, return, rolling-statistic, volatility, swing, structural,
spread, state-history, and elapsed-time primitives. A deterministic
dependency-first topological order is generated, and catalog validation rejects
duplicate feature IDs, undeclared dependencies, and dependency cycles.

## Feature batch orchestration

The `feature_pipeline` module calculates the complete 39-feature candidate
batch for one Layer 1 analytical timeframe. It computes the causal swing stream
once and shares it between Trend Strength and Market Structure calculations.
Completed midpoint bars must align one-to-one with their price observations;
spread summaries, when supplied, must also align one-to-one. Future or
unavailable inputs are rejected, while absent optional bar/spread sources leave
only their dependent features explicitly unavailable. The output is immutable
and ordered exactly as the feature catalog. This stage performs no persistence,
classification, model inference, or trading authorization.

Macro, Intermediate, and Micro feature batches are evaluated independently.
The 1H execution timeframe remains a separate downstream constraint; it does
not collapse or replace the three Layer 1 analytical timeframes.

## Calibrated probability ensemble

The `ensemble` module accepts calibrated class-probability distributions
from CatBoost, LightGBM, and Ridge estimators. Raw Ridge scores are not
probabilities and cannot enter the ensemble without a validated calibration
artifact/version. The module computes a weighted probability distribution and
normalized Jensen-Shannon disagreement, retaining model IDs, families, and
calibration versions for provenance.

Three healthy, calibrated, non-shifted models produce FULL availability.
Exactly two produce DEGRADED availability only when that exact model-family
pair has separately configured weights. One or zero valid models produce
UNAVAILABLE. Weights are configured per exact member set; surviving weights
are never silently redistributed. The equal-weight three-model ensemble is
the baseline, while pair-specific weights require independent validation.
Unhealthy, uncalibrated, calibration-failed, and distribution-shifted models
are excluded and recorded as abstention reasons. No automatic retraining is
performed.

This stage aggregates probabilities only. Calibration fitting, model training,
dimension-level classification, publication hysteresis, and production
threshold selection remain separate work.

## Probability calibration

The `calibration` module applies approved temperature-scaling artifacts to
raw multiclass logits or already-normalized model probabilities. It uses
numerically stable Decimal softmax, preserves exact class coverage, and emits
a calibrated `ModelPrediction` with model identity and calibration-version
provenance. Ridge decision scores are accepted only through this calibration
path; they are never interpreted directly as probabilities.

Calibration artifacts bind the scaler to a model family, model ID, dimension,
timeframe, fit dataset version, chronological fit interval, and validation
dataset version. Only APPROVED artifacts can be applied. Temperature fitting,
calibration-method comparison, and artifact approval remain deferred until
adequate chronological research data and validation splits are available.

## Dimension classification, abstention, and hysteresis

The `classification` module converts a calibrated ensemble distribution into
a candidate class and a separately published class. It records top-class
confidence, top-two probability margin, normalized entropy, model disagreement,
and input quality independently. Candidate and published classes are never
collapsed into one field.

Publication requires explicit per-dimension entry/exit thresholds. Entry
boundaries are stricter than exit boundaries; a prior published class can be
retained while its probability, class-relative margin, and entropy remain
inside exit limits. A new class must satisfy entry limits before replacing it.
Invalid or insufficient input, unavailable ensembles, disallowed degraded
inputs/ensembles, excessive model disagreement, tied top probabilities, and
failed confidence/margin/entropy boundaries produce explicit abstention.

All six dimensions require caller-supplied threshold policies. No numeric
classification thresholds are hard-coded; production values require
chronological validation. Degraded input and degraded ensembles are rejected
by default and can be enabled only through explicit policy. This module
publishes analytical labels only and has no authority over Layer 4 risk or
execution decisions.

## Cross-timeframe assessment

The `cross_timeframe` module compares published dimension classes across
Macro, Intermediate, and Micro. It filters candidates by symbol, publication
availability, reference-time ordering, and caller-supplied per-timeframe
freshness limits before selecting the latest eligible assessment. A newer
stored assessment that is unavailable, stale, future-dated, or abstained does
not displace an older eligible result. No interpolation, forward-fill,
backdating, or synthesized class is permitted.

The relationship/severity policy is hierarchical:

- All three classes agree: ALIGNED / LOW.
- Macro and Intermediate agree while Micro differs: PARTIALLY_ALIGNED / MODERATE.
- Macro and Micro agree while Intermediate differs: PARTIALLY_ALIGNED / HIGH.
- Intermediate and Micro agree against Macro: CONFLICTING / HIGH.
- All three differ: CONFLICTING / CRITICAL.
- Any missing eligible timeframe: INSUFFICIENT_DATA with no severity.

The engine reports relationships only; it does not vote on or publish a
replacement market class. Macro remains the broad context, Intermediate
supports or challenges it, and Micro contributes short-horizon warnings.
Disagreement persistence counts consecutive evaluation intervals supplied by
the caller and resets after alignment, insufficient data, or a cadence gap.

Freshness ages and evaluation cadence are required policy inputs, not
hard-coded values. Their production values remain subject to chronological
validation. The engine consumes immutable assessment envelopes and does not
persist history itself.

## Transition propagation

The `transitions` module compares consecutive immutable Layer 1 assessment
envelopes and emits deterministic events for published-class entry, change,
and explicit abstention, plus cross-timeframe relationship, severity,
availability, and disagreement-persistence transitions. Candidate-only
changes do not emit events because hysteresis may intentionally retain the
previous published class. A missing current dimension result is not treated
as an abstention; the current assessment must contain an explicit abstaining
dimension result.

Event IDs are deterministic from the current assessment ID, event type,
dimension, and timeframe, allowing a downstream event store to enforce
idempotency during replay. This module validates chronological and availability
ordering but does not persist events or mutate prior assessments.

## Layer 4 no-overnight close guard

The deterministic `layer4.intraday_close` guard consumes an explicit
broker/instrument daily trading-session window in UTC (not a weekly or continuously open window); the schedule adapter is responsible
for local timezone, DST, weekend, holiday, and maintenance-break correctness.
It blocks new entries and cancels pending entry orders 90 minutes before the
session close, while preserving pending exits, protective stops, and take
profits. Every open position receives a semantic close intent with the
session close as its deadline.

A position that predates the current session is treated as carried and must
be closed immediately. Missing schedules block entries and trigger immediate
closure of known positions. Unreconciled account state blocks entries and
requires reconciliation before acting on the snapshot. Positions still open
at session close produce an explicit critical escalation.

The guard does not select a broker exit order type or silently introduce a
market-order fallback. It emits deterministic close intents; the OMS must
execute them and verify flatness through broker reconciliation. A broker
outage or rejected/unfilled exit can still prevent physical closure, so
emergency exit-order semantics remain an explicit policy decision.

## Canonical quote ingestion

The market-data service now accepts and persists bid/ask `QuoteTickEvent`
records independently of OHLC candles. Quotes require positive finite Decimal
prices, timezone-aware timestamps, and non-crossed markets; locked quotes are
valid. Duplicate timestamps require explicit sequence numbers when they
represent distinct updates. Repeated identical event identities are
idempotent, while conflicting payloads are rejected. Out-of-order and stale
quotes are retained with explicit quality events; future timestamps beyond
the allowed clock-skew window are rejected.

The quote API exposes source-specific bounded half-open time-range retrieval,
stable keyset pagination, and per-instrument/per-source freshness health. The
original bounded retrieval endpoint probes one row beyond its limit and fails
rather than silently truncating. The paginated endpoint uses an immutable
quote-key cursor and deterministic timestamp/sequence/key ordering;
`iter_quotes` consumes bounded pages without offset drift. A multi-page read
is not a transactionally consistent snapshot if late-arriving quotes are
inserted into an already-read range, so replay/backfill callers should use a
fixed ingestion watermark or pause ingestion when snapshot consistency is
required. Quote freshness has a separate
threshold from candle staleness; until that threshold is explicitly configured,
quote health reports UNCONFIGURED and is not trading-input eligible. Volume is
intentionally not inferred or stored as traded Forex volume.

The Layer 1 quote aggregator converts persisted quotes into midpoint OHLC
bars, close-price observations, and per-bar median-spread observations. It
preserves actual ingestion availability, requires every expected bar interval
to contain quotes, rejects ambiguous/out-of-order event sequences, and refuses
to use quotes unavailable at the evaluation time. Empty bars are never
fabricated. The resulting inputs flow directly into the 39-feature Layer 1
batch pipeline. Quote freshness must still be explicitly configured before
quotes are eligible as live trading inputs.

## Intraday execution timeframe constraint

The system configuration now pins `execution_timeframe` to `1h`; attempts
to configure another execution timeframe are rejected. Four-hour candles are
supported as an analysis input because the Layer 1 horizon configuration
includes 4h alongside 1h and 1d. The mapping of Macro/Intermediate/Micro to
specific source candle intervals remains explicit configuration rather than
an implicit assumption. Layer 4 must enforce the separate no-overnight rule
by closing all positions before the broker/instrument-specific trading
session ends.

## Assessment and event persistence

The `persistence` module stores assessment envelopes and transition events in
append-only SQLAlchemy tables. Canonical JSON payloads are protected by
SHA-256 digests. Repeating an identical ID/payload is idempotent; reusing an
ID with a different payload raises a conflict instead of overwriting history.
Assessment insertion and its derived transition events can be committed in a
single transaction. Events reference both source assessments through foreign
keys.

Historical retrieval filters by symbol, reference time, actual availability,
assessment availability, and caller-supplied maximum age. It excludes future,
not-yet-available, stale, and unavailable assessments; the caller still
selects the latest eligible source independently for each timeframe and
dimension. Transition events can be read chronologically with an exclusive
reference-time cursor.

Schema migration `0005_layer1_assessments` creates the append-only tables and
query indexes. Completed-candle scheduling and durable delivery are provided
by separate scheduler/outbox components; event propagation remains an
explicit caller operation. Replay orchestration, retention policy, and
comprehensive feature/model monitoring remain outside the persistence store.

## Implementation sequence

1. Domain contracts and invariant tests.
2. Canonical market-data primitives and feature contracts.
3. All 39 candidate feature calculations, the dependency graph, and feature batch orchestration are implemented.
4. Approved calibration application, exact-subset probability ensembling, dimension classification, abstention, and publication hysteresis are implemented. Model inference adapters, training, calibration fitting/validation, and candidate approval remain pending until model objectives, labels, and chronological research data are available.
5. Hierarchical cross-timeframe assessment and deterministic transition-event generation are implemented.
6. Append-only Layer 1 assessment/event persistence, completed-candle scheduling, transactional outbox delivery, quote-backed feature batch generation, supervised worker execution, and outbox status monitoring are implemented. OMS execution/reconciliation, replay orchestration, retention policy, and comprehensive feature/model monitoring remain pending.
7. Chronological feature-history validation is implemented with caller-supplied quality thresholds. Model shadow-mode acceptance, calibration validation, and candidate promotion remain pending.

The existing shared hats_api.features pipeline remains the common
model-agnostic feature foundation. Its current core-v1 feature set is a
bootstrap set, not the complete Layer 1 feature inventory.


## Completed-candle scheduling

The `scheduling` module provides durable, event-driven processing for
explicitly closed candles. A job identity is derived from the normalized
symbol, timeframe, source, and exact UTC interval. The database enforces one
job per identity. Workers claim jobs through an expiring lease; concurrent
workers cannot claim an unexpired job, failed jobs can be retried, and an
expired lease can be recovered after a worker crash.

Processing is at-least-once, not exactly-once. A worker can complete a
downstream side effect and crash before marking the job successful. Therefore
the callback must be idempotent and use the deterministic candle identity as
its idempotency key. The scheduler does not create candles, infer missing
intervals, select Macro/Intermediate/Micro source mappings, or authorize
trading. It must be invoked only after canonical market-data persistence has
accepted an explicitly closed candle. The scheduler is an orchestration
primitive; production ingestion wiring, worker supervision, lease monitoring,
and replay/backfill coordination remain separate integration work.


## Feature-batch persistence and candle processing

Feature batches are persisted separately from model assessments. The
feature-batch store is append-only and hashes the canonical serialized batch
to produce its immutable identity. Identical writes are idempotent; a changed
payload produces a distinct record rather than rewriting prior observations.
Records retain symbol, analytical timeframe, reference time, availability
time, evaluation time, the complete ordered feature catalog, and input counts.

The completed-candle feature processor connects the durable candle scheduler
to a caller-supplied batch factory and the feature-batch store. It rejects
symbol or reference-time mismatches and refuses to persist batches without
available inputs. The batch factory is responsible for reading canonical
persisted market data and must be deterministic for a candle identity and
feature configuration. Scheduler delivery remains at-least-once; immutable
batch persistence makes identical retries idempotent.

This is the application integration boundary, not a running worker. Market
data ingestion still needs to invoke the processor after durable candle
persistence, and deployment still needs worker supervision, replay controls,
and operational monitoring. No broker orders or Layer 4 risk decisions are
performed by this component.


Market-data ingestion writes an outbox event for every accepted or identical
duplicate closed candle in the same transaction as candle persistence.
Conflicting candles and open candles do not create Layer 1 work. The outbox
uses a deterministic candle-identity key, atomic conditional claims, expiring
leases, attempt counts, and retained failure diagnostics. A worker can call
`MarketDataService.dispatch_completed_candles(handler, limit=...)` to drain
pending events; expired claims are recoverable after a worker crash. Delivery
is at-least-once, so the handler must be idempotent. The optional
`completed_candle_handler` performs immediate post-commit dispatch through
the same outbox path. If the handler fails, the event remains pending and a
duplicate candle delivery or a later worker poll can retry it. This closes the
process-crash gap between candle commit and callback invocation; deployment
still needs a supervised worker that polls the outbox when immediate dispatch
is not configured. The `Layer1OutboxWorker` provides a supervised polling loop for deployments
that run feature processing separately from API ingestion. Its configured
source-timeframe allowlist prevents unrelated candle intervals from being
consumed; the worker invokes the processor's `handle_market_candle` adapter.
Failed events use bounded exponential retry delay so one poison event does
not continuously starve later work. Run the worker as a separately supervised
process, share the same database, and configure its timeframe mapping
explicitly. The completed-candle scheduler remains the idempotent processing
layer downstream of this outbox.


## Quote-backed feature-batch factory

`QuoteBackedLayer1BatchFactory` now supplies the concrete batch-factory
implementation for completed-candle processing. It reads canonical persisted
bid/ask quotes for the candle's source, constructs a fixed-length sequence of
completed bar intervals, aggregates midpoint OHLC and median spread inputs,
and invokes the pure 39-feature pipeline. The mapping from Layer 1 analytical
timeframes to source candle intervals is required at construction time; no
Macro/Intermediate/Micro interval assignment is inferred from the 1H execution
timeframe. Source interval duration must match the completed candle's exact
open/close interval.

The factory has explicit history and quote-count bounds. It fails closed when
the quote query is truncated, a required interval has no quotes, the source
timeframe is unmapped, or evaluation time precedes the candle close. The evaluation timestamp is anchored to the latest input-availability time,
bounded by the injected clock cutoff, so an unchanged quote snapshot produces
an identical batch across worker retries. A clock can be injected for
deterministic replay. Feature outputs remain candidate
features and are not model predictions or trade authorization.


### Running the Layer 1 worker

Run the worker as a separate process against the same database used by the API:

`python -m hats_api.layer1.worker_cli`

The process requires `HATS_LAYER1_TIMEFRAME_MAPPING`, a JSON object whose
keys are exactly `macro`, `intermediate`, and/or `micro`, and whose values
are supported source candle intervals. There is deliberately no default
mapping. Optional bounded settings are `HATS_LAYER1_HISTORY_BARS`,
`HATS_LAYER1_MAX_QUOTES`, `HATS_LAYER1_WORKER_BATCH_SIZE`, and
`HATS_LAYER1_POLL_INTERVAL_SECONDS`. The worker handles SIGINT/SIGTERM,
logs dispatch failures, and retries through the durable outbox. Keep it under
a process supervisor and monitor pending outbox age and worker logs. The read-only
`GET /api/market-data/candles/outbox/status` endpoint reports pending,
processing, delivered, retrying-with-error counts, and the age of the oldest
pending event.


## Chronological feature validation

`validate_layer1_feature_history` evaluates persisted feature batches against
an explicit `Layer1ChronologicalValidationPolicy`. It reports strict
reference-time ordering, maximum input-availability and evaluation lags,
source identity, per-feature version/coverage, unavailable counts,
feature-configuration consistency, and missing-reason distributions.
Insufficient sample size, non-chronological references, or excessive temporal
lags reject the history; feature/input coverage shortfalls mark it degraded.
All acceptance thresholds are caller-supplied. This is a data-quality and
causality gate for offline evaluation/training preparation, not model
validation, strategy approval, or permission to trade.


### Assessment source provenance

Persisted Layer 1 assessments retain their originating market-data source.
Legacy assessments that predate this field deserialize as
`legacy-unknown`; they are not eligible for source-bound Layer 2 joins and
must be recomputed from source-specific inputs.


## Tick-enriched 1H training and serving contract

The approved target data architecture is documented in [Layer 1 tick-enriched data pipeline](layer1-data-pipeline.md). Layer 1 consumes one completed 1H tabular observation per symbol/reference time. Historical and live tick/quote events are deterministically aggregated into that observation; raw tick rows are not independent model examples. The training dataset builder and live inference worker must call the same versioned aggregation and feature-engineering functions. M1 is a separately identified fallback source profile, not a silent substitute for tick-only fields.

The existing `QuoteBackedLayer1BatchFactory` currently aggregates persisted bid/ask quotes into midpoint OHLC and median-spread inputs for the existing 39-feature candidate pipeline. It does not yet implement the complete tick-enriched feature contract. Tick-derived spread distributions, quote activity/direction, and causal intrahour path features remain implementation work and must be versioned before training. The approved model family is CatBoost + LightGBM + Ridge; XGBoost is excluded. The ensemble must demonstrate out-of-sample value over individual models before promotion.


## Training target and feature contract

Layer 1 training uses one completed 1H decision row per symbol. The canonical
analytical source mapping is Macro=1D, Intermediate=4H, and Micro=1H. The
latest fully completed higher-timeframe projections are joined point-in-time;
each has explicit availability and freshness validation. Tick-derived
intrahour features are attached to Micro/1H only. The complete v1 research
vector has 130 numeric columns: 39 existing candidate features for each of
the three analytical timeframes plus 13 tick-derived Micro features.

Each of the 18 dimension/timeframe outputs is trained as an independent
multiclass task. The candidate estimator family is CatBoost, LightGBM, and
Ridge; XGBoost is excluded. The same 130-column vector plus categorical symbol
identity is available to each target task. Up to 54 estimators are trained per
bundle (18 tasks x 3 families); the probability ensemble is evaluated
independently for each target and is retained only when it beats the best
individual estimator out of sample.

Forward target horizons are 3 observed 1H bars for Micro, 8 for Intermediate,
and 24 for Macro. These are supervised prediction horizons, not trade holding
periods. Direction, trend strength, volatility condition, volatility dynamics,
market structure, and environmental stability are labelled independently.
Thresholds are calibrated on each training fold only; validation and final
holdout outcomes cannot influence those thresholds.

See [docs/layer1-training-spec.md](layer1-training-spec.md) for the exact
forward metrics, quantile boundaries, 130 feature columns, label vocabulary,
model-task layout, and default purged walk-forward protocol.

## Research primitives implemented

The Layer 1 package now includes bounded canonical quote-envelope aggregation
to completed hourly midpoint/spread/path summaries, the 13-feature tick
projection, the 130-column multi-timeframe vector builder, forward target
metrics and fold-fitted label assignment, strict feature/label joins with CSV
export, and timestamp-grouped purged walk-forward fold/holdout planning.

The following are still required before model training: historical file
normalisation and replay orchestration; provider/session heartbeat coverage
calculation; durable live quote-worker wiring; fold-aware target calibration
and label orchestration; model training, preprocessing, probability
calibration, ensemble comparison, and real-data coverage analysis. No
historical data coverage or training performance is claimed yet.


### Canonical FX candle alignment

Layer 1 Macro 1D and Intermediate 4H candles are anchored to the New York
17:00 close, with DST handled by America/New_York. Micro 1H bars are hourly
intervals on the same session calendar (equivalent to UTC-hour boundaries).
Raw ticks are aggregated once to 1H; 4H and 1D feature projections are derived
from the hourly aggregates. The shared implementation is
ForexSessionCalendar plus Layer1HourlyAggregateBatchFactory.
