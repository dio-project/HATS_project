# Layer 2 — Market Phase Identification

## Responsibility and boundaries

Layer 2 identifies the tactical market phase from a complete, validated Layer 1
assessment. It does not select limit prices, size positions, create orders, or
authorize execution. Layer 3 consumes the published phase together with Layer 1
context; Layer 4 independently authorizes or vetoes every order.

The phase taxonomy is deliberately compact and mutually exclusive:

| Phase | Operational meaning | Entry-context interpretation |
| --- | --- | --- |
| `trend_impulse` | Directional expansion inside an established directional structure. | Do not chase an impulse with a resting limit order. Wait for a later phase update. |
| `trend_pullback` | Countertrend retracement while the higher-level trend structure remains intact. | Primary context for trend-aligned limit-entry research. |
| `range_rotation` | Price rotates inside a stable balance area. | Range-edge mean-reversion research only; Layer 3 must still establish location and reward/risk. |
| `breakout_transition` | Price is attempting to leave a balance area. | Treat as transitional; avoid assuming the breakout will hold. |
| `reversal_transition` | Evidence indicates the prevailing directional structure is failing. | Do not fade or follow automatically; require a new stable context. |
| `unresolved` | Evidence is insufficient, conflicting, stale, or uncertain. | Abstain; no usable Layer 2 phase is published. |

These are market-state labels, not order instructions. In particular, a
published `trend_pullback` does not mean a limit order should be placed. Layer 3
must evaluate the actual setup, price location, expected value, spread, fill
probability, and signal decay. Layer 4 remains the final authority.

## Input feature contract

`build_layer2_feature_vector` accepts only a fully available Layer 1
`Layer1Assessment`. It requires all six Layer 1 dimensions on Macro,
Intermediate, and Micro timeframes, with a published class and eligible input
quality for every dimension.

The v1 projection consists of 63 values: the complete class-probability vector
for each of the 18 timeframe/dimension combinations. The projection retains
the Layer 1 assessment ID, symbol, reference/availability timestamps, and
feature-set version. It never uses future data or fills missing classifications.
The feature-vector digest binds inference to the exact input snapshot.

A degraded or incomplete Layer 1 assessment is rejected. This is intentional:
silent imputation could create a plausible-looking phase from unreliable
environment context.

## Inference and publication

The `Layer2Predictor` protocol isolates model runtime from domain logic. A
model adapter must expose an immutable `Layer2ModelManifest` and return
probabilities for all six phases, the exact feature vector ID, model
family/ID/version, artifact SHA-256, calibration version, health state, and
disagreement/shift diagnostics. The manifest binds the artifact to the exact
feature schema and Layer 1 feature-set version, all six phase classes, label
method/version and exact label-policy digest, calibration version, chronological
train/validation/test windows, dataset and training-configuration digests, and
an evaluation-report digest. Inference rejects
candidate and retired artifacts; shadow artifacts require explicit shadow
mode, while approved artifacts are eligible for normal inference.

`decide_market_phase` applies a separate publication policy:
- model health and calibration must be valid;
- detected distribution shift blocks publication;
- model disagreement must remain within the configured limit;
- confidence, top-two margin, and normalized entropy must satisfy explicit
  entry thresholds;
- hysteresis uses separately configured exit thresholds;
- `unresolved` is never published as a resolved phase.

There are no guessed numeric thresholds. The caller must supply policy values
derived from chronological validation and shadow-mode observations. Abstention
is a first-class result and is persisted for diagnosis. A phase decision is
descriptive context, not trade permission.

## Training target and leakage controls

`Layer2PhaseLabel` binds each label to the exact Layer 1 source assessment,
reference timestamp, future target-window end, fixed bar horizon, exact
measured-outcome digest, labeling method/version, and full label-policy digest. A valid `Layer2TrainingSample` requires matching symbol, assessment
identity, and reference time, with the target window strictly after the input.
The initial label horizon is four completed 1H bars; it is explicit and
versioned in `Layer2ForwardLabelPolicy`, and all samples in one dataset must
share that horizon. This is a research baseline, not a validated optimum.
ATR and prior range/structure context must carry an availability timestamp no
later than the Layer 1 reference time. Each label also requires the actual
broker-session close timestamp and schedule version, and the four-bar outcome
window must finish before it; a label cannot use next-session price action. The broker/session
calendar adapter remains a runtime dependency because the execution broker is
not yet selected. Pullback depth is measured only when a
completed-bar impulse extreme precedes a later countertrend extreme and a
subsequent continuation; OHLC intrabar ordering is never inferred. Breakout
and reversal transitions require two consecutive closes beyond the respective
prior structural boundary.

`split_layer2_dataset` sorts by reference time and never shuffles. It creates
train/validation/test partitions and purges earlier samples whose future label
windows overlap the next partition or its embargo. One dataset must use one
symbol, feature schema, Layer 1 feature-set version, and label method/version.
The split reports purged sample counts so the loss of observations is visible.

Labels must represent forward market outcomes, not simply copy contemporaneous
Layer 1 classes. That avoids training a second model to imitate Layer 1 while
calling the result market-phase prediction. Label definitions and thresholds
must be versioned, and selected against downstream net expectancy after spread,
commission, slippage, and limit-order fill effects. Do not optimize raw
classification accuracy in isolation.

## Model selection

Start with one calibrated gradient-boosted tree model (LightGBM is the initial
adapter target) rather than an ensemble. This keeps inference, calibration,
diagnostics, and failure analysis simpler. Add model families only if a
chronological out-of-sample comparison demonstrates a repeatable improvement
in net expectancy or drawdown-adjusted performance after trading costs.

The `evaluate_layer2_predictions` report includes per-phase precision/recall/F1,
confusion matrix, balanced accuracy, macro F1, multiclass Brier score, log
loss, and expected calibration error. It evaluates classification and
probability quality only; it does not replace execution-aware profitability
evaluation.

The offline `train_layer2_lightgbm` path now fits one deterministic LightGBM
candidate on the training partition, fits scalar temperature calibration only
on the validation partition, and evaluates once on the untouched test
partition. It enforces minimum per-phase sample support, records train,
validation, test, configuration, calibration, and evaluation digests, and
returns a CANDIDATE manifest. Install the optional runtime with
`pip install -e ".[training]"` (or `pip install -e ".[dev,training]"` for development). The baseline uses one CPU thread and no class
reweighting so calibrated probabilities are not deliberately distorted by
synthetic class priors. Its hyperparameters are starting points, not tuned
strategy parameters.

Artifacts and their immutable test-evaluation reports are serialized and
stored by SHA-256 through `Layer2LocalArtifactStore` before the candidate
manifest is registered. Loading verifies the artifact and report digests,
model identity, feature schema, class order, label policy/horizon, calibration
version, dataset digests, and training configuration digest. Pickle artifacts must only be loaded from the trusted
training artifact store; a digest provides integrity, not authenticity.

A LightGBM adapter without both an explicit health check and a distribution
shift detector reports unhealthy/shifted state and therefore abstains. These
monitors are injected at runtime rather than replaced with guessed thresholds.
Hyperparameter search, empirical label-threshold calibration, experiment
tracking, shadow/production workers, and execution-aware paper monitoring
remain separate tasks. No model artifact or profitability claim is implied
until an actual dataset has been trained and evaluated.

## Inference orchestration

`Layer2InferenceService` persists the feature vector before a decision and
requires the predictor's manifest to match the current registered lifecycle
record. Approved inference additionally requires that exact version to be the
registry's currently approved version. Candidate, retired, and unregistered
artifacts cannot publish. Shadow inference is explicit and always abstains.
Hysteresis uses the immediately preceding published decision from the same
model version and policy; state updates are strictly chronological per model
version, including across policy changes. Reprocessing the same assessment,
artifact, and policy is idempotent.

## Persistence and model lifecycle

`Layer2PhaseStore` is append-only and links each decision to an already
persisted Layer 1 assessment. Identical writes are idempotent; a reused decision
ID with a different payload is a conflict. Both published and abstained
decisions are retained.

`Layer2ModelManifestStore` separately records immutable model manifests and
lifecycle transitions. A model version must begin as a candidate. It must
pass through shadow before approval; direct candidate-to-approved transitions
are rejected. Approval additionally requires a completed shadow interval, a
positive shadow sample count, and a digest of the shadow evaluation report.
Artifact bytes, training/validation/test digests, feature schema,
label version, and evaluation provenance cannot change within a model version.
Registering a new candidate version does not disable the currently approved
version. A retired version cannot be reactivated; rollback requires a new
version record. Model history is append-only and chronological.

## Runtime orchestration

`Layer2InferenceService` loads a persisted Layer 1 assessment, builds and
persists its exact 63-value feature vector, then runs a compatible predictor
when one is available. A missing model produces an explicit
`model_unavailable` processing result and no phase decision. It never emits a
synthetic unresolved prediction to imitate model output.

Repeated processing returns the already persisted decision for the same
assessment, artifact, and publication-policy digest. Hysteresis uses only the
immediately preceding decision from the same model artifact and policy version;
an abstention, model replacement, or policy change breaks that continuity.
New decisions retain all six probabilities and the model/calibration/policy
provenance required to audit the publication result. Feature vectors must be
persisted before their decisions.

## Current implementation boundary

Implemented:
- phase taxonomy and immutable prediction/decision/label contracts;
- causal 63-feature Layer 1 projection;
- calibrated decision publication, abstention, and hysteresis;
- model adapter protocol, immutable artifact manifest, compatibility checks,
  and explicit candidate/shadow/approved/retired lifecycle; approval requires
  a completed shadow interval and a digested shadow-evaluation report;
- forward midpoint-candle path measurement and outcome labeling with explicit,
  versioned thresholds, a fixed four-bar 1H horizon, past-only reference
  context, two-close transition confirmation, and mandatory session-close
  bounds; canonical outcome JSON and policy digests are retained with labels;
- outcome-label and training-sample contracts;
- chronological train/validation/test splitting with forward-window purging;
- append-only phase-decision and model-manifest registries with migrations;
- persisted, immutable Layer 2 feature vectors linked to their exact Layer 1 assessments;
- idempotent inference orchestration with model/policy-scoped hysteresis history;
- full prediction probabilities, model health, calibration version, policy digest,
  and prior-decision provenance in each new decision; processing is strictly
  chronological per model/policy to preserve hysteresis determinism;
- chronological out-of-sample evaluation with per-phase and calibration metrics;
- deterministic LightGBM candidate training, validation-only temperature scaling,
  test-only evaluation, content-addressed artifact storage, and digest-checked loading.

Not implemented yet:
- empirical calibration of forward-path metrics and label-policy thresholds;
- hyperparameter search and offline experiment tracking;
- a supervised shadow-inference worker;
- production health/distribution-shift monitoring and supervised inference worker;
- paper/shadow evaluation against net trading outcomes.

The missing items require historical forward outcomes and empirical evaluation.
They must not be replaced with arbitrary defaults or unvalidated model
predictions. Until a validated model is available, Layer 2 must abstain and
Layer 3 must not treat a missing phase as permission to enter.
