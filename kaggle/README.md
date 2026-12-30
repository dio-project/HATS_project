# HATS Layer 1 — Kaggle Workspace

This directory contains Kaggle-facing orchestration assets for historical data acquisition, dataset construction, model training, and evaluation.

## Git branch

Use `work/layer1-kaggle-training`. It is based on `work/layer1-training-pipeline`, which contains the canonical Layer 1 feature, label, aggregation, coverage, and walk-forward contracts.

## Notebook workflow

The first notebook should be committed under `kaggle/notebooks/`. Start with a small connectivity and environment smoke test before downloading large historical datasets.

Planned workflow (create additional notebooks only when the first notebook establishes that the integration works):

1. Historical data acquisition and provenance.
2. Data quality, timestamp, quote-side, and coverage validation.
3. Feature and label dataset generation using the repository's Layer 1 contracts.
4. CatBoost, LightGBM, and Ridge training.
5. Purged chronological walk-forward evaluation and calibration.
6. Ensemble comparison and export of validated model artifacts.

A notebook should orchestrate reusable code; core transformations and model logic should live in importable, testable Python modules.

## Data policy

- Canonical historical source: Dukascopy bid/ask tick history, subject to availability and validation.
- Instruments: EURUSD, GBPUSD, and USDJPY.
- Preserve raw bid and ask observations. Derive midpoint as needed; do not discard quote sides.
- Store raw downloads and generated datasets in Kaggle Datasets or Kaggle working storage, not Git.
- Record source, instrument, requested/actual date range, retrieval timestamp, timezone assumptions, row counts, checksums, and validation results.
- Do not silently fill missing market intervals or fabricate quotes.
- Keep Kaggle API tokens and other credentials in Kaggle Secrets. Never commit credentials.

## Reproducibility and leakage controls

- Pin or record package versions in notebook output and run metadata.
- Keep all train/validation/test partitions chronological.
- Use purged walk-forward splits and preserve the final holdout from model selection.
- Fit preprocessing, label thresholds, calibration, and model selection only on the appropriate training folds.
- Record the Layer 1 feature-schema version and digest with every dataset and model artifact.
- Do not export or promote a model unless its feature schema, label mapping, data provenance, and evaluation report are available.

## Initial integration check

The first notebook should verify:
- Kaggle can clone or access this repository and check out this branch.
- The notebook can import the Layer 1 package (install the project or add the repository root to the Python path).
- Required CPU dependencies can be installed.
- Kaggle input/output paths are detected without hard-coded account-specific paths.
- No private data or credentials are written into notebook outputs or Git.

Do not begin a full multi-year tick download until the smoke test and a small date-range acquisition/validation pass succeed.
