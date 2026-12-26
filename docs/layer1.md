# Layer 1 implementation

## Scope and boundary

Layer 1 classifies the market environment. It does not generate entries, issue
broker commands, or authorize trading. Layer 2 consumes Layer 1 assessments;
Layer 3 consumes the permitted Layer 2 output; Layer 4 independently retains
deterministic veto authority.

The news/events intelligence subsystem is out of scope. Layer 1 uses market
data and market-derived features only.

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

- Missing feature values carry an explicit reason; NaN and infinity are
  rejected rather than treated as missing values.
- ELIGIBLE and DEGRADED feature values must be present. Ineligible values
  cannot carry a numeric payload.
- Class probabilities must be finite, normalized, and use labels belonging
  to the selected dimension. Confidence equals the maximum class probability.
- An abstained classification has an explicit reason.
- A full assessment contains all 18 dimension/timeframe pairs. Unavailable
  assessments publish no dimension classifications.
- Cross-timeframe INSUFFICIENT_DATA has no fabricated disagreement severity.
- Timestamps are timezone-aware and normalized to UTC.
- Assessment and model provenance records are immutable.

These are data contracts, not classification thresholds or model behaviour.
No class boundaries, confidence thresholds, hysteresis thresholds, or
cross-timeframe severity thresholds are fixed by this increment.

## Implementation sequence

1. Domain contracts and invariant tests.
2. Canonical market-data primitives and feature contracts.
3. The 39 candidate feature calculations and dependency graph.
4. Model adapters, calibration, ensemble health, disagreement, and abstention.
5. Cross-timeframe assessment and transition propagation.
6. Completed-candle orchestration, idempotency, persistence, replay, and
   operational monitoring.
7. Chronological validation and shadow-mode acceptance.

The existing shared hats_api.features pipeline remains the common
model-agnostic feature foundation. Its current core-v1 feature set is a
bootstrap set, not the complete approved Layer 1 feature inventory. New Layer
1 feature definitions must be separately versioned; existing snapshots must
not be reinterpreted in place.
