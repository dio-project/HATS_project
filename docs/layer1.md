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

## Implementation sequence

1. Domain contracts and invariant tests.
2. Canonical market-data primitives and feature contracts.
3. The remaining 33 candidate feature calculations and dependency graph.
4. Model adapters, calibration, ensemble health, disagreement, and abstention.
5. Cross-timeframe assessment and transition propagation.
6. Completed-candle orchestration, idempotency, persistence, replay, and monitoring.
7. Chronological validation and shadow-mode acceptance.

The existing shared hats_api.features pipeline remains the common
model-agnostic feature foundation. Its current core-v1 feature set is a
bootstrap set, not the complete Layer 1 feature inventory.
