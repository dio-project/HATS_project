"""Model-independent Layer 2 inference orchestration."""
from __future__ import annotations

from typing import Protocol

from hats_api.layer2.contracts import (
    Layer2DecisionPolicy,
    Layer2FeatureVector,
    Layer2PhaseDecision,
    Layer2PhasePrediction,
    MarketPhase,
)
from hats_api.layer2.decision import decide_market_phase


class Layer2Predictor(Protocol):
    """Adapter contract implemented by a versioned, calibrated model runtime."""

    def predict(self, features: Layer2FeatureVector) -> Layer2PhasePrediction:
        """Return calibrated probabilities for the exact supplied feature vector."""


def infer_market_phase(
    features: Layer2FeatureVector,
    *,
    predictor: Layer2Predictor,
    policy: Layer2DecisionPolicy,
    previous_published_phase: MarketPhase | None = None,
) -> Layer2PhaseDecision:
    """Run one prediction and apply the independent publication/abstention policy."""
    if not isinstance(features, Layer2FeatureVector):
        raise TypeError("features must be a Layer2FeatureVector")
    if not isinstance(policy, Layer2DecisionPolicy):
        raise TypeError("policy must be a Layer2DecisionPolicy")
    prediction = predictor.predict(features)
    if not isinstance(prediction, Layer2PhasePrediction):
        raise TypeError("predictor must return a Layer2PhasePrediction")
    return decide_market_phase(
        prediction,
        features=features,
        policy=policy,
        previous_published_phase=previous_published_phase,
    )
