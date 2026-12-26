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
from hats_api.layer2.manifest import (
    Layer2ModelManifest,
    validate_layer2_model_compatibility,
)


class Layer2Predictor(Protocol):
    """Adapter contract implemented by a versioned, calibrated model runtime."""

    manifest: Layer2ModelManifest

    def predict(self, features: Layer2FeatureVector) -> Layer2PhasePrediction:
        """Return calibrated probabilities for the exact supplied feature vector."""


def infer_market_phase(
    features: Layer2FeatureVector,
    *,
    predictor: Layer2Predictor,
    policy: Layer2DecisionPolicy,
    previous_published_phase: MarketPhase | None = None,
    allow_shadow: bool = False,
) -> Layer2PhaseDecision:
    """Run one prediction and apply the independent publication/abstention policy."""
    if not isinstance(features, Layer2FeatureVector):
        raise TypeError("features must be a Layer2FeatureVector")
    if not isinstance(policy, Layer2DecisionPolicy):
        raise TypeError("policy must be a Layer2DecisionPolicy")
    manifest = predictor.manifest
    validate_layer2_model_compatibility(
        manifest,
        features,
        allow_shadow=allow_shadow,
    )
    prediction = predictor.predict(features)
    if not isinstance(prediction, Layer2PhasePrediction):
        raise TypeError("predictor must return a Layer2PhasePrediction")
    validate_layer2_model_compatibility(
        manifest,
        features,
        prediction,
        allow_shadow=allow_shadow,
    )
    return decide_market_phase(
        prediction,
        features=features,
        policy=policy,
        previous_published_phase=previous_published_phase,
    )
