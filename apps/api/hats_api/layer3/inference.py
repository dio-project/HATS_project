"""Model adapter boundary and Layer 3 proposal inference orchestration."""
from __future__ import annotations

from typing import Protocol

from hats_api.layer2.contracts import MarketPhase
from hats_api.layer3.contracts import (
    Layer3Decision,
    Layer3DecisionPolicy,
    Layer3EntryContext,
    Layer3FeatureVector,
    Layer3Prediction,
)
from hats_api.layer3.decision import build_layer3_decision
from hats_api.layer3.features import build_layer3_feature_vector
from hats_api.layer3.manifest import (
    Layer3ModelManifest,
    validate_layer3_model_compatibility,
)


class Layer3Predictor(Protocol):
    """Adapter for a versioned, calibrated, transaction-cost-aware entry model."""

    manifest: Layer3ModelManifest

    def predict(self, features: Layer3FeatureVector) -> Layer3Prediction:
        """Return side probabilities and passive limit-placement estimates."""


def infer_layer3_proposal(
    context: Layer3EntryContext,
    *,
    predictor: Layer3Predictor,
    policy: Layer3DecisionPolicy,
    allow_shadow: bool = False,
) -> Layer3Decision:
    """Run one model inference and independently enforce proposal publication rules."""
    if not isinstance(context, Layer3EntryContext):
        raise TypeError("context must be a Layer3EntryContext")
    if not isinstance(policy, Layer3DecisionPolicy):
        raise TypeError("policy must be a Layer3DecisionPolicy")
    features = build_layer3_feature_vector(context)
    manifest = predictor.manifest
    validate_layer3_model_compatibility(
        manifest,
        features,
        allow_shadow=allow_shadow,
    )
    prediction = predictor.predict(features)
    if not isinstance(prediction, Layer3Prediction):
        raise TypeError("predictor must return a Layer3Prediction")
    validate_layer3_model_compatibility(
        manifest,
        features,
        prediction,
        allow_shadow=allow_shadow,
    )
    return build_layer3_decision(
        prediction,
        features=features,
        context=context,
        policy=policy,
    )
