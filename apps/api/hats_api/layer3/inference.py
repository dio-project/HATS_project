"""Model adapter boundary and Layer 3 proposal inference orchestration."""
from __future__ import annotations

import hashlib
import json
from typing import Protocol

from hats_api.layer3.contracts import (
    Layer3Decision,
    Layer3DecisionPolicy,
    Layer3DecisionStatus,
    Layer3EntryContext,
    Layer3FeatureVector,
    Layer3ModelState,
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
    decision = build_layer3_decision(
        prediction,
        features=features,
        context=context,
        policy=policy,
    )
    if manifest.state is Layer3ModelState.SHADOW:
        reasons = tuple(
            dict.fromkeys((*decision.reasons, "shadow_model_non_executable"))
        )
        identity = {
            "source_assessment_id": prediction.source_assessment_id,
            "layer2_decision_id": prediction.layer2_decision_id,
            "feature_vector_id": prediction.feature_vector_id,
            "model_id": manifest.model_id,
            "model_version": manifest.model_version,
            "artifact_sha256": manifest.artifact_sha256,
            "calibration_version": manifest.calibration_version,
            "cost_model_version": manifest.cost_model_version,
            "available_at_utc": prediction.available_at_utc.isoformat(),
            "proposal_id": None,
            "reasons": reasons,
        }
        decision_id = hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return Layer3Decision(
            decision_id=decision_id,
            symbol=prediction.symbol,
            source_assessment_id=prediction.source_assessment_id,
            layer2_decision_id=prediction.layer2_decision_id,
            feature_vector_id=prediction.feature_vector_id,
            model_id=manifest.model_id,
            model_version=manifest.model_version,
            artifact_sha256=manifest.artifact_sha256,
            calibration_version=manifest.calibration_version,
            cost_model_version=manifest.cost_model_version,
            reference_time_utc=prediction.reference_time_utc,
            available_at_utc=prediction.available_at_utc,
            status=Layer3DecisionStatus.ABSTAINED,
            proposal=None,
            reasons=reasons,
        )
    return decision
