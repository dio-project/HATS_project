"""Durable Layer 3 inference orchestration without broker side effects."""
from __future__ import annotations

from dataclasses import dataclass

from hats_api.layer3.contracts import (
    Layer3Decision,
    Layer3DecisionPolicy,
    Layer3EntryContext,
    Layer3FeatureVector,
)
from hats_api.layer3.feature_persistence import Layer3FeatureVectorStore
from hats_api.layer3.inference import Layer3Predictor, infer_layer3_proposal
from hats_api.layer3.persistence import Layer3DecisionStore


class Layer3InferenceServiceError(RuntimeError):
    """Layer 3 feature/decision persistence or provenance failure."""


@dataclass(frozen=True, slots=True)
class Layer3InferenceResult:
    features: Layer3FeatureVector
    decision: Layer3Decision
    feature_persistence_status: str
    decision_persistence_status: str


class Layer3InferenceService:
    """Persist the exact feature vector and decision before downstream consumption."""

    def __init__(
        self,
        *,
        predictor: Layer3Predictor,
        policy: Layer3DecisionPolicy,
        feature_store: Layer3FeatureVectorStore,
        decision_store: Layer3DecisionStore,
    ) -> None:
        if not isinstance(policy, Layer3DecisionPolicy):
            raise TypeError("policy must be a Layer3DecisionPolicy")
        if not isinstance(feature_store, Layer3FeatureVectorStore):
            raise TypeError("feature_store must be a Layer3FeatureVectorStore")
        if not isinstance(decision_store, Layer3DecisionStore):
            raise TypeError("decision_store must be a Layer3DecisionStore")
        self.predictor = predictor
        self.policy = policy
        self.feature_store = feature_store
        self.decision_store = decision_store

    def process(
        self,
        context: Layer3EntryContext,
        *,
        allow_shadow: bool = False,
    ) -> Layer3InferenceResult:
        from hats_api.layer3.features import build_layer3_feature_vector

        features = build_layer3_feature_vector(context)
        feature_status = self.feature_store.persist(features)
        decision = infer_layer3_proposal(
            context,
            predictor=self.predictor,
            policy=self.policy,
            allow_shadow=allow_shadow,
        )
        if decision.feature_vector_id != features.vector_id:
            raise Layer3InferenceServiceError(
                "inference feature vector differs from the persisted feature snapshot"
            )
        decision_status = self.decision_store.persist(decision)
        return Layer3InferenceResult(
            features=features,
            decision=decision,
            feature_persistence_status=feature_status,
            decision_persistence_status=decision_status,
        )
