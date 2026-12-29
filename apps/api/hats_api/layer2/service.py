"""Idempotent Layer 2 feature projection, inference, and decision persistence."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from hats_api.layer1.persistence import Layer1AssessmentStore
from hats_api.layer2.contracts import Layer2DecisionPolicy, Layer2PhaseDecision
from hats_api.layer2.decision import layer2_decision_policy_digest
from hats_api.layer2.features import build_layer2_feature_vector
from hats_api.layer2.inference import Layer2Predictor, infer_market_phase
from hats_api.layer2.manifest import Layer2ModelState, validate_layer2_model_compatibility
from hats_api.layer2.manifest_store import Layer2ModelManifestStore
from hats_api.layer2.persistence import Layer2AssessmentNotFound, Layer2PhaseStore
from hats_api.layer2.feature_persistence import Layer2FeatureVectorStore


class Layer2ProcessingError(RuntimeError):
    """Layer 2 processing could not complete safely."""


class Layer2OutOfOrderAssessment(Layer2ProcessingError):
    """An older assessment arrived after a later decision for the same model/policy."""


class Layer2ProcessingStatus(StrEnum):
    MODEL_UNAVAILABLE = "model_unavailable"
    DECISION_STORED = "decision_stored"
    DECISION_EXISTING = "decision_existing"


@dataclass(frozen=True, slots=True)
class Layer2ProcessingResult:
    """Durable processing outcome; missing model output never becomes permission."""

    feature_vector_id: str
    feature_vector_status: str
    status: Layer2ProcessingStatus
    decision: Layer2PhaseDecision | None


class Layer2InferenceService:
    """Coordinate immutable Layer 1 input, Layer 2 inference, and persistence.

    The service contains no model implementation and no execution/risk logic.
    An absent predictor persists the causal feature vector but returns an
    explicit unavailable status; it never fabricates a phase decision.
    """

    def __init__(
        self,
        *,
        assessments: Layer1AssessmentStore,
        feature_vectors: Layer2FeatureVectorStore,
        decisions: Layer2PhaseStore,
        manifests: Layer2ModelManifestStore,
    ) -> None:
        if not isinstance(assessments, Layer1AssessmentStore):
            raise TypeError("assessments must be a Layer1AssessmentStore")
        if not isinstance(feature_vectors, Layer2FeatureVectorStore):
            raise TypeError("feature_vectors must be a Layer2FeatureVectorStore")
        if not isinstance(decisions, Layer2PhaseStore):
            raise TypeError("decisions must be a Layer2PhaseStore")
        if not isinstance(manifests, Layer2ModelManifestStore):
            raise TypeError("manifests must be a Layer2ModelManifestStore")
        self.assessments = assessments
        self.feature_vectors = feature_vectors
        self.decisions = decisions
        self.manifests = manifests

    def process(
        self,
        assessment_id: str,
        *,
        predictor: Layer2Predictor | None,
        policy: Layer2DecisionPolicy | None,
        allow_shadow: bool = False,
    ) -> Layer2ProcessingResult:
        if not isinstance(assessment_id, str) or not assessment_id.strip():
            raise ValueError("assessment_id must be a non-empty string")
        if not isinstance(allow_shadow, bool):
            raise TypeError("allow_shadow must be boolean")
        assessment = self.assessments.get_assessment(assessment_id.strip())
        if assessment is None:
            raise Layer2AssessmentNotFound(
                f"Layer 1 assessment {assessment_id.strip()} is not persisted"
            )

        features = build_layer2_feature_vector(assessment)
        feature_status = self.feature_vectors.persist(features)
        if predictor is None:
            return Layer2ProcessingResult(
                feature_vector_id=features.vector_id,
                feature_vector_status=feature_status,
                status=Layer2ProcessingStatus.MODEL_UNAVAILABLE,
                decision=None,
            )
        if not isinstance(policy, Layer2DecisionPolicy):
            raise TypeError("policy must be a Layer2DecisionPolicy when a predictor is configured")

        manifest = predictor.manifest
        validate_layer2_model_compatibility(
            manifest,
            features,
            allow_shadow=allow_shadow,
        )
        registered_manifest = self.manifests.get_current_version(
            model_id=manifest.model_id,
            model_version=manifest.model_version,
        )
        if (
            registered_manifest is None
            or registered_manifest.manifest_id != manifest.manifest_id
            or registered_manifest.artifact_sha256 != manifest.artifact_sha256
        ):
            raise Layer2ProcessingError(
                "predictor manifest is not the current registered model version"
            )
        if manifest.state is Layer2ModelState.APPROVED:
            approved_manifest = self.manifests.get_approved(model_id=manifest.model_id)
            if (
                approved_manifest is None
                or approved_manifest.manifest_id != manifest.manifest_id
            ):
                raise Layer2ProcessingError(
                    "only the currently registered approved model may publish phase decisions"
                )
        elif manifest.state is not Layer2ModelState.SHADOW or not allow_shadow:
            raise Layer2ProcessingError("model lifecycle state is not inference-eligible")
        policy_digest = layer2_decision_policy_digest(policy)
        existing = self.decisions.get_for_assessment(
            source_assessment_id=assessment.assessment_id,
            model_id=manifest.model_id,
            model_version=manifest.model_version,
            artifact_sha256=manifest.artifact_sha256,
            decision_policy_digest=policy_digest,
        )
        if existing is not None:
            if existing.feature_vector_id != features.vector_id:
                raise Layer2ProcessingError(
                    "stored decision references a different feature vector for the same assessment"
                )
            return Layer2ProcessingResult(
                feature_vector_id=features.vector_id,
                feature_vector_status=feature_status,
                status=Layer2ProcessingStatus.DECISION_EXISTING,
                decision=existing,
            )

        previous = self.decisions.get_latest_decision_for_model(
            symbol=assessment.symbol,
            model_id=manifest.model_id,
            model_version=manifest.model_version,
        )
        if (
            previous is not None
            and previous.reference_time_utc >= assessment.reference_time_utc
        ):
            raise Layer2OutOfOrderAssessment(
                "Layer 2 assessments must be processed in strictly increasing reference-time order"
            )
        if previous is not None and previous.artifact_sha256 != manifest.artifact_sha256:
            raise Layer2ProcessingError(
                "an immutable model version resolved to multiple artifact digests"
            )
        previous_phase = (
            previous.published_phase
            if previous is not None
            and previous.decision_policy_digest == policy_digest
            and previous.status.value == "published"
            else None
        )
        decision = infer_market_phase(
            features,
            predictor=predictor,
            policy=policy,
            previous_published_phase=previous_phase,
            previous_decision_id=(
                previous.decision_id if previous_phase is not None else None
            ),
            allow_shadow=allow_shadow,
        )
        decision_status = self.decisions.persist(decision)
        return Layer2ProcessingResult(
            feature_vector_id=features.vector_id,
            feature_vector_status=feature_status,
            status=(
                Layer2ProcessingStatus.DECISION_EXISTING
                if decision_status == "existing"
                else Layer2ProcessingStatus.DECISION_STORED
            ),
            decision=decision,
        )
