"""Calibrated Layer 2 phase publication with conservative hysteresis."""
from __future__ import annotations

import hashlib
import json
from decimal import Decimal, localcontext

from hats_api.layer2.contracts import (
    Layer2DecisionPolicy,
    Layer2FeatureVector,
    Layer2PhaseDecision,
    Layer2PhasePrediction,
    MarketPhase,
    PhaseDecisionStatus,
)


class Layer2DecisionError(ValueError):
    """Phase prediction and feature provenance do not satisfy the decision contract."""


def layer2_decision_policy_digest(policy: Layer2DecisionPolicy) -> str:
    """Return the canonical digest of all phase-publication thresholds."""
    if not isinstance(policy, Layer2DecisionPolicy):
        raise TypeError("policy must be a Layer2DecisionPolicy")
    serialized = json.dumps(
        policy.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _entropy(probabilities: dict[MarketPhase, Decimal]) -> Decimal:
    with localcontext() as context:
        context.prec = 28
        result = Decimal(0)
        for probability in probabilities.values():
            if probability > 0:
                result -= probability * probability.ln()
        normalized = result / Decimal(len(probabilities)).ln()
        return min(Decimal(1), max(Decimal(0), normalized))


def decide_market_phase(
    prediction: Layer2PhasePrediction,
    *,
    features: Layer2FeatureVector,
    policy: Layer2DecisionPolicy,
    previous_published_phase: MarketPhase | None = None,
    previous_decision_id: str | None = None,
) -> Layer2PhaseDecision:
    """Publish a phase only when provenance, model health, and uncertainty pass.

    Hysteresis can retain a previous phase at exit thresholds. It cannot turn an
    unhealthy, uncalibrated, shifted, or high-disagreement prediction into a
    published phase. The output is descriptive context, never trade permission.
    """
    if not isinstance(prediction, Layer2PhasePrediction):
        raise TypeError("prediction must be a Layer2PhasePrediction")
    if not isinstance(features, Layer2FeatureVector):
        raise TypeError("features must be a Layer2FeatureVector")
    if not isinstance(policy, Layer2DecisionPolicy):
        raise TypeError("policy must be a Layer2DecisionPolicy")
    if previous_published_phase is not None and not isinstance(
        previous_published_phase, MarketPhase
    ):
        raise TypeError("previous_published_phase must be a MarketPhase or None")
    if previous_decision_id is not None and (
        not isinstance(previous_decision_id, str)
        or len(previous_decision_id) != 64
        or any(character not in "0123456789abcdef" for character in previous_decision_id)
    ):
        raise ValueError("previous_decision_id must be a SHA-256 hex digest or None")
    if previous_published_phase is None and previous_decision_id is not None:
        raise ValueError("previous_decision_id requires a previous published phase")

    if (
        prediction.symbol != features.symbol
        or prediction.source_assessment_id != features.source_assessment_id
        or prediction.feature_vector_id != features.vector_id
        or prediction.reference_time_utc != features.reference_time_utc
    ):
        raise Layer2DecisionError("prediction provenance does not match its feature vector")
    if prediction.available_at_utc < features.available_at_utc:
        raise Layer2DecisionError("prediction cannot predate feature availability")

    probabilities = dict(prediction.probabilities)
    ordered = sorted(probabilities.values(), reverse=True)
    confidence = ordered[0]
    margin = ordered[0] - ordered[1]
    entropy = _entropy(probabilities)
    candidate = max(MarketPhase, key=lambda phase: probabilities[phase])
    reasons: list[str] = []

    if not prediction.model_healthy:
        reasons.append("model_unhealthy")
    if not prediction.calibration_version.strip():
        reasons.append("calibration_missing")
    if prediction.distribution_shift_detected:
        reasons.append("distribution_shift_detected")
    if prediction.model_disagreement > policy.max_model_disagreement:
        reasons.append("model_disagreement_exceeded")

    published: MarketPhase | None = None
    if not reasons and previous_published_phase not in (None, MarketPhase.UNRESOLVED):
        previous_probability = probabilities[previous_published_phase]
        other_maximum = max(
            value for phase, value in probabilities.items()
            if phase is not previous_published_phase
        )
        previous_margin = previous_probability - other_maximum
        if (
            previous_probability >= policy.exit_min_confidence
            and previous_margin >= policy.exit_min_margin
            and entropy <= policy.exit_max_entropy
        ):
            published = previous_published_phase
            reasons.append("hysteresis_retained_previous_phase")

    if not reasons:
        if candidate is MarketPhase.UNRESOLVED:
            reasons.append("candidate_unresolved")
        else:
            if confidence < policy.entry_min_confidence:
                reasons.append("low_confidence")
            if margin < policy.entry_min_margin:
                reasons.append("low_margin")
            if entropy > policy.entry_max_entropy:
                reasons.append("high_entropy")
            if not reasons:
                published = candidate

    status = (
        PhaseDecisionStatus.PUBLISHED
        if published is not None
        else PhaseDecisionStatus.ABSTAINED
    )
    policy_digest = layer2_decision_policy_digest(policy)
    payload = {
        "source_assessment_id": prediction.source_assessment_id,
        "feature_vector_id": prediction.feature_vector_id,
        "model_id": prediction.model_id,
        "model_version": prediction.model_version,
        "artifact_sha256": prediction.artifact_sha256,
        "calibration_version": prediction.calibration_version,
        "decision_policy_digest": policy_digest,
        "previous_decision_id": previous_decision_id,
        "previous_published_phase": (
            previous_published_phase.value
            if previous_published_phase is not None
            else None
        ),
        "reference_time_utc": prediction.reference_time_utc.isoformat(),
        "available_at_utc": prediction.available_at_utc.isoformat(),
        "published_phase": published.value if published is not None else None,
        "candidate_phase": candidate.value,
        "probabilities": {
            phase.value: format(probabilities[phase], "f") for phase in MarketPhase
        },
        "model_disagreement": format(prediction.model_disagreement, "f"),
        "model_healthy": prediction.model_healthy,
        "distribution_shift_detected": prediction.distribution_shift_detected,
        "reasons": reasons,
    }
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    decision_id = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return Layer2PhaseDecision(
        decision_id=decision_id,
        symbol=prediction.symbol,
        source_assessment_id=prediction.source_assessment_id,
        feature_vector_id=prediction.feature_vector_id,
        reference_time_utc=prediction.reference_time_utc,
        available_at_utc=prediction.available_at_utc,
        model_id=prediction.model_id,
        model_version=prediction.model_version,
        artifact_sha256=prediction.artifact_sha256,
        calibration_version=prediction.calibration_version,
        decision_policy_digest=policy_digest,
        probabilities=probabilities,
        model_healthy=prediction.model_healthy,
        distribution_shift_detected=prediction.distribution_shift_detected,
        previous_decision_id=previous_decision_id,
        previous_published_phase=previous_published_phase,
        candidate_phase=candidate,
        published_phase=published,
        status=status,
        confidence=confidence,
        margin=margin,
        normalized_entropy=entropy,
        model_disagreement=prediction.model_disagreement,
        reasons=tuple(reasons),
    )
