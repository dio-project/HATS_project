"""Model-adapter boundary for calibrated Layer 2 phase inference."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from typing import Protocol

from hats_api.inference import ValidatedModelInput
from hats_api.layer1.contracts import Layer1Assessment
from hats_api.layer2.classification import PhaseDecisionPolicy, classify_phase
from hats_api.layer2.contracts import Layer2PhasePrediction


class PhaseModelAdapter(Protocol):
    """Small adapter contract implemented by the selected model runtime."""

    @property
    def model_id(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    @property
    def artifact_sha256(self) -> str: ...

    @property
    def approved(self) -> bool: ...

    def predict_calibrated_proba(
        self,
        features: Mapping[str, Decimal],
    ) -> Mapping[str, Decimal]:
        """Return calibrated probabilities for all five MarketPhase labels."""
        ...


class PhaseInferenceError(RuntimeError):
    """Raised when the model adapter fails its inference contract."""


class Layer2InferenceService:
    """Validate adapter identity and publish a conservative phase assessment."""

    def __init__(
        self,
        adapter: PhaseModelAdapter,
        policy: PhaseDecisionPolicy,
    ) -> None:
        if not isinstance(policy, PhaseDecisionPolicy):
            raise TypeError("policy must be PhaseDecisionPolicy")
        for attribute in (
            "model_id",
            "model_version",
            "artifact_sha256",
            "approved",
            "predict_calibrated_proba",
        ):
            if not hasattr(adapter, attribute):
                raise TypeError(f"adapter must implement {attribute}")
        if adapter.approved is not True:
            raise PhaseInferenceError("phase model artifact is not approved for inference")
        self.adapter = adapter
        self.policy = policy

    def predict(
        self,
        model_input: ValidatedModelInput,
        *,
        layer1_assessment: Layer1Assessment,
        available_at_utc: datetime | None = None,
    ) -> Layer2PhasePrediction:
        if model_input.model_id != self.adapter.model_id:
            raise PhaseInferenceError("validated model input does not match adapter model_id")
        if model_input.model_version != self.adapter.model_version:
            raise PhaseInferenceError("validated model input does not match adapter model_version")
        try:
            probabilities = self.adapter.predict_calibrated_proba(model_input.features)
        except Exception as exc:
            raise PhaseInferenceError("phase model adapter inference failed") from exc
        try:
            return classify_phase(
                model_input,
                probabilities=probabilities,
                layer1_assessment=layer1_assessment,
                model_artifact_sha256=self.adapter.artifact_sha256,
                policy=self.policy,
                available_at_utc=available_at_utc,
            )
        except (TypeError, ValueError) as exc:
            raise PhaseInferenceError("phase model returned an invalid prediction") from exc
