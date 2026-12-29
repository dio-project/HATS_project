"""Chronological, probability-aware evaluation for Layer 2 phase models."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, localcontext
from itertools import pairwise
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, model_validator

from hats_api.layer2.contracts import (
    Layer2PhaseLabel,
    Layer2PhasePrediction,
    MarketPhase,
)


class Layer2EvaluationError(ValueError):
    """Invalid model evaluation inputs."""


class Layer2EvaluationSample(BaseModel):
    """One out-of-sample prediction paired with its future outcome label."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prediction: Layer2PhasePrediction
    label: Layer2PhaseLabel

    @model_validator(mode="after")
    def validate_alignment(self) -> Layer2EvaluationSample:
        if (
            self.prediction.symbol != self.label.symbol
            or self.prediction.source_assessment_id != self.label.source_assessment_id
            or self.prediction.reference_time_utc != self.label.reference_time_utc
        ):
            raise ValueError("prediction and outcome label identities must match")
        if self.prediction.available_at_utc > self.label.target_end_time_utc:
            raise ValueError("prediction must be available before the label target window ends")
        return self


@dataclass(frozen=True, slots=True)
class Layer2PhaseMetrics:
    support: int
    predicted_count: int
    precision: Decimal
    recall: Decimal
    f1: Decimal


@dataclass(frozen=True, slots=True)
class Layer2EvaluationReport:
    symbol: str
    model_id: str
    model_version: str
    artifact_sha256: str
    label_method: str
    label_version: str
    label_policy_digest: str
    target_window_bars: int
    sample_count: int
    accuracy: Decimal
    macro_f1: Decimal
    balanced_accuracy: Decimal
    multiclass_brier_score: Decimal
    log_loss: Decimal
    expected_calibration_error: Decimal
    per_phase: Mapping[MarketPhase, Layer2PhaseMetrics]
    confusion_matrix: Mapping[MarketPhase, Mapping[MarketPhase, int]]

    def __post_init__(self) -> None:
        object.__setattr__(self, "per_phase", MappingProxyType(dict(self.per_phase)))
        object.__setattr__(
            self,
            "confusion_matrix",
            MappingProxyType(
                {
                    actual: MappingProxyType(dict(predicted))
                    for actual, predicted in self.confusion_matrix.items()
                }
            ),
        )


def evaluate_layer2_predictions(
    samples: Sequence[Layer2EvaluationSample],
    *,
    calibration_bins: int,
) -> Layer2EvaluationReport:
    """Calculate classification, proper-scoring, and calibration metrics.

    This report measures phase prediction quality only. It is not a profitability
    report and must be paired with downstream execution-aware net expectancy
    analysis before a model can be promoted.
    """
    history = tuple(samples)
    if not history:
        raise Layer2EvaluationError("evaluation samples must not be empty")
    if any(not isinstance(item, Layer2EvaluationSample) for item in history):
        raise TypeError("samples must contain Layer2EvaluationSample instances")
    if isinstance(calibration_bins, bool) or not isinstance(calibration_bins, int):
        raise Layer2EvaluationError("calibration_bins must be an integer")
    if not 2 <= calibration_bins <= 100:
        raise Layer2EvaluationError("calibration_bins must be between 2 and 100")

    first = history[0]
    identity = (
        first.prediction.symbol,
        first.prediction.model_id,
        first.prediction.model_version,
        first.prediction.artifact_sha256,
        first.label.method,
        first.label.version,
        first.label.label_policy_digest,
        first.label.target_window_bars,
    )
    for item in history:
        current = (
            item.prediction.symbol,
            item.prediction.model_id,
            item.prediction.model_version,
            item.prediction.artifact_sha256,
            item.label.method,
            item.label.version,
            item.label.label_policy_digest,
            item.label.target_window_bars,
        )
        if current != identity:
            raise Layer2EvaluationError(
                "evaluation must use one symbol, model artifact, and label version"
            )
    references = tuple(item.label.reference_time_utc for item in history)
    if any(current <= previous for previous, current in pairwise(references)):
        raise Layer2EvaluationError("evaluation samples must be strictly chronological")

    phases = tuple(MarketPhase)
    confusion = {
        actual: {predicted: 0 for predicted in phases}
        for actual in phases
    }
    confidences: list[Decimal] = []
    correct_flags: list[bool] = []
    brier_total = Decimal(0)
    log_loss_total = Decimal(0)
    epsilon = Decimal("1e-15")

    with localcontext() as context:
        context.prec = 28
        for item in history:
            probabilities = item.prediction.probabilities
            predicted = max(phases, key=lambda phase: probabilities[phase])
            actual = item.label.phase
            confidence = probabilities[predicted]
            correct = predicted is actual
            confusion[actual][predicted] += 1
            confidences.append(confidence)
            correct_flags.append(correct)
            brier_total += sum(
                (
                    probabilities[phase]
                    - (Decimal(1) if phase is actual else Decimal(0))
                ) ** 2
                for phase in phases
            )
            log_loss_total -= max(probabilities[actual], epsilon).ln()

        count = Decimal(len(history))
        accuracy = Decimal(sum(correct_flags)) / count
        brier_score = brier_total / count
        log_loss = log_loss_total / count

        per_phase: dict[MarketPhase, Layer2PhaseMetrics] = {}
        supported_recalls: list[Decimal] = []
        supported_f1: list[Decimal] = []
        for phase in phases:
            support = sum(confusion[phase].values())
            predicted_count = sum(confusion[actual][phase] for actual in phases)
            true_positive = confusion[phase][phase]
            precision = (
                Decimal(true_positive) / Decimal(predicted_count)
                if predicted_count
                else Decimal(0)
            )
            recall = (
                Decimal(true_positive) / Decimal(support)
                if support
                else Decimal(0)
            )
            f1 = (
                Decimal(2) * precision * recall / (precision + recall)
                if precision + recall
                else Decimal(0)
            )
            per_phase[phase] = Layer2PhaseMetrics(
                support=support,
                predicted_count=predicted_count,
                precision=precision,
                recall=recall,
                f1=f1,
            )
            if support:
                supported_recalls.append(recall)
                supported_f1.append(f1)

        macro_f1 = sum(supported_f1, Decimal(0)) / Decimal(len(supported_f1))
        balanced_accuracy = sum(supported_recalls, Decimal(0)) / Decimal(
            len(supported_recalls)
        )

        bin_counts = [0] * calibration_bins
        bin_confidence = [Decimal(0)] * calibration_bins
        bin_accuracy = [Decimal(0)] * calibration_bins
        for confidence, correct in zip(confidences, correct_flags, strict=True):
            bin_index = min(int(confidence * calibration_bins), calibration_bins - 1)
            bin_counts[bin_index] += 1
            bin_confidence[bin_index] += confidence
            bin_accuracy[bin_index] += Decimal(1) if correct else Decimal(0)
        ece = Decimal(0)
        for index, bin_count in enumerate(bin_counts):
            if bin_count:
                average_confidence = bin_confidence[index] / Decimal(bin_count)
                average_accuracy = bin_accuracy[index] / Decimal(bin_count)
                ece += (
                    Decimal(bin_count) / count
                    * abs(average_confidence - average_accuracy)
                )

    return Layer2EvaluationReport(
        symbol=identity[0],
        model_id=identity[1],
        model_version=identity[2],
        artifact_sha256=identity[3],
        label_method=identity[4],
        label_version=identity[5],
        label_policy_digest=identity[6],
        target_window_bars=identity[7],
        sample_count=len(history),
        accuracy=accuracy,
        macro_f1=macro_f1,
        balanced_accuracy=balanced_accuracy,
        multiclass_brier_score=brier_score,
        log_loss=log_loss,
        expected_calibration_error=ece,
        per_phase=per_phase,
        confusion_matrix=confusion,
    )
