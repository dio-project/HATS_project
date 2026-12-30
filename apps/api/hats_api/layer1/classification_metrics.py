"""Multiclass classification and probability-calibration metrics for Layer 1."""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence


class ClassificationEvaluationError(ValueError):
    """Raised when multiclass predictions are malformed or incomparable."""


@dataclass(frozen=True, slots=True)
class PerClassMetrics:
    support: int
    predicted_count: int
    precision: float
    recall: float | None
    f1: float | None


@dataclass(frozen=True, slots=True)
class ReliabilityBin:
    lower_bound: float
    upper_bound: float
    sample_count: int
    mean_confidence: float | None
    empirical_accuracy: float | None


@dataclass(frozen=True, slots=True)
class ClassificationMetrics:
    classes: tuple[str, ...]
    confusion_matrix: tuple[tuple[int, ...], ...]
    per_class: Mapping[str, PerClassMetrics]
    balanced_accuracy: float
    macro_f1: float
    multiclass_log_loss: float
    multiclass_brier_score: float
    expected_calibration_error: float
    reliability_bins: tuple[ReliabilityBin, ...]


def evaluate_multiclass_predictions(
    y_true: Sequence[str],
    probabilities: Sequence[Mapping[str, float]],
    *,
    classes: Sequence[str],
    reliability_bin_count: int = 10,
    probability_sum_tolerance: float = 1e-6,
    epsilon: float = 1e-15,
) -> ClassificationMetrics:
    """Evaluate calibrated multiclass probabilities without silently renormalizing."""
    labels = tuple(classes)
    if len(labels) < 2 or len(set(labels)) != len(labels) or any(not item for item in labels):
        raise ClassificationEvaluationError("classes must contain at least two unique non-empty labels")
    if len(y_true) == 0 or len(y_true) != len(probabilities):
        raise ClassificationEvaluationError("truth and probability arrays must have equal non-zero length")
    if isinstance(reliability_bin_count, bool) or not isinstance(reliability_bin_count, int) or reliability_bin_count < 2:
        raise ClassificationEvaluationError("reliability_bin_count must be an integer >= 2")
    if not math.isfinite(probability_sum_tolerance) or probability_sum_tolerance < 0:
        raise ClassificationEvaluationError("probability_sum_tolerance must be finite and non-negative")
    if not math.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ClassificationEvaluationError("epsilon must be within (0, 1)")

    index_by_label = {label: index for index, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    normalized_probabilities: list[tuple[float, ...]] = []
    losses: list[float] = []
    brier_scores: list[float] = []
    confidence_rows: list[tuple[float, bool]] = []

    for actual, probability_map in zip(y_true, probabilities):
        if actual not in index_by_label:
            raise ClassificationEvaluationError(f"unknown true class: {actual}")
        if set(probability_map) != set(labels):
            raise ClassificationEvaluationError("each probability mapping must contain exactly the declared classes")
        row: list[float] = []
        for label in labels:
            value = probability_map[label]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
                raise ClassificationEvaluationError("class probabilities must be finite values in [0, 1]")
            row.append(float(value))
        total = sum(row)
        if abs(total - 1.0) > probability_sum_tolerance:
            raise ClassificationEvaluationError("class probabilities must sum to one; implicit normalization is forbidden")
        predicted_index = max(range(len(labels)), key=row.__getitem__)
        actual_index = index_by_label[actual]
        matrix[actual_index][predicted_index] += 1
        probability_true = max(row[actual_index], epsilon)
        losses.append(-math.log(probability_true))
        brier_scores.append(sum(
            (row[index] - (1.0 if index == actual_index else 0.0)) ** 2
            for index in range(len(labels))
        ))
        confidence_rows.append((row[predicted_index], predicted_index == actual_index))
        normalized_probabilities.append(tuple(row))

    per_class: dict[str, PerClassMetrics] = {}
    recalls: list[float] = []
    f1_values: list[float] = []
    for index, label in enumerate(labels):
        support = sum(matrix[index])
        predicted_count = sum(matrix[row][index] for row in range(len(labels)))
        true_positive = matrix[index][index]
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / support if support else None
        f1 = 2 * precision * recall / (precision + recall) if recall is not None and precision + recall else (0.0 if recall is not None else None)
        per_class[label] = PerClassMetrics(
            support=support, predicted_count=predicted_count,
            precision=precision, recall=recall, f1=f1,
        )
        if recall is not None:
            recalls.append(recall)
            f1_values.append(f1 if f1 is not None else 0.0)

    bins: list[ReliabilityBin] = []
    ece = 0.0
    for bin_index in range(reliability_bin_count):
        lower = bin_index / reliability_bin_count
        upper = (bin_index + 1) / reliability_bin_count
        members = [
            (confidence, correct)
            for confidence, correct in confidence_rows
            if lower <= confidence < upper or (bin_index == reliability_bin_count - 1 and confidence == 1.0)
        ]
        if not members:
            bins.append(ReliabilityBin(lower, upper, 0, None, None))
            continue
        mean_confidence = sum(item[0] for item in members) / len(members)
        empirical_accuracy = sum(item[1] for item in members) / len(members)
        ece += len(members) / len(y_true) * abs(mean_confidence - empirical_accuracy)
        bins.append(ReliabilityBin(
            lower, upper, len(members), mean_confidence, empirical_accuracy,
        ))

    return ClassificationMetrics(
        classes=labels,
        confusion_matrix=tuple(tuple(row) for row in matrix),
        per_class=MappingProxyType(per_class),
        balanced_accuracy=sum(recalls) / len(recalls),
        macro_f1=sum(f1_values) / len(f1_values),
        multiclass_log_loss=sum(losses) / len(losses),
        multiclass_brier_score=sum(brier_scores) / len(brier_scores),
        expected_calibration_error=ece,
        reliability_bins=tuple(bins),
    )
