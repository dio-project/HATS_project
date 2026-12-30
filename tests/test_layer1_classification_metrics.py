import pytest

from hats_api.layer1.classification_metrics import (
    ClassificationEvaluationError,
    evaluate_multiclass_predictions,
)


def test_multiclass_metrics_include_classwise_scores_logloss_brier_and_calibration():
    result = evaluate_multiclass_predictions(
        ("bullish", "bullish", "bearish", "neutral"),
        (
            {"bullish": 0.8, "bearish": 0.1, "neutral": 0.1},
            {"bullish": 0.2, "bearish": 0.7, "neutral": 0.1},
            {"bullish": 0.1, "bearish": 0.8, "neutral": 0.1},
            {"bullish": 0.2, "bearish": 0.2, "neutral": 0.6},
        ),
        classes=("bullish", "bearish", "neutral"),
    )
    assert result.confusion_matrix == ((1, 1, 0), (0, 1, 0), (0, 0, 1))
    assert result.per_class["bullish"].support == 2
    assert result.per_class["bullish"].recall == 0.5
    assert result.balanced_accuracy == pytest.approx(5 / 6)
    assert result.macro_f1 == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    assert result.multiclass_log_loss > 0
    assert result.multiclass_brier_score > 0
    assert 0 <= result.expected_calibration_error <= 1
    assert len(result.reliability_bins) == 10


def test_metrics_reject_invalid_probability_vectors_and_unknown_classes():
    with pytest.raises(ClassificationEvaluationError, match="sum to one"):
        evaluate_multiclass_predictions(
            ("yes",), ({"yes": 0.7, "no": 0.2},), classes=("yes", "no")
        )
    with pytest.raises(ClassificationEvaluationError, match="unknown true class"):
        evaluate_multiclass_predictions(
            ("maybe",), ({"yes": 0.5, "no": 0.5},), classes=("yes", "no")
        )


def test_absent_class_has_no_recall_and_does_not_break_macro_metrics():
    result = evaluate_multiclass_predictions(
        ("yes", "no"),
        ({"yes": 0.9, "no": 0.1, "unknown": 0.0}, {"yes": 0.2, "no": 0.8, "unknown": 0.0}),
        classes=("yes", "no", "unknown"),
    )
    assert result.per_class["unknown"].support == 0
    assert result.per_class["unknown"].recall is None
