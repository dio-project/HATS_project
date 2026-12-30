from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.training_dataset import (
    FeatureSnapshot,
    LabelSnapshot,
    TrainingDatasetError,
    build_training_examples,
    write_training_csv,
    write_training_parquet,
)

T0 = datetime(2026, 1, 5, 10, 0, tzinfo=UTC)
LABEL_CLASSES = {"y1": ("bullish", "bearish"), "y2": ("stable", "unstable")}


def build():
    features = (
        FeatureSnapshot("eurusd", T0, "feature-v1", {"f1": Decimal("1.2"), "f2": 2}),
        FeatureSnapshot("GBPUSD", T0, "feature-v1", {"f1": Decimal("1.3"), "f2": 3}),
    )
    labels = (
        LabelSnapshot("EURUSD", T0, T0 + timedelta(hours=3), "label-v1", {"y1": "bullish", "y2": "stable"}),
        LabelSnapshot("GBPUSD", T0, T0 + timedelta(hours=3), "label-v1", {"y1": "bearish", "y2": "unstable"}),
    )
    return features, labels


def test_dataset_builder_joins_by_symbol_and_reference_time_and_exports_csv(tmp_path):
    features, labels = build()
    rows = build_training_examples(
        features, labels, expected_feature_schema_version="feature-v1",
        expected_label_schema_version="label-v1", expected_feature_ids=("f1", "f2"),
        expected_label_ids=("y1", "y2"), expected_label_classes=LABEL_CLASSES,
    )
    assert len(rows) == 2
    path = write_training_csv(rows, tmp_path / "dataset.csv", feature_ids=("f1", "f2"), label_ids=("y1", "y2"))
    text = path.read_text(encoding="utf-8")
    assert "EURUSD" in text and "GBPUSD" in text
    assert "label_available_at_utc" in text


def test_dataset_builder_rejects_schema_mismatch_duplicate_and_non_finite_values():
    features, labels = build()
    with pytest.raises(TrainingDatasetError, match="exact feature schema"):
        build_training_examples(
            (FeatureSnapshot("EURUSD", T0, "feature-v1", {"f1": 1}),), labels[:1],
            expected_feature_schema_version="feature-v1", expected_label_schema_version="label-v1",
            expected_feature_ids=("f1", "f2"), expected_label_ids=("y1", "y2"), expected_label_classes=LABEL_CLASSES,
        )
    with pytest.raises(TrainingDatasetError, match="duplicate feature"):
        build_training_examples(
            (features[0], features[0]), labels[:1],
            expected_feature_schema_version="feature-v1", expected_label_schema_version="label-v1",
            expected_feature_ids=("f1", "f2"), expected_label_ids=("y1", "y2"), expected_label_classes=LABEL_CLASSES,
        )
    with pytest.raises(TrainingDatasetError, match="finite"):
        build_training_examples(
            (FeatureSnapshot("EURUSD", T0, "feature-v1", {"f1": "NaN", "f2": 2}),), labels[:1],
            expected_feature_schema_version="feature-v1", expected_label_schema_version="label-v1",
            expected_feature_ids=("f1", "f2"), expected_label_ids=("y1", "y2"), expected_label_classes=LABEL_CLASSES,
        )


def test_forward_label_must_be_available_after_reference():
    features, _labels = build()
    invalid = LabelSnapshot("EURUSD", T0, T0, "label-v1", {"y1": "bullish", "y2": "stable"})
    with pytest.raises(TrainingDatasetError, match="after its reference"):
        build_training_examples(
            features[:1], (invalid,), expected_feature_schema_version="feature-v1",
            expected_label_schema_version="label-v1", expected_feature_ids=("f1", "f2"),
            expected_label_ids=("y1", "y2"), expected_label_classes=LABEL_CLASSES,
        )



def test_dataset_builder_rejects_class_values_outside_target_vocabulary():
    features, _labels = build()
    invalid = LabelSnapshot(
        "EURUSD", T0, T0 + timedelta(hours=3), "label-v1",
        {"y1": "sideways", "y2": "stable"},
    )
    with pytest.raises(TrainingDatasetError, match="unsupported class"):
        build_training_examples(
            features[:1], (invalid,),
            expected_feature_schema_version="feature-v1",
            expected_label_schema_version="label-v1",
            expected_feature_ids=("f1", "f2"),
            expected_label_ids=("y1", "y2"),
            expected_label_classes=LABEL_CLASSES,
        )



def test_parquet_export_is_deterministic_and_embeds_schema_metadata(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    features, labels = build()
    examples = build_training_examples(
        features, labels,
        expected_feature_schema_version="feature-v1",
        expected_label_schema_version="label-v1",
        expected_feature_ids=("f1", "f2"),
        expected_label_ids=("y1", "y2"),
        expected_label_classes=LABEL_CLASSES,
    )
    destination = write_training_parquet(
        examples, tmp_path / "training.parquet",
        feature_ids=("f1", "f2"),
        label_ids=("y1", "y2"),
    )
    table = pq.read_table(destination)
    assert table.num_rows == len(examples)
    assert table.schema.metadata[b"hats.feature_schema_version"] == b"feature-v1"
    assert table.schema.metadata[b"hats.label_schema_version"] == b"label-v1"
