"""Strict feature/label joins and portable CSV export for Layer 1 research."""
from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from math import isfinite
from pathlib import Path


class TrainingDatasetError(ValueError):
    """Raised when feature and target observations cannot be joined safely."""


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise TrainingDatasetError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class FeatureSnapshot:
    symbol: str
    reference_time_utc: datetime
    feature_schema_version: str
    features: Mapping[str, Decimal | int | str]


@dataclass(frozen=True, slots=True)
class LabelSnapshot:
    symbol: str
    reference_time_utc: datetime
    label_available_at_utc: datetime
    label_schema_version: str
    labels: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class TrainingExample:
    symbol: str
    reference_time_utc: datetime
    label_available_at_utc: datetime
    feature_schema_version: str
    label_schema_version: str
    features: Mapping[str, Decimal | int | str]
    labels: Mapping[str, str]


def _numeric(value: Decimal | int | str, feature_id: str) -> float:
    if isinstance(value, bool):
        raise TrainingDatasetError(f"{feature_id} cannot be boolean")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TrainingDatasetError(f"{feature_id} must be numeric") from exc
    if not isfinite(result):
        raise TrainingDatasetError(f"{feature_id} must be finite")
    return result


def build_training_examples(
    features: Sequence[FeatureSnapshot],
    labels: Sequence[LabelSnapshot],
    *,
    expected_feature_schema_version: str,
    expected_label_schema_version: str,
    expected_feature_ids: Sequence[str],
    expected_label_ids: Sequence[str],
    expected_label_classes: Mapping[str, Sequence[str]],
) -> tuple[TrainingExample, ...]:
    """Inner-join exact symbol/reference keys and reject incomplete or leaking rows."""
    feature_schema = tuple(expected_feature_ids)
    label_schema = tuple(expected_label_ids)
    if not feature_schema or len(set(feature_schema)) != len(feature_schema):
        raise TrainingDatasetError("expected_feature_ids must be non-empty and unique")
    if not label_schema or len(set(label_schema)) != len(label_schema):
        raise TrainingDatasetError("expected_label_ids must be non-empty and unique")
    if set(expected_label_classes) != set(label_schema):
        raise TrainingDatasetError("expected_label_classes must define every target column exactly")
    feature_index: dict[tuple[str, datetime], FeatureSnapshot] = {}
    label_index: dict[tuple[str, datetime], LabelSnapshot] = {}
    for item in features:
        symbol = item.symbol.strip().upper()
        if not symbol:
            raise TrainingDatasetError("feature symbol must not be empty")
        key = (symbol, _utc(item.reference_time_utc, "feature reference time"))
        if key in feature_index:
            raise TrainingDatasetError("duplicate feature snapshot key")
        if item.feature_schema_version != expected_feature_schema_version:
            raise TrainingDatasetError("feature schema version mismatch")
        if set(item.features) != set(feature_schema):
            raise TrainingDatasetError("feature snapshot does not match exact feature schema")
        for feature_id in feature_schema:
            _numeric(item.features[feature_id], feature_id)
        feature_index[key] = item
    for item in labels:
        symbol = item.symbol.strip().upper()
        if not symbol:
            raise TrainingDatasetError("label symbol must not be empty")
        reference = _utc(item.reference_time_utc, "label reference time")
        available = _utc(item.label_available_at_utc, "label availability")
        if available <= reference:
            raise TrainingDatasetError("forward label must become available after its reference time")
        key = (symbol, reference)
        if key in label_index:
            raise TrainingDatasetError("duplicate label snapshot key")
        if item.label_schema_version != expected_label_schema_version:
            raise TrainingDatasetError("label schema version mismatch")
        if set(item.labels) != set(label_schema):
            raise TrainingDatasetError("label snapshot does not match exact label schema")
        for label_id, value in item.labels.items():
            if not isinstance(value, str) or value not in expected_label_classes[label_id]:
                raise TrainingDatasetError(f"label {label_id} has an unsupported class value")
        label_index[key] = item
    examples: list[TrainingExample] = []
    for key in sorted(feature_index):
        feature = feature_index[key]
        label = label_index.get(key)
        if label is not None:
            examples.append(TrainingExample(
                symbol=key[0], reference_time_utc=key[1],
                label_available_at_utc=label.label_available_at_utc,
                feature_schema_version=feature.feature_schema_version,
                label_schema_version=label.label_schema_version,
                features=dict(feature.features), labels=dict(label.labels),
            ))
    if not examples:
        raise TrainingDatasetError("no matching feature/label observations")
    return tuple(examples)


def write_training_csv(
    examples: Sequence[TrainingExample],
    destination: str | Path,
    *,
    feature_ids: Sequence[str],
    label_ids: Sequence[str],
) -> Path:
    """Write deterministic UTF-8 CSV with metadata and exact feature/label columns."""
    rows = tuple(examples)
    feature_columns = tuple(feature_ids)
    label_columns = tuple(label_ids)
    if not rows:
        raise TrainingDatasetError("cannot export an empty dataset")
    if len(set(feature_columns)) != len(feature_columns) or len(set(label_columns)) != len(label_columns):
        raise TrainingDatasetError("CSV column identifiers must be unique")
    if set(feature_columns) & set(label_columns):
        raise TrainingDatasetError("feature and label column identifiers must not overlap")
    for row in rows:
        if set(row.features) != set(feature_columns) or set(row.labels) != set(label_columns):
            raise TrainingDatasetError("all rows must match exact export schema")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("symbol", "reference_time_utc", "label_available_at_utc", "feature_schema_version", "label_schema_version", *feature_columns, *label_columns)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        for row in sorted(rows, key=lambda item: (item.reference_time_utc, item.symbol)):
            record = {
                "symbol": row.symbol,
                "reference_time_utc": _utc(row.reference_time_utc, "reference").isoformat(),
                "label_available_at_utc": _utc(row.label_available_at_utc, "label availability").isoformat(),
                "feature_schema_version": row.feature_schema_version,
                "label_schema_version": row.label_schema_version,
            }
            record.update({key: str(row.features[key]) for key in feature_columns})
            record.update({key: row.labels[key] for key in label_columns})
            writer.writerow(record)
    return path



def write_training_parquet(
    examples: Sequence[TrainingExample],
    destination: str | Path,
    *,
    feature_ids: Sequence[str],
    label_ids: Sequence[str],
) -> Path:
    """Write a deterministic, compressed Parquet dataset using optional PyArrow."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise TrainingDatasetError(
            "Parquet export requires the optional 'ml' dependencies (pyarrow)"
        ) from exc
    rows = tuple(examples)
    feature_columns = tuple(feature_ids)
    label_columns = tuple(label_ids)
    if not rows:
        raise TrainingDatasetError("cannot export an empty dataset")
    if (
        not feature_columns
        or not label_columns
        or len(set(feature_columns)) != len(feature_columns)
        or len(set(label_columns)) != len(label_columns)
    ):
        raise TrainingDatasetError("Parquet feature and label columns must be non-empty and unique")
    if set(feature_columns) & set(label_columns):
        raise TrainingDatasetError("feature and label column identifiers must not overlap")
    feature_versions = {row.feature_schema_version for row in rows}
    label_versions = {row.label_schema_version for row in rows}
    if len(feature_versions) != 1 or len(label_versions) != 1:
        raise TrainingDatasetError("Parquet export requires one feature and label schema version")
    records: list[dict[str, object]] = []
    for row in sorted(rows, key=lambda item: (item.reference_time_utc, item.symbol)):
        if set(row.features) != set(feature_columns) or set(row.labels) != set(label_columns):
            raise TrainingDatasetError("all rows must match exact Parquet export schema")
        record: dict[str, object] = {
            "symbol": row.symbol,
            "reference_time_utc": _utc(row.reference_time_utc, "reference"),
            "label_available_at_utc": _utc(row.label_available_at_utc, "label availability"),
            "feature_schema_version": row.feature_schema_version,
            "label_schema_version": row.label_schema_version,
        }
        record.update({key: _numeric(row.features[key], key) for key in feature_columns})
        record.update({key: row.labels[key] for key in label_columns})
        records.append(record)
    table = pa.Table.from_pylist(records)
    metadata = dict(table.schema.metadata or {})
    metadata.update({
        b"hats.feature_schema_version": next(iter(feature_versions)).encode(),
        b"hats.label_schema_version": next(iter(label_versions)).encode(),
        b"hats.row_count": str(len(records)).encode(),
        b"hats.sort_order": b"reference_time_utc,symbol",
    })
    table = table.replace_schema_metadata(metadata)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        path,
        compression="zstd",
        row_group_size=65_536,
        use_dictionary=["symbol", "feature_schema_version", "label_schema_version"],
    )
    return path
