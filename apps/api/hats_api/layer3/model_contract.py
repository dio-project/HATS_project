"""Canonical 1H feature contract for Layer 3 limit-entry inference."""
from __future__ import annotations

from hats_api.features import (
    FEATURE_SCHEMA_VERSION,
    FEATURE_SET_VERSION,
    LAYER_FEATURES,
)
from hats_api.inference import ModelInputContract

ENTRY_FEATURES = LAYER_FEATURES["layer3_entry"]


def build_layer3_model_contract(
    *,
    model_id: str,
    model_version: str,
    maximum_snapshot_age_seconds: int,
    feature_set_version: str = FEATURE_SET_VERSION,
) -> ModelInputContract:
    return ModelInputContract(
        layer="layer3_entry",
        model_id=model_id,
        model_version=model_version,
        feature_set_version=feature_set_version,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        required_features=ENTRY_FEATURES,
        minimum_input_count=50,
        maximum_snapshot_age_seconds=maximum_snapshot_age_seconds,
    )
