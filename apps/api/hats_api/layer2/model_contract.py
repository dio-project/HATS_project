"""Canonical model-input contract for the Layer 2 1H phase classifier."""
from __future__ import annotations

from hats_api.features import (
    FEATURE_SCHEMA_VERSION,
    FEATURE_SET_VERSION,
    LAYER_FEATURES,
)
from hats_api.inference import ModelInputContract

PHASE_FEATURES = LAYER_FEATURES["layer2_phase"]


def build_phase_model_contract(
    *,
    model_id: str,
    model_version: str,
    maximum_snapshot_age_seconds: int,
    feature_set_version: str = FEATURE_SET_VERSION,
) -> ModelInputContract:
    """Build the fixed-schema serving contract; freshness remains deployment config."""
    return ModelInputContract(
        layer="layer2_phase",
        model_id=model_id,
        model_version=model_version,
        feature_set_version=feature_set_version,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        required_features=PHASE_FEATURES,
        minimum_input_count=50,
        maximum_snapshot_age_seconds=maximum_snapshot_age_seconds,
    )
