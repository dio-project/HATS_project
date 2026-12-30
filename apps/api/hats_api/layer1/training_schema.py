"""Versioned Layer 1 multi-timeframe feature and target column schema."""
from __future__ import annotations

from hats_api.layer1.contracts import Layer1Timeframe, MarketDimension
from hats_api.layer1.feature_catalog import FEATURE_SPECS
from hats_api.layer1.tick_features import TICK_FEATURE_DEFINITIONS

TRAINING_FEATURE_SCHEMA_VERSION = "l1-tick-enriched-1h-v1"
TRAINING_LABEL_SCHEMA_VERSION = "l1-targets-1.0.0"
ANALYTICAL_SOURCE_TIMEFRAMES = {
    Layer1Timeframe.MACRO: "1d",
    Layer1Timeframe.INTERMEDIATE: "4h",
    Layer1Timeframe.MICRO: "1h",
}

_BASE_FEATURE_IDS = tuple(item.feature_id for item in FEATURE_SPECS)
_TICK_FEATURE_IDS = tuple(item.feature_id for item in TICK_FEATURE_DEFINITIONS)

TRAINING_FEATURE_IDS = (
    *(f"macro.{feature_id}" for feature_id in _BASE_FEATURE_IDS),
    *(f"intermediate.{feature_id}" for feature_id in _BASE_FEATURE_IDS),
    *(f"micro.{feature_id}" for feature_id in _BASE_FEATURE_IDS),
    *(f"micro.{feature_id}" for feature_id in _TICK_FEATURE_IDS),
)

TRAINING_LABEL_IDS = tuple(
    f"{timeframe.value}.{dimension.value}"
    for timeframe in (Layer1Timeframe.MICRO, Layer1Timeframe.INTERMEDIATE, Layer1Timeframe.MACRO)
    for dimension in MarketDimension
)

if len(TRAINING_FEATURE_IDS) != 130 or len(set(TRAINING_FEATURE_IDS)) != 130:
    raise RuntimeError("Layer 1 training feature schema must contain 130 unique columns")
if len(TRAINING_LABEL_IDS) != 18 or len(set(TRAINING_LABEL_IDS)) != 18:
    raise RuntimeError("Layer 1 target schema must contain 18 unique columns")
