"""Versioned Layer 1 multi-timeframe feature and target column schema."""
from __future__ import annotations

from types import MappingProxyType

from hats_api.layer1.contracts import Layer1Timeframe, MarketDimension
from hats_api.layer1.feature_catalog import FEATURE_SPECS
from hats_api.layer1.tick_features import TICK_FEATURE_DEFINITIONS

TRAINING_FEATURE_SCHEMA_VERSION = "l1-tick-enriched-1h-v1"
TRAINING_LABEL_SCHEMA_VERSION = "l1-targets-1.0.0"
ANALYTICAL_SOURCE_TIMEFRAMES = MappingProxyType({
    Layer1Timeframe.MACRO: "1d",
    Layer1Timeframe.INTERMEDIATE: "4h",
    Layer1Timeframe.MICRO: "1h",
})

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


LABEL_CLASS_VOCABULARIES = MappingProxyType({
    **{f"{timeframe}.direction": ("bullish", "bearish", "neutral") for timeframe in ("micro", "intermediate", "macro")},
    **{f"{timeframe}.trend_strength": ("strong", "moderate", "weak", "absent") for timeframe in ("micro", "intermediate", "macro")},
    **{f"{timeframe}.volatility_condition": ("low", "normal", "high", "extreme") for timeframe in ("micro", "intermediate", "macro")},
    **{f"{timeframe}.volatility_dynamics": ("expanding", "stable", "contracting") for timeframe in ("micro", "intermediate", "macro")},
    **{f"{timeframe}.market_structure": ("trending", "ranging", "transitional") for timeframe in ("micro", "intermediate", "macro")},
    **{f"{timeframe}.environmental_stability": ("stable", "deteriorating", "unstable", "transitioning") for timeframe in ("micro", "intermediate", "macro")},
})

if set(LABEL_CLASS_VOCABULARIES) != set(TRAINING_LABEL_IDS):
    raise RuntimeError("Layer 1 label vocabularies must match all 18 target columns")


TRAINING_FEATURE_METADATA = (
    *(
        (f"macro.{item.feature_id}", item.version, item.unit, "required", "1d")
        for item in FEATURE_SPECS
    ),
    *(
        (f"intermediate.{item.feature_id}", item.version, item.unit, "required", "4h")
        for item in FEATURE_SPECS
    ),
    *(
        (f"micro.{item.feature_id}", item.version, item.unit, "required", "1h")
        for item in FEATURE_SPECS
    ),
    *(
        (f"micro.{item.feature_id}", item.version, item.unit, "required", "tick")
        for item in TICK_FEATURE_DEFINITIONS
    ),
)

if tuple(item[0] for item in TRAINING_FEATURE_METADATA) != TRAINING_FEATURE_IDS:
    raise RuntimeError("feature metadata order must match the exact training feature schema")


ANALYTICAL_BAR_ALIGNMENT = MappingProxyType({
    Layer1Timeframe.MACRO: "America/New_York:17:00-local-close",
    Layer1Timeframe.INTERMEDIATE: "America/New_York:17:00-anchor:4h-elapsed",
    Layer1Timeframe.MICRO: "America/New_York:17:00-anchor:1h-elapsed",
})
