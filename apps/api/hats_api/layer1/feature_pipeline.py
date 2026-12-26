"""Pure Layer 1 feature orchestration for one instrument and analytical timeframe."""
from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from decimal import Decimal
from itertools import pairwise

from hats_api.layer1.contracts import FeatureValue, Layer1Timeframe
from hats_api.layer1.direction_features import (
    DEFAULT_DIRECTION_LOOKBACK_BARS,
    calculate_direction_features,
)
from hats_api.layer1.environmental_stability_features import (
    DEFAULT_STABILITY_LOOKBACK,
    DEFAULT_STABILITY_REFERENCE_LOOKBACK,
    DEFAULT_STABILITY_SHOCK_MULTIPLIER,
    DEFAULT_STABILITY_VOLATILITY_LOOKBACK,
    DEFAULT_STABILITY_VOLATILITY_REFERENCE_LOOKBACK,
    DEFAULT_STABILITY_VOLATILITY_WINDOW,
    SpreadObservation,
    calculate_environmental_stability_features,
)
from hats_api.layer1.feature_catalog import FEATURE_SPECS
from hats_api.layer1.market_primitives import MidpointOHLC
from hats_api.layer1.market_structure_features import (
    DEFAULT_STRUCTURE_BOUNDARY_TOLERANCE,
    DEFAULT_STRUCTURE_BREAKOUT_LOOKBACK_BARS,
    DEFAULT_STRUCTURE_SWING_LOOKBACK,
    calculate_market_structure_features,
)
from hats_api.layer1.swing_detection import (
    PriceObservation,
    detect_confirmed_swings,
)
from hats_api.layer1.trend_features import (
    DEFAULT_TREND_LOOKBACK_BARS,
    calculate_trend_base_features,
)
from hats_api.layer1.trend_structure_features import (
    DEFAULT_RETRACEMENT_LOOKBACK_EPISODES,
    calculate_trend_structure_features,
)
from hats_api.layer1.volatility_features import (
    DEFAULT_VOLATILITY_LONG_LOOKBACK,
    DEFAULT_VOLATILITY_REFERENCE_LOOKBACK,
    DEFAULT_VOLATILITY_SHORT_LOOKBACK,
    calculate_volatility_features,
)


class Layer1FeaturePipelineError(ValueError):
    """Raised when feature orchestration inputs or outputs violate their contract."""


@dataclass(frozen=True, slots=True)
class Layer1FeatureConfig:
    direction_lookback_bars: int = DEFAULT_DIRECTION_LOOKBACK_BARS
    trend_lookback_bars: int = DEFAULT_TREND_LOOKBACK_BARS
    retracement_lookback_episodes: int = DEFAULT_RETRACEMENT_LOOKBACK_EPISODES
    swing_reversal_threshold: Decimal = Decimal("0.02")
    volatility_short_lookback: int = DEFAULT_VOLATILITY_SHORT_LOOKBACK
    volatility_long_lookback: int = DEFAULT_VOLATILITY_LONG_LOOKBACK
    volatility_reference_lookback: int = DEFAULT_VOLATILITY_REFERENCE_LOOKBACK
    structure_swing_lookback: int = DEFAULT_STRUCTURE_SWING_LOOKBACK
    structure_breakout_lookback_bars: int = DEFAULT_STRUCTURE_BREAKOUT_LOOKBACK_BARS
    structure_boundary_tolerance: Decimal = DEFAULT_STRUCTURE_BOUNDARY_TOLERANCE
    stability_lookback: int = DEFAULT_STABILITY_LOOKBACK
    stability_reference_lookback: int = DEFAULT_STABILITY_REFERENCE_LOOKBACK
    stability_volatility_window: int = DEFAULT_STABILITY_VOLATILITY_WINDOW
    stability_volatility_lookback: int = DEFAULT_STABILITY_VOLATILITY_LOOKBACK
    stability_volatility_reference_lookback: int = (
        DEFAULT_STABILITY_VOLATILITY_REFERENCE_LOOKBACK
    )
    stability_shock_multiplier: Decimal = DEFAULT_STABILITY_SHOCK_MULTIPLIER

    def __post_init__(self) -> None:
        minimums = {
            "direction_lookback_bars": 2,
            "trend_lookback_bars": 2,
            "retracement_lookback_episodes": 1,
            "volatility_short_lookback": 2,
            "volatility_long_lookback": 2,
            "volatility_reference_lookback": 1,
            "structure_swing_lookback": 4,
            "structure_breakout_lookback_bars": 1,
            "stability_lookback": 2,
            "stability_reference_lookback": 2,
            "stability_volatility_window": 2,
            "stability_volatility_lookback": 2,
            "stability_volatility_reference_lookback": 2,
        }
        for name, minimum in minimums.items():
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
            ):
                raise Layer1FeaturePipelineError(
                    f"{name} must be an integer of at least {minimum}"
                )
        if self.volatility_short_lookback > self.volatility_long_lookback:
            raise Layer1FeaturePipelineError(
                "volatility_short_lookback must not exceed volatility_long_lookback"
            )
        for name, allow_zero in (
            ("swing_reversal_threshold", False),
            ("structure_boundary_tolerance", True),
            ("stability_shock_multiplier", False),
        ):
            value = getattr(self, name)
            if (
                isinstance(value, (bool, float))
                or not isinstance(value, Decimal)
                or not value.is_finite()
                or value < 0
                or (not allow_zero and value == 0)
                or (name == "structure_boundary_tolerance" and value >= 1)
            ):
                if name == "structure_boundary_tolerance":
                    raise Layer1FeaturePipelineError(
                        "structure_boundary_tolerance must be a finite Decimal in [0, 1)"
                    )
                qualifier = "non-negative" if allow_zero else "positive"
                raise Layer1FeaturePipelineError(
                    f"{name} must be a finite {qualifier} Decimal"
                )


def _feature_config_digest(config: Layer1FeatureConfig) -> str:
    payload = {
        field.name: (
            format(value.normalize(), "f") if isinstance(value, Decimal) else value
        )
        for field in fields(config)
        for value in (getattr(config, field.name),)
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class Layer1FeatureBatch:
    """Immutable feature output for one instrument, source, timeframe, and reference."""

    symbol: str
    source: str
    timeframe: Layer1Timeframe
    evaluated_at_utc: datetime
    reference_time_utc: datetime | None
    available_at_utc: datetime | None
    feature_values: tuple[FeatureValue, ...]
    feature_config_digest: str
    swing_count: int
    input_bar_count: int
    input_spread_count: int

    def __post_init__(self) -> None:
        symbol = self.symbol.strip().upper() if isinstance(self.symbol, str) else ""
        if not re.fullmatch(r"[A-Z0-9._-]{3,20}", symbol):
            raise Layer1FeaturePipelineError("symbol must be a normalized instrument identifier")
        object.__setattr__(self, "symbol", symbol)
        source = self.source.strip() if isinstance(self.source, str) else ""
        if not source or len(source) > 100:
            raise Layer1FeaturePipelineError(
                "source must be a non-empty identifier of at most 100 characters"
            )
        object.__setattr__(self, "source", source)
        if not isinstance(self.timeframe, Layer1Timeframe):
            raise Layer1FeaturePipelineError("timeframe must be a Layer1Timeframe")
        values = tuple(self.feature_values)
        if any(not isinstance(value, FeatureValue) for value in values):
            raise Layer1FeaturePipelineError(
                "feature_values must contain only FeatureValue instances"
            )
        object.__setattr__(self, "feature_values", values)
        if not re.fullmatch(r"[0-9a-f]{64}", self.feature_config_digest):
            raise Layer1FeaturePipelineError(
                "feature_config_digest must be a SHA-256 hex digest"
            )
        evaluated = _utc(self.evaluated_at_utc, "evaluated_at_utc")
        object.__setattr__(self, "evaluated_at_utc", evaluated)
        if self.reference_time_utc is not None:
            reference = _utc(self.reference_time_utc, "reference_time_utc")
            object.__setattr__(self, "reference_time_utc", reference)
            if reference > evaluated:
                raise Layer1FeaturePipelineError("reference time cannot be after evaluation time")
        if self.available_at_utc is not None:
            available = _utc(self.available_at_utc, "available_at_utc")
            object.__setattr__(self, "available_at_utc", available)
            if available > evaluated:
                raise Layer1FeaturePipelineError("feature inputs cannot be available after evaluation")
            if self.reference_time_utc is not None and available < self.reference_time_utc:
                raise Layer1FeaturePipelineError("input availability cannot precede reference time")
        if (self.reference_time_utc is None) != (self.available_at_utc is None):
            raise Layer1FeaturePipelineError(
                "reference and availability timestamps must both be present or absent"
            )
        if self.reference_time_utc is None and any(
            (self.swing_count, self.input_bar_count, self.input_spread_count)
        ):
            raise Layer1FeaturePipelineError("empty feature batch cannot report input observations")
        expected_ids = tuple(spec.feature_id for spec in FEATURE_SPECS)
        actual_ids = tuple(value.feature_id for value in self.feature_values)
        if actual_ids != expected_ids:
            raise Layer1FeaturePipelineError(
                "feature batch must contain the complete catalog in canonical order"
            )
        for name in ("swing_count", "input_bar_count", "input_spread_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise Layer1FeaturePipelineError(f"{name} must be a non-negative integer")


def _utc(value: datetime, field: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise Layer1FeaturePipelineError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _validate_inputs(
    evaluated_at_utc: datetime,
    observations: Sequence[PriceObservation],
    bars: Sequence[MidpointOHLC],
    spreads: Sequence[SpreadObservation],
) -> None:
    if any(not isinstance(item, PriceObservation) for item in observations):
        raise Layer1FeaturePipelineError(
            "price observations must contain only PriceObservation instances"
        )
    for previous, current in pairwise(observations):
        if current.timestamp_utc <= previous.timestamp_utc:
            raise Layer1FeaturePipelineError(
                "price observation timestamps must strictly increase"
            )
        if current.available_at_utc < previous.available_at_utc:
            raise Layer1FeaturePipelineError(
                "price observation availability must be non-decreasing"
            )
    for item in observations:
        if item.available_at_utc > evaluated_at_utc:
            raise Layer1FeaturePipelineError(
                "price observation is not available at evaluation time"
            )

    if any(not isinstance(item, MidpointOHLC) for item in bars):
        raise Layer1FeaturePipelineError("midpoint bars must contain only MidpointOHLC instances")
    for previous, current in pairwise(bars):
        if current.open_time_utc < previous.close_time_utc:
            raise Layer1FeaturePipelineError("midpoint bars must be ordered and non-overlapping")
        if current.close_time_utc <= previous.close_time_utc:
            raise Layer1FeaturePipelineError("midpoint bar close times must increase")
    if bars and len(bars) != len(observations):
        raise Layer1FeaturePipelineError(
            "midpoint bars must align one-to-one with price observations"
        )
    for bar, observation in zip(bars, observations, strict=False):
        if bar.close_time_utc != observation.timestamp_utc or bar.close != observation.close:
            raise Layer1FeaturePipelineError(
                "midpoint bar close must match its price observation"
            )
        if bar.close_time_utc > evaluated_at_utc:
            raise Layer1FeaturePipelineError("midpoint bar is not complete at evaluation time")

    if spreads and len(spreads) != len(observations):
        raise Layer1FeaturePipelineError(
            "spread summaries must align one-to-one with price observations"
        )
    if any(not isinstance(item, SpreadObservation) for item in spreads):
        raise Layer1FeaturePipelineError(
            "spread observations must contain only SpreadObservation instances"
        )
    for previous, current in pairwise(spreads):
        if current.timestamp_utc <= previous.timestamp_utc:
            raise Layer1FeaturePipelineError(
                "spread timestamps must strictly increase"
            )
        if current.available_at_utc < previous.available_at_utc:
            raise Layer1FeaturePipelineError(
                "spread availability must be non-decreasing"
            )
    for spread, observation in zip(spreads, observations, strict=False):
        if spread.timestamp_utc != observation.timestamp_utc:
            raise Layer1FeaturePipelineError(
                "spread summaries must align with price observation timestamps"
            )
        if spread.available_at_utc > observation.available_at_utc:
            raise Layer1FeaturePipelineError(
                "price observation cannot be available before its spread summary"
            )
        if spread.available_at_utc > evaluated_at_utc:
            raise Layer1FeaturePipelineError(
                "spread summary is not available at evaluation time"
            )


def calculate_layer1_feature_batch(
    *,
    symbol: str,
    source: str,
    timeframe: Layer1Timeframe,
    evaluated_at_utc: datetime,
    price_observations: Sequence[PriceObservation],
    midpoint_bars: Sequence[MidpointOHLC],
    spread_observations: Sequence[SpreadObservation] = (),
    config: Layer1FeatureConfig = Layer1FeatureConfig(),
) -> Layer1FeatureBatch:
    """Calculate all 39 candidate features without persistence or model inference.

    Source identity is retained with the batch. Inputs are one analytical
    timeframe at a time. Macro, Intermediate, and Micro batches are calculated
    independently; the 1H execution timeframe is
    enforced by the downstream execution/risk architecture, not inferred here.
    """
    if not isinstance(timeframe, Layer1Timeframe):
        raise Layer1FeaturePipelineError("timeframe must be a Layer1Timeframe")
    if not isinstance(config, Layer1FeatureConfig):
        raise Layer1FeaturePipelineError("config must be a Layer1FeatureConfig")
    evaluated = _utc(evaluated_at_utc, "evaluated_at_utc")
    observations = tuple(price_observations)
    bars = tuple(midpoint_bars)
    spreads = tuple(spread_observations)
    _validate_inputs(evaluated, observations, bars, spreads)

    closes = tuple(item.close for item in observations)
    swings = detect_confirmed_swings(
        observations,
        reversal_threshold=config.swing_reversal_threshold,
    )

    values = (
        *calculate_direction_features(
            closes,
            lookback_bars=config.direction_lookback_bars,
        ),
        *calculate_trend_base_features(
            closes,
            lookback_bars=config.trend_lookback_bars,
        ),
        *calculate_trend_structure_features(
            swings,
            observations,
            lookback_episodes=config.retracement_lookback_episodes,
        ),
        *calculate_volatility_features(
            bars,
            short_lookback=config.volatility_short_lookback,
            long_lookback=config.volatility_long_lookback,
            reference_lookback=config.volatility_reference_lookback,
        ),
        *calculate_market_structure_features(
            swings,
            observations,
            swing_lookback=config.structure_swing_lookback,
            breakout_lookback_bars=config.structure_breakout_lookback_bars,
            boundary_tolerance=config.structure_boundary_tolerance,
        ),
        *calculate_environmental_stability_features(
            observations,
            spreads,
            lookback=config.stability_lookback,
            reference_lookback=config.stability_reference_lookback,
            volatility_window=config.stability_volatility_window,
            volatility_lookback=config.stability_volatility_lookback,
            volatility_reference_lookback=config.stability_volatility_reference_lookback,
            shock_multiplier=config.stability_shock_multiplier,
        ),
    )

    available_times = [
        *(item.available_at_utc for item in observations),
        *(item.available_at_utc for item in spreads),
    ]
    return Layer1FeatureBatch(
        symbol=symbol,
        source=source,
        timeframe=timeframe,
        evaluated_at_utc=evaluated,
        reference_time_utc=observations[-1].timestamp_utc if observations else None,
        available_at_utc=max(available_times) if available_times else None,
        feature_values=values,
        feature_config_digest=_feature_config_digest(config),
        swing_count=len(swings),
        input_bar_count=len(bars),
        input_spread_count=len(spreads),
    )
