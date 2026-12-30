"""Fold-calibrated, forward-only labels for Layer 1 market-environment targets."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, localcontext
from itertools import pairwise

from hats_api.layer1.market_primitives import MidpointOHLC


class Layer1LabelError(ValueError):
    """Raised when forward target windows or calibration data are invalid."""


HORIZON_BARS: Mapping[str, int] = {"micro": 3, "intermediate": 8, "macro": 24}
LABEL_SCHEMA_VERSION = "l1-targets-1.0.0"


def _quantile(values: Sequence[Decimal], probability: Decimal) -> Decimal:
    if not values:
        raise Layer1LabelError("cannot calibrate thresholds from an empty sample")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * Decimal(len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - Decimal(lower))


def _positive(value: Decimal, field: str, *, allow_zero: bool = False) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite() or (value < 0 if allow_zero else value <= 0):
        qualifier = "non-negative" if allow_zero else "positive"
        raise Layer1LabelError(f"{field} must be a finite {qualifier} Decimal")
    return value


@dataclass(frozen=True, slots=True)
class ForwardTargetMetrics:
    horizon_name: str
    horizon_bars: int
    forward_return_z: Decimal
    first_half_return_z: Decimal
    second_half_return_z: Decimal
    trend_score: Decimal
    forward_volatility_ratio: Decimal
    volatility_change_log_ratio: Decimal | None
    path_efficiency: Decimal
    instability_score: Decimal
    deterioration_score: Decimal
    volatility_dynamics_direction: int = 0
    target_end_time_utc: datetime | None = None


@dataclass(frozen=True, slots=True)
class HorizonLabelCalibration:
    horizon_name: str
    direction_deadband: Decimal
    trend_weak_upper: Decimal
    trend_moderate_upper: Decimal
    volatility_low_upper: Decimal
    volatility_high_upper: Decimal
    volatility_extreme_lower: Decimal
    volatility_dynamics_deadband: Decimal
    structure_range_upper: Decimal
    structure_trend_lower: Decimal
    stability_deterioration_lower: Decimal
    stability_unstable_lower: Decimal


@dataclass(frozen=True, slots=True)
class HorizonLabels:
    horizon_name: str
    direction: str
    trend_strength: str
    volatility_condition: str
    volatility_dynamics: str
    market_structure: str
    environmental_stability: str
    label_available_at_utc: datetime
    schema_version: str = LABEL_SCHEMA_VERSION


def calculate_forward_target_metrics(
    bars: Sequence[MidpointOHLC],
    *,
    reference_index: int,
    horizon_name: str,
    past_volatility_per_bar: Decimal,
    past_spread_baseline: Decimal,
    future_spread_medians: Sequence[Decimal],
) -> ForwardTargetMetrics:
    """Calculate outcomes from the next N observed hourly bars, excluding bar t."""
    if horizon_name not in HORIZON_BARS:
        raise Layer1LabelError(f"unsupported horizon: {horizon_name}")
    if isinstance(reference_index, bool) or not isinstance(reference_index, int) or reference_index < 0:
        raise Layer1LabelError("reference_index must be a non-negative integer")
    horizon = HORIZON_BARS[horizon_name]
    if reference_index + horizon >= len(bars):
        raise Layer1LabelError("insufficient future bars for requested horizon")
    if any(not isinstance(item, MidpointOHLC) for item in bars):
        raise TypeError("bars must contain MidpointOHLC instances")
    for previous, current in pairwise(bars):
        if current.open_time_utc < previous.close_time_utc:
            raise Layer1LabelError("hourly bars must be chronological and non-overlapping")
    baseline = _positive(past_volatility_per_bar, "past_volatility_per_bar")
    spread_baseline = _positive(past_spread_baseline, "past_spread_baseline")
    spreads = tuple(_positive(item, "future spread", allow_zero=True) for item in future_spread_medians)
    if len(spreads) != horizon:
        raise Layer1LabelError("future spread observations must cover the complete target horizon")
    future = tuple(bars[reference_index + 1 : reference_index + horizon + 1])
    closes = tuple(item.close for item in future)
    prior_close = bars[reference_index].close
    with localcontext() as context:
        context.prec = 28
        returns = tuple((current / previous).ln() for previous, current in pairwise((prior_close, *closes)))
        net_return = sum(returns, Decimal(0))
        path = sum((abs(item) for item in returns), Decimal(0))
        return_z = net_return / (baseline * Decimal(horizon).sqrt())
        efficiency = abs(net_return) / path if path else Decimal(0)
        trend_score = abs(return_z) * efficiency
        future_vol = (sum((item * item for item in returns), Decimal(0)) / Decimal(horizon)).sqrt()
        volatility_ratio = future_vol / baseline
        half = horizon // 2
        first_returns, second_returns = returns[:half], returns[half:]
        first_vol = (sum((item * item for item in first_returns), Decimal(0)) / Decimal(len(first_returns))).sqrt()
        second_vol = (sum((item * item for item in second_returns), Decimal(0)) / Decimal(len(second_returns))).sqrt()
        volatility_change = (
            (second_vol / first_vol).ln() if first_vol > 0 and second_vol > 0
            else Decimal(0) if first_vol == second_vol == 0 else None
        )
        first_z = sum(first_returns, Decimal(0)) / (baseline * Decimal(len(first_returns)).sqrt())
        second_z = sum(second_returns, Decimal(0)) / (baseline * Decimal(len(second_returns)).sqrt())
        max_return_shock = max((abs(item) / baseline for item in returns), default=Decimal(0))
        spread_shock = max(spreads) / spread_baseline
        first_spread = sum(spreads[:half], Decimal(0)) / Decimal(half)
        second_spread = sum(spreads[half:], Decimal(0)) / Decimal(horizon - half)
        vol_deterioration = second_vol / first_vol if first_vol > 0 else (Decimal(1) if second_vol == 0 else second_vol / baseline)
        spread_deterioration = second_spread / first_spread if first_spread > 0 else (Decimal(1) if second_spread == 0 else second_spread / spread_baseline)
    return ForwardTargetMetrics(
        horizon_name=horizon_name, horizon_bars=horizon, forward_return_z=return_z,
        first_half_return_z=first_z, second_half_return_z=second_z,
        trend_score=trend_score, forward_volatility_ratio=volatility_ratio,
        volatility_change_log_ratio=volatility_change, path_efficiency=efficiency,
        instability_score=max(volatility_ratio, max_return_shock, spread_shock),
        deterioration_score=max(vol_deterioration, spread_deterioration),
        volatility_dynamics_direction=1 if second_vol > first_vol else -1 if second_vol < first_vol else 0,
        target_end_time_utc=future[-1].close_time_utc,
    )


def fit_horizon_calibration(samples: Sequence[ForwardTargetMetrics]) -> HorizonLabelCalibration:
    """Fit empirical cut points on a training fold; never pass validation/test metrics."""
    if not samples:
        raise Layer1LabelError("calibration requires training-fold samples")
    horizon = samples[0].horizon_name
    if any(item.horizon_name != horizon for item in samples):
        raise Layer1LabelError("calibration samples must share one horizon")
    return HorizonLabelCalibration(
        horizon_name=horizon,
        direction_deadband=_quantile(tuple(abs(x.forward_return_z) for x in samples), Decimal("0.35")),
        trend_weak_upper=_quantile(tuple(x.trend_score for x in samples), Decimal("0.40")),
        trend_moderate_upper=_quantile(tuple(x.trend_score for x in samples), Decimal("0.80")),
        volatility_low_upper=_quantile(tuple(x.forward_volatility_ratio for x in samples), Decimal("0.20")),
        volatility_high_upper=_quantile(tuple(x.forward_volatility_ratio for x in samples), Decimal("0.75")),
        volatility_extreme_lower=_quantile(tuple(x.forward_volatility_ratio for x in samples), Decimal("0.95")),
        volatility_dynamics_deadband=_quantile(tuple(abs(x.volatility_change_log_ratio or Decimal(0)) for x in samples), Decimal("0.60")),
        structure_range_upper=_quantile(tuple(x.path_efficiency for x in samples), Decimal("0.30")),
        structure_trend_lower=_quantile(tuple(x.path_efficiency for x in samples), Decimal("0.70")),
        stability_deterioration_lower=max(Decimal(1), _quantile(tuple(x.deterioration_score for x in samples), Decimal("0.75"))),
        stability_unstable_lower=_quantile(tuple(x.instability_score for x in samples), Decimal("0.98")),
    )


def assign_horizon_labels(
    metrics: ForwardTargetMetrics,
    calibration: HorizonLabelCalibration,
    *,
    label_available_at_utc: datetime,
) -> HorizonLabels:
    """Map forward metrics to fixed class vocabularies using fitted fold thresholds."""
    if metrics.horizon_name != calibration.horizon_name:
        raise Layer1LabelError("metrics and calibration horizons do not match")
    if not isinstance(label_available_at_utc, datetime) or label_available_at_utc.tzinfo is None or label_available_at_utc.utcoffset() is None:
        raise Layer1LabelError("label_available_at_utc must be timezone-aware")
    if metrics.target_end_time_utc is not None and label_available_at_utc < metrics.target_end_time_utc:
        raise Layer1LabelError("label cannot become available before the forward target window ends")
    direction = "bullish" if metrics.forward_return_z > calibration.direction_deadband else "bearish" if metrics.forward_return_z < -calibration.direction_deadband else "neutral"
    if metrics.trend_score <= calibration.trend_weak_upper:
        strength = "absent" if direction == "neutral" else "weak"
    elif metrics.trend_score <= calibration.trend_moderate_upper:
        strength = "moderate"
    else:
        strength = "strong"
    ratio = metrics.forward_volatility_ratio
    volatility = "low" if ratio <= calibration.volatility_low_upper else "extreme" if ratio >= calibration.volatility_extreme_lower else "high" if ratio >= calibration.volatility_high_upper else "normal"
    change = metrics.volatility_change_log_ratio
    dynamics = (
        "stable" if metrics.volatility_dynamics_direction == 0
        or (change is not None and abs(change) <= calibration.volatility_dynamics_deadband)
        else "expanding" if metrics.volatility_dynamics_direction > 0
        else "contracting"
    )
    efficiency = metrics.path_efficiency
    structure = "ranging" if efficiency <= calibration.structure_range_upper else "trending" if efficiency >= calibration.structure_trend_lower else "transitional"
    transition = (
        metrics.first_half_return_z * metrics.second_half_return_z < 0
        and abs(metrics.first_half_return_z) >= calibration.direction_deadband
        and abs(metrics.second_half_return_z) >= calibration.direction_deadband
    )
    stability = "unstable" if metrics.instability_score > calibration.stability_unstable_lower else "transitioning" if transition else "deteriorating" if metrics.deterioration_score > calibration.stability_deterioration_lower else "stable"
    return HorizonLabels(
        horizon_name=metrics.horizon_name, direction=direction, trend_strength=strength,
        volatility_condition=volatility, volatility_dynamics=dynamics,
        market_structure=structure, environmental_stability=stability,
        label_available_at_utc=label_available_at_utc.astimezone(UTC),
    )
