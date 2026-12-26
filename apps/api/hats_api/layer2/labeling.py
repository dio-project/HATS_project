"""Build leakage-safe Layer 2 labels from canonical persisted market data."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from itertools import pairwise
from typing import Protocol

from hats_api.features import FeatureSnapshot
from hats_api.inference import (
    ModelInputContract,
    ModelInputValidationError,
    ValidatedModelInput,
    validate_model_input,
)
from hats_api.layer1.contracts import (
    DirectionClass,
    EnvironmentalStabilityClass,
    FeatureEligibility,
    Layer1Assessment,
    Layer1Timeframe,
    MarketDimension,
    MarketStructureClass,
    TrendStrengthClass,
    VolatilityConditionClass,
)
from hats_api.layer2.dataset import (
    PhaseTrainingExample,
    build_phase_training_example,
)
from hats_api.layer2.labels import (
    PhaseLabelBar,
    PhaseLabelConfig,
    PhaseLabelContext,
    PhaseLabelCosts,
    PhaseLabelError,
    PhaseLabelResult,
    label_market_phase,
)



class CandleRangeSource(Protocol):
    """Minimal source-scoped candle-range retrieval required by label assembly."""

    def get_candles_range(
        self,
        symbol: str,
        timeframe: str,
        source: str,
        start_time_utc: datetime,
        end_time_utc: datetime,
        *,
        limit: int,
    ) -> list[dict]: ...


DEFAULT_PHASE_LABEL_CONFIG = PhaseLabelConfig()


class PhaseLabelingError(RuntimeError):
    """Raised when canonical market data cannot safely produce a phase label."""


class BrokerSessionResolver(Protocol):
    """Return the session containing an instant; never infer it from a UTC date.

    Callers pass a candle close minus one microsecond so a bar closing exactly
    at a session boundary is assigned to the session in which it traded.
    """

    def session_id_for(self, symbol: str, timestamp_utc: datetime) -> str | None: ...


@dataclass(frozen=True, slots=True)
class PhaseLabelBuildResult:
    label: PhaseLabelResult | None
    example: PhaseTrainingExample | None
    exclusion_reason: str | None


def _decimal(value: object, name: str) -> Decimal:
    try:
        result = Decimal(str(value))
    except Exception as exc:
        raise PhaseLabelingError(f"{name} is not Decimal-compatible") from exc
    if not result.is_finite():
        raise PhaseLabelingError(f"{name} must be finite")
    return result


def _datetime(value: object, name: str) -> datetime:
    if isinstance(value, datetime):
        result = value
    elif isinstance(value, str):
        try:
            result = datetime.fromisoformat(value)
        except ValueError as exc:
            raise PhaseLabelingError(f"{name} is not a valid ISO timestamp") from exc
    else:
        raise PhaseLabelingError(f"{name} must be an ISO timestamp")
    if result.tzinfo is None or result.utcoffset() is None:
        raise PhaseLabelingError(f"{name} must be timezone-aware")
    return result.astimezone(UTC)


def _eligible_micro_class(
    assessment: Layer1Assessment,
    dimension: MarketDimension,
    expected_type: type,
):
    item = next(
        (
            value
            for value in assessment.dimensions
            if value.dimension is dimension
            and value.timeframe is Layer1Timeframe.MICRO
        ),
        None,
    )
    if (
        item is None
        or item.input_quality is not FeatureEligibility.ELIGIBLE
        or not isinstance(item.published_class, expected_type)
    ):
        return None
    return item.published_class


class PhaseLabelingService:
    """Join canonical 1H features, aligned Layer 1 context and forward candles."""

    def __init__(
        self,
        market_data: CandleRangeSource,
        model_contract: ModelInputContract,
        session_resolver: BrokerSessionResolver,
        *,
        label_config: PhaseLabelConfig = DEFAULT_PHASE_LABEL_CONFIG,
        prior_lookback_bars: int = 20,
    ) -> None:
        if not callable(getattr(market_data, "get_candles_range", None)):
            raise TypeError("market_data must implement get_candles_range")
        if not isinstance(model_contract, ModelInputContract):
            raise TypeError("model_contract must be ModelInputContract")
        if model_contract.layer != "layer2_phase":
            raise ValueError("model_contract must target the Layer 2 projection")
        if not callable(getattr(session_resolver, "session_id_for", None)):
            raise TypeError("session_resolver must implement session_id_for")
        if not isinstance(label_config, PhaseLabelConfig):
            raise TypeError("label_config must be PhaseLabelConfig")
        if (
            isinstance(prior_lookback_bars, bool)
            or not isinstance(prior_lookback_bars, int)
            or prior_lookback_bars != 20
        ):
            raise ValueError("Layer 2 range context uses a fixed 20-bar prior window")
        self.market_data = market_data
        self.model_contract = model_contract
        self.session_resolver = session_resolver
        self.label_config = label_config
        self.prior_lookback_bars = prior_lookback_bars

    def build(
        self,
        snapshot: FeatureSnapshot,
        layer1_assessment: Layer1Assessment,
        *,
        costs: PhaseLabelCosts,
    ) -> PhaseLabelBuildResult:
        if not isinstance(snapshot, FeatureSnapshot):
            raise TypeError("snapshot must be FeatureSnapshot")
        if not isinstance(layer1_assessment, Layer1Assessment):
            raise TypeError("layer1_assessment must be Layer1Assessment")
        if not isinstance(costs, PhaseLabelCosts):
            raise TypeError("costs must be PhaseLabelCosts")
        reference = snapshot.candle_close_time_utc.astimezone(UTC)
        symbol = snapshot.symbol.strip().upper()
        source = snapshot.source.strip()
        if snapshot.timeframe != "1h":
            raise PhaseLabelingError("Layer 2 label generation requires 1H snapshots")
        if (
            layer1_assessment.symbol != symbol
            or layer1_assessment.source != source
            or layer1_assessment.reference_time_utc != reference
        ):
            raise PhaseLabelingError(
                "Layer 1 context must match the feature snapshot symbol, source and reference"
            )

        direction = _eligible_micro_class(
            layer1_assessment, MarketDimension.DIRECTION, DirectionClass
        )
        structure = _eligible_micro_class(
            layer1_assessment, MarketDimension.MARKET_STRUCTURE, MarketStructureClass
        )
        trend_strength = _eligible_micro_class(
            layer1_assessment, MarketDimension.TREND_STRENGTH, TrendStrengthClass
        )
        volatility = _eligible_micro_class(
            layer1_assessment, MarketDimension.VOLATILITY_CONDITION, VolatilityConditionClass
        )
        stability = _eligible_micro_class(
            layer1_assessment,
            MarketDimension.ENVIRONMENTAL_STABILITY,
            EnvironmentalStabilityClass,
        )
        if any(
            item is None
            for item in (direction, structure, trend_strength, volatility, stability)
        ):
            return PhaseLabelBuildResult(
                None, None, "required_layer1_micro_context_unavailable"
            )

        ready_at = max(
            snapshot.computed_at_utc.astimezone(UTC),
            layer1_assessment.available_at_utc.astimezone(UTC),
        )
        try:
            model_input: ValidatedModelInput = validate_model_input(
                snapshot,
                self.model_contract,
                now=ready_at,
            )
        except ModelInputValidationError as exc:
            raise PhaseLabelingError("feature snapshot failed the Layer 2 model contract") from exc

        reference_session = self.session_resolver.session_id_for(
            symbol,
            reference - timedelta(microseconds=1),
        )
        if not isinstance(reference_session, str) or not reference_session.strip():
            return PhaseLabelBuildResult(
                None, None, "reference_candle_outside_broker_session"
            )

        prior_start = reference - timedelta(hours=self.prior_lookback_bars)
        prior_rows = self.market_data.get_candles_range(
            symbol,
            "1h",
            source,
            prior_start,
            reference,
            limit=self.prior_lookback_bars,
        )
        if len(prior_rows) != self.prior_lookback_bars:
            return PhaseLabelBuildResult(None, None, "incomplete_prior_20_bar_context")
        prior_closes: list[datetime] = []
        for row in prior_rows:
            opened = _datetime(row["open_time_utc"], "prior candle open time")
            closed = _datetime(row["close_time_utc"], "prior candle close time")
            if closed - opened != timedelta(hours=1):
                return PhaseLabelBuildResult(None, None, "invalid_prior_1h_candle_interval")
            prior_closes.append(closed)
        if any(
            current - previous != timedelta(hours=1)
            for previous, current in pairwise(prior_closes)
        ) or prior_closes[-1] != reference:
            return PhaseLabelBuildResult(None, None, "prior_20_bar_context_is_not_contiguous")

        prior_highs = [_decimal(row["high"], "prior candle high") for row in prior_rows]
        prior_lows = [_decimal(row["low"], "prior candle low") for row in prior_rows]
        close = _decimal(prior_rows[-1]["close"], "reference close")
        atr = _decimal(snapshot.features.get("atr_14"), "atr_14")
        range_position = _decimal(
            snapshot.features.get("range_position_20"),
            "range_position_20",
        )
        if atr <= 0:
            raise PhaseLabelingError("atr_14 must be positive")
        if direction is DirectionClass.BULLISH:
            pullback_depth = max(Decimal(0), max(prior_highs) - close) / atr
        elif direction is DirectionClass.BEARISH:
            pullback_depth = max(Decimal(0), close - min(prior_lows)) / atr
        else:
            pullback_depth = Decimal(0)

        context = PhaseLabelContext(
            symbol=symbol,
            source=source,
            reference_time_utc=reference,
            session_id=reference_session.strip(),
            close=close,
            atr=atr,
            market_structure=structure,
            direction=direction,
            trend_strength=trend_strength,
            volatility_condition=volatility,
            environmental_stability=stability,
            range_high=max(prior_highs),
            range_low=min(prior_lows),
            range_position=range_position,
            pullback_depth_atr=pullback_depth,
        )

        future_end = reference + timedelta(hours=self.label_config.horizon_bars)
        future_rows = self.market_data.get_candles_range(
            symbol,
            "1h",
            source,
            reference,
            future_end,
            limit=self.label_config.horizon_bars,
        )
        future_bars = tuple(
            PhaseLabelBar(
                close_time_utc=_datetime(row["close_time_utc"], "future candle close time"),
                high=_decimal(row["high"], "future candle high"),
                low=_decimal(row["low"], "future candle low"),
                close=_decimal(row["close"], "future candle close"),
                session_id=(
                    self.session_resolver.session_id_for(
                        symbol,
                        _datetime(row["close_time_utc"], "future candle close time")
                        - timedelta(microseconds=1),
                    )
                    or "outside-broker-session"
                ),
            )
            for row in future_rows
        )
        try:
            label = label_market_phase(
                context,
                future_bars,
                costs=costs,
                config=self.label_config,
            )
        except PhaseLabelError as exc:
            raise PhaseLabelingError("phase label inputs failed domain validation") from exc
        if label.phase is None:
            return PhaseLabelBuildResult(label, None, label.reason)
        example = build_phase_training_example(model_input, label)
        if example is None:
            return PhaseLabelBuildResult(label, None, "phase_label_not_matured")
        return PhaseLabelBuildResult(label, example, None)
