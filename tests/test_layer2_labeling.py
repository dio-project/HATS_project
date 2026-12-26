import hashlib
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.features import FeatureSnapshot
from hats_api.layer1.contracts import (
    AssessmentAvailability,
    DimensionAssessment,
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
from hats_api.layer2.labeling import PhaseLabelingError, PhaseLabelingService
from hats_api.layer2.labels import PhaseLabelCosts
from hats_api.layer2.model_contract import PHASE_FEATURES, build_phase_model_contract


REFERENCE = datetime(2026, 1, 5, 9, tzinfo=UTC)
SOURCE = "label-feed"
SYMBOL = "EURUSD"
SESSION = "broker-session-2026-01-05"


class FakeCandleRangeSource:
    def __init__(self, rows):
        self.rows = rows

    def get_candles_range(
        self,
        symbol,
        timeframe,
        source,
        start_time_utc,
        end_time_utc,
        *,
        limit,
    ):
        assert symbol == SYMBOL
        assert timeframe == "1h"
        assert source == SOURCE
        selected = [
            row
            for row in self.rows
            if start_time_utc <= datetime.fromisoformat(row["open_time_utc"]) < end_time_utc
        ]
        return selected[:limit]


class FakeSessionResolver:
    def __init__(self, cross_session=False):
        self.cross_session = cross_session

    def session_id_for(self, symbol, timestamp_utc):
        if self.cross_session and timestamp_utc > REFERENCE + timedelta(hours=2):
            return "next-session"
        return SESSION


def layer1_context():
    dimensions = []
    selections = {
        MarketDimension.DIRECTION: (DirectionClass.BULLISH, DirectionClass),
        MarketDimension.MARKET_STRUCTURE: (MarketStructureClass.TRENDING, MarketStructureClass),
        MarketDimension.TREND_STRENGTH: (TrendStrengthClass.MODERATE, TrendStrengthClass),
        MarketDimension.VOLATILITY_CONDITION: (VolatilityConditionClass.NORMAL, VolatilityConditionClass),
        MarketDimension.ENVIRONMENTAL_STABILITY: (EnvironmentalStabilityClass.STABLE, EnvironmentalStabilityClass),
    }
    for dimension, (selected, enum_type) in selections.items():
        remainder = Decimal("0.10")
        probabilities = {item.value: remainder for item in enum_type}
        confidence = Decimal(1) - remainder * Decimal(len(probabilities) - 1)
        probabilities[selected.value] = confidence
        dimensions.append(
            DimensionAssessment(
                dimension=dimension,
                timeframe=Layer1Timeframe.MICRO,
                candidate_class=selected,
                published_class=selected,
                class_probabilities=probabilities,
                confidence=confidence,
                candidate_margin=confidence - remainder,
                input_quality=FeatureEligibility.ELIGIBLE,
            )
        )
    return Layer1Assessment(
        assessment_id="layer1-label-context",
        symbol=SYMBOL,
        source=SOURCE,
        reference_time_utc=REFERENCE,
        available_at_utc=REFERENCE + timedelta(minutes=1),
        feature_set_version="layer1-candidate-v1",
        model_bundle_version="layer1-bundle-1",
        availability=AssessmentAvailability.DEGRADED,
        dimensions=tuple(dimensions),
    )


def candle_row(open_time, *, high, low, close):
    return {
        "symbol": SYMBOL,
        "source": SOURCE,
        "timeframe": "1h",
        "open_time_utc": open_time.isoformat(),
        "close_time_utc": (open_time + timedelta(hours=1)).isoformat(),
        "high": high,
        "low": low,
        "close": close,
    }


def market_rows():
    prior = [
        candle_row(
            REFERENCE - timedelta(hours=20 - index),
            high="1.10020",
            low="1.09980",
            close="1.10000",
        )
        for index in range(20)
    ]
    future = [
        candle_row(
            REFERENCE + timedelta(hours=index),
            high=high,
            low=low,
            close=high,
        )
        for index, (high, low) in enumerate(
            [
                ("1.10030", "1.09980"),
                ("1.10110", "1.10000"),
                ("1.10120", "1.10020"),
                ("1.10130", "1.10030"),
            ]
        )
    ]
    return prior + future


def feature_snapshot():
    layer_view = {name: "0.1" for name in PHASE_FEATURES}
    features = {"atr_14": "0.00100", "range_position_20": "0.50"}
    serialized = json.dumps(
        {"features": features, "layer_views": {"layer2_phase": layer_view}},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return FeatureSnapshot(
        feature_set_version="core-v1",
        symbol=SYMBOL,
        timeframe="1h",
        source=SOURCE,
        candle_open_time_utc=REFERENCE - timedelta(hours=1),
        candle_close_time_utc=REFERENCE,
        input_window_start_utc=REFERENCE - timedelta(hours=50),
        input_digest="a" * 64,
        feature_digest=hashlib.sha256(serialized.encode()).hexdigest(),
        computed_at_utc=REFERENCE + timedelta(minutes=5),
        input_count=50,
        features=features,
        layer_views={"layer2_phase": layer_view},
    )


def service(rows=None, resolver=None):
    contract = build_phase_model_contract(
        model_id="phase-training",
        model_version="dataset-v1",
        maximum_snapshot_age_seconds=3600,
    )
    return PhaseLabelingService(
        FakeCandleRangeSource(rows if rows is not None else market_rows()),
        contract,
        resolver or FakeSessionResolver(),
    )


def costs():
    return PhaseLabelCosts(
        spread=Decimal("0.00005"),
        commission=Decimal("0.00001"),
        slippage=Decimal("0.00004"),
    )


def test_labeling_service_builds_cost_aware_training_example():
    result = service().build(feature_snapshot(), layer1_context(), costs=costs())

    assert result.exclusion_reason is None
    assert result.label is not None
    assert result.example is not None
    assert result.example.label.value == "trend_continuation"
    assert result.example.symbol == SYMBOL
    assert result.example.source == SOURCE
    assert result.example.session_id == SESSION


def test_labeling_service_excludes_missing_prior_history():
    result = service(market_rows()[:10]).build(
        feature_snapshot(),
        layer1_context(),
        costs=costs(),
    )
    assert result.example is None
    assert result.exclusion_reason == "incomplete_prior_20_bar_context"


def test_labeling_service_excludes_cross_session_forward_labels():
    result = service(resolver=FakeSessionResolver(cross_session=True)).build(
        feature_snapshot(),
        layer1_context(),
        costs=costs(),
    )
    assert result.example is None
    assert result.label is not None
    assert result.exclusion_reason == "forward_horizon_crosses_broker_session"


def test_labeling_service_rejects_misaligned_layer1_provenance():
    other_source = layer1_context().model_copy(update={"source": "other-feed"})
    with pytest.raises(PhaseLabelingError, match="symbol, source and reference"):
        service().build(feature_snapshot(), other_source, costs=costs())
