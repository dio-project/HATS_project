from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from hats_api.layer1.contracts import (
    DirectionClass,
    EnvironmentalStabilityClass,
    MarketStructureClass,
    TrendStrengthClass,
    VolatilityConditionClass,
)
from hats_api.layer2.contracts import MarketPhase, PhaseDirection
from hats_api.layer2.labels import (
    label_market_phase,
    PhaseLabelBar,
    PhaseLabelConfig,
    PhaseLabelContext,
    PhaseLabelCosts,
    PhaseLabelError,
)


REFERENCE = datetime(2026, 1, 5, 9, tzinfo=UTC)
SESSION = "broker-session-2026-01-05"
COSTS = PhaseLabelCosts(
    spread=Decimal("0.00005"),
    commission=Decimal("0.00001"),
    slippage=Decimal("0.00004"),
)


def context(**overrides):
    payload = {
        "symbol": "EURUSD",
        "source": "test-feed",
        "reference_time_utc": REFERENCE,
        "session_id": SESSION,
        "close": Decimal("1.10000"),
        "atr": Decimal("0.00100"),
        "market_structure": MarketStructureClass.TRENDING,
        "direction": DirectionClass.BULLISH,
        "trend_strength": TrendStrengthClass.MODERATE,
        "volatility_condition": VolatilityConditionClass.NORMAL,
        "environmental_stability": EnvironmentalStabilityClass.STABLE,
        "range_high": Decimal("1.10500"),
        "range_low": Decimal("1.09500"),
        "range_position": Decimal("0.50"),
        "pullback_depth_atr": Decimal("0.10"),
    }
    payload.update(overrides)
    return PhaseLabelContext(**payload)


def bars(*, highs, lows, session_id=SESSION):
    return tuple(
        PhaseLabelBar(
            close_time_utc=REFERENCE + timedelta(hours=index + 1),
            high=Decimal(high),
            low=Decimal(low),
            close=Decimal(high),
            session_id=session_id,
        )
        for index, (high, low) in enumerate(zip(highs, lows, strict=True))
    )


def test_trend_continuation_label_requires_cost_adjusted_target_before_stop():
    future = bars(
        highs=["1.10030", "1.10110", "1.10120", "1.10130"],
        lows=["1.09980", "1.10000", "1.10020", "1.10030"],
    )

    result = label_market_phase(context(), future, costs=COSTS)

    assert result.phase is MarketPhase.TREND_CONTINUATION
    assert result.direction is PhaseDirection.BULLISH
    assert result.reason == "net_edge_target_reached_before_adverse_barrier"


def test_trend_pullback_uses_only_reference_time_pullback_depth():
    future = bars(
        highs=["1.10030", "1.10110", "1.10120", "1.10130"],
        lows=["1.09980", "1.10000", "1.10020", "1.10030"],
    )

    result = label_market_phase(
        context(pullback_depth_atr=Decimal("0.50")),
        future,
        costs=COSTS,
    )

    assert result.phase is MarketPhase.TREND_PULLBACK


def test_breakout_label_requires_follow_through():
    future = bars(
        highs=["1.10580", "1.10620", "1.10630", "1.10640"],
        lows=["1.10520", "1.10550", "1.10560", "1.10570"],
    )

    result = label_market_phase(
        context(
            close=Decimal("1.10520"),
            market_structure=MarketStructureClass.TRANSITIONAL,
            direction=DirectionClass.BULLISH,
            range_high=Decimal("1.10500"),
            range_low=Decimal("1.09500"),
        ),
        future,
        costs=COSTS,
    )

    assert result.phase is MarketPhase.BREAKOUT
    assert result.direction is PhaseDirection.BULLISH


def test_range_rotation_requires_edge_location_and_cost_adjusted_reversion():
    future = bars(
        highs=["1.09950", "1.10010", "1.10020", "1.10030"],
        lows=["1.09820", "1.09850", "1.09900", "1.09920"],
    )

    result = label_market_phase(
        context(
            close=Decimal("1.09850"),
            market_structure=MarketStructureClass.RANGING,
            direction=DirectionClass.BULLISH,
            range_high=Decimal("1.10200"),
            range_low=Decimal("1.09800"),
            range_position=Decimal("0.125"),
        ),
        future,
        costs=COSTS,
    )

    assert result.phase is MarketPhase.RANGE_ROTATION
    assert result.direction is PhaseDirection.BULLISH


def test_mid_range_is_explicit_no_trade():
    future = bars(
        highs=["1.10020", "1.10030", "1.10040", "1.10050"],
        lows=["1.09980", "1.09970", "1.09960", "1.09950"],
    )

    result = label_market_phase(
        context(
            market_structure=MarketStructureClass.RANGING,
            direction=DirectionClass.NEUTRAL,
        ),
        future,
        costs=COSTS,
    )

    assert result.phase is MarketPhase.NO_TRADE
    assert result.reason == "range_midpoint_has_no_clear_rotation_edge"


def test_same_bar_target_stop_ambiguity_is_conservatively_no_trade():
    future = bars(
        highs=["1.10100", "1.10020", "1.10020", "1.10020"],
        lows=["1.09900", "1.09980", "1.09980", "1.09980"],
    )

    result = label_market_phase(context(), future, costs=COSTS)

    assert result.phase is MarketPhase.NO_TRADE
    assert result.reason == "ambiguous_same_bar_barrier"


def test_incomplete_or_cross_session_horizons_are_excluded():
    incomplete = label_market_phase(
        context(),
        bars(highs=["1.10010"], lows=["1.09990"]),
        costs=COSTS,
    )
    assert incomplete.phase is None
    assert incomplete.reason == "incomplete_forward_horizon"

    cross_session = label_market_phase(
        context(),
        bars(
            highs=["1.10010", "1.10020", "1.10030", "1.10040"],
            lows=["1.09990", "1.09980", "1.09970", "1.09960"],
            session_id="next-broker-session",
        ),
        costs=COSTS,
    )
    assert cross_session.phase is None
    assert cross_session.reason == "forward_horizon_crosses_broker_session"


def test_future_bars_must_be_strictly_ordered_after_reference():
    invalid = (
        PhaseLabelBar(
            close_time_utc=REFERENCE,
            high=Decimal("1.10100"),
            low=Decimal("1.09900"),
            close=Decimal("1.10000"),
            session_id=SESSION,
        ),
    ) * 4
    with pytest.raises(PhaseLabelError, match="strictly after"):
        label_market_phase(context(), invalid, costs=COSTS)


def test_phase_label_config_rejects_invalid_thresholds():
    with pytest.raises(PhaseLabelError, match="horizon_bars"):
        PhaseLabelConfig(horizon_bars=0)
    with pytest.raises(PhaseLabelError, match="range_edge_fraction"):
        PhaseLabelConfig(range_edge_fraction=Decimal("0.5"))



def test_direction_conflicting_with_layer1_is_labelled_no_trade():
    future = bars(
        highs=["1.10580", "1.10620", "1.10630", "1.10640"],
        lows=["1.10520", "1.10550", "1.10560", "1.10570"],
    )
    result = label_market_phase(
        context(
            close=Decimal("1.10520"),
            market_structure=MarketStructureClass.TRANSITIONAL,
            direction=DirectionClass.BEARISH,
            range_high=Decimal("1.10500"),
            range_low=Decimal("1.09500"),
        ),
        future,
        costs=COSTS,
    )
    assert result.phase is MarketPhase.NO_TRADE
    assert result.reason == "phase_direction_conflicts_with_layer1_context"


def test_missing_future_1h_bar_excludes_the_label():
    irregular = (
        PhaseLabelBar(
            close_time_utc=REFERENCE + timedelta(hours=1),
            high=Decimal("1.10030"),
            low=Decimal("1.09980"),
            close=Decimal("1.10000"),
            session_id=SESSION,
        ),
        PhaseLabelBar(
            close_time_utc=REFERENCE + timedelta(hours=3),
            high=Decimal("1.10030"),
            low=Decimal("1.09980"),
            close=Decimal("1.10000"),
            session_id=SESSION,
        ),
        PhaseLabelBar(
            close_time_utc=REFERENCE + timedelta(hours=4),
            high=Decimal("1.10030"),
            low=Decimal("1.09980"),
            close=Decimal("1.10000"),
            session_id=SESSION,
        ),
        PhaseLabelBar(
            close_time_utc=REFERENCE + timedelta(hours=5),
            high=Decimal("1.10030"),
            low=Decimal("1.09980"),
            close=Decimal("1.10000"),
            session_id=SESSION,
        ),
    )
    result = label_market_phase(context(), irregular, costs=COSTS)
    assert result.phase is None
    assert result.reason == "forward_horizon_contains_missing_or_misaligned_1h_bars"


def test_range_context_rejects_inconsistent_position():
    with pytest.raises(PhaseLabelError, match="range_position"):
        label_market_phase(
            context(
                close=Decimal("1.09850"),
                market_structure=MarketStructureClass.RANGING,
                range_high=Decimal("1.10200"),
                range_low=Decimal("1.09800"),
                range_position=Decimal("0.50"),
            ),
            bars(
                highs=["1.09950", "1.10010", "1.10020", "1.10030"],
                lows=["1.09820", "1.09850", "1.09900", "1.09920"],
            ),
            costs=COSTS,
        )



@pytest.mark.parametrize(
    ("context_overrides", "expected_reason"),
    [
        (
            {"environmental_stability": EnvironmentalStabilityClass.UNSTABLE},
            "layer1_environmental_instability",
        ),
        (
            {"volatility_condition": VolatilityConditionClass.EXTREME},
            "layer1_extreme_volatility",
        ),
        (
            {"trend_strength": TrendStrengthClass.WEAK},
            "layer1_trend_strength_insufficient",
        ),
    ],
)
def test_layer1_environment_filters_create_no_trade_labels(
    context_overrides,
    expected_reason,
):
    future = bars(
        highs=["1.10030", "1.10110", "1.10120", "1.10130"],
        lows=["1.09980", "1.10000", "1.10020", "1.10030"],
    )
    result = label_market_phase(
        context(**context_overrides),
        future,
        costs=COSTS,
    )
    assert result.phase is MarketPhase.NO_TRADE
    assert result.reason == expected_reason
