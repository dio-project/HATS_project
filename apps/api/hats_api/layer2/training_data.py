"""Causal supervised-sample assembly from Layer 1 and future market candles."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timedelta
from decimal import Decimal

from hats_api.layer1.contracts import (
    DirectionClass,
    Layer1Assessment,
    Layer1Timeframe,
    MarketDimension,
)
from hats_api.layer1.market_primitives import MidpointOHLC
from hats_api.layer2.contracts import Layer2TrainingSample
from hats_api.layer2.features import build_layer2_feature_vector
from hats_api.layer2.labeling import Layer2ForwardLabelPolicy, label_forward_outcome
from hats_api.layer2.outcome import measure_forward_outcome


class Layer2TrainingDataError(ValueError):
    """Layer 1 context and future outcome cannot form one causal sample."""


def build_layer2_training_sample(
    assessment: Layer1Assessment,
    *,
    future_bars: Sequence[MidpointOHLC],
    expected_interval: timedelta,
    atr_at_reference: Decimal,
    reference_context_available_at_utc: datetime,
    session_close_time_utc: datetime,
    session_schedule_version: str,
    label_policy: Layer2ForwardLabelPolicy,
    prior_range_high: Decimal | None = None,
    prior_range_low: Decimal | None = None,
    prior_structure_invalidation: Decimal | None = None,
) -> Layer2TrainingSample:
    """Pair current Layer 1 context with a label measured only from future bars.

    The Intermediate Layer 1 direction is the trend anchor for tactical phase
    labels. Macro and Micro context remain model inputs. This keeps the target
    direction stable while preserving the complete hierarchical context.
    """
    features = build_layer2_feature_vector(assessment)
    intermediate_direction = next(
        (
            item
            for item in assessment.dimensions
            if item.dimension is MarketDimension.DIRECTION
            and item.timeframe is Layer1Timeframe.INTERMEDIATE
        ),
        None,
    )
    if intermediate_direction is None or not isinstance(
        intermediate_direction.published_class,
        DirectionClass,
    ):
        raise Layer2TrainingDataError(
            "a published Intermediate Layer 1 direction is required for phase labels"
        )
    outcome = measure_forward_outcome(
        symbol=assessment.symbol,
        source_assessment_id=assessment.assessment_id,
        reference_time_utc=assessment.reference_time_utc,
        trend_direction=intermediate_direction.published_class,
        future_bars=future_bars,
        expected_interval=expected_interval,
        atr_at_reference=atr_at_reference,
        reference_context_available_at_utc=reference_context_available_at_utc,
        session_close_time_utc=session_close_time_utc,
        session_schedule_version=session_schedule_version,
        prior_range_high=prior_range_high,
        prior_range_low=prior_range_low,
        prior_structure_invalidation=prior_structure_invalidation,
    )
    label = label_forward_outcome(outcome, policy=label_policy)
    try:
        return Layer2TrainingSample(features=features, label=label)
    except ValueError as exc:
        raise Layer2TrainingDataError(
            "Layer 1 feature context and future outcome label are misaligned"
        ) from exc
