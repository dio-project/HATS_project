from hats_api.layer1.training_schema import (
    ANALYTICAL_SOURCE_TIMEFRAMES,
    TRAINING_FEATURE_IDS,
    TRAINING_FEATURE_SCHEMA_VERSION,
    TRAINING_LABEL_IDS,
)


def test_training_schema_has_three_timeframe_projections_and_tick_enriched_micro():
    assert ANALYTICAL_SOURCE_TIMEFRAMES == {
        "macro": "1d", "intermediate": "4h", "micro": "1h"
    } or {key.value: value for key, value in ANALYTICAL_SOURCE_TIMEFRAMES.items()} == {
        "macro": "1d", "intermediate": "4h", "micro": "1h"
    }
    assert TRAINING_FEATURE_SCHEMA_VERSION == "l1-tick-enriched-1h-v1"
    assert len(TRAINING_FEATURE_IDS) == 130
    assert len(set(TRAINING_FEATURE_IDS)) == 130
    assert len(TRAINING_LABEL_IDS) == 18
    assert any(item.startswith("micro.L1.TICK.") for item in TRAINING_FEATURE_IDS)
    assert not any(item.startswith("macro.L1.TICK.") for item in TRAINING_FEATURE_IDS)
    assert not any(item.startswith("intermediate.L1.TICK.") for item in TRAINING_FEATURE_IDS)
