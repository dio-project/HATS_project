import pytest

from hats_api.layer1.contracts import MarketDimension
from hats_api.layer1.feature_catalog import (
    DEPENDENCY_GRAPH,
    FEATURE_SPEC_BY_ID,
    FEATURE_SPECS,
    FeatureCatalogError,
    FeatureReadiness,
    features_for_dimension,
    topological_order,
    validate_feature_catalog,
)


def test_catalog_contains_all_39_unique_candidate_features():
    assert len(FEATURE_SPECS) == 39
    assert len(FEATURE_SPEC_BY_ID) == 39
    assert all(spec.readiness is FeatureReadiness.CANDIDATE for spec in FEATURE_SPECS)


@pytest.mark.parametrize(
    ("dimension", "expected_count"),
    [
        (MarketDimension.DIRECTION, 6),
        (MarketDimension.TREND_STRENGTH, 8),
        (MarketDimension.VOLATILITY_CONDITION, 6),
        (MarketDimension.VOLATILITY_DYNAMICS, 3),
        (MarketDimension.MARKET_STRUCTURE, 11),
        (MarketDimension.ENVIRONMENTAL_STABILITY, 6),
    ],
)
def test_features_are_assigned_to_the_correct_independent_dimensions(
    dimension, expected_count
):
    features = features_for_dimension(dimension)
    assert len(features) == expected_count
    assert all(dimension in feature.dimension_targets for feature in features)


def test_every_feature_dependency_is_declared_and_topologically_ordered():
    validate_feature_catalog()
    ordered = topological_order()
    positions = {node: index for index, node in enumerate(ordered)}

    assert set(ordered) == set(DEPENDENCY_GRAPH)
    for node, dependencies in DEPENDENCY_GRAPH.items():
        assert all(positions[dependency] < positions[node] for dependency in dependencies)


def test_feature_catalog_is_immutable():
    with pytest.raises(TypeError):
        FEATURE_SPEC_BY_ID["L1.DIR.NET_DISPLACEMENT"] = None


def test_dependency_graph_rejects_unknown_dependencies():
    with pytest.raises(FeatureCatalogError, match="not declared"):
        topological_order({"node": ("missing",)})


def test_dependency_graph_rejects_cycles():
    with pytest.raises(FeatureCatalogError, match="cycle detected"):
        topological_order({"first": ("second",), "second": ("first",)})


def test_catalog_rejects_duplicate_feature_ids():
    with pytest.raises(FeatureCatalogError, match="unique"):
        validate_feature_catalog((FEATURE_SPECS[0], FEATURE_SPECS[0]))


def test_feature_specs_expose_provenance_and_dependency_metadata():
    spec = FEATURE_SPEC_BY_ID["L1.STABILITY.SPREAD_SHOCK_FREQUENCY"]
    assert spec.version == "1.0.0"
    assert spec.dimension_targets == (MarketDimension.ENVIRONMENTAL_STABILITY,)
    assert spec.dependencies == (
        "P.MARKET.SPREAD",
        "P.ROLLING.DISPERSION",
        "P.ROLLING.MEDIAN",
    )



def test_volatility_ratio_supports_both_volatility_targets_but_change_is_dynamics_only():
    ratio = FEATURE_SPEC_BY_ID["L1.VOL.RATIO"]
    change = FEATURE_SPEC_BY_ID["L1.VOL.CHANGE"]
    assert ratio.dimension_targets == (
        MarketDimension.VOLATILITY_CONDITION,
        MarketDimension.VOLATILITY_DYNAMICS,
    )
    assert change.dimension_targets == (MarketDimension.VOLATILITY_DYNAMICS,)
