"""Layer 1 candidate feature catalog and deterministic dependency graph."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from hats_api.layer1.contracts import MarketDimension
from hats_api.layer1.direction_features import DIRECTION_FEATURE_DEFINITIONS
from hats_api.layer1.environmental_stability_features import (
    ENVIRONMENTAL_STABILITY_FEATURE_DEFINITIONS,
)
from hats_api.layer1.market_structure_features import MARKET_STRUCTURE_FEATURE_DEFINITIONS
from hats_api.layer1.trend_features import TREND_BASE_FEATURE_DEFINITIONS
from hats_api.layer1.trend_structure_features import TREND_STRUCTURE_FEATURE_DEFINITIONS
from hats_api.layer1.volatility_features import VOLATILITY_FEATURE_DEFINITIONS


class FeatureReadiness(StrEnum):
    CANDIDATE = "candidate"


class FeatureCatalogError(ValueError):
    """Raised when the Layer 1 feature catalog or dependency graph is invalid."""


@dataclass(frozen=True, slots=True)
class Layer1FeatureSpec:
    feature_id: str
    version: str
    dimension_targets: tuple[MarketDimension, ...]
    unit: str
    description: str
    dependencies: tuple[str, ...]
    readiness: FeatureReadiness = FeatureReadiness.CANDIDATE


def _dependencies(feature_id: str) -> tuple[str, ...]:
    if feature_id.startswith("L1.DIR."):
        if feature_id.endswith("NET_DISPLACEMENT"):
            return ("P.RETURN.LOG",)
        if feature_id.endswith("NORMALIZED_DISPLACEMENT"):
            return ("P.RETURN.LOG", "P.ROLLING.DISPERSION")
        if feature_id.endswith("PATH_EFFICIENCY"):
            return ("P.RETURN.LOG", "P.RETURN.ABS")
        if feature_id.endswith("CONSISTENCY"):
            return ("P.RETURN.SIGN",)
        return ("P.RETURN.SIGN", "P.STATE.HISTORY")

    if feature_id.startswith("L1.TREND."):
        if feature_id.endswith("DIRECTIONAL_MAGNITUDE"):
            return ("P.RETURN.LOG",)
        if feature_id.endswith("MOVEMENT_CONSISTENCY"):
            return ("P.RETURN.LOG", "P.RETURN.ABS")
        if feature_id.endswith("PERSISTENCE"):
            return ("P.RETURN.SIGN", "P.STATE.HISTORY")
        return ("P.STRUCT.SWING", "P.STRUCT.LEG", "P.TIME.ELAPSED")

    if feature_id.startswith("L1.VOL."):
        if feature_id.endswith("RANGE_BASED"):
            return ("P.VOL.RANGE",)
        if feature_id.endswith("TRUE_RANGE"):
            return ("P.VOL.TRUE_RANGE",)
        if feature_id.endswith(("RELATIVE", "PERCENTILE")):
            return ("P.VOL.REALIZED", "P.ROLLING.MEDIAN")
        if feature_id.endswith("REALIZED"):
            return ("P.VOL.REALIZED",)
        return ("P.VOL.REALIZED", "P.ROLLING.WINDOW")

    if feature_id.startswith("L1.STRUCT."):
        if ".LEG." in feature_id:
            return ("P.STRUCT.SWING", "P.STRUCT.LEG", "P.TIME.ELAPSED")
        if "HIGHER_HIGH" in feature_id or "LOWER_LOW" in feature_id:
            return ("P.STRUCT.SWING", "P.STATE.HISTORY")
        if ".RANGE." in feature_id:
            return ("P.STRUCT.SWING", "P.STRUCT.RANGE")
        if ".BREAKOUT." in feature_id:
            return ("P.STRUCT.SWING", "P.STRUCT.RANGE", "P.STRUCT.BREAKOUT")

    if feature_id.startswith("L1.STABILITY."):
        if feature_id.startswith("L1.STABILITY.RETURN_"):
            return (
                "P.RETURN.LOG",
                "P.RETURN.ABS",
                "P.ROLLING.DISPERSION",
                "P.ROLLING.MEDIAN",
            )
        if feature_id.startswith("L1.STABILITY.VOLATILITY_"):
            return (
                "P.VOL.REALIZED",
                "P.ROLLING.DISPERSION",
                "P.ROLLING.MEDIAN",
            )
        if feature_id.startswith("L1.STABILITY.SPREAD_"):
            return (
                "P.MARKET.SPREAD",
                "P.ROLLING.DISPERSION",
                "P.ROLLING.MEDIAN",
            )

    raise FeatureCatalogError(f"no dependency declaration for feature {feature_id}")


def _dimensions(feature_id: str) -> tuple[MarketDimension, ...]:
    if feature_id.startswith("L1.DIR."):
        return (MarketDimension.DIRECTION,)
    if feature_id.startswith("L1.TREND."):
        return (MarketDimension.TREND_STRENGTH,)
    if feature_id.startswith("L1.VOL."):
        if feature_id.endswith(("CHANGE", "ACCELERATION")):
            return (MarketDimension.VOLATILITY_DYNAMICS,)
        if feature_id.endswith("RATIO"):
            return (
                MarketDimension.VOLATILITY_CONDITION,
                MarketDimension.VOLATILITY_DYNAMICS,
            )
        return (MarketDimension.VOLATILITY_CONDITION,)
    if feature_id.startswith("L1.STRUCT."):
        return (MarketDimension.MARKET_STRUCTURE,)
    if feature_id.startswith("L1.STABILITY."):
        return (MarketDimension.ENVIRONMENTAL_STABILITY,)
    raise FeatureCatalogError(f"no dimension declaration for feature {feature_id}")


_PRIMITIVE_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    "S.QUOTE.EVENTS": (),
    "S.BAR.TIMESTAMP": (),
    "P.PRICE.MID_OHLC": ("S.QUOTE.EVENTS",),
    "P.PRICE.LOG_CLOSE": ("P.PRICE.MID_OHLC",),
    "P.RETURN.LOG": ("P.PRICE.LOG_CLOSE",),
    "P.RETURN.ABS": ("P.RETURN.LOG",),
    "P.RETURN.SIGN": ("P.RETURN.LOG",),
    "P.ROLLING.WINDOW": ("P.RETURN.LOG",),
    "P.ROLLING.MEDIAN": ("P.ROLLING.WINDOW",),
    "P.ROLLING.DISPERSION": ("P.ROLLING.WINDOW",),
    "P.VOL.REALIZED": ("P.RETURN.LOG", "P.ROLLING.WINDOW"),
    "P.VOL.RANGE": ("P.PRICE.MID_OHLC",),
    "P.VOL.TRUE_RANGE": ("P.PRICE.MID_OHLC",),
    "P.STRUCT.SWING": ("P.PRICE.LOG_CLOSE",),
    "P.STRUCT.LEG": ("P.STRUCT.SWING",),
    "P.STRUCT.RANGE": ("P.STRUCT.SWING",),
    "P.STRUCT.BREAKOUT": ("P.STRUCT.RANGE", "P.PRICE.LOG_CLOSE"),
    "P.STATE.HISTORY": ("P.RETURN.SIGN",),
    "P.TIME.ELAPSED": ("S.BAR.TIMESTAMP",),
    "P.MARKET.SPREAD": ("S.QUOTE.EVENTS",),
}


_ALL_DEFINITIONS = (
    *DIRECTION_FEATURE_DEFINITIONS,
    *TREND_BASE_FEATURE_DEFINITIONS,
    *TREND_STRUCTURE_FEATURE_DEFINITIONS,
    *VOLATILITY_FEATURE_DEFINITIONS,
    *MARKET_STRUCTURE_FEATURE_DEFINITIONS,
    *ENVIRONMENTAL_STABILITY_FEATURE_DEFINITIONS,
)

FEATURE_SPECS: tuple[Layer1FeatureSpec, ...] = tuple(
    Layer1FeatureSpec(
        feature_id=definition.feature_id,
        version=definition.version,
        dimension_targets=_dimensions(definition.feature_id),
        unit=definition.unit,
        description=definition.description,
        dependencies=_dependencies(definition.feature_id),
    )
    for definition in _ALL_DEFINITIONS
)

FEATURE_SPEC_BY_ID: Mapping[str, Layer1FeatureSpec] = MappingProxyType(
    {spec.feature_id: spec for spec in FEATURE_SPECS}
)

_FEATURE_DEPENDENCIES = {
    spec.feature_id: spec.dependencies for spec in FEATURE_SPECS
}
DEPENDENCY_GRAPH: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {**_PRIMITIVE_DEPENDENCIES, **_FEATURE_DEPENDENCIES}
)


def validate_feature_catalog(
    specs: tuple[Layer1FeatureSpec, ...] = FEATURE_SPECS,
    graph: Mapping[str, tuple[str, ...]] = DEPENDENCY_GRAPH,
) -> None:
    """Validate uniqueness, declared dependencies, and acyclic graph structure."""
    identifiers = tuple(spec.feature_id for spec in specs)
    if len(set(identifiers)) != len(identifiers):
        raise FeatureCatalogError("feature IDs must be unique")
    if len(specs) != 39:
        raise FeatureCatalogError("the candidate feature catalog must contain 39 features")
    if set(identifiers) != set(_FEATURE_DEPENDENCIES):
        raise FeatureCatalogError("feature catalog and dependency declarations differ")
    for node, dependencies in graph.items():
        for dependency in dependencies:
            if dependency not in graph:
                raise FeatureCatalogError(
                    f"dependency {dependency} referenced by {node} is not declared"
                )
    topological_order(graph)


def topological_order(
    graph: Mapping[str, tuple[str, ...]] = DEPENDENCY_GRAPH,
) -> tuple[str, ...]:
    """Return deterministic dependency-first order; reject cycles and unknown nodes."""
    state: dict[str, int] = {}
    ordered: list[str] = []

    def visit(node: str) -> None:
        marker = state.get(node, 0)
        if marker == 1:
            raise FeatureCatalogError(f"dependency cycle detected at {node}")
        if marker == 2:
            return
        if node not in graph:
            raise FeatureCatalogError(f"dependency node {node} is not declared")
        state[node] = 1
        for dependency in sorted(graph[node]):
            visit(dependency)
        state[node] = 2
        ordered.append(node)

    for node in sorted(graph):
        visit(node)
    return tuple(ordered)


def features_for_dimension(
    dimension: MarketDimension,
) -> tuple[Layer1FeatureSpec, ...]:
    """Return candidate features targeting one independent classification task."""
    return tuple(
        spec for spec in FEATURE_SPECS if dimension in spec.dimension_targets
    )


validate_feature_catalog()
