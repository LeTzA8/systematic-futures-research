"""Authoritative point-in-time feature vocabulary for Setup Architecture V2.

The existing slicer registry remains the compatibility contract for historical
research.  This module adds the semantic metadata that a saved
``SetupDefinition`` needs: when the fact is known, whether it is safe to use
as a signal condition, and how feasible it is to apply outside the research
environment.  Dashboard help and the V2 API read this catalog rather than
duplicating labels in JavaScript.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


CATALOG_VERSION = "setup-v2-2026-10-03"


class Deployability(str, Enum):
    """Human feasibility of a valid point-in-time predicate."""

    MANUAL = "MANUAL"
    ASSISTED = "ASSISTED"
    AUTOMATED = "AUTOMATED"


class ResearchRole(str, Enum):
    ORIGIN_GATING = "ORIGIN_GATING"
    ORIGIN_ATTRIBUTE = "ORIGIN_ATTRIBUTE"
    CONTEXT = "CONTEXT"
    DERIVED_CONTEXT = "DERIVED_CONTEXT"


@dataclass(frozen=True)
class FeatureDefinition:
    """Versioned metadata for one feature ID.

    ``point_in_time`` is deliberately independent of deployability.  A value
    can be objectively available at decision time yet require an indicator or
    automation to evaluate reliably.
    """

    id: str
    label: str
    category: str
    description: str
    data_type: str
    allowed_operators: tuple[str, ...]
    known_at: str
    point_in_time: bool
    deployability: Deployability
    research_role: ResearchRole
    source: str
    source_version: str = CATALOG_VERSION
    unit: str | None = None
    allowed_values: tuple[Any, ...] | None = None
    searchable: bool = True
    value_hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["deployability"] = self.deployability.value
        result["research_role"] = self.research_role.value
        result["allowed_operators"] = list(self.allowed_operators)
        if self.allowed_values is not None:
            result["allowed_values"] = list(self.allowed_values)
        return result


# Explicit origin gates that were formerly implicit in the phrase "canonical setup".  They are true for every row
# in the universe because the universe is a materialization of the signal source's output; their values are not
# reverse-engineered from outcomes.
_ORIGIN_GATES: tuple[FeatureDefinition, ...] = (
    FeatureDefinition(
        "origin.signal_event",
        "Signal event",
        "Setup Origin",
        "The row was emitted by the configured signal source, and its order was created one minute after the "
        "confirming bar completed.",
        "bool", ("=",), "order_creation_ts", True, Deployability.ASSISTED,
        ResearchRole.ORIGIN_GATING, "canonical setup event",
        allowed_values=(True,), searchable=False,
    ),
    FeatureDefinition(
        "origin.positive_structural_risk",
        "Positive structural stop risk",
        "Setup Origin",
        "The entry price and the structural stop form strictly positive initial risk.",
        "bool", ("=",), "order_creation_ts", True, Deployability.MANUAL,
        ResearchRole.ORIGIN_GATING, "canonical setup event",
        allowed_values=(True,), searchable=False,
    ),
)

# These facts are documented so consumers do not mistake every canonical-data
# column for a selectable signal feature.  They are intentionally excluded by
# the SetupDefinition point-in-time guard.
_NON_SIGNAL_FEATURES: tuple[FeatureDefinition, ...] = (
    FeatureDefinition(
        "outcome.first_stop_touch_ts_1s",
        "First one-second stop touch",
        "Post-entry Outcome",
        "First observed one-second timestamp at which the structural stop was touched. It is a forward outcome audit field, not setup context.",
        "timestamp", ("=",), "after entry", False, Deployability.AUTOMATED,
        ResearchRole.DERIVED_CONTEXT, "canonical post-entry path audit", searchable=False,
    ),
)


def _catalog_from_compatibility_registry() -> tuple[FeatureDefinition, ...]:
    """Adapt existing persisted feature/filter definitions without changing them."""

    # Import here so read-side catalog users do not make the dashboard import
    # graph a requirement of this module.
    from src.replay.slicing import FILTER_DEFINITIONS

    manual = {"instrument", "side"}
    assisted = {"setup_sequence", "risk_ticks"}
    items: list[FeatureDefinition] = []
    for field, dim in FILTER_DEFINITIONS.items():
        # Session date partitions history; it is not a market setup predicate.
        if field == "session_date":
            items.append(FeatureDefinition(
                field, dim.label, "Research Period", dim.description or "Historical session date.",
                dim.value_type, tuple(dim.allowed_operators), "session open", True,
                Deployability.MANUAL, ResearchRole.CONTEXT, "canonical setup event",
                unit=dim.unit, allowed_values=dim.allowed_values, searchable=False, value_hint=dim.input_hint,
            ))
            continue

        if field == "setup_sequence":
            description = (
                "Canonical setup sequence: row number within session_date ordered by "
                "order_creation_ts then setup_id. It counts all canonical events, "
                "not only events matching a selected setup definition."
            )
            known_at = "order_creation_ts"
            role = ResearchRole.ORIGIN_ATTRIBUTE
        elif field in {"instrument", "side"}:
            description = dim.description or f"Signal-emitted {dim.label.lower()} for the opportunity."
            known_at = "order_creation_ts"
            role = ResearchRole.ORIGIN_ATTRIBUTE
        else:
            description = dim.description or f"Point-in-time derived context: {dim.label}."
            known_at = "order_creation_ts"
            role = ResearchRole.DERIVED_CONTEXT if dim.source == "setup_features" else ResearchRole.CONTEXT

        if field in manual:
            deployability = Deployability.MANUAL
        elif field in assisted or dim.source == "setup_features":
            deployability = Deployability.ASSISTED
        else:
            deployability = Deployability.ASSISTED
        unit = dim.unit
        if unit is None and dim.quantity:
            unit = {
                "ticks": "ticks",
                "bars": "bars",
                "minutes": "minutes",
                "fraction": "fraction",
                "return": "decimal proportion",
            }.get(dim.quantity, dim.quantity)
        if unit is None and dim.value_type == "int":
            unit = "ordinal"
        items.append(FeatureDefinition(
            field, dim.label, dim.category, description, dim.value_type,
            tuple(dim.allowed_operators), known_at, True, deployability, role,
            {"canonical": "canonical setup event", "setup_features": "point-in-time feature builder"}[dim.source],
            unit=unit, allowed_values=dim.allowed_values, searchable=True, value_hint=dim.input_hint,
        ))
    return tuple(items)


def feature_catalog() -> dict[str, FeatureDefinition]:
    """Return the authoritative, immutable-in-process catalog keyed by feature ID."""

    definitions = (*_ORIGIN_GATES, *_NON_SIGNAL_FEATURES, *_catalog_from_compatibility_registry())
    result = {definition.id: definition for definition in definitions}
    if len(result) != len(definitions):
        raise RuntimeError("Feature Catalog contains duplicate IDs")
    return result


def list_feature_definitions(*, selectable_only: bool = False) -> list[dict[str, Any]]:
    """JSON-safe catalog order for APIs and feature-help UI."""

    rows = [d for d in feature_catalog().values() if not selectable_only or (d.point_in_time and d.searchable)]
    return [definition.to_dict() for definition in sorted(rows, key=lambda item: (item.category, item.label, item.id))]


def get_feature_definition(feature_id: str) -> FeatureDefinition:
    try:
        return feature_catalog()[feature_id]
    except KeyError as exc:
        raise ValueError(f"Unknown Feature Catalog ID '{feature_id}'") from exc


def validate_catalog() -> None:
    """Fail fast for malformed catalog entries; used by focused tests and APIs."""

    for definition in feature_catalog().values():
        if not definition.description.strip():
            raise ValueError(f"Feature '{definition.id}' has no description")
        if not definition.known_at.strip():
            raise ValueError(f"Feature '{definition.id}' has no known_at declaration")
        if not definition.allowed_operators:
            raise ValueError(f"Feature '{definition.id}' allows no operators")
        if definition.data_type in {"int", "number"} and not definition.unit:
            raise ValueError(f"Numeric feature '{definition.id}' has no unit")
