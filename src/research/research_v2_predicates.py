"""Research V2 predicate registry: the small, human-readable vocabulary the setup search may use.

Research V2 does NOT search the Feature Catalog.  It searches this explicit, version-controlled list, layered on
top of the catalog: every entry names one catalog feature, one operator and one value, in words a trader could
read off a chart.  Nothing is generated from the data: no ``SELECT DISTINCT``, no quantiles, no arbitrary
numeric thresholds.  The risk thresholds are a reviewable grid.  The grid below is illustrative.

Five families, each a single human concept:

====================  ==============================  ===========================================
family                catalog feature                 values
====================  ==============================  ===========================================
opportunity_sequence  ``setup_sequence``              1st / 2nd / 3rd-or-later of the session
market                ``instrument``                  ES / NQ
direction             ``side``                        Bullish (buy) / Bearish (sell)
weekday               ``session_weekday``             Monday ... Friday
risk_size             ``risk_ticks``                  >= 8 / 16 / 24 / 32 ticks (nested thresholds)
====================  ==============================  ===========================================

The origin gates (a signal event with positive structural risk) are NOT searchable: they hold for every
opportunity of ``canonical_setups_v1``.  A search result always shows them as *required origin conditions* next
to the 0-3 searched research conditions.

Bump :data:`REGISTRY_VERSION` whenever an entry, family or grid changes; the full list is snapshotted by a test so
adding a predicate is a deliberate, reviewable act.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from src.research.feature_catalog import feature_catalog, get_feature_definition
from src.research.setup_definitions import (
    OPPORTUNITY_UNIVERSE_ID,
    ORIGIN_GATE_FEATURE_IDS,
    Predicate,
    SetupDefinition,
)

REGISTRY_VERSION = "research-predicates-v1"
MAX_SEARCH_DEPTH = 3                      # additional research conditions on top of the required origin conditions

KIND_EXCLUSIVE = "exclusive"              # at most one value of the family can hold at once
KIND_NESTED = "nested_threshold"          # thresholds imply each other; only the strongest is kept


class ResearchPredicateError(ValueError):
    """An invalid or impossible research predicate combination."""


class ContradictionError(ResearchPredicateError):
    """Two values of one mutually exclusive family: no opportunity can satisfy both."""


@dataclass(frozen=True)
class ResearchFamily:
    id: str
    label: str
    feature_id: str
    kind: str
    description: str            # what the family means, relative to what
    rationale: str              # why it is chart-visible
    order: int

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "label": self.label, "feature_id": self.feature_id, "kind": self.kind,
                "description": self.description, "rationale": self.rationale}


@dataclass(frozen=True)
class ResearchPredicateDefinition:
    id: str
    feature_id: str
    label: str
    family: str
    operator: str
    value: Any
    display_text: str
    definition: str             # human-readable definition of exactly what is matched
    rationale: str              # chart-visible rationale
    exclusivity_group: str      # = family: predicates of one group are never combined
    human_visible: bool = True
    version: int = 1

    def catalog_predicate(self) -> Predicate:
        """The Feature Catalog predicate this entry stands for (validated by the catalog itself)."""
        return Predicate(self.feature_id, self.operator, self.value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "feature_id": self.feature_id, "label": self.label, "family": self.family,
            "operator": self.operator, "value": self.value, "display_text": self.display_text,
            "definition": self.definition, "rationale": self.rationale, "exclusivity_group": self.exclusivity_group,
            "human_visible": self.human_visible, "version": self.version,
        }


# ---------------------------------------------------------------------------
# Families (this order is the canonical order of a conjunction)
# ---------------------------------------------------------------------------

FAMILIES: tuple[ResearchFamily, ...] = (
    ResearchFamily(
        "opportunity_sequence", "Opportunity sequence", "setup_sequence", KIND_EXCLUSIVE,
        "Where the opportunity falls among the session's opportunities, ordered by order-creation time. The count "
        "is over the FULL opportunity stream before any setup filter, so a filter never renumbers it (a setup that "
        "matches only the 3rd and 7th opportunity of a session still reports 3 and 7).",
        "A trader counts the signals of the session as they appear.", 1),
    ResearchFamily(
        "market", "Market", "instrument", KIND_EXCLUSIVE,
        "Which market the setup is traded on.",
        "Visible on the chart.", 2),
    ResearchFamily(
        "direction", "Direction", "side", KIND_EXCLUSIVE,
        "Bullish setups buy; Bearish setups sell.",
        "The direction of the order is stated on the chart.", 3),
    ResearchFamily(
        "weekday", "Weekday", "session_weekday", KIND_EXCLUSIVE,
        "Weekday of the trading session date (Monday to Friday).",
        "The weekday is read off the calendar.", 4),
    ResearchFamily(
        "risk_size", "Risk size", "risk_ticks", KIND_NESTED,
        "Distance from the entry price to the structural stop, in ticks (0.25 index points each; "
        "4 ticks = 1 point). Ticks are not dollars (an ES tick and an NQ tick are worth different money) and the same tick "
        "count means a different relative move as price levels change. Only a small grid is offered.",
        "The stop distance is measured on the chart.", 5),
)
FAMILY_BY_ID = {family.id: family for family in FAMILIES}


# ---------------------------------------------------------------------------
# Predicates (this order is the canonical order inside a family)
# ---------------------------------------------------------------------------

def _p(pid: str, family: str, operator: str, value: Any, label: str, display_text: str, definition: str,
       rationale: str | None = None) -> ResearchPredicateDefinition:
    spec = FAMILY_BY_ID[family]
    return ResearchPredicateDefinition(
        id=pid, feature_id=spec.feature_id, label=label, family=family, operator=operator, value=value,
        display_text=display_text, definition=definition, rationale=rationale or spec.rationale,
        exclusivity_group=family,
    )


RESEARCH_PREDICATES: tuple[ResearchPredicateDefinition, ...] = (
    # A. Opportunity sequence (in the full stream, never renumbered)
    _p("sequence.first", "opportunity_sequence", "=", 1, "1st opportunity", "1st opportunity of the session",
       "The first opportunity of the session by order-creation time (setup_sequence = 1), counted over all "
       "opportunities before any filter."),
    _p("sequence.second", "opportunity_sequence", "=", 2, "2nd opportunity", "2nd opportunity of the session",
       "The second opportunity of the session (setup_sequence = 2), counted over all opportunities "
       "before any filter."),
    _p("sequence.third_or_later", "opportunity_sequence", ">=", 3, "3rd or later", "3rd-or-later opportunity of the session",
       "The third or any later opportunity of the session (setup_sequence >= 3), counted over all "
       "opportunities before any filter."),
    # B. Market
    _p("market.es", "market", "=", "ES", "ES market", "Traded on ES", "The setup is traded on ES."),
    _p("market.nq", "market", "=", "NQ", "NQ market", "Traded on NQ", "The setup is traded on NQ."),
    # C. Direction
    _p("direction.bullish", "direction", "=", "buy", "Bullish", "Bullish (buy)", "The setup buys (side = buy)."),
    _p("direction.bearish", "direction", "=", "sell", "Bearish", "Bearish (sell)", "The setup sells (side = sell)."),
    # D. Weekday
    _p("weekday.mon", "weekday", "=", 1, "Monday", "Monday session", "The session date is a Monday."),
    _p("weekday.tue", "weekday", "=", 2, "Tuesday", "Tuesday session", "The session date is a Tuesday."),
    _p("weekday.wed", "weekday", "=", 3, "Wednesday", "Wednesday session", "The session date is a Wednesday."),
    _p("weekday.thu", "weekday", "=", 4, "Thursday", "Thursday session", "The session date is a Thursday."),
    _p("weekday.fri", "weekday", "=", 5, "Friday", "Friday session", "The session date is a Friday."),
    # E. Risk size: a small grid, never derived from the data
    _p("risk.ge8", "risk_size", ">=", 8, "Risk ≥ 8", "Risk ≥ 8 ticks (2 points)",
       "The structural stop is at least 8 ticks (2.00 points) from the entry price."),
    _p("risk.ge16", "risk_size", ">=", 16, "Risk ≥ 16", "Risk ≥ 16 ticks (4 points)",
       "The structural stop is at least 16 ticks (4.00 points) from the entry price."),
    _p("risk.ge24", "risk_size", ">=", 24, "Risk ≥ 24", "Risk ≥ 24 ticks (6 points)",
       "The structural stop is at least 24 ticks (6.00 points) from the entry price."),
    _p("risk.ge32", "risk_size", ">=", 32, "Risk ≥ 32", "Risk ≥ 32 ticks (8 points)",
       "The structural stop is at least 32 ticks (8.00 points) from the entry price."),
)
PREDICATE_BY_ID = {definition.id: definition for definition in RESEARCH_PREDICATES}
_ORDER_BY_ID = {definition.id: index for index, definition in enumerate(RESEARCH_PREDICATES)}

# The risk thresholds are an explicit, reviewable list (ticks).  Changing it is a registry version change.
RISK_GRID_TICKS: tuple[int, ...] = (8, 16, 24, 32)


def predicates() -> tuple[ResearchPredicateDefinition, ...]:
    return tuple(definition for definition in RESEARCH_PREDICATES if definition.human_visible)


def predicates_in_family(family: str) -> tuple[ResearchPredicateDefinition, ...]:
    return tuple(definition for definition in predicates() if definition.family == family)


def get_predicate(predicate_id: str) -> ResearchPredicateDefinition:
    try:
        return PREDICATE_BY_ID[predicate_id]
    except KeyError as exc:
        raise ResearchPredicateError(f"Unknown research predicate '{predicate_id}'") from exc


def family_sizes(families: Iterable[str] | None = None) -> list[int]:
    chosen = set(families) if families is not None else {f.id for f in FAMILIES}
    return [len(predicates_in_family(f.id)) for f in FAMILIES if f.id in chosen]


# ---------------------------------------------------------------------------
# Canonicalisation, contradictions, redundancy
# ---------------------------------------------------------------------------


def _threshold(definition: ResearchPredicateDefinition) -> float:
    return float(definition.value)


def canonicalize(
    predicate_ids: Iterable[str], *, redundant: str = "canonicalize",
) -> tuple[str, ...]:
    """The one canonical form of a conjunction of research predicates.

    * duplicates collapse;
    * two different values of an exclusive family (``market.es`` AND ``market.nq``, ``direction.bullish`` AND
      ``direction.bearish``, ``weekday.mon`` AND ``weekday.tue``) raise :class:`ContradictionError`: no
      opportunity can satisfy both;
    * nested risk thresholds imply each other (``>= 24`` already means ``>= 16`` and ``>= 8``): with
      ``redundant="canonicalize"`` the strongest is kept, with ``redundant="reject"`` the rule is refused;
    * the result is in registry order, so the same set always has the same spelling.
    """
    if redundant not in ("canonicalize", "reject"):
        raise ValueError("redundant must be 'canonicalize' or 'reject'")
    chosen: dict[str, ResearchPredicateDefinition] = {}
    for predicate_id in dict.fromkeys(predicate_ids):
        definition = get_predicate(predicate_id)
        family = FAMILY_BY_ID[definition.family]
        current = chosen.get(family.id)
        if current is None:
            chosen[family.id] = definition
        elif family.kind == KIND_NESTED:
            if redundant == "reject":
                raise ResearchPredicateError(
                    f"'{current.display_text}' and '{definition.display_text}' are redundant: the stronger one already implies the weaker"
                )
            chosen[family.id] = max(current, definition, key=_threshold)
        else:
            raise ContradictionError(
                f"'{current.display_text}' and '{definition.display_text}' can never both hold ({family.label} is one value per opportunity)"
            )
    ordered = sorted(chosen.values(), key=lambda definition: _ORDER_BY_ID[definition.id])
    return tuple(definition.id for definition in ordered)


def is_valid_conjunction(predicate_ids: Sequence[str]) -> bool:
    try:
        return canonicalize(predicate_ids, redundant="reject") == tuple(sorted(set(predicate_ids), key=_ORDER_BY_ID.__getitem__))
    except ResearchPredicateError:
        return False


def combination_counts(max_depth: int = MAX_SEARCH_DEPTH) -> list[dict[str, int]]:
    """Exact raw / family-consistent combination counts by depth (no data involved).

    ``raw`` is every unordered choice of ``k`` predicates out of all of them; ``valid`` keeps only choices
    with at most one predicate per family (so contradictions and redundant depth pairs are gone).  Depth 0 is
    the required origin conditions alone.
    """
    from math import comb

    sizes = family_sizes()
    total = sum(sizes)
    # elementary symmetric polynomials of the family sizes: the number of ways to pick k predicates from k distinct families
    elementary = [1] + [0] * max_depth
    for size in sizes:
        for k in range(max_depth, 0, -1):
            elementary[k] += elementary[k - 1] * size
    rows = []
    for k in range(0, max_depth + 1):
        raw = comb(total, k)
        rows.append({"depth": k, "raw": raw, "valid": elementary[k], "removed_by_family_rules": raw - elementary[k]})
    return rows


# ---------------------------------------------------------------------------
# From research predicates to a full SetupDefinition
# ---------------------------------------------------------------------------


def required_origin_conditions() -> list[dict[str, Any]]:
    """The origin conditions every opportunity satisfies, in words (never hidden from a result)."""
    catalog = feature_catalog()
    return [
        {"feature_id": feature_id, "label": catalog[feature_id].label, "description": catalog[feature_id].description,
         "operator": "=", "value": True}
        for feature_id in ORIGIN_GATE_FEATURE_IDS
    ]


def research_conditions(predicate_ids: Iterable[str]) -> list[dict[str, Any]]:
    return [get_predicate(predicate_id).to_dict() for predicate_id in canonicalize(predicate_ids)]


def full_setup_conditions(predicate_ids: Iterable[str]) -> dict[str, Any]:
    """Required origin conditions + research conditions = the full setup, as shown in every result."""
    required = required_origin_conditions()
    research = research_conditions(predicate_ids)
    return {"required": required, "research": research, "total": len(required) + len(research)}


def build_setup_definition(
    predicate_ids: Iterable[str], *, name: str | None = None, provenance: dict[str, Any] | None = None,
) -> SetupDefinition:
    """Full immutable SetupDefinition: the origin gates plus the (canonical) research predicates.

    The id depends only on the predicates (never the name), so the same rule is the same ``SD-`` id wherever it
    comes from.  The universe is ``canonical_setups_v1``.
    """
    canonical = canonicalize(predicate_ids, redundant="reject")
    catalog = [Predicate(feature_id, "=", True) for feature_id in ORIGIN_GATE_FEATURE_IDS]
    catalog += [get_predicate(predicate_id).catalog_predicate() for predicate_id in canonical]
    label = " + ".join(get_predicate(predicate_id).label for predicate_id in canonical) or "no extra condition"
    return SetupDefinition.build(
        name=name or f"Research · {label}",
        description="Full setup from Research: the required origin conditions plus "
                    f"{len(canonical)} searched condition(s): {label}.",
        predicates=catalog,
        opportunity_universe=OPPORTUNITY_UNIVERSE_ID,
        provenance=provenance or {
            "kind": "research_v2", "registry_version": REGISTRY_VERSION, "research_predicates": list(canonical),
            "base_predicate_count": len(ORIGIN_GATE_FEATURE_IDS),
        },
    )


# ---------------------------------------------------------------------------
# Deliberate exclusions
# ---------------------------------------------------------------------------

# Why every other Feature Catalog entry is NOT searchable.  A test requires every catalog feature to be either
# represented here or listed below, so a new catalog feature cannot silently become (or silently stay out of)
# the search.
EXCLUDED_REASONS: dict[str, str] = {
    "session_date": "A research period partition, not a market condition.",
    "minutes_since_open": "An exact-minute time; v1 offers no time-of-day predicate.",
    "return_30m": "A derived return with arbitrary thresholds.",
    "range_60m_ticks": "Needs an arbitrary numeric threshold.",
}
EXCLUDED_PREFIX_REASONS: tuple[tuple[str, str], ...] = (
    ("origin.", "A required origin condition: true for every opportunity of canonical_setups_v1, "
                "so searching it would be a no-op. It is shown as a required condition, never searched."),
    ("outcome.", "A post-entry / future-derived field: never a setup condition."),
)


def exclusion_reason(feature_id: str) -> str | None:
    """Why a catalog feature is not searchable (``None`` when the registry offers it)."""
    if feature_id in {definition.feature_id for definition in RESEARCH_PREDICATES}:
        return None
    if feature_id in EXCLUDED_REASONS:
        return EXCLUDED_REASONS[feature_id]
    for prefix, reason in EXCLUDED_PREFIX_REASONS:
        if feature_id.startswith(prefix):
            return reason
    return None


def catalog_coverage() -> dict[str, dict[str, Any]]:
    """Every Feature Catalog feature -> ``searchable`` (via the registry) or the reason it is excluded."""
    coverage: dict[str, dict[str, Any]] = {}
    searchable = {definition.feature_id for definition in RESEARCH_PREDICATES}
    for feature_id in feature_catalog():
        if feature_id in searchable:
            coverage[feature_id] = {"status": "searchable", "reason": None}
        else:
            reason = exclusion_reason(feature_id)
            coverage[feature_id] = {"status": "excluded" if reason else "undecided", "reason": reason}
    return coverage


def validate_registry() -> None:
    """Fail loudly if the registry disagrees with the Feature Catalog or its own rules."""
    ids = [definition.id for definition in RESEARCH_PREDICATES]
    if len(ids) != len(set(ids)):
        raise ResearchPredicateError("Duplicate research predicate IDs")
    seen_values: set[tuple[str, str, str]] = set()
    for definition in RESEARCH_PREDICATES:
        family = FAMILY_BY_ID.get(definition.family)
        if family is None:
            raise ResearchPredicateError(f"'{definition.id}' names an unknown family '{definition.family}'")
        if definition.exclusivity_group != definition.family or definition.feature_id != family.feature_id:
            raise ResearchPredicateError(f"'{definition.id}' is inconsistent with its family")
        for text_name in ("label", "display_text", "definition", "rationale"):
            if not str(getattr(definition, text_name)).strip():
                raise ResearchPredicateError(f"'{definition.id}' has an empty {text_name}")
        if not definition.human_visible:
            raise ResearchPredicateError(f"'{definition.id}' must be human visible")
        key = (definition.feature_id, definition.operator, repr(definition.value))
        if key in seen_values:
            raise ResearchPredicateError(f"'{definition.id}' duplicates another predicate's feature, operator and value")
        seen_values.add(key)
        feature = get_feature_definition(definition.feature_id)
        if not (feature.point_in_time and feature.searchable):
            raise ResearchPredicateError(f"'{definition.feature_id}' is not a searchable point-in-time feature")
        definition.catalog_predicate()          # raises if the operator is not allowed for the feature
        if feature.allowed_values is not None and definition.value not in feature.allowed_values:
            raise ResearchPredicateError(f"'{definition.id}': {definition.value!r} is not an allowed value of '{definition.feature_id}'")
    risk_values = [int(definition.value) for definition in predicates_in_family("risk_size")]
    if tuple(risk_values) != RISK_GRID_TICKS:
        raise ResearchPredicateError("The risk-size predicates must be exactly RISK_GRID_TICKS, in order")
    if [definition.family for definition in RESEARCH_PREDICATES] != sorted(
            (definition.family for definition in RESEARCH_PREDICATES), key=lambda f: FAMILY_BY_ID[f].order):
        raise ResearchPredicateError("Predicates must be listed in family order")


def registry_snapshot() -> list[dict[str, Any]]:
    """The whole searchable universe as plain data: what the snapshot test pins and the UI renders."""
    return [definition.to_dict() for definition in predicates()]


def registry_summary() -> dict[str, Any]:
    """Families with their predicates, for the configuration page and the run detail."""
    return {
        "version": REGISTRY_VERSION,
        "max_search_depth": MAX_SEARCH_DEPTH,
        "risk_grid_ticks": list(RISK_GRID_TICKS),
        "families": [
            {**family.to_dict(), "predicates": [definition.to_dict() for definition in predicates_in_family(family.id)]}
            for family in FAMILIES
        ],
        "predicate_count": len(predicates()),
        "required_origin_conditions": required_origin_conditions(),
        "not_searched": [
            {"group": "Origin conditions", "reason": EXCLUDED_PREFIX_REASONS[0][1]},
            {"group": "Numeric features and exact times", "reason": "Need arbitrary thresholds or exact timestamps; only the risk grid is offered."},
            {"group": "State", "reason": "Account balance, MLL buffer, prior trade result, DLL, one-trade-per-session and risk are simulation state, not setup conditions."},
        ],
    }


validate_registry()
