"""Central configuration for the combination-search research engine.

Every tunable of the search lives here. A run is fully described by these
values plus the CLI/API arguments, and both are recorded in ``combination_runs``
(see ``src.research.combination_store``). No other module defines thresholds,
split dates or dimension groups for the search.

Predicate semantics are NOT defined here: every searched field is an entry in
the Results Explorer registry (``src.replay.slicing.FILTER_DEFINITIONS``), whose
SQL predicate is what the engine evaluates.
"""

from __future__ import annotations

# Bump whenever enumeration, pruning, eligibility, ranking or selection logic changes.
ENGINE_VERSION = "combination-v1"

# ---------------------------------------------------------------------------
# Discovery / confirmation split
# ---------------------------------------------------------------------------
# Roughly three quarters of the setups fall in discovery and one quarter in confirmation.
# Whole calendar years on each side. It is a fixed date, not recomputed from the
# data, so appending new history can never move confirmation setups into discovery.
DEFAULT_DISCOVERY_END = "2019-12-31"

# ---------------------------------------------------------------------------
# Search depth and search-space safety
# ---------------------------------------------------------------------------
DEFAULT_MAX_DEPTH = 3
MAX_SUPPORTED_DEPTH = 3  # depth 4 is deliberately not offered in v1

# Evaluated-candidate counts above the warning are reported loudly; above the
# limit a run is refused (a runaway threshold generator must not start millions
# of evaluations).
SEARCH_SPACE_WARNING = 500_000
SEARCH_SPACE_LIMIT = 3_000_000

# ---------------------------------------------------------------------------
# Minimum sample constraints, applied to DISCOVERY counts
# ---------------------------------------------------------------------------
DEFAULT_MIN_TOTAL = 250
DEFAULT_MIN_DECIDED = 250
DEFAULT_MIN_RETAINED_PCT = 2.0  # percent of the discovery baseline population

# ---------------------------------------------------------------------------
# Ranking, Pareto frontier and confirmation selection
# ---------------------------------------------------------------------------
# Every ranking metric is maximized. "decided" is the sample-size objective.
PARETO_OBJECTIVES: tuple[str, ...] = ("expectancy_r", "wilson_low", "decided")
RANKING_METRICS: tuple[str, ...] = ("expectancy_r", "wilson_low", "win_rate", "decided")
DEFAULT_TOP_K = 25  # per ranking metric, evaluated on confirmation together with the Pareto set

# ---------------------------------------------------------------------------
# Candidate predicate generation
# ---------------------------------------------------------------------------
# Registry fields searched with their existing discrete values: every allowed
# value with "=", or the registry presets where a dimension defines them
# (setup_sequence: = 1, <= 2, <= 3).
CATEGORICAL_FIELDS: tuple[str, ...] = (
    "setup_sequence",
    "instrument",
    "side",
)

# Registry numeric fields searched with thresholds derived from DISCOVERY data.
NUMERIC_FIELDS: tuple[str, ...] = (
    "risk_ticks",
    "minutes_since_open",
    "return_30m",
    "range_60m_ticks",
)

# (quantile level, operator) pairs. The lower tail is expressed with "<=" and
# the upper tail with ">=", so each numeric feature yields at most 4 predicates.
# Quantiles are computed on DISCOVERY rows with a non-NULL value only.
QUANTILE_GRID: tuple[tuple[float, str], ...] = (
    (0.2, "<="),
    (0.4, "<="),
    (0.6, ">="),
    (0.8, ">="),
)

# Exact thresholds for integer counts with small natural support, where the quantile cut points collapse.
# Maps field -> ((operator, value), ...). Empty by default.
EXACT_THRESHOLDS: dict[str, tuple[tuple[str, int | float], ...]] = {}

# Continuous thresholds are rounded to the precision their label displays, so
# the human-readable rule is exactly the rule that is evaluated. Keyed by the
# registry display_format. Integer-valued features use floor (for "<=") and
# ceil (for ">="), which selects exactly the same integers as the raw quantile.
CONTINUOUS_THRESHOLD_DECIMALS: dict[str | None, int] = {
    "percent": 4,  # 0.5385 -> "53.85%"
    "signed_percent": 6,  # 0.000429 -> "+0.0429%"
    None: 4,
}

# ---------------------------------------------------------------------------
# Dimension groups: one predicate per underlying dimension
# ---------------------------------------------------------------------------
# A conjunction may use at most ONE predicate per group. Each field is its own group unless listed here; list
# fields that state the same fact at entry so a conjunction cannot combine them into a contradiction or a
# bounded range, which this search does not cover.
DIMENSION_GROUPS: dict[str, str] = {}


def dimension_group(field: str) -> str:
    if field in DIMENSION_GROUPS:
        return DIMENSION_GROUPS[field]
    return field


def threshold_config() -> dict:
    """The predicate-generation settings recorded with every run."""
    cats = list(CATEGORICAL_FIELDS)
    nums = list(NUMERIC_FIELDS)
    exacts = {k: [list(t) for t in v] for k, v in EXACT_THRESHOLDS.items()}
    dims = dict(DIMENSION_GROUPS)

    return {
        "categorical_fields": cats,
        "numeric_fields": nums,
        "quantile_grid": [[level, op] for level, op in QUANTILE_GRID],
        "exact_thresholds": exacts,
        "continuous_threshold_decimals": {str(k): v for k, v in CONTINUOUS_THRESHOLD_DECIMALS.items()},
        "dimension_groups": dims,
    }
