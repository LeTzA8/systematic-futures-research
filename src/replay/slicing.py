"""Generic results-slicing layer over canonical setups + fixed_r_results.

Architecture
------------
    canonical setups (setups_sequenced view)
              +
    setup_features   (derived entry-time features, LEFT JOIN: never drops setups)
              +
    fixed_r_results  (already-computed, stored replay outcomes)
              v
    JOIN ON setup_id, filtered to (target_r, execution_model_version, resolution)
              v
    THIS MODULE: generic AND-only filter predicates over the joined dataset
              v
    raw filtered rows -> descriptive summary statistics

This module never runs the replay engine and never queries market bars. It only
reads rows that `src.replay.results.run_fixed_r_all_setups` already persisted and
features that `src.research.setup_features` already materialized.
Changing filters can therefore never trigger an ~80s replay sweep.

Everything a caller (the Flask API, a notebook, a test) can filter on is declared
once in `FILTER_DEFINITIONS` below. Callers pass a generic list of
`{"field", "operator", "value"}` conditions; nothing outside this module builds
SQL predicates by hand, and no arbitrary SQL is ever accepted from a client.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import hashlib
import json
import math
from typing import Any, Callable

import duckdb

from src.research.feature_schema import (
    FEATURE_VERSION,
    SETUP_FEATURES_TABLE,
    init_setup_features_table,
    setup_features_status,
)
from src.replay.statistics import (
    calculate_deltas,
    calculate_expectancy,
    wilson_interval,
)

# ---------------------------------------------------------------------------
# Filter dimension registry
# ---------------------------------------------------------------------------

PredicateFn = Callable[[str, Any], tuple[str, list[Any]]]
DisplayFn = Callable[[str, Any], str]

OPERATOR_SYMBOLS = {"=": "=", "<=": "≤", ">=": "≥", "<": "<", ">": ">"}

def _simple_predicate(sql_column: str) -> PredicateFn:
    """Build a predicate factory for a plain `<column> <operator> ?` condition."""

    def _predicate(operator: str, value: Any) -> tuple[str, list[Any]]:
        return f"{sql_column} {operator} ?", [value]

    return _predicate


def _weekday_predicate(operator: str, value: Any) -> tuple[str, list[Any]]:
    return "isodow(s.session_date) = ?", [int(value)]


def _session_date_predicate(operator: str, value: Any) -> tuple[str, list[Any]]:
    if operator == "between":
        return "s.session_date BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)", [value[0], value[1]]
    return f"s.session_date {operator} CAST(? AS DATE)", [value]


def _trim_decimal(value: float, min_decimals: int, max_decimals: int) -> str:
    text = f"{value:.{max_decimals}f}"
    whole, _, frac = text.partition(".")
    frac = frac.rstrip("0").ljust(min_decimals, "0")
    return f"{whole}.{frac}" if frac else whole


def format_number(display_format: str | None, value: float) -> str:
    """Render a numeric filter value in its display unit."""
    value = 0.0 if value == 0 else value  # never print "-0"
    if display_format == "percent":  # 0..1 fraction -> "60%"
        return f"{_trim_decimal(value * 100.0, 0, 2)}%"
    if display_format == "signed_percent":  # decimal return -> "+0.10%"
        return f"{'+' if value > 0 else ''}{_trim_decimal(value * 100.0, 2, 4)}%"
    return _trim_decimal(float(value), 0, 4)


def _plural(count: float, singular: str, plural: str) -> str:
    return f"{_trim_decimal(float(count), 0, 4)} {singular if count == 1 else plural}"


def format_feature_value(quantity: str | None, value: float | None) -> str:
    """Human-readable stored feature value for the per-setup inspector.

    "6 ticks", "1 bar", "12 min", "57.1%", "-0.18%"; NULL -> "—". Pure presentation of
    the stored value: nothing is recomputed.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "—"
    if quantity == "fraction":
        return f"{value * 100.0:.1f}%"
    if quantity == "return":
        text = f"{value * 100.0:.2f}%"
        if text in ("0.00%", "-0.00%"):
            return "0.00%"
        return f"+{text}" if value > 0 else text
    if quantity == "ticks":
        return _plural(value, "tick", "ticks")
    if quantity == "bars":
        return _plural(value, "bar", "bars")
    if quantity == "minutes":
        return f"{_trim_decimal(float(value), 0, 4)} min"
    return _trim_decimal(float(value), 0, 6)


@dataclass(frozen=True)
class FilterDimension:
    """One slicer dimension: everything needed to validate, query, and label it.

    Numeric dimensions (value_type "number") compare one SQL column with `<=`,
    `>=`, `=` or inclusive `between` ([low, high]). NULL never satisfies a
    comparison, so a numeric filter excludes setups whose feature is not
    derivable, while leaving the dimension unfiltered excludes nothing.
    """

    field: str
    label: str
    category: str  # "Timing" | "Setup" | "Setup Geometry" | "Market Context" | "Period"
    value_type: str  # "int" | "str" | "number" | "date" (ISO "YYYY-MM-DD")
    allowed_operators: tuple[str, ...]
    allowed_values: tuple[Any, ...] | None = None
    value_labels: dict[Any, str] | None = None
    min_value: int | None = None
    max_value: int | None = None
    presets: tuple[dict[str, Any], ...] = ()
    predicate_fn: PredicateFn | None = None
    # Numeric dimensions only.
    sql_column: str | None = None  # "s.<canonical column>" or "f.<setup_features column>"
    integer_only: bool = False
    unit: str | None = None  # suffix shown after values, e.g. "ticks"
    display_format: str | None = None  # None | "percent" | "signed_percent"
    input_hint: str | None = None
    description: str | None = None
    quantity: str | None = None  # stored unit: "ticks" | "bars" | "minutes" | "fraction" | "return"
    panel_label: str | None = None  # shorter label for the per-setup feature inspector
    null_hint: str | None = None  # why this feature can be NULL (inspector tooltip)

    @property
    def source(self) -> str:
        col = self.sql_column or ""
        if col.startswith("f."):
            return "setup_features"
        return "canonical"

    def _coerce_number(self, raw_value: Any) -> int | float:
        if isinstance(raw_value, bool):
            raise ValueError(f"Field '{self.field}' requires a number, got {raw_value!r}")
        try:
            value = float(raw_value.strip() if isinstance(raw_value, str) else raw_value)
        except (TypeError, ValueError):
            raise ValueError(f"Field '{self.field}' requires a number, got {raw_value!r}")
        if not math.isfinite(value):
            raise ValueError(f"Field '{self.field}' requires a finite number, got {raw_value!r}")
        if self.integer_only:
            if value != int(value):
                raise ValueError(f"Field '{self.field}' requires a whole number, got {raw_value!r}")
            return int(value)
        return value

    def _coerce_date(self, raw_value: Any) -> str:
        try:
            return date.fromisoformat(str(raw_value).strip()).isoformat()
        except ValueError:
            raise ValueError(f"Field '{self.field}' requires a YYYY-MM-DD date, got {raw_value!r}")

    def coerce_value(self, raw_value: Any, operator: str | None = None) -> Any:
        """Validate and normalize a raw client-supplied value against this dimension."""
        if self.value_type == "bool":
            if isinstance(raw_value, bool):
                return raw_value
            text = str(raw_value).strip().lower()
            if text in ("true", "1", "yes"):
                return True
            if text in ("false", "0", "no"):
                return False
            raise ValueError(f"Field '{self.field}' requires a boolean value, got {raw_value!r}")

        if self.value_type == "date":
            if operator == "between":
                if not isinstance(raw_value, (list, tuple)) or len(raw_value) != 2:
                    raise ValueError(
                        f"Field '{self.field}' with 'between' requires [start, end], got {raw_value!r}"
                    )
                low, high = (self._coerce_date(v) for v in raw_value)
                if low > high:
                    raise ValueError(f"Field '{self.field}' 'between' dates are reversed: {low} > {high}")
                return [low, high]
            return self._coerce_date(raw_value)

        if self.value_type == "number":
            if operator == "between":
                if not isinstance(raw_value, (list, tuple)) or len(raw_value) != 2:
                    raise ValueError(
                        f"Field '{self.field}' with 'between' requires [low, high], got {raw_value!r}"
                    )
                low, high = (self._coerce_number(v) for v in raw_value)
                if low > high:
                    raise ValueError(
                        f"Field '{self.field}' 'between' bounds are reversed: {low} > {high}"
                    )
                return [low, high]
            return self._coerce_number(raw_value)

        if self.value_type == "int":
            if isinstance(raw_value, str) and self.value_labels:
                text = raw_value.strip().lower()
                matched = next(
                    (key for key, label in self.value_labels.items() if label.lower() == text),
                    None,
                )
                if matched is not None:
                    return matched
            try:
                value = int(raw_value)
            except (TypeError, ValueError):
                raise ValueError(
                    f"Field '{self.field}' requires an integer value, got {raw_value!r}"
                )
            if self.min_value is not None and value < self.min_value:
                raise ValueError(
                    f"Field '{self.field}' value {value} is below minimum {self.min_value}"
                )
            if self.max_value is not None and value > self.max_value:
                raise ValueError(
                    f"Field '{self.field}' value {value} exceeds maximum {self.max_value}"
                )
            if self.allowed_values is not None and value not in self.allowed_values:
                raise ValueError(
                    f"Field '{self.field}' value {value} is not one of {self.allowed_values}"
                )
            return value

        # str dimension: case-insensitive match against allowed_values, and
        # also accept a known display label (e.g. "Session Level" -> 1).
        text = str(raw_value).strip()
        if self.value_labels:
            for key, label in self.value_labels.items():
                if text.lower() == label.lower():
                    return key
        if self.allowed_values is not None:
            for candidate in self.allowed_values:
                if text.lower() == str(candidate).lower():
                    return candidate
            raise ValueError(
                f"Field '{self.field}' value {raw_value!r} is not one of {self.allowed_values}"
            )
        return text

    def predicate(self, operator: str, value: Any) -> tuple[str, list[Any]]:
        if self.predicate_fn is not None:
            return self.predicate_fn(operator, value)
        column = self.sql_column or f"s.{self.field}"
        if self.value_type == "bool":
            return f"{column} = ?", [bool(value)]
        if operator == "between":
            return f"{column} BETWEEN ? AND ?", [value[0], value[1]]
        return _simple_predicate(column)(operator, value)

    def display_value(self, value: Any) -> str:
        if self.value_type == "number":
            return format_number(self.display_format, value)
        if self.value_labels and value in self.value_labels:
            return self.value_labels[value]
        return str(value)

    def display(self, operator: str, value: Any) -> str:
        if self.value_type == "bool":
            if value:
                return self.label
            if ": " in self.label:
                prefix, _, rest = self.label.partition(": ")
                return f"{prefix}: Not {rest}"
            return f"Not {self.label}"
        suffix = f" {self.unit}" if self.unit else ""
        if operator == "between":
            low, high = value
            return f"{self.label} {self.display_value(low)} to {self.display_value(high)}{suffix}"
        symbol = OPERATOR_SYMBOLS.get(operator, operator)
        return f"{self.label} {symbol} {self.display_value(value)}{suffix}"


FILTER_DEFINITIONS: dict[str, FilterDimension] = {
    "setup_sequence": FilterDimension(
        field="setup_sequence",
        label="Setup sequence",
        category="Timing",
        value_type="int",
        # ">=" expresses "third or later" for the human-readable Research V2 predicates; "=" and "<=" are unchanged.
        allowed_operators=("=", "<=", ">="),
        min_value=1,
        max_value=50,
        presets=(
            {"preset_id": "first_only", "label": "First setup only", "operator": "=", "value": 1},
            {"preset_id": "first_2", "label": "First 2 setups", "operator": "<=", "value": 2},
            {"preset_id": "first_3", "label": "First 3 setups", "operator": "<=", "value": 3},
        ),
    ),
    "session_weekday": FilterDimension(
        field="session_weekday",
        label="Weekday",
        category="Timing",
        value_type="int",
        allowed_operators=("=",),
        allowed_values=(1, 2, 3, 4, 5),
        value_labels={1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday"},
        predicate_fn=_weekday_predicate,
        description="Weekday of the trading session date (Monday = 1).",
    ),
    "instrument": FilterDimension(
        field="instrument",
        label="Instrument",
        category="Setup",
        value_type="str",
        allowed_operators=("=",),
        allowed_values=("NQ", "ES"),
    ),
    "side": FilterDimension(
        field="side",
        label="Side",
        category="Setup",
        value_type="str",
        allowed_operators=("=",),
        allowed_values=("buy", "sell"),
    ),
}

# ---------------------------------------------------------------------------
# Numeric research dimensions (Phase-1 setup features)
# ---------------------------------------------------------------------------
# Continuous values with user-chosen thresholds; no buckets are baked in.
# risk_ticks is canonical (s.); everything else is read from the materialized
# setup_features table (f.).

_INT_OPERATORS = (">=", "<=", "between", "=")
_CONTINUOUS_OPERATORS = (">=", "<=", "between")


def _numeric(
    field: str,
    label: str,
    category: str,
    sql_column: str,
    *,
    quantity: str,
    description: str,
    unit: str | None = None,
    display_format: str | None = None,
    input_hint: str | None = None,
    panel_label: str | None = None,
    null_hint: str | None = None,
) -> FilterDimension:
    integer_only = quantity in ("ticks", "bars", "minutes")
    return FilterDimension(
        field=field,
        label=label,
        category=category,
        value_type="number",
        allowed_operators=_INT_OPERATORS if integer_only else _CONTINUOUS_OPERATORS,
        sql_column=sql_column,
        integer_only=integer_only,
        unit=unit,
        display_format=display_format,
        input_hint=input_hint,
        description=description,
        quantity=quantity,
        panel_label=panel_label,
        null_hint=null_hint,
    )


_GEOMETRY = "Setup Geometry"
_CONTEXT = "Market Context"

NUMERIC_FEATURE_DIMENSIONS: tuple[FilterDimension, ...] = (
    _numeric(
        "risk_ticks", "Risk", _GEOMETRY, "s.risk_ticks", quantity="ticks", unit="ticks",
        description="Canonical structural risk from entry reference to structural stop.",
    ),
    _numeric(
        "minutes_since_open", "Minutes Since Open", _CONTEXT, "f.minutes_since_open", quantity="minutes",
        description="Minutes from the 09:30 New York cash open to order creation.",
    ),
    _numeric(
        "return_30m", "30m Return", _CONTEXT, "f.return_30m",
        quantity="return", display_format="signed_percent", input_hint="decimal (0.001 = +0.10%)",
        description="Price return over the 30 fully known minutes before order creation.",
        null_hint="NULL when any of the 30 prior 1m bars is missing (never forward-filled) or the contract changes.",
    ),
    _numeric(
        "range_60m_ticks", "60m Range", _CONTEXT, "f.range_60m_ticks", quantity="ticks", unit="ticks",
        description="Highest high minus lowest low over the 60 fully known minutes before order creation.",
        null_hint="NULL when any of the 60 prior 1m bars is missing (never forward-filled) or the contract changes.",
    ),
)
FILTER_DEFINITIONS.update({dim.field: dim for dim in NUMERIC_FEATURE_DIMENSIONS})

# Period filter: restricts the population by trading session date, e.g. to a
# combination-search discovery or confirmation period. It is not an entry-time
# feature and is never searched as a candidate predicate.
FILTER_DEFINITIONS["session_date"] = FilterDimension(
    field="session_date",
    label="Session date",
    category="Period",
    value_type="date",
    allowed_operators=(">=", "<=", "between"),
    predicate_fn=_session_date_predicate,
    input_hint="YYYY-MM-DD, inclusive",
    description="Trading session date (inclusive bounds).",
)

def observed_numeric_ranges(con: duckdb.DuckDBPyConnection) -> dict[str, dict[str, Any]]:
    """min / median / max / non-null count of each numeric dimension over all canonical setups.

    Purely a hint for choosing manual thresholds in the UI; nothing is bucketed.
    """
    init_setup_features_table(con)
    dims = NUMERIC_FEATURE_DIMENSIONS
    selects = ", ".join(
        f"count({d.sql_column}), min({d.sql_column}), "
        f"quantile_cont({d.sql_column}, 0.5), max({d.sql_column})"
        for d in dims
    )
    row = con.execute(
        f"""
        SELECT count(*), {selects}
        FROM setups_sequenced s
        LEFT JOIN {SETUP_FEATURES_TABLE} f
               ON f.setup_id = s.setup_id AND f.feature_version = ?
        """,
        [FEATURE_VERSION],
    ).fetchone()
    total = int(row[0])
    out: dict[str, dict[str, Any]] = {}
    for i, dim in enumerate(dims):
        count, low, median, high = row[1 + 4 * i : 5 + 4 * i]
        out[dim.field] = {
            "non_null": int(count),
            "total": total,
            "min": None if low is None else float(low),
            "median": None if median is None else float(median),
            "max": None if high is None else float(high),
        }
    return out


def list_filter_definitions(con: duckdb.DuckDBPyConnection | None = None) -> list[dict[str, Any]]:
    """Serialize the registry for a generic frontend filter-builder UI.

    With a connection, numeric dimensions also carry their observed range.
    """
    observed = observed_numeric_ranges(con) if con is not None else {}
    out = []
    for dim in FILTER_DEFINITIONS.values():
        out.append(
            {
                "field": dim.field,
                "label": dim.label,
                "category": dim.category,
                "value_type": dim.value_type,
                "operators": list(dim.allowed_operators),
                "allowed_values": list(dim.allowed_values) if dim.allowed_values else None,
                "value_labels": dim.value_labels,
                "min_value": dim.min_value,
                "max_value": dim.max_value,
                "presets": list(dim.presets),
                "source": dim.source,
                "integer_only": dim.integer_only,
                "unit": dim.unit,
                "display_format": dim.display_format,
                "input_hint": dim.input_hint,
                "description": dim.description,
                "observed": observed.get(dim.field),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Generic filter validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ValidatedFilter:
    field: str
    operator: str
    value: Any

    def to_dict(self) -> dict[str, Any]:
        return {"field": self.field, "operator": self.operator, "value": self.value}


def validate_filters(raw_filters: list[dict[str, Any]] | None) -> list[ValidatedFilter]:
    """Validate a generic filter list against the allowlisted FILTER_DEFINITIONS.

    Never accepts arbitrary SQL. Unknown fields/operators/values raise ValueError.

    Duplicate conditions on the same dimension are not stacked as contradictory
    AND clauses (which could silently produce confusing zero-row results);
    the later condition replaces the earlier one for that dimension, while the
    dimension keeps its original position in the (deterministic) output order.
    """
    if not raw_filters:
        return []
    if not isinstance(raw_filters, list):
        raise ValueError("filters must be a list of {field, operator, value} objects")

    by_field: dict[str, ValidatedFilter] = {}
    for item in raw_filters:
        if not isinstance(item, dict):
            raise ValueError(f"Each filter must be an object, got {item!r}")
        field = item.get("field")
        operator = item.get("operator")
        value = item.get("value")

        if field not in FILTER_DEFINITIONS:
            raise ValueError(
                f"Unknown filter field '{field}'. Supported fields: {sorted(FILTER_DEFINITIONS)}"
            )
        dim = FILTER_DEFINITIONS[field]

        if operator not in dim.allowed_operators:
            raise ValueError(
                f"Operator '{operator}' is not allowed for field '{field}'. "
                f"Allowed: {list(dim.allowed_operators)}"
            )
        if value is None:
            raise ValueError(f"Filter on field '{field}' is missing a 'value'")

        coerced = dim.coerce_value(value, operator)
        by_field[field] = ValidatedFilter(field=field, operator=operator, value=coerced)

    return list(by_field.values())


def build_filter_description(filters: list[ValidatedFilter]) -> str:
    """Deterministic human-readable description, e.g. 'Setup sequence <= 1 AND Side = buy'."""
    if not filters:
        return "All setups (no filters)"
    parts = [FILTER_DEFINITIONS[f.field].display(f.operator, f.value) for f in filters]
    return " AND ".join(parts)


def normalized_filter_payload(filters: list[ValidatedFilter]) -> str:
    """Order-independent canonical JSON of a filter spec (the input of every filter hash)."""
    normalized = sorted((f.field, f.operator, f.value) for f in filters)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), default=str)


def build_filter_id(filters: list[ValidatedFilter]) -> str:
    """Short deterministic hash of the normalized filter spec (order-independent)."""
    return hashlib.sha256(normalized_filter_payload(filters).encode("utf-8")).hexdigest()[:6]


def _build_where_clause(filters: list[ValidatedFilter]) -> tuple[str, list[Any]]:
    if not filters:
        return "", []
    clauses: list[str] = []
    params: list[Any] = []
    for f in filters:
        dim = FILTER_DEFINITIONS[f.field]
        sql, sql_params = dim.predicate(f.operator, f.value)
        clauses.append(f"({sql})")
        params.extend(sql_params)
    return " AND " + " AND ".join(clauses), params


# ---------------------------------------------------------------------------
# Population statistics
# ---------------------------------------------------------------------------

def _base_join_sql(results_table: str = "fixed_r_results") -> str:
    return f"""
FROM {results_table} r
JOIN setups_sequenced s ON s.setup_id = r.setup_id
LEFT JOIN {SETUP_FEATURES_TABLE} f
       ON f.setup_id = s.setup_id AND f.feature_version = ?
WHERE abs(r.target_r - ?) < 0.0001
  AND r.execution_model_version = ?
  AND r.resolution = ?
"""

_BASE_JOIN_SQL = _base_join_sql("fixed_r_results")


def population_query(
    select_sql: str,
    target_r: float,
    filters: list[dict[str, Any]] | None = None,
    execution_model_version: str = "v1",
    resolution: str = "1m",
    order_by: str | None = None,
    results_table: str = "fixed_r_results",
) -> tuple[str, list[Any]]:
    """SQL + params selecting ``select_sql`` over exactly the rows `slice_population` counts.

    Aliases available to ``select_sql``/``order_by``: ``r`` (fixed_r_results or reverse_fixed_r_results),
    ``s`` (setups_sequenced) and ``f`` (setup_features, current version only).
    Other modules use this instead of rebuilding the join, so every consumer
    shares one definition of the research population and of each filter.
    """
    valid = validate_filters(filters)
    where_sql, where_params = _build_where_clause(valid)
    order_sql = f"ORDER BY {order_by}" if order_by else ""
    join_sql = _base_join_sql(results_table)
    sql = f"SELECT {select_sql} {join_sql} {where_sql} {order_sql}"
    return sql, [FEATURE_VERSION, target_r, execution_model_version, resolution, *where_params]


@dataclass
class PopulationStats:
    """Descriptive statistics for one population (baseline or filtered)."""

    total: int
    wins: int
    losses: int
    ambiguous: int
    no_exit: int
    invalid_at_entry: int
    no_data: int
    decided_trades: int
    win_rate: float | None
    win_rate_ci_95: dict[str, float | None] | None
    net_r: float | None
    expectancy_r: float | None
    decided_pct: float | None = None
    retained_pct: float | None = None
    win_rate_delta_pp: float | None = None
    expectancy_delta_r: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "total": self.total,
            "wins": self.wins,
            "losses": self.losses,
            "ambiguous": self.ambiguous,
            "no_exit": self.no_exit,
            "invalid_at_entry": self.invalid_at_entry,
            "no_data": self.no_data,
            "decided": self.decided_trades,
            "decided_trades": self.decided_trades,
            "decided_pct": self.decided_pct,
            "win_rate": self.win_rate,
            "win_rate_ci_95": self.win_rate_ci_95,
            "net_r": self.net_r,
            "expectancy_r": self.expectancy_r,
            "retained_pct": self.retained_pct,
        }
        if self.win_rate_delta_pp is not None:
            d["win_rate_delta_pp"] = self.win_rate_delta_pp
        if self.expectancy_delta_r is not None:
            d["expectancy_delta_r"] = self.expectancy_delta_r
        return d


def _query_population_stats(
    con: duckdb.DuckDBPyConnection,
    target_r: float,
    execution_model_version: str,
    resolution: str,
    extra_where: str,
    extra_params: list[Any],
    results_table: str = "fixed_r_results",
) -> PopulationStats:
    join_sql = _base_join_sql(results_table)
    query = f"""
        SELECT
            count(*) AS total,
            sum(CASE WHEN r.outcome = 'WIN' THEN 1 ELSE 0 END) AS wins,
            sum(CASE WHEN r.outcome = 'LOSS' THEN 1 ELSE 0 END) AS losses,
            sum(CASE WHEN r.outcome = 'AMBIGUOUS' THEN 1 ELSE 0 END) AS ambiguous,
            sum(CASE WHEN r.outcome = 'NO_EXIT' THEN 1 ELSE 0 END) AS no_exit,
            sum(CASE WHEN r.outcome = 'INVALID_AT_ENTRY' THEN 1 ELSE 0 END) AS invalid_at_entry,
            sum(CASE WHEN r.outcome = 'NO_DATA' THEN 1 ELSE 0 END) AS no_data,
            sum(CASE
                WHEN r.outcome = 'WIN' THEN r.effective_target_r
                WHEN r.outcome = 'LOSS' THEN -1.0
                ELSE 0.0
            END) AS raw_net_r
        {join_sql}
        {extra_where}
    """
    params = [FEATURE_VERSION, target_r, execution_model_version, resolution, *extra_params]
    row = con.execute(query, params).fetchone()
    columns = [d[0] for d in con.description]
    rec = dict(zip(columns, row))

    total = int(rec["total"] or 0)
    wins = int(rec["wins"] or 0)
    losses = int(rec["losses"] or 0)
    ambiguous = int(rec["ambiguous"] or 0)
    no_exit = int(rec["no_exit"] or 0)
    invalid_at_entry = int(rec["invalid_at_entry"] or 0)
    no_data = int(rec["no_data"] or 0)

    decided = wins + losses
    decided_pct = (decided / total * 100.0) if total > 0 else None

    # When decided == 0:
    #   win_rate = None, CI = None, net_r = None, expectancy_r = None.
    # When decided > 0:
    #   net_r is the direct SQL sum of WIN (+effective_target_r) and LOSS (-1.0R).
    #   expectancy_r = net_r / decided_trades.
    #   Ambiguous/no-exit/invalid/no-data trades are excluded from win-rate and expectancy.
    if decided > 0:
        win_rate = wins / decided
        ci_low, ci_high = wilson_interval(wins, losses, confidence=0.95)
        win_rate_ci_95 = (
            {"low": round(ci_low, 2), "high": round(ci_high, 2)}
            if ci_low is not None and ci_high is not None
            else None
        )
        net_r = float(rec["raw_net_r"] or 0.0)
        expectancy_r = calculate_expectancy(net_r, decided)
    else:
        win_rate = None
        win_rate_ci_95 = None
        net_r = None
        expectancy_r = None

    return PopulationStats(
        total=total,
        wins=wins,
        losses=losses,
        ambiguous=ambiguous,
        no_exit=no_exit,
        invalid_at_entry=invalid_at_entry,
        no_data=no_data,
        decided_trades=decided,
        decided_pct=decided_pct,
        win_rate=win_rate,
        win_rate_ci_95=win_rate_ci_95,
        net_r=net_r,
        expectancy_r=expectancy_r,
    )


def slice_population(
    con: duckdb.DuckDBPyConnection,
    target_r: float,
    filters: list[dict[str, Any]] | None,
    execution_model_version: str = "v1",
    resolution: str = "1m",
    results_table: str = "fixed_r_results",
    direction_mode: str = "original",
) -> dict[str, Any]:
    """Compute baseline vs. filtered descriptive statistics for stored Fixed-R results.

    Reads only already-persisted `fixed_r_results` rows joined to `setups_sequenced`
    metadata and materialized `setup_features`. Never triggers a replay and never
    reads market bars. Filters are combined with AND only.
    """
    norm_dir = str(direction_mode).strip().lower()
    if norm_dir == "reverse":
        results_table = "reverse_fixed_r_results"

    validated = validate_filters(filters)
    where_sql, where_params = _build_where_clause(validated)
    init_setup_features_table(con)

    # Only worth a status query when a feature filter could silently empty the slice.
    features_warning = None
    if any(FILTER_DEFINITIONS[f.field].source == "setup_features" for f in validated):
        status = setup_features_status(con)
        if not status["available"]:
            features_warning = status["message"]

    baseline = _query_population_stats(
        con, target_r, execution_model_version, resolution, extra_where="", extra_params=[],
        results_table=results_table,
    )

    filter_description = build_filter_description(validated)
    filter_id = build_filter_id(validated)
    normalized_filters = [f.to_dict() for f in validated]

    if baseline.total == 0:
        return {
            "available": False,
            "reason": "fixed_r_missing",
            "message": (
                f"Fixed-R results for +{target_r:g}R have not been generated. "
                f"No stored +{target_r}R results for resolution={resolution}, "
                f"execution_model_version={execution_model_version}. Evaluate all setups first."
            ),
            "target_r": target_r,
            "execution_model_version": execution_model_version,
            "resolution": resolution,
            "direction_mode": norm_dir,
            "baseline": baseline.to_dict(),
            "filtered": None,
            "filters": normalized_filters,
            "filter_description": filter_description,
            "filter_id": filter_id,
            "features_warning": features_warning,
        }

    filtered = _query_population_stats(
        con,
        target_r,
        execution_model_version,
        resolution,
        extra_where=where_sql,
        extra_params=where_params,
        results_table=results_table,
    )
    if baseline.total > 0:
        filtered.retained_pct = filtered.total / baseline.total * 100.0

    delta_pp, delta_r = calculate_deltas(
        baseline_win_rate=baseline.win_rate,
        filtered_win_rate=filtered.win_rate,
        baseline_expectancy_r=baseline.expectancy_r,
        filtered_expectancy_r=filtered.expectancy_r,
    )
    filtered.win_rate_delta_pp = delta_pp
    filtered.expectancy_delta_r = delta_r

    return {
        "available": True,
        "message": None,
        "target_r": target_r,
        "execution_model_version": execution_model_version,
        "resolution": resolution,
        "direction_mode": norm_dir,
        "baseline": baseline.to_dict(),
        "filtered": filtered.to_dict(),
        "filters": normalized_filters,
        "filter_description": filter_description,
        "filter_id": filter_id,
        "features_warning": features_warning,
    }

