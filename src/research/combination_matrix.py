"""Research population and boolean predicate matrix for the combination search.

    fixed_r_results JOIN setups_sequenced LEFT JOIN setup_features
        (exactly the Results Explorer population, via slicing.population_query)
                  |  one DuckDB query: never market bars, never replay
                  v
    ResearchPopulation: aligned NumPy vectors per setup
        setup_id, session_date, outcome code, realized R, raw numeric features
                  |  chronological split on session_date
                  v
    DISCOVERY rows only  ->  candidate thresholds (quantiles)  ->  frozen predicates
                  |  second DuckDB query: each predicate's SQL comes from the
                  |  registry (FilterDimension.predicate), NULL -> FALSE
                  v
    X in {0,1}^(N x M):  X[i, j] = setup i satisfies predicate j

The confirmation period is only ever tested against predicates whose thresholds
were fixed from discovery values. `generate_predicate_drafts` receives nothing
but discovery arrays, and `finalize_predicates` prunes columns using
discovery rows only.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import math
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.research.combination_config import (
    CATEGORICAL_FIELDS,
    CONTINUOUS_THRESHOLD_DECIMALS,
    EXACT_THRESHOLDS,
    NUMERIC_FIELDS,
    QUANTILE_GRID,
    dimension_group,
)
from src.research.feature_schema import FEATURE_VERSION, SETUP_FEATURES_TABLE, setup_features_status
from src.replay.slicing import FILTER_DEFINITIONS, population_query, validate_filters

# Outcome codes: index into the per-candidate np.bincount.
OUTCOMES: tuple[str, ...] = ("WIN", "LOSS", "AMBIGUOUS", "NO_EXIT", "INVALID_AT_ENTRY", "NO_DATA", "BREAK_EVEN")
WIN, LOSS, AMBIGUOUS, NO_EXIT, INVALID_AT_ENTRY, NO_DATA, BREAK_EVEN = range(len(OUTCOMES))
_OUTCOME_CODE = {name: code for code, name in enumerate(OUTCOMES)}

# Deterministic row order shared by the population and the matrix query.
ROW_ORDER = "s.session_date, s.order_creation_ts, s.setup_id"

_OPERATOR_ORDER = {"=": 0, "<=": 1, ">=": 2}


class CombinationSearchError(ValueError):
    """A search request that cannot run (bad arguments or a missing prerequisite)."""


class ResultsNotAvailableError(CombinationSearchError):
    """No stored fixed-R results for the requested execution configuration."""


# ---------------------------------------------------------------------------
# Research population
# ---------------------------------------------------------------------------


@dataclass
class ResearchPopulation:
    """Aligned per-setup vectors for one fixed-R execution configuration."""

    target_r: float
    execution_model_version: str
    resolution: str
    setup_ids: np.ndarray  # str, unique, ROW_ORDER
    session_dates: np.ndarray  # datetime64[D]
    outcome_code: np.ndarray  # int64 index into OUTCOMES
    realized_r: np.ndarray  # WIN -> +effective_target_r, LOSS -> -1.0, else 0.0 (excluded)
    numeric: dict[str, np.ndarray]  # raw feature values, NaN = NULL
    rows_without_features: int = 0
    direction_mode: str = "original"
    break_even_trigger_r: float | None = None

    def __len__(self) -> int:
        return len(self.setup_ids)


def load_population(
    con: duckdb.DuckDBPyConnection,
    target_r: float,
    execution_model_version: str = "v1",
    resolution: str = "1m",
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
) -> ResearchPopulation:
    """Load the research population from stored rows only (no bars, no replay)."""
    norm_dir = str(direction_mode).strip().lower()
    if break_even_trigger_r is not None and float(break_even_trigger_r) > 0:
        results_table = "managed_fixed_r_results"
        where_filter = (
            "abs(r.target_r - ?) < 0.0001 AND r.direction_mode = ? AND abs(r.break_even_trigger_r - ?) < 0.0001 "
            "AND r.execution_model_version = ? AND r.resolution = ?"
        )
        base_params = [target_r, norm_dir, float(break_even_trigger_r), execution_model_version, resolution]
    else:
        results_table = "reverse_fixed_r_results" if norm_dir == "reverse" else "fixed_r_results"
        where_filter = (
            "abs(r.target_r - ?) < 0.0001 AND r.execution_model_version = ? AND r.resolution = ?"
        )
        base_params = [target_r, execution_model_version, resolution]

    numeric_fields = list(NUMERIC_FIELDS)
    select_items = [f"{FILTER_DEFINITIONS[name].sql_column} AS {name}" for name in NUMERIC_FIELDS]

    numeric_select = ", ".join(select_items)

    sql = f"""
    SELECT
        s.setup_id, s.session_date, r.outcome, r.effective_target_r,
        f.setup_id IS NULL AS missing_features, {numeric_select}
    FROM {results_table} r
    JOIN setups_sequenced s ON s.setup_id = r.setup_id
    LEFT JOIN {SETUP_FEATURES_TABLE} f
           ON f.setup_id = s.setup_id AND f.feature_version = ?
    WHERE {where_filter}
    ORDER BY {ROW_ORDER}
    """
    params = [FEATURE_VERSION] + base_params

    frame = con.execute(sql, params).df()
    if frame.empty:
        mode_str = f"{norm_dir} " if norm_dir != "original" else ""
        be_str = f"BE@{break_even_trigger_r}R " if break_even_trigger_r is not None else ""
        raise ResultsNotAvailableError(
            f"No stored +{target_r:g}R {mode_str}{be_str}fixed-R results for execution_model_version="
            f"{execution_model_version}, resolution={resolution}. "
            "Evaluate all setups for this target first."
        )

    setup_ids = frame["setup_id"].to_numpy(dtype=object)
    if len(pd.unique(setup_ids)) != len(setup_ids):
        raise AssertionError("research population contains duplicate setup_ids")

    unknown = sorted(set(frame["outcome"]) - set(OUTCOMES))
    if unknown:
        raise AssertionError(f"unexpected fixed-R outcomes {unknown}")
    outcome_code = frame["outcome"].map(_OUTCOME_CODE).to_numpy(dtype=np.int64)

    effective = frame["effective_target_r"].astype("Float64").to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isnan(effective[outcome_code == WIN]).any():
        raise AssertionError("WIN rows without effective_target_r; fixed_r_results is inconsistent")
    realized_r = np.where(outcome_code == WIN, effective, np.where(outcome_code == LOSS, -1.0, 0.0))

    numeric = {
        name: frame[name].astype("Float64").to_numpy(dtype=np.float64, na_value=np.nan)
        for name in numeric_fields
    }
    return ResearchPopulation(
        target_r=float(target_r),
        execution_model_version=execution_model_version,
        resolution=resolution,
        setup_ids=setup_ids,
        session_dates=pd.to_datetime(frame["session_date"]).to_numpy(dtype="datetime64[D]"),
        outcome_code=outcome_code,
        realized_r=realized_r,
        numeric=numeric,
        rows_without_features=int(frame["missing_features"].sum()),
    )


def require_current_features(con: duckdb.DuckDBPyConnection) -> None:
    """Numeric predicates would silently be all-FALSE without current-version features."""
    status = setup_features_status(con)
    if not status["available"]:
        raise CombinationSearchError(status["message"])


# ---------------------------------------------------------------------------
# Chronological split
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PeriodSplit:
    """DISCOVERY: session_date <= discovery_end. CONFIRMATION: session_date > discovery_end."""

    discovery_end: date
    discovery: np.ndarray  # bool mask over the population rows
    confirmation: np.ndarray
    discovery_start: date  # first observed discovery session
    confirmation_start: date  # discovery_end + 1 day (the split boundary)
    confirmation_end: date  # last observed confirmation session

    @property
    def discovery_count(self) -> int:
        return int(self.discovery.sum())

    @property
    def confirmation_count(self) -> int:
        return int(self.confirmation.sum())

    def describe(self) -> dict[str, Any]:
        total = self.discovery_count + self.confirmation_count
        return {
            "discovery_start": self.discovery_start.isoformat(),
            "discovery_end": self.discovery_end.isoformat(),
            "confirmation_start": self.confirmation_start.isoformat(),
            "confirmation_end": self.confirmation_end.isoformat(),
            "discovery_setups": self.discovery_count,
            "confirmation_setups": self.confirmation_count,
            "discovery_pct": self.discovery_count / total * 100.0,
            "confirmation_pct": self.confirmation_count / total * 100.0,
        }


def parse_date(value: str | date, name: str = "date") -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip())
    except ValueError:
        raise CombinationSearchError(f"{name} must be YYYY-MM-DD, got {value!r}")


def split_population(population: ResearchPopulation, discovery_end: str | date) -> PeriodSplit:
    """Whole chronological blocks; individual setups are never shuffled."""
    end = parse_date(discovery_end, "discovery_end")
    boundary = np.datetime64(end.isoformat(), "D")
    discovery = population.session_dates <= boundary
    confirmation = ~discovery
    if not discovery.any():
        raise CombinationSearchError(f"No discovery setups on or before {end}; choose a later discovery end.")
    if not confirmation.any():
        raise CombinationSearchError(f"No confirmation setups after {end}; choose an earlier discovery end.")

    def as_date(value: np.datetime64) -> date:
        return date.fromisoformat(str(value))

    return PeriodSplit(
        discovery_end=end,
        discovery=discovery,
        confirmation=confirmation,
        discovery_start=as_date(population.session_dates[discovery].min()),
        confirmation_start=end + timedelta(days=1),
        confirmation_end=as_date(population.session_dates[confirmation].max()),
    )


# ---------------------------------------------------------------------------
# Candidate predicates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PredicateDraft:
    """A candidate predicate before discovery-support pruning."""

    field: str
    operator: str
    value: Any
    source: str  # "category" | "preset" | "quantile" | "exact"
    quantile_levels: tuple[float, ...] = ()
    raw_quantiles: tuple[float, ...] = ()
    rule_source: str = "setup"  # "setup" | "native_feature"
    timeframe: str | None = None

    @property
    def label(self) -> str:
        return FILTER_DEFINITIONS[self.field].display(self.operator, self.value)


@dataclass(frozen=True)
class Predicate:
    """One column of the predicate matrix."""

    predicate_id: str  # "P0001", canonical order
    index: int  # column in X
    field: str
    operator: str
    value: Any
    group: str  # dimension group: at most one predicate per group in a conjunction
    label: str  # Results Explorer wording, e.g. "Risk ≥ 8 ticks"
    source: str
    quantile_levels: tuple[float, ...]
    raw_quantiles: tuple[float, ...]
    discovery_support: int
    rule_source: str = "setup"  # "setup" | "native_feature"
    timeframe: str | None = None

    def spec(self) -> dict[str, Any]:
        """The Results Explorer filter condition for this predicate."""
        value = list(self.value) if isinstance(self.value, (list, tuple)) else self.value
        return {"field": self.field, "operator": self.operator, "value": value}


def _snap_threshold(field_name: str, operator: str, quantile: float) -> int | float:
    """Turn a raw discovery quantile into the threshold that is stored and displayed."""
    dim = FILTER_DEFINITIONS[field_name]
    if dim.integer_only:
        # Integer data: floor for "<=" and ceil for ">=" keep exactly the same setups.
        return int(math.floor(quantile)) if operator == "<=" else int(math.ceil(quantile))
    value = round(float(quantile), CONTINUOUS_THRESHOLD_DECIMALS.get(dim.display_format, 4))
    return 0.0 if value == 0 else value


def _validated(field_name: str, operator: str, value: Any) -> Any:
    """Route every generated predicate through the registry validator (so it can be loaded
    into the Results Explorer unchanged) and return the normalized value."""
    return validate_filters([{"field": field_name, "operator": operator, "value": value}])[0].value


def generate_predicate_drafts(
    discovery_numeric: dict[str, np.ndarray],
) -> list[PredicateDraft]:
    """Candidate predicates in canonical order (registry field order, then operator, then value).

    ``discovery_numeric`` must hold DISCOVERY rows only: it is the only data this
    function sees, so no threshold can depend on the confirmation period.
    """
    drafts: list[PredicateDraft] = []
    # Setup and feature predicates (canonical order)
    for field_name, dim in FILTER_DEFINITIONS.items():
        rule_source = "native_feature" if dim.source == "setup_features" else "setup"
        if field_name in CATEGORICAL_FIELDS:
            if dim.presets:
                for preset in dim.presets:
                    value = _validated(field_name, preset["operator"], preset["value"])
                    drafts.append(
                        PredicateDraft(
                            field_name, preset["operator"], value, "preset",
                            rule_source=rule_source, timeframe=None,
                        )
                    )
            else:
                for raw in dim.allowed_values or ():
                    drafts.append(
                        PredicateDraft(
                            field_name, "=", _validated(field_name, "=", raw), "category",
                            rule_source=rule_source, timeframe=None,
                        )
                    )
            continue
        if field_name not in NUMERIC_FIELDS:
            continue

        values = np.asarray(discovery_numeric[field_name], dtype=np.float64)
        values = values[~np.isnan(values)]  # NULL is never imputed
        merged: dict[tuple[str, Any], dict[str, Any]] = {}
        if values.size:
            for level, operator in QUANTILE_GRID:
                raw = float(np.quantile(values, level))
                value = _validated(field_name, operator, _snap_threshold(field_name, operator, raw))
                entry = merged.setdefault((operator, value), {"source": "quantile", "levels": [], "raw": []})
                entry["levels"].append(level)
                entry["raw"].append(raw)
        for operator, raw_value in EXACT_THRESHOLDS.get(field_name, ()):
            value = _validated(field_name, operator, raw_value)
            merged.setdefault((operator, value), {"source": "exact", "levels": [], "raw": []})
        for (operator, value), entry in sorted(merged.items(), key=lambda kv: (_OPERATOR_ORDER[kv[0][0]], kv[0][1])):
            drafts.append(
                PredicateDraft(
                    field_name,
                    operator,
                    value,
                    entry["source"],
                    tuple(entry["levels"]),
                    tuple(entry["raw"]),
                    rule_source=rule_source,
                    timeframe=None,
                )
            )

    return drafts


def evaluate_predicate_matrix(
    con: duckdb.DuckDBPyConnection,
    population: ResearchPopulation,
    drafts: list[PredicateDraft],
) -> np.ndarray:
    """X (N x D) bool over ``population`` rows, one column per draft.

    Each column is computed by DuckDB with the registry's own SQL for that
    predicate, i.e. the Results Explorer definition; NULL comparisons are FALSE.
    """
    exprs: list[str] = []
    select_params: list[Any] = []
    for j, draft in enumerate(drafts):
        sql, params = FILTER_DEFINITIONS[draft.field].predicate(draft.operator, draft.value)
        exprs.append(f"COALESCE(({sql}), FALSE) AS p{j}")
        select_params.extend(params)
    select_sql = ", ".join(["s.setup_id", *exprs])

    sql, base_params = population_query(
        select_sql,
        population.target_r,
        None,
        population.execution_model_version,
        population.resolution,
        order_by=ROW_ORDER,
    )

    # Select-list placeholders precede the FROM/WHERE placeholders in the SQL text.
    columns = con.execute(sql, [*select_params, *base_params]).fetchnumpy()

    ids = np.asarray(columns["setup_id"], dtype=object)
    if not np.array_equal(ids, population.setup_ids):
        raise AssertionError("predicate matrix rows are not aligned with the research population")
    matrix = np.empty((len(ids), len(drafts)), dtype=bool, order="F")
    for j in range(len(drafts)):
        matrix[:, j] = np.asarray(columns[f"p{j}"], dtype=bool)
    return matrix


def finalize_predicates(
    drafts: list[PredicateDraft],
    matrix: np.ndarray,
    discovery_rows: np.ndarray,
) -> tuple[list[Predicate], np.ndarray, list[dict[str, Any]]]:
    """Drop uninformative columns using DISCOVERY rows only and assign predicate ids.

    Dropped: no discovery support, true for every discovery setup, or the exact
    same discovery population as an earlier predicate (e.g. two predicates that
    select the same instrument). The earlier predicate in canonical order is kept.
    """
    discovery_matrix = matrix[discovery_rows]
    n_discovery = discovery_matrix.shape[0]
    support = discovery_matrix.sum(axis=0)
    kept: list[int] = []
    dropped: list[dict[str, Any]] = []
    seen: dict[bytes, int] = {}
    for j, draft in enumerate(drafts):
        reason = None
        if support[j] == 0:
            reason = "no discovery setup satisfies it"
        elif support[j] == n_discovery:
            reason = "every discovery setup satisfies it"
        else:
            key = np.packbits(discovery_matrix[:, j]).tobytes()
            if key in seen:
                reason = f"same discovery population as '{drafts[seen[key]].label}'"
            else:
                seen[key] = j
        if reason:
            dropped.append({**_draft_record(draft), "reason": reason, "discovery_support": int(support[j])})
        else:
            kept.append(j)

    predicates = [
        Predicate(
            predicate_id=f"P{i + 1:04d}",
            index=i,
            field=drafts[j].field,
            operator=drafts[j].operator,
            value=drafts[j].value,
            group=dimension_group(drafts[j].field),
            label=drafts[j].label,
            source=drafts[j].source,
            quantile_levels=drafts[j].quantile_levels,
            raw_quantiles=drafts[j].raw_quantiles,
            discovery_support=int(support[j]),
            rule_source=drafts[j].rule_source,
            timeframe=drafts[j].timeframe,
        )
        for i, j in enumerate(kept)
    ]
    return predicates, np.asfortranarray(matrix[:, kept]), dropped


def _draft_record(draft: PredicateDraft) -> dict[str, Any]:
    return {
        "field": draft.field,
        "operator": draft.operator,
        "value": draft.value,
        "label": draft.label,
        "source": draft.source,
        "rule_source": draft.rule_source,
        "timeframe": draft.timeframe,
    }


# ---------------------------------------------------------------------------
# Per-period evaluation sets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluationSet:
    """One period's rows. Row i of X and of every vector describes setup_ids[i]."""

    period: str  # "discovery" | "confirmation" | "all"
    setup_ids: np.ndarray
    X: np.ndarray  # (n, M) bool, Fortran order: each predicate column is contiguous
    outcome_code: np.ndarray
    realized_r: np.ndarray

    def __post_init__(self) -> None:
        n = len(self.setup_ids)
        if self.X.ndim != 2 or self.X.shape[0] != n or self.X.dtype != np.bool_:
            raise AssertionError(f"{self.period}: X shape {self.X.shape} does not match {n} setup ids")
        if self.outcome_code.shape != (n,) or self.realized_r.shape != (n,):
            raise AssertionError(f"{self.period}: outcome vectors are not aligned with X")
        if len(pd.unique(self.setup_ids)) != n:
            raise AssertionError(f"{self.period}: duplicate setup ids")

    def __len__(self) -> int:
        return len(self.setup_ids)


def evaluation_set(
    population: ResearchPopulation, matrix: np.ndarray, rows: np.ndarray, period: str
) -> EvaluationSet:
    if matrix.shape[0] != len(population):
        raise AssertionError("predicate matrix and population have different row counts")
    return EvaluationSet(
        period=period,
        setup_ids=population.setup_ids[rows],
        X=np.asfortranarray(matrix[rows]),
        outcome_code=population.outcome_code[rows],
        realized_r=population.realized_r[rows],
    )
