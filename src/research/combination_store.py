"""DuckDB storage for combination-search runs (derived, rebuildable research results).

    combination_runs        one row per run: configuration, split, counts, baselines, timings
    combination_predicates  the run's frozen predicate list (thresholds fixed from discovery)
    combination_results     one row per evaluated candidate: discovery metrics for every
                            candidate, confirmation metrics for the selected ones

These tables hold search output, never canonical truth. Deleting them loses
nothing that `python -m src.cli search-combinations` cannot recompute.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any, Sequence

import logging
import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

from src.research.combination_matrix import (
    Predicate,
    PredicateDraft,
    evaluate_predicate_matrix,
    load_population,
    BREAK_EVEN, WIN, LOSS, AMBIGUOUS, NO_EXIT, INVALID_AT_ENTRY, NO_DATA, OUTCOMES,
)
from src.research.combination_config import MAX_SUPPORTED_DEPTH
from src.research.combination_search import wilson_interval_arrays

RUNS_TABLE = "combination_runs"
PREDICATES_TABLE = "combination_predicates"
RESULTS_TABLE = "combination_results"

_PERIOD_COUNTS = ("total", "wins", "losses", "ambiguous", "no_exit", "invalid_at_entry", "no_data", "decided")
_PERIOD_DOUBLES = (
    "decided_pct", "win_rate", "wilson_low", "wilson_high", "net_r", "expectancy_r", "retained_pct",
    "win_rate_delta_pp", "expectancy_delta_r", "wilson_low_delta_pp",
)

RUN_COLUMNS: tuple[tuple[str, str], ...] = (
    ("run_id", "VARCHAR PRIMARY KEY"),
    ("created_at", "TIMESTAMPTZ NOT NULL"),
    ("engine_version", "VARCHAR NOT NULL"),
    ("feature_version", "VARCHAR NOT NULL"),
    ("target_r", "DOUBLE NOT NULL"),
    ("execution_model_version", "VARCHAR NOT NULL"),
    ("resolution", "VARCHAR NOT NULL"),
    ("discovery_start", "DATE"),
    ("discovery_end", "DATE NOT NULL"),
    ("confirmation_start", "DATE NOT NULL"),
    ("confirmation_end", "DATE"),
    ("discovery_setups", "INTEGER"),
    ("confirmation_setups", "INTEGER"),
    ("max_depth", "INTEGER NOT NULL"),
    ("min_total", "INTEGER NOT NULL"),
    ("min_decided", "INTEGER NOT NULL"),
    ("min_retained_pct", "DOUBLE NOT NULL"),
    ("top_k", "INTEGER NOT NULL"),
    ("pareto_objectives", "VARCHAR"),
    ("ranking_metrics", "VARCHAR"),
    ("predicate_count", "INTEGER"),
    ("predicate_config_hash", "VARCHAR"),
    ("data_fingerprint", "VARCHAR"),
    ("candidates_evaluated", "INTEGER"),
    ("eligible_candidates", "INTEGER"),
    ("pareto_candidates", "INTEGER"),
    ("confirmation_candidates", "INTEGER"),
    ("runtime_seconds", "DOUBLE"),
    ("discovery_baseline_json", "VARCHAR"),
    ("confirmation_baseline_json", "VARCHAR"),
    ("search_space_json", "VARCHAR"),
    ("config_json", "VARCHAR"),
    ("timings_json", "VARCHAR"),
    ("dropped_predicates_json", "VARCHAR"),
    ("backend", "VARCHAR"),
)

PREDICATE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("run_id", "VARCHAR NOT NULL"),
    ("predicate_id", "VARCHAR NOT NULL"),
    ("position", "INTEGER NOT NULL"),
    ("dimension_group", "VARCHAR NOT NULL"),
    ("field", "VARCHAR NOT NULL"),
    ("operator", "VARCHAR NOT NULL"),
    ("value_json", "VARCHAR NOT NULL"),
    ("label", "VARCHAR NOT NULL"),
    ("source", "VARCHAR NOT NULL"),
    ("quantile_levels_json", "VARCHAR"),
    ("raw_quantiles_json", "VARCHAR"),
    ("discovery_support", "INTEGER NOT NULL"),
    ("discovery_support_pct", "DOUBLE NOT NULL"),
    ("rule_source", "VARCHAR"),
    ("timeframe", "VARCHAR"),
)

RESULT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("run_id", "VARCHAR NOT NULL"),
    ("candidate_id", "VARCHAR NOT NULL"),
    ("filter_id", "VARCHAR NOT NULL"),
    ("depth", "INTEGER NOT NULL"),
    ("predicate_ids", "VARCHAR NOT NULL"),
    ("predicate_spec_json", "VARCHAR NOT NULL"),
    ("filter_description", "VARCHAR NOT NULL"),
    ("eligible", "BOOLEAN NOT NULL"),
    ("exclusion_reason", "VARCHAR"),
    ("redundant_with", "VARCHAR"),
    ("is_pareto", "BOOLEAN NOT NULL"),
    ("rank_expectancy", "INTEGER"),
    ("rank_wilson_low", "INTEGER"),
    ("rank_win_rate", "INTEGER"),
    ("rank_decided", "INTEGER"),
    ("selection_reasons", "VARCHAR"),
    *((f"discovery_{m}", "INTEGER") for m in _PERIOD_COUNTS),
    *((f"discovery_{m}", "DOUBLE") for m in _PERIOD_DOUBLES),
    ("confirmation_evaluated", "BOOLEAN NOT NULL"),
    *((f"confirmation_{m}", "INTEGER") for m in _PERIOD_COUNTS),
    *((f"confirmation_{m}", "DOUBLE") for m in _PERIOD_DOUBLES),
    ("confirmation_minus_discovery_win_rate_pp", "DOUBLE"),
    ("confirmation_minus_discovery_expectancy_r", "DOUBLE"),
    ("parent_candidate_id", "VARCHAR"),
    ("parent_filter_description", "VARCHAR"),
)
RESULT_COLUMN_NAMES = tuple(name for name, _ in RESULT_COLUMNS)

# Candidate views offered to readers (the dashboard): name -> WHERE clause.
CANDIDATE_VIEWS = {
    "confirmation": "confirmation_evaluated",
    "pareto": "is_pareto",
    "eligible": "eligible",
    "all": "TRUE",
}
SORTABLE_COLUMNS = frozenset(
    name for name, sql_type in RESULT_COLUMNS if sql_type.startswith(("INTEGER", "DOUBLE", "BOOLEAN"))
)


def _ddl(table: str, columns: Sequence[tuple[str, str]], extra: str = "") -> str:
    body = ",\n    ".join(f"{name} {sql_type}" for name, sql_type in columns)
    return f"CREATE TABLE IF NOT EXISTS {table} (\n    {body}{extra}\n)"


def _tables_are_initialized(
    con: duckdb.DuckDBPyConnection, definitions: Sequence[tuple[str, Sequence[tuple[str, str]]]]
) -> bool:
    """Inspect only the current catalog/schema; initialized readers must issue no DDL."""
    names = [table for table, _ in definitions]
    columns = {}
    for table, column in con.execute(
        "SELECT c.table_name, c.column_name FROM information_schema.columns c "
        "JOIN information_schema.tables t USING (table_catalog, table_schema, table_name) "
        "WHERE c.table_catalog = current_database() AND c.table_schema = current_schema() "
        "AND t.table_type = 'BASE TABLE' AND c.table_name IN (" + ", ".join("?" for _ in names) + ")",
        names,
    ).fetchall():
        columns.setdefault(table, set()).add(column)
    return all({name for name, _ in expected} <= columns.get(table, set()) for table, expected in definitions)


def init_combination_tables(con: duckdb.DuckDBPyConnection) -> None:
    # Even CREATE IF NOT EXISTS is rejected by a read-only DuckDB connection.
    if _tables_are_initialized(con, (
        (RUNS_TABLE, RUN_COLUMNS), (PREDICATES_TABLE, PREDICATE_COLUMNS), (RESULTS_TABLE, RESULT_COLUMNS)
    )):
        return
    con.execute(_ddl(RUNS_TABLE, RUN_COLUMNS))
    con.execute(_ddl(PREDICATES_TABLE, PREDICATE_COLUMNS, ",\n    PRIMARY KEY (run_id, predicate_id)"))
    con.execute(_ddl(RESULTS_TABLE, RESULT_COLUMNS, ",\n    PRIMARY KEY (run_id, candidate_id)"))
    # Migrate existing tables if columns are missing
    for table, cols in ((RUNS_TABLE, RUN_COLUMNS), (PREDICATES_TABLE, PREDICATE_COLUMNS), (RESULTS_TABLE, RESULT_COLUMNS)):
        try:
            existing = {r[1] for r in con.execute(f"PRAGMA table_info('{table}')").fetchall()}
            for col_name, col_type in cols:
                if col_name not in existing:
                    type_clean = col_type.split(" PRIMARY")[0].split(" NOT NULL")[0]
                    con.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {type_clean}")
        except Exception:
            pass


def run_exists(con: duckdb.DuckDBPyConnection, run_id: str) -> bool:
    init_combination_tables(con)
    return con.execute(f"SELECT count(*) FROM {RUNS_TABLE} WHERE run_id = ?", [run_id]).fetchone()[0] > 0


def candidate_id_status(con: duckdb.DuckDBPyConnection, run_id: str, candidate_id: str) -> tuple[str, int]:
    """Classify user-supplied text against a run's authoritative candidate IDs.

    Returns ``("exact", 1)`` for a stored ID, ``("prefix", n)`` when the text is only the start of ``n``
    candidate IDs, else ``("missing", 0)``.  Search may use partial text; any action that mutates or
    navigates to one candidate (promote, open, save as setup, simulate) must require ``"exact"`` and
    must never pick one of several prefix matches on the caller's behalf.
    """
    init_combination_tables(con)
    text = str(candidate_id or "")
    if not text:
        return "missing", 0
    if con.execute(
        f"SELECT count(*) FROM {RESULTS_TABLE} WHERE run_id = ? AND candidate_id = ?", [run_id, text]
    ).fetchone()[0]:
        return "exact", 1
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    count = con.execute(
        f"SELECT count(*) FROM {RESULTS_TABLE} WHERE run_id = ? AND candidate_id LIKE ? ESCAPE '\\'",
        [run_id, escaped + "%"],
    ).fetchone()[0]
    return ("prefix", int(count)) if count else ("missing", 0)


def predicates_frame(run_id: str, predicates: Sequence[Predicate], discovery_setups: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "run_id": run_id,
                "predicate_id": p.predicate_id,
                "position": p.index,
                "dimension_group": p.group,
                "field": p.field,
                "operator": p.operator,
                "value_json": json.dumps(p.spec()["value"]),
                "label": p.label,
                "source": p.source,
                "quantile_levels_json": json.dumps(list(p.quantile_levels)) if p.quantile_levels else None,
                "raw_quantiles_json": json.dumps(list(p.raw_quantiles)) if p.raw_quantiles else None,
                "discovery_support": p.discovery_support,
                "discovery_support_pct": p.discovery_support / discovery_setups * 100.0 if discovery_setups else 0.0,
                "rule_source": getattr(p, "rule_source", p.source),
                "timeframe": getattr(p, "timeframe", None),
            }
            for p in predicates
        ],
        columns=[name for name, _ in PREDICATE_COLUMNS],
    )


def _insert(con: duckdb.DuckDBPyConnection, table: str, columns: Sequence[tuple[str, str]], frame: pd.DataFrame) -> None:
    """INSERT a frame, turning NaN into NULL (NaN is not a number to readers, nor valid JSON)."""
    select = []
    for name, sql_type in columns:
        if sql_type.startswith(("DOUBLE", "INTEGER")):
            target = "DOUBLE" if sql_type.startswith("DOUBLE") else "INTEGER"
            select.append(f"CASE WHEN isnan(CAST({name} AS DOUBLE)) THEN NULL ELSE CAST({name} AS {target}) END")
        elif sql_type.startswith("DATE"):
            select.append(f"CAST({name} AS DATE)")
        else:
            select.append(name)
    names = [name for name, _ in columns]
    con.register("_combination_incoming", frame[names])
    try:
        con.execute(f"INSERT INTO {table} ({', '.join(names)}) SELECT {', '.join(select)} FROM _combination_incoming")
    finally:
        con.unregister("_combination_incoming")


def save_run(
    con: duckdb.DuckDBPyConnection,
    run: dict[str, Any],
    predicates: pd.DataFrame,
    results: pd.DataFrame,
    *,
    replace: bool = False,
) -> None:
    """Store one run atomically. With ``replace`` an existing run with this id is overwritten."""
    init_combination_tables(con)
    run_id = run["run_id"]
    run_frame = pd.DataFrame([{name: run.get(name) for name, _ in RUN_COLUMNS}])
    con.execute("BEGIN TRANSACTION")
    try:
        if replace:
            delete_run(con, run_id, in_transaction=True)
        _insert(con, RUNS_TABLE, RUN_COLUMNS, run_frame)
        _insert(con, PREDICATES_TABLE, PREDICATE_COLUMNS, predicates)
        _insert(con, RESULTS_TABLE, RESULT_COLUMNS, results)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


_MATRIX_CACHE: dict[str, tuple[np.ndarray, dict[str, int]]] = {}


def delete_run(con: duckdb.DuckDBPyConnection, run_id: str, *, in_transaction: bool = False) -> None:
    init_combination_tables(con)
    _MATRIX_CACHE.pop(run_id, None)
    statements = [f"DELETE FROM {table} WHERE run_id = ?" for table in (RESULTS_TABLE, PREDICATES_TABLE, RUNS_TABLE)]
    if in_transaction:
        for sql in statements:
            con.execute(sql, [run_id])
        return
    con.execute("BEGIN TRANSACTION")
    try:
        for sql in statements:
            con.execute(sql, [run_id])
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def compute_managed_candidate_rows(
    con: duckdb.DuckDBPyConnection,
    run: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Compute true replay outcome statistics for a set of candidate rows under trade management."""
    run_id = run["run_id"]
    target_r = float(run["target_r"])
    exec_version = run.get("execution_model_version", "v1")
    resolution = run.get("resolution", "1m")
    norm_dir = str(direction_mode).strip().lower()
    be_r = float(break_even_trigger_r) if (break_even_trigger_r is not None and str(break_even_trigger_r).strip().lower() not in ("off", "none", "")) else None

    if be_r is not None:
        if be_r <= 0:
            raise ValueError(f"break_even_trigger_r must be positive (> 0), got {be_r}")
        if be_r >= target_r:
            raise ValueError(
                f"break_even_trigger_r ({be_r}) must be strictly less than target_r ({target_r})"
            )

    # A GET may only consume a complete managed cache. Generation is an explicit POST job.
    if be_r is not None and be_r > 0:
        from src.replay.results import require_managed_results
        require_managed_results(
            con,
            target_r=target_r,
            direction_mode=norm_dir,
            break_even_trigger_r=be_r,
            execution_model_version=exec_version,
            resolution=resolution,
        )

    pop = load_population(
        con,
        target_r=target_r,
        execution_model_version=exec_version,
        resolution=resolution,
        direction_mode=norm_dir,
        break_even_trigger_r=be_r,
    )

    disc_boundary = np.datetime64(run["discovery_end"], "D")
    conf_boundary = np.datetime64(run["confirmation_start"], "D")
    disc_mask = pop.session_dates <= disc_boundary
    if run.get("discovery_start"):
        disc_mask &= (pop.session_dates >= np.datetime64(run["discovery_start"], "D"))
    conf_mask = pop.session_dates >= conf_boundary
    if run.get("confirmation_end"):
        conf_mask &= (pop.session_dates <= np.datetime64(run["confirmation_end"], "D"))

    # Discovery baseline
    disc_counts = np.bincount(pop.outcome_code[disc_mask], minlength=len(OUTCOMES))
    disc_be = int(disc_counts[BREAK_EVEN])
    disc_decided = int(disc_counts[WIN] + disc_counts[LOSS] + disc_be)
    disc_wr = float(disc_counts[WIN] / disc_decided) if disc_decided > 0 else 0.0
    disc_net_r = float(pop.realized_r[disc_mask].sum())
    disc_exp = float(disc_net_r / disc_decided) if disc_decided > 0 else 0.0
    w_low, w_high = wilson_interval_arrays(np.array([disc_counts[WIN]]), np.array([disc_counts[LOSS] + disc_be]))
    disc_baseline = {
        "total": int(disc_counts.sum()),
        "wins": int(disc_counts[WIN]),
        "losses": int(disc_counts[LOSS]),
        "break_even": disc_be,
        "be_exits": disc_be,
        "ambiguous": int(disc_counts[AMBIGUOUS]),
        "no_exit": int(disc_counts[NO_EXIT]),
        "invalid_at_entry": int(disc_counts[INVALID_AT_ENTRY]),
        "no_data": int(disc_counts[NO_DATA]),
        "decided": disc_decided,
        "decided_pct": float(disc_decided / disc_counts.sum() * 100.0) if disc_counts.sum() > 0 else 0.0,
        "win_rate": disc_wr,
        "wilson_low": float(w_low[0]) if disc_decided > 0 else 0.0,
        "wilson_high": float(w_high[0]) if disc_decided > 0 else 0.0,
        "net_r": disc_net_r,
        "expectancy_r": disc_exp,
        "retained_pct": 100.0,
    }

    # Confirmation baseline
    conf_counts = np.bincount(pop.outcome_code[conf_mask], minlength=len(OUTCOMES))
    conf_be = int(conf_counts[BREAK_EVEN])
    conf_decided = int(conf_counts[WIN] + conf_counts[LOSS] + conf_be)
    conf_wr = float(conf_counts[WIN] / conf_decided) if conf_decided > 0 else 0.0
    conf_net_r = float(pop.realized_r[conf_mask].sum())
    conf_exp = float(conf_net_r / conf_decided) if conf_decided > 0 else 0.0
    cw_low, cw_high = wilson_interval_arrays(np.array([conf_counts[WIN]]), np.array([conf_counts[LOSS] + conf_be]))
    conf_baseline = {
        "total": int(conf_counts.sum()),
        "wins": int(conf_counts[WIN]),
        "losses": int(conf_counts[LOSS]),
        "break_even": conf_be,
        "be_exits": conf_be,
        "ambiguous": int(conf_counts[AMBIGUOUS]),
        "no_exit": int(conf_counts[NO_EXIT]),
        "invalid_at_entry": int(conf_counts[INVALID_AT_ENTRY]),
        "no_data": int(conf_counts[NO_DATA]),
        "decided": conf_decided,
        "decided_pct": float(conf_decided / conf_counts.sum() * 100.0) if conf_counts.sum() > 0 else 0.0,
        "win_rate": conf_wr,
        "wilson_low": float(cw_low[0]) if conf_decided > 0 else 0.0,
        "wilson_high": float(cw_high[0]) if conf_decided > 0 else 0.0,
        "net_r": conf_net_r,
        "expectancy_r": conf_exp,
        "retained_pct": 100.0,
    }

    if run_id in _MATRIX_CACHE:
        matrix, pred_pos_map = _MATRIX_CACHE[run_id]
    else:
        preds = get_predicates(con, run_id)
        pred_pos_map = {p["predicate_id"]: p["position"] for p in preds}
        all_drafts = [
            PredicateDraft(
                field=p["field"],
                operator=p["operator"],
                value=p["value"],
                source=p["source"],
                rule_source=p.get("rule_source", "setup"),
                timeframe=p.get("timeframe"),
            )
            for p in preds
        ]
        matrix = evaluate_predicate_matrix(con, pop, all_drafts)
        _MATRIX_CACHE[run_id] = (matrix, pred_pos_map)

    updated_rows = []
    cand_map = {}

    for orig_row in candidate_rows:
        row = dict(orig_row)
        pids = [pid.strip() for pid in row["predicate_ids"].split(",") if pid.strip()]
        col_idxs = [pred_pos_map[pid] for pid in pids if pid in pred_pos_map]

        if len(col_idxs) == 0:
            cand_mask = np.ones(len(pop), dtype=bool)
        elif len(col_idxs) == 1:
            cand_mask = matrix[:, col_idxs[0]]
        else:
            cand_mask = matrix[:, col_idxs[0]].copy()
            for idx in col_idxs[1:]:
                cand_mask &= matrix[:, idx]

        # Discovery metrics
        d_m = cand_mask & disc_mask
        d_counts = np.bincount(pop.outcome_code[d_m], minlength=len(OUTCOMES))
        d_total = int(d_m.sum())
        d_wins = int(d_counts[WIN])
        d_losses = int(d_counts[LOSS])
        d_be = int(d_counts[BREAK_EVEN])
        d_ambiguous = int(d_counts[AMBIGUOUS])
        d_no_exit = int(d_counts[NO_EXIT])
        d_invalid = int(d_counts[INVALID_AT_ENTRY])
        d_no_data = int(d_counts[NO_DATA])
        d_decided = d_wins + d_losses + d_be
        d_decided_pct = float(d_decided / d_total * 100.0) if d_total > 0 else None
        d_wr = float(d_wins / d_decided) if d_decided > 0 else None
        w_l, w_h = wilson_interval_arrays(np.array([d_wins]), np.array([d_losses + d_be]))
        d_wilson_low = float(w_l[0]) if d_decided > 0 else None
        d_wilson_high = float(w_h[0]) if d_decided > 0 else None
        d_net_r = float(pop.realized_r[d_m].sum()) if d_decided > 0 else None
        d_exp = float(d_net_r / d_decided) if (d_decided > 0 and d_net_r is not None) else None
        d_retained_pct = float(d_total / disc_baseline["total"] * 100.0) if disc_baseline["total"] > 0 else None
        d_wr_delta_pp = float((d_wr - disc_baseline["win_rate"]) * 100.0) if (d_wr is not None and disc_baseline.get("win_rate") is not None) else None
        d_exp_delta_r = float(d_exp - disc_baseline["expectancy_r"]) if (d_exp is not None and disc_baseline.get("expectancy_r") is not None) else None
        d_wilson_low_delta_pp = float((d_wilson_low - disc_baseline["wilson_low"]) * 100.0) if (d_wilson_low is not None and disc_baseline.get("wilson_low") is not None) else None

        row["discovery_total"] = d_total
        row["discovery_wins"] = d_wins
        row["discovery_losses"] = d_losses
        row["discovery_break_even"] = d_be
        row["discovery_be_exits"] = d_be
        row["discovery_ambiguous"] = d_ambiguous
        row["discovery_no_exit"] = d_no_exit
        row["discovery_invalid_at_entry"] = d_invalid
        row["discovery_no_data"] = d_no_data
        row["discovery_decided"] = d_decided
        row["discovery_decided_pct"] = d_decided_pct
        row["discovery_win_rate"] = d_wr
        row["discovery_wilson_low"] = d_wilson_low
        row["discovery_wilson_high"] = d_wilson_high
        row["discovery_net_r"] = d_net_r
        row["discovery_expectancy_r"] = d_exp
        row["discovery_retained_pct"] = d_retained_pct
        row["discovery_win_rate_delta_pp"] = d_wr_delta_pp
        row["discovery_expectancy_delta_r"] = d_exp_delta_r
        row["discovery_wilson_low_delta_pp"] = d_wilson_low_delta_pp

        if row.get("confirmation_evaluated"):
            c_m = cand_mask & conf_mask
            c_counts = np.bincount(pop.outcome_code[c_m], minlength=len(OUTCOMES))
            c_total = int(c_m.sum())
            c_wins = int(c_counts[WIN])
            c_losses = int(c_counts[LOSS])
            c_be = int(c_counts[BREAK_EVEN])
            c_ambiguous = int(c_counts[AMBIGUOUS])
            c_no_exit = int(c_counts[NO_EXIT])
            c_invalid = int(c_counts[INVALID_AT_ENTRY])
            c_no_data = int(c_counts[NO_DATA])
            c_decided = c_wins + c_losses + c_be
            c_decided_pct = float(c_decided / c_total * 100.0) if c_total > 0 else None
            c_wr = float(c_wins / c_decided) if c_decided > 0 else None
            cw_l, cw_h = wilson_interval_arrays(np.array([c_wins]), np.array([c_losses + c_be]))
            c_wilson_low = float(cw_l[0]) if c_decided > 0 else None
            c_wilson_high = float(cw_h[0]) if c_decided > 0 else None
            c_net_r = float(pop.realized_r[c_m].sum()) if c_decided > 0 else None
            c_exp = float(c_net_r / c_decided) if (c_decided > 0 and c_net_r is not None) else None
            c_retained_pct = float(c_total / conf_baseline["total"] * 100.0) if conf_baseline["total"] > 0 else None
            c_wr_delta_pp = float((c_wr - conf_baseline["win_rate"]) * 100.0) if (c_wr is not None and conf_baseline.get("win_rate") is not None) else None
            c_exp_delta_r = float(c_exp - conf_baseline["expectancy_r"]) if (c_exp is not None and conf_baseline.get("expectancy_r") is not None) else None
            c_wilson_low_delta_pp = float((c_wilson_low - conf_baseline["wilson_low"]) * 100.0) if (c_wilson_low is not None and conf_baseline.get("wilson_low") is not None) else None

            c_minus_d_wr_pp = float((c_wr - d_wr) * 100.0) if (c_wr is not None and d_wr is not None) else None
            c_minus_d_exp_r = float(c_exp - d_exp) if (c_exp is not None and d_exp is not None) else None

            row["confirmation_total"] = c_total
            row["confirmation_wins"] = c_wins
            row["confirmation_losses"] = c_losses
            row["confirmation_break_even"] = c_be
            row["confirmation_be_exits"] = c_be
            row["confirmation_ambiguous"] = c_ambiguous
            row["confirmation_no_exit"] = c_no_exit
            row["confirmation_invalid_at_entry"] = c_invalid
            row["confirmation_no_data"] = c_no_data
            row["confirmation_decided"] = c_decided
            row["confirmation_decided_pct"] = c_decided_pct
            row["confirmation_win_rate"] = c_wr
            row["confirmation_wilson_low"] = c_wilson_low
            row["confirmation_wilson_high"] = c_wilson_high
            row["confirmation_net_r"] = c_net_r
            row["confirmation_expectancy_r"] = c_exp
            row["confirmation_retained_pct"] = c_retained_pct
            row["confirmation_win_rate_delta_pp"] = c_wr_delta_pp
            row["confirmation_expectancy_delta_r"] = c_exp_delta_r
            row["confirmation_wilson_low_delta_pp"] = c_wilson_low_delta_pp
            row["confirmation_minus_discovery_win_rate_pp"] = c_minus_d_wr_pp
            row["confirmation_minus_discovery_expectancy_r"] = c_minus_d_exp_r

        updated_rows.append(row)
        cand_map[row["candidate_id"]] = row

    return updated_rows, disc_baseline, conf_baseline


def compute_reverse_candidate_rows(
    con: duckdb.DuckDBPyConnection,
    run: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Compute true reverse replay outcome statistics for a set of candidate rows."""
    return compute_managed_candidate_rows(
        con, run, candidate_rows, direction_mode="reverse", break_even_trigger_r=None
    )


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


def _records(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any]) -> list[dict[str, Any]]:
    """Rows as dicts; dates as ISO strings, timestamps in UTC whatever the session time zone."""
    cursor = con.execute(sql, params)
    names = [d[0] for d in cursor.description]
    out = []
    for row in cursor.fetchall():
        record = {}
        for name, value in zip(names, row):
            if isinstance(value, datetime) and value.tzinfo is not None:
                value = value.astimezone(timezone.utc)
            record[name] = value.isoformat() if hasattr(value, "isoformat") else value
        out.append(record)
    return out


_JSON_RUN_FIELDS = (
    "discovery_baseline_json", "confirmation_baseline_json", "search_space_json", "config_json",
    "timings_json", "dropped_predicates_json",
)


def _decode_run(record: dict[str, Any]) -> dict[str, Any]:
    for name in _JSON_RUN_FIELDS:
        raw = record.pop(name, None)
        record[name.removesuffix("_json")] = json.loads(raw) if raw else None
    return record


def format_date_range(start: Any, end: Any) -> str:
    s_yr = str(start)[:4] if start else ""
    e_yr = str(end)[:4] if end else ""
    if s_yr and e_yr:
        if s_yr == e_yr:
            return s_yr
        if len(s_yr) == 4 and len(e_yr) == 4 and s_yr[:2] == e_yr[:2]:
            return f"{s_yr}–{e_yr[2:]}"
        return f"{s_yr}–{e_yr}"
    if e_yr:
        return f"→{e_yr}"
    if s_yr:
        return f"{s_yr}→"
    return ""


def format_run_label(r: dict[str, Any]) -> str:
    """Format human-readable run display label, e.g. '2R · Setup · D3 · 2018–19 → 2020–21'."""
    config = r.get("config") if isinstance(r.get("config"), dict) else {}
    split = r.get("split") if isinstance(r.get("split"), dict) else {}

    def stored(name: str) -> Any:
        value = r.get(name)
        if value is None:
            value = config.get(name)
        if value is None:
            value = split.get(name)
        return value

    parts: list[str] = []
    target_r = stored("target_r")
    if target_r is not None:
        try:
            tr = float(target_r)
            parts.append(f"{tr:g}R")
        except (ValueError, TypeError):
            parts.append(f"{target_r}R")

    dataset_id = stored("dataset_id")
    if dataset_id is not None:
        parts.append("Setup")

    depth = stored("max_depth")
    if depth is not None:
        parts.append(f"D{depth}")
    d_range = format_date_range(stored("discovery_start"), stored("discovery_end"))
    c_range = format_date_range(stored("confirmation_start"), stored("confirmation_end"))
    if d_range and c_range:
        parts.append(f"{d_range} → {c_range}")
    elif d_range:
        parts.append(d_range)
    elif c_range:
        parts.append(c_range)
    return " · ".join(parts)


def list_runs(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    init_combination_tables(con)
    summary = ", ".join(
        name for name, _ in RUN_COLUMNS if not name.endswith("_json")
    )
    records = _records(con, f"SELECT {summary} FROM {RUNS_TABLE} ORDER BY created_at DESC, run_id", [])
    for rec in records:
        rec["run_label"] = format_run_label(rec)
    return records


def get_run(con: duckdb.DuckDBPyConnection, run_id: str) -> dict[str, Any] | None:
    init_combination_tables(con)
    rows = _records(con, f"SELECT * FROM {RUNS_TABLE} WHERE run_id = ?", [run_id])
    if not rows:
        return None
    decoded = _decode_run(rows[0])
    decoded["run_label"] = format_run_label(decoded)
    return decoded


def get_predicates(con: duckdb.DuckDBPyConnection, run_id: str) -> list[dict[str, Any]]:
    init_combination_tables(con)
    rows = _records(con, f"SELECT * FROM {PREDICATES_TABLE} WHERE run_id = ? ORDER BY position", [run_id])
    for row in rows:
        row["value"] = json.loads(row.pop("value_json"))
        for name in ("quantile_levels_json", "raw_quantiles_json"):
            raw = row.pop(name)
            row[name.removesuffix("_json")] = json.loads(raw) if raw else []
    return rows


PREDICATE_MATCH_MODES = ("contains", "exact")
MAX_STRUCTURED_PREDICATES = 32  # request-size guard; real conjunctions are limited by run depth

# Candidate membership is the comma-joined canonical ``predicate_ids`` column (``P0001,P0042``):
# these two SQL fragments are the only places that interpret it.
_CANDIDATE_PREDICATE_LIST_SQL = "string_split(predicate_ids, ',')"
_CANDIDATE_CONDITION_COUNT_SQL = f"len({_CANDIDATE_PREDICATE_LIST_SQL})"


@dataclass(frozen=True)
class StructuredFilter:
    """Validated structural candidate filter: how many predicates, and which ones."""

    condition_count: int | None = None
    predicate_ids: tuple[str, ...] = ()
    predicate_match: str = "contains"
    conflict: str | None = None

    @property
    def active(self) -> bool:
        return self.condition_count is not None or bool(self.predicate_ids)

    def summary(self) -> dict[str, Any]:
        return {
            "condition_count": self.condition_count,
            "predicate_ids": list(self.predicate_ids),
            "predicate_match": self.predicate_match,
        }

    def sql(self) -> tuple[list[str], list[Any]]:
        conds: list[str] = []
        params: list[Any] = []
        if self.condition_count is not None:
            conds.append(f"{_CANDIDATE_CONDITION_COUNT_SQL} = ?")
            params.append(self.condition_count)
        for predicate_id in self.predicate_ids:
            conds.append(f"list_contains({_CANDIDATE_PREDICATE_LIST_SQL}, ?)")
            params.append(predicate_id)
        return conds, params


def resolve_structured_filter(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    condition_count: int | None,
    predicate_ids: Sequence[str] | None,
    predicate_match: str = "contains",
) -> StructuredFilter:
    """Validate a structural filter against the run's frozen predicate registry.

    Malformed input (bad count, unknown mode, unknown predicate id) raises ``ValueError``.
    A well-formed filter that no candidate can satisfy comes back with ``conflict`` set, so the
    caller can answer without running a query. In ``exact`` mode the selected predicates fix the
    condition count, which is derived here rather than trusted from the caller.
    """
    mode = str(predicate_match or "contains").strip().lower()
    if mode not in PREDICATE_MATCH_MODES:
        raise ValueError(f"predicate_match must be one of {list(PREDICATE_MATCH_MODES)}, got '{predicate_match}'")

    row = con.execute(f"SELECT max_depth FROM {RUNS_TABLE} WHERE run_id = ?", [run_id]).fetchone()
    max_depth = int(row[0]) if row and row[0] is not None else MAX_SUPPORTED_DEPTH
    if condition_count is not None:
        if isinstance(condition_count, bool) or int(condition_count) != condition_count:
            raise ValueError(f"condition_count must be an integer, got '{condition_count}'")
        condition_count = int(condition_count)
        if not 1 <= condition_count <= max_depth:
            raise ValueError(f"condition_count must be between 1 and {max_depth} for this run, got {condition_count}")

    requested = [str(pid).strip() for pid in (predicate_ids or []) if str(pid).strip()]
    if len(requested) > MAX_STRUCTURED_PREDICATES:
        raise ValueError(f"At most {MAX_STRUCTURED_PREDICATES} predicate ids can be selected")
    selected: list[str] = []
    if requested:
        registry = {
            str(pid).lower(): str(pid)
            for (pid,) in con.execute(f"SELECT predicate_id FROM {PREDICATES_TABLE} WHERE run_id = ?", [run_id]).fetchall()
        }
        unknown = [pid for pid in requested if pid.lower() not in registry]
        if unknown:
            raise ValueError(f"Unknown predicate id(s) for run '{run_id}': {', '.join(unknown)}")
        for pid in requested:
            canonical = registry[pid.lower()]
            if canonical not in selected:  # duplicates collapse: a conjunction holds a predicate once
                selected.append(canonical)

    n = len(selected)
    conflict = None
    if mode == "exact" and n:
        if condition_count is not None and condition_count != n:
            conflict = (
                f"An exact conjunction of {n} predicate{'s' if n != 1 else ''} always has {n} "
                f"condition{'s' if n != 1 else ''}, not {condition_count}."
            )
        condition_count = n
    elif n and condition_count is not None and n > condition_count:
        conflict = (
            f"No candidate can have {condition_count} total condition{'s' if condition_count != 1 else ''} "
            f"while requiring {n} different predicates."
        )
    if conflict is None and n > max_depth:
        conflict = f"This run searched conjunctions of up to {max_depth} conditions; {n} different predicates cannot match."
    return StructuredFilter(condition_count, tuple(selected), mode, conflict)


def get_candidates(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    view: str = "confirmation",
    sort: str = "discovery_expectancy_r",
    descending: bool = True,
    limit: int = 500,
    offset: int = 0,
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
    search_query: str | None = None,
    condition_count: int | None = None,
    predicate_ids: Sequence[str] | None = None,
    predicate_match: str = "contains",
) -> dict[str, Any]:
    """Candidate rows of one run. ``view`` and ``sort`` are allowlisted (no client SQL).

    If ``search_query`` is given, searches across the run's stored candidate universe using
    token-based matching against candidate_id, filter_id, filter_description, and predicate_ids,
    prioritizing exact candidate_id matches.

    ``condition_count``, ``predicate_ids`` and ``predicate_match`` add a structural filter on the
    stored conjunction membership (see :func:`resolve_structured_filter`). Like free-text search,
    an active structural filter searches the run's entire candidate universe. All active filters
    are ANDed.
    """
    init_combination_tables(con)
    if view not in CANDIDATE_VIEWS:
        raise ValueError(f"Unknown view '{view}'. Choose one of {sorted(CANDIDATE_VIEWS)}")
    if sort not in SORTABLE_COLUMNS:
        raise ValueError(f"Cannot sort by '{sort}'")
    limit = max(1, min(int(limit), 5000))
    offset = max(0, int(offset))

    structured = resolve_structured_filter(con, run_id, condition_count, predicate_ids, predicate_match)
    structure_summary = structured.summary() if structured.active else None
    if structured.conflict:
        # The filters cannot be satisfied by any candidate: skip the query entirely.
        return {
            "view": view,
            "sort": sort,
            "matching": 0,
            "rows": [],
            "direction_mode": str(direction_mode).strip().lower(),
            "break_even_trigger_r": None,
            "search_query": search_query,
            "structure": structure_summary,
            "conflict": structured.conflict,
            "limit": limit,
            "offset": offset,
        }

    tokens = [t.strip().lower() for t in (search_query or "").split() if t.strip()]
    if tokens or structured.active:
        # Search across the run's entire candidate universe
        conds = ["run_id = ?"]
        params: list[Any] = [run_id]
        structure_sql, structure_params = structured.sql()
        conds.extend(structure_sql)
        params.extend(structure_params)
        for token in tokens:
            pattern = f"%{token}%"
            if token.isdigit():
                # Bare numbers are meaningful in human descriptions (for
                # example "Risk 8"), but are too noisy in opaque IDs.
                conds.append("LOWER(filter_description) LIKE ?")
                params.append(pattern)
            else:
                conds.append(
                    "(LOWER(candidate_id) LIKE ? OR LOWER(filter_id) LIKE ? OR "
                    "LOWER(filter_description) LIKE ? OR LOWER(predicate_ids) LIKE ?)"
                )
                params.extend([pattern, pattern, pattern, pattern])
        where = " AND ".join(conds)
        matching = con.execute(f"SELECT count(*) FROM {RESULTS_TABLE} WHERE {where}", params).fetchone()[0]

        direction = "DESC" if descending else "ASC"
        tie_break = f"{sort} {direction} NULLS LAST, depth, predicate_ids, candidate_id"
        if tokens:
            exact_id = (search_query or "").strip().lower()
            order_sql = (
                "CASE WHEN LOWER(candidate_id) = ? THEN 0 WHEN LOWER(candidate_id) LIKE ? THEN 1 ELSE 2 END, "
                + tie_break
            )
            query_params = params + [exact_id, f"{exact_id}%"]
        else:
            order_sql = tie_break
            query_params = list(params)
        rows = _records(
            con,
            f"SELECT * FROM {RESULTS_TABLE} WHERE {where} ORDER BY {order_sql} LIMIT ? OFFSET ?",
            query_params + [limit, offset],
        )
        norm_dir = str(direction_mode).strip().lower()
        be_r = float(break_even_trigger_r) if (break_even_trigger_r is not None and str(break_even_trigger_r).strip().lower() not in ("off", "none", "")) else None
        is_managed = (norm_dir == "reverse") or (be_r is not None and be_r > 0)
        if is_managed and rows:
            run = get_run(con, run_id)
            if run:
                managed_rows, disc_baseline, conf_baseline = compute_managed_candidate_rows(
                    con, run, rows, direction_mode=norm_dir, break_even_trigger_r=be_r
                )
                for row in managed_rows:
                    row["filters"] = json.loads(row.pop("predicate_spec_json"))
                    row["direction_mode"] = norm_dir
                    row["break_even_trigger_r"] = be_r
                return {
                    "view": view,
                    "sort": sort,
                    "matching": int(matching),
                    "rows": managed_rows,
                    "direction_mode": norm_dir,
                    "break_even_trigger_r": be_r,
                    "discovery_baseline": disc_baseline,
                    "confirmation_baseline": conf_baseline,
                    "search_query": search_query,
                    "structure": structure_summary,
                    "limit": limit,
                    "offset": offset,
                }

        for row in rows:
            row["filters"] = json.loads(row.pop("predicate_spec_json"))
            row["direction_mode"] = "original"
            row["break_even_trigger_r"] = None
        return {
            "view": view,
            "sort": sort,
            "matching": int(matching),
            "rows": rows,
            "direction_mode": "original",
            "break_even_trigger_r": None,
            "search_query": search_query,
            "structure": structure_summary,
            "limit": limit,
            "offset": offset,
        }
    where = f"run_id = ? AND {CANDIDATE_VIEWS[view]}"
    matching = con.execute(f"SELECT count(*) FROM {RESULTS_TABLE} WHERE {where}", [run_id]).fetchone()[0]

    norm_dir = str(direction_mode).strip().lower()
    be_r = float(break_even_trigger_r) if (break_even_trigger_r is not None and str(break_even_trigger_r).strip().lower() not in ("off", "none", "")) else None
    is_managed = (norm_dir == "reverse") or (be_r is not None and be_r > 0)

    if is_managed:
        run = get_run(con, run_id)
        if run is None:
            raise ValueError(f"Run '{run_id}' not found")
        # For confirmation and pareto, query all candidates so sort on managed metric is accurate
        q_limit = 5000 if view in ("confirmation", "pareto") else offset + limit
        rows = _records(
            con,
            f"SELECT * FROM {RESULTS_TABLE} WHERE {where} "
            f"ORDER BY depth, predicate_ids LIMIT {q_limit}",
            [run_id],
        )
        if rows:
            managed_rows, disc_baseline, conf_baseline = compute_managed_candidate_rows(
                con, run, rows, direction_mode=norm_dir, break_even_trigger_r=be_r
            )
            # Sort by requested sort column
            def sort_key(r):
                v = r.get(sort)
                if v is None:
                    return (1, 0)
                return (0, -v if descending else v)

            managed_rows.sort(key=sort_key)
            for row in managed_rows:
                row["filters"] = json.loads(row.pop("predicate_spec_json"))
                row["direction_mode"] = norm_dir
                row["break_even_trigger_r"] = be_r
            return {
                "view": view,
                "sort": sort,
                "matching": int(matching),
                "rows": managed_rows[offset:offset + limit],
                "direction_mode": norm_dir,
                "break_even_trigger_r": be_r,
                "discovery_baseline": disc_baseline,
                "confirmation_baseline": conf_baseline,
                "limit": limit,
                "offset": offset,
            }
        else:
            return {
                "view": view,
                "sort": sort,
                "matching": 0,
                "rows": [],
                "direction_mode": norm_dir,
                "break_even_trigger_r": be_r,
                "limit": limit,
                "offset": offset,
            }

    direction = "DESC" if descending else "ASC"
    rows = _records(
        con,
        f"SELECT * FROM {RESULTS_TABLE} WHERE {where} "
        f"ORDER BY {sort} {direction} NULLS LAST, depth, predicate_ids LIMIT ? OFFSET ?",
        [run_id, limit, offset],
    )
    for row in rows:
        row["filters"] = json.loads(row.pop("predicate_spec_json"))
        row["direction_mode"] = "original"
        row["break_even_trigger_r"] = None
    return {
        "view": view,
        "sort": sort,
        "matching": int(matching),
        "rows": rows,
        "direction_mode": "original",
        "break_even_trigger_r": None,
        "limit": limit,
        "offset": offset,
    }


def get_candidate(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    candidate_id: str,
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
    *,
    include_baselines: bool = False,
) -> dict[str, Any] | None:
    """One candidate row, optionally re-evaluated under a direction / break-even lens.

    With ``include_baselines`` the row also carries ``discovery_baseline`` and
    ``confirmation_baseline``: the stored run baselines for the original lens, or the
    baselines recomputed under the same managed outcomes as the row.
    """
    init_combination_tables(con)
    rows = _records(
        con, f"SELECT * FROM {RESULTS_TABLE} WHERE run_id = ? AND candidate_id = ?", [run_id, candidate_id]
    )
    if not rows:
        return None
    norm_dir = str(direction_mode).strip().lower()
    be_r = float(break_even_trigger_r) if (break_even_trigger_r is not None and str(break_even_trigger_r).strip().lower() not in ("off", "none", "")) else None
    is_managed = (norm_dir == "reverse") or (be_r is not None and be_r > 0)
    if is_managed:
        run = get_run(con, run_id)
        if run:
            managed_rows, disc_baseline, conf_baseline = compute_managed_candidate_rows(
                con, run, rows, direction_mode=norm_dir, break_even_trigger_r=be_r
            )
            managed_rows[0]["filters"] = json.loads(managed_rows[0].pop("predicate_spec_json"))
            managed_rows[0]["direction_mode"] = norm_dir
            managed_rows[0]["break_even_trigger_r"] = be_r
            if include_baselines:
                managed_rows[0]["discovery_baseline"] = disc_baseline
                managed_rows[0]["confirmation_baseline"] = conf_baseline
            return managed_rows[0]
    rows[0]["filters"] = json.loads(rows[0].pop("predicate_spec_json"))
    rows[0]["direction_mode"] = "original"
    rows[0]["break_even_trigger_r"] = None
    if include_baselines:
        run = get_run(con, run_id)
        rows[0]["discovery_baseline"] = run["discovery_baseline"] if run else None
        rows[0]["confirmation_baseline"] = run["confirmation_baseline"] if run else None
    return rows[0]
