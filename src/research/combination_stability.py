"""Temporal Robustness & Stability Analysis for Combination Research.

Implements Mode A (Frozen Candidate Stability Audit):
- Calendar-year decomposition
- Rolling-window analysis (2-year, 3-year, era splits)
- Unfiltered baseline stability & relative-to-baseline deltas
- Summary diagnostics across discovery and confirmation periods
- Descriptive reliability and sample size flags

Never mutates source runs; evaluates frozen predicates exactly as persisted.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import duckdb
import numpy as np
import pandas as pd

from src.research.combination_config import DEFAULT_DISCOVERY_END
from src.research.combination_matrix import (
    AMBIGUOUS,
    INVALID_AT_ENTRY,
    LOSS,
    NO_DATA,
    NO_EXIT,
    OUTCOMES,
    WIN,
    CombinationSearchError,
    EvaluationSet,
    Predicate,
    PredicateDraft,
    ResearchPopulation,
    evaluate_predicate_matrix,
    load_population,
    parse_date,
    split_population,
)
from src.research.combination_search import (
    Conjunction,
    count_conjunctions,
    population_metrics,
    baseline_stats,
)
from src.research.combination_store import (
    RUNS_TABLE,
    PREDICATES_TABLE,
    RESULTS_TABLE,
    get_run,
    get_predicates,
    get_candidates,
    get_candidate,
    init_combination_tables,
    _tables_are_initialized,
)
from src.replay.statistics import wilson_interval_arrays

STABILITY_VERSION = "v1"

# Table Names
STABILITY_RUNS_TABLE = "combination_stability_runs"
STABILITY_YEARLY_TABLE = "combination_stability_yearly"
STABILITY_ROLLING_TABLE = "combination_stability_rolling"
STABILITY_SUMMARY_TABLE = "combination_stability_summary"

# Sample size thresholds
SAMPLE_OK = "OK"
SAMPLE_LOW = "LOW_SAMPLE"
SAMPLE_VERY_LOW = "VERY_LOW_SAMPLE"

# Eras are inclusive (start_year, end_year) pairs chosen by the caller; none are assumed.
DEFAULT_ERAS: tuple[tuple[int, int], ...] = ()

STABILITY_RUN_COLUMNS: tuple[tuple[str, str], ...] = (
    ("stability_run_id", "VARCHAR PRIMARY KEY"),
    ("source_run_id", "VARCHAR NOT NULL"),
    ("created_at", "TIMESTAMPTZ NOT NULL"),
    ("stability_version", "VARCHAR NOT NULL"),
    ("scope", "VARCHAR NOT NULL"),
    ("target_r", "DOUBLE NOT NULL"),
    ("execution_model_version", "VARCHAR NOT NULL"),
    ("resolution", "VARCHAR NOT NULL"),
    ("discovery_end", "DATE NOT NULL"),
    ("candidate_count", "INTEGER NOT NULL"),
    ("runtime_seconds", "DOUBLE NOT NULL"),
    ("config_json", "VARCHAR"),
    ("timings_json", "VARCHAR"),
    ("summary_json", "VARCHAR"),
)

STABILITY_YEARLY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("stability_run_id", "VARCHAR NOT NULL"),
    ("candidate_id", "VARCHAR NOT NULL"),
    ("year", "INTEGER NOT NULL"),
    ("period_type", "VARCHAR NOT NULL"),
    ("total", "INTEGER NOT NULL"),
    ("decided", "INTEGER NOT NULL"),
    ("wins", "INTEGER NOT NULL"),
    ("losses", "INTEGER NOT NULL"),
    ("win_rate", "DOUBLE"),
    ("wilson_low", "DOUBLE"),
    ("wilson_high", "DOUBLE"),
    ("net_r", "DOUBLE"),
    ("expectancy_r", "DOUBLE"),
    ("coverage_pct_of_year", "DOUBLE"),
    ("ambiguous", "INTEGER NOT NULL"),
    ("no_exit", "INTEGER NOT NULL"),
    ("invalid_at_entry", "INTEGER NOT NULL"),
    ("no_data", "INTEGER NOT NULL"),
    ("sample_flag", "VARCHAR NOT NULL"),
    ("baseline_total", "INTEGER NOT NULL"),
    ("baseline_decided", "INTEGER NOT NULL"),
    ("baseline_win_rate", "DOUBLE"),
    ("baseline_expectancy_r", "DOUBLE"),
    ("delta_vs_year_baseline_expectancy", "DOUBLE"),
    ("delta_vs_year_baseline_wr_pp", "DOUBLE"),
    ("parent_candidate_id", "VARCHAR"),
    ("parent_total", "INTEGER"),
    ("parent_decided", "INTEGER"),
    ("parent_win_rate", "DOUBLE"),
    ("parent_expectancy_r", "DOUBLE"),
    ("child_total", "INTEGER"),
    ("child_decided", "INTEGER"),
    ("child_win_rate", "DOUBLE"),
    ("child_expectancy_r", "DOUBLE"),
    ("retained_of_parent_pct", "DOUBLE"),
    ("delta_win_rate_pp", "DOUBLE"),
    ("delta_expectancy_r", "DOUBLE"),
)

STABILITY_ROLLING_COLUMNS: tuple[tuple[str, str], ...] = (
    ("stability_run_id", "VARCHAR NOT NULL"),
    ("candidate_id", "VARCHAR NOT NULL"),
    ("window_type", "VARCHAR NOT NULL"),  # '2y', '3y', 'era'
    ("start_year", "INTEGER NOT NULL"),
    ("end_year", "INTEGER NOT NULL"),
    ("label", "VARCHAR NOT NULL"),  # '2010-2011'
    ("total", "INTEGER NOT NULL"),
    ("decided", "INTEGER NOT NULL"),
    ("wins", "INTEGER NOT NULL"),
    ("losses", "INTEGER NOT NULL"),
    ("win_rate", "DOUBLE"),
    ("wilson_low", "DOUBLE"),
    ("wilson_high", "DOUBLE"),
    ("net_r", "DOUBLE"),
    ("expectancy_r", "DOUBLE"),
    ("coverage_pct_of_window", "DOUBLE"),
    ("sample_flag", "VARCHAR NOT NULL"),
    ("baseline_total", "INTEGER NOT NULL"),
    ("baseline_decided", "INTEGER NOT NULL"),
    ("baseline_win_rate", "DOUBLE"),
    ("baseline_expectancy_r", "DOUBLE"),
    ("delta_vs_window_baseline_expectancy", "DOUBLE"),
    ("delta_vs_window_baseline_wr_pp", "DOUBLE"),
    ("parent_candidate_id", "VARCHAR"),
    ("parent_total", "INTEGER"),
    ("parent_decided", "INTEGER"),
    ("parent_win_rate", "DOUBLE"),
    ("parent_expectancy_r", "DOUBLE"),
    ("child_total", "INTEGER"),
    ("child_decided", "INTEGER"),
    ("child_win_rate", "DOUBLE"),
    ("child_expectancy_r", "DOUBLE"),
    ("retained_of_parent_pct", "DOUBLE"),
    ("delta_win_rate_pp", "DOUBLE"),
    ("delta_expectancy_r", "DOUBLE"),
)

STABILITY_SUMMARY_COLUMNS: tuple[tuple[str, str], ...] = (
    ("stability_run_id", "VARCHAR NOT NULL"),
    ("candidate_id", "VARCHAR NOT NULL"),
    ("filter_description", "VARCHAR NOT NULL"),
    ("years_with_decided_trades", "INTEGER NOT NULL"),
    ("positive_expectancy_years", "INTEGER NOT NULL"),
    ("negative_expectancy_years", "INTEGER NOT NULL"),
    ("zero_expectancy_years", "INTEGER NOT NULL"),
    ("positive_year_pct", "DOUBLE NOT NULL"),
    ("median_yearly_expectancy", "DOUBLE"),
    ("mean_yearly_expectancy", "DOUBLE"),
    ("min_yearly_expectancy", "DOUBLE"),
    ("max_yearly_expectancy", "DOUBLE"),
    ("std_yearly_expectancy", "DOUBLE"),
    ("median_yearly_win_rate", "DOUBLE"),
    ("worst_year", "INTEGER"),
    ("worst_year_decided", "INTEGER"),
    ("worst_year_expectancy", "DOUBLE"),
    ("best_year", "INTEGER"),
    ("best_year_decided", "INTEGER"),
    ("best_year_expectancy", "DOUBLE"),
    ("confirmation_years_available", "INTEGER NOT NULL"),
    ("confirmation_positive_years", "INTEGER NOT NULL"),
    ("confirmation_negative_years", "INTEGER NOT NULL"),
    ("confirmation_zero_years", "INTEGER NOT NULL"),
    ("confirmation_positive_year_pct", "DOUBLE NOT NULL"),
    ("confirmation_median_expectancy", "DOUBLE"),
    ("confirmation_min_expectancy", "DOUBLE"),
    ("confirmation_max_expectancy", "DOUBLE"),
    ("has_parent", "BOOLEAN NOT NULL"),
    ("parent_candidate_id", "VARCHAR"),
    ("temporal_coverage_flag", "VARCHAR NOT NULL"),
    ("annual_sign_flag", "VARCHAR NOT NULL"),
    ("confirmation_sign_flag", "VARCHAR NOT NULL"),
    ("sample_flag", "VARCHAR NOT NULL"),
)


def _ddl(table: str, columns: Sequence[tuple[str, str]], extra: str = "") -> str:
    body = ",\n    ".join(f"{name} {sql_type}" for name, sql_type in columns)
    return f"CREATE TABLE IF NOT EXISTS {table} (\n    {body}{extra}\n)"


def init_stability_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Initialize DuckDB tables for stability analysis."""
    if _tables_are_initialized(con, (
        (STABILITY_RUNS_TABLE, STABILITY_RUN_COLUMNS),
        (STABILITY_YEARLY_TABLE, STABILITY_YEARLY_COLUMNS),
        (STABILITY_ROLLING_TABLE, STABILITY_ROLLING_COLUMNS),
        (STABILITY_SUMMARY_TABLE, STABILITY_SUMMARY_COLUMNS),
    )):
        return
    con.execute(_ddl(STABILITY_RUNS_TABLE, STABILITY_RUN_COLUMNS))
    con.execute(
        _ddl(
            STABILITY_YEARLY_TABLE,
            STABILITY_YEARLY_COLUMNS,
            ",\n    PRIMARY KEY (stability_run_id, candidate_id, year)",
        )
    )
    con.execute(
        _ddl(
            STABILITY_ROLLING_TABLE,
            STABILITY_ROLLING_COLUMNS,
            ",\n    PRIMARY KEY (stability_run_id, candidate_id, window_type, start_year, end_year)",
        )
    )
    con.execute(
        _ddl(
            STABILITY_SUMMARY_TABLE,
            STABILITY_SUMMARY_COLUMNS,
            ",\n    PRIMARY KEY (stability_run_id, candidate_id)",
        )
    )


def classify_sample_flag(decided: int) -> str:
    """Classify sample size reliability per Section 10."""
    if decided >= 100:
        return SAMPLE_OK
    elif decided >= 50:
        return SAMPLE_LOW
    else:
        return SAMPLE_VERY_LOW


def classify_stability_flags(
    years_with_decided: int,
    positive_year_pct: float,
    confirmation_positive_year_pct: float,
    median_decided: float,
) -> dict[str, str]:
    """Mechanical descriptive labels for candidates per Section 24."""
    coverage = "Broad" if years_with_decided >= 14 else "Limited"

    if positive_year_pct >= 70.0:
        annual_sign = "Mostly Positive"
    elif positive_year_pct <= 30.0:
        annual_sign = "Mostly Negative"
    else:
        annual_sign = "Mixed"

    if confirmation_positive_year_pct >= 75.0:
        conf_sign = "Mostly Positive"
    elif confirmation_positive_year_pct <= 25.0:
        conf_sign = "Mostly Negative"
    else:
        conf_sign = "Mixed"

    if median_decided >= 100:
        sample = "Large"
    elif median_decided >= 50:
        sample = "Moderate"
    else:
        sample = "Small"

    return {
        "temporal_coverage_flag": coverage,
        "annual_sign_flag": annual_sign,
        "confirmation_sign_flag": conf_sign,
        "sample_flag": sample,
    }


@dataclass(frozen=True)
class StabilityConfig:
    """User-selectable parameters for a Stability Audit."""

    source_run_id: str
    scope: str = "confirmation"  # "confirmation" (default, 109 candidates) or "pareto" (61)
    annual: bool = True
    rolling_2y: bool = True
    rolling_3y: bool = True
    parent_comparison: bool = True
    eras: tuple[tuple[int, int], ...] = DEFAULT_ERAS

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_run_id": self.source_run_id,
            "scope": self.scope,
            "annual": self.annual,
            "rolling_2y": self.rolling_2y,
            "rolling_3y": self.rolling_3y,
            "parent_comparison": self.parent_comparison,
            "eras": [list(e) for e in self.eras],
        }


def compute_stability_run_id(source_run_id: str, scope: str) -> str:
    payload = f"{source_run_id}:{scope}:{STABILITY_VERSION}"
    return "SR-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def run_stability_audit(
    con: duckdb.DuckDBPyConnection,
    config: StabilityConfig,
    *,
    progress_callback: Callable[[str, float], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Execute Mode A Frozen Candidate Stability Audit.

    Evaluates the exact frozen rules from the source combination run across:
    - Each calendar year
    - Rolling 2-year and 3-year windows
    - Coarse temporal eras
    - Parent vs child incremental deltas
    - Baseline comparative metrics
    """
    init_combination_tables(con)
    init_stability_tables(con)

    def report_progress(msg: str, pct: float) -> None:
        if progress_callback:
            progress_callback(msg, pct)

    if cancel_check and cancel_check():
        raise CombinationSearchError("Stability audit cancelled by user")

    t0 = time.perf_counter()
    report_progress("Loading source run configuration...", 5.0)

    run = get_run(con, config.source_run_id)
    if run is None:
        raise CombinationSearchError(f"Source combination run '{config.source_run_id}' not found")

    stability_run_id = compute_stability_run_id(config.source_run_id, config.scope)

    # Load frozen predicates from source run
    preds = get_predicates(con, config.source_run_id)
    if not preds:
        raise CombinationSearchError(f"No predicates found for run '{config.source_run_id}'")
    pred_id_to_idx = {p["predicate_id"]: p["position"] for p in preds}

    # Load target candidates based on scope
    view_name = "pareto" if config.scope == "pareto" else "confirmation"
    candidates_result = get_candidates(con, config.source_run_id, view=view_name, limit=5000)
    candidates = candidates_result["rows"]
    if not candidates:
        raise CombinationSearchError(f"No candidates found for run '{config.source_run_id}' under scope '{config.scope}'")

    report_progress(f"Loaded {len(candidates)} candidates for audit", 10.0)

    # Collect parent candidate IDs if parent comparison enabled
    parent_ids_needed = set()
    for c in candidates:
        pid = c.get("parent_candidate_id")
        if pid and pid != "BASELINE":
            parent_ids_needed.add(pid)

    parents_by_id = {}
    for pid in parent_ids_needed:
        p_row = get_candidate(con, config.source_run_id, pid)
        if p_row:
            parents_by_id[pid] = p_row

    # Load population
    report_progress("Loading research population...", 15.0)
    pop = load_population(
        con,
        run["target_r"],
        run["execution_model_version"],
        run["resolution"],
    )

    report_progress("Evaluating predicate matrix...", 25.0)
    drafts = [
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
    matrix = evaluate_predicate_matrix(con, pop, drafts)

    if cancel_check and cancel_check():
        raise CombinationSearchError("Stability audit cancelled by user")

    # Dates and chronological partitioning
    discovery_end_date = parse_date(run["discovery_end"])
    pop_years = pd.Series(pop.session_dates).dt.year.to_numpy()
    unique_years = sorted(np.unique(pop_years).tolist())

    # Map each candidate & parent to its conjunction tuple
    def get_conjunction(cand_row: dict[str, Any]) -> Conjunction:
        p_ids = [pid.strip() for pid in cand_row["predicate_ids"].split(",") if pid.strip()]
        return tuple(pred_id_to_idx[pid] for pid in p_ids)

    candidate_conjunctions = {c["candidate_id"]: get_conjunction(c) for c in candidates}
    parent_conjunctions = {pid: get_conjunction(p) for pid, p in parents_by_id.items()}

    # Data structures for results
    yearly_rows: list[dict[str, Any]] = []
    rolling_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    # -----------------------------------------------------------------------
    # 1. Calendar-Year Evaluation
    # -----------------------------------------------------------------------
    report_progress("Evaluating annual slices...", 35.0)

    # Precompute yearly evaluation sets and baselines
    yearly_evals = {}
    yearly_baselines = {}
    for y in unique_years:
        mask = (pop_years == y)
        y_eval = EvaluationSet(
            f"year_{y}",
            pop.setup_ids[mask],
            matrix[mask],
            pop.outcome_code[mask],
            pop.realized_r[mask],
        )
        yearly_evals[y] = y_eval
        yearly_baselines[y] = baseline_stats(y_eval)

    # For each candidate, evaluate every calendar year
    for c_idx, cand in enumerate(candidates):
        if cancel_check and (c_idx % 20 == 0) and cancel_check():
            raise CombinationSearchError("Stability audit cancelled by user")

        cid = cand["candidate_id"]
        c_conj = candidate_conjunctions[cid]
        pid = cand.get("parent_candidate_id")
        has_parent = bool(pid)
        p_conj = parent_conjunctions.get(pid) if (has_parent and pid != "BASELINE") else ()

        candidate_annual_metrics = []

        for y in unique_years:
            y_eval = yearly_evals[y]
            b_stat = yearly_baselines[y]

            # Candidate evaluation
            c_counts = count_conjunctions(y_eval, [c_conj])
            c_met = population_metrics(c_counts, len(y_eval))

            c_tot = int(c_met["total"][0])
            c_dec = int(c_met["decided"][0])
            c_wins = int(c_met["wins"][0])
            c_losses = int(c_met["losses"][0])
            c_wr = float(c_met["win_rate"][0]) if not np.isnan(c_met["win_rate"][0]) else None
            c_w_low = float(c_met["wilson_low"][0]) if not np.isnan(c_met["wilson_low"][0]) else None
            c_w_high = float(c_met["wilson_high"][0]) if not np.isnan(c_met["wilson_high"][0]) else None
            c_net = float(c_met["net_r"][0]) if not np.isnan(c_met["net_r"][0]) else None
            c_exp = float(c_met["expectancy_r"][0]) if not np.isnan(c_met["expectancy_r"][0]) else None
            cov_pct = float(c_tot / b_stat["total"] * 100.0) if b_stat["total"] > 0 else 0.0

            sample_flag = classify_sample_flag(c_dec)
            period_type = "DISCOVERY" if y <= discovery_end_date.year else "CONFIRMATION"

            b_exp = b_stat["expectancy_r"]
            b_wr = b_stat["win_rate"]
            delta_b_exp = (c_exp - b_exp) if (c_exp is not None and b_exp is not None) else None
            delta_b_wr = ((c_wr - b_wr) * 100.0) if (c_wr is not None and b_wr is not None) else None

            # Parent evaluation if applicable
            p_tot, p_dec, p_wr, p_exp = None, None, None, None
            retained_pct, delta_p_wr, delta_p_exp = None, None, None

            if has_parent:
                if pid == "BASELINE":
                    p_tot = int(b_stat["total"])
                    p_dec = int(b_stat["decided"])
                    p_wr = float(b_stat["win_rate"]) if b_stat["win_rate"] is not None else None
                    p_exp = float(b_stat["expectancy_r"]) if b_stat["expectancy_r"] is not None else None
                elif p_conj:
                    p_counts = count_conjunctions(y_eval, [p_conj])
                    p_met = population_metrics(p_counts, len(y_eval))
                    p_tot = int(p_met["total"][0])
                    p_dec = int(p_met["decided"][0])
                    p_wr = float(p_met["win_rate"][0]) if not np.isnan(p_met["win_rate"][0]) else None
                    p_exp = float(p_met["expectancy_r"][0]) if not np.isnan(p_met["expectancy_r"][0]) else None

                if p_tot is not None and p_tot > 0:
                    retained_pct = float(c_tot / p_tot * 100.0)
                if c_exp is not None and p_exp is not None:
                    delta_p_exp = float(c_exp - p_exp)
                if c_wr is not None and p_wr is not None:
                    delta_p_wr = float((c_wr - p_wr) * 100.0)

            y_row = {
                "stability_run_id": stability_run_id,
                "candidate_id": cid,
                "year": y,
                "period_type": period_type,
                "total": c_tot,
                "decided": c_dec,
                "wins": c_wins,
                "losses": c_losses,
                "win_rate": c_wr,
                "wilson_low": c_w_low,
                "wilson_high": c_w_high,
                "net_r": c_net,
                "expectancy_r": c_exp,
                "coverage_pct_of_year": cov_pct,
                "ambiguous": int(c_met["ambiguous"][0]),
                "no_exit": int(c_met["no_exit"][0]),
                "invalid_at_entry": int(c_met["invalid_at_entry"][0]),
                "no_data": int(c_met["no_data"][0]),
                "sample_flag": sample_flag,
                "baseline_total": int(b_stat["total"]),
                "baseline_decided": int(b_stat["decided"]),
                "baseline_win_rate": b_wr,
                "baseline_expectancy_r": b_exp,
                "delta_vs_year_baseline_expectancy": delta_b_exp,
                "delta_vs_year_baseline_wr_pp": delta_b_wr,
                "parent_candidate_id": pid,
                "parent_total": p_tot,
                "parent_decided": p_dec,
                "parent_win_rate": p_wr,
                "parent_expectancy_r": p_exp,
                "child_total": c_tot,
                "child_decided": c_dec,
                "child_win_rate": c_wr,
                "child_expectancy_r": c_exp,
                "retained_of_parent_pct": retained_pct,
                "delta_win_rate_pp": delta_p_wr,
                "delta_expectancy_r": delta_p_exp,
            }
            yearly_rows.append(y_row)
            candidate_annual_metrics.append(y_row)

        # -------------------------------------------------------------------
        # Candidate Summary Metrics (Annual + Confirmation)
        # -------------------------------------------------------------------
        decided_years = [r for r in candidate_annual_metrics if r["decided"] > 0]
        n_years_decided = len(decided_years)
        pos_years = sum(1 for r in decided_years if r["expectancy_r"] > 0)
        neg_years = sum(1 for r in decided_years if r["expectancy_r"] < 0)
        zero_years = sum(1 for r in decided_years if r["expectancy_r"] == 0)
        pos_yr_pct = (pos_years / n_years_decided * 100.0) if n_years_decided > 0 else 0.0

        exp_vals = [r["expectancy_r"] for r in decided_years]
        wr_vals = [r["win_rate"] for r in decided_years if r["win_rate"] is not None]
        dec_vals = [r["decided"] for r in decided_years]

        med_exp = float(np.median(exp_vals)) if exp_vals else None
        mean_exp = float(np.mean(exp_vals)) if exp_vals else None
        min_exp = float(np.min(exp_vals)) if exp_vals else None
        max_exp = float(np.max(exp_vals)) if exp_vals else None
        std_exp = float(np.std(exp_vals, ddof=1)) if len(exp_vals) > 1 else 0.0
        med_wr = float(np.median(wr_vals)) if wr_vals else None
        med_dec = float(np.median(dec_vals)) if dec_vals else 0.0

        worst_yr_row = min(decided_years, key=lambda r: r["expectancy_r"]) if decided_years else None
        best_yr_row = max(decided_years, key=lambda r: r["expectancy_r"]) if decided_years else None

        # Confirmation years only
        conf_years = [r for r in decided_years if r["period_type"] == "CONFIRMATION"]
        n_conf_years = len(conf_years)
        pos_conf = sum(1 for r in conf_years if r["expectancy_r"] > 0)
        neg_conf = sum(1 for r in conf_years if r["expectancy_r"] < 0)
        zero_conf = sum(1 for r in conf_years if r["expectancy_r"] == 0)
        pos_conf_pct = (pos_conf / n_conf_years * 100.0) if n_conf_years > 0 else 0.0
        conf_exp_vals = [r["expectancy_r"] for r in conf_years]
        med_conf_exp = float(np.median(conf_exp_vals)) if conf_exp_vals else None
        min_conf_exp = float(np.min(conf_exp_vals)) if conf_exp_vals else None
        max_conf_exp = float(np.max(conf_exp_vals)) if conf_exp_vals else None

        flags = classify_stability_flags(n_years_decided, pos_yr_pct, pos_conf_pct, med_dec)

        summary_rows.append({
            "stability_run_id": stability_run_id,
            "candidate_id": cid,
            "filter_description": cand["filter_description"],
            "years_with_decided_trades": n_years_decided,
            "positive_expectancy_years": pos_years,
            "negative_expectancy_years": neg_years,
            "zero_expectancy_years": zero_years,
            "positive_year_pct": pos_yr_pct,
            "median_yearly_expectancy": med_exp,
            "mean_yearly_expectancy": mean_exp,
            "min_yearly_expectancy": min_exp,
            "max_yearly_expectancy": max_exp,
            "std_yearly_expectancy": std_exp,
            "median_yearly_win_rate": med_wr,
            "worst_year": worst_yr_row["year"] if worst_yr_row else None,
            "worst_year_decided": worst_yr_row["decided"] if worst_yr_row else None,
            "worst_year_expectancy": worst_yr_row["expectancy_r"] if worst_yr_row else None,
            "best_year": best_yr_row["year"] if best_yr_row else None,
            "best_year_decided": best_yr_row["decided"] if best_yr_row else None,
            "best_year_expectancy": best_yr_row["expectancy_r"] if best_yr_row else None,
            "confirmation_years_available": n_conf_years,
            "confirmation_positive_years": pos_conf,
            "confirmation_negative_years": neg_conf,
            "confirmation_zero_years": zero_conf,
            "confirmation_positive_year_pct": pos_conf_pct,
            "confirmation_median_expectancy": med_conf_exp,
            "confirmation_min_expectancy": min_conf_exp,
            "confirmation_max_expectancy": max_conf_exp,
            "has_parent": has_parent,
            "parent_candidate_id": pid,
            "temporal_coverage_flag": flags["temporal_coverage_flag"],
            "annual_sign_flag": flags["annual_sign_flag"],
            "confirmation_sign_flag": flags["confirmation_sign_flag"],
            "sample_flag": flags["sample_flag"],
        })

    # -----------------------------------------------------------------------
    # 2. Rolling Windows and Era Splits
    # -----------------------------------------------------------------------
    report_progress("Evaluating rolling windows & eras...", 65.0)

    # Build windows list: (window_type, start_year, end_year, label)
    windows: list[tuple[str, int, int, str]] = []
    min_year, max_year = unique_years[0], unique_years[-1]

    if config.rolling_2y:
        for sy in range(min_year, max_year):
            ey = sy + 1
            windows.append(("2y", sy, ey, f"{sy}-{ey}"))

    if config.rolling_3y:
        for sy in range(min_year, max_year - 1):
            ey = sy + 2
            windows.append(("3y", sy, ey, f"{sy}-{ey}"))

    if config.eras:
        for sy, ey in config.eras:
            windows.append(("era", sy, ey, f"{sy}-{ey}"))

    # Precompute window evaluation sets & baselines
    window_evals = {}
    window_baselines = {}
    for w_type, sy, ey, label in windows:
        mask = (pop_years >= sy) & (pop_years <= ey)
        w_eval = EvaluationSet(
            f"window_{label}",
            pop.setup_ids[mask],
            matrix[mask],
            pop.outcome_code[mask],
            pop.realized_r[mask],
        )
        window_evals[(w_type, sy, ey)] = w_eval
        window_baselines[(w_type, sy, ey)] = baseline_stats(w_eval)

    # Evaluate rolling windows for all candidates
    for c_idx, cand in enumerate(candidates):
        if cancel_check and (c_idx % 20 == 0) and cancel_check():
            raise CombinationSearchError("Stability audit cancelled by user")

        cid = cand["candidate_id"]
        c_conj = candidate_conjunctions[cid]
        pid = cand.get("parent_candidate_id")
        has_parent = bool(pid)
        p_conj = parent_conjunctions.get(pid) if (has_parent and pid != "BASELINE") else ()

        for w_type, sy, ey, label in windows:
            w_eval = window_evals[(w_type, sy, ey)]
            b_stat = window_baselines[(w_type, sy, ey)]

            c_counts = count_conjunctions(w_eval, [c_conj])
            c_met = population_metrics(c_counts, len(w_eval))

            c_tot = int(c_met["total"][0])
            c_dec = int(c_met["decided"][0])
            c_wins = int(c_met["wins"][0])
            c_losses = int(c_met["losses"][0])
            c_wr = float(c_met["win_rate"][0]) if not np.isnan(c_met["win_rate"][0]) else None
            c_w_low = float(c_met["wilson_low"][0]) if not np.isnan(c_met["wilson_low"][0]) else None
            c_w_high = float(c_met["wilson_high"][0]) if not np.isnan(c_met["wilson_high"][0]) else None
            c_net = float(c_met["net_r"][0]) if not np.isnan(c_met["net_r"][0]) else None
            c_exp = float(c_met["expectancy_r"][0]) if not np.isnan(c_met["expectancy_r"][0]) else None
            cov_pct = float(c_tot / b_stat["total"] * 100.0) if b_stat["total"] > 0 else 0.0

            sample_flag = classify_sample_flag(c_dec)

            b_exp = b_stat["expectancy_r"]
            b_wr = b_stat["win_rate"]
            delta_b_exp = (c_exp - b_exp) if (c_exp is not None and b_exp is not None) else None
            delta_b_wr = ((c_wr - b_wr) * 100.0) if (c_wr is not None and b_wr is not None) else None

            p_tot, p_dec, p_wr, p_exp = None, None, None, None
            retained_pct, delta_p_wr, delta_p_exp = None, None, None

            if has_parent:
                if pid == "BASELINE":
                    p_tot = int(b_stat["total"])
                    p_dec = int(b_stat["decided"])
                    p_wr = float(b_stat["win_rate"]) if b_stat["win_rate"] is not None else None
                    p_exp = float(b_stat["expectancy_r"]) if b_stat["expectancy_r"] is not None else None
                elif p_conj:
                    p_counts = count_conjunctions(w_eval, [p_conj])
                    p_met = population_metrics(p_counts, len(w_eval))
                    p_tot = int(p_met["total"][0])
                    p_dec = int(p_met["decided"][0])
                    p_wr = float(p_met["win_rate"][0]) if not np.isnan(p_met["win_rate"][0]) else None
                    p_exp = float(p_met["expectancy_r"][0]) if not np.isnan(p_met["expectancy_r"][0]) else None

                if p_tot is not None and p_tot > 0:
                    retained_pct = float(c_tot / p_tot * 100.0)
                if c_exp is not None and p_exp is not None:
                    delta_p_exp = float(c_exp - p_exp)
                if c_wr is not None and p_wr is not None:
                    delta_p_wr = float((c_wr - p_wr) * 100.0)

            rolling_rows.append({
                "stability_run_id": stability_run_id,
                "candidate_id": cid,
                "window_type": w_type,
                "start_year": sy,
                "end_year": ey,
                "label": label,
                "total": c_tot,
                "decided": c_dec,
                "wins": c_wins,
                "losses": c_losses,
                "win_rate": c_wr,
                "wilson_low": c_w_low,
                "wilson_high": c_w_high,
                "net_r": c_net,
                "expectancy_r": c_exp,
                "coverage_pct_of_window": cov_pct,
                "sample_flag": sample_flag,
                "baseline_total": int(b_stat["total"]),
                "baseline_decided": int(b_stat["decided"]),
                "baseline_win_rate": b_wr,
                "baseline_expectancy_r": b_exp,
                "delta_vs_window_baseline_expectancy": delta_b_exp,
                "delta_vs_window_baseline_wr_pp": delta_b_wr,
                "parent_candidate_id": pid,
                "parent_total": p_tot,
                "parent_decided": p_dec,
                "parent_win_rate": p_wr,
                "parent_expectancy_r": p_exp,
                "child_total": c_tot,
                "child_decided": c_dec,
                "child_win_rate": c_wr,
                "child_expectancy_r": c_exp,
                "retained_of_parent_pct": retained_pct,
                "delta_win_rate_pp": delta_p_wr,
                "delta_expectancy_r": delta_p_exp,
            })

    # -----------------------------------------------------------------------
    # 3. Persistence
    # -----------------------------------------------------------------------
    runtime_sec = time.perf_counter() - t0
    report_progress("Persisting stability audit results...", 90.0)

    yearly_df = pd.DataFrame(yearly_rows)
    rolling_df = pd.DataFrame(rolling_rows)
    summary_df = pd.DataFrame(summary_rows)

    overall_summary = {
        "candidate_count": len(candidates),
        "unique_years": unique_years,
        "total_annual_rows": len(yearly_rows),
        "total_rolling_rows": len(rolling_rows),
        "runtime_seconds": runtime_sec,
    }

    run_record = {
        "stability_run_id": stability_run_id,
        "source_run_id": config.source_run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "stability_version": STABILITY_VERSION,
        "scope": config.scope,
        "target_r": float(run["target_r"]),
        "execution_model_version": str(run["execution_model_version"]),
        "resolution": str(run["resolution"]),
        "discovery_end": run["discovery_end"],
        "candidate_count": len(candidates),
        "runtime_seconds": runtime_sec,
        "config_json": json.dumps(config.to_dict()),
        "timings_json": json.dumps({"runtime_seconds": runtime_sec}),
        "summary_json": json.dumps(overall_summary),
    }

    if persist:
        _save_stability_run(con, run_record, yearly_df, rolling_df, summary_df, replace=True)

    report_progress("Complete", 100.0)

    return {
        "stability_run_id": stability_run_id,
        "source_run_id": config.source_run_id,
        "candidate_count": len(candidates),
        "runtime_seconds": runtime_sec,
        "summary": overall_summary,
        "candidates": summary_rows,
    }


def _insert_frame(
    con: duckdb.DuckDBPyConnection,
    table: str,
    columns: Sequence[tuple[str, str]],
    frame: pd.DataFrame,
) -> None:
    select = []
    for name, sql_type in columns:
        if sql_type.startswith(("DOUBLE", "INTEGER")):
            target = "DOUBLE" if sql_type.startswith("DOUBLE") else "INTEGER"
            select.append(f"CASE WHEN isnan(CAST({name} AS DOUBLE)) THEN NULL ELSE CAST({name} AS {target}) END")
        elif sql_type.startswith("DATE"):
            select.append(f"CAST({name} AS DATE)")
        elif sql_type.startswith("BOOLEAN"):
            select.append(f"CAST({name} AS BOOLEAN)")
        else:
            select.append(name)
    names = [name for name, _ in columns]
    con.register("_stability_incoming", frame[names])
    try:
        con.execute(f"INSERT INTO {table} ({', '.join(names)}) SELECT {', '.join(select)} FROM _stability_incoming")
    finally:
        con.unregister("_stability_incoming")


def _save_stability_run(
    con: duckdb.DuckDBPyConnection,
    run: dict[str, Any],
    yearly: pd.DataFrame,
    rolling: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    replace: bool = True,
) -> None:
    init_stability_tables(con)
    run_id = run["stability_run_id"]
    run_frame = pd.DataFrame([{name: run.get(name) for name, _ in STABILITY_RUN_COLUMNS}])

    con.execute("BEGIN TRANSACTION")
    try:
        if replace:
            for tbl in (STABILITY_SUMMARY_TABLE, STABILITY_ROLLING_TABLE, STABILITY_YEARLY_TABLE, STABILITY_RUNS_TABLE):
                con.execute(f"DELETE FROM {tbl} WHERE stability_run_id = ?", [run_id])
        _insert_frame(con, STABILITY_RUNS_TABLE, STABILITY_RUN_COLUMNS, run_frame)
        _insert_frame(con, STABILITY_YEARLY_TABLE, STABILITY_YEARLY_COLUMNS, yearly)
        _insert_frame(con, STABILITY_ROLLING_TABLE, STABILITY_ROLLING_COLUMNS, rolling)
        _insert_frame(con, STABILITY_SUMMARY_TABLE, STABILITY_SUMMARY_COLUMNS, summary)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def get_stability_run(con: duckdb.DuckDBPyConnection, stability_run_id: str) -> dict[str, Any] | None:
    init_stability_tables(con)
    cursor = con.execute(f"SELECT * FROM {STABILITY_RUNS_TABLE} WHERE stability_run_id = ?", [stability_run_id])
    names = [d[0] for d in cursor.description]
    row = cursor.fetchone()
    if not row:
        return None
    record = dict(zip(names, row))
    for k in ("config_json", "timings_json", "summary_json"):
        val = record.pop(k, None)
        record[k.removesuffix("_json")] = json.loads(val) if val else None
    return record


def list_stability_runs(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    init_stability_tables(con)
    cursor = con.execute(
        f"SELECT stability_run_id, source_run_id, created_at, scope, target_r, candidate_count, runtime_seconds "
        f"FROM {STABILITY_RUNS_TABLE} ORDER BY created_at DESC"
    )
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, r)) for r in cursor.fetchall()]


def get_candidate_stability_details(
    con: duckdb.DuckDBPyConnection,
    stability_run_id: str,
    candidate_id: str,
) -> dict[str, Any] | None:
    """Retrieve full stability breakdown for one candidate."""
    init_stability_tables(con)
    cur = con.execute(
        f"SELECT * FROM {STABILITY_SUMMARY_TABLE} WHERE stability_run_id = ? AND candidate_id = ?",
        [stability_run_id, candidate_id],
    )
    summary_names = [d[0] for d in cur.description]
    s_row = cur.fetchone()
    if not s_row:
        return None
    summary = dict(zip(summary_names, s_row))

    cur = con.execute(
        f"SELECT * FROM {STABILITY_YEARLY_TABLE} WHERE stability_run_id = ? AND candidate_id = ? ORDER BY year ASC",
        [stability_run_id, candidate_id],
    )
    y_names = [d[0] for d in cur.description]
    yearly = [dict(zip(y_names, r)) for r in cur.fetchall()]

    cur = con.execute(
        f"SELECT * FROM {STABILITY_ROLLING_TABLE} WHERE stability_run_id = ? AND candidate_id = ? "
        f"ORDER BY window_type, start_year ASC",
        [stability_run_id, candidate_id],
    )
    r_names = [d[0] for d in cur.description]
    rolling = [dict(zip(r_names, r)) for r in cur.fetchall()]

    return {
        "summary": summary,
        "yearly": yearly,
        "rolling": rolling,
    }


# ---------------------------------------------------------------------------
# Background Execution Manager for Stability Audits
# ---------------------------------------------------------------------------

import threading
import logging

logger = logging.getLogger("combination_stability")

STATUS_IDLE = "IDLE"
STATUS_PREPARING = "PREPARING"
STATUS_ANNUAL = "ANNUAL"
STATUS_ROLLING = "ROLLING"
STATUS_SUMMARIZING = "SUMMARIZING"
STATUS_PERSISTING = "PERSISTING"
STATUS_COMPLETE = "COMPLETE"
STATUS_FAILED = "FAILED"
STATUS_CANCELLED = "CANCELLED"


@dataclass
class StabilityRunState:
    status: str = STATUS_IDLE
    message: str = "Ready"
    stability_run_id: str | None = None
    source_run_id: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    runtime_seconds: float = 0.0
    progress_pct: float = 0.0
    error: str | None = None
    result: dict[str, Any] | None = None
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.result:
            summary_result = {k: v for k, v in self.result.items() if k not in ("candidates",)}
            d["result"] = summary_result
        return d


class StabilityRunManager:
    """Thread-safe background execution manager for stability audits."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = StabilityRunState()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status in (
                STATUS_PREPARING,
                STATUS_ANNUAL,
                STATUS_ROLLING,
                STATUS_SUMMARIZING,
                STATUS_PERSISTING,
            )

    def cancel_run(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running():
                return {"success": False, "message": "No stability audit is currently running"}
            self._cancel_flag.set()
            self._state.message = "Cancellation requested..."
            return {"success": True, "message": "Cancellation requested"}

    def start_run(
        self,
        config: StabilityConfig,
        db_path: Path | str,
        force: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self.is_running():
                raise CombinationSearchError(
                    f"A stability audit is already active (stability_run_id: {self._state.stability_run_id}, status: {self._state.status})"
                )

            self._cancel_flag.clear()
            now_iso = datetime.now(timezone.utc).isoformat()
            self._state = StabilityRunState(
                status=STATUS_PREPARING,
                message="Preparing stability audit...",
                source_run_id=config.source_run_id,
                started_at=now_iso,
                config=config.to_dict(),
            )

            self._thread = threading.Thread(
                target=self._worker,
                args=(config, Path(db_path)),
                name="StabilityAuditWorker",
                daemon=True,
            )
            self._thread.start()
            return self._state.to_dict()

    def _update_state(self, status: str, message: str, progress_pct: float | None = None, **kwargs: Any) -> None:
        with self._lock:
            self._state.status = status
            self._state.message = message
            if progress_pct is not None:
                self._state.progress_pct = progress_pct
            for k, v in kwargs.items():
                setattr(self._state, k, v)

    def _worker(self, config: StabilityConfig, db_path: Path) -> None:
        t0 = time.perf_counter()
        con = None
        try:
            from src.research_db import init_research_db
            con = init_research_db(db_path)

            def cancel_check() -> bool:
                return self._cancel_flag.is_set()

            def progress_callback(msg: str, pct: float) -> None:
                stage = STATUS_PREPARING
                if "annual" in msg.lower():
                    stage = STATUS_ANNUAL
                elif "rolling" in msg.lower():
                    stage = STATUS_ROLLING
                elif "persisting" in msg.lower():
                    stage = STATUS_PERSISTING
                self._update_state(stage, msg, progress_pct=pct)

            result = run_stability_audit(
                con,
                config,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
                persist=True,
            )

            runtime = time.perf_counter() - t0
            now_iso = datetime.now(timezone.utc).isoformat()
            self._update_state(
                STATUS_COMPLETE,
                f"Stability audit complete in {runtime:.1f}s ({result['candidate_count']} candidates)",
                progress_pct=100.0,
                stability_run_id=result["stability_run_id"],
                completed_at=now_iso,
                runtime_seconds=runtime,
                result=result,
            )
        except Exception as e:
            runtime = time.perf_counter() - t0
            now_iso = datetime.now(timezone.utc).isoformat()
            if self._cancel_flag.is_set():
                self._update_state(
                    STATUS_CANCELLED,
                    "Stability audit cancelled by user",
                    completed_at=now_iso,
                    runtime_seconds=runtime,
                )
            else:
                logger.exception("Stability audit background worker failed")
                self._update_state(
                    STATUS_FAILED,
                    f"Audit failed: {e}",
                    completed_at=now_iso,
                    runtime_seconds=runtime,
                    error=str(e),
                )
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass


stability_run_manager = StabilityRunManager()

