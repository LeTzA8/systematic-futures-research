"""Mode B: Walk-Forward Research Stability for Combination Research.

Repeatedly recreates the discovery search process using only historical data
available before each test year:
1. Folds: Train <= Y-1, Test Y (for Y in [start_test_year, ..., end_test_year]).
2. In each fold:
   - Numeric thresholds derived strictly from training data.
   - Predicates generated and finalized strictly on training data.
   - Combinations evaluated and shortlisted (Pareto / Top-K) strictly on training data.
   - Frozen candidate rules evaluated on the out-of-sample test year Y.
3. Recurrence analysis across folds:
   - Exact rule recurrence vs structural concept recurrence.
   - Numeric threshold stability across folds (median, min, max, IQR).
4. Aggregate chained out-of-sample performance:
   - Concatenating strictly test-period trades.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Sequence

import duckdb
import numpy as np
import pandas as pd

from src.research.combination_config import NUMERIC_FIELDS
from src.research.combination_matrix import (
    CombinationSearchError,
    EvaluationSet,
    PredicateDraft,
    ResearchPopulation,
    evaluate_predicate_matrix,
    finalize_predicates,
    generate_predicate_drafts,
    load_population,
)
from src.research.combination_search import (
    SearchConfig,
    candidate_identity,
    count_conjunctions,
    population_metrics,
    search_discovery,
    baseline_stats,
)
from src.replay.statistics import wilson_interval_arrays

logger = logging.getLogger("combination_walkforward")

WF_VERSION = "v1"
WF_RUNS_TABLE = "combination_walkforward_runs"
WF_RESULTS_TABLE = "combination_walkforward_results"

WF_RUNS_COLUMNS: tuple[tuple[str, str], ...] = (
    ("wf_run_id", "VARCHAR PRIMARY KEY"),
    ("created_at", "TIMESTAMPTZ NOT NULL"),
    ("wf_version", "VARCHAR NOT NULL"),
    ("target_r", "DOUBLE NOT NULL"),
    ("execution_model_version", "VARCHAR NOT NULL"),
    ("resolution", "VARCHAR NOT NULL"),
    ("start_test_year", "INTEGER NOT NULL"),
    ("end_test_year", "INTEGER NOT NULL"),
    ("min_training_years", "INTEGER NOT NULL"),
    ("total_folds", "INTEGER NOT NULL"),
    ("runtime_seconds", "DOUBLE NOT NULL"),
    ("config_json", "VARCHAR"),
    ("timings_json", "VARCHAR"),
    ("aggregate_oos_json", "VARCHAR"),
    ("recurrence_json", "VARCHAR"),
    ("threshold_stability_json", "VARCHAR"),
)

WF_RESULTS_COLUMNS: tuple[tuple[str, str], ...] = (
    ("wf_run_id", "VARCHAR NOT NULL"),
    ("fold_idx", "INTEGER NOT NULL"),
    ("train_end_year", "INTEGER NOT NULL"),
    ("test_year", "INTEGER NOT NULL"),
    ("candidate_id", "VARCHAR NOT NULL"),
    ("filter_description", "VARCHAR NOT NULL"),
    ("structural_signature", "VARCHAR NOT NULL"),
    ("train_total", "INTEGER NOT NULL"),
    ("train_decided", "INTEGER NOT NULL"),
    ("train_wins", "INTEGER NOT NULL"),
    ("train_losses", "INTEGER NOT NULL"),
    ("train_win_rate", "DOUBLE"),
    ("train_wilson_low", "DOUBLE"),
    ("train_expectancy_r", "DOUBLE"),
    ("is_pareto", "BOOLEAN NOT NULL"),
    ("selection_reasons", "VARCHAR"),
    ("test_total", "INTEGER NOT NULL"),
    ("test_decided", "INTEGER NOT NULL"),
    ("test_wins", "INTEGER NOT NULL"),
    ("test_losses", "INTEGER NOT NULL"),
    ("test_win_rate", "DOUBLE"),
    ("test_wilson_low", "DOUBLE"),
    ("test_wilson_high", "DOUBLE"),
    ("test_net_r", "DOUBLE"),
    ("test_expectancy_r", "DOUBLE"),
)


def _ddl(table: str, columns: Sequence[tuple[str, str]], extra: str = "") -> str:
    body = ",\n    ".join(f"{name} {sql_type}" for name, sql_type in columns)
    return f"CREATE TABLE IF NOT EXISTS {table} (\n    {body}{extra}\n)"


def init_walkforward_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(_ddl(WF_RUNS_TABLE, WF_RUNS_COLUMNS))
    con.execute(
        _ddl(
            WF_RESULTS_TABLE,
            WF_RESULTS_COLUMNS,
            ",\n    PRIMARY KEY (wf_run_id, fold_idx, candidate_id)",
        )
    )


def extract_structural_signature(filter_description: str) -> str:
    """Normalize filter description to structural concept signature by stripping numeric values.

    Example:
    'Side = buy AND Instrument = ES AND 1h: Aligned Distance ≥ 12 ticks'
    ->
    'Side = buy & Instrument = ES & 1h: Aligned Distance ≥ ?'
    """
    parts = [p.strip() for p in filter_description.split(" AND ")]
    sig_parts = []
    for p in sorted(parts):
        # Replace numeric thresholds like '≥ 12 ticks' or '≤ 5332 min' with '≥ ?' or '≤ ?'
        p_norm = re.sub(r"([≤≥<>=])\s*[-+]?\d*\.?\d+(?:\s*(?:ticks|min))?", r"\1 ?", p)
        sig_parts.append(p_norm)
    return " & ".join(sig_parts)


@dataclass(frozen=True)
class WalkForwardConfig:
    target_r: float = 2.0
    execution_model_version: str = "v1"
    resolution: str = "1m"
    # Illustrative defaults; the caller chooses the test years that fit their own data.
    start_test_year: int = 2020
    end_test_year: int = 2022
    min_training_years: int = 5
    max_depth: int = 3
    min_total: int = 250
    min_decided: int = 250
    min_retained_pct: float = 2.0
    top_k: int = 25
    backend: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_r": self.target_r,
            "execution_model_version": self.execution_model_version,
            "resolution": self.resolution,
            "start_test_year": self.start_test_year,
            "end_test_year": self.end_test_year,
            "min_training_years": self.min_training_years,
            "max_depth": self.max_depth,
            "min_total": self.min_total,
            "min_decided": self.min_decided,
            "min_retained_pct": self.min_retained_pct,
            "top_k": self.top_k,
            "backend": self.backend,
        }


def compute_wf_run_id(cfg: WalkForwardConfig) -> str:
    payload = json.dumps(cfg.to_dict(), sort_keys=True)
    return "WF-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def run_walkforward_research(
    con: duckdb.DuckDBPyConnection,
    config: WalkForwardConfig,
    *,
    progress_callback: Callable[[str, float], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    persist: bool = True,
) -> dict[str, Any]:
    """Execute Mode B Walk-Forward Research across specified folds."""
    init_walkforward_tables(con)

    def report_progress(msg: str, pct: float) -> None:
        if progress_callback:
            progress_callback(msg, pct)

    if cancel_check and cancel_check():
        raise CombinationSearchError("Walk-forward research cancelled by user")

    t0 = time.perf_counter()
    report_progress("Loading research population for walk-forward research...", 2.0)

    wf_run_id = compute_wf_run_id(config)

    pop = load_population(
        con,
        config.target_r,
        config.execution_model_version,
        config.resolution,
    )

    pop_years = pd.Series(pop.session_dates).dt.year.to_numpy()
    available_years = sorted(np.unique(pop_years).tolist())

    earliest_year = available_years[0]
    earliest_allowed_test_year = earliest_year + config.min_training_years
    start_year = max(config.start_test_year, earliest_allowed_test_year)
    end_year = min(config.end_test_year, available_years[-1])

    test_years = [y for y in available_years if start_year <= y <= end_year]
    total_folds = len(test_years)
    if total_folds == 0:
        raise CombinationSearchError(f"No valid walk-forward test folds between {start_year} and {end_year}")

    report_progress(f"Configured {total_folds} walk-forward folds ({test_years[0]}..{test_years[-1]})", 5.0)

    fold_results_rows: list[dict[str, Any]] = []
    recurrence_tracker: dict[str, dict[str, Any]] = {}
    threshold_tracker: dict[str, list[float]] = {}

    search_cfg = SearchConfig(
        target_r=config.target_r,
        execution_model_version=config.execution_model_version,
        resolution=config.resolution,
        max_depth=config.max_depth,
        min_total=config.min_total,
        min_decided=config.min_decided,
        min_retained_pct=config.min_retained_pct,
        top_k=config.top_k,
        backend=config.backend,
    )

    for fold_idx, test_y in enumerate(test_years):
        if cancel_check and cancel_check():
            raise CombinationSearchError("Walk-forward research cancelled by user")

        pct_start = 5.0 + (fold_idx / total_folds) * 85.0
        pct_end = 5.0 + ((fold_idx + 1) / total_folds) * 85.0
        train_end_y = test_y - 1

        report_progress(
            f"Fold {fold_idx + 1}/{total_folds}: Training <= {train_end_y}, Testing {test_y}...",
            pct_start,
        )

        train_mask = pop_years <= train_end_y
        test_mask = pop_years == test_y

        # Derive numeric feature drafts strictly from training rows
        train_numeric = {name: values[train_mask] for name, values in pop.numeric.items()}
        drafts = generate_predicate_drafts(train_numeric)

        # Build predicate matrix
        raw_matrix = evaluate_predicate_matrix(con, pop, drafts)
        predicates, matrix, dropped = finalize_predicates(drafts, raw_matrix, train_mask)

        # Execute training search
        train_eval = EvaluationSet(
            f"train_{train_end_y}",
            pop.setup_ids[train_mask],
            matrix[train_mask],
            pop.outcome_code[train_mask],
            pop.realized_r[train_mask],
        )

        def search_prog(msg: str) -> None:
            pass
        if cancel_check:
            search_prog.cancel_check = cancel_check  # type: ignore[attr-defined]

        discovery = search_discovery(
            train_eval,
            [p.group for p in predicates],
            search_cfg,
            progress=search_prog if cancel_check else None,
        )

        selected_indices = discovery.selected
        if len(selected_indices) == 0:
            continue

        selected_conjunctions = [discovery.conjunctions[i] for i in selected_indices]

        # Evaluate selected rules on out-of-sample test year
        test_eval = EvaluationSet(
            f"test_{test_y}",
            pop.setup_ids[test_mask],
            matrix[test_mask],
            pop.outcome_code[test_mask],
            pop.realized_r[test_mask],
        )
        test_counts = count_conjunctions(test_eval, selected_conjunctions)
        test_metrics = population_metrics(test_counts, len(test_eval))

        # Record results for this fold
        for i, conj in enumerate(selected_conjunctions):
            disc_idx = selected_indices[i]
            preds = [predicates[j] for j in conj]
            cid, _ = candidate_identity(preds)
            desc = " AND ".join(p.label for p in preds)
            struct_sig = extract_structural_signature(desc)

            # Track threshold stability for continuous dimensions
            for p in preds:
                if p.source == "quantile" and isinstance(p.value, (int, float)):
                    threshold_tracker.setdefault(f"{p.field} {p.operator}", []).append(float(p.value))

            t_tot = int(test_metrics["total"][i])
            t_dec = int(test_metrics["decided"][i])
            t_wins = int(test_metrics["wins"][i])
            t_losses = int(test_metrics["losses"][i])
            t_wr = float(test_metrics["win_rate"][i]) if not np.isnan(test_metrics["win_rate"][i]) else None
            t_w_low = float(test_metrics["wilson_low"][i]) if not np.isnan(test_metrics["wilson_low"][i]) else None
            t_w_high = float(test_metrics["wilson_high"][i]) if not np.isnan(test_metrics["wilson_high"][i]) else None
            t_net = float(test_metrics["net_r"][i]) if not np.isnan(test_metrics["net_r"][i]) else None
            t_exp = float(test_metrics["expectancy_r"][i]) if not np.isnan(test_metrics["expectancy_r"][i]) else None

            row_data = {
                "wf_run_id": wf_run_id,
                "fold_idx": fold_idx + 1,
                "train_end_year": train_end_y,
                "test_year": test_y,
                "candidate_id": cid,
                "filter_description": desc,
                "structural_signature": struct_sig,
                "train_total": int(discovery.metrics["total"][disc_idx]),
                "train_decided": int(discovery.metrics["decided"][disc_idx]),
                "train_wins": int(discovery.metrics["wins"][disc_idx]),
                "train_losses": int(discovery.metrics["losses"][disc_idx]),
                "train_win_rate": float(discovery.metrics["win_rate"][disc_idx]),
                "train_wilson_low": float(discovery.metrics["wilson_low"][disc_idx]),
                "train_expectancy_r": float(discovery.metrics["expectancy_r"][disc_idx]),
                "is_pareto": bool(discovery.is_pareto[disc_idx]),
                "selection_reasons": str(discovery.selection[disc_idx]),
                "test_total": t_tot,
                "test_decided": t_dec,
                "test_wins": t_wins,
                "test_losses": t_losses,
                "test_win_rate": t_wr,
                "test_wilson_low": t_w_low,
                "test_wilson_high": t_w_high,
                "test_net_r": t_net,
                "test_expectancy_r": t_exp,
            }
            fold_results_rows.append(row_data)

            # Track recurrence across folds
            if struct_sig not in recurrence_tracker:
                recurrence_tracker[struct_sig] = {
                    "structural_signature": struct_sig,
                    "example_description": desc,
                    "folds_selected": 0,
                    "folds_positive_oos": 0,
                    "folds_negative_oos": 0,
                    "fold_test_years": [],
                    "fold_oos_expectancies": [],
                    "fold_oos_decided": [],
                    "total_oos_decided": 0,
                    "total_oos_wins": 0,
                    "total_oos_losses": 0,
                    "total_oos_net_r": 0.0,
                }
            rec = recurrence_tracker[struct_sig]
            rec["folds_selected"] += 1
            rec["fold_test_years"].append(test_y)
            rec["fold_oos_expectancies"].append(t_exp)
            rec["fold_oos_decided"].append(t_dec)
            if t_exp is not None:
                if t_exp > 0:
                    rec["folds_positive_oos"] += 1
                elif t_exp < 0:
                    rec["folds_negative_oos"] += 1
            rec["total_oos_decided"] += t_dec
            rec["total_oos_wins"] += t_wins
            rec["total_oos_losses"] += t_losses
            if t_net is not None:
                rec["total_oos_net_r"] += t_net

    report_progress("Aggregating out-of-sample walk-forward results...", 92.0)

    # Calculate candidate-specific aggregate OOS metrics
    for struct_sig, rec in recurrence_tracker.items():
        dec = rec["total_oos_decided"]
        rec["aggregate_oos_expectancy"] = (rec["total_oos_net_r"] / dec) if dec > 0 else None
        rec["aggregate_oos_win_rate"] = (rec["total_oos_wins"] / dec) if dec > 0 else None
        w_low, w_high = wilson_interval_arrays(np.array([rec["total_oos_wins"]]), np.array([rec["total_oos_losses"]]))
        rec["aggregate_oos_wilson_low"] = float(w_low[0]) if dec > 0 else None
        rec["aggregate_oos_wilson_high"] = float(w_high[0]) if dec > 0 else None

    # Calculate threshold stability statistics
    threshold_summary = {}
    for dim_op, vals in threshold_tracker.items():
        if len(vals) >= 2:
            threshold_summary[dim_op] = {
                "dimension": dim_op,
                "folds_count": len(vals),
                "median": float(np.median(vals)),
                "min": float(np.min(vals)),
                "max": float(np.max(vals)),
                "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
                "values": vals,
            }

    # Chained aggregate walk-forward summary (all OOS trades across folds)
    tot_oos_decided = sum(r["test_decided"] for r in fold_results_rows)
    tot_oos_wins = sum(r["test_wins"] for r in fold_results_rows)
    tot_oos_losses = sum(r["test_losses"] for r in fold_results_rows)
    tot_oos_net = sum(r["test_net_r"] for r in fold_results_rows if r["test_net_r"] is not None)
    oos_wr = (tot_oos_wins / tot_oos_decided) if tot_oos_decided > 0 else None
    oos_exp = (tot_oos_net / tot_oos_decided) if tot_oos_decided > 0 else None
    agg_w_low, agg_w_high = wilson_interval_arrays(np.array([tot_oos_wins]), np.array([tot_oos_losses]))

    aggregate_oos = {
        "total_folds": total_folds,
        "test_years": test_years,
        "total_candidates_selected": len(fold_results_rows),
        "total_oos_decided": tot_oos_decided,
        "total_oos_wins": tot_oos_wins,
        "total_oos_losses": tot_oos_losses,
        "oos_win_rate": oos_wr,
        "oos_wilson_low": float(agg_w_low[0]) if tot_oos_decided > 0 else None,
        "oos_wilson_high": float(agg_w_high[0]) if tot_oos_decided > 0 else None,
        "oos_net_r": tot_oos_net,
        "oos_expectancy_r": oos_exp,
    }

    # Persistence
    runtime_sec = time.perf_counter() - t0
    report_progress("Persisting walk-forward research results...", 96.0)

    results_df = pd.DataFrame(fold_results_rows)
    run_record = {
        "wf_run_id": wf_run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "wf_version": WF_VERSION,
        "target_r": float(config.target_r),
        "execution_model_version": str(config.execution_model_version),
        "resolution": str(config.resolution),
        "start_test_year": start_year,
        "end_test_year": end_year,
        "min_training_years": config.min_training_years,
        "total_folds": total_folds,
        "runtime_seconds": runtime_sec,
        "config_json": json.dumps(config.to_dict()),
        "timings_json": json.dumps({"runtime_seconds": runtime_sec}),
        "aggregate_oos_json": json.dumps(aggregate_oos),
        "recurrence_json": json.dumps(list(recurrence_tracker.values())),
        "threshold_stability_json": json.dumps(threshold_summary),
    }

    if persist:
        _save_walkforward_run(con, run_record, results_df, replace=True)

    report_progress("Complete", 100.0)

    return {
        "wf_run_id": wf_run_id,
        "total_folds": total_folds,
        "runtime_seconds": runtime_sec,
        "aggregate_oos": aggregate_oos,
        "recurrence": list(recurrence_tracker.values()),
        "threshold_stability": threshold_summary,
        "fold_results": fold_results_rows,
    }


def _save_walkforward_run(
    con: duckdb.DuckDBPyConnection,
    run: dict[str, Any],
    results: pd.DataFrame,
    *,
    replace: bool = True,
) -> None:
    init_walkforward_tables(con)
    run_id = run["wf_run_id"]
    run_frame = pd.DataFrame([{name: run.get(name) for name, _ in WF_RUNS_COLUMNS}])

    from src.research.combination_stability import _insert_frame

    con.execute("BEGIN TRANSACTION")
    try:
        if replace:
            con.execute(f"DELETE FROM {WF_RESULTS_TABLE} WHERE wf_run_id = ?", [run_id])
            con.execute(f"DELETE FROM {WF_RUNS_TABLE} WHERE wf_run_id = ?", [run_id])
        _insert_frame(con, WF_RUNS_TABLE, WF_RUNS_COLUMNS, run_frame)
        _insert_frame(con, WF_RESULTS_TABLE, WF_RESULTS_COLUMNS, results)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def get_walkforward_run(con: duckdb.DuckDBPyConnection, wf_run_id: str) -> dict[str, Any] | None:
    init_walkforward_tables(con)
    cursor = con.execute(f"SELECT * FROM {WF_RUNS_TABLE} WHERE wf_run_id = ?", [wf_run_id])
    names = [d[0] for d in cursor.description]
    row = cursor.fetchone()
    if not row:
        return None
    record = dict(zip(names, row))
    for k in ("config_json", "timings_json", "aggregate_oos_json", "recurrence_json", "threshold_stability_json"):
        val = record.pop(k, None)
        record[k.removesuffix("_json")] = json.loads(val) if val else None
    return record


def list_walkforward_runs(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    init_walkforward_tables(con)
    cursor = con.execute(
        f"SELECT wf_run_id, created_at, start_test_year, end_test_year, total_folds, runtime_seconds "
        f"FROM {WF_RUNS_TABLE} ORDER BY created_at DESC"
    )
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, r)) for r in cursor.fetchall()]


# ---------------------------------------------------------------------------
# Background Execution Manager for Walk-Forward Research
# ---------------------------------------------------------------------------

@dataclass
class WalkForwardRunState:
    status: str = "IDLE"
    message: str = "Ready"
    wf_run_id: str | None = None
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
            summary_result = {k: v for k, v in self.result.items() if k not in ("fold_results",)}
            d["result"] = summary_result
        return d


class WalkForwardRunManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = WalkForwardRunState()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status in ("PREPARING", "RUNNING") or "FOLD" in self._state.status

    def cancel_run(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running():
                return {"success": False, "message": "No walk-forward research is currently running"}
            self._cancel_flag.set()
            self._state.message = "Cancellation requested..."
            return {"success": True, "message": "Cancellation requested"}

    def start_run(
        self,
        config: WalkForwardConfig,
        db_path: Path | str,
    ) -> dict[str, Any]:
        with self._lock:
            if self.is_running():
                raise CombinationSearchError(
                    f"A walk-forward run is already active (status: {self._state.status})"
                )

            self._cancel_flag.clear()
            now_iso = datetime.now(timezone.utc).isoformat()
            self._state = WalkForwardRunState(
                status="PREPARING",
                message="Preparing walk-forward environment...",
                started_at=now_iso,
                config=config.to_dict(),
            )

            self._thread = threading.Thread(
                target=self._worker,
                args=(config, Path(db_path)),
                name="WalkForwardWorker",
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

    def _worker(self, config: WalkForwardConfig, db_path: Path) -> None:
        t0 = time.perf_counter()
        con = None
        try:
            from src.research_db import init_research_db
            con = init_research_db(db_path)

            def cancel_check() -> bool:
                return self._cancel_flag.is_set()

            def progress_callback(msg: str, pct: float) -> None:
                status_label = "RUNNING"
                if "fold" in msg.lower():
                    status_label = msg.split(":")[0].upper()
                self._update_state(status_label, msg, progress_pct=pct)

            result = run_walkforward_research(
                con,
                config,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
                persist=True,
            )

            runtime = time.perf_counter() - t0
            now_iso = datetime.now(timezone.utc).isoformat()
            self._update_state(
                "COMPLETE",
                f"Walk-forward research complete in {runtime:.1f}s ({result['total_folds']} folds)",
                progress_pct=100.0,
                wf_run_id=result["wf_run_id"],
                completed_at=now_iso,
                runtime_seconds=runtime,
                result=result,
            )
        except Exception as e:
            runtime = time.perf_counter() - t0
            now_iso = datetime.now(timezone.utc).isoformat()
            if self._cancel_flag.is_set():
                self._update_state(
                    "CANCELLED",
                    "Walk-forward research cancelled by user",
                    completed_at=now_iso,
                    runtime_seconds=runtime,
                )
            else:
                logger.exception("Walk-forward background worker failed")
                self._update_state(
                    "FAILED",
                    f"Walk-forward failed: {e}",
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


walkforward_run_manager = WalkForwardRunManager()
