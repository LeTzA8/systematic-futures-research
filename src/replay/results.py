"""Persistence, aggregation, and programmatic execution for Fixed-R results.

Results are derived research data stored in DuckDB `fixed_r_results`.
Canonical bars and setups remain immutable Parquet.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import functools
import logging
import threading
from typing import Any, Callable, Iterable, Sequence

import duckdb
import pandas as pd

from src.replay.fixed_r import FixedROutcome, FixedRPolicy, replay_setup
from src.replay.path import (
    BarRecord,
    ReplayConfig,
    get_replay_session_boundary,
    iterate_bars,
)
from src.research_db import init_research_db

logger = logging.getLogger("replay")


class ReplayCancelledError(RuntimeError):
    """Raised before persistence when a long replay is explicitly cancelled."""


class ReplayCoverageMissingError(ValueError):
    """A simulation needs stored replay results the database does not hold.

    Raised instead of silently falling back to another direction, synthesising outcomes or dropping
    opportunities.  ``remedy`` names the explicit, separate replay step that creates the missing results.
    """

    def __init__(
        self, message: str, *, table: str, direction_mode: str, target_r: float, profile: str | None = None,
        remedy: str | None = None,
    ) -> None:
        super().__init__(message)
        self.table = table
        self.direction_mode = direction_mode
        self.target_r = target_r
        self.profile = profile
        self.remedy = remedy

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": f"{self} {self.remedy}" if self.remedy else str(self), "code": "replay_coverage_missing",
            "table": self.table,
            "direction_mode": self.direction_mode, "target_r": self.target_r, "profile": self.profile,
            "remedy": self.remedy,
        }


class ManagedResultsUnavailable(RuntimeError):
    """Exact managed replay configuration is not fully cached."""

    def __init__(self, cache: dict[str, Any]):
        self.cache = cache
        super().__init__(
            "Managed replay results have not been generated for this configuration."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": False,
            "reason": "managed_results_missing",
            "target_r": self.cache["target_r"],
            "direction_mode": self.cache["direction_mode"],
            "break_even_trigger_r": self.cache["break_even_trigger_r"],
            "execution_model_version": self.cache["execution_model_version"],
            "resolution": self.cache["resolution"],
            "completed": self.cache["completed"],
            "total": self.cache["total"],
            "missing": self.cache["missing"],
            "message": str(self),
            "generation_endpoint": "/api/replay/managed-results/run",
            "status_endpoint": "/api/replay/managed-results/status",
        }


class FixedRResultsUnavailable(RuntimeError):
    """Exact canonical Fixed-R replay configuration is not fully cached."""

    def __init__(self, cache: dict[str, Any]):
        self.cache = cache
        super().__init__(
            f"Fixed-R results for target {cache.get('target_r')}R have not been generated."
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": False,
            "reason": "fixed_r_results_missing",
            "target_r": self.cache["target_r"],
            "execution_model_version": self.cache["execution_model_version"],
            "resolution": self.cache["resolution"],
            "completed": self.cache["completed"],
            "total": self.cache["total"],
            "missing": self.cache["missing"],
            "message": str(self),
            "generation_endpoint": "/api/replay/fixed-r/generate",
            "status_endpoint": "/api/replay/fixed-r/status",
        }


@dataclass
class FixedRSummary:
    """Aggregate summary statistics over raw Fixed-R outcomes."""
    target_r: float
    resolution: str
    execution_model_version: str
    total_evaluated: int
    wins: int
    losses: int
    ambiguous: int
    no_exit: int
    invalid_at_entry: int
    no_data: int
    decided_trades: int
    win_rate: float | None
    ambiguous_rate: float | None
    be_exits: int = 0
    break_even_trigger_r: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_fixed_r(
    outcomes: Iterable[FixedROutcome] | pd.DataFrame,
    target_r: float | None = None,
    resolution: str = "1m",
    version: str = "v1",
    break_even_trigger_r: float | None = None,
) -> FixedRSummary:
    """Calculate aggregate statistics strictly from raw outcomes.
    
    Formula:
      decided_trades = wins + losses + be_exits
      win_rate = wins / decided_trades if decided_trades > 0 else None
      ambiguous_rate = ambiguous / (decided_trades + ambiguous) if (decided_trades + ambiguous) > 0 else 0.0
    
    Never treats ambiguous or no-exit trades as losses.
    Break-even exits are real decided trades (gross R = 0.0).
    """
    if isinstance(outcomes, pd.DataFrame):
        df = outcomes
        total = len(df)
        if total == 0:
            return FixedRSummary(
                target_r=target_r or 0.0,
                resolution=resolution,
                execution_model_version=version,
                total_evaluated=0,
                wins=0,
                losses=0,
                ambiguous=0,
                no_exit=0,
                invalid_at_entry=0,
                no_data=0,
                decided_trades=0,
                win_rate=None,
                ambiguous_rate=None,
                be_exits=0,
                break_even_trigger_r=break_even_trigger_r,
            )
        counts = df["outcome"].value_counts().to_dict()
        r_val = float(df["target_r"].iloc[0]) if target_r is None and "target_r" in df else (target_r or 0.0)
        res_val = str(df["resolution"].iloc[0]) if "resolution" in df else resolution
        ver_val = str(df["execution_model_version"].iloc[0]) if "execution_model_version" in df else version
        be_r = float(df["break_even_trigger_r"].iloc[0]) if break_even_trigger_r is None and "break_even_trigger_r" in df and pd.notna(df["break_even_trigger_r"].iloc[0]) else break_even_trigger_r
    else:
        outcomes_list = list(outcomes)
        total = len(outcomes_list)
        if total == 0:
            return FixedRSummary(
                target_r=target_r or 0.0,
                resolution=resolution,
                execution_model_version=version,
                total_evaluated=0,
                wins=0,
                losses=0,
                ambiguous=0,
                no_exit=0,
                invalid_at_entry=0,
                no_data=0,
                decided_trades=0,
                win_rate=None,
                ambiguous_rate=None,
                be_exits=0,
                break_even_trigger_r=break_even_trigger_r,
            )
        counts: dict[str, int] = {}
        for o in outcomes_list:
            counts[o.outcome] = counts.get(o.outcome, 0) + 1
        r_val = outcomes_list[0].target_r if target_r is None else target_r
        res_val = outcomes_list[0].resolution
        ver_val = outcomes_list[0].execution_model_version
        be_r = outcomes_list[0].break_even_trigger_r if break_even_trigger_r is None else break_even_trigger_r

    wins = counts.get("WIN", 0)
    losses = counts.get("LOSS", 0)
    be_exits = counts.get("BREAK_EVEN", 0)
    ambiguous = counts.get("AMBIGUOUS", 0)
    no_exit = counts.get("NO_EXIT", 0)
    invalid_at_entry = counts.get("INVALID_AT_ENTRY", 0)
    no_data = counts.get("NO_DATA", 0)

    decided = wins + losses + be_exits
    win_rate = (wins / decided) if decided > 0 else None
    ambiguous_rate = (ambiguous / total) if total > 0 else None

    return FixedRSummary(
        target_r=r_val,
        resolution=res_val,
        execution_model_version=ver_val,
        total_evaluated=total,
        wins=wins,
        losses=losses,
        ambiguous=ambiguous,
        no_exit=no_exit,
        invalid_at_entry=invalid_at_entry,
        no_data=no_data,
        decided_trades=decided,
        win_rate=win_rate,
        ambiguous_rate=ambiguous_rate,
        be_exits=be_exits,
        break_even_trigger_r=be_r,
    )


def init_results_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure fixed_r_results table exists in DuckDB with proper primary key."""
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS fixed_r_results (
            setup_id VARCHAR NOT NULL,
            policy_name VARCHAR NOT NULL,
            target_r DOUBLE NOT NULL,
            execution_model_version VARCHAR NOT NULL,
            resolution VARCHAR NOT NULL,
            side VARCHAR NOT NULL,
            instrument VARCHAR NOT NULL,
            signal_entry_reference DOUBLE NOT NULL,
            order_creation_ts TIMESTAMPTZ NOT NULL,
            fill_time TIMESTAMPTZ,
            fill_price DOUBLE,
            structural_stop_price DOUBLE NOT NULL,
            risk_points DOUBLE,
            risk_ticks INTEGER,
            target_distance_ticks INTEGER,
            effective_target_r DOUBLE,
            target_price DOUBLE,
            outcome VARCHAR NOT NULL,
            exit_time TIMESTAMPTZ,
            exit_price DOUBLE,
            exit_reason VARCHAR,
            bars_examined INTEGER NOT NULL,
            evaluated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (setup_id, target_r, execution_model_version, resolution)
        )
        """
    )


def save_results(con: duckdb.DuckDBPyConnection, outcomes: Sequence[FixedROutcome]) -> None:
    """Persist or upsert raw Fixed-R outcome records into DuckDB."""
    if not outcomes:
        return
    init_results_table(con)

    records = [o.to_dict() for o in outcomes]
    df = pd.DataFrame.from_records(records)
    
    # Use temporary view to cleanly UPSERT into fixed_r_results
    con.register("_incoming_outcomes", df)
    con.execute(
        """
        INSERT INTO fixed_r_results (
            setup_id, policy_name, target_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            fill_time, fill_price, structural_stop_price, risk_points, risk_ticks,
            target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined
        )
        SELECT 
            setup_id, policy_name, target_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            fill_time, fill_price, structural_stop_price, risk_points, risk_ticks,
            target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined
        FROM _incoming_outcomes
        ON CONFLICT (setup_id, target_r, execution_model_version, resolution) DO UPDATE SET
            policy_name = EXCLUDED.policy_name,
            side = EXCLUDED.side,
            instrument = EXCLUDED.instrument,
            signal_entry_reference = EXCLUDED.signal_entry_reference,
            order_creation_ts = EXCLUDED.order_creation_ts,
            fill_time = EXCLUDED.fill_time,
            fill_price = EXCLUDED.fill_price,
            structural_stop_price = EXCLUDED.structural_stop_price,
            risk_points = EXCLUDED.risk_points,
            risk_ticks = EXCLUDED.risk_ticks,
            target_distance_ticks = EXCLUDED.target_distance_ticks,
            effective_target_r = EXCLUDED.effective_target_r,
            target_price = EXCLUDED.target_price,
            outcome = EXCLUDED.outcome,
            exit_time = EXCLUDED.exit_time,
            exit_price = EXCLUDED.exit_price,
            exit_reason = EXCLUDED.exit_reason,
            bars_examined = EXCLUDED.bars_examined,
            evaluated_at = now()
        """
    )
    con.unregister("_incoming_outcomes")


def init_reverse_results_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure reverse_fixed_r_results table exists in DuckDB with proper primary key."""
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS reverse_fixed_r_results (
            setup_id VARCHAR NOT NULL,
            policy_name VARCHAR NOT NULL,
            target_r DOUBLE NOT NULL,
            execution_model_version VARCHAR NOT NULL,
            resolution VARCHAR NOT NULL,
            side VARCHAR NOT NULL,
            instrument VARCHAR NOT NULL,
            signal_entry_reference DOUBLE NOT NULL,
            order_creation_ts TIMESTAMPTZ NOT NULL,
            fill_time TIMESTAMPTZ,
            fill_price DOUBLE,
            structural_stop_price DOUBLE NOT NULL,
            risk_points DOUBLE,
            risk_ticks INTEGER,
            target_distance_ticks INTEGER,
            effective_target_r DOUBLE,
            target_price DOUBLE,
            outcome VARCHAR NOT NULL,
            exit_time TIMESTAMPTZ,
            exit_price DOUBLE,
            exit_reason VARCHAR,
            bars_examined INTEGER NOT NULL,
            evaluated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (setup_id, target_r, execution_model_version, resolution)
        )
        """
    )


def save_reverse_results(con: duckdb.DuckDBPyConnection, outcomes: Sequence[FixedROutcome]) -> None:
    """Persist or upsert raw reversed Fixed-R outcome records into DuckDB."""
    if not outcomes:
        return
    init_reverse_results_table(con)

    records = [o.to_dict() for o in outcomes]
    df = pd.DataFrame.from_records(records)
    
    con.register("_incoming_reverse_outcomes", df)
    con.execute(
        """
        INSERT INTO reverse_fixed_r_results (
            setup_id, policy_name, target_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            fill_time, fill_price, structural_stop_price, risk_points, risk_ticks,
            target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined
        )
        SELECT 
            setup_id, policy_name, target_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            fill_time, fill_price, structural_stop_price, risk_points, risk_ticks,
            target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined
        FROM _incoming_reverse_outcomes
        ON CONFLICT (setup_id, target_r, execution_model_version, resolution) DO UPDATE SET
            policy_name = EXCLUDED.policy_name,
            side = EXCLUDED.side,
            instrument = EXCLUDED.instrument,
            signal_entry_reference = EXCLUDED.signal_entry_reference,
            order_creation_ts = EXCLUDED.order_creation_ts,
            fill_time = EXCLUDED.fill_time,
            fill_price = EXCLUDED.fill_price,
            structural_stop_price = EXCLUDED.structural_stop_price,
            risk_points = EXCLUDED.risk_points,
            risk_ticks = EXCLUDED.risk_ticks,
            target_distance_ticks = EXCLUDED.target_distance_ticks,
            effective_target_r = EXCLUDED.effective_target_r,
            target_price = EXCLUDED.target_price,
            outcome = EXCLUDED.outcome,
            exit_time = EXCLUDED.exit_time,
            exit_price = EXCLUDED.exit_price,
            exit_reason = EXCLUDED.exit_reason,
            bars_examined = EXCLUDED.bars_examined,
            evaluated_at = now()
        """
    )
    con.unregister("_incoming_reverse_outcomes")


def init_managed_results_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure managed_fixed_r_results table exists in DuckDB with proper primary key."""
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS managed_fixed_r_results (
            setup_id VARCHAR NOT NULL,
            policy_name VARCHAR NOT NULL,
            target_r DOUBLE NOT NULL,
            direction_mode VARCHAR NOT NULL,
            break_even_trigger_r DOUBLE NOT NULL,
            execution_model_version VARCHAR NOT NULL,
            resolution VARCHAR NOT NULL,
            side VARCHAR NOT NULL,
            instrument VARCHAR NOT NULL,
            signal_entry_reference DOUBLE NOT NULL,
            order_creation_ts TIMESTAMPTZ NOT NULL,
            fill_time TIMESTAMPTZ,
            fill_price DOUBLE,
            structural_stop_price DOUBLE NOT NULL,
            be_activation_price DOUBLE,
            risk_points DOUBLE,
            risk_ticks INTEGER,
            target_distance_ticks INTEGER,
            effective_target_r DOUBLE,
            target_price DOUBLE,
            outcome VARCHAR NOT NULL,
            exit_time TIMESTAMPTZ,
            exit_price DOUBLE,
            exit_reason VARCHAR,
            bars_examined INTEGER NOT NULL,
            evaluated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (setup_id, target_r, direction_mode, break_even_trigger_r, execution_model_version, resolution)
        )
        """
    )


def managed_results_cache_status(
    con: duckdb.DuckDBPyConnection,
    *,
    target_r: float,
    direction_mode: str,
    break_even_trigger_r: float,
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> dict[str, Any]:
    """Report exact managed-cache coverage without creating or modifying tables."""
    norm_dir = str(direction_mode).strip().lower()
    table_exists = bool(
        con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = 'managed_fixed_r_results'"
        ).fetchone()[0]
    )
    total = int(con.execute("SELECT count(*) FROM setups").fetchone()[0])
    completed = 0
    if table_exists and total:
        completed = int(
            con.execute(
                """
                SELECT count(*)
                FROM setups s
                JOIN managed_fixed_r_results r ON r.setup_id = s.setup_id
                WHERE abs(r.target_r - ?) < 0.0001
                  AND r.direction_mode = ?
                  AND abs(r.break_even_trigger_r - ?) < 0.0001
                  AND r.execution_model_version = ?
                  AND r.resolution = ?
                """,
                [float(target_r), norm_dir, float(break_even_trigger_r),
                 str(execution_model_version), str(resolution)],
            ).fetchone()[0]
        )
    missing = max(0, total - completed)
    return {
        "available": total > 0 and missing == 0,
        "is_complete": total > 0 and missing == 0,
        "target_r": float(target_r),
        "direction_mode": norm_dir,
        "break_even_trigger_r": float(break_even_trigger_r),
        "execution_model_version": str(execution_model_version),
        "resolution": str(resolution),
        "completed": completed,
        "cached_results": completed,
        "total": total,
        "total_setups": total,
        "missing": missing,
    }


def require_managed_results(
    con: duckdb.DuckDBPyConnection,
    *,
    target_r: float,
    direction_mode: str,
    break_even_trigger_r: float,
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> dict[str, Any]:
    """Return cache coverage or raise a structured, non-mutating miss."""
    status = managed_results_cache_status(
        con,
        target_r=target_r,
        direction_mode=direction_mode,
        break_even_trigger_r=break_even_trigger_r,
        execution_model_version=execution_model_version,
        resolution=resolution,
    )
    if not status["available"]:
        raise ManagedResultsUnavailable(status)
    return status


def fixed_r_results_cache_status(
    con: duckdb.DuckDBPyConnection,
    *,
    target_r: float,
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> dict[str, Any]:
    """Report exact canonical Fixed-R cache coverage without creating or modifying tables."""
    table_exists = bool(
        con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = 'fixed_r_results'"
        ).fetchone()[0]
    )
    total = int(con.execute("SELECT count(*) FROM setups").fetchone()[0])
    completed = 0
    if table_exists and total:
        completed = int(
            con.execute(
                """
                SELECT count(*)
                FROM setups s
                JOIN fixed_r_results r ON r.setup_id = s.setup_id
                WHERE abs(r.target_r - ?) < 0.0001
                  AND r.execution_model_version = ?
                  AND r.resolution = ?
                """,
                [float(target_r), str(execution_model_version), str(resolution)],
            ).fetchone()[0]
        )
    missing = max(0, total - completed)
    return {
        "available": total > 0 and missing == 0,
        "is_complete": total > 0 and missing == 0,
        "target_r": float(target_r),
        "execution_model_version": str(execution_model_version),
        "resolution": str(resolution),
        "completed": completed,
        "cached_results": completed,
        "total": total,
        "total_setups": total,
        "missing": missing,
    }


def require_fixed_r_results(
    con: duckdb.DuckDBPyConnection,
    *,
    target_r: float,
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> dict[str, Any]:
    """Return cache coverage or raise a structured, non-mutating miss."""
    status = fixed_r_results_cache_status(
        con,
        target_r=target_r,
        execution_model_version=execution_model_version,
        resolution=resolution,
    )
    if not status["available"]:
        raise FixedRResultsUnavailable(status)
    return status


def save_managed_results(
    con: duckdb.DuckDBPyConnection,
    outcomes: Sequence[FixedROutcome],
    direction_mode: str = "original",
    break_even_trigger_r: float = 1.0,
) -> None:
    """Persist or upsert raw Break-Even managed Fixed-R outcome records into DuckDB."""
    if not outcomes:
        return
    init_managed_results_table(con)

    norm_dir = str(direction_mode).strip().lower()
    be_r = float(break_even_trigger_r)
    records = []
    for o in outcomes:
        d = o.to_dict()
        d["direction_mode"] = norm_dir
        d["break_even_trigger_r"] = be_r
        records.append(d)

    df = pd.DataFrame.from_records(records)
    con.register("_incoming_managed_outcomes", df)
    con.execute(
        """
        INSERT INTO managed_fixed_r_results (
            setup_id, policy_name, target_r, direction_mode, break_even_trigger_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            fill_time, fill_price, structural_stop_price, be_activation_price, risk_points, risk_ticks,
            target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined
        )
        SELECT 
            setup_id, policy_name, target_r, direction_mode, break_even_trigger_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            fill_time, fill_price, structural_stop_price, be_activation_price, risk_points, risk_ticks,
            target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined
        FROM _incoming_managed_outcomes
        ON CONFLICT (setup_id, target_r, direction_mode, break_even_trigger_r, execution_model_version, resolution) DO UPDATE SET
            policy_name = EXCLUDED.policy_name,
            side = EXCLUDED.side,
            instrument = EXCLUDED.instrument,
            signal_entry_reference = EXCLUDED.signal_entry_reference,
            order_creation_ts = EXCLUDED.order_creation_ts,
            fill_time = EXCLUDED.fill_time,
            fill_price = EXCLUDED.fill_price,
            structural_stop_price = EXCLUDED.structural_stop_price,
            be_activation_price = EXCLUDED.be_activation_price,
            risk_points = EXCLUDED.risk_points,
            risk_ticks = EXCLUDED.risk_ticks,
            target_distance_ticks = EXCLUDED.target_distance_ticks,
            effective_target_r = EXCLUDED.effective_target_r,
            target_price = EXCLUDED.target_price,
            outcome = EXCLUDED.outcome,
            exit_time = EXCLUDED.exit_time,
            exit_price = EXCLUDED.exit_price,
            exit_reason = EXCLUDED.exit_reason,
            bars_examined = EXCLUDED.bars_examined,
            evaluated_at = now()
        """
    )
    con.unregister("_incoming_managed_outcomes")


def load_managed_results(
    con: duckdb.DuckDBPyConnection,
    target_r: float = 2.0,
    break_even_trigger_r: float = 1.0,
    direction_mode: str = "original",
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> pd.DataFrame:
    """Load stored Break-Even managed Fixed-R outcome rows from DuckDB."""
    init_managed_results_table(con)
    norm_dir = str(direction_mode).strip().lower()
    query = """
        SELECT *
        FROM managed_fixed_r_results
        WHERE abs(target_r - ?) < 0.0001
          AND direction_mode = ?
          AND abs(break_even_trigger_r - ?) < 0.0001
          AND execution_model_version = ?
          AND resolution = ?
        ORDER BY order_creation_ts, setup_id
    """
    return con.execute(
        query, [target_r, norm_dir, float(break_even_trigger_r), execution_model_version, resolution]
    ).df()


def load_results(
    con: duckdb.DuckDBPyConnection,
    target_r: float = 2.0,
    execution_model_version: str = "v1",
    resolution: str = "1m",
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
) -> pd.DataFrame:
    """Load stored Fixed-R outcome rows from DuckDB.
    
    If break_even_trigger_r is provided (> 0), queries managed_fixed_r_results.
    Otherwise, loads canonical fixed_r_results (or reverse_fixed_r_results).
    """
    norm_dir = str(direction_mode).strip().lower()
    if break_even_trigger_r is not None and float(break_even_trigger_r) > 0:
        return load_managed_results(
            con,
            target_r=target_r,
            break_even_trigger_r=float(break_even_trigger_r),
            direction_mode=norm_dir,
            execution_model_version=execution_model_version,
            resolution=resolution,
        )
    table_name = "reverse_fixed_r_results" if norm_dir == "reverse" else "fixed_r_results"
    if norm_dir == "reverse":
        init_reverse_results_table(con)
    else:
        init_results_table(con)
    query = f"""
        SELECT *
        FROM {table_name}
        WHERE abs(target_r - ?) < 0.0001
          AND execution_model_version = ?
          AND resolution = ?
        ORDER BY order_creation_ts, setup_id
    """
    return con.execute(query, [target_r, execution_model_version, resolution]).df()


def replay_fixed_r_setup(
    setup_id: str,
    target_r: float = 2.0,
    con: duckdb.DuckDBPyConnection | None = None,
    resolution: str = "1m",
    config: ReplayConfig | None = None,
    slippage: Any = None,
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
) -> FixedROutcome:
    """Replay a single setup dynamically against canonical market bars."""
    db_con = con or init_research_db()
    cfg = config or ReplayConfig(resolution=resolution)

    setup_df = db_con.execute(
        "SELECT * FROM setups WHERE setup_id = ?", [setup_id]
    ).df()
    if setup_df.empty:
        raise KeyError(f"Setup '{setup_id}' not found in canonical setups view")

    setup_row = setup_df.iloc[0].to_dict()
    order_creation_ts = pd.Timestamp(setup_row["order_creation_ts"])
    instrument = str(setup_row["instrument"]).upper()
    session_end = get_replay_session_boundary(
        order_creation_ts, exit_time=cfg.exit_time, tz_name=cfg.timezone
    )

    bars = iterate_bars(
        db_con,
        instrument=instrument,
        start=order_creation_ts,
        end=session_end,
        resolution=resolution,
    )
    policy = FixedRPolicy(
        target_r=target_r,
        direction_mode=direction_mode,
        break_even_trigger_r=break_even_trigger_r,
    )
    return replay_setup(setup_row, bars, policy=policy, config=cfg, slippage=slippage)


def run_fixed_r_all_setups(
    target_r: float = 2.0,
    resolution: str = "1m",
    con: duckdb.DuckDBPyConnection | None = None,
    config: ReplayConfig | None = None,
    persist: bool = True,
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[FixedRSummary, list[FixedROutcome]]:
    """Replay all canonical setups against canonical bars and optionally persist results.
    
    To maintain maximum speed across all setups while strictly preserving
    the single-setup execution contract, setups are grouped by (session_date, instrument).
    Canonical bars for each session up to the Globex close boundary are queried once,
    and each setup is replayed forward from its exact order_creation_ts.
    """
    import bisect
    import time as wall_time

    db_con = con or init_research_db()
    cfg = config or ReplayConfig(resolution=resolution)
    policy = FixedRPolicy(
        target_r=target_r,
        direction_mode=direction_mode,
        break_even_trigger_r=break_even_trigger_r,
    )

    # 1. Fetch all setups ordered chronologically
    setups_df = db_con.execute("SELECT * FROM setups ORDER BY signal_ts, setup_id").df()
    total_setups = len(setups_df)
    logger.info(
        "Starting Fixed-R replay for %d setups with target %sR (mode=%s, BE=%s)...",
        total_setups,
        target_r,
        direction_mode,
        break_even_trigger_r,
    )

    view_name = "bars_1m" if resolution == "1m" else "bars_1s"
    outcomes: list[FixedROutcome] = []

    # 2. Group by session_date and instrument
    groups = setups_df.groupby(["session_date", "instrument"], sort=False)
    
    t0 = wall_time.time()
    for (session_date, inst), group_df in groups:
        if cancel_check is not None and cancel_check():
            raise ReplayCancelledError("Fixed-R replay cancelled before persistence")
        inst_str = str(inst).upper()
        min_order_ts = pd.Timestamp(group_df["order_creation_ts"].min())
        if min_order_ts.tzinfo is None:
            min_order_ts = min_order_ts.tz_localize("UTC")
        else:
            min_order_ts = min_order_ts.tz_convert("UTC")

        session_end = get_replay_session_boundary(
            min_order_ts, exit_time=cfg.exit_time, tz_name=cfg.timezone
        )

        # Query all canonical bars for this session interval
        bars_query = f"""
            SELECT ts_event, open, high, low, close, volume
            FROM {view_name}
            WHERE instrument = ? AND ts_event >= ? AND ts_event < ?
            ORDER BY ts_event
        """
        raw_bars = db_con.execute(bars_query, [inst_str, min_order_ts, session_end]).fetchall()
        
        if not raw_bars:
            for _, s_row in group_df.iterrows():
                outcomes.append(
                    replay_setup(s_row, [], policy=policy, config=cfg)
                )
            if progress_callback is not None:
                progress_callback(len(outcomes), total_setups)
            continue

        bar_records = [
            BarRecord(
                ts_event=pd.Timestamp(r[0]),
                open=float(r[1]),
                high=float(r[2]),
                low=float(r[3]),
                close=float(r[4]),
                volume=float(r[5]) if r[5] is not None else 0.0,
            )
            for r in raw_bars
        ]
        bar_times = [b.ts_event for b in bar_records]

        # Replay each setup in this session group
        for _, s_row in group_df.iterrows():
            s_order_ts = pd.Timestamp(s_row["order_creation_ts"])
            if s_order_ts.tzinfo is None:
                s_order_ts = s_order_ts.tz_localize("UTC")
            else:
                s_order_ts = s_order_ts.tz_convert("UTC")

            idx = bisect.bisect_left(bar_times, s_order_ts)
            sub_bars = bar_records[idx:] if idx < len(bar_records) else []
            outcomes.append(
                replay_setup(s_row, sub_bars, policy=policy, config=cfg)
            )
        if progress_callback is not None:
            progress_callback(len(outcomes), total_setups)

    if cancel_check is not None and cancel_check():
        raise ReplayCancelledError("Fixed-R replay cancelled before persistence")

    elapsed = wall_time.time() - t0
    logger.info("Completed Fixed-R replay of %d setups in %.2f seconds", len(outcomes), elapsed)

    if persist:
        if break_even_trigger_r is not None and float(break_even_trigger_r) > 0:
            save_managed_results(
                db_con,
                outcomes,
                direction_mode=direction_mode,
                break_even_trigger_r=float(break_even_trigger_r),
            )
        elif str(direction_mode).strip().lower() == "reverse":
            save_reverse_results(db_con, outcomes)
        else:
            save_results(db_con, outcomes)

    summary = summarize_fixed_r(
        outcomes,
        target_r=target_r,
        resolution=resolution,
        version=policy.execution_model_version,
        break_even_trigger_r=break_even_trigger_r,
    )
    return summary, outcomes


def batch_run_managed_fixed_r(
    con: duckdb.DuckDBPyConnection | None = None,
    target_rs: Sequence[float] = (2.0,),
    be_triggers: Sequence[float] = (0.5, 0.75, 1.0, 1.25, 1.5),
    direction_modes: Sequence[str] = ("original", "reverse"),
    resolution: str = "1m",
    config: ReplayConfig | None = None,
    persist: bool = True,
) -> dict[tuple[float, str, float], list[FixedROutcome]]:
    """Batch-replay all canonical setups across multiple targets, directions, and BE triggers.

    Fetches session bars once per session interval and evaluates all policies in memory.
    """
    import bisect
    import time as wall_time
    from src.replay.fixed_r import build_reversed_trade_geometry

    db_con = con or init_research_db()
    cfg = config or ReplayConfig(resolution=resolution)

    # Build matrix of policies
    policies: dict[tuple[float, str, float], FixedRPolicy] = {}
    for r in target_rs:
        for d in direction_modes:
            for be in be_triggers:
                policies[(r, d, be)] = FixedRPolicy(
                    target_r=r, direction_mode=d, break_even_trigger_r=be
                )

    setups_df = db_con.execute("SELECT * FROM setups ORDER BY signal_ts, setup_id").df()
    total_setups = len(setups_df)
    total_replays = total_setups * len(policies)
    logger.info(
        "Starting managed batch replay for %d setups x %d policies (%d total)...",
        total_setups,
        len(policies),
        total_replays,
    )

    view_name = "bars_1m" if resolution == "1m" else "bars_1s"
    results_by_key: dict[tuple[float, str, float], list[FixedROutcome]] = {k: [] for k in policies}

    groups = setups_df.groupby(["session_date", "instrument"], sort=False)
    t0 = wall_time.time()

    for (session_date, inst), group_df in groups:
        inst_str = str(inst).upper()
        min_order_ts = pd.Timestamp(group_df["order_creation_ts"].min())
        if min_order_ts.tzinfo is None:
            min_order_ts = min_order_ts.tz_localize("UTC")
        else:
            min_order_ts = min_order_ts.tz_convert("UTC")

        session_end = get_replay_session_boundary(
            min_order_ts, exit_time=cfg.exit_time, tz_name=cfg.timezone
        )

        bars_query = f"""
            SELECT ts_event, open, high, low, close, volume
            FROM {view_name}
            WHERE instrument = ? AND ts_event >= ? AND ts_event < ?
            ORDER BY ts_event
        """
        raw_bars = db_con.execute(bars_query, [inst_str, min_order_ts, session_end]).fetchall()

        if not raw_bars:
            for _, s_row in group_df.iterrows():
                rev_row = build_reversed_trade_geometry(s_row)
                for key, pol in policies.items():
                    r_val, d_val, be_val = key
                    row_to_use = rev_row if d_val == "reverse" else s_row
                    out = replay_setup(row_to_use, [], policy=pol, config=cfg)
                    results_by_key[key].append(out)
            continue

        bar_records = [
            BarRecord(
                ts_event=pd.Timestamp(b[0]),
                open=float(b[1]),
                high=float(b[2]),
                low=float(b[3]),
                close=float(b[4]),
                volume=float(b[5]) if b[5] is not None else 0.0,
            )
            for b in raw_bars
        ]
        bar_times = [b.ts_event for b in bar_records]

        for _, s_row in group_df.iterrows():
            s_order_ts = pd.Timestamp(s_row["order_creation_ts"])
            if s_order_ts.tzinfo is None:
                s_order_ts = s_order_ts.tz_localize("UTC")
            else:
                s_order_ts = s_order_ts.tz_convert("UTC")

            idx = bisect.bisect_left(bar_times, s_order_ts)
            sub_bars = bar_records[idx:] if idx < len(bar_records) else []
            rev_row = build_reversed_trade_geometry(s_row)

            for key, pol in policies.items():
                r_val, d_val, be_val = key
                row_to_use = rev_row if d_val == "reverse" else s_row
                out = replay_setup(row_to_use, sub_bars, policy=pol, config=cfg)
                results_by_key[key].append(out)

    elapsed = wall_time.time() - t0
    logger.info("Managed batch replay completed %d outcomes in %.2f seconds", total_replays, elapsed)

    if persist:
        for (r_val, d_val, be_val), outcomes_list in results_by_key.items():
            save_managed_results(
                db_con,
                outcomes_list,
                direction_mode=d_val,
                break_even_trigger_r=be_val,
            )

    return results_by_key


def batch_run_reverse_fixed_r(
    con: duckdb.DuckDBPyConnection | None = None,
    target_rs: Sequence[float] = (1.0, 1.5, 2.0, 3.0),
    resolution: str = "1m",
    config: ReplayConfig | None = None,
    persist: bool = True,
) -> dict[float, list[FixedROutcome]]:
    """Batch-replay all canonical setups in reverse direction across multiple targets.

    Groups setups by (session_date, instrument) and queries session bars once.
    """
    import bisect
    import time as wall_time
    from src.replay.fixed_r import build_reversed_trade_geometry

    db_con = con or init_research_db()
    cfg = config or ReplayConfig(resolution=resolution)
    policies = {r: FixedRPolicy(target_r=r, direction_mode="reverse") for r in target_rs}

    setups_df = db_con.execute("SELECT * FROM setups ORDER BY signal_ts, setup_id").df()
    total_setups = len(setups_df)
    total_replays = total_setups * len(target_rs)
    logger.info(
        "Starting reverse batch replay for %d setups x %d targets (%d total)...",
        total_setups,
        len(target_rs),
        total_replays,
    )

    view_name = "bars_1m" if resolution == "1m" else "bars_1s"
    results_by_key: dict[float, list[FixedROutcome]] = {r: [] for r in target_rs}
    all_outcomes: list[FixedROutcome] = []

    groups = setups_df.groupby(["session_date", "instrument"], sort=False)
    t0 = wall_time.time()

    for (session_date, inst), group_df in groups:
        inst_str = str(inst).upper()
        min_order_ts = pd.Timestamp(group_df["order_creation_ts"].min())
        if min_order_ts.tzinfo is None:
            min_order_ts = min_order_ts.tz_localize("UTC")
        else:
            min_order_ts = min_order_ts.tz_convert("UTC")

        session_end = get_replay_session_boundary(
            min_order_ts, exit_time=cfg.exit_time, tz_name=cfg.timezone
        )

        bars_query = f"""
            SELECT ts_event, open, high, low, close, volume
            FROM {view_name}
            WHERE instrument = ? AND ts_event >= ? AND ts_event < ?
            ORDER BY ts_event
        """
        raw_bars = db_con.execute(bars_query, [inst_str, min_order_ts, session_end]).fetchall()

        if not raw_bars:
            for _, s_row in group_df.iterrows():
                rev_row = build_reversed_trade_geometry(s_row)
                for r in target_rs:
                    pol = policies[r]
                    out = replay_setup(rev_row, [], policy=pol, config=cfg)
                    results_by_key[r].append(out)
                    all_outcomes.append(out)
            continue

        bar_records = [
            BarRecord(
                ts_event=pd.Timestamp(b[0]),
                open=float(b[1]),
                high=float(b[2]),
                low=float(b[3]),
                close=float(b[4]),
                volume=float(b[5]) if b[5] is not None else 0.0,
            )
            for b in raw_bars
        ]
        bar_times = [b.ts_event for b in bar_records]

        for _, s_row in group_df.iterrows():
            s_order_ts = pd.Timestamp(s_row["order_creation_ts"])
            if s_order_ts.tzinfo is None:
                s_order_ts = s_order_ts.tz_localize("UTC")
            else:
                s_order_ts = s_order_ts.tz_convert("UTC")

            idx = bisect.bisect_left(bar_times, s_order_ts)
            sub_bars = bar_records[idx:] if idx < len(bar_records) else []
            rev_row = build_reversed_trade_geometry(s_row)

            for r in target_rs:
                pol = policies[r]
                out = replay_setup(rev_row, sub_bars, policy=pol, config=cfg)
                results_by_key[r].append(out)
                all_outcomes.append(out)

    elapsed = wall_time.time() - t0
    logger.info("Reverse batch replay completed %d outcomes in %.2f seconds", len(all_outcomes), elapsed)

    if persist:
        save_reverse_results(db_con, all_outcomes)

    return results_by_key


# Column list shared by the Original (slipped_fixed_r_results) and Reverse (reverse_slipped_fixed_r_results)
# execution-penalty tables: one schema, two directions, so every reader treats them identically.
_SLIPPED_COLUMNS_SQL = """
            setup_id VARCHAR NOT NULL,
            policy_name VARCHAR NOT NULL,
            target_r DOUBLE NOT NULL,
            slippage_profile VARCHAR NOT NULL,
            execution_model_version VARCHAR NOT NULL,
            resolution VARCHAR NOT NULL,
            side VARCHAR NOT NULL,
            instrument VARCHAR NOT NULL,
            signal_entry_reference DOUBLE NOT NULL,
            order_creation_ts TIMESTAMPTZ NOT NULL,
            fill_time TIMESTAMPTZ,
            fill_price DOUBLE,
            raw_fill_price DOUBLE,
            structural_stop_price DOUBLE NOT NULL,
            stop_trigger_price DOUBLE,
            target_trigger_price DOUBLE,
            risk_points DOUBLE,
            risk_ticks INTEGER,
            target_distance_ticks INTEGER,
            effective_target_r DOUBLE,
            target_price DOUBLE,
            outcome VARCHAR NOT NULL,
            exit_time TIMESTAMPTZ,
            exit_price DOUBLE,
            exit_reason VARCHAR,
            bars_examined INTEGER NOT NULL,
            entry_slippage_ticks INTEGER DEFAULT 0,
            stop_slippage_ticks INTEGER DEFAULT 0,
            target_slippage_ticks INTEGER DEFAULT 0,
            evaluated_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP,
"""
_SLIPPED_PRIMARY_KEY_SQL = "PRIMARY KEY (setup_id, target_r, slippage_profile, execution_model_version, resolution)"


_EXECUTION_OUTCOMES_VIEW = "v_all_execution_outcomes"

# Dashboard requests share one DuckDB connection through cursors on several threads, and every request that loads stored
# execution results calls ``init_slipped_results_table``.  Two overlapping ``CREATE OR REPLACE VIEW`` statements alter the
# same catalog entry in two transactions and DuckDB aborts one with "Catalog write-write conflict" (an HTTP 500 on the
# candidate page).  The objects are therefore created only when they are missing or stale, and that creation is
# serialised.  A process-local lock is enough: DuckDB lets only one process open a database file read-write, and a
# read-only process cannot run DDL, so no second process can ever race this one for the same catalog.
_SLIPPED_SCHEMA_LOCK = threading.Lock()


def _slipped_schema_ddl() -> str:
    """Everything ``init_slipped_results_table`` creates besides ``fixed_r_results``: one table and the unified view."""
    return f"""
        CREATE TABLE IF NOT EXISTS slipped_fixed_r_results ({_SLIPPED_COLUMNS_SQL}            {_SLIPPED_PRIMARY_KEY_SQL}
        );

        CREATE OR REPLACE VIEW v_all_execution_outcomes AS
        SELECT 
            setup_id, policy_name, target_r, 'zero' AS slippage_profile,
            execution_model_version, resolution, side, instrument,
            signal_entry_reference, order_creation_ts, fill_time, fill_price,
            fill_price AS raw_fill_price, structural_stop_price,
            structural_stop_price AS stop_trigger_price,
            target_price AS target_trigger_price,
            risk_points, risk_ticks, target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined,
            0 AS entry_slippage_ticks, 0 AS stop_slippage_ticks, 0 AS target_slippage_ticks,
            evaluated_at
        FROM fixed_r_results
        UNION ALL
        SELECT 
            setup_id, policy_name, target_r, slippage_profile,
            execution_model_version, resolution, side, instrument,
            signal_entry_reference, order_creation_ts, fill_time, fill_price,
            raw_fill_price, structural_stop_price, stop_trigger_price, target_trigger_price,
            risk_points, risk_ticks, target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined,
            entry_slippage_ticks, stop_slippage_ticks, target_slippage_ticks,
            evaluated_at
        FROM slipped_fixed_r_results;
        """


@functools.lru_cache(maxsize=1)
def _execution_outcomes_view_sql() -> str:
    """The definition DuckDB stores for the unified view.

    Read back from a scratch in-memory database that ran the exact DDL above, so it is normalised the way DuckDB
    normalises the real view and can be compared with it directly.  It names no files and no database.
    """
    scratch = duckdb.connect(":memory:")
    try:
        init_results_table(scratch)
        scratch.execute(_slipped_schema_ddl())
        return scratch.execute(
            "SELECT sql FROM duckdb_views() WHERE view_name = ? AND NOT internal", [_EXECUTION_OUTCOMES_VIEW]
        ).fetchone()[0]
    finally:
        scratch.close()


def _slipped_schema_is_current(con: duckdb.DuckDBPyConnection) -> bool:
    """True when ``init_slipped_results_table`` would change nothing.

    Reads the catalog only (no DDL).  Both tables must exist, and the unified view must exist with exactly the current
    definition: a view left behind by an older definition is stale and is replaced.
    """
    present = {
        row[0] for row in con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_catalog = current_database() AND table_schema = current_schema() AND table_name IN (?, ?)",
            ["fixed_r_results", "slipped_fixed_r_results"],
        ).fetchall()
    }
    if len(present) != 2:
        return False
    row = con.execute(
        "SELECT sql FROM duckdb_views() WHERE database_name = current_database() AND schema_name = current_schema() "
        "AND view_name = ? AND NOT internal",
        [_EXECUTION_OUTCOMES_VIEW],
    ).fetchone()
    return row is not None and row[0] == _execution_outcomes_view_sql()


def init_slipped_results_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure slipped_fixed_r_results table and unified execution view exist in DuckDB.

    Read paths call this on every request, so an already-initialised database is only inspected, never altered.  Missing
    or stale objects are (re)created under a process-wide lock, re-checking inside it so concurrent first requests run
    the DDL once; a failure propagates and releases the lock.
    """
    if _slipped_schema_is_current(con):
        return
    with _SLIPPED_SCHEMA_LOCK:
        if _slipped_schema_is_current(con):
            return
        init_results_table(con)
        con.execute(_slipped_schema_ddl())


def _upsert_slipped(con: duckdb.DuckDBPyConnection, table: str, outcomes: Sequence[FixedROutcome]) -> None:
    """Upsert slipped outcome records into ``table`` (either direction's execution-penalty table)."""
    records = []
    for o in outcomes:
        d = o.to_dict()
        d["slippage_profile"] = o.slippage_profile_name or "zero"
        records.append(d)

    df = pd.DataFrame.from_records(records)
    con.register("_incoming_slipped_outcomes", df)
    con.execute(
        f"""
        INSERT INTO {table} (
            setup_id, policy_name, target_r, slippage_profile, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            fill_time, fill_price, raw_fill_price, structural_stop_price, stop_trigger_price, target_trigger_price,
            risk_points, risk_ticks, target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined,
            entry_slippage_ticks, stop_slippage_ticks, target_slippage_ticks
        )
        SELECT 
            setup_id, policy_name, target_r, slippage_profile, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            fill_time, fill_price, raw_fill_price, structural_stop_price, stop_trigger_price, target_trigger_price,
            risk_points, risk_ticks, target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined,
            entry_slippage_ticks, stop_slippage_ticks, target_slippage_ticks
        FROM _incoming_slipped_outcomes
        ON CONFLICT (setup_id, target_r, slippage_profile, execution_model_version, resolution) DO UPDATE SET
            policy_name = EXCLUDED.policy_name,
            side = EXCLUDED.side,
            instrument = EXCLUDED.instrument,
            signal_entry_reference = EXCLUDED.signal_entry_reference,
            order_creation_ts = EXCLUDED.order_creation_ts,
            fill_time = EXCLUDED.fill_time,
            fill_price = EXCLUDED.fill_price,
            raw_fill_price = EXCLUDED.raw_fill_price,
            structural_stop_price = EXCLUDED.structural_stop_price,
            stop_trigger_price = EXCLUDED.stop_trigger_price,
            target_trigger_price = EXCLUDED.target_trigger_price,
            risk_points = EXCLUDED.risk_points,
            risk_ticks = EXCLUDED.risk_ticks,
            target_distance_ticks = EXCLUDED.target_distance_ticks,
            effective_target_r = EXCLUDED.effective_target_r,
            target_price = EXCLUDED.target_price,
            outcome = EXCLUDED.outcome,
            exit_time = EXCLUDED.exit_time,
            exit_price = EXCLUDED.exit_price,
            exit_reason = EXCLUDED.exit_reason,
            bars_examined = EXCLUDED.bars_examined,
            entry_slippage_ticks = EXCLUDED.entry_slippage_ticks,
            stop_slippage_ticks = EXCLUDED.stop_slippage_ticks,
            target_slippage_ticks = EXCLUDED.target_slippage_ticks,
            evaluated_at = now()
        """
    )
    con.unregister("_incoming_slipped_outcomes")


def save_slipped_results(con: duckdb.DuckDBPyConnection, outcomes: Sequence[FixedROutcome]) -> None:
    """Persist or upsert raw slipped Fixed-R outcome records into DuckDB."""
    if not outcomes:
        return
    init_slipped_results_table(con)
    _upsert_slipped(con, "slipped_fixed_r_results", outcomes)


def load_slipped_results(
    con: duckdb.DuckDBPyConnection,
    target_r: float = 2.0,
    slippage_profile: str = "light",
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> pd.DataFrame:
    """Load stored Fixed-R outcome rows from DuckDB for a given slippage profile."""
    init_slipped_results_table(con)
    norm_slip = slippage_profile.strip().lower()
    if norm_slip in ("zero", "ideal"):
        query = """
            SELECT 
                setup_id, policy_name, target_r, 'zero' AS slippage_profile,
                execution_model_version, resolution, side, instrument,
                signal_entry_reference, order_creation_ts, fill_time, fill_price,
                fill_price AS raw_fill_price, structural_stop_price,
                structural_stop_price AS stop_trigger_price,
                target_price AS target_trigger_price,
                risk_points, risk_ticks, target_distance_ticks, effective_target_r, target_price,
                outcome, exit_time, exit_price, exit_reason, bars_examined,
                0 AS entry_slippage_ticks, 0 AS stop_slippage_ticks, 0 AS target_slippage_ticks,
                evaluated_at
            FROM fixed_r_results
            WHERE abs(target_r - ?) < 0.0001
              AND execution_model_version = ?
              AND resolution = ?
            ORDER BY order_creation_ts, setup_id
        """
        return con.execute(query, [target_r, execution_model_version, resolution]).df()
    else:
        query = """
            SELECT *
            FROM slipped_fixed_r_results
            WHERE abs(target_r - ?) < 0.0001
              AND slippage_profile = ?
              AND execution_model_version = ?
              AND resolution = ?
            ORDER BY order_creation_ts, setup_id
        """
        return con.execute(query, [target_r, norm_slip, execution_model_version, resolution]).df()


REVERSE_SLIPPED_TABLE = "reverse_slipped_fixed_r_results"
REVERSE_EXECUTION_REMEDY = (
    "Generate the Reverse execution-penalty replay with: python -m src.cli build-reverse-execution --target-r {target}"
)


def init_reverse_slipped_results_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the Reverse execution-penalty table exists (same schema as ``slipped_fixed_r_results``).

    Additive: it is a new table that no existing reader touches.  It holds the reversed trade geometry
    replayed with a non-zero execution penalty by the existing replay engine; the zero-penalty reversed
    outcomes already live in ``reverse_fixed_r_results``.
    """
    init_reverse_results_table(con)
    con.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {REVERSE_SLIPPED_TABLE} ({_SLIPPED_COLUMNS_SQL}            {_SLIPPED_PRIMARY_KEY_SQL}
        )
        """
    )


def save_reverse_slipped_results(con: duckdb.DuckDBPyConnection, outcomes: Sequence[FixedROutcome]) -> None:
    """Persist or upsert reversed slipped Fixed-R outcome records into DuckDB."""
    if not outcomes:
        return
    init_reverse_slipped_results_table(con)
    _upsert_slipped(con, REVERSE_SLIPPED_TABLE, outcomes)


def _table_exists(con: duckdb.DuckDBPyConnection, table: str) -> bool:
    return bool(con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchone()[0])


def load_reverse_slipped_results(
    con: duckdb.DuckDBPyConnection,
    target_r: float = 2.0,
    slippage_profile: str = "light",
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> pd.DataFrame:
    """Reversed Fixed-R outcome rows for one execution penalty.

    Zero penalty is the stored reversed outcome itself (``reverse_fixed_r_results``).  A non-zero
    penalty reads ``reverse_slipped_fixed_r_results``; a table that was never created holds no results and
    yields an empty frame, so the caller reports missing coverage rather than failing on a missing table.
    """
    norm_slip = slippage_profile.strip().lower()
    if norm_slip in ("zero", "ideal"):
        init_reverse_results_table(con)
        query = """
            SELECT
                setup_id, policy_name, target_r, 'zero' AS slippage_profile,
                execution_model_version, resolution, side, instrument,
                signal_entry_reference, order_creation_ts, fill_time, fill_price,
                fill_price AS raw_fill_price, structural_stop_price,
                structural_stop_price AS stop_trigger_price,
                target_price AS target_trigger_price,
                risk_points, risk_ticks, target_distance_ticks, effective_target_r, target_price,
                outcome, exit_time, exit_price, exit_reason, bars_examined,
                0 AS entry_slippage_ticks, 0 AS stop_slippage_ticks, 0 AS target_slippage_ticks,
                evaluated_at
            FROM reverse_fixed_r_results
            WHERE abs(target_r - ?) < 0.0001
              AND execution_model_version = ?
              AND resolution = ?
            ORDER BY order_creation_ts, setup_id
        """
        return con.execute(query, [target_r, execution_model_version, resolution]).df()
    if not _table_exists(con, REVERSE_SLIPPED_TABLE):
        return pd.DataFrame()
    query = f"""
        SELECT *
        FROM {REVERSE_SLIPPED_TABLE}
        WHERE abs(target_r - ?) < 0.0001
          AND slippage_profile = ?
          AND execution_model_version = ?
          AND resolution = ?
        ORDER BY order_creation_ts, setup_id
    """
    return con.execute(query, [target_r, norm_slip, execution_model_version, resolution]).df()


def load_direction_slipped_results(
    con: duckdb.DuckDBPyConnection,
    *,
    direction_mode: str = "original",
    target_r: float = 2.0,
    slippage_profile: str = "light",
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> pd.DataFrame:
    """Stored execution-penalty rows for Original or Reverse.  Never substitutes one direction for the other."""
    norm_dir = str(direction_mode).strip().lower()
    if norm_dir == "reverse":
        return load_reverse_slipped_results(
            con, target_r=target_r, slippage_profile=slippage_profile,
            execution_model_version=execution_model_version, resolution=resolution,
        )
    if norm_dir != "original":
        raise ValueError(f"direction_mode must be 'original' or 'reverse', got '{direction_mode}'")
    return load_slipped_results(
        con, target_r=target_r, slippage_profile=slippage_profile,
        execution_model_version=execution_model_version, resolution=resolution,
    )


def batch_run_slipped_fixed_r(
    con: duckdb.DuckDBPyConnection | None = None,
    target_rs: Sequence[float] = (1.0, 1.5, 2.0, 3.0),
    slippage_profiles: Sequence[str | Any] = ("light", "moderate", "heavy", "stress"),
    resolution: str = "1m",
    config: ReplayConfig | None = None,
    persist: bool = True,
    direction_mode: str = "original",
    progress_callback: Callable[[int, int], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[tuple[float, str], list[FixedROutcome]]:
    """Batch-replay all canonical setups across multiple targets and slippage profiles.

    Optimized for high throughput by grouping setups by (session_date, instrument)
    and fetching session bars only once, then replaying across all (target, profile)
    combinations in memory.

    ``direction_mode="reverse"`` replays the mirrored trade geometry
    (``build_reversed_trade_geometry``, the same one ``batch_run_reverse_fixed_r`` uses) with the same
    execution penalty, and persists to ``reverse_slipped_fixed_r_results``.  The default Original path is
    unchanged.
    """
    import bisect
    import time as wall_time
    from src.replay.fixed_r import build_reversed_trade_geometry
    from src.replay.slippage import get_slippage_profile

    norm_dir = str(direction_mode).strip().lower()
    if norm_dir not in ("original", "reverse"):
        raise ValueError(f"direction_mode must be 'original' or 'reverse', got '{direction_mode}'")
    reverse = norm_dir == "reverse"

    db_con = con or init_research_db()
    cfg = config or ReplayConfig(resolution=resolution)

    # Resolve profiles and policies
    profiles = [get_slippage_profile(p) for p in slippage_profiles]
    policies = {r: FixedRPolicy(target_r=r, direction_mode=norm_dir) for r in target_rs}

    setups_df = db_con.execute("SELECT * FROM setups ORDER BY signal_ts, setup_id").df()
    total_setups = len(setups_df)
    total_replays = total_setups * len(target_rs) * len(profiles)
    logger.info(
        "Starting batch replay for %d setups x %d targets x %d profiles (%d total)...",
        total_setups,
        len(target_rs),
        len(profiles),
        total_replays,
    )

    view_name = "bars_1m" if resolution == "1m" else "bars_1s"
    results_by_key: dict[tuple[float, str], list[FixedROutcome]] = {
        (r, p.name): [] for r in target_rs for p in profiles
    }
    all_outcomes: list[FixedROutcome] = []

    groups = setups_df.groupby(["session_date", "instrument"], sort=False)
    t0 = wall_time.time()
    session_count = 0

    for (session_date, inst), group_df in groups:
        if cancel_check is not None and cancel_check():
            raise ReplayCancelledError("Slipped replay cancelled before persistence")
        session_count += 1
        inst_str = str(inst).upper()
        min_order_ts = pd.Timestamp(group_df["order_creation_ts"].min())
        if min_order_ts.tzinfo is None:
            min_order_ts = min_order_ts.tz_localize("UTC")
        else:
            min_order_ts = min_order_ts.tz_convert("UTC")

        session_end = get_replay_session_boundary(
            min_order_ts, exit_time=cfg.exit_time, tz_name=cfg.timezone
        )

        bars_query = f"""
            SELECT ts_event, open, high, low, close, volume
            FROM {view_name}
            WHERE instrument = ? AND ts_event >= ? AND ts_event < ?
            ORDER BY ts_event
        """
        raw_bars = db_con.execute(bars_query, [inst_str, min_order_ts, session_end]).fetchall()

        if not raw_bars:
            for _, s_row in group_df.iterrows():
                row_to_use = build_reversed_trade_geometry(s_row) if reverse else s_row
                for r in target_rs:
                    pol = policies[r]
                    for p in profiles:
                        out = replay_setup(row_to_use, [], policy=pol, config=cfg, slippage=p)
                        results_by_key[(r, p.name)].append(out)
                        all_outcomes.append(out)
            if progress_callback is not None:
                progress_callback(len(all_outcomes), total_replays)
            continue

        bar_records = [
            BarRecord(
                ts_event=pd.Timestamp(b[0]),
                open=float(b[1]),
                high=float(b[2]),
                low=float(b[3]),
                close=float(b[4]),
                volume=float(b[5]) if b[5] is not None else 0.0,
            )
            for b in raw_bars
        ]
        bar_times = [b.ts_event for b in bar_records]

        for _, s_row in group_df.iterrows():
            s_order_ts = pd.Timestamp(s_row["order_creation_ts"])
            if s_order_ts.tzinfo is None:
                s_order_ts = s_order_ts.tz_localize("UTC")
            else:
                s_order_ts = s_order_ts.tz_convert("UTC")

            idx = bisect.bisect_left(bar_times, s_order_ts)
            sub_bars = bar_records[idx:] if idx < len(bar_records) else []
            row_to_use = build_reversed_trade_geometry(s_row) if reverse else s_row

            for r in target_rs:
                pol = policies[r]
                for p in profiles:
                    out = replay_setup(row_to_use, sub_bars, policy=pol, config=cfg, slippage=p)
                    results_by_key[(r, p.name)].append(out)
                    all_outcomes.append(out)
        if progress_callback is not None:
            progress_callback(len(all_outcomes), total_replays)

    elapsed = wall_time.time() - t0
    logger.info("Batch replay completed %d outcomes in %.2f seconds", len(all_outcomes), elapsed)

    if cancel_check is not None and cancel_check():
        raise ReplayCancelledError("Slipped replay cancelled before persistence")
    if persist:
        if reverse:
            save_reverse_slipped_results(db_con, all_outcomes)
        else:
            save_slipped_results(db_con, all_outcomes)

    return results_by_key

