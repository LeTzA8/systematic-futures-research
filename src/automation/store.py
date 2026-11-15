"""Additive persistence for Automation runs and their frozen deployment results.

Two additive tables (``automation_runs``, ``automation_results``).  Nothing here drops, truncates or mutates an existing table
or a historical row: version-2 columns are ADDED (``ALTER TABLE ... ADD COLUMN IF NOT EXISTS``) the first time a run is written,
and rows written by version 1 (one setup, Direction and Risk Policy swept, fixed target only) stay readable: every reader
supplies the version-1 meaning of a column that does not exist (a fixed-target exit, no candidate key).

Reads are side-effect free: a store that was never written returns empty and never creates a table.

Per-result persistence is a summary only (the two periods' aggregated metrics plus the frozen configuration).  Account paths are
never stored; one result's paths are rebuilt on demand by the engine.  Large runs stream: a :class:`RunWriter` receives batches of
rows while the run evaluates, so memory does not grow with the number of configurations, yet a cancelled or failed run still
leaves nothing behind and a forced re-run never disturbs the existing saved run until the new one is complete.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Mapping, Optional, Sequence
import uuid

try:
    import duckdb
except ImportError:
    duckdb = None  # type: ignore

try:
    from src.research.store_utils import table_exists
except ImportError:
    def table_exists(con: Any, name: str) -> bool:
        row = con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'main' AND table_name = ?", [name]
        ).fetchone()
        return bool(row and row[0])

from src.automation.candidates import candidate_key_from_canonical, provenance_from_canonical

RUNS_TABLE = "automation_runs"
RESULTS_TABLE = "automation_results"

DEFAULT_PAGE_SIZE = 50
MAX_PAGE_SIZE = 200
WRITE_CHUNK = 500

# Version-2 columns added to the version-1 tables (name -> type).
RUN_V2_COLUMNS = {
    "automation_version": "INTEGER",
    "candidate_count": "INTEGER",
    "source_mode": "VARCHAR",
    "source_research_run_id": "VARCHAR",
    # Where this run's result rows live (NULL: under its own run_id).  A forced re-run keeps its new rows under a staging id
    # and the run record simply points at them, so replacing a run is ONE transaction with no row copying.
    "data_run_id": "VARCHAR",
}
RESULT_V2_COLUMNS = {
    "candidate_key": "VARCHAR",
    "candidate_index": "INTEGER",
    "setup_definition_id": "VARCHAR",
    "setup_label": "VARCHAR",
    "source_research_run_id": "VARCHAR",
    "source_research_result_id": "VARCHAR",
    "risk_policy_type": "VARCHAR",
    "exit_strategy": "VARCHAR",
    "exit_label": "VARCHAR",
    "exit_policy_id": "VARCHAR",
    "exit_json": "VARCHAR",
    "be_arm_r": "DOUBLE",
    "trail_arm_r": "DOUBLE",
    "trail_mode": "VARCHAR",
    "trail_distance_r": "DOUBLE",
    "lock_arm_r": "DOUBLE",
    "lock_r": "DOUBLE",
    "replay_mix_json": "VARCHAR",
}

# Whitelisted sort keys (never client SQL).  Default: Discovery pass rate, NEVER Confirmation.
SORT_COLUMNS = {
    "discovery_pass_pct": "discovery_pass_pct",
    "confirmation_pass_pct": "confirmation_pass_pct",
    "discovery_fail_pct": "discovery_fail_pct",
    "confirmation_fail_pct": "confirmation_fail_pct",
    "discovery_expire_pct": "discovery_expire_pct",
    "confirmation_expire_pct": "confirmation_expire_pct",
    "target_r": "target_r",
    "direction": "direction",
    "dll_usd": "dll_usd",
    "minimum_trading_days": "minimum_trading_days",
    "config_index": "config_index",
    "exit_strategy": "exit_strategy",
    "setup_label": "setup_label",
}
DEFAULT_SORT = "discovery_pass_pct"

_V1_DEFAULTS = {
    "candidate_key": "NULL",
    "candidate_index": "NULL",
    "setup_definition_id": "NULL",
    "setup_label": "NULL",
    "source_research_run_id": "NULL",
    "source_research_result_id": "NULL",
    "risk_policy_type": "json_extract_string(risk_policy_json, '$.type')",
    "exit_strategy": "'fixed_target'",
    "exit_label": "NULL",
    "exit_policy_id": "NULL",
    "exit_json": "NULL",
    "be_arm_r": "NULL",
    "trail_arm_r": "NULL",
    "trail_mode": "NULL",
    "trail_distance_r": "NULL",
    "lock_arm_r": "NULL",
    "lock_r": "NULL",
    "replay_mix_json": "CAST(NULL AS VARCHAR)",
}


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def init_automation_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Create the additive tables idempotently and add any version-2 column a version-1 table lacks."""
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {RUNS_TABLE} (
            run_id VARCHAR PRIMARY KEY,
            status VARCHAR NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            runtime_seconds DOUBLE,
            run_type VARCHAR NOT NULL,
            engine_version VARCHAR NOT NULL,
            simulator_version VARCHAR NOT NULL,
            replay_version VARCHAR NOT NULL,
            setup_definition_id VARCHAR NOT NULL,
            total_configurations INTEGER NOT NULL,
            completed_configurations INTEGER NOT NULL,
            config_json VARCHAR NOT NULL,
            search_space_json VARCHAR NOT NULL,
            metadata_json VARCHAR NOT NULL
        )
    """)
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {RESULTS_TABLE} (
            run_id VARCHAR NOT NULL,
            result_id VARCHAR NOT NULL,
            config_index INTEGER NOT NULL,
            target_r DOUBLE NOT NULL,
            direction VARCHAR NOT NULL,
            risk_policy_id VARCHAR NOT NULL,
            risk_policy_json VARCHAR NOT NULL,
            risk_policy_label VARCHAR NOT NULL,
            dll_usd DOUBLE,
            one_trade_per_session BOOLEAN NOT NULL,
            minimum_trading_days INTEGER NOT NULL,
            frozen_rulebook_json VARCHAR NOT NULL,
            discovery_pass_pct DOUBLE,
            discovery_fail_pct DOUBLE,
            discovery_expire_pct DOUBLE,
            confirmation_pass_pct DOUBLE,
            confirmation_fail_pct DOUBLE,
            confirmation_expire_pct DOUBLE,
            discovery_metrics_json VARCHAR NOT NULL,
            confirmation_metrics_json VARCHAR NOT NULL,
            PRIMARY KEY (run_id, result_id)
        )
    """)
    for table, columns in ((RUNS_TABLE, RUN_V2_COLUMNS), (RESULTS_TABLE, RESULT_V2_COLUMNS)):
        present = _columns(con, table)
        for name, kind in columns.items():
            if name not in present:
                con.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {name} {kind}")


def _columns(con: duckdb.DuckDBPyConnection, table: str) -> set[str]:
    rows = con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema = 'main' AND table_name = ?", [table]
    ).fetchall()
    return {r[0] for r in rows}


def _stored(con: duckdb.DuckDBPyConnection) -> bool:
    """Check if tables exist without side effects."""
    return table_exists(con, RUNS_TABLE) and table_exists(con, RESULTS_TABLE)


def run_exists(con: duckdb.DuckDBPyConnection, run_id: str) -> bool:
    if not _stored(con):
        return False
    return bool(con.execute(f"SELECT count(*) FROM {RUNS_TABLE} WHERE run_id = ?", [run_id]).fetchone()[0])


def _data_id(con: duckdb.DuckDBPyConnection, run_id: str) -> str:
    """The id the run's result rows are stored under (its own id unless a forced re-run staged them elsewhere)."""
    if "data_run_id" not in _columns(con, RUNS_TABLE):
        return run_id
    row = con.execute(f"SELECT data_run_id FROM {RUNS_TABLE} WHERE run_id = ?", [run_id]).fetchone()
    return row[0] if row and row[0] else run_id


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


_RESULT_INSERT_COLUMNS = (
    "run_id", "result_id", "config_index", "target_r", "direction", "risk_policy_id", "risk_policy_json",
    "risk_policy_label", "dll_usd", "one_trade_per_session", "minimum_trading_days", "frozen_rulebook_json",
    "discovery_pass_pct", "discovery_fail_pct", "discovery_expire_pct",
    "confirmation_pass_pct", "confirmation_fail_pct", "confirmation_expire_pct",
    "discovery_metrics_json", "confirmation_metrics_json",
    *RESULT_V2_COLUMNS,
)
_INSERT_RESULT_SQL = (
    f"INSERT INTO {RESULTS_TABLE} ({', '.join(_RESULT_INSERT_COLUMNS)}) VALUES ({', '.join(['?'] * len(_RESULT_INSERT_COLUMNS))})"
)
_MOVABLE = tuple(c for c in _RESULT_INSERT_COLUMNS if c != "run_id")


def _result_values(run_id: str, row: Mapping[str, Any]) -> list[Any]:
    d_pct = (row.get("discovery_metrics") or {}).get("pct", {})
    c_pct = (row.get("confirmation_metrics") or {}).get("pct", {})
    risk = row["risk_policy"]
    exit_info = row.get("exit") or {}
    strategy = exit_info.get("strategy") or "fixed_target"
    return [
        run_id,
        row["result_id"],
        int(row["config_index"]),
        float(row["target_r"]),
        str(row["direction"]),
        str(risk["id"]),
        _json(risk),
        str(risk.get("label") or risk.get("name")),
        row["dll_usd"],
        bool(row["one_trade_per_session"]),
        int(row["minimum_trading_days"]),
        _json(row["frozen_rulebook"]),
        d_pct.get("PASSED"), d_pct.get("FAILED"), d_pct.get("EXPIRED"),
        c_pct.get("PASSED"), c_pct.get("FAILED"), c_pct.get("EXPIRED"),
        _json(row["discovery_metrics"]),
        _json(row["confirmation_metrics"]),
        row.get("candidate_key"),
        row.get("candidate_index"),
        row.get("setup_definition_id"),
        row.get("setup_label"),
        row.get("source_research_run_id"),
        row.get("source_research_result_id"),
        str(risk.get("type")),
        strategy,
        exit_info.get("label") or "Fixed target",
        exit_info.get("policy_id"),
        _json({k: v for k, v in exit_info.items() if k not in ("policy_id", "strategy_label", "label")}) if exit_info else None,
        exit_info.get("be_arm_r"),
        exit_info.get("trail_arm_r"),
        exit_info.get("trail_mode"),
        exit_info.get("trail_distance_r"),
        exit_info.get("lock_arm_r"),
        exit_info.get("lock_r"),
        _json(row["replay_mix"]) if row.get("replay_mix") is not None else None,
    ]


class RunWriter:
    """Writes one run incrementally and atomically (a run is visible only once :meth:`commit` has succeeded).

    A NEW run's rows are written under its own id before its run record exists (readers find runs through the run record, so
    the rows are invisible until commit).  A FORCED re-run of an existing run writes under a staging id; at commit ONE
    transaction deletes the superseded run and its rows and inserts the new run record pointing at the staging rows
    (``data_run_id``), so nothing is ever moved or half-replaced: until that transaction commits the saved run is untouched, and
    if it fails the saved run is still there.  :meth:`abort` removes whatever this attempt wrote.
    """

    def __init__(self, con: duckdb.DuckDBPyConnection, run_id: str, *, replace: bool = False) -> None:
        init_automation_tables(con)
        self.con = con
        self.run_id = run_id
        existing = run_exists(con, run_id)
        if existing and not replace:
            raise ValueError(f"Automation run '{run_id}' already exists")
        self.replace = existing and replace
        self.write_id = f"{run_id}~staging-{uuid.uuid4().hex[:8]}" if self.replace else run_id
        self.rows_written = 0
        # Leftovers of an attempt that crashed: rows nothing points at.
        con.execute(f"DELETE FROM {RESULTS_TABLE} WHERE run_id = ?", [self.write_id])
        con.execute(
            f"DELETE FROM {RESULTS_TABLE} WHERE run_id LIKE ? AND run_id NOT IN "
            f"(SELECT data_run_id FROM {RUNS_TABLE} WHERE data_run_id IS NOT NULL)",
            [f"{run_id}~staging-%"],
        )

    def append(self, rows: Sequence[Mapping[str, Any]]) -> None:
        for start in range(0, len(rows), WRITE_CHUNK):
            chunk = [_result_values(self.write_id, row) for row in rows[start:start + WRITE_CHUNK]]
            self.con.execute("BEGIN TRANSACTION")
            try:
                self.con.executemany(_INSERT_RESULT_SQL, chunk)
                self.con.execute("COMMIT")
            except Exception:
                self._rollback()
                raise
        self.rows_written += len(rows)

    def commit(self, run_result: Any, *, runtime_seconds: float) -> None:
        config, meta = run_result.config, run_result.metadata
        candidates = config.candidates
        setups = sorted({c.setup_definition_id for c in candidates})
        run_row = [
            self.run_id, "COMPLETE", datetime.now(timezone.utc).isoformat(), float(runtime_seconds),
            meta.get("run_type", "deployment_search"), meta.get("engine_version", "automation-v2"),
            meta.get("simulator_version", "2"), meta.get("replay_version", "v1"),
            setups[0] if len(setups) == 1 else "(multiple setups)",
            self.rows_written, self.rows_written, _json(config.canonical()),
            _json({"exit_space": config.exit_space.to_dict(), "account_space": config.canonical()["account_space"],
                   "size": config.size()}),
            _json(meta),
            int(meta.get("automation_version", 2)), len(candidates), config.source.mode, config.source.research_run_id,
            self.write_id if self.replace else None,
        ]
        run_sql = (
            f"INSERT INTO {RUNS_TABLE} (run_id, status, created_at, runtime_seconds, run_type, engine_version, "
            "simulator_version, replay_version, setup_definition_id, total_configurations, completed_configurations, "
            "config_json, search_space_json, metadata_json, automation_version, candidate_count, source_mode, "
            "source_research_run_id, data_run_id) VALUES (" + ", ".join(["?"] * 19) + ")"
        )
        statements: list[tuple[str, Sequence[Any]]] = []
        if self.replace:
            superseded = _data_id(self.con, self.run_id)
            statements += [
                (f"DELETE FROM {RESULTS_TABLE} WHERE run_id = ?", [superseded]),
                (f"DELETE FROM {RUNS_TABLE} WHERE run_id = ?", [self.run_id]),
            ]
        statements.append((run_sql, run_row))
        self._transaction(statements)

    def abort(self) -> None:
        try:
            self.con.execute(f"DELETE FROM {RESULTS_TABLE} WHERE run_id = ?", [self.write_id])
        except Exception:  # pragma: no cover - best effort cleanup
            pass

    def _transaction(self, statements: Sequence[tuple[str, Sequence[Any]]]) -> None:
        self.con.execute("BEGIN TRANSACTION")
        try:
            for sql, params in statements:
                self.con.execute(sql, list(params))
            self.con.execute("COMMIT")
        except Exception:
            self._rollback()
            raise

    def _rollback(self) -> None:
        try:
            self.con.execute("ROLLBACK")
        except Exception:  # pragma: no cover
            pass


def save_run(
    con: duckdb.DuckDBPyConnection,
    run_result: Any,
    *,
    runtime_seconds: float,
    replace: bool = False,
) -> None:
    """Persist a run whose rows are in memory (the synchronous / test path); same semantics as :class:`RunWriter`."""
    writer = RunWriter(con, run_result.run_id, replace=replace)
    try:
        writer.append(run_result.rows)
        writer.commit(run_result, runtime_seconds=runtime_seconds)
    except Exception:
        writer.abort()
        raise


def delete_run(con: duckdb.DuckDBPyConnection, run_id: str) -> None:
    if not _stored(con):
        return
    data_id = _data_id(con, run_id)
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(f"DELETE FROM {RESULTS_TABLE} WHERE run_id IN (?, ?)", [run_id, data_id])
        con.execute(f"DELETE FROM {RUNS_TABLE} WHERE run_id = ?", [run_id])
        con.execute("COMMIT")
    except Exception:
        try:
            con.execute("ROLLBACK")
        except Exception:
            pass
        raise


# ---------------------------------------------------------------------------
# Reading runs
# ---------------------------------------------------------------------------


def _run_columns_sql(cols: set[str]) -> str:
    base = ("run_id, status, created_at, runtime_seconds, run_type, engine_version, simulator_version, replay_version, "
            "setup_definition_id, total_configurations, completed_configurations, config_json, search_space_json, metadata_json")
    extra = ", ".join(c if c in cols else f"NULL AS {c}" for c in RUN_V2_COLUMNS)
    return f"{base}, {extra}"


def _run_dict(r: Sequence[Any]) -> dict[str, Any]:
    config = json.loads(r[11])
    return {
        "run_id": r[0],
        "status": r[1],
        "created_at": r[2].astimezone(timezone.utc).isoformat() if r[2] else None,
        "runtime_seconds": r[3],
        "run_type": r[4],
        "engine_version": r[5],
        "simulator_version": r[6],
        "replay_version": r[7],
        "setup_definition_id": r[8],
        "total_configurations": r[9],
        "completed_configurations": r[10],
        "config": config,
        "search_space": json.loads(r[12]),
        "metadata": json.loads(r[13]),
        # Version 1 rows predate these columns: they are one-setup runs.
        "automation_version": int(r[14]) if r[14] is not None else int(config.get("automation_version") or 1),
        "candidate_count": int(r[15]) if r[15] is not None else 1,
        "source_mode": r[16],
        "source_research_run_id": r[17],
    }
    # r[18] is data_run_id: storage detail, not part of the run's identity.


def list_runs(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    if not _stored(con):
        return []
    rows = con.execute(
        f"SELECT {_run_columns_sql(_columns(con, RUNS_TABLE))} FROM {RUNS_TABLE} ORDER BY created_at DESC"
    ).fetchall()
    return [_run_dict(r) for r in rows]


def get_run(con: duckdb.DuckDBPyConnection, run_id: str) -> dict[str, Any] | None:
    if not _stored(con):
        return None
    row = con.execute(
        f"SELECT {_run_columns_sql(_columns(con, RUNS_TABLE))} FROM {RUNS_TABLE} WHERE run_id = ?", [run_id]
    ).fetchone()
    return _run_dict(row) if row else None


# ---------------------------------------------------------------------------
# Reading results: server-side filter / sort / pagination / grouping
# ---------------------------------------------------------------------------


class _Cols:
    """Column expressions that mean the same thing for version-1 tables (which lack the version-2 columns)."""

    def __init__(self, present: set[str]) -> None:
        self.present = present

    def expr(self, name: str) -> str:
        if name in self.present:
            if name == "risk_policy_type":
                return "COALESCE(risk_policy_type, json_extract_string(risk_policy_json, '$.type'))"
            if name == "exit_strategy":
                return "COALESCE(exit_strategy, 'fixed_target')"
            return name
        return _V1_DEFAULTS.get(name, "NULL")

    def select(self, name: str) -> str:
        e = self.expr(name)
        return e if e == name else f"{e} AS {name}"


_FLOAT_FILTERS = ("target_r", "be_arm_r", "trail_arm_r", "trail_distance_r", "lock_arm_r", "lock_r")
_TEXT_FILTERS = {"candidate_key": "candidate_key", "setup_definition_id": "setup_definition_id", "direction": "direction",
                 "risk_type": "risk_policy_type", "risk_policy_id": "risk_policy_id", "exit_strategy": "exit_strategy",
                 "trail_mode": "trail_mode"}
# Provenance filters: a candidate may have come from several Research runs / results, and a result matches ANY of them.
_SOURCE_RUN_FILTER, _SOURCE_RESULT_FILTER = "source_run", "source_result"
_SOURCE_FILTER_ALIASES = {"source_research_run_id": _SOURCE_RUN_FILTER, "source_research_result_id": _SOURCE_RESULT_FILTER}


def _truthy(value: Any) -> bool:
    return value is True or str(value).strip().lower() in ("true", "1", "on", "yes")


def run_provenance(con: duckdb.DuckDBPyConnection, run_id: str) -> dict[str, list[dict[str, Any]]]:
    """``candidate_key -> every Research (run, result) it came from``, read from the run's FROZEN candidates (any run version)."""
    if not _stored(con):
        return {}
    row = con.execute(f"SELECT config_json FROM {RUNS_TABLE} WHERE run_id = ?", [run_id]).fetchone()
    config = json.loads(row[0]) if row else {}
    return {candidate_key_from_canonical(c): provenance_from_canonical(c) for c in (config.get("candidates") or [])}


def _source_filter_keys(
    con: duckdb.DuckDBPyConnection, run_id: str, filters: Mapping[str, Any] | None,
) -> Optional[list[str]]:
    """The candidate keys that satisfy the source-run / source-result filters (``None`` when neither filter is set)."""
    f = {_SOURCE_FILTER_ALIASES.get(k, k): v for k, v in (filters or {}).items() if v not in (None, "")}
    runs, results = f.get(_SOURCE_RUN_FILTER), f.get(_SOURCE_RESULT_FILTER)
    if runs is None and results is None:
        return None
    keys = []
    for key, sources in run_provenance(con, run_id).items():
        if runs is not None and not any(s["research_run_id"] == str(runs) for s in sources):
            continue
        if results is not None and not any(s["research_result_id"] == str(results) for s in sources):
            continue
        keys.append(key)
    return sorted(keys)


def _where(cols: _Cols, run_id: str, filters: Mapping[str, Any] | None,
           candidate_keys: Optional[Sequence[str]] = None) -> tuple[str, list[Any]]:
    clauses = ["run_id = ?"]
    params: list[Any] = [run_id]
    if candidate_keys is not None:
        if candidate_keys:
            clauses.append(f"list_contains(?, {cols.expr('candidate_key')})")
            params.append(list(candidate_keys))
        else:
            clauses.append("1 = 0")
    f = {k: v for k, v in (filters or {}).items() if v is not None and v != ""}
    for key in _FLOAT_FILTERS:
        if key in f:
            clauses.append(f"abs({cols.expr(key)} - ?) < 0.0001")
            params.append(float(f[key]))
    for key, column in _TEXT_FILTERS.items():
        if key in f:
            clauses.append(f"{cols.expr(column)} = ?")
            params.append(str(f[key]).lower() if key in ("direction", "trail_mode", "exit_strategy") else str(f[key]))
    if "one_trade_per_session" in f:
        clauses.append("one_trade_per_session = ?")
        params.append(_truthy(f["one_trade_per_session"]))
    if "minimum_trading_days" in f:
        clauses.append("minimum_trading_days = ?")
        params.append(int(f["minimum_trading_days"]))
    if "dll" in f:
        raw = str(f["dll"]).strip().lower()
        if raw in ("off", "none", "null"):
            clauses.append("dll_usd IS NULL")
        else:
            clauses.append("abs(dll_usd - ?) < 0.01")
            params.append(float(raw))
    if "min_discovery_pass" in f:
        clauses.append("discovery_pass_pct >= ?")
        params.append(float(f["min_discovery_pass"]))
    if "min_confirmation_pass" in f:
        clauses.append("confirmation_pass_pct >= ?")
        params.append(float(f["min_confirmation_pass"]))
    if "q" in f:
        clauses.append(f"lower(COALESCE({cols.expr('setup_label')}, '')) LIKE ?")
        params.append(f"%{str(f['q']).strip().lower()}%")
    return " AND ".join(clauses), params


def _order(cols: _Cols, sort_by: str, sort_desc: bool) -> str:
    column = SORT_COLUMNS.get(sort_by, DEFAULT_SORT)
    direction = "DESC NULLS LAST" if sort_desc else "ASC NULLS FIRST"
    return f"ORDER BY {cols.expr(column)} {direction}, config_index ASC"


_SUMMARY_FIELDS = (
    "result_id", "config_index", "candidate_key", "setup_definition_id", "setup_label", "source_research_run_id",
    "source_research_result_id", "direction", "risk_policy_id", "risk_policy_label", "risk_policy_type", "target_r",
    "exit_strategy", "exit_label", "exit_policy_id", "be_arm_r", "trail_arm_r", "trail_mode", "trail_distance_r",
    "lock_arm_r", "lock_r", "dll_usd", "one_trade_per_session", "minimum_trading_days",
    "discovery_pass_pct", "discovery_fail_pct", "discovery_expire_pct",
    "confirmation_pass_pct", "confirmation_fail_pct", "confirmation_expire_pct",
)
_FULL_FIELDS = _SUMMARY_FIELDS + ("risk_policy_json", "frozen_rulebook_json", "exit_json", "discovery_metrics_json",
                                  "confirmation_metrics_json", "replay_mix_json")


def _clamp_page(page: Any, page_size: Any) -> tuple[int, int]:
    size = DEFAULT_PAGE_SIZE if page_size in (None, "") else max(1, min(int(page_size), MAX_PAGE_SIZE))
    number = 1 if page in (None, "") else max(1, int(page))
    return number, size


def list_results(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    *,
    sort_by: str = DEFAULT_SORT,
    sort_desc: bool = True,
    filters: Mapping[str, Any] | None = None,
    limit: int | None = None,
    offset: int | None = None,
    page: int | None = None,
    page_size: int | None = None,
    summary_only: bool = False,
) -> dict[str, Any]:
    """Result rows of one run, filtered, sorted and paged on the server.

    ``page`` / ``page_size`` (``page_size`` at most 200) or the lower-level ``limit`` / ``offset``.  ``summary_only`` returns what
    a results table shows (identity, deployment, the two periods' pass / fail / expire, median days to pass and median drawdown)
    instead of each row's full metrics, risk policy and rulebook (~15 KB per row); one result's full record is :func:`get_result`.
    """
    if not _stored(con):
        return {"total_count": 0, "filtered_count": 0, "page": 1, "page_size": DEFAULT_PAGE_SIZE, "page_count": 0, "rows": []}

    cols = _Cols(_columns(con, RESULTS_TABLE))
    where, params = _where(cols, _data_id(con, run_id), filters, _source_filter_keys(con, run_id, filters))
    total = con.execute(f"SELECT count(*) FROM {RESULTS_TABLE} WHERE run_id = ?", [params[0]]).fetchone()[0]
    filtered = con.execute(f"SELECT count(*) FROM {RESULTS_TABLE} WHERE {where}", params).fetchone()[0]

    paged = page is not None or page_size is not None
    if paged:
        number, size = _clamp_page(page, page_size)
        limit, offset = size, (number - 1) * size
    else:
        number, size = 1, int(limit) if limit is not None else max(filtered, 1)
    limit_sql = f" LIMIT {int(limit)} OFFSET {int(offset or 0)}" if limit is not None else ""
    order_sql = _order(cols, sort_by, sort_desc) + limit_sql
    envelope = {
        "total_count": total, "filtered_count": filtered, "page": number, "page_size": size,
        "page_count": (filtered + size - 1) // size if size else 0,
    }

    if summary_only:
        select = ", ".join(cols.select(c) for c in _SUMMARY_FIELDS)
        select += (", TRY_CAST(json_extract_string(discovery_metrics_json, '$.pass_days.median') AS DOUBLE) AS discovery_median_pass_days"
                   ", TRY_CAST(json_extract_string(discovery_metrics_json, '$.max_drawdown_usd.median') AS DOUBLE) "
                   "AS discovery_median_drawdown_usd"
                   f", TRY_CAST(json_extract_string({cols.expr('replay_mix_json')}, '$.ambiguous_pct') AS DOUBLE) AS ambiguous_pct")
        cursor = con.execute(f"SELECT {select} FROM {RESULTS_TABLE} WHERE {where} {order_sql}", params)
        names = [d[0] for d in cursor.description]
        rows = [dict(zip(names, row)) for row in cursor.fetchall()]
        provenance = run_provenance(con, run_id)
        for row in rows:                                  # every Research source of the row's candidate (a pooled one may have several)
            row["sources"] = provenance.get(row.get("candidate_key"), [])
            row["source_count"] = len(row["sources"])
        return {**envelope, "rows": rows}

    select = ", ".join(cols.select(c) for c in _FULL_FIELDS)
    cursor = con.execute(f"SELECT {select} FROM {RESULTS_TABLE} WHERE {where} {order_sql}", params)
    names = [d[0] for d in cursor.description]
    return {**envelope, "rows": [_full_result(dict(zip(names, row))) for row in cursor.fetchall()]}


def _full_result(r: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in r.items() if not k.endswith("_json")}
    out["risk_policy"] = json.loads(r["risk_policy_json"])
    out["frozen_rulebook"] = json.loads(r["frozen_rulebook_json"])
    out["exit"] = json.loads(r["exit_json"]) if r.get("exit_json") else {"strategy": "fixed_target"}
    out["discovery_metrics"] = json.loads(r["discovery_metrics_json"])
    out["confirmation_metrics"] = json.loads(r["confirmation_metrics_json"])
    out["replay_mix"] = json.loads(r["replay_mix_json"]) if r.get("replay_mix_json") else None
    return out


def get_result(con: duckdb.DuckDBPyConnection, run_id: str, result_id: str) -> dict[str, Any] | None:
    if not _stored(con):
        return None
    cols = _Cols(_columns(con, RESULTS_TABLE))
    select = ", ".join(cols.select(c) for c in _FULL_FIELDS)
    cursor = con.execute(f"SELECT {select} FROM {RESULTS_TABLE} WHERE run_id = ? AND result_id = ?", [_data_id(con, run_id), result_id])
    row = cursor.fetchone()
    if not row:
        return None
    names = [d[0] for d in cursor.description]
    result = _full_result(dict(zip(names, row)))
    result["run_id"] = run_id
    return result


def list_candidate_groups(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    *,
    filters: Mapping[str, Any] | None = None,
    sort_by: str = "highest_discovery_pass_pct",
    sort_desc: bool = True,
    page: int | None = None,
    page_size: int | None = None,
) -> dict[str, Any]:
    """One row per Research candidate: its configuration count and its highest Discovery pass rate WITHIN that candidate.

    "Highest within this candidate" is a ranking over what was searched, never a verdict; Confirmation is shown beside it as
    evaluation only.  Version-1 runs (one candidate) come back as a single group.
    """
    if not _stored(con):
        return {"total_count": 0, "page": 1, "page_size": DEFAULT_PAGE_SIZE, "page_count": 0, "rows": []}
    cols = _Cols(_columns(con, RESULTS_TABLE))
    where, params = _where(cols, _data_id(con, run_id), filters, _source_filter_keys(con, run_id, filters))
    key = f"COALESCE({cols.expr('candidate_key')}, '(single candidate)')"
    number, size = _clamp_page(page, page_size)
    order = {"highest_discovery_pass_pct": "highest_discovery_pass_pct", "configurations": "configurations",
             "setup_label": "setup_label"}.get(sort_by, "highest_discovery_pass_pct")
    direction = "DESC NULLS LAST" if sort_desc else "ASC NULLS FIRST"
    sql = f"""
        WITH f AS (
            SELECT {key} AS gk, {cols.expr('setup_label')} AS setup_label, direction, risk_policy_label,
                   {cols.expr('source_research_result_id')} AS source_research_result_id, result_id, config_index,
                   discovery_pass_pct, confirmation_pass_pct,
                   ROW_NUMBER() OVER (PARTITION BY {key}
                                      ORDER BY discovery_pass_pct DESC NULLS LAST, config_index ASC) AS rn
            FROM {RESULTS_TABLE} WHERE {where}
        )
        SELECT gk AS candidate_key, any_value(setup_label) AS setup_label, any_value(direction) AS direction,
               any_value(risk_policy_label) AS risk_policy_label,
               any_value(source_research_result_id) AS source_research_result_id,
               count(*) AS configurations,
               max(discovery_pass_pct) AS highest_discovery_pass_pct,
               max(CASE WHEN rn = 1 THEN result_id END) AS highest_result_id,
               max(CASE WHEN rn = 1 THEN confirmation_pass_pct END) AS highest_confirmation_pass_pct
        FROM f GROUP BY gk
        ORDER BY {order} {direction}, candidate_key
    """
    all_rows = con.execute(sql, params).fetchall()
    names = ["candidate_key", "setup_label", "direction", "risk_policy_label", "source_research_result_id", "configurations",
             "highest_discovery_pass_pct", "highest_result_id", "highest_confirmation_pass_pct"]
    window = all_rows[(number - 1) * size: number * size]
    provenance = run_provenance(con, run_id)
    rows = []
    for r in window:
        row = dict(zip(names, r))
        sources = provenance.get(row["candidate_key"], [])
        row["source_count"] = len(sources)
        row["sources"] = sources
        row["source_run_ids"] = sorted({s["research_run_id"] for s in sources})
        rows.append(row)
    return {"total_count": len(all_rows), "page": number, "page_size": size,
            "page_count": (len(all_rows) + size - 1) // size, "rows": rows}


def list_source_run_groups(
    con: duckdb.DuckDBPyConnection, run_id: str, *, filters: Mapping[str, Any] | None = None, sort_desc: bool = True,
    page: int | None = None, page_size: int | None = None,
) -> dict[str, Any]:
    """One row per source Research run: its candidates, their configurations and the highest Discovery pass rate among them.

    A PRESENTATION over provenance, never a second copy of anything: a candidate found by three runs is counted in each of the
    three groups, while the Automation result rows underneath stay one per (candidate, deployment).  So the groups' configuration
    counts overlap by design and do not add up to the run's total.  Ranking within a group is Discovery; Confirmation is shown
    beside it as evaluation only.
    """
    if not _stored(con):
        return {"total_count": 0, "page": 1, "page_size": DEFAULT_PAGE_SIZE, "page_count": 0, "rows": [], "overlapping": True}
    cols = _Cols(_columns(con, RESULTS_TABLE))
    where, params = _where(cols, _data_id(con, run_id), filters, _source_filter_keys(con, run_id, filters))
    key = f"COALESCE({cols.expr('candidate_key')}, '(single candidate)')"
    rows = con.execute(f"""
        WITH f AS (
            SELECT {key} AS gk, result_id, config_index, discovery_pass_pct, confirmation_pass_pct,
                   ROW_NUMBER() OVER (PARTITION BY {key} ORDER BY discovery_pass_pct DESC NULLS LAST, config_index ASC) AS rn
            FROM {RESULTS_TABLE} WHERE {where}
        )
        SELECT gk, count(*), max(discovery_pass_pct), max(CASE WHEN rn = 1 THEN result_id END),
               max(CASE WHEN rn = 1 THEN confirmation_pass_pct END)
        FROM f GROUP BY gk""", params).fetchall()
    provenance = run_provenance(con, run_id)
    by_run: dict[str, dict[str, Any]] = {}
    for gk, configs, best, best_id, best_conf in rows:
        for run in sorted({s["research_run_id"] for s in provenance.get(gk, [])}):
            group = by_run.setdefault(run, {"research_run_id": run, "candidates": 0, "configurations": 0,
                                            "highest_discovery_pass_pct": None, "highest_result_id": None,
                                            "highest_confirmation_pass_pct": None})
            group["candidates"] += 1
            group["configurations"] += configs
            if best is not None and (group["highest_discovery_pass_pct"] is None or best > group["highest_discovery_pass_pct"]):
                group["highest_discovery_pass_pct"], group["highest_result_id"] = best, best_id
                group["highest_confirmation_pass_pct"] = best_conf
    ordered = sorted(by_run.values(), key=lambda g: (-(g["highest_discovery_pass_pct"] or -1.0) if sort_desc
                                                      else (g["highest_discovery_pass_pct"] or -1.0), g["research_run_id"]))
    number, size = _clamp_page(page, page_size)
    window = ordered[(number - 1) * size: number * size]
    return {"total_count": len(ordered), "page": number, "page_size": size, "page_count": (len(ordered) + size - 1) // size,
            "rows": window, "overlapping": True}


def facets(con: duckdb.DuckDBPyConnection, run_id: str) -> dict[str, Any]:
    """The distinct values of every filterable dimension of a run (cheap; drives the filter controls)."""
    if not _stored(con):
        return {}
    cols = _Cols(_columns(con, RESULTS_TABLE))
    run_id_requested = run_id
    run_id = _data_id(con, run_id)

    def distinct(name: str, expr: str | None = None, order: str | None = None) -> list[Any]:
        e = expr or cols.expr(name)
        rows = con.execute(
            f"SELECT DISTINCT {e} AS v FROM {RESULTS_TABLE} WHERE run_id = ? AND {e} IS NOT NULL ORDER BY {order or 'v'}", [run_id]
        ).fetchall()
        return [r[0] for r in rows]

    candidates = con.execute(
        f"SELECT COALESCE({cols.expr('candidate_key')}, '(single candidate)') AS k, any_value({cols.expr('setup_label')}), "
        f"any_value(direction), any_value(risk_policy_label), any_value({cols.expr('source_research_result_id')}), count(*) "
        f"FROM {RESULTS_TABLE} WHERE run_id = ? GROUP BY 1 ORDER BY 2, 3, 4", [run_id]).fetchall()
    provenance = run_provenance(con, run_id_requested)
    risk_policies = con.execute(
        f"SELECT risk_policy_id, any_value(risk_policy_label) FROM {RESULTS_TABLE} WHERE run_id = ? GROUP BY 1 ORDER BY 2, 1",
        [run_id]).fetchall()
    source_runs: dict[str, dict[str, Any]] = {}
    for sources in provenance.values():
        for research_run in {s["research_run_id"] for s in sources}:
            source_runs.setdefault(research_run, {"research_run_id": research_run, "candidates": 0})["candidates"] += 1
    return {
        "candidates": [{"candidate_key": c[0], "setup_label": c[1], "direction": c[2], "risk_policy_label": c[3],
                        "source_research_result_id": c[4], "configurations": c[5],
                        "source_count": len(provenance.get(c[0], [])),
                        "source_run_ids": sorted({s["research_run_id"] for s in provenance.get(c[0], [])})} for c in candidates],
        "source_runs": [source_runs[k] for k in sorted(source_runs)],
        "risk_policies": [{"risk_policy_id": r[0], "label": r[1]} for r in risk_policies],
        "setups": distinct("setup_definition_id"),
        "directions": distinct("direction"),
        "risk_types": distinct("risk_policy_type"),
        "exit_strategies": distinct("exit_strategy"),
        "target_rs": distinct("target_r"),
        "be_arm_rs": distinct("be_arm_r"),
        "trail_arm_rs": distinct("trail_arm_r"),
        "trail_modes": distinct("trail_mode"),
        "trail_distance_rs": distinct("trail_distance_r"),
        "lock_arm_rs": distinct("lock_arm_r"),
        "lock_rs": distinct("lock_r"),
        "dlls_usd": [r[0] for r in con.execute(
            f"SELECT DISTINCT dll_usd FROM {RESULTS_TABLE} WHERE run_id = ? ORDER BY dll_usd NULLS FIRST", [run_id]).fetchall()],
        "one_trade_per_session": distinct("one_trade_per_session"),
        "min_trading_days": distinct("minimum_trading_days"),
    }


# ---------------------------------------------------------------------------
# A run's frozen candidates (paged: a pooled run can hold thousands)
# ---------------------------------------------------------------------------

RUN_PREVIEW_LIMIT = 200


def list_frozen_candidates(
    con: duckdb.DuckDBPyConnection, run_id: str, *, page: int | None = None, page_size: int | None = None,
    source_run: str | None = None, q: str | None = None,
) -> dict[str, Any]:
    """The candidates a run froze, one page at a time, with every Research source of each (read from the frozen config)."""
    run = get_run(con, run_id)
    if run is None:
        return {"total_count": 0, "filtered_count": 0, "page": 1, "page_size": DEFAULT_PAGE_SIZE, "page_count": 0, "rows": []}
    config_candidates = (run["config"] or {}).get("candidates") or []
    described = {c.get("candidate_key"): c for c in (run["metadata"] or {}).get("candidates") or []}
    rows = []
    for item in config_candidates:
        key = candidate_key_from_canonical(item)
        info = described.get(key) or {}
        sources = provenance_from_canonical(item)
        rows.append({
            "candidate_key": key, "setup_definition_id": item.get("setup_definition_id"),
            "setup_label": info.get("setup_label") or info.get("setup_name") or item.get("setup_definition_id"),
            "direction": item.get("direction"), "risk_policy_label": (info.get("risk_policy") or {}).get("label"),
            "risk_policy": item.get("risk_policy"), "matching_count": info.get("matching_count"),
            "source_research_run_id": item.get("source_research_run_id"),
            "source_research_result_id": item.get("source_research_result_id"),
            "sources": sources, "source_count": len(sources),
            "source_run_ids": sorted({s["research_run_id"] for s in sources}),
        })
    if source_run:
        rows = [r for r in rows if source_run in r["source_run_ids"]]
    if q:
        needle = q.strip().lower()
        rows = [r for r in rows if needle in f"{r['setup_label']} {r['direction']} {r['risk_policy_label']} {r['candidate_key']}".lower()]
    number, size = _clamp_page(page, page_size)
    return {"total_count": len(config_candidates), "filtered_count": len(rows), "page": number, "page_size": size,
            "page_count": (len(rows) + size - 1) // size, "rows": rows[(number - 1) * size: number * size]}


def slim_run(run: dict[str, Any], limit: int = RUN_PREVIEW_LIMIT) -> dict[str, Any]:
    """A run record safe to send to the browser: a very large frozen candidate list / source list is cut to ``limit`` entries.

    The full lists stay stored with the run (``get_run``) and are paged by :func:`list_frozen_candidates`.  A run whose lists are
    within the limit is returned unchanged; a cut list is flagged with its true size so nothing is silently incomplete.
    """
    config, meta = run.get("config") or {}, run.get("metadata") or {}
    source = config.get("source") or {}
    big = (len(config.get("candidates") or []), len(meta.get("candidates") or []), len(source.get("requested_sources") or []),
           len(source.get("requested_result_ids") or []), len(source.get("duplicates") or []))
    if max(big) <= limit:
        return run
    out = {**run, "config": dict(config), "metadata": dict(meta), "truncated": {}}
    if "candidates" in config:
        out["config"]["candidates"] = config["candidates"][:limit]
    if "candidates" in meta:
        out["metadata"]["candidates"] = meta["candidates"][:limit]
    trimmed_source = dict(source)
    for name in ("requested_sources", "requested_result_ids", "duplicates"):
        if len(source.get(name) or []) > limit:
            trimmed_source[name] = source[name][:limit]
            out["truncated"][f"source.{name}"] = len(source[name])
    out["config"]["source"] = trimmed_source
    out["truncated"]["candidates"] = len(config.get("candidates") or [])
    out["candidates_truncated"] = True
    return out
