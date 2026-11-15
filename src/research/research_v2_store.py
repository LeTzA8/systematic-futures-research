"""Additive storage for Research V2 runs and their frozen results.

Two new tables; no existing table is read for writing or altered (setups, fixed_r_results, reverse_fixed_r_results,
setup_features, combination_* are untouched).  A run row holds the frozen configuration and the
run metadata (versions, search maths, retention rule, freeze hash, stage timings); a result row is one frozen
(setup, risk policy, direction) candidate with its screening, discovery and confirmation metrics.

``result_id`` is deterministic (run, canonical SetupDefinition, canonical RiskPolicy, direction).  Metrics that a
table sorts on are real columns; everything else stays in JSON so the result detail page can show the whole story.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Mapping, Sequence

import duckdb

from src.research.research_v2_engine import RunResult
from src.research.store_utils import table_exists

RUNS_TABLE = "research_v2_runs"
RESULTS_TABLE = "research_v2_results"

# sort key -> (SQL expression builder per period prefix, default direction).  Whitelisted: never client SQL.
SORT_KEYS = ("pass", "fail", "ratio", "median_days_to_pass", "support", "expire", "drawdown")
PERIODS = ("discovery", "confirmation")
_PREFIX = {"discovery": "d", "confirmation": "c"}


def init_research_v2_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {RUNS_TABLE} (
            run_id VARCHAR PRIMARY KEY,
            status VARCHAR NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            runtime_seconds DOUBLE,
            run_type VARCHAR NOT NULL,
            engine_version VARCHAR NOT NULL,
            registry_version VARCHAR NOT NULL,
            simulator_version VARCHAR NOT NULL,
            opportunity_universe VARCHAR NOT NULL,
            result_count INTEGER NOT NULL,
            frozen_sha256 VARCHAR,
            config_json VARCHAR NOT NULL,
            metadata_json VARCHAR NOT NULL
        )
    """)
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {RESULTS_TABLE} (
            run_id VARCHAR NOT NULL,
            result_id VARCHAR NOT NULL,
            setup_definition_id VARCHAR NOT NULL,
            predicate_ids_json VARCHAR NOT NULL,
            setup_label VARCHAR NOT NULL,
            aliases_json VARCHAR NOT NULL,
            depth INTEGER NOT NULL,
            is_baseline BOOLEAN NOT NULL,
            risk_policy_id VARCHAR NOT NULL,
            risk_json VARCHAR NOT NULL,
            risk_label VARCHAR NOT NULL,
            direction VARCHAR NOT NULL,
            discovery_support INTEGER NOT NULL,
            confirmation_support INTEGER NOT NULL,
            total_support INTEGER NOT NULL,
            screening_json VARCHAR NOT NULL,
            discovery_json VARCHAR NOT NULL,
            confirmation_json VARCHAR NOT NULL,
            d_pass DOUBLE, d_fail DOUBLE, d_expire DOUBLE, d_ratio DOUBLE, d_days DOUBLE, d_dd DOUBLE,
            c_pass DOUBLE, c_fail DOUBLE, c_expire DOUBLE, c_ratio DOUBLE, c_days DOUBLE, c_dd DOUBLE,
            pareto_discovery BOOLEAN NOT NULL,
            frozen_sha256 VARCHAR NOT NULL,
            PRIMARY KEY (run_id, result_id)
        )
    """)


def _stored(con: duckdb.DuckDBPyConnection) -> bool:
    """Whether any run was ever saved.  Reads treat a store that was never written as empty; only ``save_run`` creates it."""
    return table_exists(con, RUNS_TABLE) and table_exists(con, RESULTS_TABLE)


def run_exists(con: duckdb.DuckDBPyConnection, run_id: str) -> bool:
    if not _stored(con):
        return False
    return bool(con.execute(f"SELECT count(*) FROM {RUNS_TABLE} WHERE run_id = ?", [run_id]).fetchone()[0])


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _metric_columns(metrics: Mapping[str, Any]) -> list[Any]:
    return [metrics.get("pass_pct"), metrics.get("fail_pct"), metrics.get("expire_pct"), metrics.get("pass_fail_ratio"),
            metrics.get("median_days_to_pass"), metrics.get("median_max_drawdown_usd")]


def save_run(con: duckdb.DuckDBPyConnection, result: RunResult, *, runtime_seconds: float, replace: bool = False) -> None:
    """Persist one finished run and all its frozen results in a single transaction."""
    init_research_v2_tables(con)
    meta = result.metadata
    created_at = datetime.now(timezone.utc).isoformat()
    con.execute("BEGIN TRANSACTION")
    try:
        if replace:
            con.execute(f"DELETE FROM {RESULTS_TABLE} WHERE run_id = ?", [result.run_id])
            con.execute(f"DELETE FROM {RUNS_TABLE} WHERE run_id = ?", [result.run_id])
        con.execute(
            f"INSERT INTO {RUNS_TABLE} VALUES (?, 'COMPLETE', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [result.run_id, created_at, float(runtime_seconds), meta["run_type"], meta["engine_version"], meta["registry_version"],
             meta["prop_simulator_version"], meta["config"]["opportunity_universe"], len(result.rows),
             meta["freeze"]["sha256"], _json(meta["config"]), _json(meta)],
        )
        rows = []
        for row in result.rows:
            rows.append([
                row["run_id"], row["result_id"], row["setup_definition_id"], _json(row["predicate_ids"]), row["setup_label"],
                _json(row["aliases"]), row["depth"], row["is_baseline"], row["risk_policy_id"], _json(row["risk_policy"]),
                row["risk_policy"]["label"], row["direction"], row["discovery_support"], row["confirmation_support"],
                row["total_support"], _json(row["screening"]), _json(row["discovery"]), _json(row["confirmation"]),
                *_metric_columns(row["discovery"]), *_metric_columns(row["confirmation"]),
                row["pareto_discovery"], row["frozen_sha256"],
            ])
        if rows:
            con.executemany(f"INSERT INTO {RESULTS_TABLE} VALUES ({', '.join(['?'] * len(rows[0]))})", rows)
        con.execute("COMMIT")
    except Exception:
        try:
            con.execute("ROLLBACK")
        except duckdb.Error:
            pass
        raise


def _run_row(row: Sequence[Any]) -> dict[str, Any]:
    meta = json.loads(row[11])
    return {
        "run_id": row[0], "status": row[1], "created_at": row[2].astimezone(timezone.utc).isoformat() if row[2] else None,
        "runtime_seconds": row[3], "run_type": row[4], "engine_version": row[5], "registry_version": row[6],
        "simulator_version": row[7], "opportunity_universe": row[8], "result_count": row[9], "frozen_sha256": row[10],
        "metadata": meta, "config": meta.get("config"),
    }


_RUN_COLUMNS = ("run_id, status, created_at, runtime_seconds, run_type, engine_version, registry_version, simulator_version, "
                "opportunity_universe, result_count, frozen_sha256, metadata_json")


def list_runs(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    if not _stored(con):
        return []
    rows = con.execute(f"SELECT {_RUN_COLUMNS} FROM {RUNS_TABLE} ORDER BY created_at DESC, run_id").fetchall()
    out = []
    for row in rows:
        run = _run_row(row)
        meta = run.pop("metadata")
        run["summary"] = {
            "unique_setups": meta["search"]["unique_masks"], "pairs": meta["setup_risk_direction_pairs"],
            "survivors": meta["full_discovery"]["survivors"], "frozen": meta["freeze"]["candidates"],
            "risk_policies": meta["risk_policies"], "directions": meta["directions"],
            "target_r": meta["config"]["target_r"], "penalty_profile": meta["config"]["penalty_profile"],
            "discovery": meta["period"]["discovery"], "confirmation": meta["period"]["confirmation"],
            "min_support": meta["config"]["min_support"], "max_depth": meta["config"]["max_depth"],
        }
        run.pop("config", None)
        out.append(run)
    return out


def get_run(con: duckdb.DuckDBPyConnection, run_id: str) -> dict[str, Any] | None:
    if not _stored(con):
        return None
    row = con.execute(f"SELECT {_RUN_COLUMNS} FROM {RUNS_TABLE} WHERE run_id = ?", [run_id]).fetchone()
    return None if row is None else _run_row(row)


def _result_row(row: Sequence[Any], names: Sequence[str]) -> dict[str, Any]:
    data = dict(zip(names, row))
    return {
        "run_id": data["run_id"], "result_id": data["result_id"], "setup_definition_id": data["setup_definition_id"],
        "predicate_ids": json.loads(data["predicate_ids_json"]), "setup_label": data["setup_label"],
        "aliases": json.loads(data["aliases_json"]), "depth": data["depth"], "is_baseline": data["is_baseline"],
        "risk_policy_id": data["risk_policy_id"], "risk_policy": json.loads(data["risk_json"]), "direction": data["direction"],
        "discovery_support": data["discovery_support"], "confirmation_support": data["confirmation_support"],
        "total_support": data["total_support"], "screening": json.loads(data["screening_json"]),
        "discovery": json.loads(data["discovery_json"]), "confirmation": json.loads(data["confirmation_json"]),
        "pareto_discovery": data["pareto_discovery"], "frozen_sha256": data["frozen_sha256"],
    }


_SELECT = ("run_id, result_id, setup_definition_id, predicate_ids_json, setup_label, aliases_json, depth, is_baseline, "
           "risk_policy_id, risk_json, direction, discovery_support, confirmation_support, total_support, screening_json, "
           "discovery_json, confirmation_json, pareto_discovery, frozen_sha256")
_NAMES = tuple(name.strip() for name in _SELECT.split(","))


def _order_by(sort: str, period: str, descending: bool) -> str:
    if sort not in SORT_KEYS:
        raise ValueError(f"Unknown sort '{sort}'. Choose from: {', '.join(SORT_KEYS)}")
    if period not in PERIODS:
        raise ValueError(f"Unknown period '{period}'. Choose from: {', '.join(PERIODS)}")
    p = _PREFIX[period]
    direction = "DESC" if descending else "ASC"
    if sort == "ratio":
        # No failures and at least one pass is an infinite ratio: it ranks above any finite one.
        infinite = f"CASE WHEN {p}_fail = 0 AND {p}_pass > 0 THEN 1 ELSE 0 END"
        return f"{infinite} {direction}, {p}_ratio {direction} NULLS LAST"
    if sort == "support":
        column = "discovery_support" if period == "discovery" else "confirmation_support"
        return f"{column} {direction}"
    column = {"pass": f"{p}_pass", "fail": f"{p}_fail", "expire": f"{p}_expire", "drawdown": f"{p}_dd",
              "median_days_to_pass": f"{p}_days"}[sort]
    return f"{column} {direction} NULLS LAST"


def query_results(
    con: duckdb.DuckDBPyConnection, run_id: str, *, sort: str = "pass", period: str = "discovery", descending: bool | None = None,
    direction: str | None = None, pareto_only: bool = False, query: str | None = None, risk_policy_id: str | None = None,
    min_support: int | None = None, limit: int = 100, offset: int = 0,
) -> dict[str, Any]:
    """A page of a run's frozen results, sorted by a whitelisted metric.  Sorting is a view, not a verdict."""
    if descending is None:
        descending = sort not in ("fail", "median_days_to_pass", "drawdown", "expire")
    clauses, params = ["run_id = ?"], [run_id]
    if direction:
        clauses.append("direction = ?")
        params.append(direction)
    if pareto_only:
        clauses.append("pareto_discovery")
    if query:
        clauses.append("lower(setup_label) LIKE ?")
        params.append(f"%{query.strip().lower()}%")
    if risk_policy_id:
        clauses.append("risk_policy_id = ?")
        params.append(risk_policy_id)
    if min_support:
        clauses.append("discovery_support >= ?")
        params.append(int(min_support))
    where = " AND ".join(clauses)
    order = f"{_order_by(sort, period, descending)}, result_id"
    if not _stored(con):
        limit, offset = max(1, min(int(limit), 1000)), max(0, int(offset))
        return {"total": 0, "limit": limit, "offset": offset, "sort": sort, "period": period, "descending": descending, "rows": []}
    total = con.execute(f"SELECT count(*) FROM {RESULTS_TABLE} WHERE {where}", params).fetchone()[0]
    limit, offset = max(1, min(int(limit), 1000)), max(0, int(offset))
    rows = con.execute(f"SELECT {_SELECT} FROM {RESULTS_TABLE} WHERE {where} ORDER BY {order} LIMIT ? OFFSET ?",
                       params + [limit, offset]).fetchall()
    return {"total": int(total), "limit": limit, "offset": offset, "sort": sort, "period": period, "descending": descending,
            "rows": [_result_row(row, _NAMES) for row in rows]}


def get_result(con: duckdb.DuckDBPyConnection, run_id: str, result_id: str) -> dict[str, Any] | None:
    if not _stored(con):
        return None
    row = con.execute(f"SELECT {_SELECT} FROM {RESULTS_TABLE} WHERE run_id = ? AND result_id = ?", [run_id, result_id]).fetchone()
    return None if row is None else _result_row(row, _NAMES)


_CANDIDATE_COLUMNS = ("result_id, setup_definition_id, predicate_ids_json, setup_label, risk_json, direction, pareto_discovery, "
                      "discovery_support, d_pass, d_fail, d_expire")


def candidate_rows(
    con: duckdb.DuckDBPyConnection, run_id: str, *, pareto_only: bool = False, result_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """The frozen candidates of a run in the compact form a Candidate Pool needs, ordered by ``result_id`` (read-only).

    One query for the whole run (or for exactly ``result_ids``): no per-result lookups and none of the screening / discovery /
    confirmation JSON, so pooling thousands of candidates stays cheap.  ``pareto_only`` is the Discovery-Pareto flag STORED when
    the run was frozen; it is never recomputed here.
    """
    if not _stored(con):
        return []
    clauses, params = ["run_id = ?"], [run_id]
    if pareto_only:
        clauses.append("pareto_discovery")
    if result_ids is not None:
        clauses.append("result_id IN (SELECT unnest(?))")
        params.append([str(r) for r in result_ids])
    rows = con.execute(
        f"SELECT {_CANDIDATE_COLUMNS} FROM {RESULTS_TABLE} WHERE {' AND '.join(clauses)} ORDER BY result_id", params).fetchall()
    return [{
        "run_id": run_id, "result_id": r[0], "setup_definition_id": r[1], "predicate_ids": json.loads(r[2]), "setup_label": r[3],
        "risk_policy": json.loads(r[4]), "direction": r[5], "pareto_discovery": bool(r[6]), "discovery_support": r[7],
        "discovery_pass_pct": r[8], "discovery_fail_pct": r[9], "discovery_expire_pct": r[10],
    } for r in rows]


def result_status(con: duckdb.DuckDBPyConnection, run_id: str, result_id: str) -> str:
    """``exact`` / ``prefix`` / ``missing`` for a result id (a partial id is never silently resolved)."""
    if not _stored(con):
        return "missing"
    if con.execute(f"SELECT count(*) FROM {RESULTS_TABLE} WHERE run_id = ? AND result_id = ?", [run_id, result_id]).fetchone()[0]:
        return "exact"
    like = result_id.replace("%", "").replace("_", "\\_") + "%"
    if con.execute(f"SELECT count(*) FROM {RESULTS_TABLE} WHERE run_id = ? AND result_id LIKE ? ESCAPE '\\'", [run_id, like]).fetchone()[0]:
        return "prefix"
    return "missing"


def all_result_ids(con: duckdb.DuckDBPyConnection, run_id: str) -> list[str]:
    if not _stored(con):
        return []
    return [row[0] for row in con.execute(f"SELECT result_id FROM {RESULTS_TABLE} WHERE run_id = ? ORDER BY result_id", [run_id]).fetchall()]


def frozen_hash_of_run(con: duckdb.DuckDBPyConnection, run_id: str) -> str:
    """Recompute the freeze hash from the stored rows (must equal the hash recorded before confirmation)."""
    import hashlib

    rows = [] if not _stored(con) else con.execute(
        f"SELECT result_id, setup_definition_id, predicate_ids_json, risk_policy_id, direction FROM {RESULTS_TABLE} "
        "WHERE run_id = ? ORDER BY rowid", [run_id]).fetchall()
    payload = [[r[0], r[1], json.loads(r[2]), r[3], r[4]] for r in rows]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
