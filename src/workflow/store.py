"""Additive persistence of Research -> Automation pipelines: orchestration state and REFERENCES only.

One table, ``research_automation_pipelines``.  A pipeline row holds its frozen configuration, which stage it is in, the ids of the
Research run and Automation run it started, the candidate pool it froze (ids and counts, plus the exact Automation request so the
pool never has to be re-derived) and the transition history.  It never stores a Research result or an Automation result: those
stay in their own tables and the pipeline links to them.  Reads create nothing: a database that never saw a pipeline returns empty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Optional

import duckdb

from src.research.store_utils import table_exists
from src.workflow import machine

TABLE = "research_automation_pipelines"
HISTORY_LIMIT = 200


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


_now = now


@dataclass
class Pipeline:
    """One pipeline's persisted state.  ``apply`` is the only way its status changes."""

    pipeline_id: str
    config: dict[str, Any]
    status: str = machine.CREATED
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    research_run_id: Optional[str] = None
    automation_run_id: Optional[str] = None
    jobs: dict[str, Any] = field(default_factory=dict)          # {"research": handle, "coverage": handle, "automation": handle}
    frozen: Optional[dict[str, Any]] = None                     # the candidate pool (references) + the exact Automation request
    coverage: dict[str, Any] = field(default_factory=dict)      # last plan summary, last error, automatic-build attempts
    error: Optional[dict[str, Any]] = None
    history: list[dict[str, Any]] = field(default_factory=list)
    cancel_requested: bool = False

    @property
    def selection_mode(self) -> str:
        return str((self.config.get("handoff") or {}).get("selection") or "pareto")

    @property
    def auto_build_coverage(self) -> bool:
        return bool((self.config.get("coverage") or {}).get("auto_build"))

    def apply(self, event: str, note: str = "", *, now: Optional[str] = None) -> str:
        """Move to the state ``event`` leads to (refused when illegal), recording it in the history."""
        new = machine.transition(self.status, event)
        stamp = now or _now()
        self.history.append({"at": stamp, "event": event, "from": self.status, "to": new, "note": note})
        del self.history[:-HISTORY_LIMIT]
        self.status, self.updated_at = new, stamp
        return new

    def fail(self, code: str, message: str) -> None:
        self.error = {"code": code, "message": message, "at": _now(), "state": self.status}

    def clear_error(self) -> None:
        self.error = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline_id": self.pipeline_id, "status": self.status, "created_at": self.created_at, "updated_at": self.updated_at,
            "config": self.config, "selection_mode": self.selection_mode, "auto_build_coverage": self.auto_build_coverage,
            "research_run_id": self.research_run_id, "automation_run_id": self.automation_run_id, "jobs": self.jobs,
            "frozen": self.frozen, "coverage": self.coverage, "error": self.error, "history": self.history,
            "cancel_requested": self.cancel_requested,
        }


def init_pipeline_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            pipeline_id VARCHAR PRIMARY KEY,
            status VARCHAR NOT NULL,
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL,
            candidate_selection_mode VARCHAR NOT NULL,
            auto_build_coverage BOOLEAN NOT NULL,
            research_run_id VARCHAR,
            automation_run_id VARCHAR,
            cancel_requested BOOLEAN NOT NULL,
            config_json VARCHAR NOT NULL,
            jobs_json VARCHAR NOT NULL,
            frozen_json VARCHAR,
            coverage_json VARCHAR NOT NULL,
            error_json VARCHAR,
            history_json VARCHAR NOT NULL
        )
    """)


def _stored(con: duckdb.DuckDBPyConnection) -> bool:
    return table_exists(con, TABLE)


_COLUMNS = ("pipeline_id, status, created_at, updated_at, candidate_selection_mode, auto_build_coverage, research_run_id, "
            "automation_run_id, cancel_requested, config_json, jobs_json, frozen_json, coverage_json, error_json, history_json")


def _from_row(r: Any) -> Pipeline:
    def stamp(value: Any) -> str:
        return value.astimezone(timezone.utc).isoformat() if isinstance(value, datetime) else str(value)

    return Pipeline(
        pipeline_id=r[0], status=r[1], created_at=stamp(r[2]), updated_at=stamp(r[3]), research_run_id=r[6], automation_run_id=r[7],
        cancel_requested=bool(r[8]), config=json.loads(r[9]), jobs=json.loads(r[10]), frozen=json.loads(r[11]) if r[11] else None,
        coverage=json.loads(r[12]), error=json.loads(r[13]) if r[13] else None, history=json.loads(r[14]),
    )


def get(con: duckdb.DuckDBPyConnection, pipeline_id: str) -> Optional[Pipeline]:
    if not _stored(con):
        return None
    row = con.execute(f"SELECT {_COLUMNS} FROM {TABLE} WHERE pipeline_id = ?", [pipeline_id]).fetchone()
    return _from_row(row) if row else None


def list_pipelines(con: duckdb.DuckDBPyConnection) -> list[Pipeline]:
    if not _stored(con):
        return []
    return [_from_row(r) for r in con.execute(f"SELECT {_COLUMNS} FROM {TABLE} ORDER BY created_at DESC, pipeline_id").fetchall()]


def _values(p: Pipeline) -> list[Any]:
    return [p.pipeline_id, p.status, p.created_at, p.updated_at, p.selection_mode, p.auto_build_coverage, p.research_run_id,
            p.automation_run_id, p.cancel_requested, _json(p.config), _json(p.jobs), None if p.frozen is None else _json(p.frozen),
            _json(p.coverage), None if p.error is None else _json(p.error), _json(p.history)]


def insert(con: duckdb.DuckDBPyConnection, pipeline: Pipeline) -> None:
    init_pipeline_tables(con)
    con.execute(f"INSERT INTO {TABLE} ({_COLUMNS}) VALUES ({', '.join(['?'] * 15)})", _values(pipeline))


def save(con: duckdb.DuckDBPyConnection, pipeline: Pipeline) -> None:
    """Persist the pipeline's mutable state in ONE statement (a crash never leaves it half-updated)."""
    values = _values(pipeline)
    con.execute(
        f"UPDATE {TABLE} SET status = ?, updated_at = ?, research_run_id = ?, automation_run_id = ?, cancel_requested = ?, "
        "jobs_json = ?, frozen_json = ?, coverage_json = ?, error_json = ?, history_json = ? WHERE pipeline_id = ?",
        [values[1], values[3], values[6], values[7], values[8], values[10], values[11], values[12], values[13], values[14],
         pipeline.pipeline_id])


def delete(con: duckdb.DuckDBPyConnection, pipeline_id: str) -> None:
    """Remove a pipeline that never started (the only caller: a creation that failed before any job began)."""
    if _stored(con):
        con.execute(f"DELETE FROM {TABLE} WHERE pipeline_id = ? AND status = ?", [pipeline_id, machine.CREATED])
