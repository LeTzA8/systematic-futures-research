"""Read-only environment snapshots behind the Overview and System pages.

Everything here is observational. Queries are limited to ``SELECT`` and
``PRAGMA database_size`` (``_is_read_only`` refuses anything else), the ``init_*`` and
``list_*`` helpers that create tables on first use are never called, no job is started
or cancelled, and nothing is replayed. Counts, MIN/MAX and persisted build metadata keep
a request cheap enough to run on every page load.

Each section is computed independently and memoized per request. A failure becomes
``{"available": False, "reason": ..., "error": ...}`` for that section only, so one
unreadable store (for example bar metadata) never blanks the rest of a page.

Health checks and diagnostic warnings are two views of one list of findings, so the
Overview "Data health" card and the System "Diagnostics" list cannot disagree.
"""

from __future__ import annotations

import importlib.metadata
import logging
import math
import platform
import re
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import quote

import duckdb

logger = logging.getLogger("backtest_dashboard.status")

STARTED_AT = datetime.now(timezone.utc).isoformat(timespec="seconds")

# The execution model and resolution the research workspaces read by default.
DEFAULT_EXECUTION_MODEL = "v1"
DEFAULT_RESOLUTION = "1m"
RECENT_RUN_LIMIT = 8
# The canonical dataset covers both NQ and ES, so one missing instrument is a defect.
EXPECTED_INSTRUMENTS = ("ES", "NQ")
TIMEFRAME_ORDER = ("1s", "1m", "5m", "15m", "30m", "1h", "4h", "1d")

SYSTEM_SECTIONS = (
    "database", "datasets", "derived", "replay", "research",
    "versions", "jobs", "health", "warnings", "environment",
)

# name, role, group, required. A missing required relation is an error; an optional
# one is only a note, because derived and research stores are created on first use.
CATALOG_OBJECTS: tuple[tuple[str, str, str, bool], ...] = (
    ("setups", "Canonical setups", "canonical", True),
    ("setups_sequenced", "Setups with per-session sequence", "canonical", True),
    ("bars_1m", "Canonical 1m bars", "canonical", True),
    ("bars_1s", "Canonical 1s bars", "canonical", False),
    ("fixed_r_results", "Stored fixed-R outcomes", "replay", True),
    ("reverse_fixed_r_results", "Stored reverse fixed-R outcomes", "replay", False),
    ("slipped_fixed_r_results", "Stored slipped fixed-R outcomes", "replay", False),
    ("reverse_slipped_fixed_r_results", "Stored reverse execution-penalty outcomes", "replay", False),
    ("v_all_execution_outcomes", "Unified execution outcomes", "replay", False),
    ("managed_fixed_r_results", "Stored break-even managed outcomes", "replay", False),
    ("setup_features", "Setup features", "derived", False),
    ("setup_features_build", "Setup feature build metadata", "derived", False),
    ("combination_runs", "Combination Research runs", "research", False),
    ("combination_predicates", "Combination Research predicates", "research", False),
    ("combination_results", "Combination Research results", "research", False),
    ("combination_stability_runs", "Stability audit runs", "research", False),
    ("combination_stability_summary", "Stability candidate summaries", "research", False),
    ("combination_stability_yearly", "Stability yearly results", "research", False),
    ("combination_stability_rolling", "Stability rolling results", "research", False),
    ("combination_walkforward_runs", "Walk-forward runs", "research", False),
    ("combination_walkforward_results", "Walk-forward fold results", "research", False),
    ("setup_reviews", "Manual setup reviews", "reviews", True),
)

# kind, shell indicator label, full title, default workspace, status endpoint. The shell
# indicator keeps its short labels; core/jobs.js repeats this table (a test pins them).
JOB_DEFINITIONS: tuple[dict[str, str], ...] = (
    # Research (setup + risk + direction) leads, so the shell indicator names it first when it runs.
    {"kind": "research_v2", "label": "Research", "title": "Research",
     "href": "/research", "endpoint": "/api/research/v2/status"},
    {"kind": "research", "label": "Research job", "title": "Combination Research",
     "href": "/research/new", "endpoint": "/api/research/combinations/status"},
    {"kind": "stability", "label": "Stability job", "title": "Stability audit",
     "href": "/research/legacy", "endpoint": "/api/research/stability/status"},
    {"kind": "walkforward", "label": "Walk-Forward job", "title": "Walk-Forward",
     "href": "/research/walkforward", "endpoint": "/api/research/walkforward/status"},
    {"kind": "managed_replay", "label": "Managed replay job", "title": "Managed replay",
     "href": "/research/legacy", "endpoint": "/api/replay/managed-results/status"},
    {"kind": "fixed_r", "label": "Fixed-R replay job", "title": "Fixed-R replay",
     "href": "/explorer", "endpoint": "/api/replay/fixed-r/status"},
    {"kind": "automation", "label": "Automation", "title": "Automation",
     "href": "/automation", "endpoint": "/api/automation/status"},
    # Materialises missing stored replay for an Automation plan; a job of its own, never an Automation run.
    {"kind": "replay_coverage", "label": "Replay coverage", "title": "Replay coverage build",
     "href": "/automation/new", "endpoint": "/api/automation/coverage/build/status"},
    # Orchestrates Research, a coverage build and Automation (it owns no engine).  Listed last, but the shell indicator names a
    # running pipeline first (core/jobs.js), so it reads "Research → Automation · Research 42.0%" rather than the child job.
    {"kind": "pipeline", "label": "Research → Automation", "title": "Research → Automation",
     "href": "/automation/pipelines", "endpoint": "/api/automation/pipelines/status"},
    {"kind": "signal_validation", "label": "Signal Validation", "title": "Signal Validation",
     "href": "/research/signal-validation", "endpoint": "/api/research/signal-validation/status"},
    {"kind": "baseline", "label": "Baseline Comparison", "title": "Baseline Comparison",
     "href": "/automation", "endpoint": "/api/automation/baseline/status"},
    {"kind": "exit_diagnostic", "label": "Exit Policy Diagnostic", "title": "Exit Policy Diagnostic",
     "href": "/automation", "endpoint": "/api/automation/exit-diagnostic/status"},
    {"kind": "sensitivity", "label": "Simulator Sensitivity", "title": "Simulator Sensitivity",
     "href": "/automation", "endpoint": "/api/automation/sensitivity/status"},
    {"kind": "next_bar_be", "label": "S3 Next-Bar BE", "title": "S3 Next-Bar BE",
     "href": "/automation", "endpoint": "/api/automation/next-bar-be/status"},
    {"kind": "nested_walkforward", "label": "Nested Walk-Forward", "title": "Nested Walk-Forward Validation",
     "href": "/research/walkforward-validation", "endpoint": "/api/research/nested-walkforward/status"},
)

_READ_ONLY_PREFIXES = ("select ", "with ", "show ", "describe ", "pragma database_size")
_SEVERITY = {"ok": 0, "info": 1, "unavailable": 2, "warning": 3, "error": 4}
_TERMINAL_STATUSES = frozenset({"IDLE", "COMPLETE", "FAILED", "CANCELLED"})


class ReadOnlyViolation(RuntimeError):
    """A status query tried to do something other than read."""


class _Unavailable(RuntimeError):
    """A relation the section needs is not present (an expected, non-crash condition)."""

    def __init__(self, message: str, reason: str = "missing") -> None:
        super().__init__(message)
        self.reason = reason


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _is_read_only(sql: str) -> bool:
    return " ".join(sql.split()).lower().startswith(_READ_ONLY_PREFIXES)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Any) -> str | None:
    """Dates and timestamps as ISO strings; timestamps always in UTC."""
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc)
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _number(value: Any) -> float | None:
    """A finite float or None, so JSON never carries NaN or Infinity."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _integer(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None else None


# An absolute path (a drive or a leading slash, then at least one directory) that starts a token.
_PATH_PATTERN = re.compile(r"(?<![\w.])(?:[A-Za-z]:[\\/]|/)(?:[^\s'\"<>|]+[\\/])+([^\s'\"<>|\\/]+)")


def _error_text(exc: BaseException) -> str:
    """The first line of an exception, with absolute paths reduced to their file name.

    I/O errors name the file they failed on; the pages show only its name, never the directory.
    """
    text = str(exc).strip()
    first_line = text.splitlines()[0] if text else exc.__class__.__name__
    return _PATH_PATTERN.sub(r"\1", first_line)[:240]


def _file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _human_bytes(size: int | None) -> str:
    if size is None:
        return "unknown size"
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _target_text(target: float) -> str:
    return f"{target:g}R"


def _timeframe_key(timeframe: str) -> tuple[int, str]:
    try:
        return TIMEFRAME_ORDER.index(timeframe), timeframe
    except ValueError:
        return len(TIMEFRAME_ORDER), timeframe


def _run_href(run_id: Any) -> str | None:
    return f"/research/runs/{quote(str(run_id), safe='')}" if run_id else None


# ---------------------------------------------------------------------------
# Background jobs (in-memory manager state; no database access)
# ---------------------------------------------------------------------------


def _job_manager(kind: str):
    if kind == "nested_walkforward":
        from src.nested_walkforward.runner import walkforward_validation_manager
        return walkforward_validation_manager
    if kind == "next_bar_be":
        from src.sensitivity.runner import next_bar_be_manager
        return next_bar_be_manager
    if kind == "sensitivity":
        from src.sensitivity.runner import sensitivity_manager
        return sensitivity_manager
    if kind == "exit_diagnostic":
        from src.baseline.runner import exit_diagnostic_manager
        return exit_diagnostic_manager
    if kind == "baseline":
        from src.baseline.runner import baseline_manager
        return baseline_manager
    if kind == "signal_validation":
        from src.research.signal_validation.runner import study_manager
        return study_manager
    if kind == "pipeline":
        from src.workflow.manager import pipeline_manager
        return pipeline_manager
    if kind == "research_v2":
        from src.research.research_v2_runner import run_manager as research_v2_manager
        return research_v2_manager
    if kind == "research":
        from src.research.combination_runner import run_manager
        return run_manager
    if kind == "stability":
        from src.research.combination_stability import stability_run_manager
        return stability_run_manager
    if kind == "walkforward":
        from src.research.combination_walkforward import walkforward_run_manager
        return walkforward_run_manager
    if kind == "managed_replay":
        from src.replay.managed_runner import managed_replay_manager
        return managed_replay_manager
    if kind == "fixed_r":
        from src.replay.fixed_r_runner import fixed_r_replay_manager
        return fixed_r_replay_manager
    if kind == "automation":
        from src.automation.runner import automation_manager
        return automation_manager
    if kind == "replay_coverage":
        from src.automation.coverage_build import coverage_build_manager
        return coverage_build_manager
    raise KeyError(f"Unknown job kind '{kind}'")


def _cancel_requested(manager: Any) -> bool:
    """Whether cancellation was requested for the job that is still running.

    The managers expose no public accessor for their cancel flag; every one of them
    keeps it as ``_cancel_flag`` and only clears it when the next job starts.
    """
    flag = getattr(manager, "_cancel_flag", None)
    return bool(flag is not None and flag.is_set())


def _elapsed_seconds(state: dict[str, Any], running: bool) -> float | None:
    if running and state.get("started_at"):
        try:
            started = datetime.fromisoformat(str(state["started_at"]))
        except ValueError:
            return None
        if started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)
        return max(0.0, (_now() - started).total_seconds())
    if str(state.get("status") or "IDLE").upper() == "IDLE":
        return None
    return _number(state.get("runtime_seconds"))


def _workspace_href(kind: str, state: dict[str, Any], default: str, running: bool) -> str:
    """The most relevant workspace for a job given what it has produced so far."""
    if kind in {"baseline", "exit_diagnostic", "sensitivity", "next_bar_be"} and state.get("config", {}).get("result_id"):
        config = state["config"]
        anchor = {"baseline": "baseline-comparison", "exit_diagnostic": "exit-diagnostic-comparison",
                  "sensitivity": "sensitivity-section", "next_bar_be": "next-bar-be-section"}[kind]
        return f"/automation/runs/{quote(config['run_id'], safe='')}/results/{quote(config['result_id'], safe='')}#{anchor}"
    if kind == "research" and not running:
        return _run_href(state.get("run_id") or (state.get("result") or {}).get("run_id")) or default
    if kind == "research_v2" and not running:
        run_id = state.get("run_id") or (state.get("result") or {}).get("run_id")
        return f"/research/v2/runs/{quote(str(run_id), safe='')}" if run_id else default
    if kind == "stability":
        return _run_href(state.get("source_run_id")) or default
    if kind == "automation" and not running:
        run_id = state.get("run_id") or (state.get("result") or {}).get("run_id")
        return f"/automation/runs/{quote(str(run_id), safe='')}" if run_id else default
    if kind == "pipeline" and state.get("pipeline_id"):
        return f"/automation/pipelines/{quote(str(state['pipeline_id']), safe='')}"
    return default


def job_status(kind: str) -> dict[str, Any]:
    """One manager's status payload plus normalized, additive fields.

    ``job_state`` is idle | running | cancelling | failed | complete | cancelled.
    The five ``.../status`` endpoints and the System snapshot both return this, so every
    page reads one definition of a job's state.
    """
    manager = _job_manager(kind)
    definition = next(item for item in JOB_DEFINITIONS if item["kind"] == kind)
    state = dict(manager.get_status())
    status = str(state.get("status") or "IDLE").upper()
    # Derived from the one status snapshot, as core/jobs.js does, so a job that finishes between
    # two reads of the manager cannot be reported as idle while its status still says it runs.
    running = status not in _TERMINAL_STATUSES
    cancelling = running and _cancel_requested(manager)
    if running:
        job_state = "cancelling" if cancelling else "running"
    elif status in _TERMINAL_STATUSES:
        job_state = status.lower()
    else:
        job_state = "idle"
    state["job_state"] = job_state
    state["cancelling"] = cancelling
    if job_state == "idle":
        state["elapsed_seconds"] = None  # managers disagree about an idle job's 0.0; it has no elapsed time
    elif state.get("elapsed_seconds") is None:
        state["elapsed_seconds"] = _elapsed_seconds(state, running)
    state["workspace_href"] = _workspace_href(kind, state, definition["href"], running)
    return state


def job_snapshot() -> dict[str, Any]:
    """Every manager's normalized state, in the shape ``core/jobs.js`` produces."""
    managers = []
    for definition in JOB_DEFINITIONS:
        entry: dict[str, Any] = dict(definition)
        try:
            entry["state"] = job_status(definition["kind"])
            entry["error"] = None
        except Exception as exc:
            logger.warning("job status %s failed: %s", definition["kind"], exc)
            entry["state"] = None
            entry["error"] = _error_text(exc)
        managers.append(entry)
    active = ("running", "cancelling")
    return {
        "available": True,
        "running_count": sum(1 for item in managers if item["state"] and item["state"]["job_state"] in active),
        "managers": managers,
    }


# ---------------------------------------------------------------------------
# The per-request snapshot
# ---------------------------------------------------------------------------


class StatusSnapshot:
    """Lazily computed, memoized sections describing one research database."""

    def __init__(self, con: duckdb.DuckDBPyConnection | None, *, database_file: str = "") -> None:
        self.con = con
        self.database_file = database_file or ""
        self._catalog: dict[str, str] | None = None
        self._catalog_error: Exception | None = None
        self._columns: dict[str, set[str]] = {}
        self._counts: dict[str, tuple[int | None, str | None]] = {}
        self._sections: dict[str, dict[str, Any]] = {}

    # -- querying ---------------------------------------------------------

    def _execute(self, sql: str, params: Sequence[Any]):
        if not _is_read_only(sql):
            raise ReadOnlyViolation(f"Status queries must be read-only: {' '.join(sql.split())[:80]}")
        return self.con.execute(sql, list(params))

    def dicts(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        cursor = self._execute(sql, params)
        names = [column[0] for column in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    def rows(self, sql: str, params: Sequence[Any] = ()) -> list[tuple[Any, ...]]:
        return self._execute(sql, params).fetchall()

    @property
    def catalog(self) -> dict[str, str]:
        """Relation name -> 'table' | 'view' for the main schema."""
        if self._catalog is None:
            if self._catalog_error is not None:
                raise self._catalog_error
            try:
                found = self.rows(
                    "SELECT table_name, table_type FROM information_schema.tables WHERE table_schema = 'main'"
                )
            except Exception as exc:
                self._catalog_error = exc
                raise
            self._catalog = {name: ("view" if "VIEW" in str(kind).upper() else "table") for name, kind in found}
        return self._catalog

    def has(self, name: str) -> bool:
        return name in self.catalog

    def require(self, name: str) -> None:
        if not self.has(name):
            raise _Unavailable(f"'{name}' is not present in the research database")

    def columns(self, name: str) -> set[str]:
        if name not in self._columns:
            found = self.rows(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = 'main' AND table_name = ?",
                [name],
            )
            self._columns[name] = {row[0] for row in found}
        return self._columns[name]

    def count_result(self, name: str) -> tuple[int | None, str | None]:
        """(rows, error). Rows is None when the relation is absent or unreadable."""
        if name not in self._counts:
            if not self.has(name):
                self._counts[name] = (None, None)
            else:
                try:
                    self._counts[name] = (int(self.rows(f'SELECT count(*) FROM "{name}"')[0][0]), None)
                except Exception as exc:
                    self._counts[name] = (None, _error_text(exc))
        return self._counts[name]

    def count(self, name: str, *, default_if_absent: int | None = None) -> int | None:
        """Row count; ``default_if_absent`` stands in for a store that was never created."""
        if not self.has(name):
            return default_if_absent
        return self.count_result(name)[0]

    def distinct(self, table: str, column: str) -> list[dict[str, Any]]:
        """Distinct stored values of one column with row counts; empty if absent."""
        if not self.has(table) or column not in self.columns(table):
            return []
        found = self.rows(f'SELECT "{column}", count(*) FROM "{table}" GROUP BY 1 ORDER BY 2 DESC, 1')
        return [{"value": None if value is None else str(value), "rows": int(rows)} for value, rows in found]

    def select_existing(self, table: str, wanted: Sequence[str]) -> list[str]:
        existing = self.columns(table)
        return [column for column in wanted if column in existing]

    # -- section plumbing -------------------------------------------------

    def section(self, name: str) -> dict[str, Any]:
        if name not in self._sections:
            builder = getattr(self, f"_build_{name}")
            try:
                value = builder()
            except _Unavailable as exc:
                value = {"available": False, "reason": exc.reason, "error": str(exc)}
            except Exception as exc:
                logger.warning("status section %s failed: %s", name, exc)
                value = {"available": False, "reason": "error", "error": _error_text(exc)}
            else:
                value.setdefault("available", True)
            self._sections[name] = value
        return self._sections[name]

    # -- database ---------------------------------------------------------

    def _inventory(self) -> list[dict[str, Any]]:
        items = []
        for name, role, group, required in CATALOG_OBJECTS:
            present = self.has(name)
            rows, error = self.count_result(name) if present else (None, None)
            items.append({
                "name": name, "role": role, "group": group, "required": required,
                "present": present, "kind": self.catalog.get(name), "rows": rows, "error": error,
            })
        return items

    def _build_database(self) -> dict[str, Any]:
        started = time.perf_counter()
        self.rows("SELECT 1")
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        path = Path(self.database_file) if self.database_file else None

        storage: dict[str, Any] = {"used_bytes": None, "free_bytes": None, "block_size": None}
        try:
            info = self.dicts("PRAGMA database_size")
            if info:
                block = int(info[0].get("block_size") or 0)
                storage = {
                    "block_size": block,
                    "used_bytes": int(info[0].get("used_blocks") or 0) * block,
                    "free_bytes": int(info[0].get("free_blocks") or 0) * block,
                }
        except Exception:
            pass

        wal_bytes = None
        if path is not None:
            wal_bytes = _file_size(Path(f"{path}.wal")) or 0
        return {
            "type": "DuckDB",
            "engine_version": duckdb.__version__,
            "connected": True,
            "latency_ms": latency_ms,
            "in_memory": path is None,
            "file_name": path.name if path is not None else None,
            "size_bytes": _file_size(path) if path is not None else None,
            "wal_bytes": wal_bytes,
            **storage,
            "checked_at": _now().isoformat(timespec="seconds"),
            "objects": self._inventory(),
        }

    # -- canonical datasets -----------------------------------------------

    def _build_setups(self) -> dict[str, Any]:
        self.require("setups")
        columns = self.columns("setups")
        total, first, last = self.rows("SELECT count(*), min(session_date), max(session_date) FROM setups")[0]
        by_instrument = []
        if "instrument" in columns:
            by_instrument = [
                {"instrument": instrument, "rows": int(rows)}
                for instrument, rows in self.rows("SELECT instrument, count(*) FROM setups GROUP BY 1 ORDER BY 1")
            ]
        return {
            "rows": int(total),
            "first_session": _iso(first),
            "last_session": _iso(last),
            "by_instrument": by_instrument,
            "signal_versions": self.distinct("setups", "signal_version"),
            "dataset_versions": self.distinct("setups", "dataset_version"),
        }

    def _bars(self, view: str) -> dict[str, Any]:
        self.require(view)
        instruments = []
        firsts: list[datetime] = []
        lasts: list[datetime] = []
        for instrument, rows, first, last in self.rows(
            f"SELECT instrument, count(*), min(ts_event), max(ts_event) FROM {view} GROUP BY instrument ORDER BY instrument"
        ):
            instruments.append({"instrument": instrument, "rows": int(rows), "first_ts": _iso(first), "last_ts": _iso(last)})
            if first is not None:
                firsts.append(first)
            if last is not None:
                lasts.append(last)
        return {
            "rows": sum(item["rows"] for item in instruments),
            "first_ts": _iso(min(firsts)) if firsts else None,
            "last_ts": _iso(max(lasts)) if lasts else None,
            "instruments": instruments,
        }

    def _build_bars_1m(self) -> dict[str, Any]:
        return self._bars("bars_1m")

    def _build_bars_1s(self) -> dict[str, Any]:
        return self._bars("bars_1s")

    # -- derived datasets -------------------------------------------------

    def _latest_build(self, table: str, wanted: Sequence[str]) -> dict[str, Any] | None:
        if not self.has(table):
            return None
        columns = self.select_existing(table, wanted)
        if not columns:
            return None
        order = "built_at DESC" if "built_at" in columns else "1"
        found = self.dicts(f'SELECT {", ".join(columns)} FROM "{table}" ORDER BY {order} LIMIT 1')
        if not found:
            return None
        build = {column: found[0].get(column) for column in wanted}
        return {
            key: (_iso(value) if key == "built_at" else _number(value) if key == "build_seconds" else value)
            for key, value in build.items()
        }

    def _build_features(self) -> dict[str, Any]:
        from src.research.feature_schema import FEATURE_VERSION

        out: dict[str, Any] = {
            "present": self.has("setup_features"), "expected_version": FEATURE_VERSION,
            "rows": 0, "current_rows": 0, "versions": [], "coverage_pct": None, "build": None,
        }
        if not out["present"]:
            return out
        versions = self.distinct("setup_features", "feature_version")
        out["versions"] = [{"version": item["value"], "rows": item["rows"]} for item in versions]
        out["rows"] = sum(item["rows"] for item in versions)
        out["current_rows"] = sum(item["rows"] for item in versions if item["value"] == FEATURE_VERSION)
        setups = self.count("setups")
        out["coverage_pct"] = out["current_rows"] / setups * 100.0 if setups else None
        out["build"] = self._latest_build(
            "setup_features_build",
            ("feature_version", "built_at", "canonical_setups", "feature_rows", "signal_version", "build_seconds"),
        )
        return out

    # -- replay coverage --------------------------------------------------

    def _result_groups(self, table: str, extra: Sequence[str], order: Sequence[str]) -> dict[str, Any]:
        """Stored outcomes grouped by configuration, with coverage of the canonical setups."""
        group = ["target_r", *extra, "execution_model_version", "resolution"]
        total = self.count("setups")
        joined = total is not None and self.has("setups")
        select = ", ".join(f"r.{column}" for column in group)
        matched = "count(s.setup_id)" if joined else "NULL"
        join = "LEFT JOIN setups s ON s.setup_id = r.setup_id" if joined else ""
        found = self.dicts(
            f'SELECT {select}, count(*) AS result_rows, {matched} AS matched_setups '
            f'FROM "{table}" r {join} GROUP BY {select}'
        )
        configurations = []
        for row in found:
            matched_rows = _integer(row["matched_setups"])
            coverage = matched_rows / total * 100.0 if (matched_rows is not None and total) else None
            configurations.append({
                **{column: row[column] for column in group},
                "target_r": float(row["target_r"]),
                "rows": int(row["result_rows"]),
                "matched_setups": matched_rows,
                "coverage_pct": coverage,
                "complete": bool(total) and matched_rows == total,
            })
        configurations.sort(key=lambda item: tuple(
            float(item[key]) if isinstance(item[key], (int, float)) else str(item[key]) for key in order
        ))
        rows = sum(item["rows"] for item in configurations)
        unmatched = sum(item["rows"] - item["matched_setups"] for item in configurations if item["matched_setups"] is not None)
        return {
            "present": True,
            "rows": rows,
            "unmatched_rows": unmatched if joined else None,
            "configurations": configurations,
            "execution_model_versions": sorted({str(item["execution_model_version"]) for item in configurations}),
            "resolutions": sorted({str(item["resolution"]) for item in configurations}),
        }

    _STANDARD_ORDER = ("resolution", "execution_model_version", "target_r")

    def _stored_results(
        self, table: str, extra: Sequence[str] = (), order: Sequence[str] = _STANDARD_ORDER, *, required: bool = False,
    ) -> dict[str, Any]:
        if not self.has(table):
            if required:
                raise _Unavailable(f"'{table}' is not present in the research database")
            return {
                "present": False, "rows": 0, "unmatched_rows": 0, "configurations": [],
                "execution_model_versions": [], "resolutions": [],
            }
        return self._result_groups(table, extra, order)

    def _build_fixed_r(self) -> dict[str, Any]:
        out = self._stored_results("fixed_r_results", required=True)
        default_targets = sorted({
            item["target_r"] for item in out["configurations"]
            if item["execution_model_version"] == DEFAULT_EXECUTION_MODEL and item["resolution"] == DEFAULT_RESOLUTION
        })
        out["available_targets"] = default_targets
        return out

    def _build_reverse(self) -> dict[str, Any]:
        return self._stored_results("reverse_fixed_r_results")

    def _build_slipped(self) -> dict[str, Any]:
        if not self.has("slipped_fixed_r_results"):
            return {"present": False, "rows": 0, "profiles": []}
        profiles = self.distinct("slipped_fixed_r_results", "slippage_profile")
        return {
            "present": True,
            "rows": sum(item["rows"] for item in profiles),
            "profiles": [{"name": item["value"], "rows": item["rows"]} for item in profiles],
        }

    def _build_managed(self) -> dict[str, Any]:
        out = self._stored_results(
            "managed_fixed_r_results",
            ("direction_mode", "break_even_trigger_r"),
            ("direction_mode", "resolution", "execution_model_version", "target_r", "break_even_trigger_r"),
        )
        judged = [item for item in out["configurations"] if item["resolution"] == DEFAULT_RESOLUTION]
        out["complete_configurations"] = sum(1 for item in judged if item["complete"])
        out["incomplete_configurations"] = sum(1 for item in judged if not item["complete"])
        return out

    # -- research stores --------------------------------------------------

    def _latest_rows(self, table: str, wanted: Sequence[str], order: str, limit: int) -> list[dict[str, Any]]:
        """Newest rows of a research store with ISO timestamps and finite numbers."""
        if not self.has(table):
            return []
        existing = self.select_existing(table, wanted)
        if not existing:
            return []
        found = self.dicts(f'SELECT {", ".join(existing)} FROM "{table}" ORDER BY {order} LIMIT ?', [limit])
        return [
            {
                column: (
                    _iso(row[column]) if column in row and isinstance(row[column], (date, datetime))
                    else _number(row[column]) if isinstance(row.get(column), float)
                    else row.get(column)
                )
                for column in wanted
            }
            for row in found
        ]

    def _store(self, table: str, **extra_tables: str) -> dict[str, Any]:
        """Run count of a lazily created store; a store never created holds zero runs."""
        present = self.has(table)
        out: dict[str, Any] = {"present": present, "runs": self.count(table, default_if_absent=0)}
        for key, name in extra_tables.items():
            out[key] = self.count(name, default_if_absent=0)
        return out

    def _build_combination(self) -> dict[str, Any]:
        out = self._store("combination_runs", results="combination_results", predicates="combination_predicates")
        out["engine_versions"] = [
            {"version": item["value"], "rows": item["rows"]} for item in self.distinct("combination_runs", "engine_version")
        ]
        recent = self.section("recent_runs")
        if recent.get("available", True):
            out["latest"] = (recent.get("runs") or [None])[0]
        else:  # the count is still true; only the latest run could not be read
            out["latest"], out["latest_error"] = None, recent.get("error")
        return out

    def _build_stability(self) -> dict[str, Any]:
        out = self._store(
            "combination_stability_runs", candidates="combination_stability_summary",
            yearly_rows="combination_stability_yearly", rolling_rows="combination_stability_rolling",
        )
        out["versions"] = [
            {"version": item["value"], "rows": item["rows"]}
            for item in self.distinct("combination_stability_runs", "stability_version")
        ]
        latest = self._latest_rows(
            "combination_stability_runs",
            ("stability_run_id", "source_run_id", "created_at", "stability_version", "scope", "target_r",
             "candidate_count", "runtime_seconds"),
            "created_at DESC, stability_run_id", 1,
        )
        out["latest"] = latest[0] if latest else None
        return out

    def _build_walkforward(self) -> dict[str, Any]:
        out = self._store("combination_walkforward_runs", results="combination_walkforward_results")
        out["versions"] = [
            {"version": item["value"], "rows": item["rows"]}
            for item in self.distinct("combination_walkforward_runs", "wf_version")
        ]
        latest = self._latest_rows(
            "combination_walkforward_runs",
            ("wf_run_id", "created_at", "wf_version", "target_r", "start_test_year", "end_test_year",
             "total_folds", "runtime_seconds"),
            "created_at DESC, wf_run_id", 1,
        )
        out["latest"] = latest[0] if latest else None
        return out

    def _build_reviews(self) -> dict[str, Any]:
        present = self.has("setup_reviews")
        statuses = self.distinct("setup_reviews", "review_status")
        return {
            "present": present,
            "rows": self.count("setup_reviews"),
            "by_status": [{"status": item["value"], "rows": item["rows"]} for item in statuses],
        }

    def _build_recent_runs(self) -> dict[str, Any]:
        runs = self._latest_rows(
            "combination_runs",
            ("run_id", "created_at", "engine_version", "target_r", "discovery_start", "discovery_end",
             "confirmation_start", "confirmation_end", "discovery_setups", "confirmation_setups",
             "candidates_evaluated", "eligible_candidates", "pareto_candidates", "confirmation_candidates",
             "runtime_seconds", "max_depth"),
            "created_at DESC, run_id", RECENT_RUN_LIMIT,
        )
        from src.research.combination_store import format_run_label
        for run in runs:
            run["href"] = _run_href(run["run_id"])
            run["run_label"] = format_run_label(run)
        return {"runs": runs, "limit": RECENT_RUN_LIMIT}

    # -- versions ---------------------------------------------------------

    def _build_versions(self) -> dict[str, Any]:
        from src.research.combination_config import ENGINE_VERSION
        from src.research.combination_stability import STABILITY_VERSION
        from src.research.combination_walkforward import WF_VERSION
        from src.research.feature_schema import FEATURE_VERSION

        def values(section: str, *path: str, key: str = "value") -> list[str]:
            node: Any = self.section(section)
            if not node.get("available", True):
                return []
            for part in path:
                node = node.get(part) if isinstance(node, dict) else None
            return sorted({str(item[key]) for item in (node or []) if item.get(key) is not None})

        execution_models: set[str] = set()
        for section in ("fixed_r", "reverse", "managed"):
            node = self.section(section)
            if node.get("available", True):
                execution_models.update(node.get("execution_model_versions") or [])

        items = [
            ("signal", "Setup signal", None, values("setups", "signal_versions")),
            ("dataset", "Canonical dataset", None, values("setups", "dataset_versions")),
            ("execution_model", "Replay execution model", None, sorted(execution_models)),
            ("setup_features", "Setup features", FEATURE_VERSION, values("features", "versions", key="version")),
            ("combination_engine", "Combination Research engine", ENGINE_VERSION, values("combination", "engine_versions", key="version")),
            ("stability", "Stability audit", STABILITY_VERSION, values("stability", "versions", key="version")),
            ("walkforward", "Walk-forward", WF_VERSION, values("walkforward", "versions", key="version")),
        ]
        out = []
        for key, label, code, stored in items:
            if code is not None and stored:
                state = "match" if stored == [code] else "mismatch"
            elif stored:
                state = "recorded"
            else:
                state = "not_recorded"
            out.append({"key": key, "label": label, "code": code, "stored": stored, "state": state})
        return {"items": out}

    # -- assessment: findings -> health checks and warnings -----------------

    def _build_assessment(self) -> dict[str, Any]:
        findings: list[dict[str, Any]] = []
        facts: dict[str, str] = {}

        def add(
            check: str, level: str, title: str, detail: str, *, notable: bool = True, pill: bool | None = None,
        ) -> None:
            """Record a finding.

            ``notable`` findings appear in the diagnostics list. ``pill`` findings set the
            state shown on their health check; by default everything above ``info`` does,
            so an informational note rides along as a note without hijacking the state.
            """
            findings.append({
                "check": check, "level": level, "title": title, "detail": detail,
                "notable": notable, "pill": level != "info" if pill is None else pill,
            })

        def unavailable(check: str, name: str, node: dict[str, Any], *, required: bool, hint: str = "") -> None:
            if node.get("reason") == "missing":
                level = "error" if required else "info"
                add(check, level, "Missing" if required else "Not present", f"{node['error']}.{hint}", pill=True)
            else:
                add(check, "unavailable", "Unavailable", f"{name} could not be read: {node.get('error', 'unknown error')}")

        # Database
        database = self.section("database")
        if not database.get("available"):
            add("database", "error", "Unavailable", f"The research database could not be read: {database.get('error')}")
        else:
            size = f" · {_human_bytes(database['size_bytes'])}" if database.get("size_bytes") is not None else ""
            name = database["file_name"] or "in-memory database"
            facts["database"] = f"DuckDB {database['engine_version']} · {name}{size}"
            for item in database["objects"]:
                if item["name"] in ("setups_sequenced", "setup_reviews") and item["required"] and not item["present"]:
                    add("database", "error", "Missing", f"Required relation '{item['name']}' is not present.")

        # Canonical setups
        setups = self.section("setups")
        setup_total: int | None = None
        if not setups.get("available"):
            unavailable("setups", "Canonical setups", setups, required=True,
                        hint=" Run: python -m src.cli build-research-db")
        else:
            setup_total = setups["rows"]
            span = f" · {setups['first_session']} → {setups['last_session']}" if setups["first_session"] else ""
            facts["setups"] = f"{setup_total:,} setups{span}"
            signals = [item["value"] for item in setups["signal_versions"] if item["value"]]
            if setup_total == 0:
                add("setups", "error", "Empty", "The canonical setup relation holds no rows.")
            elif not setups["first_session"] or not setups["last_session"]:
                add("setups", "warning", "No date range", "Setups carry no session dates.")
            elif not signals:
                add("setups", "warning", "Signal version not recorded",
                    "Setups carry no signal_version, so results cannot be tied to a signal revision.")
            elif len(signals) > 1:
                add("setups", "warning", "Mixed signal versions",
                    f"Setups were produced by {len(signals)} signal versions: {', '.join(v[:12] for v in signals)}.")

        # Market bars
        bars = {view: self.section(view) for view in ("bars_1m", "bars_1s")}
        if not bars["bars_1m"].get("available"):
            unavailable("bars", "1m bars", bars["bars_1m"], required=True, hint=" Run: python -m src.cli build-research-db")
        else:
            one_minute = bars["bars_1m"]
            parts = [f"1m {one_minute['first_ts'][:10]} → {one_minute['last_ts'][:10]}" if one_minute["first_ts"] else "1m empty"]
            if one_minute["rows"] == 0:
                add("bars", "error", "Empty", "The 1m bar view holds no rows.")
            else:
                found = tuple(sorted(item["instrument"] for item in one_minute["instruments"]))
                if found != EXPECTED_INSTRUMENTS:
                    add("bars", "warning", "Instruments incomplete",
                        f"1m bars cover {', '.join(found) or 'no instruments'}; expected {', '.join(EXPECTED_INSTRUMENTS)}.")
            one_second = bars["bars_1s"]
            if not one_second.get("available"):
                if one_second.get("reason") == "missing":
                    add("bars", "info", "1s bars not present",
                        "No 1s bar view exists, so 1s-resolution replay is unavailable.")
                else:
                    add("bars", "warning", "1s bars unreadable", f"1s bars could not be read: {one_second.get('error')}")
            elif one_second["rows"] == 0:
                add("bars", "info", "1s bars empty", "The 1s bar view holds no rows, so 1s-resolution replay is unavailable.")
            else:
                parts.append(f"1s {one_second['first_ts'][:10]} → {one_second['last_ts'][:10]}")
                if one_minute["first_ts"] and one_second["first_ts"] and one_second["first_ts"] > one_minute["first_ts"]:
                    early = self._setups_before(one_second["first_ts"])
                    scope = f"{early:,} of {setup_total:,} setups predate it" if (early is not None and setup_total) else "earlier setups predate it"
                    add("bars", "info", "1s history starts later than 1m",
                        f"1s bars begin {one_second['first_ts'][:10]} and 1m bars begin {one_minute['first_ts'][:10]} (UTC); "
                        f"{scope}. This is expected: 1s-resolution replay applies only to later setups.")
            facts["bars"] = " · ".join(parts)

        # Fixed-R results
        fixed = self.section("fixed_r")
        if not fixed.get("available"):
            unavailable("fixed_r", "Fixed-R results", fixed, required=True)
        else:
            reverse = self.section("reverse")
            targets = fixed["available_targets"]
            facts["fixed_r"] = (
                f"{fixed['rows']:,} results · {len(targets)} target{'s' if len(targets) != 1 else ''}"
                + (f" ({', '.join(_target_text(t) for t in targets)})" if targets else "")
            )
            if fixed["rows"] == 0:
                add("fixed_r", "warning", "Not generated", "No fixed-R results are stored, so the Explorer and Research have nothing to read.")
            else:
                partial = [
                    ("original" if source is fixed else "reverse", item)
                    for source in (fixed, reverse) if source.get("available", True)
                    for item in source["configurations"]
                    if item["resolution"] == DEFAULT_RESOLUTION and item["matched_setups"] is not None and not item["complete"]
                ]
                if partial:
                    direction, item = partial[0]
                    more = f" (+{len(partial) - 1} more)" if len(partial) > 1 else ""
                    add("fixed_r", "warning", "Partial coverage",
                        f"{direction.capitalize()} {_target_text(item['target_r'])} covers {item['matched_setups']:,} of "
                        f"{setup_total:,} setups{more}." if setup_total else f"{len(partial)} configuration(s) are partial.")
                unmatched = fixed.get("unmatched_rows") or 0
                if unmatched:
                    add("fixed_r", "warning", "Stale results",
                        f"{unmatched:,} stored results reference setups that are not in the canonical set.")

        # Setup features
        features = self.section("features")
        if not features.get("available"):
            unavailable("features", "Setup features", features, required=False)
        else:
            expected = features["expected_version"]
            facts["features"] = f"{features['current_rows']:,} rows · {expected}"
            build_hint = " Rebuild: python -m src.cli build-setup-features"
            if not features["present"] or features["rows"] == 0:
                add("features", "warning", "Not built", f"setup_features has not been built.{build_hint}")
            elif features["current_rows"] == 0:
                stored = ", ".join(item["version"] for item in features["versions"])
                add("features", "warning", "Outdated", f"Stored version {stored}; current is {expected}.{build_hint}")
            else:
                if setup_total and features["current_rows"] < setup_total:
                    add("features", "warning", "Partial coverage",
                        f"{features['current_rows']:,} of {setup_total:,} setups have {expected} features.{build_hint}")
                build = features.get("build") or {}
                if setup_total and build.get("canonical_setups") not in (None, setup_total):
                    add("features", "warning", "Built for different setups",
                        f"Features were built for {build['canonical_setups']:,} setups; the canonical set now holds {setup_total:,}.{build_hint}")

        # Managed replay results
        managed = self.section("managed")
        if not managed.get("available"):
            unavailable("managed", "Managed results", managed, required=False)
        else:
            judged = [item for item in managed["configurations"] if item["resolution"] == DEFAULT_RESOLUTION]
            facts["managed"] = f"{len(managed['configurations'])} cached configurations · {managed['rows']:,} results"
            if not managed["configurations"]:
                add("managed", "info", "None generated",
                    "Break-even results are generated on demand from a candidate workspace.", notable=False, pill=True)
            elif managed["incomplete_configurations"]:
                first = next(item for item in judged if not item["complete"])
                add("managed", "warning", "Incomplete cache",
                    f"{managed['incomplete_configurations']} of {len(judged)} managed configuration(s) cover fewer than all setups "
                    f"(for example {_target_text(first['target_r'])} {first['direction_mode']} BE {first['break_even_trigger_r']:g}R: "
                    f"{first['matched_setups']:,} of {setup_total:,}). Regenerate it from a candidate workspace."
                    if setup_total else "Some managed configurations are incomplete.")

        # Failed background jobs
        try:
            for manager in job_snapshot()["managers"]:
                state = manager["state"]
                if state and state["job_state"] == "failed":
                    add("jobs", "warning", f"{manager['title']} failed",
                        f"The last {manager['title'].lower()} job failed: {state.get('error') or state.get('message') or 'no detail recorded'}")
        except Exception as exc:  # pragma: no cover - job snapshot guards each manager itself
            add("jobs", "unavailable", "Unavailable", f"Job state could not be read: {_error_text(exc)}")

        return {"findings": findings, "facts": facts}

    def _build_health(self) -> dict[str, Any]:
        assessment = self.section("assessment")
        labels = (
            ("database", "Research database", "Healthy"),
            ("setups", "Canonical setups", "Healthy"),
            ("bars", "Market bars", "Available"),
            ("fixed_r", "Fixed-R results", "Healthy"),
            ("features", "Setup features", "Available"),
            ("managed", "Managed results", "Available"),
        )
        checks = []
        for check, label, ok_label in labels:
            own = [item for item in assessment["findings"] if item["check"] == check]
            driving = max((item for item in own if item["pill"]), key=lambda item: _SEVERITY[item["level"]], default=None)
            if driving is None:
                status, state_label, detail = "ok", ok_label, assessment["facts"].get(check, "")
            else:
                status, state_label, detail = driving["level"], driving["title"], driving["detail"]
            notes = [item["detail"] for item in own if not item["pill"]]
            checks.append({
                "id": check, "label": label, "status": status, "state_label": state_label,
                "detail": detail, "note": notes[0] if notes else None,
            })
        return {"checks": checks, "status": self._overall(checks)}

    @staticmethod
    def _overall(items: Sequence[dict[str, Any]], key: str = "status") -> str:
        worst = max((_SEVERITY[item[key]] for item in items), default=0)
        if worst >= _SEVERITY["error"]:
            return "error"
        if worst >= _SEVERITY["unavailable"]:
            return "warning"
        return "ok"

    def _build_warnings(self) -> dict[str, Any]:
        order = {"error": 0, "warning": 1, "info": 2}
        items = []
        for finding in self.section("assessment")["findings"]:
            if not finding["notable"]:
                continue
            level = "warning" if finding["level"] == "unavailable" else finding["level"]
            items.append({
                "id": f"{finding['check']}:{finding['title']}".lower().replace(" ", "_"),
                "level": level, "check": finding["check"],
                "title": finding["title"], "detail": finding["detail"],
            })
        items.sort(key=lambda item: order[item["level"]])
        levels = {item["level"] for item in items}
        status = "error" if "error" in levels else "warning" if "warning" in levels else "ok"
        return {"items": items, "status": status}

    def _setups_before(self, first_ts: str) -> int | None:
        try:
            return int(self.rows("SELECT count(*) FROM setups WHERE order_creation_ts < CAST(? AS TIMESTAMPTZ)", [first_ts])[0][0])
        except Exception:
            return None

    # -- environment and Overview-only sections -----------------------------

    def _build_environment(self) -> dict[str, Any]:
        return {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "platform": platform.system(),
            "packages": {
                name: (duckdb.__version__ if name == "duckdb" else _package_version(name))
                for name in ("duckdb", "flask", "pandas", "numpy", "pyarrow")
            },
            "server_started_at": STARTED_AT,
        }

    def _build_dataset(self) -> dict[str, Any]:
        """Headline counts for the Overview; each metric degrades on its own."""
        def metric(section: str, key: str) -> Any:
            node = self.section(section)
            return node.get(key) if node.get("available", True) else None

        return {
            "setups": metric("setups", "rows"),
            "first_session": metric("setups", "first_session"),
            "last_session": metric("setups", "last_session"),
            "fixed_r_targets": metric("fixed_r", "available_targets"),
            "fixed_r_rows": metric("fixed_r", "rows"),
            "managed_rows": metric("managed", "rows"),
            "combination_runs": metric("combination", "runs"),
            "walkforward_runs": metric("walkforward", "runs"),
            "stability_runs": metric("stability", "runs"),
        }

    def _build_activity(self) -> dict[str, Any]:
        def latest(section: str) -> dict[str, Any]:
            node = self.section(section)
            if not node.get("available", True):
                return {"available": False, "error": node.get("error"), "runs": None, "latest": None}
            if node.get("latest_error"):
                return {"available": False, "error": node["latest_error"], "runs": node.get("runs"), "latest": None}
            entry = dict(node.get("latest") or {}) or None
            if entry:
                if section == "stability":
                    entry["href"] = _run_href(entry.get("source_run_id")) or "/research/legacy"
                elif section == "walkforward":
                    entry["href"] = "/research/walkforward"
                else:
                    entry["href"] = _run_href(entry.get("run_id"))
            return {"available": True, "error": None, "runs": node.get("runs"), "latest": entry}

        return {
            "combination": latest("combination"),
            "walkforward": latest("walkforward"),
            "stability": latest("stability"),
        }


# ---------------------------------------------------------------------------
# Public builders
# ---------------------------------------------------------------------------

_GROUPS: dict[str, dict[str, str]] = {
    "datasets": {"setups": "setups", "bars_1m": "bars_1m", "bars_1s": "bars_1s"},
    "derived": {"setup_features": "features"},
    "replay": {"fixed_r": "fixed_r", "reverse": "reverse", "slipped": "slipped", "managed": "managed"},
    "research": {"combination": "combination", "stability": "stability", "walkforward": "walkforward", "reviews": "reviews"},
}


def build_overview(con: duckdb.DuckDBPyConnection, *, database_file: str = "") -> dict[str, Any]:
    """Headline dataset counts, latest research activity, recent runs and data health."""
    snapshot = StatusSnapshot(con, database_file=database_file)
    health = snapshot.section("health")
    return {
        "generated_at": _now().isoformat(timespec="seconds"),
        "dataset": snapshot.section("dataset"),
        "activity": snapshot.section("activity"),
        "recent_runs": snapshot.section("recent_runs"),
        "health": health,
    }


def build_system_status(
    con: duckdb.DuckDBPyConnection | None,
    *,
    database_file: str = "",
    sections: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The full System snapshot, or only the requested ``sections``.

    ``con`` may be None when only ``jobs`` is requested: job state lives in memory.
    """
    wanted = tuple(SYSTEM_SECTIONS if sections is None else sections)
    unknown = [name for name in wanted if name not in SYSTEM_SECTIONS]
    if unknown:
        raise ValueError(f"Unknown system section(s): {', '.join(unknown)}")

    snapshot = StatusSnapshot(con, database_file=database_file)
    out: dict[str, Any] = {"generated_at": _now().isoformat(timespec="seconds")}
    for name in wanted:
        if name in _GROUPS:
            out[name] = {public: snapshot.section(internal) for public, internal in _GROUPS[name].items()}
        elif name == "jobs":
            try:
                out["jobs"] = job_snapshot()
            except Exception as exc:
                out["jobs"] = {"available": False, "reason": "error", "error": _error_text(exc)}
        elif name == "warnings":
            warnings = snapshot.section("warnings")
            out["warnings"] = warnings.get("items", [])
            out["status"] = warnings.get("status", "warning")
        else:
            out[name] = snapshot.section(name)
    return out
