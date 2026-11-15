"""Single-flight background manager for explicit managed Fixed-R replays."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Mapping

import duckdb

from src.replay.results import (
    ReplayCancelledError,
    managed_results_cache_status,
    run_fixed_r_all_setups,
)
from src.research_db import init_research_db


RUNNING_STATUSES = frozenset({"PREPARING", "RUNNING"})


class ManagedReplayBusyError(RuntimeError):
    """A different managed replay already owns the single writer slot."""


@dataclass(frozen=True, slots=True)
class ManagedReplayConfig:
    target_r: float
    direction_mode: str
    break_even_trigger_r: float
    execution_model_version: str = "v1"
    resolution: str = "1m"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ManagedReplayConfig":
        try:
            target_r = float(data.get("target_r"))
            break_even = float(data.get("break_even_trigger_r"))
        except (TypeError, ValueError) as exc:
            raise ValueError("target_r and break_even_trigger_r must be valid numbers") from exc
        direction = str(data.get("direction_mode", "original")).strip().lower()
        version = str(data.get("execution_model_version", "v1")).strip()
        resolution = str(data.get("resolution", "1m")).strip().lower()
        if not math.isfinite(target_r) or target_r <= 0:
            raise ValueError("target_r must be positive")
        if direction not in ("original", "reverse"):
            raise ValueError("direction_mode must be 'original' or 'reverse'")
        if not math.isfinite(break_even) or break_even <= 0:
            raise ValueError("break_even_trigger_r must be positive")
        if break_even >= target_r:
            raise ValueError("break_even_trigger_r must be strictly less than target_r")
        if version != "v1":
            raise ValueError(f"Unsupported execution_model_version '{version}'")
        if resolution not in ("1m", "1s"):
            raise ValueError("resolution must be '1m' or '1s'")
        return cls(target_r, direction, break_even, version, resolution)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def job_id(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return f"MR-{hashlib.sha256(raw.encode()).hexdigest()[:12]}"


@dataclass
class ManagedReplayState:
    status: str = "IDLE"
    message: str = "No managed replay is active."
    job_id: str | None = None
    target_r: float | None = None
    direction_mode: str | None = None
    break_even_trigger_r: float | None = None
    execution_model_version: str | None = None
    resolution: str | None = None
    completed: int = 0
    total: int = 0
    progress_pct: float = 0.0
    started_at: str | None = None
    completed_at: str | None = None
    runtime_seconds: float = 0.0
    estimated_remaining_seconds: float | None = None
    cached: bool = False
    error: str | None = None
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        elapsed = self.runtime_seconds
        if self.status in RUNNING_STATUSES and self.started_at:
            elapsed = max(
                0.0,
                (datetime.now(timezone.utc) - datetime.fromisoformat(self.started_at)).total_seconds(),
            )
        data["elapsed_seconds"] = elapsed
        data["available"] = self.status == "COMPLETE"
        return data


class ManagedReplayManager:
    """One process-level managed replay writer with dedupe and cancellation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = ManagedReplayState()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status in RUNNING_STATUSES

    def cancel_run(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running():
                return {"success": False, "message": "No managed replay is currently running"}
            self._cancel_flag.set()
            self._state.message = "Cancellation requested; current replay group will finish."
            return {"success": True, "message": "Cancellation requested"}

    def _begin(self, config: ManagedReplayConfig) -> tuple[dict[str, Any], bool]:
        with self._lock:
            if self.is_running():
                if self._state.config == config.to_dict():
                    state = self._state.to_dict()
                    state["already_running"] = True
                    return state, False
                raise ManagedReplayBusyError(
                    f"Managed replay {self._state.job_id} is already running for another configuration"
                )
            self._cancel_flag.clear()
            cfg = config.to_dict()
            self._state = ManagedReplayState(
                status="PREPARING",
                message="Checking managed result coverage...",
                job_id=config.job_id(),
                target_r=config.target_r,
                direction_mode=config.direction_mode,
                break_even_trigger_r=config.break_even_trigger_r,
                execution_model_version=config.execution_model_version,
                resolution=config.resolution,
                started_at=datetime.now(timezone.utc).isoformat(),
                config=cfg,
            )
            return self._state.to_dict(), True

    def start_run(self, config: ManagedReplayConfig, db_path: Path | str) -> dict[str, Any]:
        state, started = self._begin(config)
        if not started:
            return state
        self._thread = threading.Thread(
            target=self._background_worker,
            args=(config, Path(db_path)),
            name="ManagedReplayWorker",
            daemon=True,
        )
        self._thread.start()
        return self.get_status()

    def run_sync(
        self, config: ManagedReplayConfig, con: duckdb.DuckDBPyConnection
    ) -> dict[str, Any]:
        state, started = self._begin(config)
        if not started:
            return state
        self._execute(config, con)
        return self.get_status()

    def _background_worker(self, config: ManagedReplayConfig, db_path: Path) -> None:
        con = None
        try:
            con = init_research_db(db_path)
            self._execute(config, con)
        except Exception as exc:
            self._update(
                status="FAILED",
                message=f"Managed replay failed: {exc}",
                completed_at=datetime.now(timezone.utc).isoformat(),
                error=str(exc),
            )
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass

    def _update(self, **values: Any) -> None:
        with self._lock:
            for key, value in values.items():
                setattr(self._state, key, value)

    def _execute(
        self, config: ManagedReplayConfig, con: duckdb.DuckDBPyConnection
    ) -> None:
        started = time.perf_counter()
        try:
            cache = managed_results_cache_status(con, **config.to_dict())
            self._update(total=cache["total"], completed=cache["completed"])
            if cache["available"]:
                self._finish_complete(started, cache, cached=True)
                return

            def progress(completed: int, total: int) -> None:
                elapsed = max(time.perf_counter() - started, 0.0)
                pct = completed / total * 100.0 if total else 0.0
                eta = None
                if 0 < completed < total and elapsed >= 1.0:
                    eta = (total - completed) / (completed / elapsed)
                self._update(
                    status="RUNNING",
                    message=f"Generating managed results... {completed:,} / {total:,}",
                    completed=completed,
                    total=total,
                    progress_pct=pct,
                    estimated_remaining_seconds=eta,
                )

            self._update(status="RUNNING", message="Generating managed results...")
            run_fixed_r_all_setups(
                target_r=config.target_r,
                resolution=config.resolution,
                con=con,
                persist=True,
                direction_mode=config.direction_mode,
                break_even_trigger_r=config.break_even_trigger_r,
                progress_callback=progress,
                cancel_check=self._cancel_flag.is_set,
            )
            cache = managed_results_cache_status(con, **config.to_dict())
            if not cache["available"]:
                raise RuntimeError(
                    f"Managed replay persisted {cache['completed']:,} of {cache['total']:,} required results"
                )
            self._finish_complete(started, cache, cached=False)
        except ReplayCancelledError as exc:
            runtime = time.perf_counter() - started
            self._update(
                status="CANCELLED",
                message="Managed replay was cancelled before persistence.",
                completed_at=datetime.now(timezone.utc).isoformat(),
                runtime_seconds=runtime,
                estimated_remaining_seconds=None,
                error=str(exc),
            )
        except Exception as exc:
            runtime = time.perf_counter() - started
            self._update(
                status="FAILED",
                message=f"Managed replay failed: {exc}",
                completed_at=datetime.now(timezone.utc).isoformat(),
                runtime_seconds=runtime,
                estimated_remaining_seconds=None,
                error=str(exc),
            )

    def _finish_complete(
        self, started: float, cache: dict[str, Any], *, cached: bool
    ) -> None:
        runtime = time.perf_counter() - started
        message = (
            "Managed results were already cached."
            if cached
            else f"Generated {cache['completed']:,} managed results."
        )
        self._update(
            status="COMPLETE",
            message=message,
            completed=cache["completed"],
            total=cache["total"],
            progress_pct=100.0,
            completed_at=datetime.now(timezone.utc).isoformat(),
            runtime_seconds=runtime,
            estimated_remaining_seconds=0.0,
            cached=cached,
            error=None,
        )

    def reset_for_tests(self) -> None:
        with self._lock:
            if self.is_running():
                raise RuntimeError("Cannot reset a running managed replay")
            self._state = ManagedReplayState()
            self._cancel_flag.clear()


managed_replay_manager = ManagedReplayManager()
