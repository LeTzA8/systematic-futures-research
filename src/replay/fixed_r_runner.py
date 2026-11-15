"""Single-flight background manager for explicit canonical Fixed-R replays."""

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
    fixed_r_results_cache_status,
    run_fixed_r_all_setups,
)
from src.research_db import init_research_db


RUNNING_STATUSES = frozenset({"PREPARING", "RUNNING"})


class FixedRReplayBusyError(RuntimeError):
    """A different Fixed-R replay already owns the single writer slot."""


@dataclass(frozen=True, slots=True)
class FixedRReplayConfig:
    target_r: float
    execution_model_version: str = "v1"
    resolution: str = "1m"

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "FixedRReplayConfig":
        try:
            target_r = float(data.get("target_r"))
        except (TypeError, ValueError) as exc:
            raise ValueError("target_r must be a valid number") from exc
        version = str(data.get("execution_model_version", "v1")).strip()
        resolution = str(data.get("resolution", "1m")).strip().lower()
        if not math.isfinite(target_r) or target_r <= 0:
            raise ValueError("target_r must be positive")
        if version != "v1":
            raise ValueError(f"Unsupported execution_model_version '{version}'")
        if resolution not in ("1m", "1s"):
            raise ValueError("resolution must be '1m' or '1s'")
        return cls(target_r, version, resolution)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def job_id(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return f"FR-{hashlib.sha256(raw.encode()).hexdigest()[:12]}"


@dataclass
class FixedRReplayState:
    status: str = "IDLE"
    message: str = "No Fixed-R replay is active."
    job_id: str | None = None
    target_r: float | None = None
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


class FixedRReplayManager:
    """One process-level Fixed-R replay writer with dedupe and cancellation."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = FixedRReplayState()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status in RUNNING_STATUSES

    def cancel_run(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running():
                return {"success": False, "message": "No Fixed-R replay is currently running"}
            self._cancel_flag.set()
            self._state.message = "Cancellation requested; a partial cache will not be marked complete."
            return {"success": True, "message": "Cancellation requested"}

    def _begin(self, config: FixedRReplayConfig) -> tuple[dict[str, Any], bool]:
        with self._lock:
            if self.is_running():
                if self._state.config == config.to_dict():
                    state = self._state.to_dict()
                    state["already_running"] = True
                    return state, False
                raise FixedRReplayBusyError(
                    f"Fixed-R replay {self._state.job_id} is already running for another configuration"
                )
            self._cancel_flag.clear()
            cfg = config.to_dict()
            self._state = FixedRReplayState(
                status="PREPARING",
                message="Checking Fixed-R result coverage...",
                job_id=config.job_id(),
                target_r=config.target_r,
                execution_model_version=config.execution_model_version,
                resolution=config.resolution,
                started_at=datetime.now(timezone.utc).isoformat(),
                config=cfg,
            )
            return self._state.to_dict(), True

    def start_run(
        self,
        config: FixedRReplayConfig,
        db_path: Path | str | None = None,
    ) -> dict[str, Any]:
        """Launch or return existing Fixed-R generation job."""
        state, should_launch = self._begin(config)
        if not should_launch:
            return state

        thread = threading.Thread(
            target=self._background_worker,
            args=(config, db_path),
            name=f"fixed-r-replay-{config.job_id()}",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        return self.get_status()

    def run_sync(
        self,
        config: FixedRReplayConfig,
        con: duckdb.DuckDBPyConnection,
    ) -> dict[str, Any]:
        """Run on an explicitly supplied isolated connection (used by tests and CLI callers)."""
        state, should_run = self._begin(config)
        if not should_run:
            return state
        self._execute(config, con)
        return self.get_status()

    def _background_worker(self, config: FixedRReplayConfig, db_path: Path | str | None) -> None:
        con = None
        try:
            con = init_research_db(db_path) if db_path else init_research_db()
            self._execute(config, con)
        except Exception as exc:
            self._update(
                status="FAILED",
                error=str(exc),
                message=f"Fixed-R replay failed: {exc}",
                completed_at=datetime.now(timezone.utc).isoformat(),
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

    def _execute(self, config: FixedRReplayConfig, con: duckdb.DuckDBPyConnection) -> None:
        started = time.perf_counter()
        try:
            cache = fixed_r_results_cache_status(con, **config.to_dict())
            self._update(total=cache["total"], completed=cache["completed"])
            if cache["available"]:
                self._finish_complete(started, cache, cached=True)
                return

            def cancel_check() -> bool:
                return self._cancel_flag.is_set()

            def progress_callback(completed: int, total: int) -> None:
                elapsed = max(0.001, time.perf_counter() - started)
                pct = round(completed / total * 100.0, 1) if total else 0.0
                rate = completed / elapsed if completed else 0.0
                eta = max(0.0, (total - completed) / rate) if rate > 0 else None
                self._update(
                    status="RUNNING",
                    completed=completed,
                    total=total,
                    progress_pct=pct,
                    runtime_seconds=elapsed,
                    estimated_remaining_seconds=eta,
                    message=f"Replaying canonical setups ({completed}/{total})...",
                )

            self._update(status="RUNNING", message="Generating Fixed-R results...")
            run_fixed_r_all_setups(
                target_r=config.target_r,
                resolution=config.resolution,
                con=con,
                persist=True,
                direction_mode="original",
                break_even_trigger_r=None,
                progress_callback=progress_callback,
                cancel_check=cancel_check,
            )
            cache = fixed_r_results_cache_status(con, **config.to_dict())
            if not cache["available"]:
                raise RuntimeError(
                    f"Fixed-R replay persisted {cache['completed']:,} of {cache['total']:,} required results"
                )
            self._finish_complete(started, cache, cached=False)
        except ReplayCancelledError as exc:
            self._update(
                status="CANCELLED",
                message="Fixed-R replay was cancelled before cache completion.",
                completed_at=datetime.now(timezone.utc).isoformat(),
                runtime_seconds=time.perf_counter() - started,
                estimated_remaining_seconds=None,
                error=str(exc),
            )
        except Exception as exc:
            self._update(
                status="FAILED",
                error=str(exc),
                message=f"Fixed-R replay failed: {exc}",
                completed_at=datetime.now(timezone.utc).isoformat(),
                runtime_seconds=time.perf_counter() - started,
                estimated_remaining_seconds=None,
            )
        finally:
            self._cancel_flag.clear()

    def _finish_complete(self, started: float, cache: dict[str, Any], *, cached: bool) -> None:
        message = (
            "Fixed-R results were already cached."
            if cached
            else f"Generated {cache['completed']:,} Fixed-R results."
        )
        self._update(
            status="COMPLETE",
            message=message,
            completed=cache["completed"],
            total=cache["total"],
            progress_pct=100.0,
            completed_at=datetime.now(timezone.utc).isoformat(),
            runtime_seconds=time.perf_counter() - started,
            estimated_remaining_seconds=0.0,
            cached=cached,
            error=None,
        )

    def reset_for_tests(self) -> None:
        with self._lock:
            if self.is_running():
                raise RuntimeError("Cannot reset a running Fixed-R replay")
            self._state = FixedRReplayState()
            self._cancel_flag.clear()


fixed_r_replay_manager = FixedRReplayManager()
