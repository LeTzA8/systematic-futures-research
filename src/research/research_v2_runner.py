"""Thread-safe background execution of Research V2 runs: status, progress, cancel.

Same shape as the Combination Research manager (one active run per process, a worker thread, a status payload the
shell polls), so a long search never blocks a Flask request.  Progress is reported per stage and weighted by how
much compute each stage owns; the heavy stages (screening, full discovery, confirmation) report work done / total.
Cancelling raises inside the engine between tasks and persists nothing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
from typing import Any

from src.research import research_v2_store as store
from src.research.research_v2_config import ResearchV2Config
from src.research.research_v2_engine import (
    STAGE_LABELS,
    STAGE_WEIGHTS,
    STAGES,
    ResearchV2Cancelled,
    ResearchV2ConfigError,
    ResearchV2CoverageError,
    compute_run_id,
    run_research_v2,
)
from src.research_db import DEFAULT_DB_PATH, init_research_db

logger = logging.getLogger("research_v2_runner")

STATUS_IDLE = "IDLE"
STATUS_PREPARING = "PREPARING"
STATUS_COMPLETE = "COMPLETE"
STATUS_FAILED = "FAILED"
STATUS_CANCELLED = "CANCELLED"
_STAGE_STATUS = {
    "masks": "BUILDING MASKS", "replay": "LOADING REPLAY", "setups": "GENERATING SETUPS", "screening": "SCREENING",
    "retention": "SELECTING SURVIVORS", "discovery": "FULL DISCOVERY", "freeze": "FREEZING",
    "confirmation": "CONFIRMATION", "finalize": "FINALIZING",
}
_STATUS_STAGE = {status: stage for stage, status in _STAGE_STATUS.items()}
RUNNING_STATUSES = frozenset({STATUS_PREPARING, *_STAGE_STATUS.values()})
STAGE_ORDER = [key for key, _ in STAGES]


class ResearchV2Busy(RuntimeError):
    """A Research V2 run is already active."""


def progress_percent(stage: str | None, fraction: float) -> float:
    """Whole-run progress from the active stage and its own fraction (stages own a weighted share of the bar)."""
    if stage not in STAGE_WEIGHTS:
        return 0.0
    done = sum(STAGE_WEIGHTS[key] for key in STAGE_ORDER[: STAGE_ORDER.index(stage)])
    return round(min(100.0, (done + STAGE_WEIGHTS[stage] * max(0.0, min(1.0, fraction))) * 100.0), 1)


@dataclass
class RunState:
    status: str = STATUS_IDLE
    message: str = "Ready"
    run_id: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    runtime_seconds: float = 0.0
    progress_pct: float = 0.0
    error: str | None = None
    error_code: str | None = None
    result: dict[str, Any] | None = None
    config: dict[str, Any] = field(default_factory=dict)
    stage: str = "idle"
    stage_label: str = "Ready"
    completed_work: int = 0
    total_work: int = 0
    stage_seconds: dict[str, float] = field(default_factory=dict)
    coverage: dict[str, Any] | None = None
    already_existed: bool = False

    def to_dict(self, *, now: datetime | None = None) -> dict[str, Any]:
        data = asdict(self)
        running = self.status in RUNNING_STATUSES
        if running and self.started_at:
            elapsed = ((now or datetime.now(timezone.utc)) - datetime.fromisoformat(self.started_at)).total_seconds()
        else:
            elapsed = self.runtime_seconds
        elapsed = max(0.0, float(elapsed or 0.0))
        pct = 100.0 if self.status == STATUS_COMPLETE else self.progress_pct
        eta = None
        if running and 5.0 <= pct < 100.0 and elapsed >= 3.0:
            eta = elapsed * (100.0 - pct) / pct
        active = _STATUS_STAGE.get(self.status)
        stages = []
        for key, label in STAGES:
            if self.status == STATUS_COMPLETE:
                state = "done"
            elif active is None:
                state = "pending"
            else:
                state = "done" if STAGE_ORDER.index(key) < STAGE_ORDER.index(active) else ("active" if key == active else "pending")
            stages.append({"key": key, "label": label, "state": state, "seconds": self.stage_seconds.get(key)})
        data.update({"progress_pct": pct, "elapsed_seconds": elapsed, "estimated_remaining_seconds": eta, "stages": stages,
                     "stage": active or self.status.lower(), "stage_label": STAGE_LABELS.get(active, self.status.title())})
        return data


class ResearchV2RunManager:
    """Process-level manager for manual Research V2 runs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = RunState()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status in RUNNING_STATUSES

    def cancel_run(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running():
                return {"success": False, "message": "No Research V2 run is currently active"}
            self._cancel_flag.set()
            self._state.message = "Cancellation requested…"
            return {"success": True, "message": "Cancellation requested"}

    def start_run(self, config: ResearchV2Config, db_path: Path | str = DEFAULT_DB_PATH, *, force: bool = False,
                  coverage: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if self.is_running():
                raise ResearchV2Busy(f"A Research V2 run is already active (status: {self._state.status})")
            self._cancel_flag.clear()
            self._state = RunState(
                status=STATUS_PREPARING, message="Preparing…", started_at=datetime.now(timezone.utc).isoformat(),
                config=config.display(), stage="preparing", stage_label="Preparing", coverage=coverage,
            )
            self._thread = threading.Thread(target=self._worker, args=(config, Path(db_path), force),
                                            name="ResearchV2Worker", daemon=True)
            self._thread.start()
            return self._state.to_dict()

    def _update(self, **values: Any) -> None:
        with self._lock:
            for key, value in values.items():
                setattr(self._state, key, value)

    def _on_progress(self, stage: str, message: str, fraction: float, done: int, total: int) -> None:
        with self._lock:
            self._state.status = _STAGE_STATUS[stage]
            self._state.message = message
            self._state.progress_pct = progress_percent(stage, fraction)
            self._state.completed_work, self._state.total_work = done, total

    def _worker(self, config: ResearchV2Config, db_path: Path, force: bool) -> None:
        started = time.perf_counter()
        con = None
        try:
            con = init_research_db(db_path)
            run_id = compute_run_id(con, config)
            self._update(run_id=run_id)
            if store.run_exists(con, run_id) and not force:
                summary = store.get_run(con, run_id)
                self._update(status=STATUS_COMPLETE, message=f"Run {run_id} already exists for this configuration and data",
                             progress_pct=100.0, completed_at=datetime.now(timezone.utc).isoformat(), already_existed=True,
                             runtime_seconds=time.perf_counter() - started,
                             result={"run_id": run_id, "frozen": summary["result_count"], "already_existed": True})
                return
            result = run_research_v2(con, config, progress=self._on_progress, cancel_check=self._cancel_flag.is_set, run_id=run_id)
            self._on_progress("finalize", "Persisting the frozen results…", 0.5, 0, 0)
            runtime = time.perf_counter() - started
            store.save_run(con, result, runtime_seconds=runtime, replace=force)
            meta = result.metadata
            self._update(
                status=STATUS_COMPLETE, progress_pct=100.0, completed_at=datetime.now(timezone.utc).isoformat(),
                runtime_seconds=runtime, stage_seconds=meta["stage_seconds"],
                message=f"Run {run_id} complete in {runtime:.0f}s: {len(result.rows):,} frozen candidates",
                result={"run_id": run_id, "frozen": len(result.rows), "unique_setups": meta["search"]["unique_masks"],
                        "pairs": meta["setup_risk_direction_pairs"], "survivors": meta["full_discovery"]["survivors"],
                        "stage_seconds": meta["stage_seconds"]},
            )
        except ResearchV2Cancelled:
            self._update(status=STATUS_CANCELLED, message="Run cancelled; nothing was saved.",
                         completed_at=datetime.now(timezone.utc).isoformat(), runtime_seconds=time.perf_counter() - started)
        except ResearchV2CoverageError as exc:
            self._update(status=STATUS_FAILED, message=str(exc), error=str(exc), error_code="replay_coverage_missing",
                         coverage=exc.coverage, completed_at=datetime.now(timezone.utc).isoformat(),
                         runtime_seconds=time.perf_counter() - started)
        except ResearchV2ConfigError as exc:
            self._update(status=STATUS_FAILED, message=str(exc), error=str(exc), error_code="invalid_configuration",
                         completed_at=datetime.now(timezone.utc).isoformat(), runtime_seconds=time.perf_counter() - started)
        except Exception as exc:                      # noqa: BLE001 - a worker thread must report, never die silently
            logger.exception("Research V2 run failed")
            self._update(status=STATUS_FAILED, message=f"Unexpected error: {exc}", error=str(exc), error_code="internal_error",
                         completed_at=datetime.now(timezone.utc).isoformat(), runtime_seconds=time.perf_counter() - started)
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:                     # noqa: BLE001
                    pass


run_manager = ResearchV2RunManager()
