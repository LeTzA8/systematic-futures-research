"""Thread-safe background runner for Automation runs.

Follows the project's background job pattern:
- One active job per process
- Worker thread executes in background
- Periodic status polling
- Cooperative cancellation
- Normalized job state compatible with shell and system status

Results stream to the store while the run evaluates (memory does not grow with the number of configurations), and a run is
visible only once it has completed: a cancelled or failed run leaves nothing behind, and a forced re-run never touches the
existing saved run until the new one is complete.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
from typing import Any

from src.automation import store
from src.automation.config import AutomationConfig
from src.automation.coverage import AutomationCoverageError
from src.automation.engine import AutomationCancelled, run_automation
from src.replay.store_guard import OWNER_AUTOMATION, ReplayStoreBusyError, replay_store_guard
from src.research_db import DEFAULT_DB_PATH, init_research_db

logger = logging.getLogger("automation.runner")

STATUS_IDLE = "IDLE"
STATUS_PREPARING = "PREPARING"
STATUS_PLANNING = "PLANNING"
STATUS_COVERAGE = "COVERAGE"
STATUS_LOADING = "LOADING"
STATUS_DISCOVERY = "DISCOVERY"
STATUS_CONFIRMATION = "CONFIRMATION"
STATUS_FINALIZE = "FINALIZE"
STATUS_COMPLETE = "COMPLETE"
STATUS_FAILED = "FAILED"
STATUS_CANCELLED = "CANCELLED"

RUNNING_STATUSES = frozenset({
    STATUS_PREPARING,
    STATUS_PLANNING,
    STATUS_COVERAGE,
    STATUS_LOADING,
    STATUS_DISCOVERY,
    STATUS_CONFIRMATION,
    STATUS_FINALIZE,
})

STAGE_LABELS = {
    "preparing": "Preparing",
    "planning": "Planning search space",
    "coverage": "Validating replay coverage",
    "loading": "Loading replay trade books",
    "discovery": "Evaluating configurations",
    "confirmation": "Evaluating confirmation",
    "finalize": "Persisting results",
    "complete": "Complete",
    "failed": "Failed",
    "cancelled": "Cancelled",
}


@dataclass
class AutomationRunState:
    status: str = STATUS_IDLE
    message: str = "Ready"
    run_id: str | None = None
    started_at: str | None = None
    completed_at: str | None = None
    runtime_seconds: float = 0.0
    progress_pct: float = 0.0
    error: str | None = None
    error_code: str | None = None
    stage: str = "idle"
    stage_label: str = "Ready"
    completed_work: int = 0
    total_work: int = 0
    config: dict[str, Any] = field(default_factory=dict)
    coverage: dict[str, Any] | None = None
    result: dict[str, Any] | None = None

    def to_dict(self, *, now: datetime | None = None) -> dict[str, Any]:
        data = asdict(self)
        running = self.status in RUNNING_STATUSES
        if running and self.started_at:
            elapsed = ((now or datetime.now(timezone.utc)) - datetime.fromisoformat(self.started_at)).total_seconds()
        else:
            elapsed = self.runtime_seconds
        elapsed = max(0.0, float(elapsed or 0.0))

        job_state = "running" if running else (
            "complete" if self.status == STATUS_COMPLETE else (
                "cancelled" if self.status == STATUS_CANCELLED else (
                    "failed" if self.status == STATUS_FAILED else "idle"
                )
            )
        )

        pct = 100.0 if self.status == STATUS_COMPLETE else self.progress_pct

        workspace_href = f"/automation/runs/{self.run_id}" if (self.run_id and not running) else "/automation"

        data.update({
            "job_state": job_state,
            "cancelling": "Cancellation requested" in self.message,
            "progress_pct": pct,
            "elapsed_seconds": None if job_state == "idle" else elapsed,
            "stage_label": STAGE_LABELS.get(self.stage, self.stage.title()),
            "workspace_href": workspace_href,
        })
        return data


class AutomationRunManager:
    """Process-level singleton manager for Automation background runs."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = AutomationRunState()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status in RUNNING_STATUSES

    def cancel_run(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running():
                return {"success": False, "message": "No Automation run is currently active"}
            self._cancel_flag.set()
            self._state.message = "Cancellation requested…"
            return {"success": True, "message": "Cancellation requested"}

    def start_run(
        self,
        config: AutomationConfig,
        db_path: Path | str = DEFAULT_DB_PATH,
        *,
        force: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if self.is_running():
                raise RuntimeError(f"An Automation run is already active (status: {self._state.status})")
            # A run reads stored replay for its whole duration: it must not overlap a replay coverage build (which writes it).
            try:
                replay_store_guard.acquire_shared(OWNER_AUTOMATION)
            except ReplayStoreBusyError as exc:
                raise RuntimeError(str(exc)) from exc

            self._cancel_flag.clear()
            run_id = config.run_id()
            self._state = AutomationRunState(
                status=STATUS_PREPARING,
                message="Preparing Automation run...",
                run_id=run_id,
                started_at=datetime.now(timezone.utc).isoformat(),
                config=config.display(),
                stage="preparing",
                stage_label="Preparing",
                total_work=config.size()["total_configurations"],
            )
            self._thread = threading.Thread(
                target=self._worker,
                args=(config, Path(db_path), force),
                name="AutomationWorker",
                daemon=True,
            )
            try:
                self._thread.start()
            except BaseException:
                replay_store_guard.release(OWNER_AUTOMATION)
                raise
            return self._state.to_dict()

    def _update(self, **values: Any) -> None:
        with self._lock:
            for key, value in values.items():
                setattr(self._state, key, value)

    def _on_progress(self, stage: str, message: str, fraction: float, done: int, total: int) -> None:
        with self._lock:
            self._state.stage = stage
            self._state.status = stage.upper()
            self._state.message = message
            self._state.progress_pct = round(min(100.0, max(0.0, fraction * 100.0)), 1)
            self._state.completed_work = done
            if total > 0:
                self._state.total_work = total

    def _worker(self, config: AutomationConfig, db_path: Path, force: bool) -> None:
        started = time.perf_counter()
        con = None
        writer = None
        run_id = config.run_id()
        try:
            con = init_research_db(db_path)
            if store.run_exists(con, run_id) and not force:
                self._update(
                    status=STATUS_COMPLETE,
                    message=f"Run {run_id} already exists",
                    progress_pct=100.0,
                    completed_at=datetime.now(timezone.utc).isoformat(),
                    runtime_seconds=time.perf_counter() - started,
                    result={"run_id": run_id, "already_existed": True},
                )
                return

            writer = store.RunWriter(con, run_id, replace=force)
            result = run_automation(
                con,
                config,
                progress_callback=self._on_progress,
                cancel_check=self._cancel_flag.is_set,
                row_sink=writer.append,
            )

            runtime = time.perf_counter() - started
            writer.commit(result, runtime_seconds=runtime)
            writer = None

            self._update(
                status=STATUS_COMPLETE,
                stage="complete",
                progress_pct=100.0,
                completed_at=datetime.now(timezone.utc).isoformat(),
                runtime_seconds=runtime,
                message=f"Run {run_id} complete in {runtime:.0f}s: {result.metadata['rows_streamed']:,} configurations evaluated",
                result={
                    "run_id": run_id,
                    "configurations": result.metadata["rows_streamed"],
                    "runtime_seconds": runtime,
                },
            )
        except AutomationCancelled:
            # Rows were streamed to a staging area; abort removes them.  The saved run (on a forced re-run) was never touched.
            runtime = time.perf_counter() - started
            self._update(
                status=STATUS_CANCELLED,
                stage="cancelled",
                message="Run cancelled; nothing was saved.",
                completed_at=datetime.now(timezone.utc).isoformat(),
                runtime_seconds=runtime,
            )
        except AutomationCoverageError as exc:
            runtime = time.perf_counter() - started
            self._update(
                status=STATUS_FAILED,
                stage="failed",
                message=str(exc),
                error=str(exc),
                error_code="replay_coverage_missing",
                coverage=exc.coverage,
                completed_at=datetime.now(timezone.utc).isoformat(),
                runtime_seconds=runtime,
            )
        except Exception as exc:
            logger.exception("Automation run failed")
            runtime = time.perf_counter() - started
            self._update(
                status=STATUS_FAILED,
                stage="failed",
                message=f"Run error: {exc}",
                error=str(exc),
                error_code="internal_error",
                completed_at=datetime.now(timezone.utc).isoformat(),
                runtime_seconds=runtime,
            )
        finally:
            replay_store_guard.release(OWNER_AUTOMATION)
            if writer is not None:
                writer.abort()
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass


automation_manager = AutomationRunManager()
