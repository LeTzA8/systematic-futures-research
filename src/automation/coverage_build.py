"""Background job that builds the stored replay layers a coverage plan found missing.

This is infrastructure work, not research: it materialises replay, it does not evaluate configurations, and it never creates an
Automation run.  It follows the project's background-job pattern (one active job per process, a worker thread, polled status,
cooperative cancellation, the normalized job shape the shell Jobs indicator reads) but is a job of its own
(``kind = "replay_coverage"``), so a coverage build never makes Automation look like it is running, and never starts it.

Safety, in the order a failure would hurt:

* the job builds ONLY the layers of the plan the user confirmed (``confirmed_steps``): the server recomputes the plan from the
  request, and a layer the user did not see is refused (``PlanChangedError``), never built;
* every layer is built by the shared builder (:func:`src.replay.layer_builder.build_layer`) that computes in memory and persists
  with one upsert, so cancelling or failing mid-layer writes nothing for that layer; layers finished before it stay stored and
  complete, and nothing existing is deleted;
* a layer another process completed since the plan is detected and skipped, so repeating the request is harmless;
* the job holds the replay store exclusively (``replay_store_guard``), so it never overlaps an Automation run or another build;
* "complete" is never assumed from a builder returning: each layer is re-read, and at the end the SAME coverage preflight the
  planner uses is rerun on the frozen configuration; the job is COMPLETE only if every requested stored layer is really there.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
import time
from typing import Any, Optional, Sequence

import duckdb

from src.automation.coverage import check_replay_coverage
from src.automation.coverage_plan import ROLE_PREREQUISITE, BuildStep, PlanContext, layer_is_complete
from src.replay.layer_builder import build_layer
from src.replay.results import ReplayCancelledError
from src.replay.store_guard import OWNER_COVERAGE_BUILD, ReplayStoreBusyError, replay_store_guard
from src.research_db import DEFAULT_DB_PATH, init_research_db

logger = logging.getLogger("automation.coverage_build")

STATUS_IDLE = "IDLE"
STATUS_PREPARING = "PREPARING"
STATUS_PLANNING = "PLANNING"
STATUS_PREREQUISITES = "PREREQUISITES"
STATUS_BUILDING = "BUILDING"
STATUS_VALIDATING = "VALIDATING"
STATUS_COMPLETE = "COMPLETE"
STATUS_FAILED = "FAILED"
STATUS_CANCELLED = "CANCELLED"

RUNNING_STATUSES = frozenset({STATUS_PREPARING, STATUS_PLANNING, STATUS_PREREQUISITES, STATUS_BUILDING, STATUS_VALIDATING})

STAGE_LABELS = {
    "idle": "Ready",
    "preparing": "Preparing",
    "planning": "Planning",
    "prerequisites": "Building prerequisites",
    "building": "Building replay",
    "validating": "Validating coverage",
    "complete": "Completed",
    "failed": "Failed",
    "cancelled": "Cancelled",
}

PENDING, ACTIVE, DONE, SKIPPED, FAILED_STEP, CANCELLED_STEP, NOT_RUN = (
    "pending", "building", "done", "skipped", "failed", "cancelled", "not_run")

NOTHING_TO_BUILD_MESSAGE = "Nothing to build. Coverage is already complete."


class CoverageBuildBusyError(RuntimeError):
    """A different coverage build already owns the single writer slot."""


class PlanChangedError(ValueError):
    """The server's plan contains layers the user did not confirm (the coverage changed, or the request did)."""

    def __init__(self, message: str, unconfirmed: Sequence[str]) -> None:
        super().__init__(message)
        self.unconfirmed = list(unconfirmed)


class _StepFailed(RuntimeError):
    def __init__(self, step: BuildStep, reason: str) -> None:
        super().__init__(reason)
        self.step = step
        self.reason = reason


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class CoverageBuildState:
    status: str = STATUS_IDLE
    message: str = "No replay coverage build is active."
    job_id: Optional[str] = None
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    runtime_seconds: float = 0.0
    progress_pct: float = 0.0
    stage: str = "idle"
    completed_work: int = 0                 # layers finished (built or skipped)
    total_work: int = 0                     # layers in the frozen plan
    current_step: Optional[dict[str, Any]] = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None
    error_code: Optional[str] = None
    failed_step: Optional[str] = None
    verification: Optional[dict[str, Any]] = None
    config: dict[str, Any] = field(default_factory=dict)
    cancellable: bool = True
    nothing_to_build: bool = False
    already_running: bool = False

    def to_dict(self, *, now: Optional[datetime] = None) -> dict[str, Any]:
        data = asdict(self)
        running = self.status in RUNNING_STATUSES
        if running and self.started_at:
            elapsed = ((now or datetime.now(timezone.utc)) - datetime.fromisoformat(self.started_at)).total_seconds()
        else:
            elapsed = self.runtime_seconds
        job_state = "running" if running else {
            STATUS_COMPLETE: "complete", STATUS_CANCELLED: "cancelled", STATUS_FAILED: "failed",
        }.get(self.status, "idle")
        data.update({
            "job_state": job_state,
            "cancelling": running and "Cancellation requested" in self.message,
            "progress_pct": 100.0 if self.status == STATUS_COMPLETE else self.progress_pct,
            "elapsed_seconds": None if job_state == "idle" else max(0.0, float(elapsed or 0.0)),
            "stage_label": STAGE_LABELS.get(self.stage, self.stage.title()),
            "workspace_href": "/automation/new",
        })
        return data


@dataclass
class _Frozen:
    """What the job was started with.  Nothing the browser sends after the start can change it."""

    steps: tuple[BuildStep, ...]
    context: PlanContext


class CoverageBuildManager:
    """Process-level singleton manager for replay coverage builds."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._cancel_flag = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state = CoverageBuildState()
        self._frozen: Optional[_Frozen] = None

    # -- status ---------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    def is_running(self) -> bool:
        with self._lock:
            return self._state.status in RUNNING_STATUSES

    def cancel_run(self) -> dict[str, Any]:
        with self._lock:
            if not self.is_running():
                return {"success": False, "message": "No replay coverage build is currently running"}
            self._cancel_flag.set()
            self._state.message = (
                "Cancellation requested; the layer being built will not be written, and layers already finished are kept."
            )
            return {"success": True, "message": "Cancellation requested"}

    def _update(self, **values: Any) -> None:
        with self._lock:
            for key, value in values.items():
                setattr(self._state, key, value)

    def _set_step(self, key: str, **values: Any) -> None:
        with self._lock:
            for step in self._state.steps:
                if step["key"] == key:
                    step.update(values)

    def _mark_not_run(self) -> None:
        """A job that stopped early leaves its remaining layers as 'not run' (never 'waiting' forever)."""
        with self._lock:
            for step in self._state.steps:
                if step["status"] == PENDING:
                    step["status"] = NOT_RUN

    # -- start ----------------------------------------------------------

    def _effective_steps(self, context: PlanContext, confirmed_steps: Sequence[str]) -> tuple[BuildStep, ...]:
        """The plan's steps, provided the user confirmed every one of them (a step that completed meanwhile just drops out)."""
        confirmed = {str(key) for key in confirmed_steps}
        unconfirmed = [step for step in context.plan.steps if step.key not in confirmed]
        if unconfirmed:
            raise PlanChangedError(
                "The replay that would be built has changed since it was confirmed: "
                + ", ".join(step.layer.label for step in unconfirmed) + ". Review the new plan and confirm it.",
                [step.key for step in unconfirmed],
            )
        return context.plan.steps

    def _claim_store(self) -> None:
        from src.replay.fixed_r_runner import fixed_r_replay_manager
        from src.replay.managed_runner import managed_replay_manager

        replay_store_guard.acquire_exclusive(OWNER_COVERAGE_BUILD)
        for label, manager in (("Fixed-R replay", fixed_r_replay_manager), ("Managed replay", managed_replay_manager)):
            if manager.is_running():
                replay_store_guard.release(OWNER_COVERAGE_BUILD)
                raise ReplayStoreBusyError(f"Another replay build is already running ({label}).", label)

    def _begin(self, context: PlanContext, confirmed_steps: Sequence[str]) -> tuple[dict[str, Any], bool]:
        """Freeze the plan and claim the writer slot.  ``(state, launch)``; ``launch`` is False for nothing-to-build / duplicate."""
        steps = self._effective_steps(context, confirmed_steps)
        with self._lock:
            plan_id = context.plan.plan_id
            if self.is_running():
                if self._state.job_id == plan_id and steps:
                    state = self._state.to_dict()
                    state["already_running"] = True
                    return state, False
                raise CoverageBuildBusyError(
                    f"Coverage build {self._state.job_id} is already running; wait for it to finish (or cancel it) first.")
            if not steps:
                return CoverageBuildState(
                    status=STATUS_COMPLETE, message=NOTHING_TO_BUILD_MESSAGE, stage="complete", progress_pct=100.0,
                    nothing_to_build=True, job_id=plan_id).to_dict(), False
            self._claim_store()
            self._cancel_flag.clear()
            self._frozen = _Frozen(steps, context)
            self._state = CoverageBuildState(
                status=STATUS_PREPARING, message="Preparing the replay coverage build…", job_id=plan_id, started_at=_now(),
                stage="preparing", total_work=len(steps),
                steps=[{"key": s.key, "label": s.layer.label, "role": s.role, "direction": s.layer.direction,
                        "target_r": s.layer.target_r, "penalty_profile": s.layer.penalty_profile, "status": PENDING,
                        "setups_done": 0, "setups_total": None, "seconds": None, "error": None} for s in steps],
                config={"plan_id": plan_id, "layers": len(steps)},
            )
            return self._state.to_dict(), True

    def start(self, context: PlanContext, confirmed_steps: Sequence[str], db_path: Path | str = DEFAULT_DB_PATH) -> dict[str, Any]:
        """Launch the build in a worker thread (or return the identical build that is already running / nothing to build)."""
        state, launch = self._begin(context, confirmed_steps)
        if not launch:
            return state
        try:
            thread = threading.Thread(
                target=self._worker, args=(Path(db_path),), name="ReplayCoverageBuildWorker", daemon=True)
            self._thread = thread
            thread.start()
        except BaseException:
            replay_store_guard.release(OWNER_COVERAGE_BUILD)
            self._update(status=STATUS_FAILED, stage="failed", error="The build worker could not be started",
                         error_code="internal_error", message="The build worker could not be started")
            raise
        return self.get_status()

    def run_sync(self, context: PlanContext, confirmed_steps: Sequence[str], con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
        """Run on an explicitly supplied connection (tests, and the dashboard's synchronous mode on an in-memory database)."""
        state, launch = self._begin(context, confirmed_steps)
        if not launch:
            return state
        try:
            self._execute(con)
        finally:
            replay_store_guard.release(OWNER_COVERAGE_BUILD)
        return self.get_status()

    # -- worker ---------------------------------------------------------

    def _worker(self, db_path: Path) -> None:
        con = None
        try:
            con = init_research_db(db_path)
            self._execute(con)
        except Exception as exc:                                   # the connection itself could not be opened
            logger.exception("Replay coverage build failed to start")
            self._update(status=STATUS_FAILED, stage="failed", error=str(exc), error_code="internal_error",
                         message=f"Replay coverage build failed: {exc}", completed_at=_now())
        finally:
            replay_store_guard.release(OWNER_COVERAGE_BUILD)
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass

    def _check_cancel(self) -> None:
        if self._cancel_flag.is_set():
            raise ReplayCancelledError("Replay coverage build cancelled")

    def _execute(self, con: duckdb.DuckDBPyConnection) -> None:
        started = time.perf_counter()
        frozen = self._frozen
        assert frozen is not None
        steps = frozen.steps
        total = len(steps)
        done = 0
        current: Optional[BuildStep] = None
        try:
            self._update(status=STATUS_PLANNING, stage="planning",
                         message="Re-checking which replay layers are still missing…")
            todo: list[BuildStep] = []
            for step in steps:
                ids = frozen.context.ids_by_direction.get(step.layer.direction, ())
                if layer_is_complete(con, step.layer, ids):          # another process built it since the plan
                    done += 1
                    self._set_step(step.key, status=SKIPPED, error=None)
                else:
                    todo.append(step)
            self._update(completed_work=done, progress_pct=round(done / total * 100.0, 1) if total else 0.0)

            for step in todo:
                current = step
                self._check_cancel()
                prerequisite = step.role == ROLE_PREREQUISITE
                stage = "prerequisites" if prerequisite else "building"
                position = done + 1
                self._update(
                    status=STATUS_PREREQUISITES if prerequisite else STATUS_BUILDING, stage=stage,
                    current_step={"key": step.key, "label": step.layer.label, "role": step.role, "index": position, "total": total},
                    message=f"{'Building prerequisite' if prerequisite else 'Building'} {step.layer.label} ({position} of {total})…",
                )
                self._set_step(step.key, status=ACTIVE)
                step_started = time.perf_counter()

                def progress(completed: int, step_total: int, _key=step.key, _base=done) -> None:
                    fraction = completed / step_total if step_total else 0.0
                    with self._lock:
                        self._state.progress_pct = round(min(100.0, (_base + fraction) / total * 100.0), 1)
                    self._set_step(_key, setups_done=completed, setups_total=step_total)

                try:
                    build_layer(con, step.layer, progress_callback=progress, cancel_check=self._cancel_flag.is_set)
                    ids = frozen.context.ids_by_direction.get(step.layer.direction, ())
                    if not layer_is_complete(con, step.layer, ids):
                        raise RuntimeError(f"the builder returned but {step.layer.label} is not stored for every requested opportunity")
                except ReplayCancelledError:
                    raise
                except Exception as exc:
                    raise _StepFailed(step, str(exc)) from exc
                done += 1
                self._set_step(step.key, status=DONE, seconds=round(time.perf_counter() - step_started, 1), error=None)
                self._update(completed_work=done, progress_pct=round(done / total * 100.0, 1))
            current = None

            self._update(status=STATUS_VALIDATING, stage="validating", current_step=None,
                         message="Re-running the coverage preflight on the confirmed request…")
            coverage = check_replay_coverage(con, frozen.context.config, matches_by_setup=frozen.context.matches_by_setup)
            verification = self._verification(coverage)
            runtime = time.perf_counter() - started
            if verification["stored_complete"]:
                self._update(
                    status=STATUS_COMPLETE, stage="complete", progress_pct=100.0, completed_at=_now(), runtime_seconds=runtime,
                    verification=verification, error=None, error_code=None,
                    message=("Replay coverage is complete (verified by re-running the preflight)."
                             if verification["all_covered"] else
                             "Replay coverage is complete, but managed exits still lack their one-minute bars; Automation stays blocked."),
                )
            else:
                labels = ", ".join(r["label"] for r in verification["remaining_stored"][:6])
                self._update(
                    status=STATUS_FAILED, stage="failed", completed_at=_now(), runtime_seconds=runtime, verification=verification,
                    error_code="coverage_still_incomplete",
                    error=f"The build finished but the coverage preflight still reports missing replay for: {labels}",
                    message=f"The build finished but coverage is still incomplete: {labels}",
                )
        except ReplayCancelledError:
            if current is not None:
                self._set_step(current.key, status=CANCELLED_STEP)
            self._mark_not_run()
            self._update(
                status=STATUS_CANCELLED, stage="cancelled", current_step=None, completed_at=_now(),
                runtime_seconds=time.perf_counter() - started, error=None,
                message=("Build cancelled. The layer being built was not written; layers finished before the cancel are kept "
                         "and complete."),
            )
        except _StepFailed as exc:
            label = exc.step.layer.label
            self._set_step(exc.step.key, status=FAILED_STEP, error=exc.reason)
            self._mark_not_run()
            logger.error("Replay coverage build failed while generating %s: %s", label, exc.reason)
            self._update(
                status=STATUS_FAILED, stage="failed", current_step=None, completed_at=_now(),
                runtime_seconds=time.perf_counter() - started, error_code="replay_build_failed", failed_step=label,
                error=f"Replay build failed while generating {label}. Existing completed coverage was preserved. {exc.reason}",
                message=f"Replay build failed while generating {label}. Existing completed coverage was preserved.",
            )
        except Exception as exc:
            logger.exception("Replay coverage build failed")
            self._mark_not_run()
            self._update(
                status=STATUS_FAILED, stage="failed", current_step=None, completed_at=_now(),
                runtime_seconds=time.perf_counter() - started, error_code="internal_error", error=str(exc),
                message=f"Replay coverage build failed: {exc}. Existing completed coverage was preserved.",
            )
        finally:
            self._cancel_flag.clear()

    @staticmethod
    def _verification(coverage: dict[str, Any]) -> dict[str, Any]:
        remaining = [r for r in coverage["stored_requirements"] if r["blocking"]]
        managed = [r for r in coverage["managed_requirements"] if r["blocking"]]
        return {
            "all_covered": bool(coverage["all_covered"]),
            "stored_complete": not remaining,
            "remaining_stored": [{"label": r["label"], "direction": r["direction"], "target_r": r["target_r"],
                                  "status": r["status"], "reason": r["reason"]} for r in remaining],
            "managed_blockers": [{"label": r["label"], "status": r["status"], "reason": r["reason"]} for r in managed],
            "checks": coverage["total_checks"],
            "missing_checks": coverage["missing_checks"],
        }

    def reset_for_tests(self) -> None:
        with self._lock:
            if self.is_running():
                raise RuntimeError("Cannot reset a running replay coverage build")
            self._state = CoverageBuildState()
            self._frozen = None
            self._cancel_flag.clear()


coverage_build_manager = CoverageBuildManager()

__all__ = [
    "CoverageBuildBusyError", "CoverageBuildManager", "CoverageBuildState", "NOTHING_TO_BUILD_MESSAGE", "PlanChangedError",
    "coverage_build_manager", "RUNNING_STATUSES",
]
