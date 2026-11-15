"""Process-level manager of Research -> Automation pipelines: creation, actions, a driver thread and the Jobs-indicator status.

The manager owns no engine and no result.  It creates pipelines (refusing an identical one that exists, and a second one while
another is running), turns the user's actions into orchestrator calls, and runs ONE small driver thread that calls
:meth:`PipelineOrchestrator.advance` on every pipeline that has something to do.  The driver is only a clock: every decision is the
orchestrator's, read from the persisted pipeline, so a pipeline found after a restart is simply advanced the same way.

``get_status`` serves the shared job vocabulary from memory (no database), like every other manager, so the shell Jobs indicator and
the System page can show ``Research -> Automation`` and the stage it is in.
"""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Any, Optional, Sequence

from src.workflow import machine as m
from src.workflow import store
from src.workflow.orchestrator import (
    JOB_AUTOMATION, JOB_COVERAGE, JOB_RESEARCH, OUTCOME_GONE, PipelineOrchestrator, PipelinePorts, observe,
)
from src.workflow.request import parse_pipeline_request
from src.workflow.store import Pipeline
from src.workflow.view import pipeline_summary, pipeline_view

logger = logging.getLogger("workflow.manager")

POLL_SECONDS = 1.5
SYNC_PASSES = 20               # in-memory databases: how many passes one action advances in place
_JOB_OF_STATE = {m.RESEARCH_RUNNING: JOB_RESEARCH, m.COVERAGE_BUILDING: JOB_COVERAGE, m.AUTOMATION_RUNNING: JOB_AUTOMATION}
_IDLE = {
    "status": m.STATUS_IDLE, "message": "No Research → Automation pipeline is active", "pipeline_id": None, "pipeline_status": None,
    "stage": "idle", "stage_label": "Ready", "progress_pct": 0.0, "started_at": None, "completed_at": None, "runtime_seconds": 0.0,
    "run_id": None, "config": {},
}


class PipelineActive(RuntimeError):
    """Another pipeline is running; one pipeline at a time keeps the engines' single-writer rules simple."""


class PipelineManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()            # guards the driver thread handle and the status snapshot
        self._op = threading.RLock()              # serialises every orchestrator call (the driver and the API actions)
        self._stop = threading.Event()
        self._cancel_flag = threading.Event()     # set while a running pipeline is being cancelled (the Jobs indicator reads it)
        self._kick_pending = False
        self._thread: Optional[threading.Thread] = None
        self._ports: Optional[PipelinePorts] = None
        self._orchestrator: Optional[PipelineOrchestrator] = None
        self._db_path: Optional[Path] = None
        self._fixed = False
        self._recovered = False
        self._state: dict[str, Any] = dict(_IDLE)
        self.poll_seconds = POLL_SECONDS

    # -- configuration ---------------------------------------------------------------------------------------------------

    def configure(self, ports: PipelinePorts, db_path: Optional[Path | str] = None, *, fixed: bool = False) -> None:
        """Wire the ports (the live ones in the app, a fake in tests).  ``fixed`` stops the app from re-wiring them per request."""
        with self._lock:
            self._ports, self._orchestrator = ports, PipelineOrchestrator(ports)
            self._db_path = None if db_path in (None, "") else Path(db_path)
            self._fixed = fixed

    def ensure_configured(self, db_file: Optional[str]) -> None:
        """Use the live ports on the dashboard's own database (unless a test fixed other ports)."""
        from src.workflow.ports import LivePorts

        with self._lock:
            wanted = None if not db_file else Path(db_file)
            if self._fixed or (self._orchestrator is not None and self._db_path == wanted):
                return
        self.configure(LivePorts(wanted), wanted)

    @property
    def orchestrator(self) -> PipelineOrchestrator:
        if self._orchestrator is None:
            raise RuntimeError("The pipeline manager is not configured")
        return self._orchestrator

    @property
    def ports(self) -> PipelinePorts:
        if self._ports is None:
            raise RuntimeError("The pipeline manager is not configured")
        return self._ports

    # -- status ----------------------------------------------------------------------------------------------------------

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def is_running(self) -> bool:
        with self._lock:
            return self._state.get("status") in (m.STATUS_RUNNING, m.STATUS_WAITING)

    def cancel_run(self) -> dict[str, Any]:
        """The Jobs-indicator style cancel: cancel the pipeline the status describes (stage-aware, never destructive)."""
        pipeline_id = self.get_status().get("pipeline_id")
        if not pipeline_id or not self.is_running():
            return {"success": False, "message": "No Research → Automation pipeline is currently active"}
        return {"success": False, "message": "Cancel a pipeline from its page", "pipeline_id": pipeline_id}

    def live_jobs(self, p: Pipeline) -> dict[str, dict[str, Any]]:
        """The status of the job of ``p``'s current stage, when that job is really this pipeline's."""
        kind = _JOB_OF_STATE.get(p.status)
        if kind is None or self._ports is None:
            return {}
        status = self.ports.job_status(kind)
        return {kind: status} if observe(status, p.jobs.get(kind)) != OUTCOME_GONE else {}

    def _publish(self, p: Optional[Pipeline]) -> None:
        if p is None:
            return
        live = self.live_jobs(p)
        view = pipeline_view(p, live)
        current = [s for s in view["stages"] if s["status"] in ("running", "waiting", "failed", "cancelled")]
        stage = current[0] if current else view["stages"][-1]
        status = m.job_status(p.status)
        child = next(iter(live.values()), None)
        terminal = status in (m.STATUS_COMPLETE, m.STATUS_FAILED, m.STATUS_CANCELLED)
        message = {
            m.COVERAGE_REQUIRED: "Waiting for you: review the missing replay coverage",
            m.RESEARCH_FAILED: (p.error or {}).get("message") or "Research failed",
            m.AUTOMATION_FAILED: (p.error or {}).get("message") or "Automation failed",
            m.NO_CANDIDATES: (p.error or {}).get("message") or "Research handed over no candidates",
            m.COMPLETED: "Research → Automation complete",
            m.CANCELLED: "Cancelled",
        }.get(p.status) or (child or {}).get("message") or f"{stage['label']}…"
        (self._cancel_flag.set if view["cancelling"] else self._cancel_flag.clear)()
        with self._lock:
            self._state = {
                "status": status, "message": message, "pipeline_id": p.pipeline_id, "pipeline_status": p.status, "stage": stage["key"],
                "stage_label": stage["label"], "progress_pct": 100.0 if status == m.STATUS_COMPLETE else float(stage.get("progress_pct") or 0.0),
                "started_at": p.created_at, "completed_at": p.updated_at if terminal else None,
                "runtime_seconds": 0.0, "run_id": p.automation_run_id or p.research_run_id,
                "cancelling": view["cancelling"], "error": (p.error or {}).get("message"), "config": {"selection": p.selection_mode},
            }

    # -- reads -----------------------------------------------------------------------------------------------------------

    def view(self, con: Any, pipeline_id: str) -> Optional[dict[str, Any]]:
        p = store.get(con, pipeline_id)
        return None if p is None else pipeline_view(p, self.live_jobs(p))

    def summaries(self, con: Any) -> list[dict[str, Any]]:
        return [pipeline_summary(p) for p in store.list_pipelines(con)]

    # -- the planner -----------------------------------------------------------------------------------------------------

    def plan(self, con: Any, data: Any) -> dict[str, Any]:
        """Validate a pipeline request and size it without writing or starting anything."""
        from src.research.research_v2_engine import plan_research_v2

        request = parse_pipeline_request(data)
        research = plan_research_v2(con, request.research)        # raises the exact coverage error Research itself would
        deployment = request.template.size_per_candidate()
        pairs = int(research.to_dict().get("setup_risk_direction_pairs") or 0)
        bound = min(pairs, request.research.max_survivors) if pairs else request.research.max_survivors
        existing = store.get(con, request.pipeline_id)
        return {
            "pipeline_id": request.pipeline_id, "existing": existing is not None,
            "existing_status": existing.status if existing else None, "selection": request.selection,
            "auto_build_coverage": request.auto_build_coverage, "research": research.to_dict(), "deployment": deployment,
            "candidates": {
                "known_after_research": True, "at_most": bound,
                "note": "The exact candidates are frozen when Research completes; Pareto candidates are always fewer than the retained ones.",
            },
            "total_configurations_at_most": bound * deployment["configurations_per_candidate"],
            "notice": "Research and Automation stay separate engines: this only runs one and then hands its frozen candidates to the other.",
        }

    # -- actions ---------------------------------------------------------------------------------------------------------

    def create(self, con: Any, data: Any) -> tuple[Pipeline, bool]:
        """Create (and start) a pipeline; an identical one that exists is returned instead.  ``(pipeline, already_existed)``."""
        request = parse_pipeline_request(data)
        with self._op:
            existing = store.get(con, request.pipeline_id)
            if existing is not None:
                return existing, True
            running = [p for p in store.list_pipelines(con) if p.status in m.DRIVEN_STATES]
            if running:
                raise PipelineActive(f"Pipeline {running[0].pipeline_id} is still running; wait for it to finish or cancel it first.")
            pipeline = Pipeline(pipeline_id=request.pipeline_id, config=request.stored_config())
            store.insert(con, pipeline)
            try:
                pipeline = self.orchestrator.start(con, pipeline.pipeline_id)
            except Exception:
                store.delete(con, request.pipeline_id)            # it never started: leave no half-created pipeline behind
                raise
            self._publish(pipeline)
        self.kick(con)
        return store.get(con, pipeline.pipeline_id) or pipeline, False

    def _act(self, con: Any, call, *args) -> Pipeline:
        with self._op:
            pipeline = call(con, *args)
            self._publish(pipeline)
        self.kick(con)
        return store.get(con, pipeline.pipeline_id) or pipeline          # as it is after advancing (an in-memory database ticks in place)

    def cancel(self, con: Any, pipeline_id: str) -> Pipeline:
        return self._act(con, self.orchestrator.cancel, pipeline_id)

    def retry_research(self, con: Any, pipeline_id: str) -> Pipeline:
        return self._act(con, self.orchestrator.retry_research, pipeline_id)

    def retry_automation(self, con: Any, pipeline_id: str) -> Pipeline:
        return self._act(con, self.orchestrator.retry_automation, pipeline_id)

    def build_coverage(self, con: Any, pipeline_id: str, confirmed_steps: Sequence[str]) -> Pipeline:
        return self._act(con, self.orchestrator.build_coverage, pipeline_id, list(confirmed_steps))

    def restart(self, con: Any, pipeline_id: str) -> Pipeline:
        return self._act(con, self.orchestrator.restart, pipeline_id)

    # -- the driver ------------------------------------------------------------------------------------------------------

    def tick(self, con: Any) -> bool:
        """Advance every pipeline that has work; ``True`` while any still does (the driver keeps running)."""
        active = False
        with self._op:
            for pipeline in store.list_pipelines(con):
                if pipeline.status not in m.DRIVEN_STATES:
                    continue
                try:
                    pipeline = self.orchestrator.advance(con, pipeline.pipeline_id) or pipeline
                except Exception:                                  # noqa: BLE001 - a bug in one tick must not kill the driver
                    logger.exception("Advancing pipeline %s failed", pipeline.pipeline_id)
                self._publish(pipeline)
                active = active or pipeline.status in m.DRIVEN_STATES
        return active

    def kick(self, con: Any = None) -> None:
        """Make sure something is advancing the pipelines: a driver thread for a real database, one synchronous pass for in-memory ones."""
        if self._db_path is None:                                  # in-memory database: no worker could open it; advance in place
            if con is not None:
                for _ in range(SYNC_PASSES):
                    if not self.tick(con):
                        break
            return
        with self._lock:
            self._kick_pending = True
            if self._thread is not None:                           # the driver clears ``_thread`` itself when it has nothing left to do
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._drive, args=(self._db_path,), name="PipelineDriver", daemon=True)
            self._thread.start()

    def _drive(self, db_path: Path) -> None:
        from src.research_db import init_research_db

        con = None
        try:
            con = init_research_db(db_path)
            while not self._stop.is_set():
                active = self.tick(con)                            # never ticked while holding ``_lock``: actions take _op, then _lock
                with self._lock:
                    if not active and not self._kick_pending:      # a kick after this point starts a new driver; one before it is seen
                        self._thread = None
                        return
                    self._kick_pending = False
                self._stop.wait(self.poll_seconds)
        except Exception:                                          # noqa: BLE001
            logger.exception("The pipeline driver stopped")
            with self._lock:
                self._thread = None
        finally:
            if con is not None:
                try:
                    con.close()
                except Exception:                                  # noqa: BLE001
                    pass

    def recover(self, con: Any) -> None:
        """After a restart: show the newest unfinished pipeline and resume driving every pipeline that has work (once per process)."""
        with self._lock:
            if self._recovered:
                return
            self._recovered = True
        pipelines = store.list_pipelines(con)
        unfinished = [p for p in pipelines if p.status not in m.TERMINAL_STATES]
        if unfinished:
            self._publish(unfinished[0])
        if any(p.status in m.DRIVEN_STATES for p in pipelines):
            self.kick(con)

    def stop_driver(self) -> None:
        self._stop.set()
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5)
        with self._lock:
            self._thread = None

    def reset_for_tests(self) -> None:
        self.stop_driver()
        with self._lock:
            self._thread, self._ports, self._orchestrator, self._db_path = None, None, None, None
            self._fixed, self._recovered, self._kick_pending = False, False, False
            self._cancel_flag.clear()
            self._state = dict(_IDLE)
            self.poll_seconds = POLL_SECONDS


pipeline_manager = PipelineManager()
