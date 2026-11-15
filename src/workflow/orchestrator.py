"""Runs a Research -> Automation pipeline by calling the EXISTING engines' managers, never by re-implementing them.

The orchestrator owns no engine logic and no worker for the engines: Research is started on the Research manager, a coverage build on
the coverage-build manager, Automation on the Automation manager, each through a *port*.  Everything it does is one of:

* **observe** a job it started (running / complete / failed / cancelled / gone),
* **freeze** the Research candidates through the shared Candidate Pool builder,
* **check** replay coverage with the same read-only preflight Automation uses,
* **start** the next engine.

Safety rules that are never relaxed here:

* a replay build is only ever started from the exact plan the coverage planner produced -- by the user's confirmation, or, when the
  pipeline was created with the explicit auto-build option, from the plan it just computed (the server still recomputes and compares it);
* the pipeline never builds managed-strategy replay (the planner never lists it), never builds twice automatically, and re-runs the
  same preflight after every build;
* a cancelled pipeline asks only the job it owns to stop, deletes nothing, and rewrites no provenance.

``advance`` is idempotent: it looks at the persisted pipeline and the live jobs and does whatever is next, so it works the same for a
pipeline started a second ago and for one found after a restart.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional, Protocol, Sequence

import duckdb

from src.workflow import machine as m
from src.workflow import store
from src.workflow.request import PipelineRequest, parse_pipeline_request
from src.workflow.store import Pipeline

JOB_RESEARCH, JOB_COVERAGE, JOB_AUTOMATION = "research", "coverage", "automation"
MAX_STEPS = 12                       # transitions one ``advance`` may chain (the instant ones: freeze -> check -> start ...)

OUTCOME_RUNNING, OUTCOME_COMPLETE, OUTCOME_FAILED, OUTCOME_CANCELLED, OUTCOME_GONE = (
    "running", "complete", "failed", "cancelled", "gone")


class PipelineBusy(RuntimeError):
    """An engine needed by the next stage is busy with a job that is not this pipeline's."""


class PipelinePlanChanged(ValueError):
    """The replay that would be built is not what the user confirmed."""

    def __init__(self, message: str, unconfirmed: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.unconfirmed = list(unconfirmed)


class NoCandidates(ValueError):
    """Research finished but the hand-off selected no candidate."""


class PipelinePorts(Protocol):
    """Everything the orchestrator needs from the engines.  The live implementation wraps the real managers; tests supply a fake."""

    def research_run_id(self, con: Any, request: PipelineRequest) -> str: ...
    def research_exists(self, con: Any, run_id: str) -> bool: ...
    def start_research(self, con: Any, request: PipelineRequest) -> dict[str, Any]: ...
    def freeze(self, con: Any, research_run_id: str, request: PipelineRequest) -> dict[str, Any]: ...
    def coverage_check(self, con: Any, automation_request: Mapping[str, Any]) -> dict[str, Any]: ...
    def start_coverage_build(self, con: Any, automation_request: Mapping[str, Any], confirmed_steps: Sequence[str]) -> dict[str, Any]: ...
    def automation_exists(self, con: Any, run_id: str) -> bool: ...
    def start_automation(self, con: Any, automation_request: Mapping[str, Any]) -> dict[str, Any]: ...
    def job_status(self, kind: str) -> dict[str, Any]: ...
    def cancel_job(self, kind: str) -> dict[str, Any]: ...


def observe(status: Mapping[str, Any], handle: Optional[Mapping[str, Any]]) -> str:
    """What happened to a job this pipeline started: ``running | complete | failed | cancelled | gone``.

    A manager reports only its CURRENT job.  If it is idle, or running something that started at another time, the pipeline's job is
    ``gone`` (the process restarted, or someone else's job replaced it) and the caller falls back to what is stored.
    """
    if not handle:
        return OUTCOME_GONE
    if handle.get("existing") or handle.get("nothing_to_build"):
        return OUTCOME_COMPLETE
    if status.get("started_at") != handle.get("started_at"):
        return OUTCOME_GONE
    state = str(status.get("status") or "IDLE").upper()
    return {"COMPLETE": OUTCOME_COMPLETE, "FAILED": OUTCOME_FAILED, "CANCELLED": OUTCOME_CANCELLED, "IDLE": OUTCOME_GONE}.get(
        state, OUTCOME_RUNNING)


def _message(status: Mapping[str, Any], fallback: str) -> str:
    return str(status.get("error") or status.get("message") or fallback)


class PipelineOrchestrator:
    """Advances persisted pipelines.  Stateless apart from its ports: every decision is read from the pipeline and the live jobs."""

    def __init__(self, ports: PipelinePorts) -> None:
        self.ports = ports
        self._handlers = {
            m.RESEARCH_RUNNING: self._research_running, m.CANDIDATES_FROZEN: self._candidates_frozen,
            m.COVERAGE_CHECKING: self._coverage_checking, m.COVERAGE_REQUIRED: self._coverage_required,
            m.COVERAGE_BUILDING: self._coverage_building, m.AUTOMATION_READY: self._automation_ready,
            m.AUTOMATION_RUNNING: self._automation_running,
        }

    # -- the driver ------------------------------------------------------------------------------------------------------

    def advance(self, con: duckdb.DuckDBPyConnection, pipeline_id: str) -> Optional[Pipeline]:
        """Do everything that can be done right now, persisting after every step; returns the pipeline as it is afterwards."""
        pipeline = store.get(con, pipeline_id)
        if pipeline is None:
            return None
        for _ in range(MAX_STEPS):
            handler = self._handlers.get(pipeline.status)
            if handler is None:
                break
            progressed = handler(con, pipeline)
            store.save(con, pipeline)
            if not progressed:
                break
        return pipeline

    # -- stage: Research -------------------------------------------------------------------------------------------------

    def _begin_research(self, con: Any, p: Pipeline, request: PipelineRequest) -> None:
        run_id = self.ports.research_run_id(con, request)
        p.research_run_id = run_id
        if self.ports.research_exists(con, run_id):
            p.jobs[JOB_RESEARCH] = {"run_id": run_id, "existing": True}      # an identical Research run exists: it is reused, never re-run
        else:
            p.jobs[JOB_RESEARCH] = {**self.ports.start_research(con, request), "run_id": run_id}

    def start(self, con: Any, pipeline_id: str) -> Pipeline:
        """CREATED -> RESEARCH_RUNNING.  The Research job is started first, so a busy engine is reported before anything changes."""
        p = self._get(con, pipeline_id)
        m.transition(p.status, m.EV_START)
        request = self._request(p)
        self._begin_research(con, p, request)
        p.clear_error()
        p.apply(m.EV_START, "Research started" if not p.jobs[JOB_RESEARCH].get("existing") else "An identical Research run exists; reusing it")
        store.save(con, p)
        return self.advance(con, pipeline_id) or p

    def _research_running(self, con: Any, p: Pipeline) -> bool:
        handle = p.jobs.get(JOB_RESEARCH)
        status = self.ports.job_status(JOB_RESEARCH)
        outcome = observe(status, handle)
        if outcome == OUTCOME_RUNNING:
            return False
        if outcome == OUTCOME_GONE and self.ports.research_exists(con, p.research_run_id or ""):
            outcome = OUTCOME_COMPLETE                         # the job is gone but its run was saved: the store is the truth
        if p.cancel_requested:
            p.apply(m.EV_CANCEL, "Cancelled while Research was running; the Research run (if any) is kept")
            return False
        if outcome == OUTCOME_COMPLETE:
            return self._freeze(con, p)
        reason = {OUTCOME_FAILED: _message(status, "Research failed"), OUTCOME_CANCELLED: "Research was cancelled outside the pipeline",
                  OUTCOME_GONE: "The Research job is no longer running and its run was not saved (the process may have restarted)"}[outcome]
        p.fail("research_failed", reason)
        p.apply(m.EV_RESEARCH_FAILED, reason)
        return False

    def _freeze(self, con: Any, p: Pipeline) -> bool:
        request = self._request(p)
        try:
            frozen = self.ports.freeze(con, p.research_run_id or "", request)
        except NoCandidates as exc:
            p.fail("no_candidates", str(exc))
            p.apply(m.EV_NO_CANDIDATES, str(exc))
            return False
        except Exception as exc:                                # noqa: BLE001 - recorded, and Retry Research re-attempts only this step
            p.fail("freeze_failed", f"Research finished but its candidates could not be frozen: {exc}")
            p.apply(m.EV_RESEARCH_FAILED, p.error["message"])
            return False
        p.frozen, p.automation_run_id = frozen, frozen["automation_run_id"]
        p.coverage = {"auto_attempts": 0}
        p.clear_error()
        p.apply(m.EV_RESEARCH_COMPLETE, f"{frozen['pool']['unique_candidate_count']} candidates frozen")
        return True

    def retry_research(self, con: Any, pipeline_id: str) -> Pipeline:
        """RESEARCH_FAILED -> RESEARCH_RUNNING.  If the Research run exists (the failure was the hand-off) only the hand-off is repeated."""
        p = self._get(con, pipeline_id)
        m.transition(p.status, m.EV_RETRY_RESEARCH)
        self._begin_research(con, p, self._request(p))
        p.clear_error()
        p.apply(m.EV_RETRY_RESEARCH)
        store.save(con, p)
        return self.advance(con, pipeline_id) or p

    # -- stage: candidates, coverage -------------------------------------------------------------------------------------

    def _candidates_frozen(self, con: Any, p: Pipeline) -> bool:
        p.apply(m.EV_CHECK_COVERAGE)
        return True

    def _coverage_checking(self, con: Any, p: Pipeline) -> bool:
        try:
            info = self.ports.coverage_check(con, p.frozen["automation_request"])
        except Exception as exc:                                # noqa: BLE001 - shown at the coverage stage; a build / recheck re-attempts it
            p.coverage = {**p.coverage, "complete": False, "buildable": False, "step_keys": [], "plan": None, "blockers": [],
                          "check_error": str(exc)}
            p.fail("coverage_check_failed", f"Replay coverage could not be checked: {exc}")
            p.apply(m.EV_COVERAGE_MISSING, p.error["message"])
            return False
        attempts = int(p.coverage.get("auto_attempts") or 0)
        p.coverage = {**info, "auto_attempts": attempts, "last_error": p.coverage.get("last_error"), "check_error": None}
        if info["complete"]:
            p.clear_error()
            p.apply(m.EV_COVERAGE_COMPLETE, "Replay coverage is complete")
            return True
        p.apply(m.EV_COVERAGE_MISSING, "Replay coverage is missing: " + (info.get("message") or "see the plan"))
        return True

    def _coverage_required(self, con: Any, p: Pipeline) -> bool:
        """Only the explicit auto-build option moves on from here by itself, and only once per pipeline."""
        if p.cancel_requested or not p.auto_build_coverage:
            return False
        if not p.coverage.get("buildable") or not p.coverage.get("step_keys") or int(p.coverage.get("auto_attempts") or 0) >= 1:
            return False
        try:
            handle = self.ports.start_coverage_build(con, p.frozen["automation_request"], list(p.coverage["step_keys"]))
        except PipelineBusy as exc:
            p.coverage["waiting_on"] = str(exc)
            return False
        except PipelinePlanChanged as exc:
            p.coverage["last_error"] = str(exc)
            p.coverage["auto_attempts"] = 1
            self._refresh_plan(con, p)
            return False
        p.jobs[JOB_COVERAGE] = handle
        p.coverage.update({"auto_attempts": int(p.coverage.get("auto_attempts") or 0) + 1, "waiting_on": None, "last_error": None})
        p.apply(m.EV_BUILD_COVERAGE, "Automatic build of the exact missing replay (explicit pipeline option)")
        return True

    def build_coverage(self, con: Any, pipeline_id: str, confirmed_steps: Sequence[str]) -> Pipeline:
        """The user's confirmed build: COVERAGE_REQUIRED -> COVERAGE_BUILDING.  The engine recomputes the plan and refuses a change."""
        p = self._get(con, pipeline_id)
        m.transition(p.status, m.EV_BUILD_COVERAGE)
        try:
            handle = self.ports.start_coverage_build(con, p.frozen["automation_request"], list(confirmed_steps))
        except PipelinePlanChanged:
            self._refresh_plan(con, p)                          # the user must be shown the plan the engine now wants confirmed
            store.save(con, p)
            raise
        p.jobs[JOB_COVERAGE] = handle
        p.coverage.update({"waiting_on": None, "last_error": None})
        p.clear_error()
        p.apply(m.EV_BUILD_COVERAGE, "Build confirmed by the user")
        store.save(con, p)
        return self.advance(con, pipeline_id) or p

    def _coverage_building(self, con: Any, p: Pipeline) -> bool:
        handle = p.jobs.get(JOB_COVERAGE)
        status = self.ports.job_status(JOB_COVERAGE)
        outcome = observe(status, handle)
        if outcome == OUTCOME_RUNNING:
            return False
        if p.cancel_requested:
            p.apply(m.EV_CANCEL, "Cancelled while replay was being built; finished layers are kept and complete")
            return False
        if outcome == OUTCOME_COMPLETE:
            p.apply(m.EV_BUILD_COMPLETE, "Build finished; re-running the coverage preflight")
            return True
        if outcome == OUTCOME_GONE:
            p.apply(m.EV_BUILD_COMPLETE, "The build job was not found (the process may have restarted); re-checking what is stored")
            return True
        reason = _message(status, "The replay build failed") if outcome == OUTCOME_FAILED else "The replay build was cancelled outside the pipeline"
        p.coverage["last_error"] = reason
        self._refresh_plan(con, p)                              # layers finished before the failure are stored: do not show them as missing
        p.fail("coverage_build_failed", reason)
        p.apply(m.EV_BUILD_FAILED, reason)
        return False

    def _refresh_plan(self, con: Any, p: Pipeline) -> None:
        """Re-read what is missing NOW (the same read-only check, writes nothing) so the page shows the plan the engine would build.

        The plan stored at COVERAGE_REQUIRED predates a build that failed part-way; showing it would list a layer that finished as
        still missing.  The error and automatic-build bookkeeping stay as they are; if the check itself fails the old plan is kept
        (a rebuild recomputes the plan on the server anyway).
        """
        try:
            info = self.ports.coverage_check(con, p.frozen["automation_request"])
        except Exception:                                       # noqa: BLE001 - never turn a reported failure into a different one
            return
        p.coverage = {**info, "auto_attempts": int(p.coverage.get("auto_attempts") or 0), "last_error": p.coverage.get("last_error"),
                      "check_error": None}

    # -- stage: Automation -----------------------------------------------------------------------------------------------

    def _automation_ready(self, con: Any, p: Pipeline) -> bool:
        run_id = p.automation_run_id or ""
        if p.cancel_requested:
            p.apply(m.EV_CANCEL, "Cancelled before Automation started")
            return False
        if self.ports.automation_exists(con, run_id):
            p.jobs[JOB_AUTOMATION] = {"run_id": run_id, "existing": True}
            p.apply(m.EV_START_AUTOMATION, "An identical Automation run exists; linking to it")
            return True
        try:
            handle = self.ports.start_automation(con, p.frozen["automation_request"])
        except PipelineBusy as exc:
            p.jobs["waiting_on"] = str(exc)
            return False
        except Exception as exc:                                # noqa: BLE001
            p.fail("automation_start_failed", str(exc))
            p.apply(m.EV_START_AUTOMATION, "Automation could not be started")
            p.apply(m.EV_AUTOMATION_FAILED, str(exc))
            return False
        p.jobs.pop("waiting_on", None)
        p.jobs[JOB_AUTOMATION] = {**handle, "run_id": run_id}
        p.apply(m.EV_START_AUTOMATION, "Automation started on the frozen candidate pool")
        return True

    def _automation_running(self, con: Any, p: Pipeline) -> bool:
        handle = p.jobs.get(JOB_AUTOMATION)
        status = self.ports.job_status(JOB_AUTOMATION)
        outcome = observe(status, handle)
        if outcome == OUTCOME_RUNNING:
            return False
        saved = self.ports.automation_exists(con, p.automation_run_id or "")
        if outcome == OUTCOME_GONE and saved:
            outcome = OUTCOME_COMPLETE
        if p.cancel_requested and not saved:
            p.apply(m.EV_CANCEL, "Cancelled while Automation was running; nothing from the run was saved")
            return False
        if outcome == OUTCOME_COMPLETE and saved:
            p.clear_error()
            p.apply(m.EV_AUTOMATION_COMPLETE, "Automation complete")
            return False
        code = str(status.get("error_code") or "") if outcome == OUTCOME_FAILED else ""
        reason = {
            OUTCOME_COMPLETE: "Automation reported complete but its run was not saved",
            OUTCOME_FAILED: _message(status, "Automation failed"),
            OUTCOME_CANCELLED: "Automation was cancelled outside the pipeline",
            OUTCOME_GONE: "The Automation job is no longer running and its run was not saved (the process may have restarted)",
        }[outcome]
        p.fail(code or "automation_failed", reason)
        p.apply(m.EV_AUTOMATION_FAILED, reason)
        return False

    def retry_automation(self, con: Any, pipeline_id: str) -> Pipeline:
        """AUTOMATION_FAILED -> retry Automation only (or re-check coverage when it failed because replay is missing)."""
        p = self._get(con, pipeline_id)
        event = m.EV_RECHECK_COVERAGE if (p.error or {}).get("code") == "replay_coverage_missing" else m.EV_RETRY_AUTOMATION
        m.transition(p.status, event)
        p.jobs.pop(JOB_AUTOMATION, None)
        p.clear_error()
        p.apply(event, "Retrying Automation" if event == m.EV_RETRY_AUTOMATION else "Automation reported missing replay; re-checking coverage")
        store.save(con, p)
        return self.advance(con, pipeline_id) or p

    # -- cancel / restart ------------------------------------------------------------------------------------------------

    def cancel(self, con: Any, pipeline_id: str) -> Pipeline:
        """Stage-aware cancellation.

        A stage with no job running (waiting for coverage, failed, between stages) is cancelled at once and nothing is mutated.  A
        running stage asks ITS job to stop (and only if the job is this pipeline's); the pipeline becomes CANCELLED when that job has
        stopped.  No Research run, replay layer, Automation run or provenance is ever deleted or rewritten.
        """
        p = self._get(con, pipeline_id)
        m.transition(p.status, m.EV_CANCEL)
        kind = {m.RESEARCH_RUNNING: JOB_RESEARCH, m.COVERAGE_BUILDING: JOB_COVERAGE, m.AUTOMATION_RUNNING: JOB_AUTOMATION}.get(p.status)
        if kind is None:
            p.apply(m.EV_CANCEL, "Cancelled by the user; nothing was changed")
            store.save(con, p)
            return p
        outcome = observe(self.ports.job_status(kind), p.jobs.get(kind))
        p.cancel_requested = True
        if outcome == OUTCOME_RUNNING:
            self.ports.cancel_job(kind)
            p.history.append({"at": store.now(), "event": "cancel_requested", "from": p.status, "to": p.status,
                              "note": f"Asked the {kind} job to stop"})
            store.save(con, p)
            return p
        store.save(con, p)
        return self.advance(con, pipeline_id) or p

    def restart(self, con: Any, pipeline_id: str) -> Pipeline:
        """CANCELLED -> CREATED -> started again; stages whose results exist (Research, replay, Automation) are reused, not repeated."""
        p = self._get(con, pipeline_id)
        m.transition(p.status, m.EV_RESTART)
        p.cancel_requested = False
        p.jobs = {}
        p.coverage = {"auto_attempts": 0}
        p.clear_error()
        p.apply(m.EV_RESTART, "Restarted")
        store.save(con, p)
        return self.start(con, pipeline_id)

    # -- helpers ---------------------------------------------------------------------------------------------------------

    @staticmethod
    def _get(con: Any, pipeline_id: str) -> Pipeline:
        pipeline = store.get(con, pipeline_id)
        if pipeline is None:
            raise KeyError(pipeline_id)
        return pipeline

    @staticmethod
    def _request(p: Pipeline) -> PipelineRequest:
        """The pipeline's request, re-parsed from its frozen configuration by the very parsers that validated it."""
        config = p.config
        return parse_pipeline_request({
            "research": config["research_request"], "handoff": config["handoff"], "automation": config["automation"],
            "coverage": config["coverage"],
        })
