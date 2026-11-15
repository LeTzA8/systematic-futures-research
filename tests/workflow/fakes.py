"""A fake of the engines the pipeline orchestrates, recording every call so tests can assert what it did AND what it never did."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.workflow.orchestrator import NoCandidates, PipelineBusy, PipelinePlanChanged

RESEARCH, COVERAGE, AUTOMATION = "research", "coverage", "automation"
RESEARCH_RUN = "RV2-FAKE00000001"
AUTOMATION_RUN = "AUT-FAKE00000001"

POOL = {"pool_id": "POOL-fake", "title": "Union of Pareto candidates from the selected Research runs", "selection": "pareto",
        "raw_source_count": 17, "duplicate_count": 2, "unique_candidate_count": 15, "run_count": 1, "per_run": [], "context_differences": []}


def idle() -> dict[str, Any]:
    return {"status": "IDLE", "started_at": None, "progress_pct": 0.0, "message": "Ready"}


class FakePorts:
    """Research / coverage / Automation as three scripted jobs.  ``finish`` moves a job to a terminal state like its manager would."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []
        self.jobs = {RESEARCH: idle(), COVERAGE: idle(), AUTOMATION: idle()}
        self.research_runs: set[str] = set()
        self.automation_runs: set[str] = set()
        self.busy: dict[str, str] = {}                  # kind -> message: starting that engine raises PipelineBusy
        self.freeze_error: Exception | None = None
        self.coverage_steps = ["layer-orig-1.25R", "layer-rev-1.25R"]      # what the plan would build (empty list: nothing missing)
        self.coverage_blockers: list[dict[str, str]] = []
        self.plan_changed = False
        self.counter = 0

    # -- helpers for tests -------------------------------------------------------------------------------------------------
    def count(self, name: str) -> int:
        return sum(1 for call, _ in self.calls if call == name)

    def finish(self, kind: str, status: str = "COMPLETE", **fields: Any) -> None:
        """Move a job to a terminal state like its manager does: what it saved is stored FIRST, and only then is it reported."""
        if status == "COMPLETE" and kind == RESEARCH:
            self.research_runs.add(RESEARCH_RUN)
        if status == "COMPLETE" and kind == AUTOMATION:
            self.automation_runs.add(AUTOMATION_RUN)
        if status == "COMPLETE" and kind == COVERAGE:
            self.coverage_steps = []
        self.jobs[kind] = {**self.jobs[kind], "status": status, "progress_pct": 100.0 if status == "COMPLETE" else self.jobs[kind]["progress_pct"], **fields}

    def reset_jobs(self) -> None:
        """What a restarted process looks like: every manager is idle, the database is all that remains."""
        self.jobs = {RESEARCH: idle(), COVERAGE: idle(), AUTOMATION: idle()}

    def _start(self, kind: str, label: str) -> dict[str, Any]:
        if kind in self.busy:
            raise PipelineBusy(self.busy[kind])
        self.counter += 1
        self.calls.append((label, None))
        self.jobs[kind] = {"status": "RUNNING", "started_at": f"2026-10-07T00:00:{self.counter:02d}+00:00", "progress_pct": 12.5,
                           "message": f"{kind} running", "completed_work": 3, "total_work": 10}
        return {"started_at": self.jobs[kind]["started_at"]}

    # -- ports ---------------------------------------------------------------------------------------------------------------
    def research_run_id(self, con: Any, request: Any) -> str:
        return RESEARCH_RUN

    def research_exists(self, con: Any, run_id: str) -> bool:
        return run_id in self.research_runs

    def start_research(self, con: Any, request: Any) -> dict[str, Any]:
        return self._start(RESEARCH, "start_research")

    def freeze(self, con: Any, research_run_id: str, request: Any) -> dict[str, Any]:
        self.calls.append(("freeze", research_run_id))
        if self.freeze_error is not None:
            raise self.freeze_error
        return {"research_run_id": research_run_id, "selection": request.selection, "pool": dict(POOL), "pool_id": POOL["pool_id"],
                "candidate_keys": [f"CAND-{i:03d}" for i in range(15)], "source_result_ids": [f"R{i}" for i in range(17)],
                "automation_request": {"candidates": ["opaque"]}, "automation_run_id": AUTOMATION_RUN,
                "size": {"candidate_count": 15, "total_configurations": 3600, "configurations_per_candidate": 240}}

    def coverage_check(self, con: Any, automation_request: Mapping[str, Any]) -> dict[str, Any]:
        self.calls.append(("coverage_check", None))
        complete = not self.coverage_steps and not self.coverage_blockers
        return {"complete": complete, "buildable": bool(self.coverage_steps), "step_keys": list(self.coverage_steps),
                "plan": {"steps": [{"key": k} for k in self.coverage_steps]}, "blockers": list(self.coverage_blockers),
                "message": "complete" if complete else f"{len(self.coverage_steps)} layers will be built", "checks": 4,
                "missing_checks": len(self.coverage_steps)}

    def start_coverage_build(self, con: Any, automation_request: Mapping[str, Any], confirmed_steps: Sequence[str]) -> dict[str, Any]:
        if self.plan_changed:
            raise PipelinePlanChanged("The replay that would be built has changed", ["layer-x"])
        if not self.coverage_steps:
            self.calls.append(("start_coverage_build_nothing", list(confirmed_steps)))
            return {"nothing_to_build": True}
        handle = self._start(COVERAGE, "start_coverage_build")
        self.calls[-1] = ("start_coverage_build", list(confirmed_steps))
        return handle

    def automation_exists(self, con: Any, run_id: str) -> bool:
        return run_id in self.automation_runs

    def start_automation(self, con: Any, automation_request: Mapping[str, Any]) -> dict[str, Any]:
        return self._start(AUTOMATION, "start_automation")

    def job_status(self, kind: str) -> dict[str, Any]:
        return dict(self.jobs[kind])

    def cancel_job(self, kind: str) -> dict[str, Any]:
        self.calls.append(("cancel_job", kind))
        self.jobs[kind] = {**self.jobs[kind], "status": "CANCELLED"}
        return {"success": True}


__all__ = ["AUTOMATION", "AUTOMATION_RUN", "COVERAGE", "FakePorts", "NoCandidates", "POOL", "RESEARCH", "RESEARCH_RUN"]
