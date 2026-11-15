"""The pipeline as the pages show it: a stage timeline built from the persisted pipeline and the live jobs.

Pure: it formats what it is given.  It holds no result of Research or Automation (it links to them) and decides nothing.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional
from urllib.parse import quote

from src.workflow import machine as m
from src.workflow.request import HANDOFF_LABELS
from src.workflow.store import Pipeline

HISTORY_SHOWN = 30


def research_href(run_id: Optional[str]) -> Optional[str]:
    return f"/research/v2/runs/{quote(str(run_id), safe='')}" if run_id else None


def automation_href(run_id: Optional[str]) -> Optional[str]:
    return f"/automation/runs/{quote(str(run_id), safe='')}" if run_id else None


def pipeline_href(pipeline_id: str) -> str:
    return f"/automation/pipelines/{quote(pipeline_id, safe='')}"


def _pct(status: Optional[Mapping[str, Any]]) -> Optional[float]:
    if not status or status.get("progress_pct") is None:
        return None
    return round(float(status["progress_pct"]), 1)


def candidate_summary(p: Pipeline) -> Optional[dict[str, Any]]:
    """The frozen pool in one line each: raw references, duplicates, unique (a Pareto count, never a global frontier)."""
    if not p.frozen:
        return None
    pool = p.frozen["pool"]
    label = HANDOFF_LABELS.get(p.selection_mode, p.selection_mode)
    raw, unique = pool["raw_source_count"], pool["unique_candidate_count"]
    noun = "Pareto" if p.selection_mode == "pareto" else "retained"
    return {
        "selection": p.selection_mode, "selection_label": label, "pool_id": pool["pool_id"], "title": pool["title"],
        "raw_source_count": raw, "duplicate_count": pool["duplicate_count"], "unique_candidate_count": unique,
        "text": f"{raw:,} {noun} candidate{'' if raw == 1 else 's'} frozen · {unique:,} unique",
        "size": p.frozen.get("size"),
    }


def pipeline_view(p: Pipeline, live: Optional[Mapping[str, Mapping[str, Any]]] = None) -> dict[str, Any]:
    """Everything a pipeline page needs.  ``live`` maps ``research | coverage | automation`` to that job's status when it is this pipeline's."""
    live = live or {}
    timeline = m.stage_timeline(p.status, reached=m.completed_stages(_stage_before_cancel(p)), cancelled_at=m.stage_of(_stage_before_cancel(p)))
    stages = {stage["key"]: dict(stage) for stage in timeline}
    research_status, coverage_status, automation_status = live.get("research"), live.get("coverage"), live.get("automation")

    stages[m.STAGE_RESEARCH].update({
        "run_id": p.research_run_id, "href": research_href(p.research_run_id),
        "existing": bool((p.jobs.get("research") or {}).get("existing")), "progress_pct": _pct(research_status),
        "message": (research_status or {}).get("message"),
        "text": f"Research {p.research_run_id}" if p.research_run_id else "Research not started",
    })
    candidates = candidate_summary(p)
    stages[m.STAGE_CANDIDATES].update({"summary": candidates, "text": candidates["text"] if candidates else "Waiting for Research"})
    coverage = p.coverage or {}
    stages[m.STAGE_COVERAGE].update({
        "complete": coverage.get("complete"), "buildable": coverage.get("buildable"), "message": coverage.get("message"),
        "plan": coverage.get("plan"), "step_keys": coverage.get("step_keys") or [], "blockers": coverage.get("blockers") or [],
        "last_error": coverage.get("last_error"), "check_error": coverage.get("check_error"),
        "auto_build": p.auto_build_coverage, "auto_attempts": coverage.get("auto_attempts", 0), "waiting_on": coverage.get("waiting_on"),
        "build": coverage_status, "progress_pct": _pct(coverage_status),
        "text": ("Complete" if coverage.get("complete") else "Missing replay: review before building" if p.status == m.COVERAGE_REQUIRED
                 else "Building replay" if p.status == m.COVERAGE_BUILDING else "Checking" if p.status == m.COVERAGE_CHECKING else "Pending"),
    })
    total_work = int((automation_status or {}).get("total_work") or 0) or int(((p.frozen or {}).get("size") or {}).get("total_configurations") or 0)
    done_work = int((automation_status or {}).get("completed_work") or 0)
    stages[m.STAGE_AUTOMATION].update({
        "run_id": p.automation_run_id, "href": automation_href(p.automation_run_id) if p.status == m.COMPLETED else None,
        "progress_pct": _pct(automation_status), "completed": done_work, "total": total_work,
        "message": (automation_status or {}).get("message") or (p.jobs.get("waiting_on")),
        "text": (f"{done_work:,} / {total_work:,} configurations" if p.status == m.AUTOMATION_RUNNING and total_work
                 else "Complete" if p.status == m.COMPLETED else "Pending"),
    })
    stages[m.STAGE_FINAL].update({
        "href": automation_href(p.automation_run_id) if p.status == m.COMPLETED else None,
        "text": "Open the Automation results" if p.status == m.COMPLETED else "Pending",
    })

    actions = list(m.ACTIONS[p.status])
    if p.status == m.COVERAGE_REQUIRED and not coverage.get("buildable"):
        actions = [a for a in actions if a != m.EV_BUILD_COVERAGE]
    if p.cancel_requested and m.EV_CANCEL in actions:
        actions.remove(m.EV_CANCEL)
    return {
        "pipeline_id": p.pipeline_id, "href": pipeline_href(p.pipeline_id), "status": p.status, "job_status": m.job_status(p.status),
        "created_at": p.created_at, "updated_at": p.updated_at, "cancelling": p.cancel_requested and p.status in m.JOB_STATES,
        "selection": p.selection_mode, "selection_label": HANDOFF_LABELS.get(p.selection_mode, p.selection_mode),
        "auto_build_coverage": p.auto_build_coverage, "research_run_id": p.research_run_id, "automation_run_id": p.automation_run_id,
        "stages": [stages[key] for key in m.STAGE_ORDER], "actions": actions, "error": p.error, "candidates": candidates,
        "links": {"research_run": research_href(p.research_run_id), "automation_run": automation_href(p.automation_run_id)
                  if p.status == m.COMPLETED else None, "pipeline": pipeline_href(p.pipeline_id)},
        "history": p.history[-HISTORY_SHOWN:], "config": p.config,
    }


def _stage_before_cancel(p: Pipeline) -> str:
    """The state a cancelled pipeline was in when it was cancelled (the last history entry before the cancel)."""
    if p.status != m.CANCELLED:
        return p.status
    for entry in reversed(p.history):
        if entry["event"] == m.EV_CANCEL:
            return entry["from"]
    return m.CREATED


def pipeline_summary(p: Pipeline) -> dict[str, Any]:
    """One row of the pipeline history table."""
    candidates = candidate_summary(p)
    return {
        "pipeline_id": p.pipeline_id, "href": pipeline_href(p.pipeline_id), "status": p.status, "job_status": m.job_status(p.status),
        "created_at": p.created_at, "updated_at": p.updated_at, "research_run_id": p.research_run_id,
        "research_status": _research_stage_status(p), "candidate_count": candidates["unique_candidate_count"] if candidates else None,
        "candidate_text": candidates["text"] if candidates else None, "automation_run_id": p.automation_run_id,
        "automation_status": _automation_stage_status(p), "automation_href": automation_href(p.automation_run_id)
        if p.status == m.COMPLETED else None, "selection": p.selection_mode, "auto_build_coverage": p.auto_build_coverage,
    }


def _research_stage_status(p: Pipeline) -> str:
    if p.status == m.CANCELLED:
        return "complete" if p.frozen else "cancelled"
    return {m.CREATED: "pending", m.RESEARCH_RUNNING: "running", m.RESEARCH_FAILED: "failed"}.get(p.status, "complete")


def _automation_stage_status(p: Pipeline) -> str:
    return {m.AUTOMATION_RUNNING: "running", m.AUTOMATION_FAILED: "failed", m.COMPLETED: "complete", m.CANCELLED: "cancelled"}.get(p.status, "pending")
