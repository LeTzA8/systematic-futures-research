"""The live ports: how the orchestrator talks to the real Research, replay-coverage and Automation managers.

Each method is a thin call into an existing engine API.  Nothing here evaluates, builds or ranks anything itself; the candidate
hand-off goes through the shared Candidate Pool builder and the Automation request layer, coverage through the existing planner
and preflight, and jobs through the existing singleton managers (so the shell Jobs indicator and every busy / guard rule keep
working exactly as for a job started by hand).

``db_path`` is the dashboard's own database file.  With ``db_path = None`` (an in-memory test database) the coverage build and
Automation run synchronously on the supplied connection, the way their routes do in TESTING mode.
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

from src.automation import store as automation_store
from src.automation.candidate_pool import EmptyPoolError, describe_pool
from src.automation.config import parse_automation_config
from src.automation.coverage import check_replay_coverage
from src.automation.coverage_build import CoverageBuildBusyError, PlanChangedError, coverage_build_manager
from src.automation.coverage_plan import plan_coverage_build
from src.automation.request import build_automation_config, config_to_payload
from src.replay.store_guard import OWNER_AUTOMATION_SYNC, ReplayStoreBusyError, replay_store_guard
from src.research import research_v2_store
from src.workflow.orchestrator import NoCandidates, PipelineBusy, PipelinePlanChanged
from src.workflow.request import PipelineRequest

_COVERAGE_KEYS_WITH_CANDIDATE_LISTS = ("requested", "covered", "missing")


def compact_plan(plan: Mapping[str, Any]) -> dict[str, Any]:
    """A coverage plan without its per-layer candidate key lists (a pipeline stores a summary, not thousands of keys)."""
    out = dict(plan)
    for name in _COVERAGE_KEYS_WITH_CANDIDATE_LISTS:
        out[name] = [{**{k: v for k, v in item.items() if k != "candidates"}, "candidate_count": len(item.get("candidates") or [])}
                     for item in plan.get(name) or []]
    return out


class LivePorts:
    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db_path = None if db_path in (None, "") else Path(db_path)

    # -- Research --------------------------------------------------------------------------------------------------------

    def research_run_id(self, con: Any, request: PipelineRequest) -> str:
        from src.research.research_v2_engine import compute_run_id

        return compute_run_id(con, request.research)

    def research_exists(self, con: Any, run_id: str) -> bool:
        return research_v2_store.run_exists(con, run_id)

    def start_research(self, con: Any, request: PipelineRequest) -> dict[str, Any]:
        from src.research.research_v2_engine import plan_research_v2
        from src.research.research_v2_runner import ResearchV2Busy, run_manager

        plan = plan_research_v2(con, request.research)           # refuses (with the exact coverage) what Research itself would refuse
        try:
            state = run_manager.start_run(request.research, self.db_path, force=False, coverage=plan.coverage)
        except ResearchV2Busy as exc:
            raise PipelineBusy(str(exc)) from exc
        return {"started_at": state["started_at"]}

    # -- the hand-off ----------------------------------------------------------------------------------------------------

    def freeze(self, con: Any, research_run_id: str, request: PipelineRequest) -> dict[str, Any]:
        """Freeze the Research run's candidates through the shared pool builder and build the Automation request that deploys them."""
        template = request.template.canonical()
        data: dict[str, Any] = {
            "candidate_source": {"mode": "research_runs", "research_run_ids": [research_run_id], "selection": request.selection},
            "exit_space": template["exit_space"], "account_space": template["account_space"],
            "base_rulebook": template["base_rulebook"], "execution": template["execution"],
        }
        if template["periods"] is not None:
            data["periods"], data["period_policy"] = template["periods"], "explicit"
        else:
            data["period_policy"] = "common"                       # default: the Research run's own Discovery / Confirmation periods
        try:
            config = build_automation_config(con, data)
        except EmptyPoolError as exc:
            raise NoCandidates(str(exc)) from exc
        pool = describe_pool(config.candidates, config.source)
        return {
            "research_run_id": research_run_id, "selection": request.selection, "pool": pool, "pool_id": pool["pool_id"],
            "candidate_keys": [candidate.candidate_key() for candidate in config.candidates],
            "source_result_ids": list(config.source.requested_result_ids),
            "automation_request": config_to_payload(config), "automation_run_id": config.run_id(),
            "size": {k: config.size()[k] for k in ("candidate_count", "exit_configurations_per_candidate", "account_configurations",
                                                   "configurations_per_candidate", "total_configurations", "warning_message")},
        }

    # -- replay coverage -------------------------------------------------------------------------------------------------

    def coverage_check(self, con: Any, automation_request: Mapping[str, Any]) -> dict[str, Any]:
        """The read-only preflight Automation uses, plus the exact plan that would fill what is missing.  Writes nothing."""
        config = parse_automation_config(dict(automation_request))
        context = plan_coverage_build(con, config)
        coverage = check_replay_coverage(con, config, matches_by_setup=context.matches_by_setup)
        plan = context.plan
        blockers = [{"label": e["label"], "reason": e["reason"]} for e in plan.errors]
        blockers += [{"label": r["label"], "reason": r["reason"]} for r in coverage.get("managed_requirements", []) if r.get("blocking")]
        return {
            "complete": bool(coverage["all_covered"]), "buildable": bool(plan.steps), "step_keys": plan.step_keys(),
            "plan": compact_plan(plan.to_dict()), "blockers": blockers, "message": plan.message(),
            "checks": coverage["total_checks"], "missing_checks": coverage["missing_checks"],
        }

    def start_coverage_build(self, con: Any, automation_request: Mapping[str, Any], confirmed_steps: Sequence[str]) -> dict[str, Any]:
        """Start the build of the confirmed layers.  The engine recomputes the plan and refuses a layer the caller did not confirm."""
        config = parse_automation_config(dict(automation_request))
        context = plan_coverage_build(con, config)
        try:
            if self.db_path is None:
                state = coverage_build_manager.run_sync(context, list(confirmed_steps), con)
            else:
                state = coverage_build_manager.start(context, list(confirmed_steps), self.db_path)
        except (CoverageBuildBusyError, ReplayStoreBusyError) as exc:
            raise PipelineBusy(str(exc)) from exc
        except PlanChangedError as exc:
            raise PipelinePlanChanged(str(exc), exc.unconfirmed) from exc
        if state.get("nothing_to_build"):
            return {"nothing_to_build": True}
        return {"started_at": state.get("started_at"), "job_id": state.get("job_id")}

    # -- Automation ------------------------------------------------------------------------------------------------------

    def automation_exists(self, con: Any, run_id: str) -> bool:
        return automation_store.run_exists(con, run_id)

    def start_automation(self, con: Any, automation_request: Mapping[str, Any]) -> dict[str, Any]:
        from src.automation.engine import run_automation
        from src.automation.runner import automation_manager

        config = parse_automation_config(dict(automation_request))
        if self.db_path is None:                                  # in-memory database: run in this call, as the route does under TESTING
            try:
                replay_store_guard.acquire_shared(OWNER_AUTOMATION_SYNC)
            except ReplayStoreBusyError as exc:
                raise PipelineBusy(str(exc)) from exc
            try:
                started = time.perf_counter()
                result = run_automation(con, config)
                automation_store.save_run(con, result, runtime_seconds=time.perf_counter() - started)
            finally:
                replay_store_guard.release(OWNER_AUTOMATION_SYNC)
            return {"sync": True}
        try:
            state = automation_manager.start_run(config, self.db_path, force=False)
        except RuntimeError as exc:                               # an Automation run is already active, or a coverage build writes
            raise PipelineBusy(str(exc)) from exc
        return {"started_at": state["started_at"]}

    # -- jobs ------------------------------------------------------------------------------------------------------------

    @staticmethod
    def _manager(kind: str):
        if kind == "research":
            from src.research.research_v2_runner import run_manager
            return run_manager
        if kind == "coverage":
            return coverage_build_manager
        if kind == "automation":
            from src.automation.runner import automation_manager
            return automation_manager
        raise KeyError(kind)

    def job_status(self, kind: str) -> dict[str, Any]:
        return dict(self._manager(kind).get_status())

    def cancel_job(self, kind: str) -> dict[str, Any]:
        return self._manager(kind).cancel_run()
