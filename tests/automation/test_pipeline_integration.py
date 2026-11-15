"""The Research -> Automation pipeline over the REAL hand-off, coverage planner / builder and Automation engine.

Only the Research stage is stubbed (an identical seeded Research run exists, so the pipeline reuses it, exactly as it would for a
real identical run); freezing the candidates, checking and building replay, and running Automation are the real code on the
synthetic in-memory world.  Nothing touches ``data/research.duckdb``.
"""

from __future__ import annotations

import pytest

from src.automation import store as automation_store
from src.automation.coverage_build import coverage_build_manager
from src.automation.coverage_plan import plan_coverage_build
from src.automation.request import build_automation_config
from src.replay.store_guard import replay_store_guard
from src.workflow import machine as m
from src.workflow import store as pipeline_store
from src.workflow.manager import pipeline_manager
from src.workflow.ports import LivePorts
from tests.automation.conftest import RESEARCH_RUN_ID

FIXED_TABLES = ("fixed_r_results", "reverse_fixed_r_results", "slipped_fixed_r_results", "reverse_slipped_fixed_r_results")


class ReusedResearchPorts(LivePorts):
    """Real freeze / coverage / Automation; Research is the seeded run the pipeline finds already saved (it is reused, never re-run)."""

    def __init__(self) -> None:
        super().__init__(None)                                   # in-memory: coverage builds and Automation run in the call

    def research_run_id(self, con, request):
        return RESEARCH_RUN_ID

    def research_exists(self, con, run_id):
        return True

    def start_research(self, con, request):
        raise AssertionError("an identical Research run exists: the pipeline must not start Research")


def request(targets=(2.0,), *, min_days=(0,), auto_build=False, selection="pareto"):
    return {"research": {}, "handoff": {"selection": selection}, "coverage": {"auto_build": auto_build},
            "automation": {"exit_space": {"target_rs": list(targets), "strategies": {"fixed_target": {}}},
                           "account_space": {"dlls_usd": [None], "one_trade_per_session": [False], "min_trading_days": list(min_days)}}}


@pytest.fixture(autouse=True)
def _idle():
    pipeline_manager.reset_for_tests()
    coverage_build_manager.reset_for_tests()
    replay_store_guard.reset_for_tests()
    pipeline_manager.configure(ReusedResearchPorts(), None, fixed=True)
    yield
    pipeline_manager.reset_for_tests()
    coverage_build_manager.reset_for_tests()
    replay_store_guard.reset_for_tests()


def table_counts(con) -> dict[str, int]:
    return {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in FIXED_TABLES}


def direct_config(con, targets, min_days=(0,), selection="pareto"):
    """The Automation configuration a user would build by hand from the same Research run: what the pipeline must reproduce."""
    return build_automation_config(con, {
        "candidate_source": {"mode": "research_runs", "research_run_ids": [RESEARCH_RUN_ID], "selection": selection},
        "period_policy": "common", "exit_space": {"target_rs": list(targets), "strategies": {"fixed_target": {}}},
        "account_space": {"dlls_usd": [None], "one_trade_per_session": [False], "min_trading_days": list(min_days)},
    })


def test_a_pipeline_over_complete_replay_freezes_the_pool_and_runs_automation_to_completion(world):
    con = world["con"]
    pipeline, existed = pipeline_manager.create(con, request())
    assert existed is False and pipeline.status == m.COMPLETED
    assert [h["to"] for h in pipeline.history] == [
        m.RESEARCH_RUNNING, m.CANDIDATES_FROZEN, m.COVERAGE_CHECKING, m.AUTOMATION_READY, m.AUTOMATION_RUNNING, m.COMPLETED]

    # The SAME candidate-pool builder: the pipeline froze exactly the configuration a hand-built request produces.
    assert pipeline.automation_run_id == direct_config(con, (2.0,)).run_id()
    frozen = pipeline.frozen
    assert frozen["pool"]["unique_candidate_count"] == 2 and frozen["pool"]["raw_source_count"] == 2 and frozen["selection"] == "pareto"
    assert sorted(frozen["source_result_ids"]) == ["RR-ES-ORIG-F300", "RR-ES-REV-BUF3"] and len(frozen["candidate_keys"]) == 2
    assert frozen["pool"]["is_global_pareto"] is False and frozen["pool"]["mode"] == "research_runs"

    # Automation's own store holds the results; the pipeline row only references the run.
    run = automation_store.get_run(con, pipeline.automation_run_id)
    assert run["status"] == "COMPLETE" and run["candidate_count"] == 2 and run["source_mode"] == "research_runs"
    assert run["config"]["source"]["research_run_ids"] == [RESEARCH_RUN_ID] and run["config"]["source"]["period_policy"] == "common"
    assert run["config"]["periods"]["discovery_end"] == "2017-12-31"                 # the Research run's own period by default
    assert automation_store.list_results(con, pipeline.automation_run_id, summary_only=True)["filtered_count"] == 2
    row = con.execute(f"SELECT frozen_json FROM {pipeline_store.TABLE}").fetchone()[0]
    assert "discovery_metrics" not in row and "pass_pct" not in row
    view = pipeline_manager.view(con, pipeline.pipeline_id)
    assert view["links"]["automation_run"] == f"/automation/runs/{pipeline.automation_run_id}" and view["status"] == m.COMPLETED


def test_all_retained_hands_over_every_retained_candidate(world):
    con = world["con"]
    pipeline, _ = pipeline_manager.create(con, request(selection="all_retained", min_days=(0, 1)))
    assert pipeline.status == m.COMPLETED and pipeline.frozen["pool"]["unique_candidate_count"] == 4
    assert pipeline.automation_run_id == direct_config(con, (2.0,), min_days=(0, 1), selection="all_retained").run_id()


def test_a_pipeline_waiting_for_replay_builds_nothing_until_the_user_confirms_the_exact_plan(writable_world):
    con = writable_world["con"]
    before = table_counts(con)
    pipeline, _ = pipeline_manager.create(con, request(targets=(1.25,), min_days=(0, 2)))
    assert pipeline.status == m.COVERAGE_REQUIRED and table_counts(con) == before          # nothing was written
    coverage = pipeline.coverage
    expected = plan_coverage_build(con, build_automation_config(con, {**pipeline.frozen["automation_request"]})).plan
    assert coverage["step_keys"] == expected.step_keys() and len(coverage["step_keys"]) == 4      # gross + Moderate, both directions
    assert {s["role"] for s in coverage["plan"]["steps"]} == {"prerequisite", "requested"}
    assert coverage["buildable"] is True and coverage["blockers"] == []
    for _ in range(3):
        pipeline_manager.tick(con)
    assert table_counts(con) == before and automation_store.run_exists(con, pipeline.automation_run_id) is False

    done = pipeline_manager.build_coverage(con, pipeline.pipeline_id, coverage["step_keys"])
    assert done.status == m.COMPLETED                                                       # build -> preflight again -> Automation
    after = table_counts(con)
    assert all(after[t] > before[t] for t in FIXED_TABLES)                                  # exactly the 1.25R layers were added
    assert [h["to"] for h in done.history].count(m.COVERAGE_CHECKING) == 2                  # the preflight ran again after the build
    assert automation_store.run_exists(con, done.automation_run_id)


def test_cancelling_while_waiting_for_replay_leaves_replay_and_research_untouched(writable_world):
    con = writable_world["con"]
    pipeline, _ = pipeline_manager.create(con, request(targets=(0.75,)))
    assert pipeline.status == m.COVERAGE_REQUIRED
    before = table_counts(con)
    runs_before = con.execute("SELECT count(*) FROM research_v2_results").fetchone()[0]
    cancelled = pipeline_manager.cancel(con, pipeline.pipeline_id)
    assert cancelled.status == m.CANCELLED and table_counts(con) == before
    assert con.execute("SELECT count(*) FROM research_v2_results").fetchone()[0] == runs_before
    assert automation_store.run_exists(con, cancelled.automation_run_id) is False


def test_the_explicit_auto_build_option_builds_the_planned_layers_once_and_then_runs_automation(writable_world):
    con = writable_world["con"]
    before = table_counts(con)
    pipeline, _ = pipeline_manager.create(con, request(targets=(1.75,), auto_build=True))
    assert pipeline.status == m.COMPLETED and pipeline.auto_build_coverage is True
    assert pipeline.coverage["auto_attempts"] == 1
    after = table_counts(con)
    assert all(after[t] > before[t] for t in FIXED_TABLES)
    assert coverage_build_manager.get_status()["total_work"] == 4                             # only the four planned layers
    assert [h["to"] for h in pipeline.history].count(m.COVERAGE_BUILDING) == 1
    assert [h["note"] for h in pipeline.history if h["to"] == m.COVERAGE_BUILDING] == [
        "Automatic build of the exact missing replay (explicit pipeline option)"]


def test_managed_exits_never_enter_the_pipelines_coverage_plan(writable_world):
    con = writable_world["con"]
    body = request(targets=(2.0,), min_days=(0, 4))
    body["automation"]["exit_space"] = {"target_rs": [2.0], "strategies": {"break_even": {"be_arm_rs": [1.0]}, "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]}}}
    body["coverage"] = {"auto_build": True}
    pipeline, _ = pipeline_manager.create(con, body)
    assert pipeline.status == m.COMPLETED and pipeline.coverage["step_keys"] == []
    assert pipeline.coverage["plan"]["steps"] == [] and not [h for h in pipeline.history if h["to"] == m.COVERAGE_BUILDING]
