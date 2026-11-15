"""The orchestrator drives the pipeline through the engines' managers (here: fakes) and records state in the pipeline table.

In-memory DuckDB only.  No Research, no replay, no Automation is run: the fake ports script the three jobs.
"""

from __future__ import annotations

import duckdb
import pytest

from src.workflow import machine as m
from src.workflow import store
from src.workflow.manager import PipelineActive, PipelineManager
from src.workflow.orchestrator import NoCandidates, PipelineBusy, PipelinePlanChanged, observe
from src.workflow.request import parse_pipeline_request
from tests.workflow.fakes import AUTOMATION, AUTOMATION_RUN, COVERAGE, RESEARCH, RESEARCH_RUN, FakePorts

REQUEST = {"research": {}, "handoff": {"selection": "pareto"},
           "automation": {"exit_space": {"target_rs": [2.0], "strategies": {"fixed_target": {}}}}}


@pytest.fixture
def env():
    con = duckdb.connect()
    ports = FakePorts()
    manager = PipelineManager()
    manager.configure(ports, None, fixed=True)
    yield {"con": con, "ports": ports, "manager": manager, "orch": manager.orchestrator}
    con.close()


def make(env, **overrides):
    """Create and start a pipeline (Research is running afterwards)."""
    data = {**REQUEST, **overrides}
    pipeline, existed = env["manager"].create(env["con"], data)
    assert existed is False
    return pipeline


def advance(env, pipeline):
    return env["orch"].advance(env["con"], pipeline.pipeline_id)


def state(env, pipeline):
    return store.get(env["con"], pipeline.pipeline_id).status


def finish_research_and_freeze(env, pipeline):
    env["ports"].finish(RESEARCH)
    return advance(env, pipeline)


# --- A: happy path -----------------------------------------------------------------------------------------------------------------


def test_a_pipeline_runs_research_then_freezes_checks_coverage_and_runs_automation(env):
    ports = env["ports"]
    ports.coverage_steps = []                                           # replay is already complete
    pipeline = make(env)
    assert pipeline.status == m.RESEARCH_RUNNING and ports.count("start_research") == 1 and pipeline.research_run_id == RESEARCH_RUN

    assert advance(env, pipeline).status == m.RESEARCH_RUNNING and ports.count("freeze") == 0       # still running: nothing happens
    ports.finish(RESEARCH)
    pipeline = advance(env, pipeline)
    assert pipeline.status == m.AUTOMATION_RUNNING and ports.count("freeze") == 1 and ports.count("start_automation") == 1
    assert pipeline.automation_run_id == AUTOMATION_RUN and ports.count("start_coverage_build") == 0       # complete coverage: nothing built

    assert advance(env, pipeline).status == m.AUTOMATION_RUNNING
    ports.finish(AUTOMATION)
    pipeline = advance(env, pipeline)
    assert pipeline.status == m.COMPLETED
    assert [h["to"] for h in pipeline.history] == [
        m.RESEARCH_RUNNING, m.CANDIDATES_FROZEN, m.COVERAGE_CHECKING, m.AUTOMATION_READY, m.AUTOMATION_RUNNING, m.COMPLETED]
    assert [h["event"] for h in pipeline.history][0] == m.EV_START                                  # every transition is recorded by name
    assert state(env, pipeline) == m.COMPLETED                                                      # and persisted


def test_an_identical_research_run_that_exists_is_reused_not_rerun(env):
    env["ports"].research_runs.add(RESEARCH_RUN)
    env["ports"].coverage_steps = []
    pipeline = make(env)
    assert env["ports"].count("start_research") == 0
    assert pipeline.status == m.AUTOMATION_RUNNING and "reusing" in pipeline.history[0]["note"]


def test_the_frozen_pool_records_references_and_the_exact_automation_request_only(env):
    env["ports"].coverage_steps = []
    pipeline = make(env)
    pipeline = finish_research_and_freeze(env, pipeline)
    frozen = pipeline.frozen
    assert frozen["pool_id"] == "POOL-fake" and len(frozen["candidate_keys"]) == 15 and len(frozen["source_result_ids"]) == 17
    assert frozen["automation_run_id"] == AUTOMATION_RUN and frozen["automation_request"] == {"candidates": ["opaque"]}
    assert frozen["pool"]["unique_candidate_count"] == 15 and frozen["pool"]["duplicate_count"] == 2


# --- K: no duplicated results ---------------------------------------------------------------------------------------------------------


def test_the_pipeline_row_holds_references_not_research_or_automation_results(env):
    env["ports"].coverage_steps = []
    pipeline = make(env)
    pipeline = finish_research_and_freeze(env, pipeline)
    env["ports"].finish(AUTOMATION)
    advance(env, pipeline)
    columns = {r[0] for r in env["con"].execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = ?", [store.TABLE]).fetchall()}
    assert columns == {"pipeline_id", "status", "created_at", "updated_at", "candidate_selection_mode", "auto_build_coverage",
                       "research_run_id", "automation_run_id", "cancel_requested", "config_json", "jobs_json", "frozen_json",
                       "coverage_json", "error_json", "history_json"}
    tables = {r[0] for r in env["con"].execute("SELECT table_name FROM information_schema.tables").fetchall()}
    assert tables == {store.TABLE}                                     # no pipeline_results, no copy of research / automation rows
    row = env["con"].execute(f"SELECT frozen_json, jobs_json FROM {store.TABLE}").fetchone()
    text = row[0] + row[1]
    assert "discovery_metrics" not in text and "confirmation_metrics" not in text and "pass_pct" not in text
    view = env["manager"].view(env["con"], pipeline.pipeline_id)
    assert view["links"]["research_run"] == f"/research/v2/runs/{RESEARCH_RUN}"
    assert view["links"]["automation_run"] == f"/automation/runs/{AUTOMATION_RUN}"


# --- B / C: research failure, no candidates ------------------------------------------------------------------------------------------


def test_a_research_failure_stops_before_candidate_selection_and_can_be_retried(env):
    ports = env["ports"]
    pipeline = make(env)
    ports.finish(RESEARCH, "FAILED", error="Replay coverage is missing for the Research run")
    pipeline = advance(env, pipeline)
    assert pipeline.status == m.RESEARCH_FAILED and ports.count("freeze") == 0 and ports.count("coverage_check") == 0
    assert pipeline.error["code"] == "research_failed" and "Replay coverage is missing" in pipeline.error["message"]
    assert set(m.ACTIONS[pipeline.status]) == {m.EV_RETRY_RESEARCH, m.EV_CANCEL}
    pipeline = env["orch"].retry_research(env["con"], pipeline.pipeline_id)
    assert pipeline.status == m.RESEARCH_RUNNING and ports.count("start_research") == 2 and pipeline.error is None


def test_no_pareto_candidates_is_an_explicit_state_with_a_reason(env):
    ports = env["ports"]
    ports.freeze_error = NoCandidates("The selected Research runs have no Pareto candidates")
    pipeline = finish_research_and_freeze(env, make(env))
    assert pipeline.status == m.NO_CANDIDATES and pipeline.error["code"] == "no_candidates"
    assert "no Pareto candidates" in pipeline.error["message"]
    assert ports.count("coverage_check") == 0 and ports.count("start_automation") == 0
    assert m.job_status(pipeline.status) == m.STATUS_FAILED and m.ACTIONS[m.NO_CANDIDATES] == ()


def test_a_failure_while_freezing_keeps_research_and_retry_repeats_only_the_handoff(env):
    ports = env["ports"]
    ports.freeze_error = ValueError("period mismatch")
    ports.coverage_steps = []
    pipeline = finish_research_and_freeze(env, make(env))
    assert pipeline.status == m.RESEARCH_FAILED and pipeline.error["code"] == "freeze_failed" and RESEARCH_RUN in ports.research_runs
    ports.freeze_error = None
    pipeline = env["orch"].retry_research(env["con"], pipeline.pipeline_id)
    assert ports.count("start_research") == 1 and ports.count("freeze") == 2         # Research is NOT run again
    assert pipeline.status == m.AUTOMATION_RUNNING


# --- D / E / F: coverage required, manual build, auto-build off --------------------------------------------------------------------------


def test_missing_replay_pauses_at_coverage_required_and_mutates_nothing(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    assert pipeline.status == m.COVERAGE_REQUIRED
    assert pipeline.coverage["step_keys"] == ["layer-orig-1.25R", "layer-rev-1.25R"] and pipeline.coverage["buildable"] is True
    for _ in range(5):
        advance(env, pipeline)                                           # the driver ticking changes nothing: it waits for the user
    assert ports.count("start_coverage_build") == 0 and ports.count("start_automation") == 0
    assert state(env, pipeline) == m.COVERAGE_REQUIRED
    view = env["manager"].view(env["con"], pipeline.pipeline_id)
    assert set(view["actions"]) == {m.EV_BUILD_COVERAGE, m.EV_CANCEL}
    assert next(s for s in view["stages"] if s["key"] == "coverage")["status"] == "waiting"


def test_the_users_confirmed_build_resumes_the_pipeline_through_the_same_preflight(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    pipeline = env["manager"].build_coverage(env["con"], pipeline.pipeline_id, pipeline.coverage["step_keys"])
    assert pipeline.status == m.COVERAGE_BUILDING and ports.calls[-1] == ("start_coverage_build", ["layer-orig-1.25R", "layer-rev-1.25R"])
    assert advance(env, pipeline).status == m.COVERAGE_BUILDING
    ports.finish(COVERAGE)                                               # the coverage job completes; its layers are now stored
    pipeline = advance(env, pipeline)
    assert ports.count("coverage_check") == 2                            # the preflight ran AGAIN after the build
    assert pipeline.status == m.AUTOMATION_RUNNING and ports.count("start_automation") == 1
    assert [h["to"] for h in pipeline.history if h["to"] in (m.COVERAGE_REQUIRED, m.COVERAGE_BUILDING, m.COVERAGE_CHECKING)] == [
        m.COVERAGE_CHECKING, m.COVERAGE_REQUIRED, m.COVERAGE_BUILDING, m.COVERAGE_CHECKING]


def test_a_changed_plan_is_refused_and_nothing_is_built(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    ports.plan_changed = True
    with pytest.raises(PipelinePlanChanged):
        env["manager"].build_coverage(env["con"], pipeline.pipeline_id, ["layer-x"])
    assert state(env, pipeline) == m.COVERAGE_REQUIRED and ports.count("start_coverage_build") == 0


def test_a_refused_plan_change_refreshes_the_stored_plan_so_the_user_can_confirm_the_new_one(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    ports.plan_changed, ports.coverage_steps = True, ["layer-new-3R"]
    with pytest.raises(PipelinePlanChanged):
        env["manager"].build_coverage(env["con"], pipeline.pipeline_id, ["layer-orig-1.25R", "layer-rev-1.25R"])
    stored = store.get(env["con"], pipeline.pipeline_id)
    assert stored.status == m.COVERAGE_REQUIRED and stored.coverage["step_keys"] == ["layer-new-3R"]      # what the page offers next
    ports.plan_changed = False
    stored = env["manager"].build_coverage(env["con"], pipeline.pipeline_id, stored.coverage["step_keys"])
    assert stored.status == m.COVERAGE_BUILDING and ports.calls[-1] == ("start_coverage_build", ["layer-new-3R"])


def test_after_a_build_fails_part_way_the_stored_plan_lists_only_what_is_still_missing(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    pipeline = env["manager"].build_coverage(env["con"], pipeline.pipeline_id, pipeline.coverage["step_keys"])
    ports.coverage_steps = ["layer-rev-1.25R"]                           # the first layer finished and is stored; the second failed
    ports.finish(COVERAGE, "FAILED", error="Replay build failed while generating Reverse 1.25R")
    pipeline = advance(env, pipeline)
    assert pipeline.status == m.COVERAGE_REQUIRED and pipeline.error["code"] == "coverage_build_failed"
    assert pipeline.coverage["step_keys"] == ["layer-rev-1.25R"] and pipeline.coverage["plan"]["steps"] == [{"key": "layer-rev-1.25R"}]
    assert pipeline.coverage["last_error"].startswith("Replay build failed") and pipeline.coverage["auto_attempts"] == 0
    assert state(env, pipeline) == m.COVERAGE_REQUIRED and store.get(env["con"], pipeline.pipeline_id).coverage["step_keys"] == ["layer-rev-1.25R"]
    pipeline = env["manager"].build_coverage(env["con"], pipeline.pipeline_id, pipeline.coverage["step_keys"])            # Retry Coverage
    assert pipeline.status == m.COVERAGE_BUILDING and ports.calls[-1] == ("start_coverage_build", ["layer-rev-1.25R"])


def test_a_failed_build_that_leaves_everything_stored_offers_a_recheck_not_a_rebuild(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    pipeline = env["manager"].build_coverage(env["con"], pipeline.pipeline_id, pipeline.coverage["step_keys"])
    ports.coverage_steps = []                                            # every layer was written before the job reported failure
    ports.finish(COVERAGE, "FAILED", error="The build finished but the coverage preflight still reports missing replay")
    pipeline = advance(env, pipeline)
    assert pipeline.status == m.COVERAGE_REQUIRED and pipeline.coverage["complete"] is True and pipeline.coverage["step_keys"] == []
    stage = next(s for s in env["manager"].view(env["con"], pipeline.pipeline_id)["stages"] if s["key"] == "coverage")
    assert stage["buildable"] is False and stage["blockers"] == []                  # the page offers 'Re-check coverage', nothing to build
    pipeline = env["manager"].build_coverage(env["con"], pipeline.pipeline_id, [])
    assert ports.count("start_coverage_build_nothing") == 1 and pipeline.status == m.AUTOMATION_RUNNING


def test_a_build_is_only_legal_while_coverage_is_required(env):
    ports = env["ports"]
    pipeline = make(env)                                                 # Research is still running
    with pytest.raises(m.InvalidTransition):
        env["manager"].build_coverage(env["con"], pipeline.pipeline_id, ["layer-orig-1.25R"])
    assert ports.count("start_coverage_build") == 0 and state(env, pipeline) == m.RESEARCH_RUNNING


def test_with_auto_build_off_no_replay_is_ever_built_by_the_pipeline(env):
    ports = env["ports"]
    pipeline = make(env)
    assert pipeline.auto_build_coverage is False
    pipeline = finish_research_and_freeze(env, pipeline)
    for _ in range(10):
        pipeline = advance(env, pipeline)
    assert pipeline.status == m.COVERAGE_REQUIRED and ports.count("start_coverage_build") == 0


# --- G: auto-build on ---------------------------------------------------------------------------------------------------------------------


def test_with_the_explicit_option_the_pipeline_builds_exactly_the_planned_layers_once_then_rechecks(env):
    ports = env["ports"]
    pipeline = make(env, coverage={"auto_build": True})
    assert pipeline.auto_build_coverage is True and pipeline.pipeline_id != make_id(REQUEST)
    pipeline = finish_research_and_freeze(env, pipeline)
    assert pipeline.status == m.COVERAGE_BUILDING
    assert ports.calls[-1] == ("start_coverage_build", ["layer-orig-1.25R", "layer-rev-1.25R"])      # the planner's exact steps, nothing else
    assert pipeline.coverage["auto_attempts"] == 1 and "explicit pipeline option" in pipeline.history[-1]["note"]
    ports.finish(COVERAGE)
    pipeline = advance(env, pipeline)
    assert ports.count("coverage_check") == 2 and pipeline.status == m.AUTOMATION_RUNNING


def make_id(request):
    return parse_pipeline_request(request).pipeline_id


def test_a_failed_automatic_build_is_not_retried_automatically(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env, coverage={"auto_build": True}))
    ports.finish(COVERAGE, "FAILED", error="Replay build failed while generating Original 1.25R")
    pipeline = advance(env, pipeline)
    assert pipeline.status == m.COVERAGE_REQUIRED and pipeline.error["code"] == "coverage_build_failed"
    assert pipeline.coverage["last_error"].startswith("Replay build failed")
    for _ in range(5):
        pipeline = advance(env, pipeline)
    assert ports.count("start_coverage_build") == 1 and pipeline.status == m.COVERAGE_REQUIRED       # the user decides what next
    pipeline = env["manager"].build_coverage(env["con"], pipeline.pipeline_id, pipeline.coverage["step_keys"])      # Retry Coverage
    assert pipeline.status == m.COVERAGE_BUILDING and ports.count("start_coverage_build") == 2


def test_auto_build_waits_when_the_replay_writer_is_busy_and_never_builds_what_cannot_be_built(env):
    ports = env["ports"]
    ports.coverage_steps, ports.coverage_blockers = [], [{"label": "Break-even bars", "reason": "Missing source bars"}]
    pipeline = finish_research_and_freeze(env, make(env, coverage={"auto_build": True}))
    assert pipeline.status == m.COVERAGE_REQUIRED and pipeline.coverage["buildable"] is False
    assert pipeline.coverage["blockers"] == [{"label": "Break-even bars", "reason": "Missing source bars"}]
    for _ in range(3):
        advance(env, pipeline)
    assert ports.count("start_coverage_build") == 0
    assert m.EV_BUILD_COVERAGE not in env["manager"].view(env["con"], pipeline.pipeline_id)["actions"]


# --- H: automation failure -------------------------------------------------------------------------------------------------------------


def test_an_automation_failure_keeps_research_and_retry_restarts_only_automation(env):
    ports = env["ports"]
    ports.coverage_steps = []
    pipeline = finish_research_and_freeze(env, make(env))
    ports.finish(AUTOMATION, "FAILED", error="Run error: boom", error_code="internal_error")
    pipeline = advance(env, pipeline)
    assert pipeline.status == m.AUTOMATION_FAILED and pipeline.error["message"] == "Run error: boom"
    assert RESEARCH_RUN in ports.research_runs and pipeline.frozen is not None
    calls_before = list(ports.calls)
    pipeline = env["orch"].retry_automation(env["con"], pipeline.pipeline_id)
    assert pipeline.status == m.AUTOMATION_RUNNING
    new_calls = ports.calls[len(calls_before):]
    assert new_calls == [("start_automation", None)]                      # nothing else was repeated
    ports.finish(AUTOMATION)
    assert advance(env, pipeline).status == m.COMPLETED


def test_automation_that_failed_for_missing_replay_rechecks_coverage_instead(env):
    ports = env["ports"]
    ports.coverage_steps = []
    pipeline = finish_research_and_freeze(env, make(env))
    ports.finish(AUTOMATION, "FAILED", error="Replay coverage is missing", error_code="replay_coverage_missing")
    pipeline = advance(env, pipeline)
    assert pipeline.status == m.AUTOMATION_FAILED and pipeline.error["code"] == "replay_coverage_missing"
    ports.coverage_steps = ["layer-x"]
    pipeline = env["orch"].retry_automation(env["con"], pipeline.pipeline_id)
    assert pipeline.status == m.COVERAGE_REQUIRED and ports.count("start_automation") == 1


def test_automation_waits_while_another_automation_job_owns_the_engine(env):
    ports = env["ports"]
    ports.coverage_steps = []
    ports.busy[AUTOMATION] = "An Automation run is already active"
    pipeline = finish_research_and_freeze(env, make(env))
    assert pipeline.status == m.AUTOMATION_READY and pipeline.jobs["waiting_on"] == "An Automation run is already active"
    del ports.busy[AUTOMATION]
    assert advance(env, pipeline).status == m.AUTOMATION_RUNNING


# --- I: cancellation ---------------------------------------------------------------------------------------------------------------------


def test_cancelling_research_stops_the_research_job_and_keeps_everything_else(env):
    ports = env["ports"]
    pipeline = make(env)
    pipeline = env["manager"].cancel(env["con"], pipeline.pipeline_id)
    assert ports.calls[-1] == ("cancel_job", RESEARCH)
    assert pipeline.status == m.CANCELLED and pipeline.cancel_requested is True
    assert env["manager"].view(env["con"], pipeline.pipeline_id)["stages"][0]["status"] == "cancelled"


def test_a_pipeline_waiting_for_coverage_is_cancelled_at_once_with_no_mutation(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    calls = list(ports.calls)
    pipeline = env["manager"].cancel(env["con"], pipeline.pipeline_id)
    assert pipeline.status == m.CANCELLED and ports.calls == calls and ports.count("cancel_job") == 0
    view = env["manager"].view(env["con"], pipeline.pipeline_id)
    assert [s["status"] for s in view["stages"]][:3] == ["complete", "complete", "cancelled"]
    assert view["actions"] == [m.EV_RESTART] and RESEARCH_RUN in ports.research_runs          # completed Research is untouched


def test_cancelling_a_replay_build_uses_the_coverage_jobs_own_cancellation(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    pipeline = env["manager"].build_coverage(env["con"], pipeline.pipeline_id, pipeline.coverage["step_keys"])
    pipeline = env["manager"].cancel(env["con"], pipeline.pipeline_id)
    assert ports.calls[-1] == ("cancel_job", COVERAGE) and pipeline.status == m.CANCELLED
    assert ports.count("start_automation") == 0


def test_cancelling_automation_cancels_only_the_automation_job(env):
    ports = env["ports"]
    ports.coverage_steps = []
    pipeline = finish_research_and_freeze(env, make(env))
    pipeline = env["manager"].cancel(env["con"], pipeline.pipeline_id)
    assert ports.calls[-1] == ("cancel_job", AUTOMATION) and pipeline.status == m.CANCELLED
    assert RESEARCH_RUN in ports.research_runs and AUTOMATION_RUN not in ports.automation_runs     # nothing was saved


def test_a_job_that_is_not_the_pipelines_is_never_cancelled(env):
    ports = env["ports"]
    pipeline = make(env)
    ports.jobs[RESEARCH] = {**ports.jobs[RESEARCH], "started_at": "someone else's job"}      # a manual Research run replaced it
    pipeline = env["manager"].cancel(env["con"], pipeline.pipeline_id)
    assert ports.count("cancel_job") == 0 and pipeline.status == m.CANCELLED


def test_a_cancelled_pipeline_restarts_and_reuses_what_already_exists(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    pipeline = env["manager"].cancel(env["con"], pipeline.pipeline_id)
    pipeline = env["manager"].restart(env["con"], pipeline.pipeline_id)
    assert ports.count("start_research") == 1                            # the stored Research run is reused
    assert pipeline.status == m.COVERAGE_REQUIRED and pipeline.cancel_requested is False
    with pytest.raises(m.InvalidTransition):
        env["manager"].restart(env["con"], pipeline.pipeline_id)


# --- J: restart / recovery ---------------------------------------------------------------------------------------------------------------


def test_after_a_restart_a_pipeline_whose_research_run_was_saved_continues(env):
    ports = env["ports"]
    ports.coverage_steps = []
    pipeline = make(env)
    ports.reset_jobs()                                                   # the process restarted mid-Research ...
    ports.research_runs.add(RESEARCH_RUN)                                # ... after the run had been saved
    assert advance(env, pipeline).status == m.AUTOMATION_RUNNING


def test_after_a_restart_an_unsaved_research_job_is_reported_as_interrupted_and_retryable(env):
    ports = env["ports"]
    pipeline = make(env)
    ports.reset_jobs()
    pipeline = advance(env, pipeline)
    assert pipeline.status == m.RESEARCH_FAILED and "process may have restarted" in pipeline.error["message"]
    assert m.EV_RETRY_RESEARCH in m.ACTIONS[pipeline.status]


def test_after_a_restart_a_saved_automation_run_completes_the_pipeline_and_an_unsaved_one_fails_it(env):
    ports = env["ports"]
    ports.coverage_steps = []
    pipeline = finish_research_and_freeze(env, make(env))
    assert pipeline.status == m.AUTOMATION_RUNNING
    ports.reset_jobs()
    assert advance(env, pipeline).status == m.AUTOMATION_FAILED          # nothing saved: represented as failed, retryable
    pipeline = env["orch"].retry_automation(env["con"], pipeline.pipeline_id)
    ports.reset_jobs()
    ports.automation_runs.add(AUTOMATION_RUN)
    assert advance(env, pipeline).status == m.COMPLETED                  # the run was saved: complete


def test_after_a_restart_a_lost_replay_build_rechecks_what_is_stored(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    pipeline = env["manager"].build_coverage(env["con"], pipeline.pipeline_id, pipeline.coverage["step_keys"])
    ports.reset_jobs()
    ports.coverage_steps = ["layer-rev-1.25R"]                           # one layer was written before the restart, one was not
    pipeline = advance(env, pipeline)
    assert pipeline.status == m.COVERAGE_REQUIRED and pipeline.coverage["step_keys"] == ["layer-rev-1.25R"]
    assert ports.count("coverage_check") == 2


def test_the_manager_recovers_the_newest_unfinished_pipeline_and_represents_its_state(env):
    ports = env["ports"]
    pipeline = finish_research_and_freeze(env, make(env))
    fresh = PipelineManager()
    fresh.configure(ports, None, fixed=True)
    assert fresh.get_status()["status"] == m.STATUS_IDLE
    fresh.recover(env["con"])
    status = fresh.get_status()
    assert status["pipeline_id"] == pipeline.pipeline_id and status["status"] == m.STATUS_WAITING
    assert status["stage_label"] == "Replay Coverage" and "review the missing replay coverage" in status["message"]


# --- observation + manager rules --------------------------------------------------------------------------------------------------------


def test_observe_distinguishes_a_pipelines_own_job_from_a_foreign_or_vanished_one():
    handle = {"started_at": "t1"}
    assert observe({"status": "RUNNING", "started_at": "t1"}, handle) == "running"
    assert observe({"status": "COMPLETE", "started_at": "t1"}, handle) == "complete"
    assert observe({"status": "FAILED", "started_at": "t1"}, handle) == "failed"
    assert observe({"status": "CANCELLED", "started_at": "t1"}, handle) == "cancelled"
    assert observe({"status": "RUNNING", "started_at": "t2"}, handle) == "gone"
    assert observe({"status": "IDLE", "started_at": None}, handle) == "gone"
    assert observe({"status": "RUNNING"}, None) == "gone"
    assert observe({}, {"existing": True}) == "complete" and observe({}, {"nothing_to_build": True}) == "complete"


def test_creating_an_identical_pipeline_returns_the_existing_one_and_a_second_is_refused_while_one_runs(env):
    first = make(env)
    again, existed = env["manager"].create(env["con"], REQUEST)
    assert existed is True and again.pipeline_id == first.pipeline_id and env["ports"].count("start_research") == 1
    with pytest.raises(PipelineActive, match="still running"):
        env["manager"].create(env["con"], {**REQUEST, "handoff": {"selection": "all_retained"}})


def test_a_busy_research_engine_refuses_creation_and_leaves_no_pipeline_behind(env):
    env["ports"].busy[RESEARCH] = "A Research V2 run is already active"
    with pytest.raises(PipelineBusy):
        env["manager"].create(env["con"], REQUEST)
    assert store.list_pipelines(env["con"]) == []


def test_the_status_follows_the_shared_job_vocabulary_for_the_jobs_indicator(env):
    manager, ports = env["manager"], env["ports"]
    assert manager.get_status()["status"] == "IDLE"
    pipeline = make(env)
    status = manager.get_status()
    assert status["status"] == "RUNNING" and status["stage_label"] == "Research" and status["progress_pct"] == 12.5
    assert status["pipeline_id"] == pipeline.pipeline_id
    ports.finish(RESEARCH)
    pipeline = advance(env, pipeline)
    manager._publish(pipeline)
    assert manager.get_status()["stage_label"] == "Replay Coverage" and manager.get_status()["status"] == "WAITING"
    pipeline = manager.cancel(env["con"], pipeline.pipeline_id)
    assert manager.get_status()["status"] == "CANCELLED"
