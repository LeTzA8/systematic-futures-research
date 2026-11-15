"""The replay coverage BUILD job: exact layers, idempotent, failure- and cancellation-safe, serialized with Automation.

The synthetic world is an in-memory DuckDB with real one-minute bars and stored Original + Reverse replay produced by the
repository's own entry points; this module builds into a private copy of it (``writable_world``), so no real data, replay or
production path is touched.  Each test asks for a target no other test uses.
"""

from __future__ import annotations

import threading

import pytest

import src.automation.coverage_build as coverage_build
from src.automation.config import parse_automation_config
from src.automation.coverage import check_replay_coverage
from src.automation.coverage_build import (
    CoverageBuildBusyError, PlanChangedError, coverage_build_manager,
)
from src.automation.coverage_plan import plan_coverage_build
from src.automation.runner import automation_manager
from src.replay.layer_builder import GROSS_TABLES, PENALTY_TABLES, build_layer, ReplayLayer
from src.replay.results import ReplayCancelledError, replay_fixed_r_setup
from src.replay.store_guard import OWNER_AUTOMATION, ReplayStoreBusyError, replay_store_guard
from tests.automation.conftest import BUFFER_3, candidate, payload

pytestmark = pytest.mark.usefixtures("_idle_build_manager")


@pytest.fixture
def _idle_build_manager():
    coverage_build_manager.reset_for_tests()
    replay_store_guard.reset_for_tests()
    yield
    coverage_build_manager.reset_for_tests()
    replay_store_guard.reset_for_tests()


def config_for(world, direction="reverse", targets=(1.25,), penalty="moderate"):
    body = payload([candidate(world["es"], direction, BUFFER_3)], strategies={"fixed_target": {}}, targets=targets)
    body["execution"] = {"fee_profile": "prop_firm_standard", "penalty_profile": penalty, "resolution": "1m"}
    return parse_automation_config(body)


def context_for(world, **kwargs):
    return plan_coverage_build(world["con"], config_for(world, **kwargs))


def inventory(con) -> dict:
    """Row count per stored (table, target, profile): the whole replay store, as it is."""
    out = {}
    for table in (*GROSS_TABLES.values(), *PENALTY_TABLES.values()):
        exists = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchone()[0]
        if not exists:
            continue
        profile = "'zero'" if table in GROSS_TABLES.values() else "slippage_profile"
        for target, prof, count in con.execute(f"SELECT target_r, {profile}, count(*) FROM {table} GROUP BY 1, 2").fetchall():
            out[(table, round(target, 4), prof)] = count
    return out


def fingerprint(con) -> dict:
    """A content hash per stored layer, so 'unchanged' means the rows themselves, not just their number."""
    out = {}
    for table in (*GROSS_TABLES.values(), *PENALTY_TABLES.values()):
        exists = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchone()[0]
        if exists:
            for target, digest in con.execute(
                f"SELECT target_r, hash(string_agg(setup_id || outcome || coalesce(CAST(exit_price AS VARCHAR), '') "
                f"|| coalesce(CAST(fill_price AS VARCHAR), ''), '|' ORDER BY setup_id)) FROM {table} GROUP BY 1").fetchall():
                out[(table, round(target, 4))] = digest
    return out


def sample_setup(con, direction):
    return con.execute("SELECT setup_id FROM setups ORDER BY setup_id LIMIT 1 OFFSET 7").fetchone()[0]


# --- the layers a build creates are exactly the requested ones -------------------------------------------------------------


def test_building_a_missing_reverse_layer_completes_exactly_that_layer_and_changes_nothing_else(writable_world):
    con = writable_world["con"]
    context = context_for(writable_world, direction="reverse", targets=(1.25,))
    assert check_replay_coverage(con, context.config, matches_by_setup=context.matches_by_setup)["all_covered"] is False
    assert [(s.layer.label, s.role) for s in context.plan.steps] == [("Reverse · 1.25R · Gross", "prerequisite"), ("Reverse · 1.25R · Moderate", "requested")]
    before, hashes = inventory(con), fingerprint(con)
    total = con.execute("SELECT count(*) FROM setups").fetchone()[0]

    state = coverage_build_manager.run_sync(context, context.plan.step_keys(), con)

    assert state["status"] == "COMPLETE" and state["job_state"] == "complete" and state["stage_label"] == "Completed"
    assert state["completed_work"] == state["total_work"] == 2 and state["progress_pct"] == 100.0
    assert state["verification"]["stored_complete"] is True and state["verification"]["all_covered"] is True
    after = inventory(con)
    # The two new layers hold one row per canonical opportunity ...
    assert after[("reverse_fixed_r_results", 1.25, "zero")] == total
    assert after[("reverse_slipped_fixed_r_results", 1.25, "moderate")] == total
    # ... and nothing else moved: no other direction, target, penalty or table, and every existing row is byte-identical.
    assert {k: v for k, v in after.items() if k not in {("reverse_fixed_r_results", 1.25, "zero"), ("reverse_slipped_fixed_r_results", 1.25, "moderate")}} == before
    assert {k: v for k, v in fingerprint(con).items() if k[1] != 1.25} == {k: v for k, v in hashes.items()}
    # The preflight the planner uses now agrees.
    cov = check_replay_coverage(con, context.config, matches_by_setup=context.matches_by_setup)
    assert cov["all_covered"] is True and cov["stored_requirements"][0]["status"] == "complete" and cov["fill_available"] is False


def test_the_built_rows_are_what_the_shared_replay_produces_for_that_setup(writable_world):
    con = writable_world["con"]
    for direction, target in (("reverse", 0.75), ("original", 2.5)):
        context = context_for(writable_world, direction=direction, targets=(target,), penalty="zero")
        coverage_build_manager.run_sync(context, context.plan.step_keys(), con)
        table = GROSS_TABLES[direction]
        for setup_id in [sample_setup(con, direction), con.execute("SELECT setup_id FROM setups ORDER BY setup_id DESC LIMIT 1").fetchone()[0]]:
            stored = con.execute(
                f"SELECT outcome, exit_price, fill_price, effective_target_r FROM {table} WHERE setup_id = ? AND abs(target_r - ?) < 1e-9",
                [setup_id, target]).fetchone()
            replay = replay_fixed_r_setup(setup_id, target_r=target, con=con, direction_mode=direction)
            assert stored[0] == replay.outcome and stored[1] == replay.exit_price and stored[2] == replay.fill_price
            assert stored[3] == replay.effective_target_r


def test_a_reverse_gross_layer_equals_the_reverse_builder_the_cli_path_uses(writable_world):
    """The layer builder and ``batch_run_reverse_fixed_r`` (the historical Reverse entry point) produce the same outcomes."""
    from src.replay.results import batch_run_reverse_fixed_r, run_fixed_r_all_setups

    con = writable_world["con"]
    _summary, via_layer = run_fixed_r_all_setups(target_r=1.3, con=con, persist=False, direction_mode="reverse")
    via_batch = batch_run_reverse_fixed_r(con, target_rs=(1.3,), persist=False)[1.3]
    assert len(via_layer) == len(via_batch) > 100
    assert sorted((o.to_dict() for o in via_layer), key=lambda d: d["setup_id"]) == sorted((o.to_dict() for o in via_batch), key=lambda d: d["setup_id"])
    assert ("reverse_fixed_r_results", 1.3, "zero") not in inventory(con)               # persist=False wrote nothing


def test_original_and_an_arbitrary_target_build_through_the_same_workflow(writable_world):
    con = writable_world["con"]
    context = context_for(writable_world, direction="original", targets=(4.0,))
    assert [s.layer.direction for s in context.plan.steps] == ["original", "original"]
    state = coverage_build_manager.run_sync(context, context.plan.step_keys(), con)
    assert state["status"] == "COMPLETE"
    assert inventory(con)[("slipped_fixed_r_results", 4.0, "moderate")] == con.execute("SELECT count(*) FROM setups").fetchone()[0]
    assert ("reverse_fixed_r_results", 4.0, "zero") not in inventory(con)           # the other direction was not built


def test_the_zero_penalty_builds_only_the_gross_layer(writable_world):
    con = writable_world["con"]
    before_penalty = {k: v for k, v in inventory(con).items() if k[0] in PENALTY_TABLES.values()}
    context = context_for(writable_world, direction="reverse", targets=(5.0,), penalty="zero")
    assert [s.layer.label for s in context.plan.steps] == ["Reverse · 5R · Gross"]
    assert coverage_build_manager.run_sync(context, context.plan.step_keys(), con)["status"] == "COMPLETE"
    assert {k: v for k, v in inventory(con).items() if k[0] in PENALTY_TABLES.values()} == before_penalty


# --- idempotency ------------------------------------------------------------------------------------------------------------


def test_repeating_a_completed_build_is_nothing_to_build_and_writes_nothing(writable_world):
    con = writable_world["con"]
    context = context_for(writable_world, direction="reverse", targets=(3.5,))
    coverage_build_manager.run_sync(context, context.plan.step_keys(), con)
    snapshot, hashes = inventory(con), fingerprint(con)

    again = context_for(writable_world, direction="reverse", targets=(3.5,))
    assert again.plan.nothing_to_build and again.plan.steps == ()
    state = coverage_build_manager.run_sync(again, again.plan.step_keys(), con)
    assert state["nothing_to_build"] is True and state["message"] == "Nothing to build. Coverage is already complete."
    assert state["status"] == "COMPLETE" and state["total_work"] == 0
    assert inventory(con) == snapshot and fingerprint(con) == hashes


def test_a_layer_another_process_completed_meanwhile_is_skipped_not_rebuilt(writable_world):
    con = writable_world["con"]
    context = context_for(writable_world, direction="reverse", targets=(1.75,))
    gross = context.plan.steps[0].layer
    build_layer(con, gross)                                                    # "another process" builds the prerequisite
    built = []
    real = coverage_build.build_layer
    coverage_build.build_layer = lambda c, layer, **kw: (built.append(layer.label), real(c, layer, **kw))[1]
    try:
        state = coverage_build_manager.run_sync(context, context.plan.step_keys(), con)
    finally:
        coverage_build.build_layer = real
    assert built == ["Reverse · 1.75R · Moderate"]                              # the gross layer was detected and skipped
    assert [s["status"] for s in state["steps"]] == ["skipped", "done"] and state["status"] == "COMPLETE"


# --- failure and cancellation --------------------------------------------------------------------------------------------------


def test_a_failed_layer_preserves_finished_layers_and_names_the_failed_combination(writable_world, monkeypatch):
    con = writable_world["con"]
    context = context_for(writable_world, direction="reverse", targets=(0.5,))
    real = coverage_build.build_layer

    def flaky(c, layer, **kw):
        if not layer.is_gross:
            raise RuntimeError("synthetic disk error")
        return real(c, layer, **kw)

    monkeypatch.setattr(coverage_build, "build_layer", flaky)
    state = coverage_build_manager.run_sync(context, context.plan.step_keys(), con)
    assert state["status"] == "FAILED" and state["job_state"] == "failed" and state["error_code"] == "replay_build_failed"
    assert state["failed_step"] == "Reverse · 0.5R · Moderate"
    assert "Replay build failed while generating Reverse · 0.5R · Moderate." in state["error"]
    assert "Existing completed coverage was preserved." in state["error"] and "synthetic disk error" in state["error"]
    assert [s["status"] for s in state["steps"]] == ["done", "failed"]
    stored = inventory(con)
    assert stored[("reverse_fixed_r_results", 0.5, "zero")] > 0 and ("reverse_slipped_fixed_r_results", 0.5, "moderate") not in stored

    # Retry: the plan is recomputed, only the still-missing layer remains, and it completes.
    monkeypatch.setattr(coverage_build, "build_layer", real)
    retry = context_for(writable_world, direction="reverse", targets=(0.5,))
    assert [s.layer.label for s in retry.plan.steps] == ["Reverse · 0.5R · Moderate"]
    assert coverage_build_manager.run_sync(retry, retry.plan.step_keys(), con)["status"] == "COMPLETE"


def test_layers_that_never_started_are_reported_as_not_run(writable_world, monkeypatch):
    con = writable_world["con"]
    context = context_for(writable_world, direction="original", targets=(0.45,))
    before = inventory(con)

    def broken(*args, **kwargs):
        raise RuntimeError("the very first layer fails")

    monkeypatch.setattr(coverage_build, "build_layer", broken)
    state = coverage_build_manager.run_sync(context, context.plan.step_keys(), con)
    assert state["status"] == "FAILED" and state["failed_step"] == "Original · 0.45R · Gross"
    assert [s["status"] for s in state["steps"]] == ["failed", "not_run"] and state["completed_work"] == 0
    assert inventory(con) == before


def test_cancelling_never_writes_the_layer_in_progress_and_keeps_finished_layers(writable_world, monkeypatch):
    con = writable_world["con"]
    context = context_for(writable_world, direction="original", targets=(0.6,))
    real = coverage_build.build_layer

    def cancel_second(c, layer, **kw):
        if not layer.is_gross:
            coverage_build_manager._cancel_flag.set()                           # what POST /build/cancel does
        return real(c, layer, **kw)

    monkeypatch.setattr(coverage_build, "build_layer", cancel_second)
    state = coverage_build_manager.run_sync(context, context.plan.step_keys(), con)
    assert state["status"] == "CANCELLED" and state["job_state"] == "cancelled"
    assert [s["status"] for s in state["steps"]] == ["done", "cancelled"]
    stored = inventory(con)
    assert stored[("fixed_r_results", 0.6, "zero")] > 0 and ("slipped_fixed_r_results", 0.6, "moderate") not in stored
    assert "not written" in state["message"] and state["current_step"] is None

    monkeypatch.setattr(coverage_build, "build_layer", real)
    resume = context_for(writable_world, direction="original", targets=(0.6,))
    assert [s.layer.label for s in resume.plan.steps] == ["Original · 0.6R · Moderate"]


def test_the_shared_builder_raises_before_writing_when_cancelled(writable_world):
    con = writable_world["con"]
    before = inventory(con)
    with pytest.raises(ReplayCancelledError):
        build_layer(con, ReplayLayer("reverse", 0.9, "moderate"), cancel_check=lambda: True)
    assert inventory(con) == before


def test_a_builder_that_returns_without_storing_is_never_reported_complete(writable_world, monkeypatch):
    con = writable_world["con"]
    context = context_for(writable_world, direction="reverse", targets=(0.8,))
    monkeypatch.setattr(coverage_build, "build_layer", lambda *a, **k: 1234)         # claims success, writes nothing
    state = coverage_build_manager.run_sync(context, context.plan.step_keys(), con)
    assert state["status"] == "FAILED" and state["error_code"] == "replay_build_failed" and "is not stored" in state["error"]
    assert state["verification"] is None and state["completed_work"] == 0


def test_complete_requires_the_coverage_recheck_to_agree(writable_world, monkeypatch):
    con = writable_world["con"]
    context = context_for(writable_world, direction="reverse", targets=(0.85,))
    real = coverage_build.check_replay_coverage

    def still_missing(c, config, **kw):
        out = real(c, config, **kw)
        out["stored_requirements"][0]["blocking"] = True                              # the preflight disagrees with the builder
        out["stored_requirements"][0]["status"] = "partial"
        return out

    monkeypatch.setattr(coverage_build, "check_replay_coverage", still_missing)
    state = coverage_build_manager.run_sync(context, context.plan.step_keys(), con)
    assert state["status"] == "FAILED" and state["error_code"] == "coverage_still_incomplete"
    assert state["verification"]["stored_complete"] is False and "Reverse 0.85R" in state["error"]


# --- the request is frozen; one job at a time ----------------------------------------------------------------------------------


def test_the_started_job_is_a_frozen_snapshot_and_a_matching_request_attaches_to_it(writable_world, monkeypatch):
    con = writable_world["con"]
    context = context_for(writable_world, direction="reverse", targets=(0.95,))
    gate, entered = threading.Event(), threading.Event()
    real = coverage_build.build_layer

    def gated(c, layer, **kw):
        entered.set()
        gate.wait(30)
        return real(c, layer, **kw)

    monkeypatch.setattr(coverage_build, "build_layer", gated)
    confirmed = context.plan.step_keys()
    worker = threading.Thread(target=lambda: coverage_build_manager.run_sync(context, list(confirmed), con), daemon=True)
    worker.start()
    assert entered.wait(30)
    running = coverage_build_manager.get_status()
    assert running["job_state"] == "running" and running["stage"] in ("prerequisites", "building") and running["total_work"] == 2

    confirmed.append("tampered|9.0000|zero|v1|1m")                                    # later frontend changes cannot reach the job
    frozen = [s["key"] for s in coverage_build_manager.get_status()["steps"]]
    assert frozen == context.plan.step_keys() and len(frozen) == 2

    same = context_for(writable_world, direction="reverse", targets=(0.95,))
    attached = coverage_build_manager.start(same, same.plan.step_keys())
    assert attached["already_running"] is True and attached["job_id"] == running["job_id"]       # J: the same plan is already running

    other = context_for(writable_world, direction="original", targets=(0.97,))
    with pytest.raises(CoverageBuildBusyError, match="already running"):
        coverage_build_manager.start(other, other.plan.step_keys())
    gate.set()
    worker.join(60)
    assert coverage_build_manager.get_status()["status"] == "COMPLETE"


def test_a_layer_the_user_did_not_confirm_is_never_built(writable_world):
    con = writable_world["con"]
    context = context_for(writable_world, direction="reverse", targets=(0.65,))
    before = inventory(con)
    with pytest.raises(PlanChangedError, match="Reverse · 0.65R · Moderate"):
        coverage_build_manager.run_sync(context, [context.plan.steps[0].key], con)      # confirmed only the gross prerequisite
    with pytest.raises(PlanChangedError):
        coverage_build_manager.run_sync(context, [], con)
    assert inventory(con) == before and not coverage_build_manager.is_running() and replay_store_guard.writer() is None


# --- concurrency with Automation ----------------------------------------------------------------------------------------------


def test_a_build_refuses_to_start_while_an_automation_run_uses_the_replay_store(writable_world):
    con = writable_world["con"]
    context = context_for(writable_world, direction="reverse", targets=(0.55,))
    before = inventory(con)
    replay_store_guard.acquire_shared(OWNER_AUTOMATION)                               # what a running Automation job holds
    with pytest.raises(ReplayStoreBusyError, match="Automation run is using the replay store"):
        coverage_build_manager.run_sync(context, context.plan.step_keys(), con)
    assert inventory(con) == before and not coverage_build_manager.is_running()
    replay_store_guard.release(OWNER_AUTOMATION)
    assert coverage_build_manager.run_sync(context, context.plan.step_keys(), con)["status"] == "COMPLETE"


def test_automation_refuses_to_start_while_a_build_is_writing_the_store(writable_world):
    cfg = config_for(writable_world, direction="original", targets=(2.0,))
    replay_store_guard.acquire_exclusive("replay_coverage")
    with pytest.raises(RuntimeError, match="replay coverage build is writing the replay store"):
        automation_manager.start_run(cfg, db_path="unused.duckdb")
    assert automation_manager.get_status()["job_state"] == "idle"                      # it never started: no job, no thread


def test_two_builds_cannot_hold_the_store_at_once():
    replay_store_guard.acquire_exclusive("replay_coverage")
    with pytest.raises(ReplayStoreBusyError, match="already writing"):
        replay_store_guard.acquire_exclusive("replay_coverage")
    replay_store_guard.release("replay_coverage")
    replay_store_guard.acquire_shared("automation")
    replay_store_guard.acquire_shared("another-reader")                               # readers coexist
    with pytest.raises(ReplayStoreBusyError):
        replay_store_guard.acquire_exclusive("replay_coverage")
