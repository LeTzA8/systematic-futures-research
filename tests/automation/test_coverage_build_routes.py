"""The replay coverage API: read-only plan, one explicit mutating build, normalized status, serialized with Automation.

Hermetic Flask tests over an in-memory synthetic world (``writable_world``): the dashboard runs in TESTING mode, so the build route
finishes inside the request.  Nothing here touches ``data/research.duckdb``, real replay or real bars.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("flask")

import src.automation.coverage_plan as coverage_plan  # noqa: E402
import src.dashboard.app as dashboard_app  # noqa: E402
from src.automation.coverage_build import CoverageBuildBusyError, coverage_build_manager  # noqa: E402
from src.replay.store_guard import replay_store_guard  # noqa: E402
from tests.automation.conftest import BUFFER_3, candidate, payload  # noqa: E402
from tests.automation.test_coverage_build import inventory  # noqa: E402


@pytest.fixture(autouse=True)
def _idle():
    coverage_build_manager.reset_for_tests()
    replay_store_guard.reset_for_tests()
    yield
    coverage_build_manager.reset_for_tests()
    replay_store_guard.reset_for_tests()


@pytest.fixture
def client(writable_world, monkeypatch):
    monkeypatch.setattr(dashboard_app, "get_db", lambda: writable_world["con"])
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as test_client:
        yield test_client


def post(client, url, body=None, **kwargs):
    return client.post(url, data=json.dumps(body if body is not None else {}), content_type="application/json", **kwargs)


def request_body(world, direction="reverse", targets=(1.25,), strategies=None, penalty="moderate", **extra):
    body = payload([candidate(world["es"], direction, BUFFER_3)], strategies=strategies or {"fixed_target": {}}, targets=targets)
    body["execution"] = {"fee_profile": "prop_firm_standard", "penalty_profile": penalty, "resolution": "1m"}
    return {**body, **extra}


# --- preflight stays read-only and now names the unique requirements ------------------------------------------------------------


def test_preflight_and_plan_are_read_only_and_list_the_exact_missing_layers(client, writable_world):
    before = inventory(writable_world["con"])
    body = request_body(writable_world, targets=(1.25, 2.0))
    cov = post(client, "/api/automation/preflight", body).get_json()
    assert cov["all_covered"] is False and cov["fill_available"] is True
    assert [(r["label"], r["status"]) for r in cov["stored_requirements"]] == [("Reverse 1.25R · Moderate", "missing"), ("Reverse 2R · Moderate", "complete")]

    plan = post(client, "/api/automation/coverage/plan", body)
    assert plan.status_code == 200
    plan = plan.get_json()
    assert plan["buildable"] is True and plan["nothing_to_build"] is False and plan["active_build"] is None
    assert [s["label"] for s in plan["steps"]] == ["Reverse · 1.25R · Gross", "Reverse · 1.25R · Moderate"]
    assert [s["label"] for s in plan["prerequisites"]] == ["Reverse · 1.25R · Gross"]
    assert [r["label"] for r in plan["missing"]] == ["Reverse · 1.25R · Moderate"] and [r["label"] for r in plan["covered"]] == ["Reverse · 2R · Moderate"]
    assert plan["summary"]["missing_combinations"] == 1 and plan["summary"]["existing_combinations"] == 1
    assert plan["summary"]["setups_per_layer"] > 100 and plan["plan_id"].startswith("RC-") and plan["step_keys"] == [s["key"] for s in plan["steps"]]
    assert inventory(writable_world["con"]) == before                                 # selecting / planning / checking never builds
    assert client.get("/api/automation/coverage/plan").status_code == 405           # a plan is a POST of the configuration, never a GET


def test_managed_strategies_have_no_fill_action(client, writable_world):
    body = request_body(writable_world, targets=(1.25,), strategies={"break_even": {"be_arm_rs": [0.5]}, "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]}})
    cov = post(client, "/api/automation/preflight", body).get_json()
    assert cov["all_covered"] is True and cov["fill_available"] is False and cov["stored_requirements"] == []
    assert {r["strategy"] for r in cov["managed_requirements"]} == {"break_even", "r_trail"}
    plan = post(client, "/api/automation/coverage/plan", body).get_json()
    assert plan["steps"] == [] and plan["nothing_to_build"] is True and plan["message"] == "Nothing to build. Coverage is already complete."


# --- the build ------------------------------------------------------------------------------------------------------------------


def test_build_needs_the_confirmed_plan_and_no_path_can_be_supplied(client, writable_world):
    before = inventory(writable_world["con"])
    body = request_body(writable_world, targets=(1.5,))
    refused = post(client, "/api/automation/coverage/build", body)
    assert refused.status_code == 400 and refused.get_json()["code"] == "plan_not_confirmed"
    assert post(client, "/api/automation/coverage/build", {**body, "confirmed_steps": "everything"}).status_code == 400
    for forbidden in ("db_path", "database", "parquet_path", "dbn_path"):
        res = post(client, "/api/automation/coverage/build", {**body, "confirmed_steps": [], forbidden: "C:/anywhere/else.duckdb"})
        assert res.status_code == 400 and "Unknown field" in res.get_json()["error"], forbidden
    assert inventory(writable_world["con"]) == before


def test_confirmed_build_runs_as_its_own_job_and_the_planner_can_recheck(client, writable_world):
    con = writable_world["con"]
    body = request_body(writable_world, targets=(1.5,))
    plan = post(client, "/api/automation/coverage/plan", body).get_json()
    runs_before = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'automation_runs'").fetchone()[0]

    res = post(client, "/api/automation/coverage/build", {**body, "confirmed_steps": plan["step_keys"]})
    assert res.status_code == 200
    state = res.get_json()
    assert state["status"] == "COMPLETE" and state["verification"]["all_covered"] is True and state["plan"]["plan_id"] == plan["plan_id"]
    assert [s["status"] for s in state["steps"]] == ["done", "done"]

    status = client.get("/api/automation/coverage/build/status").get_json()                        # the normalized shared job shape
    assert status["job_state"] == "complete" and status["stage_label"] == "Completed" and status["progress_pct"] == 100.0
    assert status["workspace_href"] == "/automation/new" and status["elapsed_seconds"] is not None
    assert client.get("/api/automation/status").get_json()["job_state"] == "idle"                  # Automation is NOT running
    assert con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'automation_runs'").fetchone()[0] == runs_before

    cov = post(client, "/api/automation/preflight", body).get_json()                              # the planner's recheck
    assert cov["all_covered"] is True and cov["fill_available"] is False


def test_a_second_build_of_the_same_request_says_nothing_to_build(client, writable_world):
    body = request_body(writable_world, direction="original", targets=(1.6,))
    keys = post(client, "/api/automation/coverage/plan", body).get_json()["step_keys"]
    assert post(client, "/api/automation/coverage/build", {**body, "confirmed_steps": keys}).get_json()["status"] == "COMPLETE"
    before = inventory(writable_world["con"])
    again = post(client, "/api/automation/coverage/build", {**body, "confirmed_steps": keys})        # a stale second click
    assert again.status_code == 200
    data = again.get_json()
    assert data["nothing_to_build"] is True and data["message"] == "Nothing to build. Coverage is already complete."
    assert inventory(writable_world["con"]) == before


def test_a_plan_that_changed_since_it_was_confirmed_is_refused_with_the_new_plan(client, writable_world):
    body = request_body(writable_world, targets=(1.7,))
    keys = post(client, "/api/automation/coverage/plan", body).get_json()["step_keys"]
    before = inventory(writable_world["con"])
    res = post(client, "/api/automation/coverage/build", {**body, "confirmed_steps": keys[:1]})
    assert res.status_code == 409
    data = res.get_json()
    assert data["code"] == "plan_changed" and data["unconfirmed"] == keys[1:] and data["plan"]["step_keys"] == keys
    assert inventory(writable_world["con"]) == before


def test_unbuildable_requests_are_reported_with_the_reason_not_built(client, writable_world, monkeypatch):
    monkeypatch.setattr(coverage_plan, "source_bars_state", lambda *a, **k: (
        "The canonical one-minute bars (bars_1m) are not available in this database. " + coverage_plan.BARS_NOT_REPAIRABLE, None))
    body = request_body(writable_world, targets=(1.8,))
    plan = post(client, "/api/automation/coverage/plan", body).get_json()
    assert plan["buildable"] is False and plan["steps"] == [] and plan["nothing_to_build"] is False
    assert plan["errors"][0]["label"] == "Reverse · 1.8R · Moderate" and "cannot be repaired" in plan["errors"][0]["reason"]
    res = post(client, "/api/automation/coverage/build", {**body, "confirmed_steps": []})
    assert res.status_code == 409 and res.get_json()["code"] == "replay_not_buildable"


# --- concurrency -----------------------------------------------------------------------------------------------------------------


def test_a_build_is_refused_while_automation_uses_the_store_and_automation_while_a_build_writes(client, writable_world):
    body = request_body(writable_world, targets=(1.9,))
    keys = post(client, "/api/automation/coverage/plan", body).get_json()["step_keys"]
    before = inventory(writable_world["con"])
    replay_store_guard.acquire_shared("automation")
    res = post(client, "/api/automation/coverage/build", {**body, "confirmed_steps": keys})
    assert res.status_code == 409 and res.get_json()["code"] == "replay_store_busy" and "Automation run" in res.get_json()["error"]
    replay_store_guard.release("automation")
    assert inventory(writable_world["con"]) == before

    replay_store_guard.acquire_exclusive("replay_coverage")                                          # a build is writing
    run = post(client, "/api/automation/run", {**request_body(writable_world, targets=(2.0,), direction="original"), "force": True})
    assert run.status_code == 409 and run.get_json()["code"] == "automation_busy"
    generate = post(client, "/api/replay/fixed-r/generate", {"target_r": 7.0})
    assert generate.status_code == 409 and generate.get_json()["reason"] == "replay_store_busy"
    managed = post(client, "/api/replay/managed-results/run", {"target_r": 7.0, "direction_mode": "original", "break_even_trigger_r": 1.0})
    assert managed.status_code == 409 and managed.get_json()["reason"] == "replay_store_busy"


def test_an_automation_run_takes_and_releases_the_replay_store(client, writable_world):
    body = request_body(writable_world, direction="original", targets=(2.0,))
    assert post(client, "/api/automation/preflight", body).get_json()["all_covered"] is True
    res = post(client, "/api/automation/run", body)
    assert res.status_code == 200 and res.get_json()["status"] == "COMPLETE"
    assert replay_store_guard.holders() == {"exclusive": [], "shared": []}              # released: a build can start again
    writable_world["con"].execute("DELETE FROM automation_results")
    writable_world["con"].execute("DELETE FROM automation_runs")


def test_a_different_running_build_is_reported_with_its_status(client, writable_world, monkeypatch):
    body = request_body(writable_world, targets=(2.1,))
    keys = post(client, "/api/automation/coverage/plan", body).get_json()["step_keys"]

    def busy(*args, **kwargs):
        raise CoverageBuildBusyError("Coverage build RC-other is already running; wait for it to finish (or cancel it) first.")

    monkeypatch.setattr(coverage_build_manager, "run_sync", busy)
    res = post(client, "/api/automation/coverage/build", {**body, "confirmed_steps": keys})
    assert res.status_code == 409 and res.get_json()["code"] == "coverage_build_busy" and "already running" in res.get_json()["error"]
    assert "job_state" in res.get_json()["active_build"]


def test_cancel_with_nothing_running_is_a_no_op(client):
    res = post(client, "/api/automation/coverage/build/cancel")
    assert res.status_code == 200 and res.get_json()["success"] is False
    assert client.get("/api/automation/coverage/build/status").get_json()["job_state"] == "idle"
