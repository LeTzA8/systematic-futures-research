"""Sensitivity lifecycle, deduplication, cancellation, export and source switching, with real synthetic worker execution."""
import threading

import pytest

import src.dashboard.app as dashboard
from src.baseline.runner import baseline_manager, exit_diagnostic_manager
from src.sensitivity.runner import sensitivity_manager as manager
from tests.automation.test_baseline_api import wait
from tests.automation.test_sensitivity import CONFIRMATION, DISCOVERY
from tests.sensitivity.world import build_controlled_world, freeze_source


@pytest.fixture(scope="module")
def controlled_api_world():
    built = build_controlled_world(DISCOVERY + CONFIRMATION)
    yield built
    built["con"].close()


@pytest.fixture
def sensitivity_api(controlled_api_world, monkeypatch):
    req, _ = freeze_source(controlled_api_world, "original")
    monkeypatch.setattr(dashboard, "_db_con", controlled_api_world["con"])
    base = f"/api/automation/runs/{req.run_id}/results/{req.result_id}/sensitivity"
    yield dashboard.app.test_client(), base, req
    if manager.is_running():
        manager.cancel_run()
    if manager._thread:
        manager._thread.join(10)
    assert not manager.is_running()
    with manager._lock:
        manager._state = {"status": "IDLE", "message": "Ready", "progress_pct": 0}
        manager._result = None


def test_async_study_export_source_switch_and_restart(sensitivity_api):
    client, base, req = sensitivity_api
    info = client.get(base + "/options").get_json()
    assert set(info["exit_policies"]) == {"fixed_2r", "fixed_3r", "managed_3r"}
    assert [s["id"] for s in info["scenarios"]] == ["S0", "S1", "S2"]
    assert info["sensitivity_version"] == "simulator-sensitivity-v1" and "not confidence intervals" in info["qualification"]
    assert info["starts"] == {"discovery": 1, "confirmation": 1}
    # 2 starts x 3 policies x 3 scenarios = 18 evaluations per (2 + trials) unit
    assert info["fixed_evaluations"] == 36 and info["evaluations_per_trial"] == 18
    assert info["limits"]["max_account_evaluations"] == 40_000_000
    body = {"source_digest": info["source_digest"], "seed": 123, "trials": 10}
    assert client.post(base + "/run", json=body).status_code == 202
    assert wait(client, base)["status"] == "COMPLETE"
    result = client.get(base + "/result").get_json()
    assert result["request"]["sensitivity_version"] == "simulator-sensitivity-v1" and result["study_id"].startswith("SENS-")
    assert result["parity"]["period_summaries"] == {p: "S0 equals the stored Automation aggregate" for p in ("discovery", "confirmation")}
    exported = client.get(base + "/export")
    assert exported.get_json() == result and result["study_id"] in exported.headers["Content-Disposition"]
    for other in ("baseline", "exit-diagnostic"):                       # another study's result never answers for this one
        assert client.get(base.replace("sensitivity", other) + "/result").status_code == 404
    switched = base.replace(req.result_id, "other-result")
    assert client.get(switched + "/result").status_code == 404
    assert client.get(switched + "/status").get_json()["status"] == "IDLE"
    assert client.post(switched + "/cancel").status_code == 409
    assert client.get("/api/automation/sensitivity/status").get_json()["workspace_href"].endswith("#sensitivity-section")
    with manager._lock:
        manager._result = None                                           # a process restart: nothing survives
    assert client.get(base + "/result").status_code == 404


def test_duplicate_conflict_cancel_and_cleanup(sensitivity_api, monkeypatch):
    from src.baseline.engine import BaselineCancelled
    from src.replay.store_guard import replay_store_guard
    client, base, req = sensitivity_api
    entered, release = threading.Event(), threading.Event()

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        if kwargs["cancel"]():
            raise BaselineCancelled()
        raise ValueError("synthetic worker failure")

    monkeypatch.setattr(manager, "_engine", paused)
    body = {"source_digest": req.source_digest, "trials": 10}
    assert client.post(base + "/run", json=body).status_code == 202
    try:
        assert entered.wait(5)
        assert "simulator_sensitivity" in replay_store_guard.holders()["shared"]      # the read guard is held while it runs
        assert client.post(base + "/run", json=body).status_code == 202               # identical request: deduplicated
        assert client.post(base + "/run", json={**body, "seed": 9}).status_code == 409
        assert client.post(base + "/cancel").get_json()["success"]
    finally:
        release.set()
    assert wait(client, base)["status"] == "CANCELLED"
    assert client.get(base + "/result").status_code == 404
    assert "simulator_sensitivity" not in replay_store_guard.holders()["shared"]      # released before the terminal state
    assert client.post(base + "/run", json=body).status_code == 202
    assert wait(client, base)["status"] == "FAILED"
    assert client.get(base + "/export").status_code == 404
    assert "simulator_sensitivity" not in replay_store_guard.holders()["shared"]


@pytest.mark.parametrize("extra", [{"target_r": 2}, {"scenarios": ["S1"]}, {"trials": 2001}, {"seed": -1}, {"source_digest": "f" * 64}])
def test_only_seed_trials_and_exact_source_are_allowed(sensitivity_api, extra):
    client, base, req = sensitivity_api
    assert client.post(base + "/run", json={"source_digest": req.source_digest, "trials": 10, **extra}).status_code == 400


def test_a_source_that_is_not_the_stored_managed_3r_is_refused(controlled_api_world, monkeypatch):
    other, _ = freeze_source(controlled_api_world, "original", target=2.0, strategies={"break_even": {"be_arm_rs": [1.0]}})
    monkeypatch.setattr(dashboard, "_db_con", controlled_api_world["con"])
    response = dashboard.app.test_client().get(
        f"/api/automation/runs/{other.run_id}/results/{other.result_id}/sensitivity/options")
    assert response.status_code == 400 and "stored 3R" in response.get_json()["error"]


def test_get_endpoints_never_start_work_or_write(sensitivity_api):
    client, base, _ = sensitivity_api
    for suffix in ("/options", "/status", "/result", "/export"):
        client.get(base + suffix)
    assert not manager.is_running() and manager.get_result() is None
