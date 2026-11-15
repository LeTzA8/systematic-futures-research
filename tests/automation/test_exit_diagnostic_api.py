"""Versioned diagnostic lifecycle and exports, with real synthetic worker execution."""
import threading
import pytest
import src.dashboard.app as dashboard
from src.baseline.runner import exit_diagnostic_manager as manager, baseline_manager
from tests.automation.test_exit_diagnostic import diagnostic_source
from tests.automation.test_baseline_api import wait, tiny_source


@pytest.fixture
def diagnostic_api(world, monkeypatch):
    req, _ = diagnostic_source(world)
    monkeypatch.setattr(dashboard, "_db_con", world["con"])
    base = f"/api/automation/runs/{req.run_id}/results/{req.result_id}/exit-diagnostic"
    yield dashboard.app.test_client(), base, req
    if manager.is_running(): manager.cancel_run()
    if manager._thread: manager._thread.join(10)
    assert not manager.is_running()
    with manager._lock:
        manager._state = {"status":"IDLE","message":"Ready","progress_pct":0}
        manager._result = None


def test_async_nine_cells_export_source_switch_and_restart(diagnostic_api):
    client, base, req = diagnostic_api
    info = client.get(base+"/options").get_json()
    assert set(info["exit_policies"]) == {"fixed_2r","fixed_3r","managed_3r"}
    assert info["reference_cell"] == "managed_3r / original"
    body = {"source_digest":info["source_digest"],"seed":123,"trials":10}
    assert client.post(base+"/run",json=body).status_code == 202
    assert wait(client,base)["status"] == "COMPLETE"
    result = client.get(base+"/result").get_json()
    assert result["request"]["diagnostic_version"] == "controlled-exits-v1"
    assert result["parity"]["period_summaries"] == {"discovery":"all shared aggregate metrics agree","confirmation":"all shared aggregate metrics agree"}
    exported = client.get(base+"/export")
    assert exported.get_json() == result and result["study_id"] in exported.headers["Content-Disposition"]
    assert client.get(base.replace("exit-diagnostic","baseline")+"/result").status_code == 404
    switched = base.replace(req.result_id,"other-result")
    assert client.get(switched+"/result").status_code == 404
    assert client.get(switched+"/status").get_json()["status"] == "IDLE"
    assert client.post(switched+"/cancel").status_code == 409
    assert client.get("/api/automation/exit-diagnostic/status").get_json()["workspace_href"].endswith("#exit-diagnostic-comparison")
    with manager._lock: manager._result=None
    assert client.get(base+"/result").status_code == 404


def test_duplicate_conflict_cancel_and_cleanup(diagnostic_api, monkeypatch):
    from src.baseline.engine import BaselineCancelled
    client,base,req=diagnostic_api
    entered,release=threading.Event(),threading.Event()
    def paused(*args,**kwargs):
        entered.set(); assert release.wait(10)
        if kwargs["cancel"](): raise BaselineCancelled()
        raise ValueError("synthetic worker failure")
    monkeypatch.setattr(manager,"_engine",paused)
    body={"source_digest":req.source_digest,"trials":10}
    assert client.post(base+"/run",json=body).status_code == 202
    try:
        assert entered.wait(5)
        assert client.post(base+"/run",json=body).status_code == 202
        assert client.post(base+"/run",json={**body,"seed":9}).status_code == 409
        assert client.post(base+"/cancel").get_json()["success"]
    finally: release.set()
    assert wait(client,base)["status"] == "CANCELLED"
    assert client.get(base+"/result").status_code == 404
    assert client.post(base+"/run",json=body).status_code == 202
    assert wait(client,base)["status"] == "FAILED"
    assert client.get(base+"/export").status_code == 404


@pytest.mark.parametrize("extra",[{"target_r":2},{"management":{}},{"trials":2001},{"seed":-1},{"source_digest":"f"*64}])
def test_only_seed_trials_and_exact_source_are_allowed(diagnostic_api,extra):
    client,base,req=diagnostic_api
    assert client.post(base+"/run",json={"source_digest":req.source_digest,"trials":10,**extra}).status_code == 400


def test_fixed_source_is_explicitly_incompatible(world,monkeypatch):
    run,result=tiny_source(world)
    monkeypatch.setattr(dashboard,"_db_con",world["con"])
    response=dashboard.app.test_client().get(f"/api/automation/runs/{run}/results/{result}/exit-diagnostic/options")
    assert response.status_code == 400 and "stored 3R" in response.get_json()["error"]
