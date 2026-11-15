"""Real asynchronous study endpoints on synthetic in-memory DuckDB only."""
import time
from dataclasses import replace
import pytest
import src.dashboard.app as dashboard
from src.baseline.runner import baseline_manager
from src.baseline.config import digest
from src.baseline.engine import source_contract, resolve_source
from src.automation import store
from src.automation.config import parse_automation_config
from src.automation.engine import run_automation
from tests.automation.conftest import payload, candidate


def tiny_source(world):
    data=payload([candidate(world["es"], "reverse")],dlls_usd=[None],one_trade_per_session=[True],min_trading_days=[0])
    data["periods"]={"discovery_start":"2016-01-06","discovery_end":"2016-02-04",
                     "confirmation_start":"2016-03-07","confirmation_end":"2016-04-05"}
    config=parse_automation_config(data)
    result=run_automation(world["con"], config)
    store.save_run(world["con"],result,runtime_seconds=0)
    return result.run_id, result.rows[0]["result_id"]


@pytest.fixture
def api(world,monkeypatch):
    monkeypatch.setattr(dashboard,"_db_con",world["con"])
    ids=tiny_source(world)
    yield dashboard.app.test_client(), f"/api/automation/runs/{ids[0]}/results/{ids[1]}/baseline",ids
    if baseline_manager.is_running(): baseline_manager.cancel_run()
    if baseline_manager._thread: baseline_manager._thread.join(10)
    assert not baseline_manager.is_running()
    with baseline_manager._lock:
        baseline_manager._state={"status":"IDLE","message":"Ready","progress_pct":0}
        baseline_manager._result=None


def wait(client,base):
    deadline=time.monotonic()+20
    while time.monotonic()<deadline:
        data=client.get(base+"/status").get_json()
        if data["status"] in ("COMPLETE","FAILED","CANCELLED"): return data
        time.sleep(.01)
    pytest.fail("Synthetic baseline worker timed out")


def test_async_source_frozen_request_export_seed_and_process_lifecycle(api):
    client,base,ids=api
    info=client.get(base+"/options").get_json()
    assert info["reference_cell"] == "C" and info["defaults"]["trials"] == 1000
    assert client.get(base+"/result").status_code == 404
    body={"source_digest":info["source_digest"],"trials":10,"seed":123}
    assert client.post(base+"/run",json=body).status_code == 202
    assert wait(client,base)["status"] == "COMPLETE"
    result=client.get(base+"/result").get_json()
    assert result["request"]["seed"] == 123
    assert result["periods"]["discovery"]["evaluations_per_trial"] == 1
    assert result["periods"]["confirmation"]["evaluations_per_trial"] == 1
    assert result["parity"]["stored_trade_book"] == "exact agreement"
    export=client.get(base+"/export")
    assert export.get_json() == result and "attachment" in export.headers["Content-Disposition"]
    missing=base.replace(ids[1],"missing")
    assert client.get(missing+"/result").status_code == 404
    assert client.get(missing+"/options").status_code == 400
    assert client.post(missing+"/cancel").status_code == 409
    assert client.get(missing+"/status").get_json()["status"] == "IDLE"
    assert client.post(base+"/run",json={**body,"seed":124}).status_code == 202
    assert wait(client,base)["status"] == "COMPLETE"
    assert client.get(base+"/result").get_json()["study_id"] != result["study_id"]
    with baseline_manager._lock: baseline_manager._result=None
    assert client.get(base+"/result").status_code == 404


@pytest.mark.parametrize("extra", [{"risk_policy":{}},{"trials":2001},{"seed":-1},{"source_digest":"f"*64}])
def test_rejects_mutable_semantics_and_invalid_configuration(api,extra):
    client,base,_=api
    info=client.get(base+"/options").get_json()
    assert client.post(base+"/run",json={"source_digest":info["source_digest"],"trials":10,**extra}).status_code == 400


def test_1000_trials_on_tiny_synthetic_windows(api):
    from src.baseline.engine import run_baseline
    from src.baseline.config import BaselineRequest
    client,base,(run_id,result_id)=api
    info=client.get(base+"/options").get_json()
    con=dashboard._db_con.cursor()
    try:
        result=run_baseline(con,BaselineRequest(run_id,result_id,info["source_digest"],trials=1000))
    finally: con.close()
    assert result["cache"]["books"] == 2
    for period in result["periods"].values():
        assert period["evaluations_per_trial"] == 1
        assert len(period["exits"]["selected"]["random_trials"]) == 1000
    print(f"Synthetic benchmark: 1000 trials, {result['opportunity_count']} events, two starts, {result['runtime_seconds']:.3f}s")


def test_stored_source_cannot_change_under_the_same_result_identity(api,monkeypatch):
    client,base,ids=api
    original=store.get_result
    def changed(con,run_id,result_id):
        row=original(con,run_id,result_id)
        return {**row,"target_r":3.0} if row else None
    monkeypatch.setattr(store,'get_result',changed)
    response=client.get(base+'/options')
    assert response.status_code == 400 and 'immutable Automation result identity' in response.get_json()['error']
