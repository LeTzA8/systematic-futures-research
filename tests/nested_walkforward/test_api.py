"""Walk-forward API: read-only options and plan, explicit run, deduplication, 409, cancellation, export and strict payloads."""
from __future__ import annotations

import threading
import time

import pytest

import src.dashboard.app as dashboard
from src.nested_walkforward.engine import WalkForwardRequest
from src.nested_walkforward.manifest import reference_manifest
from src.nested_walkforward.runner import walkforward_validation_manager as manager
from tests.nested_walkforward.test_walkforward import base_kind
from tests.nested_walkforward.world import build_world

BASE = "/api/research/nested-walkforward"


@pytest.fixture(scope="module")
def api_world():
    con, events = build_world(base_kind)
    yield con
    con.close()


@pytest.fixture
def client(api_world, monkeypatch):
    monkeypatch.setattr(dashboard, "_db_con", api_world)
    yield dashboard.app.test_client()
    if manager.is_running():
        manager.cancel_run()
    if manager._thread:
        manager._thread.join(15)
    assert not manager.is_running()
    with manager._lock:
        manager._state = {"status": "IDLE", "message": "Ready", "progress_pct": 0}
        manager._result = None


def wait(client, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get(BASE + "/status").get_json()
        if state["status"] in ("COMPLETE", "FAILED", "CANCELLED"):
            return state
        time.sleep(0.05)
    raise AssertionError("study did not finish")


def tables(con):
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def test_options_are_read_only_and_describe_the_frozen_design(client, api_world):
    before = tables(api_world)
    info = client.get(BASE + "/options").get_json()
    assert info["available"] and info["default_manifest"]["name"] == "wf-reference-v1"
    assert len(info["default_manifest"]["candidates"]) == 6 and len(info["default_manifest"]["risk_policies"]) == 2
    assert info["eligible_test_years"] == [2016, 2017]             # complete data, an inner year and three years of training
    assert set(info["exit_policies"]) == {"fixed_2r", "fixed_3r", "managed_3r"}
    assert info["limits"]["max_folds"] == 12 and info["limits"]["max_shortlist"] == 2
    assert "weekday.tue" in {p["id"] for p in info["registry"]}
    assert info["ranking_order"][0].startswith("passed")
    assert any("Retrospective" in text for text in info["limitations"])
    assert tables(api_world) == before


def test_plan_previews_size_and_coverage_without_replaying_or_writing(client, api_world):
    before = tables(api_world)
    plan = client.post(BASE + "/plan", json={"test_years": [2016]}).get_json()
    assert plan["size"]["folds"] == 1 and plan["size"]["candidate_arms"] == 24 and plan["coverage_complete"]
    assert plan["folds"][0]["training"]["start"] == "2011-12-30" or plan["folds"][0]["training"]["start"].startswith("2011-12")
    assert plan["manifest_id"].startswith("MAN-")
    assert tables(api_world) == before and manager.get_result() is None and not manager.is_running()


@pytest.mark.parametrize("payload", [
    {}, {"test_years": []}, {"test_years": "2016"}, {"test_years": [2016, 2016]}, {"test_years": list(range(2000, 2013))},
    {"test_years": [2016], "optimise": True}, {"test_years": [2010]}, {"test_years": [2026]}, {"test_years": [True]},
    {"test_years": [2016], "manifest": {"name": "x"}}, {"test_years": [2016], "manifest": {**reference_manifest().to_dict(), "extra": 1}},
])
def test_invalid_requests_are_refused_for_plan_and_run(client, payload):
    assert client.post(BASE + "/plan", json=payload).status_code == 400
    assert client.post(BASE + "/run", json=payload).status_code == 400
    assert not manager.is_running()


def test_a_manifest_over_the_bounds_is_refused(client):
    spec = reference_manifest().to_dict()
    spec["candidates"] = spec["candidates"] + [{**spec["candidates"][1], "key": "seventh", "predicate_ids": ["weekday.wed"]}]
    response = client.post(BASE + "/plan", json={"test_years": [2016], "manifest": spec})
    assert response.status_code == 400 and "1 to 6 candidates" in response.get_json()["error"]
    assert client.post(BASE + "/plan", data="not json", content_type="application/json").status_code == 400


def test_async_run_export_restart_and_replacement(client):
    assert client.post(BASE + "/run", json={"test_years": [2016]}).status_code == 202
    assert wait(client)["status"] == "COMPLETE"
    result = client.get(BASE + "/result").get_json()
    assert result["study_id"].startswith("WFN-") and [f["test_year"] for f in result["folds"]] == [2016]
    assert result["folds"][0]["state"] in ("COMPLETE", "NO_SELECTION") and result["aggregate"]["folds"] == 1
    exported = client.get(BASE + "/export")
    assert exported.get_json() == result and result["study_id"] in exported.headers["Content-Disposition"]
    assert client.get(BASE + "/status").get_json()["workspace_href"] == "/research/walkforward-validation"
    with manager._lock:
        manager._result = None                                   # a process restart: nothing survives, and nothing is invented
    assert client.get(BASE + "/result").status_code == 404 and client.get(BASE + "/export").status_code == 404


def test_duplicate_conflict_cancel_cleanup_and_failure(client, monkeypatch):
    from src.nested_walkforward.engine import WalkForwardCancelled
    from src.replay.store_guard import replay_store_guard
    entered, release = threading.Event(), threading.Event()

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(15)
        if kwargs["cancel"]():
            raise WalkForwardCancelled()
        raise ValueError("synthetic worker failure")

    monkeypatch.setattr(manager, "_engine", paused)
    body = {"test_years": [2016]}
    assert client.post(BASE + "/run", json=body).status_code == 202
    try:
        assert entered.wait(5)
        assert "nested_walkforward" in replay_store_guard.holders()["shared"]
        assert client.post(BASE + "/run", json=body).status_code == 202                   # identical request: deduplicated
        assert client.post(BASE + "/run", json={"test_years": [2017]}).status_code == 409  # a different study while one is active
        assert client.post(BASE + "/cancel").get_json()["success"]
    finally:
        release.set()
    assert wait(client)["status"] == "CANCELLED" and client.get(BASE + "/result").status_code == 404
    assert "nested_walkforward" not in replay_store_guard.holders()["shared"]
    release.clear()
    entered.clear()
    assert client.post(BASE + "/run", json=body).status_code == 202
    assert entered.wait(5)
    release.set()
    assert wait(client)["status"] == "FAILED" and client.get(BASE + "/result").status_code == 404
    assert "nested_walkforward" not in replay_store_guard.holders()["shared"]


def test_unavailable_data_is_reported_not_hidden(monkeypatch):
    monkeypatch.setattr(dashboard, "_db_con", None)
    import src.research_db as research_db
    from pathlib import Path
    monkeypatch.setattr(research_db, "DEFAULT_DB_PATH", Path("/nonexistent/research.duckdb"))
    info = dashboard.app.test_client().get(BASE + "/options").get_json()
    assert info["available"] is False and "Canonical data unavailable" in info["warning"] and info["eligible_test_years"] == []
    assert info["default_manifest"]["name"] == "wf-reference-v1"


# --- walkforward_version: v1 by default, v1.1 only by explicit opt-in ---------------------------------------------------------------------------------

V1, V11 = "nested-walkforward-v1", "nested-walkforward-v1.1"


def test_options_list_both_versions_and_default_to_v1(client):
    info = client.get(BASE + "/options").get_json()
    assert info["walkforward_version"] == V1 and info["supported_walkforward_versions"] == [V1, V11]


def test_plan_defaults_to_v1_names_v1_1_on_request_and_is_otherwise_identical(client):
    default = client.post(BASE + "/plan", json={"test_years": [2016]}).get_json()
    explicit_v1 = client.post(BASE + "/plan", json={"test_years": [2016], "walkforward_version": V1}).get_json()
    v11 = client.post(BASE + "/plan", json={"test_years": [2016], "walkforward_version": V11}).get_json()
    assert default["walkforward_version"] == V1 and explicit_v1 == default and v11["walkforward_version"] == V11
    assert {k: v for k, v in v11.items() if k != "walkforward_version"} == {k: v for k, v in default.items() if k != "walkforward_version"}


@pytest.mark.parametrize("version", ["nested-walkforward-v2", "", None, 1, ["nested-walkforward-v1.1"]])
def test_an_unknown_or_malformed_version_is_a_400_for_plan_and_run(client, version):
    body = {"test_years": [2016], "walkforward_version": version}
    assert client.post(BASE + "/plan", json=body).status_code == 400
    assert client.post(BASE + "/run", json=body).status_code == 400
    assert not manager.is_running()


def test_a_v1_1_study_runs_through_the_api_with_its_own_identity_and_the_same_science(client):
    ids = {}
    for version in (V1, V11):
        assert client.post(BASE + "/run", json={"test_years": [2016], "walkforward_version": version}).status_code == 202
        assert wait(client)["status"] == "COMPLETE"
        result = client.get(BASE + "/result").get_json()
        ids[version] = result
        assert result["identity"]["versions"]["walkforward"] == version and result["request"]["walkforward_version"] == version
        assert result["study_id"] in client.get(BASE + "/export").headers["Content-Disposition"]
    one, eleven = ids[V1], ids[V11]
    assert one["study_id"] != eleven["study_id"] and one["request_id"] != eleven["request_id"]
    assert one["folds"] == eleven["folds"] and one["aggregate"] == eleven["aggregate"] and one["manifest"] == eleven["manifest"]
    assert eleven["identity"]["folds"][0]["reference_fingerprint"] == eleven["folds"][0]["outer"]["reference_fingerprint"]
    assert "reference_fingerprint" not in one["identity"]["folds"][0]


def test_a_v1_request_and_a_v1_1_request_never_deduplicate_into_each_other(client, monkeypatch):
    from src.nested_walkforward.engine import WalkForwardCancelled
    entered, release = threading.Event(), threading.Event()

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(15)
        if kwargs["cancel"]():
            raise WalkForwardCancelled()
        raise ValueError("synthetic worker failure")

    monkeypatch.setattr(manager, "_engine", paused)
    v1, v11 = {"test_years": [2016]}, {"test_years": [2016], "walkforward_version": V11}
    assert client.post(BASE + "/run", json=v1).status_code == 202
    try:
        assert entered.wait(5)
        assert client.post(BASE + "/run", json=v1).status_code == 202                       # the identical v1 request: deduplicated
        busy = client.post(BASE + "/run", json=v11)
        assert busy.status_code == 409 and "Another" in busy.get_json()["error"]            # the same manifest and years under v1.1 is a different request
        assert client.get(BASE + "/status").get_json()["request_id"] != WalkForwardRequest.parse(v11).request_id
        assert client.post(BASE + "/cancel").get_json()["success"]
    finally:
        release.set()
    assert wait(client)["status"] == "CANCELLED"


def test_a_cancelled_or_failed_v1_1_study_publishes_no_identity(client, monkeypatch):
    from src.nested_walkforward import engine
    real = engine.run_walkforward
    body = {"test_years": [2016], "walkforward_version": V11}
    monkeypatch.setattr(manager, "_engine", lambda con, config, progress=None, cancel=None: real(con, config, progress=progress, cancel=lambda: True))
    assert client.post(BASE + "/run", json=body).status_code == 202
    state = wait(client)
    assert state["status"] == "CANCELLED" and "study_id" not in state and manager.get_result() is None
    assert client.get(BASE + "/result").status_code == 404 and client.get(BASE + "/export").status_code == 404

    def failing(*args, **kwargs):
        raise ValueError("synthetic identity failure")

    monkeypatch.setattr(engine, "study_identity", failing)                                    # fails AFTER every fold was computed, at the moment the identity is minted
    monkeypatch.setattr(manager, "_engine", real)
    assert client.post(BASE + "/run", json=body).status_code == 202
    state = wait(client)
    assert state["status"] == "FAILED" and "study_id" not in state and manager.get_result() is None
    assert client.get(BASE + "/result").status_code == 404 and client.get(BASE + "/export").status_code == 404
