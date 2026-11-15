"""Research -> Automation pipeline API: create, inspect, act, status.  Hermetic: fake engine ports on an in-memory database."""

from __future__ import annotations

import json

import duckdb
import pytest

pytest.importorskip("flask")

import src.dashboard.app as dashboard_app  # noqa: E402
from src.workflow import machine as m  # noqa: E402
from src.workflow.manager import pipeline_manager  # noqa: E402
from tests.workflow.fakes import AUTOMATION, COVERAGE, RESEARCH, RESEARCH_RUN, FakePorts  # noqa: E402

REQUEST = {"research": {}, "handoff": {"selection": "pareto"},
           "automation": {"exit_space": {"target_rs": [2.0], "strategies": {"fixed_target": {}}},
                          "account_space": {"dlls_usd": [None, 1000.0], "one_trade_per_session": [False, True], "min_trading_days": [0, 3]}}}


@pytest.fixture
def api(monkeypatch):
    con = duckdb.connect()
    ports = FakePorts()
    pipeline_manager.reset_for_tests()
    pipeline_manager.configure(ports, None, fixed=True)
    monkeypatch.setattr(dashboard_app, "get_db", lambda: con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        yield client, ports, con
    pipeline_manager.reset_for_tests()
    con.close()


def post(client, url, body=None):
    return client.post(url, data=json.dumps(body if body is not None else {}), content_type="application/json")


def stage(view, key):
    return next(s for s in view["stages"] if s["key"] == key)


def test_creating_a_pipeline_starts_research_and_returns_the_stage_timeline(api):
    client, ports, _ = api
    response = post(client, "/api/automation/pipelines", REQUEST)
    assert response.status_code == 201
    view = response.get_json()
    assert view["status"] == m.RESEARCH_RUNNING and view["pipeline_id"].startswith("PIPE-") and view["already_existed"] is False
    assert [s["key"] for s in view["stages"]] == ["research", "candidates", "coverage", "automation", "final"]
    assert [s["status"] for s in view["stages"]] == ["running", "pending", "pending", "pending", "pending"]
    assert stage(view, "research")["run_id"] == RESEARCH_RUN and stage(view, "research")["progress_pct"] == 12.5
    assert view["actions"] == [m.EV_CANCEL] and view["selection"] == "pareto" and view["auto_build_coverage"] is False
    assert ports.count("start_research") == 1


def test_an_identical_pipeline_is_returned_not_duplicated_and_a_second_one_is_refused_while_one_runs(api):
    client, ports, _ = api
    first = post(client, "/api/automation/pipelines", REQUEST).get_json()
    again = post(client, "/api/automation/pipelines", REQUEST)
    assert again.status_code == 200 and again.get_json()["already_existed"] is True and again.get_json()["pipeline_id"] == first["pipeline_id"]
    other = post(client, "/api/automation/pipelines", {**REQUEST, "handoff": {"selection": "all_retained"}})
    assert other.status_code == 409 and other.get_json()["code"] == "pipeline_active"
    assert ports.count("start_research") == 1
    assert len(client.get("/api/automation/pipelines").get_json()["pipelines"]) == 1


def test_invalid_requests_are_refused_with_the_engines_own_rules_and_nothing_starts(api):
    client, ports, con = api
    for bad, message in (({"research": {"target_r": -1}}, "Research:"), ({"handoff": {"selection": "everything"}}, "handoff.selection"),
                         ({"coverage": {"auto_build": "yes"}}, "true or false"), ({"candidates": []}, "Unknown field"),
                         ({"automation": {"exit_space": {"target_rs": [2.0], "strategies": {}}}}, "Automation:")):
        response = post(client, "/api/automation/pipelines", bad)
        assert response.status_code == 400 and response.get_json()["code"] == "invalid_configuration" and message in response.get_json()["error"], bad
    assert ports.calls == []
    assert con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'research_automation_pipelines'").fetchone()[0] == 0


def test_a_busy_research_engine_is_a_409_and_leaves_no_pipeline(api):
    client, ports, _ = api
    ports.busy[RESEARCH] = "A Research V2 run is already active"
    response = post(client, "/api/automation/pipelines", REQUEST)
    assert response.status_code == 409 and response.get_json()["code"] == "engine_busy"
    assert client.get("/api/automation/pipelines").get_json()["pipelines"] == []


def test_the_detail_the_list_and_the_job_status_describe_the_same_pipeline(api):
    client, ports, _ = api
    pid = post(client, "/api/automation/pipelines", REQUEST).get_json()["pipeline_id"]
    detail = client.get(f"/api/automation/pipelines/{pid}").get_json()
    assert detail["pipeline_id"] == pid and detail["history"][0]["event"] == m.EV_START and detail["links"]["research_run"].endswith(RESEARCH_RUN)
    [row] = client.get("/api/automation/pipelines").get_json()["pipelines"]
    assert row["pipeline_id"] == pid and row["research_status"] == "running" and row["automation_status"] == "pending"
    status = client.get("/api/automation/pipelines/status").get_json()
    assert status["job_state"] == "running" and status["stage_label"] == "Research" and status["progress_pct"] == 12.5
    assert status["workspace_href"] == f"/automation/pipelines/{pid}" and status["pipeline_id"] == pid
    assert client.get("/api/automation/pipelines/PIPE-nope").status_code == 404


def test_a_pipeline_that_needs_replay_waits_shows_the_plan_and_resumes_after_the_users_confirmed_build(api):
    client, ports, _ = api
    pid = post(client, "/api/automation/pipelines", REQUEST).get_json()["pipeline_id"]
    ports.finish(RESEARCH)
    pipeline_manager.tick(api[2])
    view = client.get(f"/api/automation/pipelines/{pid}").get_json()
    assert view["status"] == m.COVERAGE_REQUIRED and stage(view, "coverage")["status"] == "waiting"
    assert stage(view, "candidates")["summary"]["unique_candidate_count"] == 15 and stage(view, "candidates")["summary"]["raw_source_count"] == 17
    assert "17 Pareto candidates frozen · 15 unique" == stage(view, "candidates")["text"]
    assert stage(view, "coverage")["step_keys"] == ["layer-orig-1.25R", "layer-rev-1.25R"] and set(view["actions"]) == {m.EV_BUILD_COVERAGE, m.EV_CANCEL}
    assert client.get("/api/automation/pipelines/status").get_json()["job_state"] == "running"        # waiting for you is still a live pipeline

    assert post(client, f"/api/automation/pipelines/{pid}/coverage/build", {}).get_json()["code"] == "plan_not_confirmed"
    assert ports.count("start_coverage_build") == 0
    built = post(client, f"/api/automation/pipelines/{pid}/coverage/build", {"confirmed_steps": stage(view, "coverage")["step_keys"]})
    assert built.status_code == 200 and built.get_json()["status"] == m.COVERAGE_BUILDING
    ports.finish(COVERAGE)
    pipeline_manager.tick(api[2])
    assert client.get(f"/api/automation/pipelines/{pid}").get_json()["status"] == m.AUTOMATION_RUNNING
    ports.finish(AUTOMATION)
    pipeline_manager.tick(api[2])
    done = client.get(f"/api/automation/pipelines/{pid}").get_json()
    assert done["status"] == m.COMPLETED and done["stages"][-1]["status"] == "complete"
    assert done["links"]["automation_run"] == "/automation/runs/AUT-FAKE00000001" and stage(done, "final")["href"] == done["links"]["automation_run"]
    assert client.get("/api/automation/pipelines/status").get_json()["job_state"] == "complete"


def test_actions_follow_the_state_machine_and_report_conflicts(api):
    client, ports, con = api
    pid = post(client, "/api/automation/pipelines", REQUEST).get_json()["pipeline_id"]
    assert post(client, f"/api/automation/pipelines/{pid}/restart").status_code == 409                # not cancelled
    assert post(client, f"/api/automation/pipelines/{pid}/retry", {"stage": "automation"}).get_json()["code"] == "invalid_state"
    assert post(client, f"/api/automation/pipelines/{pid}/retry", {"stage": "coverage"}).status_code == 400
    assert post(client, f"/api/automation/pipelines/{pid}/coverage/build", {"confirmed_steps": []}).get_json()["code"] == "invalid_state"
    assert post(client, "/api/automation/pipelines/PIPE-nope/cancel").status_code == 404
    cancelled = post(client, f"/api/automation/pipelines/{pid}/cancel")
    assert cancelled.status_code == 200 and cancelled.get_json()["status"] == m.CANCELLED and ports.count("cancel_job") == 1
    assert cancelled.get_json()["actions"] == [m.EV_RESTART]
    assert post(client, f"/api/automation/pipelines/{pid}/cancel").get_json()["code"] == "invalid_state"
    restarted = post(client, f"/api/automation/pipelines/{pid}/restart").get_json()
    assert restarted["status"] == m.RESEARCH_RUNNING and ports.count("start_research") == 2


def test_a_failed_stage_offers_its_retry_and_the_retry_is_one_post(api):
    client, ports, con = api
    pid = post(client, "/api/automation/pipelines", REQUEST).get_json()["pipeline_id"]
    ports.finish(RESEARCH, "FAILED", error="Replay coverage is missing for Research")
    pipeline_manager.tick(con)
    view = client.get(f"/api/automation/pipelines/{pid}").get_json()
    assert view["status"] == m.RESEARCH_FAILED and view["error"]["message"] == "Replay coverage is missing for Research"
    assert set(view["actions"]) == {m.EV_RETRY_RESEARCH, m.EV_CANCEL} and stage(view, "research")["status"] == "failed"
    assert client.get("/api/automation/pipelines/status").get_json()["job_state"] == "failed"
    retried = post(client, f"/api/automation/pipelines/{pid}/retry", {"stage": "research"}).get_json()
    assert retried["status"] == m.RESEARCH_RUNNING and retried["error"] is None


def test_the_plan_sizes_the_deployment_per_candidate_without_writing_or_starting_anything(api, monkeypatch):
    client, ports, con = api

    class Plan:
        coverage = None

        def to_dict(self):
            return {"setup_risk_direction_pairs": 4000}

    import src.research.research_v2_engine as engine

    monkeypatch.setattr(engine, "plan_research_v2", lambda con, config: Plan())
    plan = post(client, "/api/automation/pipelines/plan", REQUEST).get_json()
    assert plan["deployment"]["exit_configurations_per_candidate"] == 1 and plan["deployment"]["account_configurations"] == 8
    assert plan["deployment"]["configurations_per_candidate"] == 8
    assert plan["candidates"]["at_most"] == 1000 and plan["total_configurations_at_most"] == 8000       # max_survivors bound
    assert plan["existing"] is False and plan["pipeline_id"].startswith("PIPE-") and plan["auto_build_coverage"] is False
    assert ports.calls == []
    assert con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'research_automation_pipelines'").fetchone()[0] == 0
    assert post(client, "/api/automation/pipelines/plan", {"research": {"max_depth": 99}}).status_code == 400


def test_reading_pipelines_creates_no_table(api):
    client, _, con = api
    for path in ("/api/automation/pipelines", "/api/automation/pipelines/status", "/api/automation/pipelines/PIPE-none",
                 "/automation/pipelines", "/automation/pipelines/new", "/automation/pipelines/PIPE-none"):
        assert client.get(path).status_code in (200, 404), path
    assert con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'research_automation_pipelines'").fetchone()[0] == 0
