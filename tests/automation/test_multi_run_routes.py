"""Automation over a Candidate Pool taken from several Research runs: planner, run, provenance, filters, grouping, coverage.

Everything runs against the synthetic in-memory world (the Research runs are seeded beside ``RV2-TESTRUN``); nothing reads
``data/research.duckdb``.  ``POST /api/automation/run`` is synchronous in TESTING mode.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("flask")

import src.dashboard.app as dashboard_app  # noqa: E402
from src.automation import store  # noqa: E402
from src.automation.candidate_pool import pool_from_config  # noqa: E402
from src.automation.coverage_plan import plan_coverage_build  # noqa: E402
from src.automation.request import build_automation_config, config_to_payload  # noqa: E402
from src.automation.config import parse_automation_config  # noqa: E402
from tests.automation.conftest import payload  # noqa: E402


@pytest.fixture
def client(pools, monkeypatch):
    monkeypatch.setattr(dashboard_app, "get_db", lambda: pools["con"])
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as test_client:
        yield test_client


def post(client, url, body=None):
    return client.post(url, data=json.dumps(body if body is not None else {}), content_type="application/json")


def pool_spec(pools, selection="pareto", runs=("a", "b", "c"), **extra):
    return {"mode": "research_runs", "research_run_ids": [pools[r] for r in runs], "selection": selection, **extra}


def request_body(pools, **overrides):
    request = {**payload([], strategies={"fixed_target": {}}), "candidate_source": pool_spec(pools)}
    request.pop("candidates")
    request.update(overrides)
    return request


# --- the planner summary --------------------------------------------------------------------------------------------------------------


def test_the_planner_shows_every_count_before_anything_runs(client, pools):
    plan = post(client, "/api/automation/estimate", request_body(pools)).get_json()
    pool = plan["pool"]
    assert (pool["run_count"], pool["raw_source_count"], pool["duplicate_count"], pool["unique_candidate_count"]) == (3, 6, 2, 4)
    assert {r["run_id"]: r["pareto_refs"] for r in pool["per_run"]} == {pools["a"]: 2, pools["b"]: 2, pools["c"]: 2}
    deployment = pool["deployment"]
    assert deployment["configurations_per_candidate"] == deployment["exit_configurations_per_candidate"] * deployment["account_configurations"]
    assert deployment["total_configurations"] == 4 * deployment["configurations_per_candidate"] == plan["total_configurations"]
    assert pool["is_global_pareto"] is False and "Union of Pareto candidates" in pool["title"]
    assert plan["source"]["mode"] == "research_runs" and plan["source"]["pool_id"] == pool["pool_id"]
    assert plan["candidates_total"] == 4 and plan["candidates_truncated"] is False


def test_the_candidate_resolver_returns_the_same_pool_summary(client, pools):
    data = post(client, "/api/automation/candidates/resolve", {"candidate_source": pool_spec(pools)}).get_json()
    assert data["count"] == 4 and data["pool"]["raw_source_count"] == 6 and data["pool"]["duplicate_count"] == 2
    sources = {c["candidate_key"]: c["provenance"] for c in data["candidates"]}
    assert sorted(len(v) for v in sources.values()) == [1, 1, 2, 2]


def test_context_differences_are_returned_with_the_pool_and_do_not_block_it(client, pools):
    data = post(client, "/api/automation/candidates/resolve", {"candidate_source": pool_spec(pools, runs=("b", "c"))}).get_json()
    differences = {d["key"] for group in data["pool"]["context_differences"] for d in group["dimensions"]}
    assert {"minimum_trading_days", "target_r"} <= differences and data["count"] > 0
    assert data["pool"]["context_note"]


def test_the_research_run_list_identifies_each_run(client, pools):
    runs = {r["run_id"]: r for r in client.get("/api/automation/research-runs").get_json()["runs"]}
    c = runs[pools["c"]]
    assert c["retained_count"] == 3 and c["pareto_count"] == 2 and c["created_at"]
    assert c["discovery_period"].endswith("2017-12-31") and c["confirmation_period"].startswith("2018-01-01")
    assert "$50,000 balance" in c["rulebook_text"] and c["context"]["minimum_trading_days"] == 3 and c["target_r"] == 3.0
    assert "description" in c and runs[pools["a"]]["rulebook_text"] == "Not recorded"


def test_candidates_of_a_run_can_be_listed_filtered_and_paged_on_the_server(client, pools):
    url = f"/api/automation/research-runs/{pools['c']}/candidates"
    assert client.get(url + "?view=pareto").get_json()["total"] == 2
    assert client.get(url + "?direction=reverse").get_json()["total"] == 1
    page = client.get(url + "?limit=1&offset=1").get_json()
    assert page["total"] == 3 and len(page["rows"]) == 1
    assert client.get(url + "?q=nq").get_json()["total"] == 1
    assert client.get(url + "?direction=sideways").status_code == 400


# --- periods ------------------------------------------------------------------------------------------------------------------------------


def test_runs_that_agree_on_periods_use_them_by_default_and_the_policy_is_frozen(client, pools):
    plan = post(client, "/api/automation/estimate", {k: v for k, v in request_body(pools).items() if k != "periods"}).get_json()
    assert plan["source"]["period_policy"] == "common" and plan["discovery"]["end"] == "2017-12-31"
    assert plan["confirmation"]["start"] == "2018-01-01"


def test_runs_that_disagree_need_explicit_periods_and_nothing_is_chosen_for_the_user(client, pools):
    con = pools["con"]
    con.execute("DELETE FROM research_v2_runs WHERE run_id = 'RV2-POOL-OTHER'")
    from tests.automation.conftest import seed_research_run

    seed_research_run(con, "RV2-POOL-OTHER", [{"result_id": "RO-1", "setup_id": pools["es"], "label": "ES setups", "direction": "original",
                                              "risk": {"type": "fixed", "parameters": {"risk_usd": 300.0}, "label": "Fixed $300"}, "pareto": True,
                                              "d_pass": 40.0}],
                      period={"discovery": {"start": None, "end": "2016-12-31"}, "confirmation": {"start": "2017-01-01", "end": None}})
    try:
        runs = {"mode": "research_runs", "research_run_ids": [pools["a"], "RV2-POOL-OTHER"], "selection": "pareto"}
        base = {k: v for k, v in request_body(pools).items() if k not in ("periods", "candidate_source")}
        missing = post(client, "/api/automation/estimate", {**base, "candidate_source": runs})
        assert missing.status_code == 400 and missing.get_json()["code"] == "period_selection_required"
        assert "different periods" in missing.get_json()["error"]
        common = post(client, "/api/automation/estimate", {**base, "candidate_source": runs, "period_policy": "common"})
        assert common.status_code == 400 and common.get_json()["code"] == "period_selection_required"
        explicit = post(client, "/api/automation/estimate", {**base, "candidate_source": runs, "period_policy": "explicit",
                                                              "periods": {"discovery_end": "2017-12-31", "confirmation_start": "2018-01-01"}})
        assert explicit.status_code == 200 and explicit.get_json()["source"]["period_policy"] == "explicit"
        assert explicit.get_json()["discovery"]["end"] == "2017-12-31"
        summary = post(client, "/api/automation/candidates/resolve", {"candidate_source": runs}).get_json()["pool"]["periods"]
        assert summary["match"] is False and summary["requires_explicit"] is True and len(summary["distinct"]) == 2
    finally:
        con.execute("DELETE FROM research_v2_results WHERE run_id = 'RV2-POOL-OTHER'")
        con.execute("DELETE FROM research_v2_runs WHERE run_id = 'RV2-POOL-OTHER'")


# --- running, provenance, filters, grouping -----------------------------------------------------------------------------------------------


@pytest.fixture
def ran(client, pools):
    body = request_body(pools, account_space={"dlls_usd": [None], "one_trade_per_session": [False], "min_trading_days": [0]})
    response = post(client, "/api/automation/run", body)
    assert response.status_code == 200, response.get_json()
    data = response.get_json()
    assert data["status"] == "COMPLETE" and data["configurations"] == 4
    return {**pools, "automation_run": data["run_id"], "body": body}


def test_the_run_freezes_the_pool_its_runs_its_results_and_the_duplicate_provenance(client, ran):
    run = client.get(f"/api/automation/runs/{ran['automation_run']}?facets=1").get_json()
    source = run["run"]["config"]["source"]
    assert source["mode"] == "research_runs" and source["selection"] == "pareto"
    assert source["research_run_ids"] == sorted([ran["a"], ran["b"], ran["c"]])
    assert len(source["requested_sources"]) == 6 and len(source["requested_result_ids"]) == 6
    assert all(s["pareto_discovery"] is True and s["selection"] == "pareto" for s in source["requested_sources"])
    assert len(source["duplicates"]) == 2 and all(d["research_run_ids"] for d in source["duplicates"])
    assert set(source["run_contexts"]) == {ran["a"], ran["b"], ran["c"]}
    assert run["pool"]["raw_source_count"] == 6 and run["pool"]["unique_candidate_count"] == 4
    assert run["pool"]["context_differences"], "the frozen source contexts still explain the differences afterwards"
    assert run["run"]["source_mode"] == "research_runs" and run["run"]["candidate_count"] == 4


def test_a_historical_run_stays_reproducible_after_research_state_changes(client, ran, pools):
    con = pools["con"]
    stored = store.get_run(con, ran["automation_run"])["config"]
    rebuilt = parse_automation_config(config_to_payload(build_automation_config(con, ran["body"])))
    assert rebuilt.run_id() == ran["automation_run"]
    try:
        con.execute("UPDATE research_v2_results SET pareto_discovery = NOT pareto_discovery WHERE run_id = ?", [pools["b"]])
        fresh = build_automation_config(con, ran["body"])
        assert fresh.run_id() != ran["automation_run"]                    # today's Research state would be a different pool ...
        assert store.get_run(con, ran["automation_run"])["config"]["candidates"] == stored["candidates"]        # ... the saved one is frozen
        assert parse_automation_config(config_to_payload(rebuilt)).run_id() == ran["automation_run"]
    finally:
        con.execute("UPDATE research_v2_results SET pareto_discovery = (result_id IN ('RB-ES-ORIG-F300', 'RB-ES-ORIG-F500')) WHERE run_id = ?", [pools["b"]])


def test_every_result_shows_all_its_research_sources_with_links(client, ran):
    results = client.get(f"/api/automation/runs/{ran['automation_run']}?page_size=50").get_json()["results"]["rows"]
    assert len(results) == 4
    shared = [r for r in results if r["source_research_result_id"] and r["setup_label"] == "ES setups" and r["direction"] == "original"
              and r["risk_policy_label"] == "Fixed $300 per trade"][0]
    detail = client.get(f"/api/automation/runs/{ran['automation_run']}/results/{shared['result_id']}").get_json()
    refs = {(s["research_run_id"], s["research_result_id"]) for s in detail["research_sources"]}
    assert refs == {(ran["a"], "RR-ES-ORIG-F300"), (ran["b"], "RB-ES-ORIG-F300")}
    assert all(s["pareto_discovery"] is True for s in detail["research_sources"])
    single = [r for r in results if r["direction"] == "original" and r["risk_policy_label"] == "Fixed $500 per trade"][0]
    detail = client.get(f"/api/automation/runs/{ran['automation_run']}/results/{single['result_id']}").get_json()
    assert [(s["research_run_id"], s["research_result_id"]) for s in detail["research_sources"]] == [(ran["b"], "RB-ES-ORIG-F500")]


def test_a_pooled_result_still_reconstructs_its_paths_and_hands_off_to_simulate(client, ran):
    rows = client.get(f"/api/automation/runs/{ran['automation_run']}").get_json()["results"]["rows"]
    shared = next(r for r in rows if r["source_count"] == 2 and r["direction"] == "original")
    base = f"/api/automation/runs/{ran['automation_run']}/results/{shared['result_id']}"
    link = client.get(base + "/simulate-url?period=discovery").get_json()["simulate_url"]
    assert f"setup={ran['es']}" in link and "direction=original" in link and f"from_run={ran['automation_run']}" in link
    detail = client.get(base + "/detail?period=discovery").get_json()
    assert detail["prop_supported"] and detail["candidate"]["candidate_key"] == shared["candidate_key"]
    assert len(detail["paths"]) == detail["eligible_start_count"] > 0
    assert detail["candidate"]["source_research_run_id"] == ran["b"] and detail["candidate"]["source_research_result_id"] == "RB-ES-ORIG-F300"


def test_a_result_matches_a_filter_for_any_of_its_source_runs_or_results(client, ran):
    base = f"/api/automation/runs/{ran['automation_run']}"
    def rows(query):
        return client.get(f"{base}?{query}").get_json()["results"]["rows"]
    assert len(rows("")) == 4
    from_a = rows(f"source_run={ran['a']}")
    assert {(r["setup_label"], r["direction"], r["risk_policy_label"]) for r in from_a} == {
        ("ES setups", "original", "Fixed $300 per trade"), ("ES setups", "reverse", "Remaining buffer / 3, $300 floor")}
    assert len(rows(f"source_run={ran['b']}")) == 2 and len(rows(f"source_run={ran['c']}")) == 2
    # The candidate found in runs A and B is returned for EITHER of them, and exactly once (never duplicated).
    both = {r["result_id"] for r in rows(f"source_run={ran['a']}")} & {r["result_id"] for r in rows(f"source_run={ran['b']}")}
    assert len(both) == 1
    assert len(rows("source_result=RB-ES-ORIG-F300")) == 1 and len(rows("source_result=RR-ES-ORIG-F300")) == 1       # same candidate
    assert rows("source_result=RB-ES-ORIG-F300")[0]["result_id"] == rows("source_result=RR-ES-ORIG-F300")[0]["result_id"]
    assert rows("source_run=RV2-NOPE") == [] and rows(f"source_run={ran['a']}&source_result=RB-NQ-REV-F300") == []
    assert len(rows(f"source_run={ran['a']}&direction=reverse")) == 1
    assert len(rows(f"source_run={ran['c']}&setup={ran['nq']}")) == 1
    assert len(rows("risk_policy_id=" + rows("")[0]["risk_policy_id"])) >= 1


def test_group_by_candidate_shows_one_row_per_semantic_candidate_with_its_source_count(client, ran):
    groups = client.get(f"/api/automation/runs/{ran['automation_run']}?view=groups").get_json()["groups"]
    assert groups["total_count"] == 4
    assert sorted(g["source_count"] for g in groups["rows"]) == [1, 1, 2, 2]
    multi = [g for g in groups["rows"] if g["source_count"] == 2]
    assert all(len(g["sources"]) == 2 and len(g["source_run_ids"]) == 2 for g in multi)
    filtered = client.get(f"/api/automation/runs/{ran['automation_run']}?view=groups&source_run={ran['c']}").get_json()["groups"]
    assert filtered["total_count"] == 2


def test_group_by_source_run_is_a_view_over_provenance_and_never_duplicates_results(client, ran):
    view = client.get(f"/api/automation/runs/{ran['automation_run']}?view=source_runs").get_json()["source_runs"]
    assert view["overlapping"] is True and view["total_count"] == 3
    by_run = {g["research_run_id"]: g for g in view["rows"]}
    assert {run: g["candidates"] for run, g in by_run.items()} == {ran["a"]: 2, ran["b"]: 2, ran["c"]: 2}
    assert sum(g["configurations"] for g in by_run.values()) == 6          # overlap: 4 results, two of them counted in two runs
    assert client.get(f"/api/automation/runs/{ran['automation_run']}").get_json()["results"]["filtered_count"] == 4
    assert all(g["highest_result_id"] for g in by_run.values())


def test_the_facets_offer_source_runs_and_risk_policies_to_filter_on(client, ran):
    facets = client.get(f"/api/automation/runs/{ran['automation_run']}?facets=1").get_json()["facets"]
    assert {(f["research_run_id"], f["candidates"]) for f in facets["source_runs"]} == {(ran["a"], 2), (ran["b"], 2), (ran["c"], 2)}
    assert len(facets["risk_policies"]) == 3 and all(f["risk_policy_id"] for f in facets["risk_policies"])
    assert sorted(c["source_count"] for c in facets["candidates"]) == [1, 1, 2, 2]


def test_a_run_pages_its_frozen_candidates_on_the_server(client, ran):
    base = f"/api/automation/runs/{ran['automation_run']}/candidates"
    page = client.get(base + "?page_size=3").get_json()
    assert page["total_count"] == 4 and len(page["rows"]) == 3 and page["page_count"] == 2
    assert all(row["sources"] and row["candidate_key"].startswith("CAND-") for row in page["rows"])
    only_b = client.get(base + f"?source_run={ran['b']}").get_json()
    assert only_b["filtered_count"] == 2 and client.get(base + "?q=remaining buffer").get_json()["filtered_count"] == 1
    assert client.get("/api/automation/runs/AUT-NOPE/candidates").status_code == 404


def test_a_large_run_is_cut_for_the_browser_but_stays_complete_in_the_store(pools):
    config = {"candidates": [{"setup_definition_id": f"SD-{i}", "direction": "original", "risk_policy": {"type": "fixed", "parameters": {"risk_usd": 1.0}}}
                             for i in range(450)], "source": {"mode": "manual", "duplicates": []}}
    run = {"config": config, "metadata": {"candidates": list(config["candidates"])}}
    slim = store.slim_run(run)
    assert len(slim["config"]["candidates"]) == 200 and slim["candidates_truncated"] is True and slim["truncated"]["candidates"] == 450
    assert len(run["config"]["candidates"]) == 450                         # the source of truth is never mutated
    small = {"config": {"candidates": config["candidates"][:5], "source": {}}, "metadata": {}}
    assert store.slim_run(small) is small


# --- earlier runs keep working --------------------------------------------------------------------------------------------------------


def test_a_single_research_run_automation_keeps_its_identity_and_provenance_filters(client, pools):
    body = {**payload([], strategies={"fixed_target": {}}), "account_space": {"dlls_usd": [None], "one_trade_per_session": [False], "min_trading_days": [0]},
            "candidate_source": {"mode": "research_run", "research_run_id": pools["run_id"], "selection": "pareto"}}
    body.pop("candidates")
    config = build_automation_config(pools["con"], body)
    assert "sources" not in config.candidates[0].canonical() and "research_run_ids" not in config.source.canonical()
    data = post(client, "/api/automation/run", body).get_json()
    run_id = data["run_id"]
    rows = client.get(f"/api/automation/runs/{run_id}?source_run={pools['run_id']}").get_json()["results"]["rows"]
    assert len(rows) == 2                                                  # provenance filters work on runs that predate the pool
    assert client.get(f"/api/automation/runs/{run_id}?source_run=RV2-NOPE").get_json()["results"]["rows"] == []
    detail = client.get(f"/api/automation/runs/{run_id}/results/{rows[0]['result_id']}").get_json()
    assert [s["research_run_id"] for s in detail["research_sources"]] == [pools["run_id"]]
    assert pool_from_config(store.get_run(pools["con"], run_id)["config"])["unique_candidate_count"] == 2


# --- replay coverage over the pool ----------------------------------------------------------------------------------------------------------


def test_replay_coverage_is_planned_once_over_the_whole_unique_pool(pools):
    con = pools["con"]
    exit_space = {"target_rs": [1.25, 2.0], "strategies": {"fixed_target": {}}}
    pooled = build_automation_config(con, {**request_body(pools, exit_space=exit_space)})
    plan = plan_coverage_build(con, pooled).plan
    # Layers are keyed by (direction, target R, penalty): ONE requirement per layer, however many runs / candidates need it.
    assert [(r.layer.direction, r.layer.target_r) for r in plan.requirements] == [
        ("original", 1.25), ("original", 2.0), ("reverse", 1.25), ("reverse", 2.0)]
    assert {s.layer.target_r for s in plan.steps} == {1.25}
    original = next(r for r in plan.requirements if r.layer.direction == "original" and r.layer.target_r == 1.25)
    assert len(original.candidates) == 3 and len(set(original.candidates)) == 3        # the unique candidates, not one per source run
    # Planning the same candidates one run at a time asks for the same layers, so coverage is never generated per source run.
    per_run = set()
    for run in ("a", "b", "c"):
        single = build_automation_config(con, {**request_body(pools, exit_space=exit_space), "candidate_source": pool_spec(pools, runs=(run,))})
        per_run |= {s.key for s in plan_coverage_build(con, single).plan.steps}
    assert per_run == {s.key for s in plan.steps}
    # Managed strategies are runtime-generated from the one-minute bars and never enter the plan.
    managed = build_automation_config(con, request_body(pools, exit_space={"target_rs": [2.0], "strategies": {"break_even": {"be_arm_rs": [1.0]}}}))
    assert plan_coverage_build(con, managed).plan.steps == ()
