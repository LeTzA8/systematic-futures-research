"""Automation dashboard routes, API endpoints and the Simulate hand-off.

Run against the synthetic world (tests/automation/conftest.py).  The frozen run/result shapes used for the hand-off are built
from the real engine objects, because those are exactly the shapes the store persists and the routes read back.
"""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urlparse

import pytest

pytest.importorskip("flask")

import src.dashboard.app as dashboard_app  # noqa: E402
from src.automation.config import parse_automation_config  # noqa: E402
from src.automation.grid import iter_deployments  # noqa: E402
from tests.automation.conftest import BUFFER_3, FIXED_300, candidate, payload  # noqa: E402


@pytest.fixture
def client(world, monkeypatch):
    monkeypatch.setattr(dashboard_app, "get_db", lambda: world["con"])
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as test_client:
        yield test_client


def post(client, url, body=None, **kwargs):
    return client.post(url, data=json.dumps(body if body is not None else {}), content_type="application/json", **kwargs)


def _query(url: str) -> dict[str, str]:
    parsed = urlparse(url)
    assert parsed.path == "/simulate"
    return {key: values[0] for key, values in parse_qs(parsed.query).items()}


def source_run(world, selection="pareto", **extra):
    return {"candidate_source": {"mode": "research_run", "research_run_id": world["run_id"], "selection": selection, **extra}}


STRATS = {"fixed_target": {}, "break_even": {"be_arm_rs": [1.0]}, "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]}}


def body(world, **overrides):
    """A planner request: the Research run's Pareto candidates + a bounded deployment search."""
    request = {**payload([], strategies=STRATS), **source_run(world)}
    request.pop("candidates")
    request.update(overrides)
    return request


# --- the hand-off URL carries every frozen value --------------------------------------------------------------------------------


def _frozen(world, candidate_payload, strategies, *, rulebook=None, periods=None, pick=-1, dlls=(None, 1000.0), one_trade=(False, True), days=(0, 3)):
    cfg = parse_automation_config({
        "candidates": [candidate_payload],
        "exit_space": {"target_rs": [2.5], "strategies": strategies},
        "account_space": {"dlls_usd": list(dlls), "one_trade_per_session": list(one_trade), "min_trading_days": list(days)},
        "base_rulebook": rulebook or {"starting_balance_usd": 50000.0, "profit_target_usd": 3000.0, "max_loss_usd": 2000.0, "trailing_mode": "eod"},
        "execution": {"fee_profile": "prop_firm_standard", "penalty_profile": "moderate"},
        "periods": periods or {"discovery_start": "2021-01-01", "discovery_end": "2022-06-30",
                               "confirmation_start": "2022-07-01", "confirmation_end": "2024-12-31"},
    })
    deployment = [d for _, _, d in iter_deployments(cfg)][pick]
    em = deployment.exit.exit_management
    run = {"run_id": cfg.run_id(), "setup_definition_id": candidate_payload["setup_definition_id"], "config": cfg.canonical()}
    row = {
        "result_id": deployment.result_id(cfg), "config_index": deployment.config_index, "direction": deployment.candidate.direction,
        "target_r": deployment.exit.target_r, "risk_policy": deployment.candidate.risk_policy.to_dict(),
        "dll_usd": deployment.account.dll_usd, "one_trade_per_session": deployment.account.one_trade_per_session,
        "minimum_trading_days": deployment.account.minimum_trading_days, "frozen_rulebook": deployment.rulebook.to_dict(),
        "exit": em.to_dict(), "setup_definition_id": deployment.candidate.setup_definition_id,
    }
    return run, row


def test_simulator_url_carries_the_fixed_candidate_and_a_fixed_target_deployment(world):
    run, row = _frozen(world, candidate("SD-1111222233334444", "reverse", FIXED_300), {"fixed_target": {}})
    with dashboard_app.app.test_request_context():
        params = _query(dashboard_app._automation_simulator_url(run, row, period="confirmation"))
    assert params["setup"] == "SD-1111222233334444" and params["from_run"] == run["run_id"] and params["from_run"].startswith("AUT-")
    assert params["from_result"] == row["result_id"] and params["mode"] == "prop" and params["starts"] == "all"
    assert params["direction"] == "reverse" and params["target_r"] == "2.5"
    assert params["risk_policy"] == "draft" and params["risk_type"] == "fixed" and params["risk_usd"] == "300.0"
    assert params["dll"] == "1000.0" and params["one_trade"] == "1" and params["min_days"] == "3"
    assert params["balance"] == "50000.0" and params["target"] == "3000.0" and params["max_loss"] == "2000.0" and params["trailing"] == "eod"
    assert params["period"] == "2022-07-01..2024-12-31" and params["penalty_profile"] == "moderate" and params["fee_profile"] == "prop_firm_standard"
    assert not {"exit", "be_arm", "trail_arm", "trail_mode", "trail_dist", "lock_arm", "lock_r"} & set(params)    # a fixed target adds no exit


@pytest.mark.parametrize("strategies, expected", [
    ({"break_even": {"be_arm_rs": [1.5]}}, {"exit": "break_even", "be_arm": "1.5"}),
    ({"r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.75]}}, {"exit": "r_trail", "trail_arm": "1.0", "trail_mode": "r_distance", "trail_dist": "0.75"}),
    ({"prev_bar_trail": {"trail_arm_rs": [2.0]}}, {"exit": "prev_bar_trail", "trail_arm": "2.0", "trail_mode": "prev_bar"}),
    ({"be_then_trail": {"be_arm_rs": [1.0], "trail_arm_rs": [2.0], "trail_modes": ["r_distance"], "trail_distance_rs": [0.5]}},
     {"exit": "be_then_trail", "be_arm": "1.0", "trail_arm": "2.0", "trail_mode": "r_distance", "trail_dist": "0.5"}),
    ({"profit_lock": {"lock_arm_rs": [1.5], "lock_rs": [0.5]}}, {"exit": "profit_lock", "lock_arm": "1.5", "lock_r": "0.5"}),
])
def test_simulator_url_carries_the_complete_managed_exit(world, strategies, expected):
    run, row = _frozen(world, candidate("SD-1", "original", BUFFER_3), strategies)
    with dashboard_app.app.test_request_context():
        params = _query(dashboard_app._automation_simulator_url(run, row, period="discovery"))
    for key, value in expected.items():
        assert params[key] == value, key
    assert params["risk_type"] == "buffer_divisor" and params["divisor"] == "3.0" and params["floor"] == "300.0"
    assert params["period"] == "2021-01-01..2022-06-30"


def test_simulator_url_open_period_bounds_stay_open_and_dll_off_is_explicit(world):
    run, row = _frozen(world, candidate("SD-1"), {"fixed_target": {}}, periods={"discovery_end": "2022-06-30", "confirmation_start": "2022-07-01"}, pick=0)
    with dashboard_app.app.test_request_context():
        discovery = _query(dashboard_app._automation_simulator_url(run, row, "discovery"))
        confirmation = _query(dashboard_app._automation_simulator_url(run, row, "confirmation"))
        with pytest.raises(ValueError, match="discovery or confirmation"):
            dashboard_app._automation_simulator_url(run, row, "sideways")
    assert discovery["period"] == "..2022-06-30" and confirmation["period"] == "2022-07-01.." and discovery["dll"] == "off"


def test_a_version_1_result_still_produces_a_simulate_url(world):
    run = {"run_id": "AUT-old", "setup_definition_id": "SD-1", "config": {"periods": {"discovery_end": "2022-06-30", "confirmation_start": "2022-07-01"},
                                                                         "execution": {"fee_profile": "prop_firm_standard", "penalty_profile": "moderate"},
                                                                         "base_rulebook": {"starting_balance_usd": 50000.0, "profit_target_usd": 3000.0, "max_loss_usd": 2000.0, "trailing_mode": "static"}}}
    row = {"result_id": "AR-1", "direction": "original", "target_r": 2.0, "risk_policy": FIXED_300, "dll_usd": None, "one_trade_per_session": False,
           "minimum_trading_days": 0, "frozen_rulebook": run["config"]["base_rulebook"]}
    with dashboard_app.app.test_request_context():
        params = _query(dashboard_app._automation_simulator_url(run, row))
    assert params["setup"] == "SD-1" and params["target_r"] == "2.0" and "exit" not in params


# --- pages and options -------------------------------------------------------------------------------------------------------------


def test_automation_page_routes(client):
    for path in ("/automation/runs", "/automation/new", "/automation/runs/AUT-x", "/automation/runs/AUT-x/results/AR-x"):
        assert client.get(path).status_code == 200
    assert client.get("/automation").status_code == 302


def test_options_describe_the_planner_vocabulary_and_never_offer_risk_or_direction_as_a_sweep(client, world):
    data = client.get("/api/automation/options").get_json()
    assert [s["id"] for s in data["strategies"]] == ["fixed_target", "break_even", "r_trail", "prev_bar_trail", "be_then_trail", "profit_lock"]
    assert [s["label"] for s in data["strategies"]][:5] == ["Fixed Target", "Break Even", "R Trail", "Previous 1m Bar Trail", "BE → Trail"]
    trail = next(s for s in data["strategies"] if s["id"] == "r_trail")
    assert [p["name"] for p in trail["params"]] == ["trail_arm_rs", "trail_distance_rs"]
    assert data["defaults"]["target_rs"] == [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
    assert data["defaults"]["dlls_usd"] == [500.0, 750.0, 1000.0, 1250.0, 1500.0, 2000.0]
    assert data["defaults"]["dll_fractions_of_mll"] == [0.25, 0.5, 0.75, 1.0] and data["defaults"]["min_trading_days"] == [0, 1, 2, 3, 5]
    assert data["defaults"]["candidate_selection"] == "pareto"
    assert data["execution"]["default_penalty_profile"] == "moderate" and data["execution"]["resolution"] == "1m"
    assert data["execution"]["managed_exit_version"] == "managed-exit-v1"
    assert data["thresholds"] == {"large": 25000, "very_large": 100000} and data["page_size"]["max"] == 200
    names = {s["name"]: s for s in data["setups"]}
    assert names["ES setups"]["matches_count"] > 100 and names["ES setups"]["conditions"]
    assert {d["id"] for d in data["directions"]} == {"original", "reverse"} and data["risk_policies"]
    assert "directions" not in data["defaults"] and "risk_sweep" not in data["defaults"]
    assert "exhaustively tests how to deploy it" in data["product"]


def test_research_runs_and_their_candidates_are_listed_for_the_planner(client, world):
    runs = client.get("/api/automation/research-runs").get_json()["runs"]
    [run] = [r for r in runs if r["run_id"] == world["run_id"]]
    assert run["retained_count"] == 4 and run["pareto_count"] == 2
    pareto = client.get(f"/api/automation/research-runs/{world['run_id']}/candidates?view=pareto").get_json()
    assert pareto["total"] == 2 and {r["result_id"] for r in pareto["rows"]} == {"RR-ES-ORIG-F300", "RR-ES-REV-BUF3"}
    allc = client.get(f"/api/automation/research-runs/{world['run_id']}/candidates?view=all").get_json()
    assert allc["total"] == 4 and {"setup_label", "direction", "risk_policy_label", "pareto_discovery", "discovery_pass_pct"} <= set(allc["rows"][0])
    assert client.get("/api/automation/research-runs/RV-NOPE/candidates").status_code == 404
    assert client.get(f"/api/automation/research-runs/{world['run_id']}/candidates?view=bogus").status_code == 400


def test_resolving_candidates_freezes_the_exact_set_and_reports_the_source(client, world):
    data = post(client, "/api/automation/candidates/resolve", source_run(world)).get_json()
    assert data["count"] == 2 and data["source"]["selection"] == "pareto" and data["source"]["research_run_id"] == world["run_id"]
    assert {c["source_research_result_id"] for c in data["candidates"]} == {"RR-ES-ORIG-F300", "RR-ES-REV-BUF3"}
    assert all(c["candidate_key"].startswith("CAND-") and c["direction"] in ("original", "reverse") for c in data["candidates"])
    single = post(client, "/api/automation/candidates/resolve", {"candidate_source": {
        "mode": "research_result", "research_run_id": world["run_id"], "research_result_id": "RR-NQ-ORIG-F500"}}).get_json()
    assert single["count"] == 1 and single["candidates"][0]["risk_policy"]["parameters"] == {"risk_usd": 500.0}
    manual = post(client, "/api/automation/candidates/resolve", {"candidate_source": {"mode": "manual", "candidates": [
        {"setup_definition_id": world["es"], "direction": "reverse", "risk_policy": {"type": "fixed", "risk_usd": 400}}]}}).get_json()
    assert manual["count"] == 1 and manual["source"]["mode"] == "manual"
    for bad, status in (({"candidate_source": {"mode": "research_run", "research_run_id": "RV-NOPE"}}, 400),
                        ({"candidate_source": {"mode": "manual", "candidates": [{"setup_definition_id": world["es"], "direction": "original"}]}}, 400),
                        ({"candidate_source": {"mode": "manual", "candidates": [{"setup_definition_id": "SD-0000000000000000", "direction": "original", "risk_policy": "x"}]}}, 400)):
        response = post(client, "/api/automation/candidates/resolve", bad)
        assert response.status_code == status and response.get_json()["code"] == "invalid_configuration"


# --- estimate / preflight / run ------------------------------------------------------------------------------------------------------


def test_estimate_sizes_the_exact_experiment_including_both_periods(client, world):
    plan = post(client, "/api/automation/estimate", body(world)).get_json()
    assert plan["size"]["candidate_count"] == 2 and plan["size"]["exit_configurations_per_candidate"] == 3
    assert plan["size"]["account_configurations"] == 8 and plan["total_configurations"] == 2 * 3 * 8
    assert {row["strategy"]: row["configurations"] for row in plan["size"]["exit_breakdown"]} == {"fixed_target": 1, "break_even": 1, "r_trail": 1}
    assert plan["discovery"]["eligible_starts"] > 0 and plan["confirmation"]["eligible_starts"] > 0
    assert plan["coverage"] is None and plan["source"]["selection"] == "pareto"
    assert plan["candidates"][0]["matching_count"] > 100


def test_estimate_rejects_empty_or_swept_risk_and_direction_requests_instead_of_defaulting(client, world):
    for bad in (body(world, exit_space={"target_rs": [2.0], "strategies": {}}),
                body(world, account_space={"dlls_usd": []}),
                body(world, account_space={"directions": ["original", "reverse"]}),
                {"setup_definition_id": world["es"], "search_space": {"directions": ["original"]}},
                {"candidate_source": {"mode": "research_run", "research_run_id": world["run_id"], "selection": "selected", "research_result_ids": []}}):
        response = post(client, "/api/automation/estimate", bad)
        assert response.status_code == 400 and response.get_json()["code"] == "invalid_configuration", bad
    unknown = post(client, "/api/automation/estimate", payload([candidate("SD-0000000000000000")], strategies={"fixed_target": {}}))
    assert unknown.status_code == 404 and unknown.get_json()["code"] == "setup_not_found"


def test_preflight_reports_exact_coverage_per_candidate_and_configuration_group(client, world):
    data = post(client, "/api/automation/preflight", body(world, exit_space={"target_rs": [1.5, 2.0], "strategies": STRATS})).get_json()
    assert data["all_covered"] is False and data["missing_checks"] == 2           # 1.5R missing for each of the two candidates
    kinds = {(c["kind"], c["strategy"]) for c in data["checks"]}
    assert kinds == {("stored_fixed_target", "fixed_target"), ("managed_bars", "break_even"), ("managed_bars", "r_trail")}
    assert all(c["target_r"] == 1.5 for c in data["missing"]) and len(data["candidates"]) == 2
    assert len(data["candidates_matched"]) == 2 and data["size"]["total_configurations"] > 0
    ok = post(client, "/api/automation/preflight", body(world)).get_json()
    assert ok["all_covered"] is True and ok["missing"] == []


def test_run_then_inspect_paginate_filter_group_reconstruct_and_hand_off(client, world):
    request = body(world)
    started = post(client, "/api/automation/run", request)
    assert started.status_code == 200
    ran = started.get_json()
    assert ran["status"] == "COMPLETE" and ran["configurations"] == 48
    run_id = ran["run_id"]
    # An identical frozen run is never recomputed.
    again = post(client, "/api/automation/run", request).get_json()
    assert again["already_existed"] is True and again["run_id"] == run_id

    listed = client.get("/api/automation/runs").get_json()["runs"]
    assert [r["run_id"] for r in listed] == [run_id] and listed[0]["candidate_count"] == 2 and listed[0]["automation_version"] == 2

    page = client.get(f"/api/automation/runs/{run_id}?page=1&page_size=10&facets=1").get_json()
    results = page["results"]
    assert results["filtered_count"] == 48 and len(results["rows"]) == 10 and results["page_count"] == 5
    assert page["run"]["config"]["candidates"] and len(page["facets"]["candidates"]) == 2
    discovery = [r["discovery_pass_pct"] for r in results["rows"]]
    assert discovery == sorted(discovery, reverse=True)                              # default order: Discovery, highest first
    assert {"exit_strategy", "exit_label", "target_r", "dll_usd", "setup_label", "source_research_result_id"} <= set(results["rows"][0])
    assert "discovery_metrics" not in results["rows"][0]                              # lean rows only
    huge = client.get(f"/api/automation/runs/{run_id}?page_size=100000").get_json()["results"]
    assert huge["page_size"] == 200 and len(huge["rows"]) == 48

    only_trails = client.get(f"/api/automation/runs/{run_id}?exit_strategy=r_trail&direction=reverse&dll=off").get_json()["results"]
    assert only_trails["filtered_count"] == 4 and all(r["exit_strategy"] == "r_trail" and r["direction"] == "reverse" and r["dll_usd"] is None for r in only_trails["rows"])
    assert client.get(f"/api/automation/runs/{run_id}?min_discovery_pass=0&trail_distance_r=0.5").get_json()["results"]["filtered_count"] == 16
    assert client.get(f"/api/automation/runs/{run_id}?target_r=abc").status_code == 400
    by_conf = client.get(f"/api/automation/runs/{run_id}?sort_by=confirmation_pass_pct&sort_desc=0&page_size=5").get_json()["results"]["rows"]
    assert [r["confirmation_pass_pct"] for r in by_conf] == sorted(r["confirmation_pass_pct"] for r in by_conf)

    groups = client.get(f"/api/automation/runs/{run_id}?view=groups").get_json()["groups"]
    assert groups["total_count"] == 2 and {g["configurations"] for g in groups["rows"]} == {24}
    assert all(g["highest_result_id"] and g["source_research_result_id"].startswith("RR-ES") for g in groups["rows"])

    row = only_trails["rows"][0]                                                      # a reverse r_trail configuration
    detail = client.get(f"/api/automation/runs/{run_id}/results/{row['result_id']}").get_json()
    assert detail["exit"]["strategy"] == "r_trail" and detail["candidate_key"].startswith("CAND-") and detail["setup_label"] == "ES setups"
    assert detail["source_research_run_id"] == world["run_id"] and detail["run"]["automation_version"] == 2
    assert detail["replay_mix"]["trades"] > 100 and detail["discovery_metrics"]["evaluations"] > 0
    assert client.get(f"/api/automation/runs/{run_id}/results/AR-nope").status_code == 404
    assert client.get("/api/automation/runs/AUT-nope").status_code == 404

    sims = {}
    for period in ("discovery", "confirmation"):
        sim = sims[period] = client.get(f"/api/automation/runs/{run_id}/results/{row['result_id']}/detail?period={period}").get_json()
        assert sim["prop_supported"] and sim["summary"]["evaluations"] == detail[f"{period}_metrics"]["evaluations"]
        assert sim["exit_management"]["strategy"] == "r_trail" and sim["candidate"]["source_research_result_id"] == detail["source_research_result_id"]
        assert len(sim["paths"]) == sim["eligible_start_count"]                         # every eligible account path
    one = client.get(f"/api/automation/runs/{run_id}/results/{row['result_id']}/detail?period=discovery&detail_start_date={sims['discovery']['paths'][0]['start_date']}")
    assert one.status_code == 200 and one.get_json()["detail"]["trades"] is not None

    link = client.get(f"/api/automation/runs/{run_id}/results/{row['result_id']}/simulate-url?period=confirmation").get_json()
    params = _query(link["simulate_url"])
    assert params["setup"] == world["es"] and params["exit"] == "r_trail" and params["trail_arm"] == "1.0" and params["trail_dist"] == "0.5"
    assert params["from_run"] == run_id and params["from_result"] == row["result_id"] and params["mode"] == "prop"
    assert params["period"].startswith("2018-01-01") and "run" not in params                 # a hand-off, never an auto-run


def test_a_coverage_failure_is_a_409_with_the_exact_missing_checks(client, world):
    response = post(client, "/api/automation/run", body(world, exit_space={"target_rs": [1.5], "strategies": {"fixed_target": {}}}))
    data = response.get_json()
    assert response.status_code == 409 and data["code"] == "replay_coverage_missing"
    assert {m["target_r"] for m in data["coverage"]["missing"]} == {1.5} and len(data["coverage"]["missing"]) == 2
    assert "1.5R fixed target" in data["error"]


def test_the_status_endpoint_follows_the_shared_job_contract(client):
    status = client.get("/api/automation/status").get_json()
    assert status["job_state"] == "idle" and status["status"] == "IDLE" and "workspace_href" in status
    cancel = post(client, "/api/automation/cancel").get_json()
    assert cancel["success"] is False


def test_loading_in_simulate_saves_a_research_setup_only_on_an_explicit_post(client, world, monkeypatch):
    """GET is read-only; POST (the user clicking Load in Simulate) saves the Research candidate's setup, as Save Setup does."""
    import src.automation.engine as engine
    from src.research.setup_definitions import Predicate, SetupDefinition

    run_id = post(client, "/api/automation/run", body(world, exit_space={"target_rs": [2.0], "strategies": {"fixed_target": {}}},
                                                       account_space={"dlls_usd": [None], "one_trade_per_session": [False], "min_trading_days": [0]})).get_json()["run_id"]
    row = client.get(f"/api/automation/runs/{run_id}").get_json()["results"]["rows"][0]
    url = f"/api/automation/runs/{run_id}/results/{row['result_id']}/simulate-url"
    con = world["con"]
    rebuilt = SetupDefinition.build(name="ES setups", predicates=[Predicate("instrument", "=", "ES")])
    for table in ("setup_definition_predicates_v2", "setup_definitions_v2"):
        con.execute(f"DELETE FROM {table} WHERE setup_definition_id = ?", [rebuilt.id])
    try:
        refused = client.get(url)
        assert refused.status_code == 409 and refused.get_json()["code"] == "setup_not_saved"
        assert con.execute("SELECT count(*) FROM setup_definitions_v2 WHERE setup_definition_id = ?", [rebuilt.id]).fetchone()[0] == 0
        monkeypatch.setattr(engine, "resolve_definition", lambda con_, sid, preds=(): rebuilt)
        saved = post(client, url)
        assert saved.status_code == 200 and saved.get_json()["setup_saved"] is True
        assert con.execute("SELECT count(*) FROM setup_definitions_v2 WHERE setup_definition_id = ?", [rebuilt.id]).fetchone()[0] == 1
        assert client.get(url).status_code == 200
    finally:
        from src.research.setup_definitions import save_setup_definition
        save_setup_definition(con, rebuilt)


def test_a_result_reports_whether_its_setup_is_saved_so_the_page_never_links_a_dead_end(client, world):
    """A Research candidate's setup need not be in the Setups library: the result says so, and the page links only a saved one."""
    from src.research.setup_definitions import Predicate, SetupDefinition, save_setup_definition

    run_id = post(client, "/api/automation/run", body(world, exit_space={"target_rs": [2.0], "strategies": {"fixed_target": {}}},
                                                       account_space={"dlls_usd": [None], "one_trade_per_session": [False], "min_trading_days": [0]})).get_json()["run_id"]
    row = client.get(f"/api/automation/runs/{run_id}").get_json()["results"]["rows"][0]
    url = f"/api/automation/runs/{run_id}/results/{row['result_id']}"
    con = world["con"]
    rebuilt = SetupDefinition.build(name="ES setups", predicates=[Predicate("instrument", "=", "ES")])
    assert client.get(url).get_json()["setup_saved"] is True
    for table in ("setup_definition_predicates_v2", "setup_definitions_v2"):
        con.execute(f"DELETE FROM {table} WHERE setup_definition_id = ?", [rebuilt.id])
    try:
        unsaved = client.get(url)
        assert unsaved.status_code == 200 and unsaved.get_json()["setup_saved"] is False        # still opens, just not linkable
        assert con.execute("SELECT count(*) FROM setup_definitions_v2 WHERE setup_definition_id = ?", [rebuilt.id]).fetchone()[0] == 0   # and GET saved nothing
    finally:
        save_setup_definition(con, rebuilt)
