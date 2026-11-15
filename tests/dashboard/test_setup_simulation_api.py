"""Setup-driven simulation API: one setup + one configuration -> the existing Strategy / Prop results.

Runs on the synthetic research database (tests/combination_fixtures.py) with exit prices and bar coverage
filled in, exactly like the Prop Evaluation API tests.  A frozen candidate and its promoted SetupDefinition
must reach the SAME core and produce identical numbers; the generic route must add provenance and explicit
coverage, never a reduced result format.  Real-data parity lives in test_setup_simulation_real.py.
"""

from __future__ import annotations

from urllib.parse import urlencode

import pytest

import src.dashboard.app as dashboard_app
import src.research.path_simulator as path_simulator
import src.research.prop_simulator as prop_simulator
import src.research.setup_simulation as setup_simulation
from src.research_db import create_setups_sequenced_view
from tests.combination_fixtures import add_reverse_results

SMALL = {"discovery_end": "2018-12-31", "min_total": 30, "min_decided": 30, "min_retained_pct": 1.0, "top_k": 10}
PROTECTED = ("setups", "fixed_r_results", "setup_features", "combination_runs", "combination_results")


def _json(response):
    text = response.get_data(as_text=True)
    assert "NaN" not in text and "Infinity" not in text
    return response.get_json()


@pytest.fixture
def sim(combination_rows, combination_db, no_replay, monkeypatch):
    con = combination_db(combination_rows)
    con.execute("UPDATE fixed_r_results SET exit_price = CASE outcome WHEN 'WIN' THEN 110.0 WHEN 'LOSS' THEN 95.0 END")
    con.execute("DROP VIEW bars_1m")
    con.execute(
        "CREATE TABLE bars_1m AS SELECT gs AS ts_event FROM "
        "generate_series(TIMESTAMPTZ '2012-01-01 23:00:00+00', TIMESTAMPTZ '2022-12-31 23:00:00+00', INTERVAL 1 DAY) AS t(gs)"
    )
    # The shipped canonical schema carries the stop in ticks; the synthetic fixture only has risk_ticks.
    con.execute("ALTER TABLE setups ADD COLUMN structural_stop_ticks INTEGER")
    con.execute("UPDATE setups SET structural_stop_ticks = risk_ticks")
    con.execute("ALTER TABLE setups ADD COLUMN confirm_ts TIMESTAMPTZ")
    con.execute("UPDATE setups SET confirm_ts = order_creation_ts - INTERVAL 1 MINUTE")
    create_setups_sequenced_view(con)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        run = _json(client.post("/api/research/combinations/run", json={"target_r": 2.0, **SMALL}))
        run_id = run["run_id"]
        candidate_id = _json(client.get(f"/api/research/combinations/runs/{run_id}/candidates"))["rows"][0]["candidate_id"]
        promoted = client.post(f"/api/research/combinations/runs/{run_id}/candidates/{candidate_id}/promote", json={"name": "Promoted"})
        assert promoted.status_code == 201
        yield {
            "client": client, "con": con, "run_id": run_id, "candidate_id": candidate_id,
            "setup_id": promoted.get_json()["setup_definition"]["id"],
            "candidate_api": f"/api/research/combinations/runs/{run_id}/candidates/{candidate_id}",
            "run": _json(client.get(f"/api/research/combinations/runs/{run_id}")),
        }


def simulate(sim, **payload):
    return sim["client"].post("/api/simulations", json={"setup_definition_id": sim["setup_id"], **payload})



def current_id():
    from src.research.setup_definitions import current_setup_definition

    return current_setup_definition().id


def zero_penalty(**extra):
    return {"execution_policy": {"penalty_profile": "zero", **extra}}


def period_of(run, scope):
    """The explicit dates a candidate's period scope means (the run's own span, not the bar coverage)."""
    return {"all": {"start": run["discovery_start"], "end": run["confirmation_end"]},
            "discovery": {"start": run["discovery_start"], "end": run["discovery_end"]},
            "confirmation": {"start": run["confirmation_start"], "end": run["confirmation_end"]}}[scope]


# ---------------------------------------------------------------------------
# 19-20, 29, 42. generic runs, defaults, provenance
# ---------------------------------------------------------------------------


def test_options_come_from_the_repo_registries(sim):
    options = _json(sim["client"].get("/api/simulations/options"))
    assert [m["id"] for m in options["modes"]] == ["strategy", "prop"]
    assert options["replay_targets"][0]["target_r"] == 2.0 and options["default_target_r"] == 2.0
    assert options["break_even_options"] == [0.5, 0.75, 1.0, 1.25, 1.5]
    assert {p["name"] for p in options["penalty_profiles"]} == {"zero", "light", "moderate", "heavy", "stress"}
    assert {p["name"] for p in options["fee_profiles"]} == {"zero_fee", "retail_standard", "prop_firm_standard"}
    assert [r["rulebook_id"] for r in options["rulebooks"]] == ["custom_50k", "custom_100k", "custom_150k"]
    assert all(r["is_official"] is False for r in options["rulebooks"])
    names = {p["name"]: p for p in options["risk_policies"]}
    assert names["Fixed $300"]["type"] == "fixed" and any("Buffer / 3" in n for n in names)
    assert options["defaults"]["starts_mode"] == "all" and options["defaults"]["period"] == "full"
    assert options["defaults"]["trading_policy"] == {"one_trade_per_session": False}
    assert "canonical_setups_v1" in options["notices"]["universe"]


def test_generic_setup_runs_strategy_paths_with_full_provenance(sim):
    data = _json(simulate(sim, mode="strategy", **zero_penalty()))
    assert data["mode"] == "strategy" and data["setup_definition_id"] == sim["setup_id"]
    assert "candidate_id" not in data and "run_id" not in data                       # no candidate coupling in the response
    assert data["summary"]["selected_start_count"] == len(data["paths"]) == data["eligible_start_count"]
    provenance = data["simulation"]
    assert provenance["simulation_id"].startswith("SIM-") and provenance["engine_version"]
    assert provenance["setup"]["id"] == sim["setup_id"] and provenance["setup"]["opportunity_universe"]["id"] == "canonical_setups_v1"
    assert provenance["trading_policy"]["one_trade_per_session"] is False
    assert provenance["execution_policy"]["direction"] == "original" and provenance["execution_policy"]["penalty_profile"] == "zero"
    assert provenance["risk_policy"]["name"] == "Fixed $300" and provenance["risk_policy"]["parameters"] == {"risk_usd": 300.0}
    assert provenance["rulebook"] is None
    assert provenance["replay_policy"] == {"target_r": 2.0, "execution_model_version": "v1", "resolution": "1m"}
    assert provenance["period"]["mode"] == "full" and provenance["period"]["resolved"]["start"] <= provenance["period"]["resolved"]["end"]
    assert provenance["starts"]["mode"] == "all" and provenance["starts"]["eligible_start_count"] == data["eligible_start_count"]
    assert "canonical_setups_v1" in provenance["notes"][0]
    assert data["layers"]["setup_matches"] == data["raw_setup_count"] > 0
    assert data["replay_coverage"]["status"] == "complete"


def test_generic_setup_runs_prop_evaluation_with_the_complete_prop_result(sim):
    data = _json(simulate(sim, mode="prop", **zero_penalty()))
    assert data["prop_supported"] is True and data["mode"] == "prop"
    summary = data["summary"]
    assert sum(summary["counts"].values()) == summary["evaluations"] == data["selected_start_count"] == len(data["paths"])
    for key in ("mode", "pass_days", "fail_days", "terminal_pnl", "max_drawdown_usd", "max_runup_usd", "risk", "contracts",
                "failure_reasons", "zero_trade_windows", "trade_layers", "terminal_pnl_distribution", "max_drawdown_distribution"):
        assert key in summary
    assert data["representative_paths"] and data["rulebook"]["display_name"] == "Custom 50K"
    assert data["simulation"]["rulebook"]["is_official"] is False and "not an official" in data["simulation"]["rulebook"]["notice"]
    assert data["simulation"]["risk_policy"]["type"] == "buffer_divisor"
    assert data["layers"]["per_evaluation_totals"]["attempts"] == summary["risk"]["attempts"]


def test_prop_path_inspection_returns_the_trade_by_trade_account(sim):
    all_paths = _json(simulate(sim, mode="prop", **zero_penalty()))["paths"]
    start = next(p["start_date"] for p in all_paths if p["trades_taken"])
    detail = _json(simulate(sim, mode="prop", detail_start_date=start, **zero_penalty()))["detail"]
    assert detail["start_date"] == start and detail["trades"] and detail["curve"]


def test_the_account_comparison_option_is_preserved(sim):
    data = _json(simulate(sim, mode="prop", compare_accounts=True, **zero_penalty()))
    assert [c["rulebook"]["display_name"] for c in data["comparison"]] == ["Custom 50K", "Custom 100K", "Custom 150K"]


# ---------------------------------------------------------------------------
# 21. candidate and promoted setup converge on one core, with identical results
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scope", ["confirmation", "discovery", "all"])
def test_strategy_paths_are_identical_for_a_candidate_and_its_promoted_setup(sim, scope):
    client = sim["client"]
    old = _json(client.get(f"{sim['candidate_api']}/start-paths?{urlencode({'period_scope': scope, 'penalty_profile': 'zero'})}"))
    new = _json(simulate(sim, mode="strategy", period=period_of(sim["run"], scope), **zero_penalty()))
    for key in ("eligible_start_count", "selected_start_count", "raw_setup_count", "decided_trade_count", "excluded_trade_count",
                "summary", "paths", "representative_paths", "terminal_r_distribution", "non_overlapping_summary", "net_supported",
                "net_notice", "risk_budget_usd", "fee_profile", "penalty_profile", "available_data_start", "available_data_end"):
        assert new[key] == old[key], key


@pytest.mark.parametrize("scope", ["confirmation", "discovery", "all"])
def test_prop_paths_are_identical_for_a_candidate_and_its_promoted_setup(sim, scope):
    client = sim["client"]
    old = _json(client.get(f"{sim['candidate_api']}/prop-paths?{urlencode({'period_scope': scope, 'penalty_profile': 'zero'})}"))
    new = _json(simulate(sim, mode="prop", period=period_of(sim["run"], scope), **zero_penalty()))
    for key in ("eligible_start_count", "selected_start_count", "summary", "paths", "representative_paths", "trade_count",
                "rulebook", "risk_policy", "risk_policy_label", "fee_profile", "penalty_profile", "equity_model"):
        assert new[key] == old[key], key


def test_candidate_and_setup_routes_converge_on_the_same_two_core_functions(sim, monkeypatch):
    calls = []

    def spy(module, name):
        original = getattr(module, name)

        def wrapper(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(module, name, wrapper)

    spy(path_simulator, "simulate_universe_start_paths")
    spy(prop_simulator, "simulate_universe_prop_paths")
    monkeypatch.setattr(setup_simulation, "simulate_universe_start_paths", path_simulator.simulate_universe_start_paths)
    monkeypatch.setattr(setup_simulation, "simulate_universe_prop_paths", prop_simulator.simulate_universe_prop_paths)
    client = sim["client"]
    client.get(f"{sim['candidate_api']}/start-paths?penalty_profile=zero")
    client.get(f"{sim['candidate_api']}/prop-paths?penalty_profile=zero")
    assert calls == ["simulate_universe_start_paths", "simulate_universe_prop_paths"]
    simulate(sim, mode="strategy", **zero_penalty())
    simulate(sim, mode="prop", **zero_penalty())
    assert calls == ["simulate_universe_start_paths", "simulate_universe_prop_paths"] * 2


def test_the_promoted_setup_matches_exactly_the_candidate_population(sim):
    candidate = _json(simulate(sim, mode="strategy", period=period_of(sim["run"], "all"), **zero_penalty()))
    assert candidate["layers"]["setup_matches"] == candidate["raw_setup_count"]
    from src.replay.execution_analysis import reconstruct_candidate_mask
    from src.research.setup_matches import resolve_setup_matches

    _, ids, _, _, _ = reconstruct_candidate_mask(sim["con"], sim["run_id"], sim["candidate_id"], period_scope="all")
    assert resolve_setup_matches(sim["con"], sim["setup_id"]).opportunity_ids == sorted(
        ids, key=lambda sid: (sim["con"].execute("SELECT session_date, order_creation_ts FROM setups WHERE setup_id = ?", [sid]).fetchone(), sid))


# ---------------------------------------------------------------------------
# 22. current setup
# ---------------------------------------------------------------------------


def test_current_setup_simulates_the_whole_legacy_opportunity_universe(sim):
    from src.research.setup_definitions import current_setup_definition

    current = current_setup_definition()
    total = sim["con"].execute("SELECT count(*) FROM setups_sequenced").fetchone()[0]
    data = _json(sim["client"].post("/api/simulations", json={"setup_definition_id": current.id, "mode": "strategy", **zero_penalty()}))
    assert data["layers"]["setup_matches"] == data["raw_setup_count"] == total
    assert data["setup_definition_id"] == current.id and data["simulation"]["setup"]["name"] == "All canonical setups"
    prop = _json(sim["client"].post("/api/simulations", json={"setup_definition_id": current.id, "mode": "prop", **zero_penalty()}))
    assert prop["summary"]["evaluations"] == prop["eligible_start_count"]


# ---------------------------------------------------------------------------
# 23. TradingPolicy: one trade per session
# ---------------------------------------------------------------------------


def test_default_trading_policy_is_unchanged_from_the_candidate_behaviour(sim):
    explicit = _json(simulate(sim, mode="prop", trading_policy={"one_trade_per_session": False}, **zero_penalty()))
    default = _json(simulate(sim, mode="prop", **zero_penalty()))
    assert explicit["summary"] == default["summary"] and explicit["paths"] == default["paths"]
    assert default["summary"]["trade_layers"]["skipped_trading_policy"] == 0


def test_strategy_one_trade_per_session_keeps_only_the_first_trade_of_each_session(sim):
    # The Current setup matches every opportunity, several per session: the cap has something to remove.
    off = _json(simulate(sim, setup_definition_id=current_id(), mode="strategy", **zero_penalty()))
    on = _json(simulate(sim, setup_definition_id=current_id(), mode="strategy", trading_policy={"one_trade_per_session": True}, **zero_penalty()))
    assert off["raw_setup_count"] == on["raw_setup_count"] and off["decided_trade_count"] == on["decided_trade_count"]   # setup matches unchanged
    assert on["trading_policy_skipped_count"] > 0 and off["trading_policy_skipped_count"] == 0
    assert on["layers"]["after_trading_policy"] == off["decided_trade_count"] - on["trading_policy_skipped_count"]
    # With one trade per session, no 30-day window can hold more trades than it has sessions.
    assert max(p["trade_count"] for p in on["paths"]) < max(p["trade_count"] for p in off["paths"])
    first = {}
    # The kept trades are the first decided trade of each session, in chronological order.
    decided = sim["con"].execute(
        "SELECT s.session_date, s.setup_id FROM setups_sequenced s JOIN fixed_r_results r ON r.setup_id = s.setup_id "
        "WHERE r.outcome IN ('WIN','LOSS','BREAK_EVEN') ORDER BY s.session_date, s.order_creation_ts, s.setup_id"
    ).fetchall()
    for session, setup_id in decided:
        first.setdefault(session, setup_id)
    kept_ids = {p["first_setup_id"] for p in on["paths"] if p["first_setup_id"]} | {p["last_setup_id"] for p in on["paths"] if p["last_setup_id"]}
    assert kept_ids <= set(first.values())


def test_prop_one_trade_per_session_is_stateful_and_visible_in_the_account_trace(sim):
    cap = {"one_trade_per_session": True}
    on = _json(simulate(sim, setup_definition_id=current_id(), mode="prop", trading_policy=cap, **zero_penalty()))
    off = _json(simulate(sim, setup_definition_id=current_id(), mode="prop", **zero_penalty()))
    layers = on["summary"]["trade_layers"]
    assert layers["skipped_trading_policy"] > 0 and off["summary"]["trade_layers"]["skipped_trading_policy"] == 0
    assert on["simulation"]["trading_policy"]["one_trade_per_session"] is True
    start = next(p["start_date"] for p in on["paths"] if p["skipped_trading_policy"])
    detail = _json(simulate(sim, setup_definition_id=current_id(), mode="prop", detail_start_date=start, trading_policy=cap, **zero_penalty()))["detail"]
    taken_sessions = [t["order_ts"][:10] for t in detail["trades"] if t["status"] in ("SETTLED", "OPEN_AT_END")]
    assert len(taken_sessions) == len(set(taken_sessions))                                  # at most one taken trade per session
    assert any(t["status"] == "SKIPPED_TRADING_POLICY" for t in detail["trades"])


def test_one_trade_per_session_is_never_a_setup_condition(sim):
    saved = _json(sim["client"].get(f"/api/strategies/setups/{sim['setup_id']}"))
    assert not any("session" in p["feature_id"] and "trade" in p["feature_id"] for p in saved["predicates"])
    rejected = sim["client"].post("/api/strategies/setups", json={
        "name": "Bad", "predicates": [{"feature_id": "one_trade_per_session", "operator": "=", "value": True}]})
    assert rejected.status_code == 400


# ---------------------------------------------------------------------------
# 24-26. risk, fees unchanged vs the candidate routes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("risk,query", [
    ("fixed_300", {"risk_policy": "fixed", "risk_usd": "300"}),
    ({"type": "fixed", "risk_usd": 250}, {"risk_policy": "fixed", "risk_usd": "250"}),
    ({"type": "buffer_divisor", "divisor": 6, "floor_usd": 0}, {"risk_policy": "buffer_divisor", "divisor": "6", "floor_usd": "0"}),
    ("buffer_div3_floor300", {"risk_policy": "buffer_divisor", "divisor": "3", "floor_usd": "300"}),
])
def test_prop_risk_policies_behave_exactly_as_on_the_candidate_route(sim, risk, query):
    old = _json(sim["client"].get(f"{sim['candidate_api']}/prop-paths?{urlencode({'penalty_profile': 'zero', 'period_scope': 'all', **query})}"))
    new = _json(simulate(sim, mode="prop", period=period_of(sim["run"], "all"), risk_policy=risk, **zero_penalty()))
    assert new["summary"] == old["summary"] and new["paths"] == old["paths"] and new["risk_policy_label"] == old["risk_policy_label"]


@pytest.mark.parametrize("fee", ["zero_fee", "retail_standard", "prop_firm_standard"])
def test_fee_profiles_behave_exactly_as_on_the_candidate_route(sim, fee):
    old = _json(sim["client"].get(f"{sim['candidate_api']}/prop-paths?{urlencode({'penalty_profile': 'zero', 'fee_profile': fee, 'period_scope': 'all'})}"))
    new = _json(simulate(sim, mode="prop", period=period_of(sim["run"], "all"), execution_policy={"penalty_profile": "zero", "fee_profile": fee}))
    assert new["summary"] == old["summary"] and new["fee_profile"] == old["fee_profile"] == fee


def test_fee_profile_actually_changes_the_account(sim):
    cheap = _json(simulate(sim, mode="prop", execution_policy={"penalty_profile": "zero", "fee_profile": "zero_fee"}))
    dear = _json(simulate(sim, mode="prop", execution_policy={"penalty_profile": "zero", "fee_profile": "retail_standard"}))
    # Fees feed back into the buffer-based risk budget, so the direction of the mean is not fixed; the account itself must differ.
    assert cheap["summary"] != dear["summary"]
    assert cheap["summary"]["risk"]["median_buffer_at_first_floor_usd"] != dear["summary"]["risk"]["median_buffer_at_first_floor_usd"]
    assert cheap["simulation"]["simulation_id"] != dear["simulation"]["simulation_id"]


def test_fixed_dollar_strategy_budget_flows_to_the_shared_core(sim):
    data = _json(simulate(sim, mode="strategy", risk_policy={"type": "fixed", "risk_usd": 450}, **zero_penalty()))
    assert data["risk_budget_usd"] == 450.0 and data["simulation"]["risk_policy"]["parameters"] == {"risk_usd": 450.0}


# ---------------------------------------------------------------------------
# 29-33. all-paths default, sampling, zero-trade windows, deterministic order
# ---------------------------------------------------------------------------


def test_full_available_period_is_the_whole_market_data_coverage(sim):
    data = _json(simulate(sim, mode="strategy", **zero_penalty()))
    period = data["simulation"]["period"]
    assert period["mode"] == "full" and period["requested"] == {"start": None, "end": None}
    assert period["resolved"] == {"start": data["available_data_start"], "end": data["available_data_end"]}
    custom = _json(simulate(sim, mode="strategy", period="2017-01-01..2017-12-31", **zero_penalty()))
    assert custom["simulation"]["period"]["mode"] == "custom" and custom["period_scope"] == "custom"
    assert custom["eligible_start_count"] < data["eligible_start_count"]
    assert min(p["start_date"] for p in custom["paths"]) >= "2017-01-01" and max(p["end_date"] for p in custom["paths"]) <= "2018-01-01"


def test_all_eligible_paths_is_the_default_when_starts_are_unspecified(sim):
    for mode in ("strategy", "prop"):
        data = _json(simulate(sim, mode=mode, **zero_penalty()))
        assert data["selected_start_count"] == data["eligible_start_count"] == len(data["paths"]) > 250
        assert data["simulation"]["starts"] == {**data["simulation"]["starts"], "mode": "all", "requested_count": None}


@pytest.mark.parametrize("count", [50, 100, 250])
def test_sampled_paths_still_work_and_are_deterministic_subsets(sim, count):
    everything = _json(simulate(sim, mode="strategy", **zero_penalty()))
    sampled = _json(simulate(sim, mode="strategy", starts_mode="sample", starts_count=count, **zero_penalty()))
    again = _json(simulate(sim, mode="strategy", starts_mode="sample", starts_count=count, **zero_penalty()))
    assert sampled["selected_start_count"] == len(sampled["paths"]) == count and sampled["eligible_start_count"] == everything["eligible_start_count"]
    assert [p["start_date"] for p in sampled["paths"]] == [p["start_date"] for p in again["paths"]]
    assert {p["start_date"] for p in sampled["paths"]} <= {p["start_date"] for p in everything["paths"]}
    assert sampled["simulation"]["starts"]["mode"] == "sample" and sampled["simulation"]["starts"]["requested_count"] == count
    prop = _json(simulate(sim, mode="prop", starts_mode="sample", starts_count=count, **zero_penalty()))
    assert [p["start_date"] for p in prop["paths"]] == [p["start_date"] for p in sampled["paths"]]


def test_zero_trade_windows_are_included_and_counted(sim):
    data = _json(simulate(sim, mode="strategy", **zero_penalty()))
    assert data["summary"]["zero_trade_window_count"] > 0
    assert sum(1 for p in data["paths"] if p["trade_count"] == 0) == data["summary"]["zero_trade_window_count"]
    prop = _json(simulate(sim, mode="prop", **zero_penalty()))
    assert prop["summary"]["zero_trade_windows"] > 0


def test_paths_are_ordered_deterministically_by_start_date(sim):
    first = _json(simulate(sim, mode="strategy", **zero_penalty()))["paths"]
    second = _json(simulate(sim, mode="strategy", **zero_penalty()))["paths"]
    assert first == second
    assert [p["start_date"] for p in first] == sorted(p["start_date"] for p in first)
    assert [p["path_id"] for p in first] == list(range(1, len(first) + 1))
    prop = _json(simulate(sim, mode="prop", **zero_penalty()))["paths"]
    assert [p["start_date"] for p in prop] == [p["start_date"] for p in first]
    assert all(p["end_date"] > p["start_date"] for p in first)


def test_windows_are_fixed_30_calendar_days(sim):
    from datetime import date

    data = _json(simulate(sim, mode="strategy", **zero_penalty()))
    assert data["window_days"] == 30
    assert all((date.fromisoformat(p["end_date"]) - date.fromisoformat(p["start_date"])).days == 30 for p in data["paths"])


def test_the_simulation_id_is_reproducible_and_semantic(sim):
    a = _json(simulate(sim, mode="prop", **zero_penalty()))["simulation"]["simulation_id"]
    b = _json(simulate(sim, mode="prop", **zero_penalty()))["simulation"]["simulation_id"]
    c = _json(simulate(sim, mode="prop", rulebook="custom_100k", **zero_penalty()))["simulation"]["simulation_id"]
    renamed = _json(simulate(sim, mode="prop", risk_policy={"type": "buffer_divisor", "divisor": 3, "floor_usd": 300, "name": "other"},
                             **zero_penalty()))["simulation"]["simulation_id"]
    assert a == b == renamed and c != a


# ---------------------------------------------------------------------------
# 43. errors: user-invalid configuration is never a 500
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload,status,code", [
    ({"setup_definition_id": "SD-0000000000000000"}, 404, "setup_not_found"),
    ({"mode": "optimizer"}, 400, "invalid_request"),
    ({"risk_policy": {"type": "buffer_divisor", "divisor": 0, "floor_usd": 1}}, 400, "invalid_request"),
    ({"risk_policy": "RP-nope"}, 400, "invalid_request"),
    ({"mode": "strategy", "risk_policy": "buffer_div3_floor300"}, 400, "invalid_request"),
    ({"mode": "prop", "rulebook": {"starting_balance_usd": 50000, "profit_target_usd": 3000, "max_loss_usd": 90000}}, 400, "invalid_request"),
    ({"mode": "prop", "rulebook": "official_topstep"}, 400, "invalid_request"),
    ({"execution_policy": {"break_even_trigger_r": 3.0}}, 400, "invalid_request"),
    ({"execution_policy": {"direction": "inverse"}}, 400, "invalid_request"),
    ({"starts_mode": "sample", "starts_count": 10_000_000}, 400, "invalid_request"),
    ({"mode": "prop"}, 409, "replay_coverage_missing"),                       # moderate penalty results are not stored in this fixture
    ({"period": "2022-12-20..2022-12-31"}, 422, "no_eligible_starts"),
    ({"replay_policy": {"target_r": 7.0}}, 409, "replay_coverage_missing"),
    ({"execution_policy": {"direction": "reverse"}}, 409, "replay_coverage_missing"),
    ({"execution_policy": {"break_even_trigger_r": 1.0}}, 409, "replay_coverage_missing"),
])
def test_invalid_configuration_returns_a_clear_error_not_a_500(sim, payload, status, code):
    body = {"setup_definition_id": sim["setup_id"], **payload}
    response = sim["client"].post("/api/simulations", json=body)
    assert response.status_code == status, response.get_data(as_text=True)
    assert response.get_json()["code"] == code and response.get_json()["error"]


def test_missing_replay_coverage_is_explicit_and_not_silently_excluded(sim):
    response = sim["client"].post("/api/simulations", json={
        "setup_definition_id": sim["setup_id"], "execution_policy": {"direction": "reverse", "break_even_trigger_r": 1.0}})
    coverage = response.get_json()["replay_coverage"]
    assert response.status_code == 409 and coverage["status"] == "missing"
    layer = coverage["layers"][0]
    assert layer["table"] == "managed_fixed_r_results" and layer["covered"] == 0 and layer["missing"] == layer["matched"] > 0
    assert layer["missing_sample"] and "not re-run" in coverage["message"]


def test_partial_replay_coverage_is_reported_on_a_successful_simulation(sim):
    ids = [r[0] for r in sim["con"].execute("SELECT setup_id FROM fixed_r_results WHERE target_r = 2.0 ORDER BY setup_id").fetchall()]
    from src.research.setup_matches import resolve_setup_matches

    matched = resolve_setup_matches(sim["con"], sim["setup_id"]).opportunity_ids
    victims = matched[:3]
    sim["con"].execute("DELETE FROM fixed_r_results WHERE setup_id IN (SELECT unnest(?))", [victims])
    data = _json(simulate(sim, mode="strategy", **zero_penalty()))
    layer = data["replay_coverage"]["layers"][0]
    assert data["replay_coverage"]["status"] == "partial" and layer["missing"] == 3 and layer["covered"] == len(matched) - 3
    assert set(layer["missing_sample"]) == set(victims) and data["layers"]["replay_covered"] == len(matched) - 3
    assert ids  # sanity: the table was populated before the deletion


@pytest.mark.parametrize("direction", ["original", "reverse"])
def test_prop_break_even_reports_the_unsupported_lens_notice_for_both_directions(sim, direction):
    data = _json(simulate(sim, mode="prop", execution_policy={"direction": direction, "break_even_trigger_r": 1.0}))
    assert data["prop_supported"] is False and "break-even" in data["prop_notice"] and data["summary"] is None
    assert data["replay_coverage"]["status"] == "not_applicable"


def test_prop_reverse_runs_where_reverse_replay_is_stored_and_is_a_409_where_it_is_not(sim):
    missing = simulate(sim, mode="prop", **zero_penalty(direction="reverse"))
    assert missing.status_code == 409 and missing.get_json()["code"] == "replay_coverage_missing"
    assert missing.get_json()["replay_coverage"]["layers"][0]["table"] == "reverse_fixed_r_results"
    add_reverse_results(sim["con"], profiles=("moderate",))
    data = _json(simulate(sim, mode="prop", **zero_penalty(direction="reverse")))
    assert data["prop_supported"] is True and data["direction_mode"] == "reverse" and data["summary"]["evaluations"] > 0
    assert data["simulation"]["execution_policy"]["lens_label"] == "Reverse · unmanaged"
    penalised = _json(simulate(sim, mode="prop", execution_policy={"direction": "reverse", "penalty_profile": "moderate"}))
    assert penalised["penalty_profile"] == "moderate"
    heavy = simulate(sim, mode="prop", execution_policy={"direction": "reverse", "penalty_profile": "heavy"})
    assert heavy.status_code == 409 and "build-reverse-execution" in heavy.get_json()["error"]


def test_prop_reverse_has_a_different_simulation_identity_from_original(sim):
    add_reverse_results(sim["con"], profiles=())
    original = _json(simulate(sim, mode="prop", **zero_penalty()))["simulation"]["simulation_id"]
    reverse = _json(simulate(sim, mode="prop", **zero_penalty(direction="reverse")))["simulation"]["simulation_id"]
    assert original != reverse


def test_unsupported_universe_is_a_clear_error(sim):
    from src.research.setup_definitions import SETUP_DEFINITIONS_TABLE

    sim["con"].execute(f"UPDATE {SETUP_DEFINITIONS_TABLE} SET opportunity_universe = 'other_source_v2' WHERE setup_definition_id = ?", [sim["setup_id"]])
    response = sim["client"].post("/api/simulations", json={"setup_definition_id": sim["setup_id"]})
    assert response.status_code == 400 and "unavailable" in response.get_json()["error"]


# ---------------------------------------------------------------------------
# 19. data reuse and database safety
# ---------------------------------------------------------------------------


def test_simulation_recomputes_nothing_and_writes_nothing(sim):
    # ``no_replay`` makes every replay entry point raise and the bar views read only coverage; reaching here at all
    # shows no replay, detection or feature build ran.  Nothing historical may change.
    before = {t: sim["con"].execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in PROTECTED}
    for mode in ("strategy", "prop"):
        _json(simulate(sim, mode=mode, trading_policy={"one_trade_per_session": True}, compare_accounts=(mode == "prop"), **zero_penalty()))
    sim["client"].get("/api/simulations/options")
    sim["client"].get("/api/risk-policies")
    assert {t: sim["con"].execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in PROTECTED} == before


# ---------------------------------------------------------------------------
# 34-37. exact candidate IDs
# ---------------------------------------------------------------------------


def _prefix_of(sim, size):
    ids = [r[0] for r in sim["con"].execute("SELECT candidate_id FROM combination_results WHERE run_id = ?", [sim["run_id"]]).fetchall()]
    prefix = sim["candidate_id"][:size]
    return prefix, sum(1 for cid in ids if cid.startswith(prefix))


def test_actions_on_a_candidate_require_the_exact_authoritative_id(sim):
    prefix, matching = _prefix_of(sim, 3)                                  # "C" + two hex chars: many candidates share it
    assert matching > 1
    base = f"/api/research/combinations/runs/{sim['run_id']}/candidates"
    for response in (
        sim["client"].post(f"{base}/{prefix}/promote", json={"name": "Wrong"}),
        sim["client"].get(f"{base}/{prefix}/setup-definition"),
        sim["client"].get(f"{base}/{prefix}"),
    ):
        body = response.get_json()
        assert response.status_code == 400 and body["code"] == "exact_candidate_id_required", body
        assert body["prefix_match_count"] == matching and prefix in body["error"]
    assert sim["con"].execute("SELECT count(*) FROM setup_definitions_v2 WHERE name = 'Wrong'").fetchone()[0] == 0


def test_an_unknown_candidate_is_not_found_and_the_exact_id_is_accepted(sim):
    base = f"/api/research/combinations/runs/{sim['run_id']}/candidates"
    missing = sim["client"].post(f"{base}/Cdoesnotexist1/promote", json={})
    assert missing.status_code == 404 and missing.get_json()["code"] == "candidate_not_found"
    exact = sim["client"].get(f"{base}/{sim['candidate_id']}/setup-definition")
    assert exact.status_code == 200 and exact.get_json()["saved"] is True


def test_partial_text_still_finds_candidates_through_search(sim):
    prefix, matching = _prefix_of(sim, 3)
    found = _json(sim["client"].get(f"/api/research/combinations/runs/{sim['run_id']}/candidates?view=all&q={prefix}&limit=500"))
    assert found["matching"] >= 1 and any(row["candidate_id"].startswith(prefix) for row in found["rows"])


def test_candidate_expansion_reports_whether_it_is_already_saved_and_where_to_simulate(sim):
    base = f"/api/research/combinations/runs/{sim['run_id']}/candidates/{sim['candidate_id']}"
    expanded = _json(sim["client"].get(f"{base}/setup-definition"))
    assert expanded["id"] == sim["setup_id"] and expanded["saved"] is True and expanded["saved_name"] == "Promoted"
    assert expanded["simulate_url"] == f"/simulate?setup={sim['setup_id']}"
    assert expanded["detail_url"] == f"/strategies/setups/{sim['setup_id']}"
    promoted = _json(sim["client"].post(f"{base}/promote", json={"name": "Ignored second name"}))
    assert promoted["setup_definition"]["name"] == "Promoted"                # the first immutable record wins
    assert promoted["simulate_url"] == expanded["simulate_url"]
    # A promoted candidate includes the full setup: origin gates + its searched predicates.
    ids = {p["feature_id"] for p in expanded["predicates"]}
    assert {"origin.signal_event", "origin.positive_structural_risk"} <= ids
    assert len(expanded["predicates"]) == expanded["provenance"]["base_predicate_count"] + expanded["provenance"]["candidate_added_predicate_count"]


def test_candidate_metrics_are_unchanged_by_the_refactor(sim):
    # The candidate route is now an adapter over the shared core; its numbers must still be self-consistent.
    data = _json(sim["client"].get(f"{sim['candidate_api']}/start-paths?penalty_profile=zero&period_scope=all"))
    assert data["candidate_id"] == sim["candidate_id"] and data["run_id"] == sim["run_id"]
    assert data["summary"]["selected_start_count"] == len(data["paths"]) == data["eligible_start_count"]
    assert data["decided_trade_count"] + data["excluded_trade_count"] == data["raw_setup_count"]
    assert "trading_policy_skipped_count" not in data and "simulation" not in data        # candidate payload shape is untouched


# ---------------------------------------------------------------------------
# 1-9. Setup Library backend
# ---------------------------------------------------------------------------


def _create(sim, name, predicates):
    return sim["client"].post("/api/strategies/setups", json={"name": name, "predicates": predicates})


ES_BUYS = [{"feature_id": "instrument", "operator": "=", "value": "ES"},
           {"feature_id": "side", "operator": "=", "value": "buy"}]


def test_create_a_setup_and_see_its_raw_match_count_and_deployability(sim):
    created = _create(sim, "ES buys", ES_BUYS)
    assert created.status_code == 201
    setup = created.get_json()
    assert setup["deployability"] == "MANUAL" and setup["opportunity_universe"]["id"] == "canonical_setups_v1"
    detail = _json(sim["client"].get(f"/api/strategies/setups/{setup['id']}"))
    expected = sim["con"].execute("SELECT count(*) FROM setups_sequenced WHERE instrument = 'ES' AND side = 'buy'").fetchone()[0]
    assert detail["match_summary"]["count"] == expected > 0
    library = _json(sim["client"].get("/api/strategies/setups?include_match_counts=1"))["definitions"]
    assert {d["id"]: d["match_count"] for d in library}[setup["id"]] == expected
    assert all("match_count" not in d for d in _json(sim["client"].get("/api/strategies/setups"))["definitions"])


def test_browse_matches_pages_the_chronological_match_set(sim):
    setup = _create(sim, "ES buys", ES_BUYS).get_json()
    page = _json(sim["client"].get(f"/api/strategies/setups/{setup['id']}/matches?limit=5&offset=0"))
    assert len(page["rows"]) == 5 and page["has_more"] and page["total"] > 5
    sessions = [r["session_date"] for r in page["rows"]]
    assert sessions == sorted(sessions)
    nxt = _json(sim["client"].get(f"/api/strategies/setups/{setup['id']}/matches?limit=5&offset=5"))
    assert not ({r["opportunity_id"] for r in page["rows"]} & {r["opportunity_id"] for r in nxt["rows"]})


def test_cloning_is_a_draft_that_leaves_the_source_immutable(sim):
    source = _create(sim, "ES buys", ES_BUYS).get_json()
    sim["client"].get("/api/strategies/setups")                 # the version-controlled Current setup is saved on first access
    before = sim["con"].execute("SELECT count(*) FROM setup_definitions_v2").fetchone()[0]
    clone = _json(sim["client"].post(f"/api/strategies/setups/{source['id']}/clone", json={}))
    assert clone["draft"]["name"] == "Copy of ES buys" and clone["draft"]["id"] == source["id"]    # same semantics -> same ID
    assert clone["draft"]["provenance"] == {"kind": "clone", "source_setup_definition_id": source["id"]}
    assert sim["con"].execute("SELECT count(*) FROM setup_definitions_v2").fetchone()[0] == before          # nothing saved yet
    assert _json(sim["client"].get(f"/api/strategies/setups/{source['id']}"))["name"] == "ES buys"


def test_an_edited_clone_gets_its_own_semantic_identity_when_saved(sim):
    from src.research.setup_definitions import Predicate, SetupDefinition

    source = _create(sim, "ES buys", ES_BUYS).get_json()
    edited = [ES_BUYS[0], {"feature_id": "side", "operator": "=", "value": "sell"}]
    draft = _json(sim["client"].post(f"/api/strategies/setups/{source['id']}/clone", json={"name": "ES sells", "predicates": edited}))["draft"]
    saved = _create(sim, draft["name"], draft["predicates"])
    manual = SetupDefinition.build(name="anything", predicates=[Predicate("instrument", "=", "ES"), Predicate("side", "=", "sell")])
    assert saved.status_code == 201 and saved.get_json()["id"] == manual.id != source["id"]
    assert _json(sim["client"].get(f"/api/strategies/setups/{source['id']}"))["predicates"][0]["feature_id"] == "instrument"
    assert saved.get_json()["deployability"] == source["deployability"] == "MANUAL"


def test_a_saved_clone_provenance_is_recorded_and_the_source_name_never_changes(sim):
    source = _create(sim, "ES buys", ES_BUYS).get_json()
    again = _create(sim, "Renamed attempt", list(reversed(ES_BUYS))).get_json()
    assert again["id"] == source["id"] and again["name"] == "ES buys"


def test_every_saved_setup_links_to_the_generic_simulation_page(sim):
    setup = _create(sim, "ES buys", ES_BUYS).get_json()
    handoff = _json(sim["client"].get(f"/api/strategies/setups/{setup['id']}/simulation-handoff"))
    assert handoff["simulate_url"] == f"/simulate?setup={setup['id']}" and handoff["source_candidate"] is None
    promoted = _json(sim["client"].get(f"/api/strategies/setups/{sim['setup_id']}/simulation-handoff"))
    assert promoted["simulate_url"].startswith("/simulate?setup=")
    assert promoted["source_candidate"]["candidate_id"] == sim["candidate_id"]
    assert "limitation" not in handoff and "strategy_paths" not in promoted
    page = sim["client"].get(handoff["simulate_url"])
    assert page.status_code == 200 and b"Run Simulation" in page.data and setup["id"].encode() in page.data


# ---------------------------------------------------------------------------
# Risk policy API (47-48 backend half)
# ---------------------------------------------------------------------------


def test_risk_policy_api_lists_creates_clones_and_never_mutates(sim):
    client = sim["client"]
    listing = _json(client.get("/api/risk-policies"))
    assert [p["name"] for p in listing["policies"][:2]] == ["Current · Buffer / 3 · $300 floor", "Fixed $300"]
    assert {t["id"] for t in listing["types"]} == {"fixed", "buffer_divisor"}
    created = client.post("/api/risk-policies", json={"name": "Buffer / 6 · no floor", "type": "buffer_divisor", "parameters": {"divisor": 6, "floor_usd": 0}})
    assert created.status_code == 201 and created.get_json()["immutable"] is True
    policy = created.get_json()
    again = client.post("/api/risk-policies", json={"name": "Another name", "type": "buffer_divisor", "divisor": 6, "floor_usd": 0})
    assert again.status_code == 200 and again.get_json()["name"] == "Buffer / 6 · no floor" and again.get_json()["already_saved"] is True
    clone = _json(client.post(f"/api/risk-policies/{policy['id']}/clone", json={"name": "Buffer / 4", "parameters": {"divisor": 4, "floor_usd": 0}}))
    assert clone["draft"]["id"] != policy["id"] and clone["source_id"] == policy["id"]
    assert client.get(f"/api/risk-policies/{clone['draft']['id']}").status_code == 404           # a draft is not saved
    assert _json(client.get(f"/api/risk-policies/{policy['id']}"))["parameters"] == {"divisor": 6.0, "floor_usd": 0.0}
    selectable = _json(simulate(sim, mode="prop", risk_policy=policy["id"], **zero_penalty()))
    assert selectable["simulation"]["risk_policy"]["id"] == policy["id"] and selectable["risk_policy_label"] == "Remaining buffer / 6, $0 floor"


@pytest.mark.parametrize("body", [
    {"name": "x", "type": "buffer_divisor", "parameters": {"divisor": 0, "floor_usd": 100}},
    {"name": "x", "type": "buffer_divisor", "parameters": {"divisor": 3, "floor_usd": -5}},
    {"name": "x", "type": "fixed", "parameters": {"risk_usd": 0}},
    {"name": "", "type": "fixed", "parameters": {"risk_usd": 300}},
    {"name": "x", "type": "kelly", "parameters": {}},
])
def test_invalid_risk_policies_are_rejected_with_a_message(sim, body):
    response = sim["client"].post("/api/risk-policies", json=body)
    assert response.status_code == 400 and response.get_json()["error"]


def test_unknown_risk_policy_is_a_404(sim):
    assert sim["client"].get("/api/risk-policies/RP-nope").status_code == 404
    assert sim["client"].post("/api/risk-policies/RP-nope/clone", json={}).status_code == 404


# ---------------------------------------------------------------------------
# Editable Prop rulebooks: a run carries the FULL values, never a reference to a template or a saved rulebook
# ---------------------------------------------------------------------------

INLINE_RULEBOOK = {
    "rulebook_id": "custom", "display_name": "Custom 50K · Modified", "starting_balance_usd": 50000, "profit_target_usd": 3500,
    "max_loss_usd": 2250, "trailing_mode": "eod", "trailing_lock_threshold_usd": 50500, "daily_loss_limit_usd": 1200,
    "minimum_trading_days": 3,
}


def test_an_inline_custom_rulebook_runs_without_being_saved_and_its_full_values_are_the_request(sim):
    from src.research.prop_rulebooks import RULEBOOK_TABLE
    from src.research.store_utils import table_exists

    data = _json(simulate(sim, mode="prop", rulebook=INLINE_RULEBOOK, **zero_penalty()))
    used = data["simulation"]["rulebook"]
    assert (used["starting_balance_usd"], used["profit_target_usd"], used["max_loss_usd"]) == (50000.0, 3500.0, 2250.0)
    assert used["trailing_mode"] == "eod" and used["trailing_lock_threshold_usd"] == 50500.0
    assert used["daily_loss_limit_usd"] == 1200.0 and used["minimum_trading_days"] == 3
    assert data["rulebook"]["display_name"] == "Custom 50K · Modified" and used["is_official"] is False
    assert not table_exists(sim["con"], RULEBOOK_TABLE)                         # running never requires saving


def test_dll_on_off_and_a_null_trail_lock_round_trip_through_the_simulation_request(sim):
    on = _json(simulate(sim, mode="prop", rulebook=INLINE_RULEBOOK, **zero_penalty()))["simulation"]
    off_body = {**INLINE_RULEBOOK, "daily_loss_limit_usd": None, "trailing_lock_threshold_usd": None}
    off = _json(simulate(sim, mode="prop", rulebook=off_body, **zero_penalty()))["simulation"]

    assert on["rulebook"]["daily_loss_limit_usd"] == 1200.0 and off["rulebook"]["daily_loss_limit_usd"] is None
    assert on["rulebook"]["trailing_lock_threshold_usd"] == 50500.0 and off["rulebook"]["trailing_lock_threshold_usd"] is None
    assert on["simulation_id"] != off["simulation_id"]
    zero_lock = simulate(sim, mode="prop", rulebook={**INLINE_RULEBOOK, "trailing_lock_threshold_usd": 0}, **zero_penalty())
    assert zero_lock.status_code == 400                                          # 0 is not "none": it is below the initial threshold


def test_simulation_identity_follows_the_rule_values_not_the_template_id_or_display_name(sim):
    a = _json(simulate(sim, mode="prop", rulebook=INLINE_RULEBOOK, **zero_penalty()))["simulation"]["simulation_id"]
    renamed = {**INLINE_RULEBOOK, "rulebook_id": "PR-0123456789abcdef", "display_name": "Anything at all"}
    b = _json(simulate(sim, mode="prop", rulebook=renamed, **zero_penalty()))["simulation"]["simulation_id"]
    changed = _json(simulate(sim, mode="prop", rulebook={**INLINE_RULEBOOK, "max_loss_usd": 2000}, **zero_penalty()))["simulation"]["simulation_id"]
    assert a == b and changed != a


def test_a_template_equivalent_inline_rulebook_equals_the_template_request(sim):
    template = _json(simulate(sim, mode="prop", rulebook="custom_50k", **zero_penalty()))["simulation"]["simulation_id"]
    inline = {"rulebook_id": "custom", "display_name": "x", "starting_balance_usd": 50000, "profit_target_usd": 3000,
              "max_loss_usd": 2000, "trailing_mode": "eod", "trailing_lock_threshold_usd": 50000, "daily_loss_limit_usd": None,
              "minimum_trading_days": 0}
    assert _json(simulate(sim, mode="prop", rulebook=inline, **zero_penalty()))["simulation"]["simulation_id"] == template
