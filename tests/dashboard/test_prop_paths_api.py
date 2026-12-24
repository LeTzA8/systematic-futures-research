"""Prop Evaluation API: shared 30-day window universe, lens support, validation, determinism and
exact reuse of the authoritative execution engine.

These run on the synthetic research database (tests/combination_fixtures.py) with exit prices
and bar coverage filled in.
"""

from __future__ import annotations

from datetime import date
from urllib.parse import urlencode

import duckdb
import pandas as pd
import pytest

import src.dashboard.app as dashboard_app
from src.replay.execution_analysis import execution_trade_rows, slipped_trade_dollars
from src.replay.fees import get_fee_profile
from src.replay.position_sizing import size_position
from src.research import combination_store as store
from src.research.prop_simulator import (
    PROP_UNSUPPORTED_LENS_NOTICE,
    cme_session_date,
    load_prop_trades,
)
from tests.combination_fixtures import add_reverse_results

SMALL = {"discovery_end": "2018-12-31", "min_total": 30, "min_decided": 30, "min_retained_pct": 1.0, "top_k": 10}


def _json(response):
    text = response.get_data(as_text=True)
    assert "NaN" not in text and "Infinity" not in text
    return response.get_json()


@pytest.fixture
def api(combination_rows, combination_db, no_replay, monkeypatch):
    con = combination_db(combination_rows)
    # Dollar P&L needs exit prices, and the window calendar needs market-data coverage.
    con.execute("UPDATE fixed_r_results SET exit_price = CASE outcome WHEN 'WIN' THEN 110.0 WHEN 'LOSS' THEN 95.0 END")
    con.execute("DROP VIEW bars_1m")
    con.execute(
        "CREATE TABLE bars_1m AS SELECT gs AS ts_event FROM "
        "generate_series(TIMESTAMPTZ '2012-01-01 23:00:00+00', TIMESTAMPTZ '2022-12-31 23:00:00+00', INTERVAL 1 DAY) AS t(gs)"
    )
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        run = _json(client.post("/api/research/combinations/run", json={"target_r": 2.0, **SMALL}))
        cid = _json(client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates"))["rows"][0]["candidate_id"]
        yield client, con, f"/api/research/combinations/runs/{run['run_id']}/candidates/{cid}"


def _prop(client, base, **params):
    params = {"penalty_profile": "zero", **params}
    return client.get(f"{base}/prop-paths?{urlencode(params)}")


# ---------------------------------------------------------------------------
# Same window universe as Strategy mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("paths", ["all", "250", "100", "50", "37"])
@pytest.mark.parametrize("period", ["confirmation", "all"])
def test_prop_uses_the_strategy_start_universe_and_deterministic_sampling(api, paths, period):
    client, _, base = api
    strategy_response = client.get(f"{base}/start-paths?{urlencode({'paths': paths, 'period_scope': period})}")
    prop_response = _prop(client, base, paths=paths, period_scope=period)
    if strategy_response.status_code == 400:
        # More starts requested than are eligible: both analyses refuse identically.
        assert prop_response.status_code == 400
        assert prop_response.get_json()["error"] == strategy_response.get_json()["error"]
        return
    strategy, served = _json(strategy_response), _json(prop_response)
    assert served["prop_supported"] is True
    assert served["eligible_start_count"] == strategy["eligible_start_count"]
    assert served["selected_start_count"] == strategy["selected_start_count"]
    assert [p["start_date"] for p in served["paths"]] == [p["start_date"] for p in strategy["paths"]]
    assert served["window_days"] == 30 and served["available_data_start"] == strategy["available_data_start"]
    for row in served["paths"]:
        start, end = date.fromisoformat(row["start_date"]), date.fromisoformat(row["end_date"])
        assert (end - start).days == 29                                         # [D, D + 30 days)
        assert date.fromisoformat(strategy["available_data_start"]) <= start and end <= date.fromisoformat(strategy["available_data_end"])


def test_prop_start_windows_are_independent_of_candidate_trades_and_keep_zero_trade_windows(api):
    client, _, base = api
    strategy = _json(client.get(f"{base}/start-paths?period_scope=all"))
    served = _json(_prop(client, base, period_scope="all"))
    zero_prop = sum(1 for p in served["paths"] if p["trades_taken"] + p["trades_skipped"] == 0)
    assert zero_prop == served["summary"]["zero_trade_windows"] > 0
    # Strategy paths only count decided (WIN/LOSS) trades; the account also trades AMBIGUOUS / NO_EXIT
    # setups (zero P&L, fees charged, as in Candidate Execution), so it can only have fewer empty windows.
    assert zero_prop <= strategy["summary"]["zero_trade_window_count"]
    assert all(p["outcome"] == "EXPIRED" and p["terminal_pnl"] == 0 for p in served["paths"]
               if p["trades_taken"] + p["trades_skipped"] == 0)


def test_confirmation_windows_never_leak_outside_the_confirmation_period(api):
    client, _, base = api
    run = _json(client.get(base.rsplit("/candidates/", 1)[0]))
    served = _json(_prop(client, base, period_scope="confirmation"))
    assert served["paths"] and min(p["start_date"] for p in served["paths"]) >= run["confirmation_start"]
    assert max(p["end_date"] for p in served["paths"]) <= run["confirmation_end"]


def test_outcomes_partition_every_evaluation_and_percentages_sum_to_100(api):
    client, _, base = api
    served = _json(_prop(client, base))
    summary = served["summary"]
    assert sum(summary["counts"].values()) == summary["evaluations"] == served["selected_start_count"]
    assert sum(summary["pct"].values()) == pytest.approx(100.0, abs=0.05)
    assert {p["outcome"] for p in served["paths"]} <= {"PASSED", "FAILED", "EXPIRED"}
    assert summary["mode"]["count"] == max(summary["counts"].values())
    assert "not a probability" in summary["pct_note"]


# ---------------------------------------------------------------------------
# Lens support, validation, determinism, read-only
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lens", [{"be": "1.0"}, {"direction": "reverse", "be": "1.0"}])
def test_prop_is_explicitly_unavailable_for_break_even(api, lens):
    client, _, base = api
    served = _json(_prop(client, base, **lens))
    assert served["prop_supported"] is False and served["prop_notice"] == PROP_UNSUPPORTED_LENS_NOTICE
    assert served["summary"] is None and served["paths"] == []


def test_candidate_prop_reverse_without_stored_reverse_replay_is_an_explicit_409(api):
    client, _, base = api
    response = _prop(client, base, direction="reverse")
    assert response.status_code == 409
    payload = response.get_json()
    assert payload["code"] == "replay_coverage_missing" and payload["direction_mode"] == "reverse"
    assert payload["table"] == "reverse_fixed_r_results"        # never a silent fall back to Original outcomes


def test_candidate_prop_reverse_runs_on_the_stored_reverse_replay(api):
    client, con, base = api
    add_reverse_results(con, profiles=("moderate",))
    reverse = _json(_prop(client, base, direction="reverse"))
    original = _json(_prop(client, base))
    assert reverse["prop_supported"] is True and reverse["direction_mode"] == "reverse" and reverse["summary"]
    assert [p["start_date"] for p in reverse["paths"]] == [p["start_date"] for p in original["paths"]]
    # a penalised Reverse account needs the Reverse penalty table; Original's moderate rows are not stored here either
    moderate = _prop(client, base, direction="reverse", penalty_profile="moderate")
    assert moderate.status_code == 200 and moderate.get_json()["penalty_profile"] == "moderate"
    missing = _prop(client, base, direction="reverse", penalty_profile="heavy")
    assert missing.status_code == 409 and "build-reverse-execution" in missing.get_json()["error"]


@pytest.mark.parametrize("params,message", [
    ({"divisor": "0"}, "divisor"),
    ({"floor_usd": "-5"}, "floor"),
    ({"risk_policy": "fixed", "risk_usd": "0"}, "risk_usd"),
    ({"max_loss_usd": "60000"}, "max_loss_usd"),
    ({"profit_target_usd": "0"}, "profit_target_usd"),
    ({"trailing_mode": "intraday"}, "Unsupported trailing mode"),
    ({"trailing_mode": "static", "trailing_lock_usd": "50000"}, "trailing"),
    ({"daily_loss_limit_usd": "-1"}, "daily_loss_limit_usd"),
    ({"paths": "0"}, "requested_paths"),
    ({"period": "later"}, "period"),
])
def test_invalid_configuration_is_rejected_with_400(api, params, message):
    client, _, base = api
    response = _prop(client, base, **params)
    assert response.status_code == 400 and message in response.get_json()["error"]


def test_unknown_run_and_unavailable_penalty_profile_report_cleanly(api):
    client, _, base = api
    assert client.get("/api/research/combinations/runs/CR-missing/candidates/C1/prop-paths").status_code == 404
    response = _prop(client, base, penalty_profile="heavy")                      # slipped table is empty here
    assert response.status_code == 400 and "slipped" in response.get_json()["error"].lower()


def test_same_inputs_give_identical_output_and_a_different_risk_rule_gives_a_different_result(api):
    client, _, base = api
    first, second = _json(_prop(client, base)), _json(_prop(client, base))
    assert first == second
    fixed = _json(_prop(client, base, risk_policy="fixed", risk_usd="300"))
    assert fixed["risk_policy"] == {"policy": "fixed", "risk_usd": 300.0}
    assert fixed["summary"]["risk"]["median"] == 300 and first["summary"]["risk"]["median"] != 300


def test_account_comparison_uses_complete_rulebooks_for_each_size(api):
    client, _, base = api
    served = _json(_prop(client, base, compare="accounts"))
    comparison = served["comparison"]
    assert [c["rulebook"]["rulebook_id"] for c in comparison] == ["custom_50k", "custom_100k", "custom_150k"]
    for item in comparison:
        rb = item["rulebook"]
        assert rb["profit_target_usd"] > 0 and rb["max_loss_usd"] > 0 and rb["trailing_mode"] == "eod"
        assert sum(item["summary"]["counts"].values()) == served["selected_start_count"]
    assert comparison[0]["summary"]["counts"] == served["summary"]["counts"]    # default rulebook is the 50K preset


def test_path_detail_returns_the_trade_by_trade_trajectory(api):
    client, _, base = api
    served = _json(_prop(client, base, period_scope="all"))
    traded = next(p for p in served["paths"] if p["trades_taken"] > 0)
    detail = _json(_prop(client, base, period_scope="all", start_date=traded["start_date"]))["detail"]
    assert detail["start_date"] == traded["start_date"] and detail["outcome"] == traded["outcome"]
    settled = [t for t in detail["trades"] if t["status"] == "SETTLED"]
    assert len(settled) == traded["trades_settled"]
    first = detail["trades"][0]
    for key in ("order_ts", "setup_id", "instrument", "balance_before", "threshold_before", "buffer_before",
                "risk_budget_usd", "stop_ticks", "contracts", "fee_usd", "gross_r", "net_pnl_usd", "balance_after",
                "buffer_after", "state_after"):
        assert key in first
    assert detail["curve"][0] == [0, 50_000.0]
    bad = _prop(client, base, period_scope="all", start_date="1999-01-01")
    assert bad.status_code == 400 and "eligible" in bad.get_json()["error"]


def test_prop_endpoints_are_read_only(api):
    client, con, base = api
    tables = ["setups", "fixed_r_results", "setup_features"]
    before = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables}
    _prop(client, base, compare="accounts")
    client.get("/api/research/prop/presets")
    assert {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in tables} == before


def test_presets_endpoint_lists_editable_rulebooks_and_the_current_risk_preset(api):
    client, _, _ = api
    presets = _json(client.get("/api/research/prop/presets"))
    assert [r["rulebook_id"] for r in presets["rulebooks"]] == ["custom_50k", "custom_100k", "custom_150k"]
    assert all(r["is_official"] is False for r in presets["rulebooks"])
    current = next(p for p in presets["risk_policies"] if p["id"] == presets["default_risk_policy"])
    assert (current["divisor"], current["floor_usd"]) == (4.0, 200.0) and "Buffer / 4" in current["label"]
    assert {m["id"] for m in presets["trailing_modes"]} == {"static", "eod", "realized"}
    assert "intraday" in presets["unsupported_trailing_modes"]


# ---------------------------------------------------------------------------
# Strategy path summary exposes the new mode statistics
# ---------------------------------------------------------------------------


def test_strategy_paths_summary_exposes_modal_outcome_and_exact_modes(api):
    client, _, base = api
    summary = _json(client.get(f"{base}/start-paths?period_scope=all"))["summary"]
    assert summary["modal_outcome"]["values"][0] in {"profitable", "breakeven", "losing"}
    assert summary["modal_outcome"]["total"] == summary["selected_start_count"]
    assert summary["zero_trade_window_count"] > 0                               # still reported next to the mode
    assert "modal_gross_terminal_r" in summary and "modal_net_terminal_r" in summary
