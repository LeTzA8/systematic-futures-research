"""The Research run and result APIs describe what was FROZEN with a run, never what the defaults are today.

Runs here are hand-built stored records (see ``tests/research_v2_run_fixtures.py``) written through the real store, so the
routes read exactly what a finished search leaves behind.
"""

from __future__ import annotations

import duckdb
import pytest

import src.dashboard.app as dashboard_app
from src.research import research_v2_config as config_module
from src.research.research_v2_config import ResearchV2Config, parse_config
from src.research.research_v2_summary import NOT_RECORDED
from tests.research_v2_run_fixtures import store_run

CUSTOM = parse_config({
    "target_r": 3.0, "directions": ["reverse"], "min_support": 120, "penalty_profile": "heavy", "one_trade_per_session": True,
    "risk": {"fixed": [150, 250], "buffer": {"divisors": [2.5, 4], "floors": [50, 275]}},
    "rulebook": {"rulebook_id": "custom", "display_name": "Custom 100K · Modified", "starting_balance_usd": 100000, "profit_target_usd": 6500,
                 "max_loss_usd": 3500, "trailing_mode": "eod", "trailing_lock_threshold_usd": 100000, "daily_loss_limit_usd": 1800,
                 "minimum_trading_days": 5},
})


@pytest.fixture
def api(monkeypatch):
    con = duckdb.connect(":memory:")
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        yield client, con
    con.close()


def run_summary(client, run_id: str) -> dict:
    response = client.get(f"/api/research/v2/runs/{run_id}")
    assert response.status_code == 200
    return response.get_json()["frozen_summary"]


def shown(summary: dict) -> dict[str, str]:
    return {row["label"]: row["value"] for row in summary["conditions"]}


def test_a_default_run_reports_the_default_risk_grid(api):
    client, con = api
    store_run(con, ResearchV2Config(), run_id="RV2-default", policy_indexes=(0, 12))
    summary = run_summary(client, "RV2-default")
    assert summary["risk_search"] == {
        "recorded": True, "fixed_usd": ["$100", "$200", "$300", "$400", "$500"], "divisors": ["2", "3", "4", "5", "6"],
        "floors_usd": ["$100", "$200", "$300", "$400"], "policy_count": 25,
    }
    assert shown(summary)["Direction search"] == "Both"


def test_a_custom_run_reports_its_own_grid_and_its_own_account_and_trading_conditions(api):
    client, con = api
    store_run(con, CUSTOM, run_id="RV2-custom")
    summary = run_summary(client, "RV2-custom")
    assert summary["risk_search"] == {
        "recorded": True, "fixed_usd": ["$150", "$250"], "divisors": ["2.5", "4"], "floors_usd": ["$50", "$275"], "policy_count": 6,
    }
    values = shown(summary)
    assert values["Direction search"] == "Reverse" and values["Target R"] == "+3R" and values["Prop rulebook"] == "Custom 100K · Modified"
    assert values["Starting balance"] == "$100,000" and values["Profit target"] == "$6,500"
    assert values["MLL / max loss"] == "$3,500 (EOD trailing, locks at $100,000)"
    assert values["DLL"] == "On · $1,800 (session lockout)" and values["Minimum trading days"] == "5 days"
    assert values["One trade per session"] == "On" and values["Penalty / slippage profile"] == "Heavy 4t"
    assert values["Minimum support"] == "120 discovery opportunities"


def test_an_old_run_is_not_rewritten_by_the_defaults_of_today(api, monkeypatch):
    client, con = api
    store_run(con, ResearchV2Config(), run_id="RV2-old", policy_indexes=(0,))
    monkeypatch.setattr(config_module, "DEFAULT_FIXED_RISK_USD", (111.0,))
    monkeypatch.setattr(config_module, "DEFAULT_BUFFER_DIVISORS", (7.0,))
    monkeypatch.setattr(config_module, "DEFAULT_BUFFER_FLOORS_USD", (999.0,))
    monkeypatch.setattr(config_module, "DEFAULT_TARGET_R", 4.0)
    assert ResearchV2Config().display()["risk_grid"]["fixed_usd"] == [111.0]                          # today's defaults differ
    summary = run_summary(client, "RV2-old")
    assert summary["risk_search"]["fixed_usd"] == ["$100", "$200", "$300", "$400", "$500"] and summary["risk_search"]["policy_count"] == 25
    assert shown(summary)["Target R"] == "+2R"


def test_a_record_without_its_grid_says_so_instead_of_showing_the_defaults(api):
    client, con = api
    store_run(con, ResearchV2Config(), run_id="RV2-bare", edit_config=lambda config: [config.pop(key) for key in ("risk_grid", "rulebook", "periods")],
              edit_metadata=lambda metadata: metadata.pop("period"))
    summary = run_summary(client, "RV2-bare")
    assert summary["risk_search"] == {"recorded": False}
    values = shown(summary)
    assert [values[name] for name in ("Starting balance", "Profit target", "MLL / max loss", "DLL", "Discovery period")] == [NOT_RECORDED] * 5
    assert "$50,000" not in str(summary) and "$100" not in str(summary["risk_search"])


def test_a_result_reports_its_exact_risk_policy_apart_from_the_run_grid(api):
    client, con = api
    result = store_run(con, ResearchV2Config(), run_id="RV2-policy", policy_indexes=(7,))      # 5 fixed, then Buffer / 2 x floors, ...
    row = result.rows[0]
    assert row["risk_policy"]["type"] == "buffer_divisor"
    detail = client.get(f"/api/research/v2/runs/RV2-policy/results/{row['result_id']}").get_json()
    parameters = row["risk_policy"]["parameters"]
    expected_title = f"Remaining Buffer / {parameters['divisor']:g}"
    assert detail["risk_policy_summary"]["title"] == expected_title
    assert detail["risk_policy_summary"]["details"] == [f"Floor: ${parameters['floor_usd']:,.0f}"]
    assert detail["risk_policy"] == row["risk_policy"]                                           # the stored policy is untouched
    assert "frozen_summary" not in detail and "risk_grid" not in detail


def test_the_run_and_result_pages_still_render(api):
    client, con = api
    result = store_run(con, ResearchV2Config(), run_id="RV2-pages")
    assert client.get("/research/v2/runs/RV2-pages").status_code == 200
    assert client.get(f"/research/v2/runs/RV2-pages/results/{result.rows[0]['result_id']}").status_code == 200
    assert client.get("/api/research/v2/runs/RV2-missing").status_code == 404
