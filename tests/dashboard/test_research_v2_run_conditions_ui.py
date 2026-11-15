"""Playwright coverage for the Research run page's frozen "Risk Search" / "Run Conditions" cards and the result page's own Risk Policy.

Run page: what risk space and account/trading conditions did this run search under?  Result page: what exact RiskPolicy did this
candidate use?  Runs are hand-built stored records (``tests/research_v2_run_fixtures.py``) in a throwaway DuckDB; nothing
touches data/research.duckdb.
"""

from __future__ import annotations

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from src.research import research_v2_config as config_module  # noqa: E402
from src.research.research_v2_config import ResearchV2Config, parse_config  # noqa: E402
from tests.dashboard.test_stage6_workspaces_ui import (  # noqa: E402,F401  (fixtures reused as-is)
    _seed,
    idle_job_managers,
    page,
    served,
)
from tests.research_v2_run_fixtures import store_run  # noqa: E402

CUSTOM = parse_config({
    "target_r": 3.0, "directions": ["reverse"], "min_support": 120, "screening_starts": 40, "penalty_profile": "heavy",
    "one_trade_per_session": True, "fee_profile": "retail_standard", "discovery_end": "2021-06-30",
    "risk": {"fixed": [150, 250], "buffer": {"divisors": [2.5, 4], "floors": [50, 275]}},
    "rulebook": {"rulebook_id": "custom", "display_name": "Custom 100K · Modified", "starting_balance_usd": 100000, "profit_target_usd": 6500,
                 "max_loss_usd": 3500, "trailing_mode": "eod", "trailing_lock_threshold_usd": 100000, "daily_loss_limit_usd": 1800,
                 "minimum_trading_days": 5},
})


# Serves the dashboard over views of the canonical Parquet data (data/setups, data/bars), which this repository does not ship.
# The browser test needs that private data, so it is not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


def squash(text: str) -> str:
    return " ".join(text.split())


def open_run(page, served, run_id: str) -> None:
    page.goto(f"{served['url']}/research/v2/runs/{run_id}", wait_until="domcontentloaded")
    page.wait_for_selector("#v2-frozen:not([hidden])", timeout=30000)


def risk_search(page) -> dict[str, str]:
    return {key: squash(page.locator(f"#v2-risk-search [data-risk='{key}']").inner_text()) for key in ("fixed", "divisors", "floors", "count")}


def conditions(page) -> dict[str, str]:
    return {squash(item.locator("dt").inner_text()): squash(item.locator("dd").inner_text()) for item in page.locator("#v2-run-conditions > div").all()}


def test_a_default_run_page_lists_the_default_risk_grid_and_total(served, page):
    store_run(served["con"], ResearchV2Config(), run_id="RV2-default")
    open_run(page, served, "RV2-default")
    assert squash(page.locator("#v2-risk-search h3").inner_text()) == "Risk Search"
    assert [squash(h.inner_text()) for h in page.locator("#v2-risk-search h4").all()] == ["Fixed Dollar", "Remaining Buffer"]
    assert risk_search(page) == {
        "fixed": "$100 · $200 · $300 · $400 · $500",
        "divisors": "Divisors: 2 · 3 · 4 · 5 · 6",
        "floors": "Floors: $100 · $200 · $300 · $400",
        "count": "Total Risk Policies: 25",
    }
    assert squash(page.locator(".run-frozen-card h3").nth(1).inner_text()) == "Run Conditions"
    assert not page.console_errors


def test_a_custom_run_page_shows_the_frozen_custom_grid_and_conditions(served, page):
    store_run(served["con"], CUSTOM, run_id="RV2-custom")
    open_run(page, served, "RV2-custom")
    assert risk_search(page) == {
        "fixed": "$150 · $250", "divisors": "Divisors: 2.5 · 4", "floors": "Floors: $50 · $275", "count": "Total Risk Policies: 6",
    }
    assert conditions(page) == {
        "Direction search": "Reverse",
        "Target R": "+3R",
        "Prop rulebook": "Custom 100K · Modified",
        "Starting balance": "$100,000",
        "Profit target": "$6,500",
        "MLL / max loss": "$3,500 (EOD trailing, locks at $100,000)",
        "DLL": "On · $1,800 (session lockout)",
        "Minimum trading days": "5 days",
        "One trade per session": "On",
        "Fee profile": "retail_standard",
        "Penalty / slippage profile": "Heavy 4t",
        "Screening starts": "40",
        "Minimum support": "120 discovery opportunities",
        "Discovery period": "2012-01-04 → 2021-06-30",
        "Confirmation period": "2021-07-01 → 2025-05-30",
    }
    card = squash(page.locator("#v2-frozen").inner_text())
    assert "$500" not in card and "$50,000" not in card and "Both" not in card                       # no default value leaks in
    page.set_viewport_size({"width": 390, "height": 900})                                           # the compact cards stack on a phone
    assert page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth") <= 0
    assert not page.console_errors


def test_an_old_run_page_follows_its_stored_record_even_after_the_defaults_change(served, page, monkeypatch):
    store_run(served["con"], ResearchV2Config(), run_id="RV2-old")
    monkeypatch.setattr(config_module, "DEFAULT_FIXED_RISK_USD", (111.0,))
    monkeypatch.setattr(config_module, "DEFAULT_BUFFER_DIVISORS", (7.0,))
    monkeypatch.setattr(config_module, "DEFAULT_BUFFER_FLOORS_USD", (999.0,))
    monkeypatch.setattr(config_module, "DEFAULT_TARGET_R", 4.0)
    assert len(ResearchV2Config().policies()) == 2
    open_run(page, served, "RV2-old")
    assert risk_search(page)["fixed"] == "$100 · $200 · $300 · $400 · $500" and risk_search(page)["count"] == "Total Risk Policies: 25"
    assert conditions(page)["Target R"] == "+2R"
    assert "$111" not in page.locator("#v2-frozen").inner_text() and "$999" not in page.locator("#v2-frozen").inner_text()


def test_a_run_record_without_its_grid_says_not_recorded_instead_of_showing_defaults(served, page):
    store_run(served["con"], ResearchV2Config(), run_id="RV2-bare", edit_metadata=lambda metadata: metadata.pop("period"),
              edit_config=lambda config: [config.pop(key) for key in ("risk_grid", "rulebook", "periods")])
    open_run(page, served, "RV2-bare")
    assert squash(page.locator("#v2-risk-search").inner_text()) == "Risk Search The risk grid was not recorded for this run."
    shown = conditions(page)
    assert [shown[name] for name in ("Starting balance", "Profit target", "MLL / max loss", "DLL", "Discovery period", "Confirmation period")] == ["Not recorded"] * 6
    assert shown["Target R"] == "+2R" and shown["Direction search"] == "Both"                         # what the record does carry still shows
    assert "$100" not in page.locator("#v2-frozen").inner_text() and "50,000" not in page.locator("#v2-frozen").inner_text()
    assert not page.console_errors


def test_a_result_page_shows_the_candidates_exact_risk_policy_apart_from_the_run_grid(served, page):
    config = ResearchV2Config()
    index = next(i for i, policy in enumerate(config.policies()) if policy.type == "buffer_divisor" and policy.parameters == {"divisor": 3.0, "floor_usd": 300.0})
    result = store_run(served["con"], config, run_id="RV2-policy", policy_indexes=(index,))
    page.goto(f"{served['url']}/research/v2/runs/RV2-policy/results/{result.rows[0]['result_id']}", wait_until="domcontentloaded")
    page.wait_for_selector("#v2-risk-policy .run-policy-title", timeout=30000)
    assert page.locator("h2", has_text="Risk Policy").count() == 1
    assert squash(page.locator("#v2-risk-policy .run-policy-title").inner_text()) == "Remaining Buffer / 3"
    assert [squash(node.inner_text()) for node in page.locator("#v2-risk-policy .run-policy-detail").all()] == ["Floor: $300"]
    assert squash(page.locator("#v2-risk-policy .run-policy-formula").inner_text()) == "Risk per trade = max(remaining MLL buffer / 3, $300)."
    assert "Remaining buffer / 3, $300 floor" in page.locator("#v2-result-subtitle").inner_text()    # the one-line label is unchanged
    assert page.locator("#v2-risk-search").count() == 0 and "Total Risk Policies" not in page.locator("body").inner_text()
    assert not page.console_errors


def test_a_fixed_dollar_result_shows_its_single_risk_amount(served, page):
    result = store_run(served["con"], CUSTOM, run_id="RV2-fixed", policy_indexes=(1,))               # Fixed $250
    page.goto(f"{served['url']}/research/v2/runs/RV2-fixed/results/{result.rows[0]['result_id']}", wait_until="domcontentloaded")
    page.wait_for_selector("#v2-risk-policy .run-policy-title", timeout=30000)
    assert squash(page.locator("#v2-risk-policy .run-policy-title").inner_text()) == "Fixed Dollar"
    assert [squash(node.inner_text()) for node in page.locator("#v2-risk-policy .run-policy-detail").all()] == ["Risk: $250 per trade"]
