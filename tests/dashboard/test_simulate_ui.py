"""Playwright coverage for the top-level Simulate page: Setup Dataset picker, old-route compatibility, Research hand-off.

Pages and APIs run against a throwaway DuckDB (see ``test_setup_simulation_ui``); nothing touches data/research.duckdb.
"""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from tests.dashboard.test_setup_simulation_ui import (  # noqa: E402,F401  (fixtures reused as-is)
    PERIOD,
    _seed,
    idle_job_managers,
    lab,
    page,
    query_of,
    run_sim,
    served,
    served_run,
)


# Serves the dashboard over views of the canonical Parquet data (data/setups, data/bars), which this repository does not ship.
# The browser test needs that private data, so it is not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


def open_picker(page, lab, query: str = "") -> None:
    page.goto(f"{lab['url']}/simulate{query}", wait_until="domcontentloaded")
    page.wait_for_function("() => document.querySelectorAll('#sim-setup-select option').length > 1", timeout=30000)


def test_simulate_without_a_setup_shows_only_the_picker(lab, page):
    open_picker(page, lab)
    names = page.locator("#sim-setup-select option").all_inner_texts()
    assert names[0].startswith("Select a setup dataset")
    assert any(name.startswith("All canonical setups") for name in names)
    assert any(name.startswith("ES buys · 2 conditions") for name in names)
    assert page.locator("#sim-setup-select").input_value() == ""
    assert page.locator("#sim-form").is_hidden() and page.locator("#sim-results").is_hidden()
    assert page.locator("#sim-pick-prompt").is_visible()
    assert page.locator("#sim-view-setup").is_hidden() and page.locator("#sim-setup-link").is_hidden()
    assert "Setup Dataset" in page.locator(".sim-setup-picker").inner_text()
    assert not page.console_errors


def test_choosing_a_setup_reveals_the_existing_simulator_and_keeps_it_in_the_url(lab, page):
    open_picker(page, lab)
    page.select_option("#sim-setup-select", lab["setup_id"])
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    assert page.locator("#sim-form").is_visible() and page.locator("#sim-pick-prompt").is_hidden()
    assert page.locator("#sim-setup-name").inner_text() == "ES buys"
    assert "ES buys" in page.locator("#sim-setup-link").inner_text()
    assert page.locator("#sim-view-setup").get_attribute("href") == f"/strategies/setups/{lab['setup_id']}"
    assert query_of(page)["setup"] == lab["setup_id"]
    for control in ("#sim-mode", "#sim-trading-card", "#sim-execution-card", "#sim-risk-card", "#sim-period-card", "#sim-starts-card"):
        assert page.locator(control).is_visible(), control
    page.select_option("#sim-setup-select", "")                              # back to nothing selected
    page.wait_for_selector("#sim-form", state="hidden")
    assert "setup" not in query_of(page)
    assert not page.console_errors


def test_changing_the_setup_keeps_the_configuration_and_clears_stale_results(lab, page):
    page.goto(f"{lab['url']}/simulate?setup={lab['setup_id']}&penalty_profile=zero&period={PERIOD}&starts=20", wait_until="domcontentloaded")
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    run_sim(page)
    other = page.locator("#sim-setup-select option").evaluate_all("nodes => nodes.map(n => n.value).filter(v => v && v !== %r)" % lab["setup_id"])[0]
    page.select_option("#sim-setup-select", other)
    page.wait_for_function("() => document.getElementById('sim-setup-name').textContent !== 'ES buys'", timeout=30000)
    assert page.locator("#sim-results").is_hidden()                          # results belong to the previous setup
    query = query_of(page)
    assert query["setup"] == other and query["penalty_profile"] == "zero" and query["starts"] == "20" and "run" not in query
    assert page.locator("#sim-penalty-profile").input_value() == "zero"
    assert page.locator("#sim-starts").input_value() == "custom" and page.locator("#sim-starts-custom").input_value() == "20"
    page.go_back()                                                           # history restores the previous setup
    page.wait_for_function("() => document.getElementById('sim-setup-name').textContent === 'ES buys'", timeout=30000)
    assert query_of(page)["setup"] == lab["setup_id"]
    assert not page.console_errors


def test_the_old_setup_specific_url_still_works_and_lands_on_the_new_page(lab, page):
    page.goto(f"{lab['url']}/strategies/setups/{lab['setup_id']}/simulate?mode=prop&penalty_profile=zero&period={PERIOD}", wait_until="domcontentloaded")
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    assert urlparse(page.evaluate("() => window.location.href")).path == "/simulate"
    query = query_of(page)
    assert query["setup"] == lab["setup_id"] and query["mode"] == "prop"
    assert page.locator("#sim-mode button.active").inner_text() == "Prop Evaluation"
    assert page.locator("#sim-setup-select").input_value() == lab["setup_id"]
    assert not page.console_errors


def test_both_modes_still_run_from_the_picker_flow(lab, page):
    open_picker(page, lab, f"?penalty_profile=zero&period={PERIOD}&starts=20")
    page.select_option("#sim-setup-select", lab["setup_id"])
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    run_sim(page)
    page.wait_for_selector("#paths-content:not([hidden])", timeout=60000)
    assert "Strategy" in page.locator("#sim-provenance").inner_text()
    page.click("#sim-mode button[data-mode='prop']")
    run_sim(page)
    page.wait_for_selector("#prop-results:not([hidden])", timeout=120000)
    assert query_of(page)["mode"] == "prop" and "Prop" in page.locator("#sim-mode button.active").inner_text()
    assert not page.console_errors


def test_an_unknown_setup_keeps_the_picker_usable(lab, page):
    page.goto(f"{lab['url']}/simulate?setup=SD-0000000000000000", wait_until="domcontentloaded")
    page.wait_for_selector("#sim-load-state .candidate-state", timeout=30000)
    assert "not found" in page.locator("#sim-load-state").inner_text().lower()
    assert page.locator("#sim-form").is_hidden() and page.locator("#sim-setup-select").is_enabled()
    page.select_option("#sim-setup-select", lab["setup_id"])
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    assert page.locator("#sim-load-state").is_hidden()


# ---------------------------------------------------------------------------
# Research hand-off: every frozen value is visible; nothing is silently replaced
# ---------------------------------------------------------------------------

HANDOFF = (
    "from_run=RV2-test&from_result=res-1&mode=prop&direction=reverse&one_trade=1&target_r=2&fee_profile=prop_firm_standard"
    "&penalty_profile=zero&risk_policy=draft&risk_type=buffer_divisor&divisor=4&floor=200&rulebook=custom"
    "&balance=50000&target=3500&max_loss=2250&trailing=eod&trail_lock=50500&dll=1200&min_days=3"
    f"&period={PERIOD}&starts=all"
)


def test_research_handoff_selects_the_setup_and_shows_every_imported_value(lab, page):
    page.goto(f"{lab['url']}/simulate?setup={lab['setup_id']}&{HANDOFF}", wait_until="domcontentloaded")
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    assert page.locator("#sim-setup-select").input_value() == lab["setup_id"]
    banner = page.locator("#sim-import")
    assert banner.is_visible()
    text = " ".join(banner.inner_text().split())
    for needle in ("Imported from Research run RV2-test", "ES buys", "Prop Evaluation", "Reverse", "+2R",
                   "$50,000 start", "$3,500 target", "MLL $2,250", "locks at $50,500", "DLL $1,200 session lockout",
                   "3 minimum trading days", "On", "2020-01-01 → 2024-12-31", "All eligible paths", "prop firm standard"):
        assert needle.lower() in text.lower(), needle
    assert banner.locator("a").get_attribute("href") == "/research/v2/runs/RV2-test/results/res-1"
    # The controls hold the same frozen values.
    assert page.locator("#sim-mode button.active").inner_text() == "Prop Evaluation"
    assert page.locator("#sim-direction").input_value() == "reverse" and page.locator("#sim-one-trade").is_checked()
    assert page.locator("#sim-penalty-profile").input_value() == "zero" and page.locator("#sim-target-r").input_value() == "2"
    assert page.locator("#sim-balance").input_value() == "50000" and page.locator("#sim-profit-target").input_value() == "3500"
    assert page.locator("#sim-max-loss").input_value() == "2250" and page.locator("#sim-min-days").input_value() == "3"
    assert page.locator("#sim-trail-lock").input_value() == "50500"
    assert page.locator("#sim-dll-enabled").is_checked() and page.locator("#sim-dll").input_value() == "1200"
    assert page.locator("#sim-risk-divisor").input_value() == "4" and page.locator("#sim-risk-floor").input_value() == "200"
    assert page.locator("#sim-period").input_value() == "custom" and page.locator("#sim-period-start").input_value() == "2020-01-01"
    assert not page.console_errors


def test_handoff_with_dll_off_and_no_trail_lock_shows_them_as_off(lab, page):
    query = "from_run=RV2-test&mode=prop&balance=50000&target=3000&max_loss=2000&trailing=eod&trail_lock=none&dll=off&min_days=0&rulebook=custom"
    page.goto(f"{lab['url']}/simulate?setup={lab['setup_id']}&penalty_profile=zero&period={PERIOD}&{query}", wait_until="domcontentloaded")
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    assert not page.locator("#sim-dll-enabled").is_checked() and page.locator("#sim-dll").input_value() == ""
    assert page.locator("#sim-trail-lock").input_value() == ""
    text = " ".join(page.locator("#sim-import").inner_text().split())
    assert "DLL off" in text and "locks at" not in text


def test_a_value_that_cannot_be_applied_is_reported_never_silently_replaced(lab, page):
    page.goto(f"{lab['url']}/simulate?setup={lab['setup_id']}&from_run=RV2-test&mode=prop&fee_profile=not_a_profile&trailing=intraday&target_r=7.5", wait_until="domcontentloaded")
    page.wait_for_selector("#sim-import:not([hidden])", timeout=30000)
    notice = page.locator("#sim-load-state").inner_text()
    assert "not_a_profile" in notice and "intraday" in notice and "7.5" in notice


def test_opportunity_links_carry_the_originating_setup(lab, page):
    page.goto(f"{lab['url']}/simulate?setup={lab['setup_id']}&penalty_profile=zero&period={PERIOD}&starts=20", wait_until="domcontentloaded")
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    run_sim(page)
    page.wait_for_selector("#paths-content:not([hidden])", timeout=60000)
    hrefs = page.locator("#paths-content a[href^='/setups/']").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))")
    assert hrefs, "the path table links its opportunities"
    assert all(parse_qs(urlparse(href).query).get("from_setup") == [lab["setup_id"]] for href in hrefs)
