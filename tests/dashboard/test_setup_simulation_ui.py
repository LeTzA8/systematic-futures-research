"""Playwright coverage for the setup-driven workflow: Setup Library -> Setup -> Simulate -> Configure -> Run -> Results.

The real pages and APIs run against a throwaway DuckDB (canonical setups and bar views over the real Parquet
files; stored outcomes seeded and priced in the temporary database).  Nothing touches data/research.duckdb.
"""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from src.research.setup_definitions import Predicate, SetupDefinition, save_setup_definition  # noqa: E402
from tests.dashboard.test_prop_paths_ui import PRICED  # noqa: E402
from tests.dashboard.test_stage6_workspaces_ui import (  # noqa: E402,F401  (fixtures reused as-is)
    _seed,
    idle_job_managers,
    page,
    served,
    served_run,
)

PERIOD = "2020-01-01..2024-12-31"
QUICK = f"penalty_profile=zero&period={PERIOD}"


# Serves the dashboard over views of the canonical Parquet data (data/setups, data/bars), which this repository does not ship.
# The browser test needs that private data, so it is not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


@pytest.fixture
def lab(served_run):
    """Served pages with priced outcomes and one saved, selective setup (ES buys)."""
    con = served_run["con"]
    con.execute(PRICED)
    definition = save_setup_definition(con, SetupDefinition.build(
        name="ES buys", description="UI test setup",
        predicates=[Predicate("instrument", "=", "ES"), Predicate("side", "=", "buy")],
    ))
    return {**served_run, "setup_id": definition.id}


def sim_url(lab, query: str = QUICK, setup_id: str | None = None) -> str:
    return f"{lab['url']}/simulate?setup={setup_id or lab['setup_id']}" + (f"&{query}" if query else "")


def open_sim(page, lab, query: str = QUICK, setup_id: str | None = None) -> None:
    page.goto(sim_url(lab, query, setup_id), wait_until="domcontentloaded")
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)


def open_sim_blocked(page, lab, query: str) -> None:
    """Open the page where Run is expected to be disabled (unsupported lens)."""
    page.goto(sim_url(lab, query), wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('sim-setup-name')?.textContent !== '…'", timeout=30000)


def run_sim(page, timeout: int = 120000) -> None:
    page.click("#sim-run")
    page.wait_for_selector("#sim-results:not([hidden])", timeout=timeout)


def simulation_posts(page) -> list[str]:
    return [url for method, url in page.requests if method == "POST" and url.endswith("/api/simulations")]


def overflow(page) -> int:
    return page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth")


def query_of(page) -> dict:
    # ``page.url`` follows history.replaceState asynchronously; the page's own location is always current.
    return {k: v[0] for k, v in parse_qs(urlparse(page.evaluate("() => window.location.href")).query).items()}


def pick_value(page, value: str) -> None:
    control = page.locator(".sb-value select, .sb-value input").first
    if control.evaluate("node => node.tagName") == "SELECT":
        control.select_option(value)
    else:
        control.fill(value)


# ---------------------------------------------------------------------------
# 40-44. Setup Library, create, clone, detail, simulate link
# ---------------------------------------------------------------------------


def test_setup_library_lists_saved_setups_with_raw_match_counts(lab, page):
    page.goto(f"{lab['url']}/strategies/setups", wait_until="domcontentloaded")
    page.wait_for_selector(".setup-card", timeout=30000)
    cards = page.locator(".setup-card")
    names = page.locator(".setup-card-name").all_inner_texts()
    assert "All canonical setups" in names and "ES buys" in names
    current = page.locator(".setup-card", has_text="All canonical setups")
    assert "opportunities" in current.inner_text() and "Canonical Setups v1" in current.inner_text()
    expected = lab["con"].execute("SELECT count(*) FROM setups_sequenced WHERE instrument = 'ES' AND side = 'buy'").fetchone()[0]
    assert f"{expected:,} opportunities" in page.locator(".setup-card", has_text="ES buys").inner_text()
    assert cards.first.locator("a", has_text="Simulate").get_attribute("href").startswith("/simulate?setup=SD-")
    assert page.locator(".research-nav").count() == 0                         # one Setups concept: no Setup Library sub-navigation
    assert page.locator(".shell-nav a[aria-current='page']").inner_text() == "Setups"
    assert not page.console_errors


def test_create_a_setup_from_catalog_features_and_open_it(lab, page):
    page.goto(f"{lab['url']}/strategies/setups", wait_until="domcontentloaded")
    page.wait_for_selector("#setup-builder form", timeout=30000)
    page.fill("input[aria-label='Setup name']", "NQ sells")
    page.select_option("select[aria-label='Feature']", "instrument")
    page.select_option("select[aria-label='Operator']", "=")
    pick_value(page, "NQ")
    page.click("text=Add condition")
    page.select_option("select[aria-label='Feature']", "side")
    pick_value(page, "sell")
    page.click("text=Add condition")
    help_text = page.locator(".sb-help").inner_text().lower()      # labels are upper-cased by CSS
    assert "side" in help_text and "deployability" in help_text and "known at" in help_text and "unit" in help_text
    assert len(page.locator(".sb-chips .research-chip").all()) == 2
    assert "MANUAL" in page.locator(".sb-summary").inner_text()
    page.click("button:has-text('Save immutable setup')")
    page.wait_for_url("**/strategies/setups/SD-*", timeout=30000)
    page.wait_for_selector("#setup-detail-content:not([hidden])")
    assert page.locator("#setup-detail-name").inner_text() == "NQ sells"
    assert page.locator("#setup-detail-deployability").inner_text() == "MANUAL"
    assert not page.console_errors


def test_builder_offers_only_point_in_time_searchable_features_and_validates(lab, page):
    page.goto(f"{lab['url']}/strategies/setups", wait_until="domcontentloaded")
    page.wait_for_selector("#setup-builder form", timeout=30000)
    options = page.locator("select[aria-label='Feature'] option").evaluate_all("nodes => nodes.map(n => n.value)")
    assert "instrument" in options and "side" in options
    assert not any(value.startswith("origin.") or value.startswith("outcome.") or value == "session_date" for value in options)
    page.click("button:has-text('Save immutable setup')")
    assert "name is required" in page.locator(".sb-status").inner_text()
    page.fill("input[aria-label='Setup name']", "Empty")
    page.click("button:has-text('Save immutable setup')")
    assert "at least one condition" in page.locator(".sb-status").inner_text()


def test_setup_detail_is_the_launch_point(lab, page):
    page.goto(f"{lab['url']}/strategies/setups/{lab['setup_id']}", wait_until="domcontentloaded")
    page.wait_for_selector("#setup-detail-content:not([hidden])", timeout=30000)
    page.wait_for_function("() => document.getElementById('setup-matches-status').textContent.startsWith('Showing')", timeout=30000)
    assert page.locator("#setup-detail-name").inner_text() == "ES buys"
    assert page.locator("#setup-detail-deployability").inner_text() == "MANUAL"
    meta = page.locator("#setup-detail-meta").inner_text().lower()           # labels are upper-cased by CSS
    assert "canonical setups v1" in meta and "canonical_setups_v1" in meta and "matches" in meta and "opportunities" in meta
    assert "date coverage" in meta and re.search(r"\d{4}-\d{2}-\d{2} → \d{4}-\d{2}-\d{2}", meta)
    headers = page.locator("#setup-detail-predicates th").all_inner_texts()
    assert headers == ["Condition", "Category", "Definition", "Operator", "Value", "Unit", "Known at", "Deployability"]
    assert page.locator("#setup-detail-predicates tbody tr").count() == 2
    expected = lab["con"].execute("SELECT count(*) FROM setups_sequenced WHERE instrument = 'ES' AND side = 'buy'").fetchone()[0]
    assert page.locator("#setup-match-count").inner_text() == f"{expected:,}"
    assert page.locator("#setup-match-list tbody tr").count() == 25
    assert "Setup Dataset" in page.locator("#setup-matches").inner_text() and "trades taken" in page.locator("#setup-matches").inner_text()
    for label in ("Browse Matches", "Clone Setup", "Simulate"):
        assert page.locator(f"#setup-detail-content >> text='{label}'").count() >= 1
    page.click("#setup-matches-next")
    page.wait_for_function("() => document.getElementById('setup-matches-status').textContent.startsWith('Showing 26')", timeout=30000)
    assert not page.console_errors


def test_clone_edits_a_draft_and_saves_a_new_immutable_setup(lab, page):
    page.goto(f"{lab['url']}/strategies/setups/{lab['setup_id']}", wait_until="domcontentloaded")
    page.wait_for_selector("#setup-detail-content:not([hidden])", timeout=30000)
    page.click("#setup-action-clone")
    page.wait_for_selector("#setup-clone-panel:not([hidden]) form")
    assert page.locator("#setup-clone-builder input[aria-label='Setup name']").input_value() == "Copy of ES buys"
    assert len(page.locator("#setup-clone-builder .research-chip").all()) == 2
    page.fill("#setup-clone-builder input[aria-label='Setup name']", "ES sells")
    page.locator("#setup-clone-builder .research-chip", has_text="Side").locator("button[aria-label^='Remove']").click()
    page.select_option("#setup-clone-builder select[aria-label='Feature']", "side")
    pick_value_in = page.locator("#setup-clone-builder .sb-value select, #setup-clone-builder .sb-value input").first
    if pick_value_in.evaluate("n => n.tagName") == "SELECT":
        pick_value_in.select_option("sell")
    else:
        pick_value_in.fill("sell")
    page.click("#setup-clone-builder >> text=Add condition")
    page.click("#setup-clone-builder >> text=Save as new immutable setup")
    page.wait_for_url(lambda url: "/strategies/setups/SD-" in url and lab["setup_id"] not in url, timeout=30000)
    page.wait_for_selector("#setup-detail-content:not([hidden])")
    assert page.locator("#setup-detail-name").inner_text() == "ES sells"
    meta_text = " ".join(page.locator("#setup-detail-meta").inner_text().lower().split())
    assert f"clone of {lab['setup_id']}".lower() in meta_text
    original = lab["con"].execute("SELECT name FROM setup_definitions_v2 WHERE setup_definition_id = ?", [lab["setup_id"]]).fetchone()[0]
    assert original == "ES buys"                                   # the source is untouched
    assert not page.console_errors


def test_simulate_button_goes_to_the_generic_page_carrying_the_setup_id_only(lab, page):
    page.goto(f"{lab['url']}/strategies/setups/{lab['setup_id']}", wait_until="domcontentloaded")
    page.wait_for_selector("#setup-detail-content:not([hidden])", timeout=30000)
    page.click("#setup-action-simulate")
    page.wait_for_url("**/simulate?setup=*", timeout=30000)
    assert urlparse(page.url).path == "/simulate" and query_of(page)["setup"] == lab["setup_id"]
    assert "candidate" not in page.url and "run_id" not in page.url and "/research/" not in page.url
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)


# ---------------------------------------------------------------------------
# 45-49. generic page, modes, risk presets
# ---------------------------------------------------------------------------


def test_generic_page_loads_with_all_paths_and_off_by_default_trading_policy(lab, page):
    open_sim(page, lab, "")
    assert page.locator("#sim-setup-name").inner_text() == "ES buys"
    assert "MANUAL" in page.locator("#sim-setup-badges").inner_text() and "Canonical Setups v1" in page.locator("#sim-setup-badges").inner_text()
    assert page.locator("#sim-mode button.active").inner_text() == "Strategy"
    assert page.locator("#sim-starts").input_value() == "all" and "All eligible paths" in page.locator("#sim-starts option:checked").inner_text()
    assert page.locator("#sim-period").input_value() == "full" and not page.locator("#sim-one-trade").is_checked()
    assert page.locator("#sim-account-card").is_hidden()
    assert "not a setup condition" in page.locator("#sim-trading-card").inner_text()
    assert "Setup matches" in page.locator(".sim-header").inner_text() and "Trades taken" in page.locator(".sim-header").inner_text()
    assert page.locator("#sim-results").is_hidden()
    assert page.locator("#sim-direction option").all_inner_texts() == ["Original", "Reverse"]
    assert page.locator("#sim-break-even option").all_inner_texts()[0] == "Off" and "+1.0R" in page.locator("#sim-break-even option").all_inner_texts()
    assert "Moderate 2t" in page.locator("#sim-penalty-profile option").all_inner_texts()
    assert not page.console_errors


def test_default_run_uses_all_eligible_paths_and_shows_complete_provenance(lab, page):
    open_sim(page, lab)
    run_sim(page)
    page.wait_for_selector("#paths-content:not([hidden])")
    count = page.locator("#paths-table-count").inner_text().replace(",", "")
    eligible = page.locator("#sim-provenance").inner_text()
    assert "All eligible paths" in eligible and f"{count} of {count} eligible" in eligible
    provenance = page.locator("#sim-provenance").inner_text()
    for needle in ("ES buys", "Every matched opportunity is tradeable", "Original", "Fixed $300", "Not used in Strategy mode",
                   "+2R", "2020-01-01 → 2024-12-31", "30 calendar days", "SIM-"):
        assert needle in provenance, needle
    layers = page.locator("#sim-layers").inner_text().lower()
    assert "setup matches" in layers and "trades taken" in layers and "replay covered" in layers
    assert page.locator("#paths-body tr").count() == int(count)
    assert query_of(page).get("starts") is None and query_of(page)["run"] == "1"          # all paths: nothing to encode
    assert page.locator("#paths-summary-container").inner_text() and not page.console_errors


def test_prop_mode_shows_the_account_and_runs_the_full_prop_result(lab, page):
    open_sim(page, lab, f"{QUICK}&mode=prop")
    assert page.locator("#sim-mode button.active").inner_text() == "Prop Evaluation"
    assert page.locator("#sim-account-card").is_visible()
    assert page.locator("#sim-rulebook option").all_inner_texts()[:3] == ["Custom 50K", "Custom 100K", "Custom 150K"]
    assert page.locator("#sim-risk-preset option:checked").inner_text().startswith("Current")
    run_sim(page)
    page.wait_for_selector("#prop-results:not([hidden])", timeout=120000)
    assert page.locator("#prop-outcome-cards .prop-card").count() == 5
    assert page.locator("#prop-body tr").count() > 0
    assert "Custom 50K" in page.locator("#sim-provenance").inner_text() and "not an official rulebook" in page.locator("#sim-provenance").inner_text()
    layers = page.locator("#sim-layers").inner_text().lower()                  # labels are upper-cased by CSS
    assert "trade attempts" in layers and "zero-contract skips" in layers and "trades taken" in layers
    page.locator("#prop-body .prop-inspect").first.click()
    page.wait_for_selector("#prop-detail-panel:not([hidden]) #prop-detail-table tbody tr", timeout=60000)
    assert not page.console_errors


def test_mode_switch_adapts_the_controls_and_keeps_risk_valid(lab, page):
    open_sim(page, lab)
    strategy_options = page.locator("#sim-risk-preset option").evaluate_all("n => n.map(o => [o.textContent, o.disabled])")
    assert any(disabled and "Prop Evaluation only" in text for text, disabled in strategy_options)
    assert page.locator("#sim-risk-preset option:checked").inner_text() == "Fixed $200"
    page.click("#sim-mode button[data-mode='prop']")
    assert page.locator("#sim-account-card").is_visible() and query_of(page)["mode"] == "prop"
    assert page.locator("#sim-risk-preset option:checked").inner_text().startswith("Example")      # untouched risk follows the mode default
    page.select_option("#sim-risk-preset", label="Fixed $200")
    page.click("#sim-mode button[data-mode='strategy']")
    assert page.locator("#sim-risk-preset option:checked").inner_text() == "Fixed $200" and page.locator("#sim-account-card").is_hidden()
    page.click("#sim-mode button[data-mode='prop']")
    page.select_option("#sim-risk-preset", label="Example · Buffer / 4 · $200 floor")
    page.click("#sim-mode button[data-mode='strategy']")                                            # incompatible choice falls back
    assert page.locator("#sim-risk-preset option:checked").inner_text() == "Fixed $200"
    assert not page.console_errors


def test_prop_mode_refuses_break_even_like_the_candidate_page(lab, page):
    open_sim_blocked(page, lab, f"{QUICK}&mode=prop&direction=reverse&break_even=1")
    assert page.locator("#sim-run").is_disabled()
    assert "break-even" in page.locator("#sim-lens-notice").inner_text()
    page.click("#sim-mode button[data-mode='strategy']")
    assert page.locator("#sim-run").is_enabled() and page.locator("#sim-lens-notice").is_hidden()


def test_prop_mode_accepts_reverse_and_runs_the_stored_reverse_replay(lab, page):
    lab["con"].execute(PRICED.replace("fixed_r_results", "reverse_fixed_r_results"))
    open_sim(page, lab, f"{QUICK}&mode=prop&direction=reverse&starts=50")
    assert page.locator("#sim-lens-notice").is_hidden() and page.locator("#sim-direction").input_value() == "reverse"
    run_sim(page)
    assert simulation_posts(page) and page.locator("#sim-provenance").is_visible()
    assert "Reverse" in page.locator("#sim-provenance").inner_text()
    assert not page.console_errors


def test_risk_presets_edit_draft_and_save_a_new_immutable_preset(lab, page):
    open_sim(page, lab, f"{QUICK}&mode=prop")
    options = page.locator("#sim-risk-preset option").all_inner_texts()
    assert options[:2] == ["Example · Buffer / 4 · $200 floor", "Fixed $200"]
    assert "Remaining Buffer / Divisor + Floor" in page.locator("#sim-risk-type").inner_text()
    assert page.locator("#sim-risk-divisor").is_disabled() and page.locator("#sim-risk-divisor").input_value() == "4"
    page.click("#sim-risk-edit")
    assert page.locator("#sim-risk-divisor").is_enabled() and page.locator("#sim-risk-preset option:checked").inner_text() == "Draft (unsaved)"
    page.fill("#sim-risk-divisor", "6")
    page.fill("#sim-risk-floor", "0")
    assert "Remaining buffer / 6, $0 floor" in page.locator("#sim-risk-type").inner_text()
    assert query_of(page)["risk_policy"] == "draft" and query_of(page)["divisor"] == "6"
    page.fill("#sim-risk-name", "Buffer / 6 · no floor")
    page.click("#sim-risk-save-button")
    page.wait_for_function("() => document.getElementById('sim-risk-note').textContent.includes('Saved')", timeout=30000)
    assert page.locator("#sim-risk-preset option:checked").inner_text() == "Buffer / 6 · no floor"
    assert page.locator("#sim-risk-divisor").is_disabled() and page.locator("#sim-risk-edit").is_visible()
    saved = lab["con"].execute("SELECT name, policy_type, parameters_json FROM risk_policy_definitions_v1").fetchall()
    assert saved == [("Buffer / 6 · no floor", "buffer_divisor", '{"divisor":6.0,"floor_usd":0.0}')]
    page.click("#sim-risk-edit")                                           # re-saving identical parameters selects the existing preset
    page.fill("#sim-risk-name", "Same numbers")
    page.click("#sim-risk-save-button")
    page.wait_for_function("() => document.getElementById('sim-risk-note').textContent.includes('already exist')", timeout=30000)
    assert lab["con"].execute("SELECT count(*) FROM risk_policy_definitions_v1").fetchone()[0] == 1
    run_sim(page)
    assert "Buffer / 6 · no floor" in page.locator("#sim-provenance").inner_text()
    assert "Remaining buffer / 6, $0 floor" in page.locator("#sim-provenance").inner_text() or "Remaining buffer / 6" in page.locator("#sim-risk-type").inner_text()
    assert not page.console_errors


def test_fixed_dollar_draft_uses_a_single_risk_amount(lab, page):
    open_sim(page, lab)
    assert page.locator("#sim-risk-usd").is_visible() and page.locator("#sim-risk-divisor").is_hidden()
    page.click("#sim-risk-edit")
    page.fill("#sim-risk-usd", "450")
    assert query_of(page)["risk_type"] == "fixed" and query_of(page)["risk_usd"] == "450"
    run_sim(page)
    assert "Fixed $450 per trade" in page.locator("#sim-provenance").inner_text()


def test_invalid_risk_draft_is_refused_before_running(lab, page):
    open_sim(page, lab, f"{QUICK}&mode=prop")
    page.click("#sim-risk-edit")
    page.fill("#sim-risk-divisor", "0")
    page.click("#sim-run")
    page.wait_for_selector("#sim-state .candidate-state[data-state='error']")
    assert "Divisor must be positive" in page.locator("#sim-state").inner_text()
    assert not simulation_posts(page)


# ---------------------------------------------------------------------------
# 50-53. stale results, run refresh, URL state, history
# ---------------------------------------------------------------------------


def test_changing_any_control_after_a_run_marks_results_stale_and_run_refreshes_them(lab, page):
    open_sim(page, lab)
    run_sim(page)
    first_id = page.locator("#sim-provenance dd", has_text="SIM-").inner_text()
    assert page.locator("#sim-stale").is_hidden()
    page.select_option("#sim-fee-profile", "zero_fee")
    assert page.locator("#sim-stale").is_visible() and "run" in page.locator("#sim-stale").inner_text().lower()
    assert "sim-results-stale" in page.locator("#sim-results").get_attribute("class")
    assert "run" not in query_of(page)                                      # a stale URL never auto-runs
    page.select_option("#sim-fee-profile", "prop_firm_standard")           # reverting the change clears staleness
    assert page.locator("#sim-stale").is_hidden()
    page.check("#sim-one-trade")
    assert page.locator("#sim-stale").is_visible()
    run_sim(page)
    assert page.locator("#sim-stale").is_hidden()
    assert page.locator("#sim-provenance dd", has_text="SIM-").inner_text() != first_id
    assert "One trade per session" in page.locator("#sim-provenance").inner_text()
    assert len(simulation_posts(page)) == 2 and not page.console_errors


@pytest.mark.parametrize("change", [
    lambda page: page.select_option("#sim-direction", "reverse"),
    lambda page: page.select_option("#sim-penalty-profile", "heavy"),
    lambda page: page.select_option("#sim-target-r", "3"),
    lambda page: page.select_option("#sim-starts", "50"),
    lambda page: page.click("#sim-risk-edit"),
    lambda page: page.select_option("#sim-period", "full"),
])
def test_every_kind_of_control_marks_results_stale(lab, page, change):
    open_sim(page, lab)
    run_sim(page)
    change(page)
    assert page.locator("#sim-stale").is_visible()


def test_configuration_survives_reload_through_the_compact_url(lab, page):
    open_sim(page, lab, f"{QUICK}&mode=prop")
    page.check("#sim-one-trade")
    page.select_option("#sim-starts", "50")
    page.select_option("#sim-rulebook", "custom_100k")
    page.select_option("#sim-risk-preset", label="Fixed $300")
    page.fill("#sim-max-loss", "2500")                                        # editing a template marks it Modified (the base stays)
    assert page.locator("#sim-rulebook").input_value() == "custom_100k" and page.locator(".rb-modified").is_visible()
    query = query_of(page)
    assert query["mode"] == "prop" and query["one_trade"] == "1" and query["starts"] == "50" and query["rulebook"] == "custom_100k"
    assert query["max_loss"] == "2500" and "balance" not in query and "target" not in query    # only differences from the template
    assert query["risk_policy"].startswith("RP-") and query["period"] == PERIOD
    assert query["setup"] == lab["setup_id"] and "SD-" not in page.url.split("setup=", 1)[1].split("&", 1)[-1]   # only the setup param names it
    run_sim(page)
    assert query_of(page)["run"] == "1"
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#sim-results:not([hidden])", timeout=120000)    # run=1 re-runs on reload
    assert page.locator("#sim-mode button.active").inner_text() == "Prop Evaluation"
    assert page.locator("#sim-one-trade").is_checked() and page.locator("#sim-starts").input_value() == "50"
    assert page.locator("#sim-rulebook").input_value() == "custom_100k" and page.locator("#sim-max-loss").input_value() == "2500"
    assert page.locator(".rb-modified").is_visible()
    assert page.locator("#sim-balance").input_value() == "100000" and page.locator("#sim-profit-target").input_value() == "6000"
    assert page.locator("#sim-risk-preset option:checked").inner_text() == "Fixed $200"
    assert page.locator("#sim-period").input_value() == "custom" and page.locator("#sim-period-start").input_value() == "2020-01-01"
    assert page.locator("#prop-table-count").inner_text() == "50" and not page.console_errors


def test_unknown_or_invalid_url_values_fall_back_with_a_visible_warning(lab, page):
    open_sim(page, lab, f"{QUICK}&break_even=9&target_r=77&starts=-4&risk_policy=RP-nope&mode=strategy")
    text = page.locator("#sim-load-state").inner_text()
    assert "Break-even" in text or "Replay target" in text
    assert page.locator("#sim-starts").input_value() == "all" and page.locator("#sim-break-even").input_value() == "off"
    assert page.locator("#sim-risk-preset option:checked").inner_text() == "Fixed $300"


def test_back_and_forward_restore_configuration_and_results(lab, page):
    open_sim(page, lab, f"{QUICK}&starts=50")
    run_sim(page)                                                            # history: [initial] -> run A (50 paths)
    assert page.locator("#paths-table-count").inner_text() == "50"
    page.select_option("#sim-starts", "100")                                 # first edit after a run adds an entry
    page.check("#sim-one-trade")                                             # further edits replace it
    run_sim(page)                                                            # -> run B (100 paths, one trade per session)
    assert page.locator("#paths-table-count").inner_text() == "100"
    page.go_back()                                                           # the edited configuration, results cleared
    page.wait_for_function("() => document.getElementById('sim-starts').value === '100' && document.getElementById('sim-results').hidden", timeout=30000)
    assert page.locator("#sim-one-trade").is_checked() and query_of(page).get("run") is None
    page.go_back()                                                           # run A again, re-run from its URL
    page.wait_for_function("() => document.getElementById('sim-starts').value === '50'", timeout=30000)
    page.wait_for_function("() => document.getElementById('paths-table-count').textContent === '50'", timeout=120000)
    assert not page.locator("#sim-one-trade").is_checked() and page.locator("#sim-stale").is_hidden()
    page.go_forward()
    page.go_forward()                                                        # run B again
    page.wait_for_function("() => document.getElementById('sim-starts').value === '100'", timeout=30000)
    page.wait_for_function("() => document.getElementById('paths-table-count').textContent === '100'", timeout=120000)
    assert page.locator("#sim-one-trade").is_checked() and page.locator("#sim-stale").is_hidden()
    assert not page.console_errors


# ---------------------------------------------------------------------------
# errors and explicit coverage in the browser
# ---------------------------------------------------------------------------


def test_missing_replay_coverage_is_shown_explicitly(lab, page):
    open_sim(page, lab, f"{QUICK}&break_even=1.0")                          # no managed (break-even) results are seeded
    page.click("#sim-run")
    page.wait_for_selector("#sim-state .candidate-state[data-state='error']", timeout=60000)
    message = page.locator("#sim-state").inner_text()
    assert "Replay coverage is missing" in message and "0 of" in message and "not simulated" in message
    assert page.locator("#sim-results").is_hidden()


def test_reverse_strategy_runs_from_stored_reverse_results(lab, page):
    open_sim(page, lab, f"{QUICK}&direction=reverse")
    run_sim(page)
    assert "Reverse" in page.locator("#sim-provenance").inner_text()
    assert page.locator("#paths-net-notice").is_visible() and "Reverse" in page.locator("#paths-net-notice").inner_text()


def test_unknown_setup_shows_a_clear_message(lab, page):
    page.goto(sim_url(lab, "", "SD-0000000000000000"), wait_until="domcontentloaded")
    page.wait_for_selector("#sim-load-state .candidate-state", timeout=30000)
    assert "not found" in page.locator("#sim-load-state").inner_text().lower()
    assert page.locator("#sim-form").is_hidden()


# ---------------------------------------------------------------------------
# 54. candidate -> setup simulation
# ---------------------------------------------------------------------------


def test_candidate_simulate_promotes_exactly_and_routes_through_the_generic_page(served_run, page):
    served_run["con"].execute(PRICED)
    candidate_url = f"{served_run['url']}/research/runs/{served_run['run_id']}/candidates/{served_run['candidate_id']}/summary"
    page.goto(candidate_url, wait_until="domcontentloaded")
    page.wait_for_selector("#candidate-setup-actions:not([hidden])", timeout=30000)
    assert "Not saved yet" in page.locator("#candidate-setup-status").inner_text()
    assert page.locator("#candidate-setup-name").input_value() == f"Candidate {served_run['candidate_id']}"
    page.click("#candidate-simulate")
    page.wait_for_url("**/simulate?setup=SD-*", timeout=30000)
    query = query_of(page)
    assert query["target_r"] == "2" and ".." in query["period"] and "run" not in query
    assert served_run["candidate_id"] not in page.url
    saved = served_run["con"].execute("SELECT provenance_json FROM setup_definitions_v2 WHERE provenance_json LIKE '%promoted_candidate%'").fetchall()
    assert len(saved) == 1 and served_run["candidate_id"] in saved[0][0]
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    page.select_option("#sim-penalty-profile", "zero")
    run_sim(page)
    assert "Candidate" in page.locator("#sim-setup-name").inner_text()

    page.goto(candidate_url, wait_until="domcontentloaded")                # promoted: link to the saved setup instead
    page.wait_for_selector("#candidate-setup-actions:not([hidden])", timeout=30000)
    assert "Saved as setup" in page.locator("#candidate-setup-status").inner_text()
    assert page.locator("#candidate-save-setup").is_hidden() and page.locator("#candidate-open-setup").inner_text() == "Open Setup"
    assert page.locator("#candidate-simulate").get_attribute("href").startswith("/simulate?setup=SD-")
    assert not page.console_errors


# ---------------------------------------------------------------------------
# 55-57. layout and console
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("viewport", [{"width": 1366, "height": 768}, {"width": 1024, "height": 768}])
def test_no_document_level_horizontal_overflow(lab, page, viewport):
    page.set_viewport_size(viewport)
    page.goto(f"{lab['url']}/strategies/setups", wait_until="domcontentloaded")
    page.wait_for_selector(".setup-card", timeout=30000)
    assert overflow(page) <= 1
    page.goto(f"{lab['url']}/strategies/setups/{lab['setup_id']}", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('setup-matches-status')?.textContent.startsWith('Showing')", timeout=30000)
    assert overflow(page) <= 1
    page.click("#setup-action-clone")
    page.wait_for_selector("#setup-clone-panel:not([hidden]) form")
    assert overflow(page) <= 1
    for mode in ("strategy", "prop"):
        open_sim(page, lab, f"{QUICK}&mode={mode}")
        assert overflow(page) <= 1
        run_sim(page)
        page.wait_for_selector("#paths-content:not([hidden])" if mode == "strategy" else "#prop-results:not([hidden])", timeout=120000)
        assert overflow(page) <= 1, mode
    assert not page.console_errors
