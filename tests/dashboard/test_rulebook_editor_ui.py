"""Playwright coverage for the shared Prop rulebook editor in Simulate and New Research, and the Research -> Simulate hand-off.

Pages and APIs run against a throwaway DuckDB (see ``test_setup_simulation_ui``); nothing touches data/research.duckdb.
"""

from __future__ import annotations

import json
from urllib.parse import parse_qs, urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from src.research.prop_rulebooks import RULEBOOK_TABLE  # noqa: E402
from src.research.store_utils import table_exists  # noqa: E402
from tests.combination_fixtures import add_original_penalty_results  # noqa: E402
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

QUICK = f"mode=prop&penalty_profile=zero&period={PERIOD}&starts=20"


# Serves the dashboard over views of the canonical Parquet data (data/setups, data/bars), which this repository does not ship.
# The browser test needs that private data, so it is not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


@pytest.fixture
def research_lab(lab):
    """``lab`` plus the stored Original execution-penalty rows a Research search reads (gross rows relabelled 'zero')."""
    add_original_penalty_results(lab["con"], "zero")
    return lab


def open_prop(page, lab, extra: str = "") -> None:
    page.goto(f"{lab['url']}/simulate?setup={lab['setup_id']}&{QUICK}{extra}", wait_until="domcontentloaded")
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)


def values(page, prefix: str = "sim") -> dict:
    return {
        "preset": page.locator(f"#{prefix}-rulebook").input_value(),
        "balance": page.locator(f"#{prefix}-balance").input_value(),
        "target": page.locator(f"#{prefix}-profit-target").input_value(),
        "max_loss": page.locator(f"#{prefix}-max-loss").input_value(),
        "min_days": page.locator(f"#{prefix}-min-days").input_value(),
        "trailing": page.locator(f"#{prefix}-trailing").input_value(),
        "trail_lock": page.locator(f"#{prefix}-trail-lock").input_value(),
        "dll_on": page.locator(f"#{prefix}-dll-enabled").is_checked(),
        "dll": page.locator(f"#{prefix}-dll").input_value(),
    }


def simulation_bodies(page) -> list[dict]:
    bodies: list[dict] = []
    page.on("request", lambda r: bodies.append(json.loads(r.post_data)) if r.method == "POST" and r.url.endswith("/api/simulations") and r.post_data else None)
    return bodies


# ---------------------------------------------------------------------------
# Simulate: template -> inline edit -> Modified -> Reset
# ---------------------------------------------------------------------------


def test_a_template_fills_every_field_and_editing_marks_it_modified_until_reset(lab, page):
    open_prop(page, lab)
    assert values(page) == {
        "preset": "custom_50k", "balance": "50000", "target": "3000", "max_loss": "2000", "min_days": "0",
        "trailing": "eod", "trail_lock": "50000", "dll_on": False, "dll": "",
    }
    assert page.locator(".rb-name").inner_text() == "Custom 50K"
    assert page.locator(".rb-modified").is_hidden() and page.locator(".rb-reset").is_hidden()

    page.select_option("#sim-rulebook", "custom_100k")
    assert values(page)["balance"] == "100000" and values(page)["target"] == "6000" and values(page)["trail_lock"] == "100000"
    assert page.locator(".rb-modified").is_hidden()                          # picking a template is not an edit

    page.fill("#sim-max-loss", "3500")
    assert page.locator(".rb-modified").is_visible() and page.locator(".rb-reset").is_visible()
    assert page.locator(".rb-name").inner_text() == "Custom 100K"
    assert values(page)["preset"] == "custom_100k"                           # the base template stays selected
    assert query_of(page)["rulebook"] == "custom_100k" and query_of(page)["max_loss"] == "3500"

    page.click(".rb-reset")                                                  # Reset to preset
    assert values(page)["max_loss"] == "3000" and values(page)["balance"] == "100000"
    assert page.locator(".rb-modified").is_hidden() and page.locator(".rb-reset").is_hidden()
    assert "max_loss" not in query_of(page)
    assert not page.console_errors


def test_every_field_is_editable_and_each_edit_marks_the_rulebook_modified(lab, page):
    open_prop(page, lab)
    edits = {
        "#sim-balance": "60000", "#sim-profit-target": "3500", "#sim-max-loss": "2250", "#sim-min-days": "3", "#sim-trail-lock": "",
    }
    for selector, value in edits.items():
        page.click(".rb-reset") if page.locator(".rb-reset").is_visible() else None
        page.fill(selector, value)
        assert page.locator(".rb-modified").is_visible(), selector
    page.click(".rb-reset")
    page.select_option("#sim-trailing", "static")                            # static drawdown with a lock is an error, not a silent change
    assert page.locator(".rb-modified").is_visible() and "only applies to a trailing drawdown mode" in page.locator(".rb-problem").inner_text()
    page.fill("#sim-trail-lock", "")
    assert page.locator(".rb-problem").is_hidden()
    page.click(".rb-reset")
    assert values(page)["trailing"] == "eod" and values(page)["trail_lock"] == "50000"


def test_dll_toggle_defaults_clears_and_reaches_the_request_as_null_or_a_number(lab, page):
    bodies = simulation_bodies(page)
    open_prop(page, lab)
    assert not page.locator("#sim-dll-enabled").is_checked() and page.locator("#sim-dll").is_disabled()
    page.check("#sim-dll-enabled")
    assert page.locator("#sim-dll").is_enabled() and page.locator("#sim-dll").input_value() == "1000"
    page.fill("#sim-dll", "750")
    run_sim(page)
    assert bodies[-1]["rulebook"]["daily_loss_limit_usd"] == 750.0
    assert query_of(page)["dll"] == "750"

    page.uncheck("#sim-dll-enabled")
    assert page.locator("#sim-dll").input_value() == "" and page.locator("#sim-dll").is_disabled()
    page.fill("#sim-trail-lock", "")                                          # blank lock means none (never zero)
    run_sim(page)
    rulebook = bodies[-1]["rulebook"]
    assert rulebook["daily_loss_limit_usd"] is None and rulebook["trailing_lock_threshold_usd"] is None
    assert query_of(page)["trail_lock"] == "none"
    assert not page.console_errors


def test_a_custom_inline_rulebook_runs_without_saving_and_the_request_carries_every_value(lab, page):
    bodies = simulation_bodies(page)
    open_prop(page, lab)
    page.fill("#sim-profit-target", "3500")
    page.fill("#sim-max-loss", "2250")
    page.fill("#sim-min-days", "3")
    page.check("#sim-dll-enabled")
    page.fill("#sim-dll", "1200")
    run_sim(page)
    rulebook = bodies[-1]["rulebook"]
    assert rulebook == {
        "rulebook_id": "custom", "display_name": "Custom 50K · Modified", "starting_balance_usd": 50000.0, "profit_target_usd": 3500.0,
        "max_loss_usd": 2250.0, "trailing_mode": "eod", "trailing_lock_threshold_usd": 50000.0, "daily_loss_limit_usd": 1200.0,
        "minimum_trading_days": 3,
    }
    provenance = page.locator("#sim-provenance").inner_text()
    assert "Custom 50K · Modified" in provenance
    assert not table_exists(lab["con"], RULEBOOK_TABLE)                      # inline rulebooks never need saving


def test_save_as_reusable_rulebook_lists_it_and_loads_it_back_unmodified(lab, page):
    open_prop(page, lab)
    page.fill("#sim-max-loss", "2250")
    page.fill("#sim-profit-target", "3500")
    page.click(".rb-save summary")
    page.fill("#sim-save-name", "50K tight MLL")
    page.click("#sim-save")
    page.wait_for_function("() => document.querySelector('.rb-save-note')?.textContent.startsWith('Saved as')", timeout=30000)
    assert lab["con"].execute(f"SELECT count(*) FROM {RULEBOOK_TABLE}").fetchone()[0] == 1
    assert page.locator("#sim-rulebook optgroup[label='Saved rulebooks'] option").all_inner_texts() == ["50K tight MLL"]
    saved_id = page.locator("#sim-rulebook").input_value()
    assert saved_id.startswith("PR-") and page.locator(".rb-modified").is_hidden()    # the saved rulebook now IS these values
    assert query_of(page)["rulebook"] == saved_id

    page.select_option("#sim-rulebook", "custom_150k")
    assert values(page)["max_loss"] == "4500"
    page.select_option("#sim-rulebook", saved_id)
    assert values(page)["max_loss"] == "2250" and values(page)["target"] == "3500" and page.locator(".rb-modified").is_hidden()

    page.fill("#sim-save-name", "Same values, new name")                     # semantic identity: the first name wins
    page.click("#sim-save")
    page.wait_for_function("() => document.querySelector('.rb-save-note')?.textContent.includes('already saved')", timeout=30000)
    assert lab["con"].execute(f"SELECT count(*) FROM {RULEBOOK_TABLE}").fetchone()[0] == 1

    page.reload(wait_until="domcontentloaded")                                # a saved rulebook survives reload through the URL
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    assert page.locator("#sim-rulebook").input_value() == saved_id and values(page)["max_loss"] == "2250"
    assert not page.console_errors


def test_an_invalid_rulebook_blocks_running_with_a_clear_message(lab, page):
    open_prop(page, lab)
    page.fill("#sim-max-loss", "60000")
    assert "smaller than the starting balance" in page.locator(".rb-problem").inner_text()
    page.click("#sim-run")
    page.wait_for_selector("#sim-state .candidate-state[data-state='error']", timeout=30000)
    assert "smaller than the starting balance" in page.locator("#sim-state").inner_text()
    assert page.locator("#sim-results").is_hidden()


# ---------------------------------------------------------------------------
# New Research: the same editor, the exact values frozen, hand-off into Simulate
# ---------------------------------------------------------------------------


def configure_tiny_research(page) -> None:
    """The smallest honest search: the baseline, one fixed risk, Original only (a handful of seconds)."""
    page.wait_for_selector("#v2-rulebook-editor .rb-editor", timeout=30000)
    for family in page.locator("[data-v2-family]").all():
        family.uncheck()
    page.select_option("#v2-max-depth", "0")
    page.locator("[data-v2-direction][value='reverse']").uncheck()
    page.fill("#v2-fixed-risk", "200")
    page.fill("#v2-divisors", "")
    page.fill("#v2-floors", "")
    page.select_option("#v2-penalty", "zero")
    page.fill("#v2-screening-starts", "20")
    page.fill("#v2-min-support", "50")


def test_new_research_uses_the_shared_editor_with_the_template_values(lab, page):
    page.goto(f"{lab['url']}/research/v2/new", wait_until="domcontentloaded")
    page.wait_for_selector("#v2-rulebook-editor .rb-editor", timeout=30000)
    assert values(page, "v2") == {
        "preset": "custom_50k", "balance": "50000", "target": "3000", "max_loss": "2000", "min_days": "0",
        "trailing": "eod", "trail_lock": "50000", "dll_on": False, "dll": "",
    }
    assert page.locator("#v2-rulebook option").all_inner_texts()[:3] == ["Custom 50K", "Custom 100K", "Custom 150K"]
    assert page.locator("#v2-rulebook-note").count() == 0                    # the old read-only note is gone
    page.select_option("#v2-rulebook", "custom_150k")
    assert values(page, "v2")["balance"] == "150000" and values(page, "v2")["max_loss"] == "4500"
    page.fill("#v2-max-loss", "4000")
    assert page.locator(".rb-modified").is_visible()
    page.click(".rb-reset")
    assert values(page, "v2")["max_loss"] == "4500" and page.locator(".rb-modified").is_hidden()
    assert not page.console_errors


def test_research_can_be_opened_with_a_template_or_saved_rulebook_preselected(lab, page):
    page.goto(f"{lab['url']}/research/v2/new?rulebook=custom_100k", wait_until="domcontentloaded")
    page.wait_for_selector("#v2-rulebook-editor .rb-editor", timeout=30000)
    assert values(page, "v2")["preset"] == "custom_100k" and values(page, "v2")["balance"] == "100000"
    page.goto(f"{lab['url']}/research/v2/new?rulebook=PR-0000000000000000", wait_until="domcontentloaded")
    page.wait_for_selector("#v2-rulebook-editor .rb-editor", timeout=30000)
    assert "was not found" in page.locator("#research-v2-new-status").inner_text()      # reported, never replaced silently
    assert values(page, "v2")["preset"] == "custom_50k"


def test_the_estimate_and_the_run_reflect_the_edited_rulebook(research_lab, page):
    lab = research_lab
    bodies: list[tuple[str, dict]] = []
    page.on("request", lambda r: bodies.append((r.url, json.loads(r.post_data))) if r.method == "POST" and "/api/research/v2/" in r.url and r.post_data else None)
    page.goto(f"{lab['url']}/research/v2/new", wait_until="domcontentloaded")
    configure_tiny_research(page)
    page.fill("#v2-profit-target", "3500")
    page.fill("#v2-max-loss", "2250")
    page.fill("#v2-min-days", "3")
    page.check("#v2-dll-enabled")
    page.fill("#v2-dll", "1200")
    page.click("#v2-estimate")
    page.wait_for_selector("#v2-plan:not([hidden])", timeout=60000)

    sent = next(body for url, body in bodies if url.endswith("/estimate"))
    assert sent["rulebook"] == {
        "rulebook_id": "custom", "display_name": "Custom 50K · Modified", "starting_balance_usd": 50000.0, "profit_target_usd": 3500.0,
        "max_loss_usd": 2250.0, "trailing_mode": "eod", "trailing_lock_threshold_usd": 50000.0, "daily_loss_limit_usd": 1200.0,
        "minimum_trading_days": 3,
    }
    plan = " ".join(page.locator("#v2-plan").inner_text().split())
    assert "Frozen rulebook: Custom 50K · Modified" in plan
    for needle in ("$3,500 target", "MLL $2,250", "DLL $1,200 session lockout", "3 minimum trading days"):
        assert needle in plan, needle
    assert not page.console_errors


def test_research_result_hands_off_to_simulate_with_every_frozen_value(research_lab, page):
    lab = research_lab
    page.goto(f"{lab['url']}/research/v2/new", wait_until="domcontentloaded")
    configure_tiny_research(page)
    page.fill("#v2-profit-target", "3500")
    page.fill("#v2-max-loss", "2250")
    page.fill("#v2-min-days", "3")
    page.check("#v2-dll-enabled")
    page.fill("#v2-dll", "1200")
    page.check("#v2-one-trade")
    page.click("#v2-run")
    page.wait_for_url("**/research/v2/runs/RV2-*", timeout=240000)
    run_id = urlparse(page.url).path.rsplit("/", 1)[-1]

    stored = json.loads(lab["con"].execute("SELECT config_json FROM research_v2_runs WHERE run_id = ?", [run_id]).fetchone()[0])
    assert stored["rulebook"] == {                                             # frozen: the exact values, no template reference
        "starting_balance_usd": 50000.0, "profit_target_usd": 3500.0, "max_loss_usd": 2250.0, "trailing_mode": "eod",
        "trailing_lock_threshold_usd": 50000.0, "daily_loss_limit_usd": 1200.0, "minimum_trading_days": 3,
    }
    page.wait_for_selector("#v2-results tr td a, #v2-results tr .btn", timeout=60000)
    page.click("#v2-results .btn")
    page.wait_for_selector("#v2-actions button", timeout=30000)
    if page.locator("#v2-actions button:has-text('Save Setup')").is_enabled():     # the hand-off needs the setup saved first
        page.click("#v2-actions button:has-text('Save Setup')")
    page.wait_for_selector("#v2-actions a.btn", timeout=30000)
    page.click("#v2-actions a:has-text('confirmation')")
    page.wait_for_selector("#sim-import:not([hidden])", timeout=60000)
    page.wait_for_selector("#sim-run:not([disabled])", timeout=60000)

    assert urlparse(page.evaluate("() => window.location.href")).path == "/simulate"
    query = query_of(page)
    assert query["from_run"] == run_id and query["setup"].startswith("SD-")
    banner = " ".join(page.locator("#sim-import").inner_text().split()).lower()      # labels are upper-cased by CSS
    for needle in (f"Imported from Research run {run_id}", "Prop Evaluation", "Original", "$50,000 start", "$3,500 target", "MLL $2,250",
                   "locks at $50,000", "DLL $1,200 session lockout", "3 minimum trading days", "One trade per session On",
                   "Fixed $200", "+2R", "2020-01-01"):
        assert needle.lower() in banner, needle
    # The editor shows the same frozen values. They no longer equal any template, so the base is "custom" (no template).
    assert values(page) == {
        "preset": "custom", "balance": "50000", "target": "3500", "max_loss": "2250", "min_days": "3",
        "trailing": "eod", "trail_lock": "50000", "dll_on": True, "dll": "1200",
    }
    assert page.locator(".rb-name").inner_text() == "Custom rulebook" and page.locator(".rb-modified").is_hidden()
    assert page.locator("#sim-one-trade").is_checked() and page.locator("#sim-penalty-profile").input_value() == "zero"
    assert page.locator("#sim-risk-usd").input_value() == "200" and page.locator("#sim-period-start").input_value() == "2020-01-01"
    assert parse_qs(urlparse(page.evaluate("() => window.location.href")).query)["setup"] == [query["setup"]]
