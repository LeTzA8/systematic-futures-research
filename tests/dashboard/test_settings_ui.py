"""Playwright coverage for Settings: Prop Rulebooks (list / new / clone / save / load), Risk Policies, Execution Profiles,
the read-only Data / Signal facts and the embedded System status.

Pages and APIs run against a throwaway DuckDB (see ``test_setup_simulation_ui``); nothing touches data/research.duckdb.
"""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from src.research.prop_rulebooks import RULEBOOK_TABLE  # noqa: E402
from tests.dashboard.test_setup_simulation_ui import (  # noqa: E402,F401  (fixtures reused as-is)
    _seed,
    idle_job_managers,
    lab,
    page,
    served,
    served_run,
)


# Serves the dashboard over views of the canonical Parquet data (data/setups, data/bars), which this repository does not ship.
# The browser test needs that private data, so it is not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


def open_settings(page, lab, section: str = "") -> None:
    page.goto(f"{lab['url']}/settings{section}", wait_until="domcontentloaded")


def test_settings_opens_on_prop_rulebooks_with_the_templates_listed(lab, page):
    open_settings(page, lab)
    page.wait_for_selector("#rb-table-wrap tbody tr", timeout=30000)
    assert page.locator("[data-settings-tab][aria-current='page']").inner_text() == "Prop Rulebooks"
    assert page.locator("[data-settings-tab]").all_inner_texts() == ["Prop Rulebooks", "Risk Policies", "Execution Profiles", "Data / Signal", "System"]
    rows = page.locator("#rb-table-wrap tbody tr")
    assert rows.count() == 3
    first = rows.nth(0).inner_text()
    assert "Custom 50K" in first and "Built-in template" in first and "$50,000" in first and "$2,000" in first and "Off" in first
    assert page.locator("#settings-risk").is_hidden() and page.locator("#rb-editor-panel").is_hidden()
    assert not page.console_errors


def test_new_rulebook_save_then_it_is_listed_and_loadable_into_research_and_simulate(lab, page):
    open_settings(page, lab)
    page.wait_for_selector("#rb-table-wrap tbody tr", timeout=30000)
    page.click("#rb-new")
    page.wait_for_selector("#rb-editor-panel:not([hidden]) .rb-editor")
    assert page.locator("#st-rulebook").input_value() == "custom"                       # a new rulebook starts with no template
    page.fill("#st-max-loss", "2250")
    page.fill("#st-profit-target", "3500")
    page.check("#st-dll-enabled")
    page.fill("#st-dll", "1200")
    assert page.locator(".rb-save").get_attribute("open") is not None                  # the save box is open in Settings
    page.fill("#st-save-name", "50K · $2,250 MLL · DLL $1,200")
    page.click("#st-save")
    page.wait_for_function("() => document.querySelectorAll('#rb-table-wrap tbody tr').length === 4", timeout=30000)
    assert lab["con"].execute(f"SELECT count(*) FROM {RULEBOOK_TABLE}").fetchone()[0] == 1
    saved = page.locator("#rb-table-wrap tbody tr").nth(3)
    text = saved.inner_text()
    assert "50K · $2,250 MLL · DLL $1,200" in text and "$2,250" in text and "$1,200 (session lockout)" in text and "$3,500" in text
    saved_id = lab["con"].execute(f"SELECT rulebook_definition_id FROM {RULEBOOK_TABLE}").fetchone()[0]

    research = saved.locator("a", has_text="Load into Research").get_attribute("href")
    simulate = saved.locator("a", has_text="Load into Simulate").get_attribute("href")
    assert research == f"/research/v2/new?rulebook={saved_id}"
    assert simulate == f"/simulate?mode=prop&rulebook={saved_id}"

    page.goto(f"{lab['url']}{research}", wait_until="domcontentloaded")
    page.wait_for_selector("#v2-rulebook-editor .rb-editor", timeout=30000)
    assert page.locator("#v2-rulebook").input_value() == saved_id and page.locator("#v2-max-loss").input_value() == "2250"
    assert page.locator("#v2-dll").input_value() == "1200" and page.locator(".rb-modified").is_hidden()

    page.goto(f"{lab['url']}{simulate}&setup={lab['setup_id']}", wait_until="domcontentloaded")
    page.wait_for_selector("#sim-run:not([disabled])", timeout=30000)
    assert page.locator("#sim-rulebook").input_value() == saved_id and page.locator("#sim-profit-target").input_value() == "3500"
    assert not page.console_errors


def test_clone_a_template_edits_a_draft_and_saves_a_new_rulebook_leaving_the_template_alone(lab, page):
    open_settings(page, lab)
    page.wait_for_selector("#rb-table-wrap tbody tr", timeout=30000)
    page.locator("#rb-table-wrap tbody tr").nth(1).locator("button", has_text="Clone").click()
    page.wait_for_selector("#rb-editor-panel:not([hidden]) .rb-editor")
    assert "Clone of Custom 100K" in page.locator("#rb-editor-title").inner_text()
    assert page.locator("#st-balance").input_value() == "100000" and page.locator("#st-rulebook").input_value() == "custom_100k"
    page.fill("#st-max-loss", "2500")
    assert page.locator(".rb-modified").is_visible()
    page.fill("#st-save-name", "100K tighter")
    page.click("#st-save")
    page.wait_for_function("() => document.querySelectorAll('#rb-table-wrap tbody tr').length === 4", timeout=30000)
    template = page.locator("#rb-table-wrap tbody tr").nth(1).inner_text()
    assert "Custom 100K" in template and "$3,000" in template and "$2,500" not in template      # the template is unchanged
    row = lab["con"].execute(f"SELECT name, max_loss_usd, provenance_json FROM {RULEBOOK_TABLE}").fetchone()
    assert row[0] == "100K tighter" and row[1] == 2500.0 and "clone" in row[2] and "source_rulebook_definition_id" in row[2]
    assert "Clone of" in page.locator("#rb-table-wrap tbody tr").nth(3).inner_text()


def test_risk_policies_are_listed_and_a_clone_saves_a_new_immutable_policy(lab, page):
    open_settings(page, lab, "#risk")
    page.wait_for_selector("#risk-table-wrap tbody tr", timeout=30000)
    assert page.locator("[data-settings-tab][aria-current='page']").inner_text() == "Risk Policies"
    names = page.locator("#risk-table-wrap tbody tr strong").all_inner_texts()
    assert any(name.startswith("Fixed $200") for name in names) and any("Buffer" in name or "Example" in name for name in names)
    assert page.locator("#settings-rulebooks").is_hidden()
    fixed = page.locator("#risk-table-wrap tbody tr", has_text="Fixed $200").first
    assert "Strategy and Prop" in fixed.inner_text() and "Built-in preset" in fixed.inner_text()
    fixed.locator("button", has_text="Clone").click()
    page.wait_for_selector("#risk-form-panel:not([hidden])")
    assert page.locator("#risk-param-risk_usd").input_value() == "200"
    page.fill("#risk-name", "Fixed $275")
    page.fill("#risk-param-risk_usd", "275")
    page.click("#risk-form button[type='submit']")
    page.wait_for_function("() => document.getElementById('risk-save-note').textContent.startsWith('Saved as')", timeout=30000)
    assert any(name == "Fixed $275" for name in page.locator("#risk-table-wrap tbody tr strong").all_inner_texts())
    assert lab["con"].execute("SELECT count(*) FROM risk_policy_definitions_v1").fetchone()[0] == 1
    assert not page.console_errors


def test_execution_profiles_are_listed_for_inspection_only(lab, page):
    open_settings(page, lab, "#execution")
    page.wait_for_selector("#exec-fees-wrap tbody tr", timeout=30000)
    assert "prop_firm_standard" in page.locator("#exec-fees-wrap").inner_text()
    penalties = page.locator("#exec-penalties-wrap tbody tr")
    assert penalties.count() == 5 and "Moderate" in page.locator("#exec-penalties-wrap").inner_text()
    assert page.locator("#settings-execution input, #settings-execution select, #settings-execution textarea").count() == 0
    assert not page.console_errors


def test_data_signal_is_read_only(lab, page):
    open_settings(page, lab, "#data")
    page.wait_for_selector("#data-body .settings-card", timeout=30000)
    text = page.locator("#data-body").inner_text().lower()
    for needle in ("canonical_setups_v1", "origin gates", "opportunities (setups)", "date coverage", "1m", "1s", "feature catalog version"):
        assert needle in text, needle
    assert "not editable" in text
    assert page.locator("#settings-data input, #settings-data select, #settings-data textarea, #settings-data button").count() == 0
    expected = lab["con"].execute("SELECT count(*) FROM setups").fetchone()[0]
    assert f"{expected:,}" in page.locator("#data-body").inner_text()
    assert page.locator("#data-body a[href='/settings#system']").count() == 1
    assert not page.console_errors


def test_system_status_is_available_inside_settings(lab, page):
    open_settings(page, lab, "#system")
    page.wait_for_function(
        """() => {
            const tone = document.getElementById('system-status')?.dataset.tone;
            return (tone === 'success' || tone === 'warning' || tone === 'error')
                && document.querySelectorAll('#system-jobs-body .status-job').length > 0;
        }""",
        timeout=30000,
    )
    assert page.locator("[data-settings-tab][aria-current='page']").inner_text() == "System"
    assert page.locator("#system-health-body").inner_text().strip() and page.locator("#system-database-body").inner_text().strip()
    page.click("#system-refresh")
    page.wait_for_function("() => document.getElementById('system-checked').textContent.startsWith('Checked')", timeout=30000)
    assert not page.console_errors


def test_sections_are_addressable_by_hash_and_switch_without_reloading(lab, page):
    open_settings(page, lab)
    page.wait_for_selector("#rb-table-wrap tbody tr", timeout=30000)
    page.click("[data-settings-tab='execution']")
    page.wait_for_selector("#settings-execution:not([hidden])")
    assert urlparse(page.evaluate("() => window.location.href")).fragment == "execution"
    assert page.locator("#settings-rulebooks").is_hidden()
    page.go_back()
    page.wait_for_selector("#settings-rulebooks:not([hidden])")
    assert page.locator("[data-settings-tab][aria-current='page']").inner_text() == "Prop Rulebooks"
    open_settings(page, lab, "#nonsense")                                                  # an unknown hash falls back, never a blank page
    page.wait_for_selector("#settings-rulebooks:not([hidden])")


def test_settings_has_no_document_level_horizontal_overflow(lab, page):
    for viewport in ({"width": 1366, "height": 768}, {"width": 1024, "height": 768}):
        page.set_viewport_size(viewport)
        for section, ready in (("", "#rb-table-wrap tbody tr"), ("#risk", "#risk-table-wrap tbody tr"), ("#execution", "#exec-fees-wrap tbody tr"),
                               ("#data", "#data-body .settings-card")):
            open_settings(page, lab, section)
            page.wait_for_selector(ready, timeout=30000)
            assert page.evaluate("() => document.documentElement.scrollWidth - document.documentElement.clientWidth") <= 1, (viewport, section)
