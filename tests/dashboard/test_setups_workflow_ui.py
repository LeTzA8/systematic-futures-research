"""Playwright coverage for the visible pipeline: the five tabs, Setups (cards, matches, opportunity and back) and the
global Research job indicator. Pages run against a throwaway DuckDB; nothing touches data/research.duckdb.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from src.research.research_v2_runner import RunState as ResearchRunState, run_manager as research_manager  # noqa: E402
from tests.dashboard.test_setup_simulation_ui import (  # noqa: E402,F401  (fixtures reused as-is)
    _seed,
    idle_job_managers,
    lab,
    page,
    query_of,
    served,
    served_run,
)


# Serves the dashboard over views of the canonical Parquet data (data/setups, data/bars), which this repository does not ship.
# The browser test needs that private data, so it is not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


def test_the_five_tabs_are_the_whole_navigation_and_each_goes_where_it_says(lab, page):
    page.goto(f"{lab['url']}/strategies/setups", wait_until="domcontentloaded")
    assert page.locator(".shell-nav a").all_inner_texts() == ["Setups", "Simulate", "Research", "Automation", "Settings"]
    assert page.locator(".shell-nav a[aria-current='page']").inner_text() == "Setups"
    for label, path, ready in (("Simulate", "/simulate", "#sim-setup-select"), ("Research", "/research/v2", "#research-v2-runs"),
                               ("Automation", "/automation/runs", "#automation-runs-page"),
                               ("Settings", "/settings", "#settings-page"), ("Setups", "/strategies/setups", "#setup-library")):
        page.locator(".shell-nav a", has_text=re.compile(f"^{label}$")).click()
        page.wait_for_selector(ready, timeout=30000)
        assert urlparse(page.evaluate("() => window.location.href")).path == path
        assert page.locator(".shell-nav a[aria-current='page']").inner_text() == label
    page.goto(f"{lab['url']}/", wait_until="domcontentloaded")                         # the root lands on Setups
    assert urlparse(page.evaluate("() => window.location.href")).path == "/strategies/setups"
    assert not page.console_errors


def test_setup_cards_show_what_a_setup_is_and_every_action(lab, page):
    page.goto(f"{lab['url']}/strategies/setups", wait_until="domcontentloaded")
    page.wait_for_selector(".setup-card", timeout=30000)
    card = page.locator(".setup-card", has_text="ES buys")
    text = card.inner_text()
    expected = lab["con"].execute("SELECT count(*) FROM setups_sequenced WHERE instrument = 'ES' AND side = 'buy'").fetchone()[0]
    assert "UI test setup" in text and f"{expected:,} opportunities" in text and "2" in card.locator("dd").nth(1).inner_text()
    assert re.search(r"\d{4}-\d{2}-\d{2} → \d{4}-\d{2}-\d{2}", text), text                 # date coverage
    assert [a.inner_text() for a in card.locator(".setup-card-actions a").all()] == ["View", "Browse Matches", "Clone", "Simulate"]
    hrefs = card.locator(".setup-card-actions a").evaluate_all("nodes => nodes.map(n => n.getAttribute('href'))")
    base = f"/strategies/setups/{lab['setup_id']}"
    assert hrefs == [base, f"{base}#setup-matches", f"{base}?clone=1", f"/simulate?setup={lab['setup_id']}"]
    assert "Every event in the canonical setup table" in page.locator(".setup-card", has_text="All canonical setups").inner_text()   # its description
    assert "Create Setup" in page.locator(".research-hero .btn").inner_text()
    page.click(".research-hero .btn")
    assert page.locator("#setup-create").is_visible() and page.locator("#setup-builder form").is_visible()
    assert not page.console_errors


def test_create_clone_and_browse_matches_still_work_from_the_setups_page(lab, page):
    page.goto(f"{lab['url']}/strategies/setups", wait_until="domcontentloaded")
    page.wait_for_selector(".setup-card", timeout=30000)
    page.locator(".setup-card", has_text="ES buys").locator("a", has_text="Clone").click()
    page.wait_for_selector("#setup-clone-panel:not([hidden]) form", timeout=30000)
    assert page.locator("#setup-clone-builder input[aria-label='Setup name']").input_value() == "Copy of ES buys"
    page.goto(f"{lab['url']}/strategies/setups", wait_until="domcontentloaded")
    page.wait_for_selector(".setup-card", timeout=30000)
    page.locator(".setup-card", has_text="ES buys").locator("a", has_text="Browse Matches").click()
    page.wait_for_function("() => document.getElementById('setup-matches-status')?.textContent.startsWith('Showing')", timeout=30000)
    assert page.locator("#setup-match-list tbody tr").count() == 25
    assert page.evaluate("() => window.location.hash") == "#setup-matches"
    assert page.locator("#setup-matches").is_visible()


def test_matches_open_the_opportunity_and_lead_back_to_the_setup(lab, page):
    page.goto(f"{lab['url']}/strategies/setups/{lab['setup_id']}", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('setup-matches-status')?.textContent.startsWith('Showing')", timeout=30000)
    first = page.locator("#setup-match-list tbody tr a").first
    opportunity = first.inner_text()
    assert parse_qs(urlparse(first.get_attribute("href")).query)["from_setup"] == [lab["setup_id"]]
    first.click()
    page.wait_for_function("() => (document.getElementById('setup-title')?.textContent || '').trim().length > 1 && document.getElementById('setup-title').textContent.trim() !== '—'", timeout=30000)
    assert page.locator("#setup-title").inner_text().strip() == opportunity
    crumb = page.locator("#opportunity-breadcrumb")
    assert [a.inner_text() for a in crumb.locator("a").all()] == ["Setups", "ES buys", "Matches"]
    assert crumb.locator("[aria-current='page']").inner_text() == "Opportunity"
    assert page.locator("#setups-return-explorer").is_hidden()                              # Explorer is hidden legacy
    assert page.locator(".shell-nav a[aria-current='page']").inner_text() == "Setups"
    assert query_of(page)["from_setup"] == lab["setup_id"]                                   # survives the page's own URL updates

    page.click("#opportunity-back-to-matches")
    page.wait_for_function("() => document.getElementById('setup-matches-status')?.textContent.startsWith('Showing')", timeout=30000)
    assert urlparse(page.evaluate("() => window.location.href")).path == f"/strategies/setups/{lab['setup_id']}"
    assert page.evaluate("() => window.location.hash") == "#setup-matches"
    assert page.locator("#setup-detail-name").inner_text() == "ES buys"
    assert not page.console_errors


def test_an_opportunity_opened_without_a_setup_still_has_a_way_back_to_setups(lab, page):
    page.goto(f"{lab['url']}/setups/SIG-20240102-0001", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('setup-title')?.textContent.trim() === 'SIG-20240102-0001'", timeout=30000)
    crumb = page.locator("#opportunity-breadcrumb")
    assert [a.inner_text() for a in crumb.locator("a").all()] == ["Setups"]
    assert page.locator("#opportunity-back-to-matches").count() == 0


def test_the_global_job_indicator_shows_research_running_with_progress(lab, page, monkeypatch):
    started = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
    monkeypatch.setattr(research_manager, "_state", ResearchRunState(
        status="SCREENING", started_at=started, progress_pct=35.0, stage="screening", stage_label="Screening", message="Screening setups"))
    page.goto(f"{lab['url']}/strategies/setups", wait_until="domcontentloaded")
    page.wait_for_function("() => document.querySelector('[data-job-indicator]').dataset.state === 'running'", timeout=30000)
    indicator = page.locator("[data-job-indicator]")
    assert indicator.inner_text() == "Research · 35.0%"
    assert indicator.get_attribute("href") == "/research"
    monkeypatch.setattr(research_manager, "_state", ResearchRunState())
    page.reload(wait_until="domcontentloaded")
    page.wait_for_function("() => document.querySelector('[data-job-indicator]').textContent === 'Jobs: Idle'", timeout=30000)


def test_the_research_landing_shows_the_active_run_and_can_cancel_it(lab, page, monkeypatch):
    import threading

    started = (datetime.now(timezone.utc) - timedelta(seconds=30)).isoformat()
    monkeypatch.setattr(research_manager, "_state", ResearchRunState(
        status="FULL DISCOVERY", started_at=started, progress_pct=60.0, stage="discovery", stage_label="Full discovery", message="Working"))
    monkeypatch.setattr(research_manager, "_cancel_flag", threading.Event())
    page.goto(f"{lab['url']}/research", wait_until="domcontentloaded")
    page.wait_for_selector("#research-v2-active:not([hidden]) #research-v2-cancel", timeout=30000)
    active = page.locator("#research-v2-active").inner_text().lower()                       # labels are upper-cased by CSS
    assert "research running" in active and "60%" in active
    page.click("#research-v2-cancel")
    page.wait_for_function("() => document.getElementById('research-v2-cancel')?.textContent === 'Cancelling…'", timeout=30000)
    assert research_manager._cancel_flag.is_set()
    assert page.locator(".shell-nav a[aria-current='page']").inner_text() == "Research"
    assert [a.inner_text() for a in page.locator(".research-nav a").all()] == ["Runs", "New Research", "Signal Validation", "Walk-Forward Validation"]
