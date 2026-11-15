"""Synthetic browser tests for Research -> Walk-Forward Validation on a temporary localhost server (no real data)."""
from __future__ import annotations

import threading
from urllib.parse import urljoin

import pytest
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

import src.dashboard.app as dashboard
from src.nested_walkforward.runner import walkforward_validation_manager as manager
from tests.nested_walkforward.test_walkforward import base_kind
from tests.nested_walkforward.world import build_world


@pytest.fixture(scope="module")
def ui_world():
    con, _ = build_world(base_kind)
    yield con
    con.close()


@pytest.fixture
def served(ui_world, monkeypatch):
    monkeypatch.setattr(dashboard, "_db_con", ui_world)
    server = make_server("127.0.0.1", 0, dashboard.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        try:
            yield page, f"http://127.0.0.1:{server.server_port}/research/walkforward-validation"
        finally:
            if manager.is_running():
                manager.cancel_run()
            if manager._thread:
                manager._thread.join(15)
            assert not manager.is_running()
            with manager._lock:
                manager._state = {"status": "IDLE", "message": "Ready", "progress_pct": 0}
                manager._result = None
            browser.close()
            server.shutdown()
            thread.join(5)


def ready(page, url):
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_function("document.getElementById('wf-status').textContent.includes('Data available')")


def test_page_manifest_plan_run_trace_export_refresh_and_mobile(served):
    page, url = served
    errors, console, bad = [], [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: console.append(m.text) if m.type == "error" else None)
    page.on("response", lambda r: bad.append((r.url, r.status)) if r.status >= 400 else None)
    ready(page, url)
    assert page.locator(".research-nav a").all_inner_texts() == ["Runs", "New Research", "Signal Validation", "Walk-Forward Validation"]
    assert page.locator(".research-nav a[aria-current='page']").inner_text() == "Walk-Forward Validation"
    assert page.locator(".shell-nav a").all_text_contents() == ["Setups", "Simulate", "Research", "Automation", "Settings"]
    text = page.locator("[data-nested-walkforward]").inner_text()
    assert "not a pristine prospective experiment" in text and "Not the Combination Walk-Forward" in text
    assert "passed (more)" in page.locator("#wf-ranking").inner_text()
    assert page.locator("#wf-candidates tr").count() == 6 and page.locator("#wf-risks tr").count() == 2
    assert "predefined" in page.locator("#wf-candidates").inner_text() and "retrospective" in page.locator("#wf-candidates").inner_text()
    # nothing is pre-selected: a full schedule is never started implicitly
    years = page.locator("#wf-years input")
    assert years.count() == 2 and page.locator("#wf-years input:checked").count() == 0
    assert page.locator("#wf-run").is_disabled() and page.locator("#wf-plan").is_disabled()
    page.check("#wf-years input[value='2016']")
    page.click("#wf-plan")
    page.locator("#wf-plan-panel").wait_for(state="visible")
    assert page.locator("#wf-folds-plan tr").count() == 1
    plan_text = page.locator("#wf-size").inner_text()
    assert "1 fold(s)" in plan_text and "24 candidate arms" in plan_text and "Coverage complete" in plan_text
    page.click("summary:has-text('Edit or supply the manifest as JSON')")
    page.fill("#wf-manifest", "{ not json")
    assert "not valid JSON" in page.locator("#wf-plan-error").inner_text()
    page.click("#wf-reset")
    page.click("#wf-run")
    page.locator("#wf-results").wait_for(state="visible", timeout=60000)
    assert page.locator("#wf-fold-table tr").count() == 1
    first = page.locator("#wf-fold-table tr").first.inner_text()
    assert first.startswith("2016")
    assert page.locator("#wf-aggregate .research-metric").count() == 7
    assert "Training: arms ranked at Fixed 2R" in page.locator("#wf-trace").inner_text()
    assert page.locator("#wf-trace table").count() >= 3
    assert "SHORTLISTED" in page.locator("#wf-trace").inner_text() and "alias of" in page.locator("#wf-trace").inner_text()
    assert "never feeds any selection" in page.locator("#wf-trace").inner_text()
    assert "Retrospective" in page.locator("#wf-limitations").inner_text()
    export = page.locator("#wf-export").get_attribute("href")
    report = page.request.get(urljoin(url, export)).json()
    assert [f["test_year"] for f in report["folds"]] == [2016] and report["study_id"] in page.locator("#wf-result-note").inner_text()
    study = report["study_id"]
    page.reload(wait_until="domcontentloaded")                       # refresh recovers the current process result
    page.locator("#wf-results").wait_for(state="visible", timeout=30000)
    assert study in page.locator("#wf-result-note").inner_text()
    page.locator("#wf-results").scroll_into_view_if_needed()
    page.screenshot(path="/private/tmp/nested-walkforward-desktop.png", full_page=True)
    page.set_viewport_size({"width": 390, "height": 844})
    assert not page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
    page.screenshot(path="/private/tmp/nested-walkforward-mobile.png")
    assert not errors and not console and not bad, (errors, console, bad)


def test_conflict_cancellation_and_a_failed_worker_are_visible(served, monkeypatch):
    from src.nested_walkforward.engine import WalkForwardCancelled
    page, url = served
    entered, release = threading.Event(), threading.Event()

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(20)
        if kwargs["cancel"]():
            raise WalkForwardCancelled()
        raise ValueError("synthetic worker failure")

    monkeypatch.setattr(manager, "_engine", paused)
    ready(page, url)
    page.check("#wf-years input[value='2016']")
    page.click("#wf-run")
    assert entered.wait(10)
    page.wait_for_function("!document.getElementById('wf-cancel').disabled")
    status = page.evaluate("""async () => {
        const response = await fetch('/api/research/nested-walkforward/run', {method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({test_years: [2017]})});
        return response.status; }""")
    assert status == 409
    page.click("#wf-cancel")
    release.set()
    page.wait_for_function("document.getElementById('wf-status').textContent.startsWith('CANCELLED')")
    assert page.locator("#wf-results").is_hidden() and page.locator("#wf-run").is_enabled()
    entered.clear()
    release.clear()
    page.click("#wf-run")
    assert entered.wait(10)
    release.set()
    page.wait_for_function("document.getElementById('wf-status').textContent.startsWith('FAILED')")
    assert "synthetic worker failure" in page.locator("#wf-status").inner_text() and page.locator("#wf-results").is_hidden()
