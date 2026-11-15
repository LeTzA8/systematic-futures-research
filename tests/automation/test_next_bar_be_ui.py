"""Synthetic browser tests for the Sensitivity section (nested in the Exit Policy Diagnostic), on a temporary localhost server."""
import threading
from urllib.parse import urljoin

import pytest
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

import src.dashboard.app as dashboard
from src.baseline.runner import baseline_manager, exit_diagnostic_manager
from src.sensitivity.runner import next_bar_be_manager as manager
from tests.automation.test_next_bar_be import SCRIPTS
from tests.sensitivity.world import build_controlled_world, freeze_source


@pytest.fixture(scope="module")
def ui_world():
    built = build_controlled_world(SCRIPTS)
    yield built
    built["con"].close()


@pytest.fixture
def served(ui_world, monkeypatch):
    req, _ = freeze_source(ui_world, "original")
    monkeypatch.setattr(dashboard, "_db_con", ui_world["con"])
    server = make_server("127.0.0.1", 0, dashboard.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        try:
            yield page, f"http://127.0.0.1:{server.server_port}/automation/runs/{req.run_id}/results/{req.result_id}"
        finally:
            for m in (manager, exit_diagnostic_manager, baseline_manager):
                if m.is_running():
                    m.cancel_run()
                if m._thread:
                    m._thread.join(10)
                assert not m.is_running()
                with m._lock:
                    m._state = {"status": "IDLE", "message": "Ready", "progress_pct": 0}
                    m._result = None
            browser.close()
            server.shutdown()
            thread.join(5)


def open_panel(page, url):
    page.goto(url, wait_until="domcontentloaded")
    page.locator("#exit-diagnostic-panel > summary").click()
    page.locator("#next-bar-be-panel > summary").click()
    page.wait_for_function("!document.getElementById('next-bar-be-start').disabled")


def test_scenarios_tables_charts_period_export_refresh_workload_and_mobile(served):
    page, url = served
    errors, bad_responses, console = [], [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: console.append(m.text) if m.type == "error" else None)
    page.on("response", lambda r: bad_responses.append((r.url, r.status)) if r.status >= 400 else None)
    open_panel(page, url)
    text = page.locator("#next-bar-be-section").inner_text()
    assert "S3 — Documented next-bar BE" in text and "BE threshold remains +2.25R" in text
    assert "NO_EXIT remains unchanged" in text
    assert page.locator("#next-bar-be-scenarios tr").count() == 2
    assert "Managed 3R / original" in page.locator("#next-bar-be-mapping").inner_text()
    page.select_option("#next-bar-be-trials", "10")
    assert "Planned: 96 chronological account evaluations" in page.locator("#next-bar-be-workload").inner_text()   # 8 x (2 + 10)
    page.click("#next-bar-be-start")
    page.locator("#next-bar-be-results").wait_for(state="visible", timeout=30000)
    assert page.locator("#next-bar-be-management tr").count() == 2
    assert page.locator("#next-bar-be-effects tr").count() == 3
    assert page.locator("#next-bar-be-exposure tr").count() == 12
    assert page.locator("#next-bar-be-bars tr").count() == 6
    assert page.locator("#next-bar-be-economics tr").count() == 18
    assert page.locator("#next-bar-be-charts svg").count() == 4
    assert page.locator("#next-bar-be-charts").evaluate("(el) => getComputedStyle(el).display") == "grid"
    rows = page.locator("#next-bar-be-management tr").all_inner_texts()
    assert rows[0].startswith("S0 · Current simulator") and rows[1].startswith("S3 — Documented next-bar BE")
    assert "documented next-bar BE policy" in page.locator("#next-bar-be-result-note").inner_text()
    assert page.locator("#next-bar-be-robustness li").count() >= 3
    export = page.locator("#next-bar-be-export").get_attribute("href")
    report = page.request.get(urljoin(url, export)).json()
    assert report["request"]["trials"] == 10 and set(report["periods"]["discovery"]["scenarios"]) == {"S0", "S3"}
    page.select_option("#next-bar-be-period", "confirmation")
    assert "S0 · Current simulator" in page.locator("#next-bar-be-management").inner_text()
    study = report["study_id"]
    open_panel(page, url)                                    # a refresh recovers the current process result
    page.locator("#next-bar-be-results").wait_for(state="visible", timeout=30000)
    assert study in page.locator("#next-bar-be-result-note").inner_text()
    page.select_option("#next-bar-be-trials", "10")
    page.fill("#next-bar-be-seed", "123")
    page.click("#next-bar-be-start")
    page.wait_for_function(
        "old => document.getElementById('next-bar-be-result-note').textContent.startsWith('NBBE-') && "
        "!document.getElementById('next-bar-be-results').hidden && !document.getElementById('next-bar-be-result-note').textContent.includes(old)",
        arg=study)
    page.locator("#next-bar-be-section").scroll_into_view_if_needed()
    page.screenshot(path="/private/tmp/next-bar-be-desktop.png")
    page.set_viewport_size({"width": 390, "height": 844})
    assert not page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
    page.locator("#next-bar-be-form").scroll_into_view_if_needed()
    page.screenshot(path="/private/tmp/next-bar-be-mobile.png")
    # the existing studies are untouched and navigation is unchanged
    page.locator("#exit-diagnostic-results").wait_for(state="hidden")
    assert page.locator(".shell-nav a").all_text_contents() == ["Setups", "Simulate", "Research", "Automation", "Settings"]
    assert not errors and not console and not bad_responses, (errors, console, bad_responses)


def test_conflicting_duplicate_and_cancelled_requests_and_a_failed_worker(served, monkeypatch):
    from src.baseline.engine import BaselineCancelled
    page, url = served
    entered, release = threading.Event(), threading.Event()
    state = {"mode": "cancel"}

    def paused(*args, **kwargs):
        entered.set()
        assert release.wait(20)
        if kwargs["cancel"]():
            raise BaselineCancelled()
        raise ValueError("synthetic worker failure")

    monkeypatch.setattr(manager, "_engine", paused)
    open_panel(page, url)
    page.select_option("#next-bar-be-trials", "10")
    page.click("#next-bar-be-start")
    assert entered.wait(10)
    page.wait_for_function("!document.getElementById('next-bar-be-cancel').disabled")
    conflict = page.evaluate("""async () => {
        const base = location.pathname.replace('/automation/runs', '/api/automation/runs') + '/next-bar-be';
        const options = await (await fetch(base + '/options')).json();
        const response = await fetch(base + '/run', {method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({seed: 7, trials: 10, source_digest: options.source_digest})});
        return response.status; }""")
    assert conflict == 409                                    # a conflicting request is refused while one is active
    page.click("#next-bar-be-cancel")
    release.set()
    page.wait_for_function("document.getElementById('next-bar-be-status').textContent.startsWith('CANCELLED')")
    assert page.locator("#next-bar-be-results").is_hidden()
    entered.clear()
    release.clear()
    page.click("#next-bar-be-start")
    assert entered.wait(10)
    release.set()
    page.wait_for_function("document.getElementById('next-bar-be-status').textContent.startsWith('FAILED')")
    assert "synthetic worker failure" in page.locator("#next-bar-be-status").inner_text()
    assert page.locator("#next-bar-be-start").is_enabled()
