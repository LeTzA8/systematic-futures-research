"""Synthetic browser tests for the Sensitivity section (nested in the Exit Policy Diagnostic), on a temporary localhost server."""
import threading
from urllib.parse import urljoin

import pytest
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server

import src.dashboard.app as dashboard
from src.baseline.runner import baseline_manager, exit_diagnostic_manager
from src.sensitivity.runner import sensitivity_manager as manager
from tests.automation.test_sensitivity import CONFIRMATION, DISCOVERY
from tests.sensitivity.world import build_controlled_world, freeze_source


@pytest.fixture(scope="module")
def ui_world():
    built = build_controlled_world(DISCOVERY + CONFIRMATION)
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
    page.locator("#sensitivity-panel > summary").click()
    page.wait_for_function("!document.getElementById('sensitivity-start').disabled")


def test_scenarios_tables_charts_period_export_refresh_workload_and_mobile(served):
    page, url = served
    errors, bad_responses, console = [], [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: console.append(m.text) if m.type == "error" else None)
    page.on("response", lambda r: bad_responses.append((r.url, r.status)) if r.status >= 400 else None)
    open_panel(page, url)
    text = page.locator("#sensitivity-section").inner_text()
    assert "not confidence intervals" in text and "S1 · Adverse plausible resolution" in text and "S2 · Favourable plausible resolution" in text
    assert "NO_EXIT is unchanged in every scenario" in text
    assert page.locator("#sensitivity-scenarios tr").count() == 3
    assert "Managed 3R / original" in page.locator("#sensitivity-mapping").inner_text()
    page.select_option("#sensitivity-trials", "10")
    assert "Planned: 216 chronological account evaluations" in page.locator("#sensitivity-workload").inner_text()   # 18 x (2 + 10)
    page.click("#sensitivity-start")
    page.locator("#sensitivity-results").wait_for(state="visible", timeout=30000)
    assert page.locator("#sensitivity-management tr").count() == 3
    assert page.locator("#sensitivity-effects tr").count() == 6
    assert page.locator("#sensitivity-exposure tr").count() == 18
    assert page.locator("#sensitivity-bars tr").count() == 6
    assert page.locator("#sensitivity-charts svg").count() == 7
    assert page.locator("#sensitivity-charts").evaluate("(el) => getComputedStyle(el).display") == "grid"
    rows = page.locator("#sensitivity-management tr").all_inner_texts()
    assert rows[0].startswith("S0 · Current simulator") and rows[1].startswith("S1 · Adverse plausible") and rows[2].startswith("S2 · Favourable plausible")
    assert "scenario sensitivity only" in page.locator("#sensitivity-result-note").inner_text()
    assert page.locator("#sensitivity-robustness li").count() >= 3
    export = page.locator("#sensitivity-export").get_attribute("href")
    report = page.request.get(urljoin(url, export)).json()
    assert report["request"]["trials"] == 10 and set(report["periods"]["discovery"]["scenarios"]) == {"S0", "S1", "S2"}
    page.select_option("#sensitivity-period", "confirmation")
    assert "S0 · Current simulator" in page.locator("#sensitivity-management").inner_text()
    study = report["study_id"]
    open_panel(page, url)                                    # a refresh recovers the current process result
    page.locator("#sensitivity-results").wait_for(state="visible", timeout=30000)
    assert study in page.locator("#sensitivity-result-note").inner_text()
    page.select_option("#sensitivity-trials", "10")
    page.fill("#sensitivity-seed", "123")
    page.click("#sensitivity-start")
    page.wait_for_function(
        "old => document.getElementById('sensitivity-result-note').textContent.startsWith('SENS-') && "
        "!document.getElementById('sensitivity-results').hidden && !document.getElementById('sensitivity-result-note').textContent.includes(old)",
        arg=study)
    page.locator("#sensitivity-section").scroll_into_view_if_needed()
    page.screenshot(path="/private/tmp/sensitivity-desktop.png")
    page.set_viewport_size({"width": 390, "height": 844})
    assert not page.evaluate("document.documentElement.scrollWidth > window.innerWidth")
    page.locator("#sensitivity-form").scroll_into_view_if_needed()
    page.screenshot(path="/private/tmp/sensitivity-mobile.png")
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
    page.select_option("#sensitivity-trials", "10")
    page.click("#sensitivity-start")
    assert entered.wait(10)
    page.wait_for_function("!document.getElementById('sensitivity-cancel').disabled")
    conflict = page.evaluate("""async () => {
        const base = location.pathname.replace('/automation/runs', '/api/automation/runs') + '/sensitivity';
        const options = await (await fetch(base + '/options')).json();
        const response = await fetch(base + '/run', {method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({seed: 7, trials: 10, source_digest: options.source_digest})});
        return response.status; }""")
    assert conflict == 409                                    # a conflicting request is refused while one is active
    page.click("#sensitivity-cancel")
    release.set()
    page.wait_for_function("document.getElementById('sensitivity-status').textContent.startsWith('CANCELLED')")
    assert page.locator("#sensitivity-results").is_hidden()
    entered.clear()
    release.clear()
    page.click("#sensitivity-start")
    assert entered.wait(10)
    release.set()
    page.wait_for_function("document.getElementById('sensitivity-status').textContent.startsWith('FAILED')")
    assert "synthetic worker failure" in page.locator("#sensitivity-status").inner_text()
    assert page.locator("#sensitivity-start").is_enabled()
