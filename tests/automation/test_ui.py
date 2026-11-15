"""Playwright coverage for the Automation workflow, against the synthetic world (no Parquet files needed).

Research candidates -> New Automation (planner) -> Run -> Run page (filter / group / page) -> Result -> Load in Simulate
(exact policy, never auto-run) -> Run Simulation manually.  The app runs in TESTING mode, so ``POST /api/automation/run`` executes
synchronously (the background runner, progress and cancellation are covered in tests/automation/test_engine.py).  Everything is
an in-memory DuckDB: nothing touches data/research.duckdb.
"""

from __future__ import annotations

import json
import re
import threading
from urllib.parse import parse_qs, urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402
from src.automation.runner import AutomationRunState, automation_manager  # noqa: E402
from tests.automation.conftest import DISCOVERY_END, RESEARCH_RUN_ID  # noqa: E402
from tests.dashboard.test_stage6_workspaces_ui import idle_job_managers, page  # noqa: E402,F401  (fixtures reused as-is)


@pytest.fixture
def served(world, monkeypatch):
    monkeypatch.setattr(dashboard_app, "_db_con", world["con"])
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {**world, "url": f"http://127.0.0.1:{server.server_port}"}
    finally:
        server.shutdown()
        thread.join(timeout=5)


def set_checks(page, container: str, wanted: list[str]) -> None:
    for box in page.locator(f"#{container} input[type=checkbox]").all():
        want = box.get_attribute("value") in wanted
        if box.is_checked() != want:
            box.set_checked(want)


def toggle_strategy(page, strategy: str, on: bool = True) -> None:
    box = page.locator(f".auto-strategy[data-strategy='{strategy}'] .auto-strategy-toggle")
    if box.is_checked() != on:
        box.set_checked(on)


def add_custom(page, container: str, value: str) -> None:
    page.fill(f"#{container} .chip-add input", value)
    page.click(f"#{container} .chip-add button")


def number(page, selector: str) -> int:
    return int(page.locator(selector).inner_text().replace(",", "").strip())


def open_planner(page, served, query: str = "source=research_run&research_run=" + RESEARCH_RUN_ID) -> None:
    page.goto(f"{served['url']}/automation/new?{query}", wait_until="domcontentloaded")
    page.wait_for_function("() => document.querySelectorAll('#auto-strategies .auto-strategy').length === 6", timeout=60000)
    page.fill("#auto-discovery-end", DISCOVERY_END)            # the synthetic population runs 2016..2019
    page.dispatch_event("#auto-discovery-end", "change")


def wait_total(page, total: int) -> None:
    page.wait_for_function(f"() => document.getElementById('size-total-configs').textContent.replace(/,/g, '').trim() === '{total}'", timeout=60000)


def bounded_space(page) -> None:
    """Target 2R; fixed target + break-even @1R + R trail (1R arm, 0.5R distance); account rules all neutral: 3 exits."""
    set_checks(page, "auto-target-rs", ["2"])
    toggle_strategy(page, "fixed_target", True)
    toggle_strategy(page, "break_even", True)
    toggle_strategy(page, "r_trail", True)
    page.evaluate("""() => {
        const pick = (strategy, param, wanted) => document.querySelectorAll(`.auto-strategy[data-strategy='${strategy}'] [data-strategy-param='${param}'] input[type=checkbox]`)
            .forEach((box) => { box.checked = wanted.includes(box.value); });
        pick('break_even', 'be_arm_rs', ['1']);
        pick('r_trail', 'trail_arm_rs', ['1']);
        pick('r_trail', 'trail_distance_rs', ['0.5']);
        document.getElementById('auto-strategies').dispatchEvent(new Event('change', { bubbles: true }));   // tell the planner
    }""")


# --- planner ---------------------------------------------------------------------------------------------------------------------------


def test_the_planner_sizes_the_exact_conditional_grid_server_side_and_counts_exclusions(served, page):
    open_planner(page, served)
    page.wait_for_function("() => document.getElementById('auto-candidate-count').textContent.includes(': 2')", timeout=60000)
    assert "Pareto" in page.locator("#auto-selection").inner_text()
    set_checks(page, "auto-target-rs", ["2"])
    toggle_strategy(page, "break_even")
    toggle_strategy(page, "r_trail")
    # 2 candidates x (fixed 1 + BE arms {0.5, 0.75, 1, 1.25, 1.5} + R trail arms {0.5, 1, 1.5} x 5 distances) x 1 account config
    wait_total(page, 2 * (1 + 5 + 15))
    assert number(page, "#size-candidates") == 2 and number(page, "#size-exits") == 21 and number(page, "#size-accounts") == 1
    assert number(page, "#size-per-candidate") == 21
    rows = {r.get_attribute("data-strategy"): r.inner_text() for r in page.locator("#size-breakdown tr").all()}
    assert re.search(r"Break Even\s+5\s+2\b", rows["break_even"]) and re.search(r"R Trail\s+15\s+15\b", rows["r_trail"])
    # A custom target is exact (1.25R is not rounded to 1.5R) and re-sizes the conditional grid.
    add_custom(page, "auto-target-rs", "1.25")
    assert page.locator("#auto-target-rs label", has_text="1.25R").count() == 1
    wait_total(page, 2 * (21 + 1 + 3 + 10))                                  # + fixed, BE {0.5,0.75,1}, R trail {0.5,1} x 5
    # Account rules multiply the product; fractions of the MLL are resolved to exact dollars.
    set_checks(page, "auto-dll-usd", ["off", "1000"])
    add_custom(page, "auto-dll-fractions", "0.25")
    page.wait_for_function("() => document.getElementById('auto-dll-resolved').textContent.includes('$500')", timeout=30000)
    assert "25% MLL of $2,000 = $500" in page.locator("#auto-dll-resolved").inner_text()
    wait_total(page, 2 * 35 * 3)
    assert number(page, "#size-accounts") == 3
    assert number(page, "#size-disc-starts") > 0 and number(page, "#size-conf-starts") > 0
    assert "managed replays" in page.locator("#size-managed-note").inner_text()
    assert not page.console_errors


def test_large_experiments_warn_but_never_block(served, page):
    open_planner(page, served)
    page.click("input[name=auto-selection][value=all_retained]")
    page.wait_for_function("() => document.getElementById('auto-candidate-count').textContent.includes(': 4')", timeout=60000)
    set_checks(page, "auto-target-rs", [f"{v:g}" for v in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)])
    for strategy in ("break_even", "r_trail", "prev_bar_trail", "be_then_trail", "profit_lock"):
        toggle_strategy(page, strategy)
    set_checks(page, "auto-dll-usd", ["off", "500", "750", "1000"])
    set_checks(page, "auto-min-days", ["0", "1", "2", "3", "5"])
    page.wait_for_function("() => !document.getElementById('size-warning').hidden", timeout=60000)
    assert number(page, "#size-total-configs") >= 25000
    assert re.search(r"(Very large|Large) experiment", page.locator("#size-warning").inner_text())
    assert page.locator("#auto-run-btn").is_enabled()                         # warned, never blocked
    assert not page.console_errors


def test_missing_replay_coverage_is_listed_by_candidate_and_blocks_the_run_without_substitution(served, page):
    open_planner(page, served)
    page.wait_for_function("() => document.getElementById('auto-candidate-count').textContent.includes(': 2')", timeout=60000)
    set_checks(page, "auto-target-rs", ["1.5", "2"])
    toggle_strategy(page, "fixed_target", True)
    wait_total(page, 2 * 2)
    page.click("#auto-coverage-btn")
    page.wait_for_function("() => document.getElementById('auto-coverage-status').dataset.tone === 'error'", timeout=120000)
    status = page.locator("#auto-coverage-status").inner_text()
    assert "lack replay coverage" in status and "never substitute" in status
    missing = [li.inner_text() for li in page.locator("#auto-coverage-list li[data-status='missing']").all()]
    assert len(missing) == 2 and all("1.5R fixed target" in m and "✗ Missing" in m for m in missing)
    assert any("ES setups" in d.inner_text() for d in page.locator("#auto-coverage-list details").all())
    assert page.locator("#auto-coverage-list li[data-status='complete']").count() == 2          # 2R is stored for both
    page.click("#auto-run-btn")
    page.wait_for_function("() => !document.getElementById('auto-form-error').hidden", timeout=120000)
    assert "lack replay coverage" in page.locator("#auto-form-error").inner_text()
    assert not [u for m, u in page.requests if m == "POST" and u.endswith("/api/automation/run")]


def test_single_result_and_manual_candidates_are_chosen_explicitly(served, page):
    open_planner(page, served, f"source=research_result&research_run={RESEARCH_RUN_ID}&research_result=RR-NQ-ORIG-F500")
    page.wait_for_function("() => document.getElementById('auto-candidate-count').textContent.includes(': 1')", timeout=60000)
    page.wait_for_selector("#auto-candidates-body tr")
    row = page.locator("#auto-candidates-body tr").inner_text()
    assert "NQ setups" in row and "Original" in row and "Fixed $500" in row and "RR-NQ-ORIG-F500" in row

    page.click("#auto-source-mode button[data-source=manual]")
    page.wait_for_function("() => document.getElementById('size-total-configs').textContent.trim() === '—'", timeout=30000)
    page.click("#auto-manual-add")                                                       # nothing chosen: refused
    assert "does not search them" in page.locator("#auto-candidates-error").inner_text()
    page.select_option("#auto-manual-setup", served["es"])
    page.select_option("#auto-manual-risk", index=1)
    page.select_option("#auto-manual-direction", "reverse")
    page.click("#auto-manual-add")
    page.wait_for_function("() => document.getElementById('auto-candidate-count').textContent.includes(': 1')", timeout=60000)
    assert "reverse" in page.locator("#auto-manual-list").inner_text()
    row = page.locator("#auto-candidates-body tr").inner_text()
    assert "Reverse" in row and "ES setups" in row
    assert not page.console_errors


def test_selecting_research_candidates_manually_counts_only_the_chosen_ones(served, page):
    open_planner(page, served)
    page.click("input[name=auto-selection][value=selected]")
    page.wait_for_selector("#auto-pick-body tr")
    assert page.locator("#auto-pick-body tr").count() == 4
    assert page.locator("#auto-candidate-count").inner_text() == "Research candidates selected: 0"
    page.check("#auto-pick-body input[data-result='RR-NQ-ORIG-F300']")
    page.check("#auto-pick-body input[data-result='RR-NQ-ORIG-F500']")
    page.wait_for_function("() => document.getElementById('auto-candidate-count').textContent.includes(': 2')", timeout=60000)
    assert "NQ setups" in page.locator("#auto-candidates-body").inner_text()
    page.fill("#auto-pick-filter", "reverse")
    assert page.locator("#auto-pick-body tr").count() == 1
    assert not page.console_errors


# --- run -> inspect -> hand off to Simulate ----------------------------------------------------------------------------------------


def paths_drawn(page) -> bool:
    """The shared chart draws EVERY account path on one canvas: the base canvas must actually hold ink."""
    return page.evaluate("""() => {
        const canvas = document.querySelector('#prop-curves canvas.prop-paths-base');
        if (!canvas || !canvas.width || !canvas.height) return false;
        const data = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height).data;
        let ink = 0;
        for (let i = 3; i < data.length; i += 4) if (data[i] > 0) ink++;
        return ink > 1000;
    }""")


def test_run_the_batch_inspect_filter_group_and_load_in_simulate_without_auto_running(served, page):
    open_planner(page, served)
    page.wait_for_function("() => document.getElementById('auto-candidate-count').textContent.includes(': 2')", timeout=60000)
    bounded_space(page)
    wait_total(page, 2 * 3)
    page.click("#auto-run-btn")
    page.wait_for_url(re.compile(r"/automation/runs/AUT-[0-9a-f]+$"), timeout=300000)
    run_url = page.url
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 6", timeout=60000)

    # The frozen run: fixed candidates with provenance, the exact search space, fixed execution.
    assert "Run AUT-" in page.locator("#auto-run-title").inner_text()
    assert "2 Research candidates" in page.locator("#auto-run-sub").inner_text()
    frozen = page.locator("#auto-frozen-space").inner_text()
    assert "Pareto candidates" in frozen and "R Trail" in frozen and "Break Even" in frozen and "Moderate" in frozen and "managed-exit-v1" in frozen
    assert page.locator("#auto-frozen-candidates tbody tr").count() == 2
    assert page.locator("#auto-frozen-candidates a[href*='/research/v2/runs/']").count() == 2
    assert page.locator("#auto-run-backlinks a", has_text="Back to Research Run").count() == 1

    # Default order: Discovery pass rate, highest first; Confirmation is a labelled evaluation column.
    discovery = [float(c.inner_text().rstrip("%")) for c in page.locator("#auto-results-body tr td:nth-child(10)").all()]
    assert discovery == sorted(discovery, reverse=True)
    assert page.locator("th[data-sort=discovery_pass_pct]").get_attribute("data-active") == "1"
    assert "evaluation" in page.locator("th[data-sort=confirmation_pass_pct]").inner_text()
    first = page.locator("#auto-results-body tr").first.inner_text()
    assert "ES setups" in first and re.search(r"Fixed target|Break-even|R trail", first)
    assert "Best" not in page.locator("#auto-results-table").inner_text() and "Optimal" not in page.content()

    # Server-side filters.
    page.select_option("#filter-exit_strategy", "r_trail")
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 2", timeout=30000)
    assert all("R trail" in r.inner_text() for r in page.locator("#auto-results-body tr").all())
    page.select_option("#filter-direction", "reverse")
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 1", timeout=30000)
    page.click("#filter-reset-btn")
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 6", timeout=30000)

    # Grouping by Research candidate.
    page.click("#auto-view-toggle button[data-view=groups]")
    page.wait_for_function("() => document.querySelectorAll('#auto-groups-body tr').length === 2", timeout=30000)
    group_text = page.locator("#auto-groups-table").inner_text()
    assert "Highest Discovery pass rate within this candidate" in group_text and "(evaluation)" in group_text
    page.click("#auto-groups-body tr:first-child button[data-show-candidate]")
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 3", timeout=30000)

    # Pagination is server-side and bounded.
    page.click("#filter-reset-btn")
    page.select_option("#auto-page-size", "25")
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 6", timeout=30000)
    assert "Page 1 of 1" in page.locator("#auto-page-info").inner_text() and "6 configurations" in page.locator("#auto-page-info").inner_text()
    api_urls = [u for m, u in page.requests if "/api/automation/runs/AUT-" in u and "page_size" in u]
    assert api_urls and all(int(parse_qs(urlparse(u).query)["page_size"][0]) <= 200 for u in api_urls)

    # Inspect one R-trail deployment.
    page.select_option("#filter-exit_strategy", "r_trail")
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 2", timeout=30000)
    page.locator("#auto-results-body tr").first.locator("a", has_text="Inspect").click()
    page.wait_for_url(re.compile(r"/results/AR-"), timeout=60000)
    page.wait_for_function("() => !document.getElementById('auto-res-sim-container').hidden", timeout=300000)
    result_url = page.url
    candidate = page.locator("#auto-res-candidate").inner_text()
    deployment = page.locator("#auto-res-deployment").inner_text()
    assert "ES setups" in candidate and RESEARCH_RUN_ID in candidate and "RR-ES" in candidate
    assert "R Trail" in deployment and "1R" in deployment and "0.5R" in deployment and "R distance" in deployment and "Not searched" in deployment
    assert "Moderate" in page.locator("#auto-res-fixed").inner_text() and "managed-exit-v1" in page.locator("#auto-res-fixed").inner_text()
    assert "Ambiguous share" in page.locator("#auto-res-mix").inner_text()
    assert page.locator("#auto-back-candidate").is_visible() and page.locator("#auto-back-research-run").is_visible()
    assert page.locator("#auto-back-candidate").get_attribute("href").startswith(f"/research/v2/runs/{RESEARCH_RUN_ID}/results/RR-ES")
    assert page.locator("#auto-back-run").get_attribute("href") == urlparse(run_url).path
    assert paths_drawn(page)                                                  # ALL eligible account paths, the shared chart
    page.click("#btn-period-confirmation")
    page.wait_for_function("() => document.getElementById('auto-res-period-info').textContent.startsWith('Confirmation period')", timeout=60000)
    page.wait_for_function("() => !document.getElementById('auto-res-sim-container').hidden", timeout=300000)
    assert paths_drawn(page)

    # Load in Simulate: the exact policy, configured but NOT run.
    page.click("#auto-res-load-sim-btn")
    page.wait_for_url(re.compile(r"/simulate\?"), timeout=60000)
    params = {k: v[0] for k, v in parse_qs(urlparse(page.url).query).items()}
    assert params["exit"] == "r_trail" and params["trail_arm"] == "1.0" and params["trail_dist"] == "0.5" and params["mode"] == "prop"
    assert params["from_run"].startswith("AUT-") and params["setup"] == served["es"]
    page.wait_for_selector("#sim-form:not([hidden])", timeout=60000)
    page.wait_for_selector("#sim-import:not([hidden])")
    imported = page.locator("#sim-import").inner_text()
    assert "Imported from Automation run" in imported and "exit management" in imported.lower() and "R Trail" in imported
    assert page.locator("#sim-exit").input_value() == "r_trail" and page.locator("#sim-exit-trail-arm").input_value() == "1.0"
    assert page.locator("#sim-exit-trail-dist").input_value() == "0.5" and page.locator("#sim-exit-be-arm").is_hidden()
    assert not [u for m, u in page.requests if m == "POST" and u.endswith("/api/simulations")]       # never auto-run
    with page.expect_response(re.compile(r"/api/simulations$"), timeout=300000) as response_info:
        page.click("#sim-run")
    simulated = response_info.value.json()
    page.wait_for_selector("#sim-results:not([hidden])", timeout=300000)
    assert simulated["exit_management"]["strategy"] == "r_trail" and simulated["summary"]["evaluations"] > 0
    assert "exit management" in page.locator("#sim-provenance").inner_text().lower()
    assert not page.console_errors, page.console_errors


def test_the_simulate_page_runs_every_exit_strategy_manually_and_refuses_invalid_ones(served, page):
    base = f"{served['url']}/simulate?setup={served['es']}&mode=prop&target_r=2.0&period=2016-01-01..2019-12-31"
    page.goto(f"{base}&exit=break_even&be_arm=2.5", wait_until="domcontentloaded")          # 2.5R is not below the 2R target
    page.wait_for_selector("#sim-form:not([hidden])", timeout=60000)
    assert "must be strictly below" in page.locator("#sim-load-state").inner_text() and "Using the fixed target" in page.locator("#sim-load-state").inner_text()
    assert page.locator("#sim-exit").input_value() == "fixed_target" and page.locator("#sim-exit-params").is_hidden()

    page.select_option("#sim-exit", "be_then_trail")
    assert page.locator("#sim-exit-be-arm").is_visible() and page.locator("#sim-exit-trail-arm").is_visible() and page.locator("#sim-exit-lock").is_hidden()
    page.select_option("#sim-exit-trail-mode", "prev_bar")
    assert page.locator("#sim-exit-trail-dist").is_hidden()                                    # a previous-bar trail has no distance
    page.fill("#sim-exit-be-arm", "1.5")
    page.fill("#sim-exit-trail-arm", "1.0")                                                    # trail arm before the BE arm
    page.click("#sim-run")
    page.wait_for_selector("#sim-state:not([hidden])")
    assert "at or after the break-even arm" in page.locator("#sim-state").inner_text()
    assert not [u for m, u in page.requests if m == "POST" and u.endswith("/api/simulations")]
    page.fill("#sim-exit-trail-arm", "1.5")
    page.wait_for_function("() => new URLSearchParams(location.search).get('exit') === 'be_then_trail'")
    query = {k: v[0] for k, v in parse_qs(urlparse(page.url).query).items()}
    assert query["be_arm"] == "1.5" and query["trail_arm"] == "1.5" and query["trail_mode"] == "prev_bar" and "trail_dist" not in query
    with page.expect_response(re.compile(r"/api/simulations$"), timeout=300000) as info:
        page.click("#sim-run")
    body = info.value.json()
    assert body["exit_management"]["trail_mode"] == "prev_bar" and body["simulation"]["execution_policy"]["exit_management"]["strategy"] == "be_then_trail"
    page.wait_for_selector("#sim-results:not([hidden])", timeout=300000)
    assert "BE @ 1.5R" in page.locator("#sim-provenance").inner_text()
    # Strategy mode keeps the stored break-even lens and does not offer exit management.
    page.click("#sim-mode button[data-mode=strategy]")
    assert page.locator("#sim-exit-wrap").is_hidden()
    assert not page.console_errors, page.console_errors


# --- Research entry points and the Jobs indicator ----------------------------------------------------------------------------------


def test_research_pages_offer_automate_research_run_and_automate_this_candidate(served, page):
    html = page.request.get(f"{served['url']}/research/v2/runs/{RESEARCH_RUN_ID}").text()
    assert "Automate Research Run" in html and f"/automation/new?source=research_run&amp;research_run={RESEARCH_RUN_ID}" in html
    page.goto(f"{served['url']}/research/v2/runs/{RESEARCH_RUN_ID}/results/RR-ES-REV-BUF3", wait_until="domcontentloaded")
    page.wait_for_selector("#v2-automate-candidate", timeout=60000)
    link = page.locator("#v2-automate-candidate")
    assert link.inner_text() == "Automate This Candidate"
    assert link.get_attribute("href") == f"/automation/new?source=research_result&research_run={RESEARCH_RUN_ID}&research_result=RR-ES-REV-BUF3"
    link.click()
    page.wait_for_function("() => document.getElementById('auto-candidate-count')?.textContent.includes(': 1')", timeout=60000)
    assert "Reverse" in page.locator("#auto-candidates-body").inner_text()


def test_a_running_automation_job_shows_in_the_global_jobs_indicator(served, page, monkeypatch):
    monkeypatch.setattr(automation_manager, "_state", AutomationRunState(
        status="DISCOVERY", run_id="AUT-live", started_at="2026-01-01T00:00:00+00:00", progress_pct=40.0, completed_work=40, total_work=100,
        stage="discovery", message="Evaluating configuration 40 of 100…"))
    page.goto(f"{served['url']}/simulate", wait_until="domcontentloaded")
    page.wait_for_function("() => /^Automation/.test(document.querySelector('[data-job-indicator]').textContent)", timeout=30000)
    indicator = page.locator("[data-job-indicator]")
    assert indicator.inner_text() == "Automation · 40.0%" and indicator.get_attribute("data-state") == "running"
    assert indicator.get_attribute("href") == "/automation"


def test_the_result_page_links_the_setup_only_when_the_setups_library_has_it(served, page):
    """A Research candidate's setup is usually not saved: its 'Setup' entry must not be a link to a page that cannot open."""
    from src.research.setup_definitions import Predicate, SetupDefinition, save_setup_definition

    request = {
        "candidate_source": {"mode": "research_run", "research_run_id": RESEARCH_RUN_ID, "selection": "selected", "research_result_ids": ["RR-ES-ORIG-F300"]},
        "exit_space": {"target_rs": [2.0], "strategies": {"fixed_target": {}}},
        "account_space": {"dlls_usd": [None], "one_trade_per_session": [False], "min_trading_days": [0]},
        "periods": {"discovery_end": DISCOVERY_END, "confirmation_start": "2018-01-01"},
    }
    created = page.request.post(f"{served['url']}/api/automation/run", data=json.dumps(request), headers={"Content-Type": "application/json"})
    assert created.ok
    run_id = created.json()["run_id"]
    result_id = page.request.get(f"{served['url']}/api/automation/runs/{run_id}").json()["results"]["rows"][0]["result_id"]
    result_url = f"{served['url']}/automation/runs/{run_id}/results/{result_id}"
    rebuilt = SetupDefinition.build(name="ES setups", predicates=[Predicate("instrument", "=", "ES")])

    page.goto(result_url, wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('auto-res-candidate').textContent.includes('ES setups')", timeout=60000)
    link = page.locator("#auto-res-candidate a[href^='/strategies/setups/']")
    assert link.count() == 1 and link.get_attribute("href") == f"/strategies/setups/{rebuilt.id}"

    con = served["con"]
    for table in ("setup_definition_predicates_v2", "setup_definitions_v2"):
        con.execute(f"DELETE FROM {table} WHERE setup_definition_id = ?", [rebuilt.id])
    try:
        page.goto(result_url, wait_until="domcontentloaded")
        page.wait_for_function("() => document.getElementById('auto-res-candidate').textContent.includes('ES setups')", timeout=60000)
        assert page.locator("#auto-res-candidate a[href^='/strategies/setups/']").count() == 0
        assert "not saved to the Setups library" in page.locator("#auto-res-candidate").inner_text()
        assert page.locator("#auto-back-candidate").is_visible()          # the Research result (which can save the setup) stays reachable
    finally:
        save_setup_definition(con, rebuilt)
