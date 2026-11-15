"""Browser smoke test for the dedicated Execution Cost Analysis page."""

from __future__ import annotations

import threading
import time
from urllib.parse import urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402
from flask import jsonify, request  # noqa: E402


RUN_ID = "CR-current-run"
CANDIDATE_ID = "C-current"


@pytest.fixture
def served():
    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)


@pytest.fixture
def page():
    with playwright_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="chrome", headless=True)
        except Exception:
            try:
                browser = playwright.chromium.launch(headless=True)
            except Exception as exc:
                pytest.skip(f"no Chromium available for Playwright: {exc}")
        browser_page = browser.new_page(viewport={"width": 1500, "height": 1100})
        errors: list[str] = []
        browser_page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        browser_page.on("pageerror", lambda error: errors.append(str(error)))
        browser_page.console_errors = errors
        yield browser_page
        browser.close()


def _analysis_payload():
    analysis = {
        "candidate_id": CANDIDATE_ID,
        "run_id": RUN_ID,
        "target_r": 1.5,
        "rule_description": "instrument = ES",
        "period_scope": "all",
        "matched_setups": 20,
        "eligible_setups": 20,
        "tradeable_setups": 18,
        "untradeable_setups": 2,
        "tradeability_rate": 0.9,
        "gross_decided_trades": 17,
        "slipped_decided_trades": 16,
        "decided_trades": 16,
        "gross_wr": 0.6,
        "slipped_wr": 0.55,
        "gross_expectancy_r": 0.25,
        "fee_adjusted_expectancy_r": 0.22,
        "all_in_net_expectancy_r": 0.15,
        "gross_total_r": 5.0,
        "net_total_r": 2.4,
        "gross_pnl_usd": 1500.0,
        "net_pnl_usd": 720.0,
        "fee_drag_r": 0.4,
        "slippage_drag_r": 2.2,
        "total_execution_drag_r": 2.6,
        "fees_usd": 120.0,
        "slippage_drag_usd": 660.0,
        "outcome_changed_count": 2,
        "outcome_changed_pct": 11.1,
        "zero_contract_setups": 2,
        "invalid_setups": 0,
        "avg_planned_risk_usd": 280.0,
        "avg_risk_ticks": 14.0,
        "avg_contracts": 1.7,
        "risk_tick_buckets": [],
        "transition_matrix": [],
    }
    scenarios = [
        {
            "scenario": f"{profile} execution",
            "slippage_profile": profile,
            "fee_profile": "retail_standard",
            "tradeable_setups": 18,
            "decided_trades": 16,
            "wr": 0.55,
            "expectancy_r": expectancy,
            "total_r": expectancy * 16,
            "net_pnl_usd": expectancy * 4800,
            "fee_drag_r": 0.4,
            "execution_drag_r": 0.8,
            "total_drag_r": 1.2,
            "outcome_shift_pct": 5.0,
        }
        for profile, expectancy in (("zero", 0.22), ("light", 0.2), ("moderate", 0.15), ("heavy", 0.08), ("stress", -0.04))
    ]
    return {"available": True, "scope": "candidate", "analysis": analysis, "scenarios": scenarios}


def _install_api_routes(page, *, pass_through_analysis=False):
    def handle(route):
        path = urlparse(route.request.url).path
        if path == "/api/replay/fee-profiles":
            payload = {"profiles": [
                {"name": "prop_firm_standard", "description": "Prop fees"},
                {"name": "retail_standard", "description": "Retail fees"},
            ]}
        elif path == "/api/replay/slippage-profiles":
            payload = {"profiles": [
                {"name": "zero", "label": "Reference / Zero", "description": "Reference", "entry_slippage_ticks": 0},
                {"name": "light", "label": "Light 1t", "description": "Light", "entry_slippage_ticks": 1},
                {"name": "moderate", "label": "Moderate 2t", "description": "Moderate", "entry_slippage_ticks": 2},
                {"name": "heavy", "label": "Heavy 4t", "description": "Heavy", "entry_slippage_ticks": 4},
                {"name": "stress", "label": "Stress 8t", "description": "Stress", "entry_slippage_ticks": 8},
            ]}
        elif path.endswith("/candidates") and "/api/research/combinations/runs/" in path:
            payload = {"rows": [{"candidate_id": CANDIDATE_ID, "filter_description": "instrument = ES"}]}
        elif path == "/api/research/combinations":
            payload = {
                "available_targets": [{"target_r": 2.0, "setups": 100}],
                "runs": [{"run_id": RUN_ID, "target_r": 1.5, "pareto_candidates": 1}],
            }
        elif path == "/api/execution-cost-analysis/candidates":
            payload = {
                "run_id": RUN_ID,
                "period_scope": "all",
                "candidate_view": "pareto",
                "count": 1,
                "candidates": [{
                    "candidate_id": CANDIDATE_ID,
                    "rule_summary": "instrument = ES",
                    "gross_n": 20,
                    "tradeable_n": 18,
                    "tradeability_pct": 90.0,
                    "gross_exp": 0.25,
                    "fees_only_exp": 0.22,
                    "exp_1t": 0.2,
                    "exp_2t": 0.15,
                    "exp_4t": 0.08,
                    "exp_8t": -0.04,
                    "avg_risk_ticks": 14.0,
                    "outcome_shift_2t": 5.0,
                    "conf_gross_exp": 0.2,
                    "conf_exp_1t": 0.16,
                    "conf_exp_2t": 0.1,
                }],
            }
        elif path == "/api/execution-cost-analysis":
            if pass_through_analysis:
                route.continue_()
                return
            payload = _analysis_payload()
        elif path.endswith("/status"):
            payload = {"status": "IDLE"}
        else:
            route.continue_()
            return
        route.fulfill(json=payload)

    page.route("**/api/**", handle)


def test_execution_candidate_flow_and_url_restore(served, page):
    _install_api_routes(page)
    page.add_init_script("""
        localStorage.setItem('bt_risk_budget_usd', '999');
        localStorage.setItem('bt_fee_profile', 'prop_firm_standard');
        localStorage.setItem('bt_slippage_profile', 'moderate');
    """)
    url = (
        f"{served}/execution?scope=candidate&run_id={RUN_ID}&candidate_id={CANDIDATE_ID}"
        "&candidate_view=pareto&period=all&target=9&risk_budget_usd=450"
        "&fee_profile=retail_standard&penalty_profile=heavy"
    )
    page.goto(url, wait_until="networkidle")
    page.wait_for_function("() => document.querySelectorAll('#exec-candidate-id option').length === 1")

    assert page.locator("#exec-target").is_disabled()
    assert float(page.locator("#exec-target").input_value()) == 1.5
    assert page.locator("#exec-budget").input_value() == "450"
    assert page.locator("#exec-fee-profile").input_value() == "retail_standard"
    assert page.locator("#exec-slippage-profile").input_value() == "heavy"
    assert page.locator("#exec-slippage-profile option").evaluate_all("items => items.map(item => item.value)") == [
        "zero", "light", "moderate", "heavy", "stress",
    ]
    assert "target=1.5" in page.url

    page.select_option("#exec-scope", "all")
    assert not page.locator("#exec-target").is_disabled()
    page.select_option("#exec-scope", "candidate")
    assert page.locator("#exec-target").is_disabled()
    page.select_option("#exec-period-scope", "discovery")
    assert "period=discovery" in page.url
    page.select_option("#exec-period-scope", "all")

    page.click("#btn-run-exec-analysis")
    page.wait_for_function("() => document.getElementById('execution-status').textContent.includes('Analysis ready')")
    assert "90.0%" in page.locator("#exec-kpi-tradeability").inner_text()
    assert page.locator("#exec-scenarios-tbody tr").count() == 5
    assert page.locator("#exec-scenarios-tbody tr").first.locator("td").nth(10).inner_text() == "+3.52R"

    page.click("#btn-load-batch-candidates")
    page.wait_for_function("() => document.querySelectorAll('#exec-batch-tbody .execution-candidate-link').length === 1")
    page.click("#exec-batch-tbody .execution-candidate-link")
    page.wait_for_function("() => document.getElementById('exec-cand-id-badge').textContent.includes('C-current')")

    page.fill("#exec-budget", "525")
    page.locator("#exec-budget").dispatch_event("change")
    assert "risk_budget_usd=525" in page.url
    page.reload(wait_until="networkidle")
    page.wait_for_function("() => document.querySelectorAll('#exec-candidate-id option').length === 1")
    assert page.locator("#exec-budget").input_value() == "525"
    assert page.locator("#exec-target").is_disabled()
    page.set_viewport_size({"width": 820, "height": 900})
    assert page.locator("#execution-cost-section").is_visible()
    assert not page.console_errors


def test_newer_analysis_wins_over_slow_stale_response(served, page, monkeypatch):
    def controlled_analysis():
        budget = float(request.args["risk_budget_usd"])
        if budget == 111:
            time.sleep(0.5)
        payload = _analysis_payload()
        payload["scope"] = "all"
        payload["analysis"]["net_pnl_usd"] = budget
        return jsonify(payload)

    monkeypatch.setitem(
        dashboard_app.app.view_functions,
        "api_execution_cost_analysis",
        controlled_analysis,
    )
    _install_api_routes(page, pass_through_analysis=True)
    page.goto(f"{served}/execution", wait_until="networkidle")
    page.wait_for_function("() => document.getElementById('execution-status').textContent.includes('Ready')")

    page.fill("#exec-budget", "111")
    page.locator("#exec-budget").dispatch_event("change")
    page.click("#btn-run-exec-analysis")
    page.fill("#exec-budget", "222")
    page.locator("#exec-budget").dispatch_event("change")
    page.click("#btn-run-exec-analysis")

    page.wait_for_function("() => document.getElementById('exec-kpi-net-pnl').textContent.includes('222')")
    page.wait_for_timeout(700)
    assert "222" in page.locator("#exec-kpi-net-pnl").inner_text()
    assert "111" not in page.locator("#exec-kpi-net-pnl").inner_text()
    assert not page.console_errors
