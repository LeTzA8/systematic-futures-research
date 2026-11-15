"""Browser smoke coverage for the dedicated Stage 3 Research workspace."""

from __future__ import annotations

import base64
import json
import threading
from urllib.parse import parse_qs, urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402


RUN_ID = "CR-browser-run"
CANDIDATE_ID = "C-browser-candidate"
WF_ID = "WF-browser-run"


def _handoff_state(href):
    encoded = parse_qs(urlparse(href).query)['state'][0]
    padded = encoded + '=' * (-len(encoded) % 4)
    return json.loads(base64.urlsafe_b64decode(padded).decode('utf-8'))


@pytest.fixture
def served(tmp_path, monkeypatch):
    # Own database: the pages must never reach the default on-disk research database.
    from src.dashboard.queries import get_dashboard_db
    con = get_dashboard_db(tmp_path / "research.duckdb")
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        con.close()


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
        browser_page = browser.new_page(viewport={"width": 1600, "height": 1100})
        errors: list[str] = []
        browser_page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        browser_page.on("pageerror", lambda error: errors.append(str(error)))
        browser_page.console_errors = errors
        yield browser_page
        browser.close()


def _job(status="SEARCHING DEPTH 3"):
    return {
        "status": status,
        "stage": status.lower().replace(" ", "_"),
        "stage_label": "Depth-3 combinations" if status.startswith("SEARCHING") else status.title(),
        "message": "Depth 3: 612,840 / 970,000 combinations",
        "run_id": RUN_ID if status == "COMPLETE" else None,
        "started_at": "2026-01-01T00:00:00+00:00",
        "runtime_seconds": 222,
        "elapsed_seconds": 222,
        "completed_work": 612840 if status != "COMPLETE" else 970000,
        "total_work": 970000,
        "evaluated_combinations": 612840 if status != "COMPLETE" else 970000,
        "eligible_candidates": 410232,
        "progress_pct": 63.18 if status != "COMPLETE" else 100.0,
        "estimated_remaining_seconds": 131 if status != "COMPLETE" else 0,
        "result": ({
            "run_id": RUN_ID,
            "candidates_evaluated": 970000,
            "eligible_candidates": 410232,
            "pareto_candidates": 61,
            "confirmation_candidates": 94,
        } if status == "COMPLETE" else None),
    }


def _run_detail():
    baseline = {
        "total": 1000, "wins": 400, "losses": 500, "ambiguous": 100,
        "decided": 900, "win_rate": 0.444, "wilson_low": 0.412,
        "wilson_high": 0.477, "net_r": 300, "expectancy_r": 0.333,
        "retained_pct": 100.0,
    }
    return {
        "run_id": RUN_ID, "target_r": 2.0, "dataset_id": "canonical_setups",
        "dataset_label": "Canonical Setup Dataset", "engine_version": "combination-v1",
        "feature_version": "features-v1", "execution_model_version": "v1", "resolution": "1m",
        "discovery_start": "2012-01-01", "discovery_end": "2019-12-31",
        "confirmation_start": "2020-01-01", "confirmation_end": "2021-06-30",
        "discovery_setups": 800, "confirmation_setups": 200, "max_depth": 3,
        "min_total": 250, "min_decided": 250, "min_retained_pct": 2.0,
        "top_k": 25, "predicate_count": 12, "runtime_seconds": 42,
        "discovery_baseline": baseline, "confirmation_baseline": {**baseline, "total": 200, "decided": 180},
        "search_space": {"by_depth": []}, "dropped_predicates": [], "timings": {"depth_3_seconds": 30},
        "config": {"max_depth": 3}, "data_fingerprint": "data-hash", "predicate_config_hash": "predicate-hash",
        "period_filters": {"all": [], "discovery": [], "confirmation": []},
        "predicates": [{"label": "Instrument = ES", "dimension_group": "instrument", "source": "setup", "discovery_support": 400, "discovery_support_pct": 50.0}],
    }


def _candidate():
    period = {
        "total": 300, "wins": 150, "losses": 100, "ambiguous": 50, "decided": 250,
        "win_rate": 0.6, "wilson_low": 0.54, "wilson_high": 0.66,
        "net_r": 200, "expectancy_r": 0.8, "retained_pct": 37.5,
        "win_rate_delta_pp": 15.6, "expectancy_delta_r": 0.467,
    }
    row = {
        "candidate_id": CANDIDATE_ID, "filter_id": "F-browser", "depth": 2,
        "predicate_ids": "P1,P2", "filter_description": "Instrument = ES AND Risk ≥ 4 ticks",
        "filters": [{"field": "instrument", "operator": "=", "value": "ES"}],
        "eligible": True, "is_pareto": True, "selection_reasons": "pareto,top_expectancy",
        "rank_expectancy": 1, "rank_wilson_low": 2, "rank_win_rate": 1, "rank_decided": 3,
        "confirmation_evaluated": True, "confirmation_minus_discovery_expectancy_r": -0.1,
    }
    for prefix, values in (("discovery", period), ("confirmation", {**period, "total": 80, "decided": 65, "expectancy_r": 0.7})):
        row.update({f"{prefix}_{key}": value for key, value in values.items()})
    return row


def _install_routes(page, model):
    estimate = {
        "dataset": {"id": "canonical_setups", "label": "Canonical Setup Dataset"},
        "config": {"target_r": 2.0}, "loaded_setups": 1000,
        "split": {"discovery_start": "2012-01-01", "discovery_end": "2019-12-31", "discovery_setups": 800, "confirmation_start": "2020-01-01", "confirmation_end": "2021-06-30", "confirmation_setups": 200},
        "predicate_count": 12, "dropped_predicates": [],
        "search_space": [{"depth": 1, "after_pruning": 12, "theoretical": 12}, {"depth": 2, "after_pruning": 60, "theoretical": 66}],
        "total_candidates": 72, "warnings": [],
    }
    overview = {
        "dataset": {"id": "canonical_setups", "label": "Canonical Setup Dataset"},
        "datasets": [{"id": "canonical_setups", "label": "Canonical Setup Dataset"}],
        "available_targets": [{"target_r": 2.0, "setups": 1000}],
        "defaults": {"discovery_end": "2019-12-31", "max_depth": 3, "max_supported_depth": 3, "min_total": 250, "min_decided": 250, "min_retained_pct": 2.0, "top_k": 25, "backend": "auto"},
        "runs": [{"run_id": RUN_ID, "target_r": 2.0, "discovery_start": "2012-01-01", "discovery_end": "2019-12-31", "confirmation_start": "2020-01-01", "confirmation_end": "2021-06-30", "discovery_setups": 800, "confirmation_setups": 200, "candidates_evaluated": 970000, "eligible_candidates": 410232, "pareto_candidates": 61, "confirmation_candidates": 94, "runtime_seconds": 42, "created_at": "2026-01-01T00:00:00+00:00"}],
        "active_status": model["job"],
    }

    def handle(route):
        parsed = urlparse(route.request.url)
        path = parsed.path
        if path == "/api/research/combinations": payload = {**overview, "active_status": model["job"]}
        elif path == "/api/research/combinations/estimate": payload = estimate
        elif path == "/api/research/combinations/run":
            payload = model["run_response"]
            model["job"] = payload
        elif path == "/api/research/combinations/status": payload = model["job"]
        elif path == "/api/research/combinations/cancel":
            model["job"] = _job("CANCELLED"); payload = {"success": True}
        elif path.endswith("/candidates") and "/api/research/combinations/runs/" in path:
            payload = {"matching": 1, "rows": [_candidate()], "discovery_baseline": _run_detail()["discovery_baseline"], "confirmation_baseline": _run_detail()["confirmation_baseline"]}
        elif path == f"/api/research/combinations/runs/{RUN_ID}": payload = _run_detail()
        elif path == "/api/research/stability/runs": payload = []
        elif path == "/api/research/stability/status": payload = {"status": "IDLE"}
        elif path == "/api/research/stability/run": payload = {"status": "COMPLETE", "stability_run_id": "ST-browser"}
        elif path == "/api/research/stability/cancel": payload = {"success": True}
        elif path == "/api/research/walkforward/runs": payload = [{"wf_run_id": WF_ID, "start_test_year": 2021, "end_test_year": 2026, "total_folds": 6, "runtime_seconds": 30, "created_at": "2026-01-02T00:00:00+00:00"}]
        elif path == f"/api/research/walkforward/runs/{WF_ID}": payload = {"wf_run_id": WF_ID, "start_test_year": 2021, "end_test_year": 2026, "total_folds": 6, "runtime_seconds": 30, "aggregate_oos": {"decided": 400, "win_rate": .55, "expectancy_r": .2}, "recurrence": {"sig": {}}, "threshold_stability": {"risk": {}}, "results": [{"fold_idx": 1, "train_end_year": 2020, "test_year": 2021, "candidate_id": CANDIDATE_ID, "filter_description": "Instrument = ES", "train_expectancy_r": .4, "test_decided": 60, "test_win_rate": .53, "test_expectancy_r": .12}]}
        elif path == "/api/research/walkforward/status": payload = {"status": "IDLE", "progress_pct": 0}
        elif path == "/api/research/walkforward/run": payload = {"status": "COMPLETE", "wf_run_id": WF_ID, "progress_pct": 100, "runtime_seconds": 30}
        elif path == "/api/research/walkforward/cancel": payload = {"success": True}
        else:
            route.continue_(); return
        route.fulfill(json=payload)

    page.route("**/api/**", handle)


def test_research_workspace_browser_flow(served, page):
    model = {"job": _job(), "run_response": _job()}
    _install_routes(page, model)

    page.goto(f"{served}/research/legacy", wait_until="networkidle")
    page.wait_for_function("() => document.querySelectorAll('#research-runs-body tr').length === 1")
    assert RUN_ID in page.locator("#research-runs-body").inner_text()
    assert "63.2%" in page.locator("#research-active-job").inner_text()
    assert "Research job" in page.locator("[data-job-indicator]").inner_text()

    model["job"] = {"status": "IDLE", "progress_pct": 0}
    page.click("a[href='/research/new']")
    page.wait_for_function("() => document.querySelectorAll('#research-target option').length === 1")
    page.click("#research-estimate")
    page.wait_for_function("() => !document.getElementById('research-estimate-panel').hidden")
    assert "72 combinations" in page.locator("#research-estimate-total").inner_text()

    page.click("#research-run")
    page.wait_for_function("() => document.querySelector('[data-job-progress] .research-progress-bar') !== null")
    assert "~2m 11s" in page.locator("#research-progress-panel").inner_text()
    page.reload(wait_until="networkidle")
    page.wait_for_function("() => !document.getElementById('research-progress-panel').hidden")
    assert "63.2%" in page.locator("#research-progress-panel").inner_text()
    page.click("#research-cancel")
    page.wait_for_function("() => document.getElementById('research-new-status').textContent.includes('cancelled')")

    model["run_response"] = _job("COMPLETE")
    page.click("#research-run")
    page.wait_for_function("() => !document.getElementById('research-completion').hidden")
    page.click("#research-completion a")
    page.wait_for_function("() => document.querySelectorAll('#research-candidate-body tr[data-candidate-id]').length === 1")
    assert CANDIDATE_ID in page.locator("#research-candidate-body").inner_text()
    assert "0.800R" in page.locator("#research-candidate-body").inner_text()
    assert page.locator("#research-break-even option[value='1']").count() == 1
    assert page.locator("#research-break-even option[value='2']").count() == 0

    page.click("#research-view-buttons button[data-view='pareto']")
    page.click("#research-direction-buttons button[data-direction='reverse']")
    page.select_option("#research-break-even", "1")
    page.click("#research-candidate-table th[data-sort='discovery_decided']")
    page.wait_for_function("() => location.search.includes('direction=reverse') && location.search.includes('break_even=1')")
    assert "view=pareto" in page.url and "sort=discovery_decided" in page.url
    page.reload(wait_until="networkidle")
    page.wait_for_function("() => document.querySelectorAll('#research-candidate-body tr[data-candidate-id]').length === 1")
    assert page.locator("#research-direction-buttons button[data-direction='reverse']").get_attribute("class") == "active"
    assert page.locator("#research-break-even").input_value() == "1"
    # Candidate drilldowns open the Candidate Workspace and carry the run page's lens.
    workspace = f"/research/runs/{RUN_ID}/candidates/{CANDIDATE_ID}"
    assert page.locator("#research-candidate-body a", has_text="Execution").get_attribute("href") == f"{workspace}/execution?direction=reverse&be=1.0"
    assert page.locator("#research-candidate-body a", has_text="Open Candidate").get_attribute("href") == f"{workspace}/summary?direction=reverse&be=1.0"
    explorer_link = page.locator('#research-candidate-body a', has_text='Explorer')
    explorer_href = explorer_link.get_attribute('href')
    explorer_state = _handoff_state(explorer_href)
    assert urlparse(explorer_href).path == '/explorer'
    assert explorer_state['target'] == 2.0 and explorer_state['filters'] == _candidate()['filters']
    assert explorer_state['direction_mode'] == 'reverse'
    assert explorer_state['source_candidate'] == CANDIDATE_ID and explorer_state['source_run'] == RUN_ID
    assert explorer_state['source_break_even'] == 1.0 and explorer_state['unmanaged_warning'] is True
    assert 'unmanaged outcomes' in explorer_link.get_attribute('title')

    page.goto(f"{served}/research/walkforward", wait_until="networkidle")
    page.wait_for_function("() => document.querySelectorAll('#wf-runs-body tr').length === 1")
    page.click("#wf-runs-body .research-run-link")
    page.wait_for_function("() => document.getElementById('wf-results-body').textContent.includes('0.120R')")
    assert "0.120R" in page.locator("#wf-results-body").inner_text()
    page.click("#wf-run")
    page.wait_for_timeout(500)
    walkforward_status = page.locator("#walkforward-status").inner_text()
    assert "complete" in walkforward_status.lower(), walkforward_status

    page.set_viewport_size({"width": 850, "height": 900})
    assert page.locator("[data-research-page='walkforward']").is_visible()

    response = page.goto(f"{served}/classic", wait_until="domcontentloaded")
    assert response.status == 410
    assert "Legacy Dashboard Retired" in page.content()
    assert all("410" in error for error in page.console_errors)
