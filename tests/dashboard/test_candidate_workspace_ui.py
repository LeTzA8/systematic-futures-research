"""Browser coverage for the Stage 4 Candidate Workspace (mocked research APIs)."""

from __future__ import annotations

import base64
import json
import threading
import time
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from flask import jsonify, request  # noqa: E402
from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402
from src.research.path_simulator import CandidatePathSimulationResult, simulate_start_paths  # noqa: E402
from src.research_db import DEFAULT_DB_PATH  # noqa: E402


RUN_ID = "CR-ws-run"
CID = "C-ws-child"
PARENT = "C-ws-parent"
UNAUDITED = "C-ws-unaudited"
WORKSPACE = f"/research/runs/{RUN_ID}/candidates"
EXACT_PERIODS = {
    "all": [],
    "discovery": [{"field": "session_date", "operator": "between", "value": ["2012-01-04", "2019-12-31"]}],
    "confirmation": [{"field": "session_date", "operator": "between", "value": ["2020-01-01", "2021-06-30"]}],
}
LENS_EXPECTANCY = {  # (discovery, confirmation) expectancy per lens, so each lens is recognisable
    ("original", None): (0.8, 0.7),
    ("reverse", None): (-0.6, -0.5),
    ("original", 1.0): (0.45, 0.4),
    ("reverse", 1.0): (-0.4, -0.3),
}


def _handoff_state(href, parameter):
    encoded = parse_qs(urlparse(href).query)[parameter][0]
    padded = encoded + '=' * (-len(encoded) % 4)
    return json.loads(base64.urlsafe_b64decode(padded).decode('utf-8'))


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
        browser_page = browser.new_page(viewport={"width": 1600, "height": 1100})
        errors: list[str] = []
        browser_page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        browser_page.on("pageerror", lambda error: errors.append(str(error)))
        browser_page.console_errors = errors
        yield browser_page
        browser.close()


def _period_stats(total, decided, wins, expectancy, retained):
    losses = decided - wins
    return {
        "total": total, "wins": wins, "losses": losses, "ambiguous": total - decided, "no_exit": 0,
        "invalid_at_entry": 0, "no_data": 0, "decided": decided, "decided_pct": decided / total * 100.0,
        "win_rate": wins / decided, "wilson_low": wins / decided - 0.05, "wilson_high": wins / decided + 0.05,
        "net_r": expectancy * decided, "expectancy_r": expectancy, "retained_pct": retained,
    }


def _run_detail():
    return {
        "run_id": RUN_ID, "target_r": 2.0, "dataset_id": "canonical_setups",
        "dataset_label": "Canonical Setup Dataset", "engine_version": "combination-v1", "feature_version": "v2",
        "predicate_config_hash": "mock-hash", "data_fingerprint": "mock-data",
        "created_at": "2026-09-30T10:00:00+00:00",
        "eligible_candidates": 12, "pareto_candidates": 4, "confirmation_candidates": 3,
        "execution_model_version": "v1", "resolution": "1m",
        "discovery_start": "2012-01-04", "discovery_end": "2019-12-31",
        "confirmation_start": "2020-01-01", "confirmation_end": "2021-06-30",
        "discovery_setups": 800, "confirmation_setups": 200, "max_depth": 3, "min_total": 250,
        "min_decided": 250, "min_retained_pct": 2.0, "top_k": 25, "predicate_count": 2,
        "candidates_evaluated": 1616614, "runtime_seconds": 42,
        "discovery_baseline": _period_stats(800, 760, 260, 0.01, 100.0),
        "confirmation_baseline": _period_stats(200, 190, 66, 0.04, 100.0),
        "period_filters": {"all": [], "discovery": [], "confirmation": []},
        "exact_period_filters": EXACT_PERIODS,
        "predicates": [
            {"predicate_id": "P1", "position": 0, "label": "Instrument = ES", "dimension_group": "instrument",
             "field": "instrument", "operator": "=", "value": "ES", "source": "category", "rule_source": "setup",
             "timeframe": None, "discovery_support": 400, "discovery_support_pct": 50.0,
             "quantile_levels": [], "raw_quantiles": []},
            {"predicate_id": "P2", "position": 1, "label": "Risk ≥ 12 ticks",
             "dimension_group": "risk_ticks", "field": "risk_ticks", "operator": ">=",
             "value": 12, "source": "quantile", "rule_source": "setup", "timeframe": None, "discovery_support": 310,
             "discovery_support_pct": 38.75, "quantile_levels": [0.5], "raw_quantiles": [12]},
        ],
    }


def _candidate(cid=CID, direction="original", break_even=None):
    discovery_exp, confirmation_exp = LENS_EXPECTANCY[(direction, break_even)]
    row = {
        "candidate_id": cid, "filter_id": "F-ws", "depth": 2, "predicate_ids": "P1,P2",
        "filter_description": "Instrument = ES AND Risk ≥ 12 ticks",
        "filters": [{"field": "instrument", "operator": "=", "value": "ES"},
                    {"field": "risk_ticks", "operator": ">=", "value": 12}],
        "eligible": True, "exclusion_reason": None, "redundant_with": None,
        "is_pareto": True, "selection_reasons": "pareto,top_expectancy",
        "rank_expectancy": 3, "rank_wilson_low": 5, "rank_win_rate": 2, "rank_decided": 40,
        "confirmation_evaluated": True,
        "parent_candidate_id": PARENT, "parent_filter_description": "Instrument = ES",
        "direction_mode": direction, "break_even_trigger_r": break_even,
        "discovery_baseline": _period_stats(800, 760, 260, 0.01, 100.0),
        "confirmation_baseline": _period_stats(200, 190, 66, 0.04, 100.0),
        "confirmation_minus_discovery_expectancy_r": confirmation_exp - discovery_exp,
        "confirmation_minus_discovery_win_rate_pp": -2.0,
    }
    for period, stats in (("discovery", _period_stats(300, 250, 150, discovery_exp, 37.5)),
                          ("confirmation", _period_stats(80, 65, 38, confirmation_exp, 40.0))):
        row.update({f"{period}_{key}": value for key, value in stats.items()})
        row[f"{period}_expectancy_delta_r"] = stats["expectancy_r"] - (0.01 if period == "discovery" else 0.04)
        row[f"{period}_win_rate_delta_pp"] = 5.0
        if break_even:
            row[f"{period}_be_exits"] = 12 if period == "discovery" else 5
    return row


def _population(period, direction):
    matched = {**_period_stats(300 if period != "confirmation" else 80, 250 if period != "confirmation" else 65, 150 if period != "confirmation" else 38,
                                0.7 if direction == "original" else -0.5, 40.0),
               "win_rate_ci_95": {"low": 52.1, "high": 64.3}}
    baseline = {**_period_stats(200, 190, 66, 0.04, 100.0), "win_rate_ci_95": {"low": 30.1, "high": 41.2}}
    return {
        "available": True, "message": None, "run_id": RUN_ID, "candidate_id": CID, "period": period,
        "target_r": 2.0, "direction_mode": direction, "break_even_trigger_r": None,
        "lens_support": {"direction": True, "break_even": False},
        "candidate_filters": _candidate()["filters"], "period_filters": EXACT_PERIODS[period],
        "filters": _candidate()["filters"] + EXACT_PERIODS[period],
        "filter_description": _candidate()["filter_description"], "filter_id": "F-ws",
        "matched": matched, "baseline": baseline,
        "comparison": {"retained_pct": 40.0, "win_rate_delta_pp": 23.7, "expectancy_delta_r": matched["expectancy_r"] - 0.04},
        "features_warning": None,
    }


def _paths(starts="all", period="confirmation", direction="original", break_even=None):
    from src.research.path_simulator import StartPathSummary, RepresentativePath, TerminalRBucket, PathRecord
    count = 50 if starts == "50" else (25 if starts == "25" else (100 if starts == "100" else 80))
    records = []
    for i in range(count):
        records.append(PathRecord(
            path_id=i,
            start_date=f"2023-01-{i%28+1:02d}",
            end_date=f"2023-01-{i%28+1:02d}",
            trade_count=5,
            first_setup_id=f"SIG-2023{i:04d}-0001",
            last_setup_id=f"SIG-2023{i:04d}-0005",
            gross_terminal_r=2.5,
            gross_max_drawdown_r=1.0,
            gross_max_runup_r=3.0,
            gross_min_cumulative_r=-1.0,
            gross_max_cumulative_r=3.0,
            gross_profitable=True,
            gross_breakeven=False,
            gross_losing=False,
            net_terminal_r=2.1,
            net_max_drawdown_r=1.2,
            net_max_runup_r=2.8,
            net_min_cumulative_r=-1.2,
            net_max_cumulative_r=2.8,
            net_profitable=True,
            net_breakeven=False,
            net_losing=False,
        ))
    summary = StartPathSummary(
        window_days=30,
        eligible_start_count=100,
        selected_start_count=count,
        zero_trade_window_count=2,
        zero_trade_window_pct=2.0,
        min_trades=0,
        p10_trades=2.0,
        median_trades=5.0,
        p90_trades=8.0,
        max_trades=12,
        min_terminal_r=-3.0,
        p05_terminal_r=-2.0,
        p10_terminal_r=-1.0,
        p25_terminal_r=0.5,
        median_terminal_r=2.5,
        mean_terminal_r=2.4,
        p75_terminal_r=4.0,
        p90_terminal_r=6.0,
        p95_terminal_r=8.0,
        max_terminal_r=10.0,
        std_terminal_r=2.0,
        profitable_paths=int(count * 0.6),
        profitable_path_pct=60.0,
        breakeven_paths=int(count * 0.05),
        breakeven_path_pct=5.0,
        losing_paths=int(count * 0.35),
        losing_path_pct=35.0,
        median_max_drawdown_r=1.0,
        p75_max_drawdown_r=2.0,
        p90_max_drawdown_r=2.5,
        worst_max_drawdown_r=4.0,
        median_max_runup_r=3.0,
        p90_max_runup_r=7.0,
        net_min_terminal_r=-3.5,
        net_p10_terminal_r=-1.5,
        net_median_terminal_r=2.1,
        net_mean_terminal_r=2.0,
        net_p90_terminal_r=5.5,
        net_max_terminal_r=9.2,
        net_profitable_path_pct=55.0,
        net_breakeven_path_pct=5.0,
        net_losing_path_pct=40.0,
        net_median_max_drawdown_r=1.2,
        net_p90_max_drawdown_r=2.8,
        net_worst_max_drawdown_r=4.5,
        net_median_max_runup_r=2.8,
        net_p90_max_runup_r=6.5,
    )
    rep = [
        RepresentativePath(
            label="Median terminal R",
            percentile_target="p50",
            path_id=0,
            start_date="2020-01-01",
            end_date="2023-01-31",
            trade_count=5,
            gross_terminal_r=2.5,
            net_terminal_r=2.1,
            gross_max_drawdown_r=1.0,
            net_max_drawdown_r=1.2,
            series=[[0, 0.0, 0.0], [1, 2.5, 2.1]],
        ),
    ]
    buckets = [
        TerminalRBucket("≤ -2R", -999.0, -2.0, 5, 10.0),
        TerminalRBucket("> 0R", 0.0, 999.0, 30, 60.0),
    ]
    return CandidatePathSimulationResult(
        candidate_id=CID,
        run_id=RUN_ID,
        target_r=2.0,
        rule_description=_candidate()["filter_description"],
        predicate_labels=["Instrument = ES", "1h: Aligned Distance ≥ 12 ticks"],
        period_scope=period,
        direction_mode=direction,
        break_even_trigger_r=break_even,
        eligible_start_count=100,
        selected_start_count=count,
        summary=summary,
        representative_paths=rep,
        terminal_r_distribution=buckets,
        paths=records,
        non_overlapping_summary=summary,
        net_supported=True,
    ).to_dict()


def _stability_detail():
    summary = {
        "candidate_id": CID, "has_parent": True, "temporal_coverage_flag": "Broad", "annual_sign_flag": "Mostly Positive",
        "confirmation_sign_flag": "Mixed", "sample_flag": "Small",
        "median_yearly_expectancy": 0.31, "mean_yearly_expectancy": 0.29, "min_yearly_expectancy": -0.2,
        "max_yearly_expectancy": 0.9, "std_yearly_expectancy": 0.3, "median_yearly_win_rate": 0.44,
        "positive_expectancy_years": 13, "years_with_decided_trades": 17, "positive_year_pct": 76.5,
        "best_year": 2013, "best_year_expectancy": 0.9, "best_year_decided": 30,
        "worst_year": 2025, "worst_year_expectancy": -0.2, "worst_year_decided": 40,
        "confirmation_median_expectancy": 0.14, "confirmation_positive_years": 2, "confirmation_years_available": 4,
        "confirmation_positive_year_pct": 50.0, "confirmation_min_expectancy": -0.2, "confirmation_max_expectancy": 0.44,
    }
    yearly = [
        {"year": 2022, "period_type": "DISCOVERY", "total": 40, "decided": 38, "win_rate": 0.47, "wilson_low": 0.32,
         "wilson_high": 0.63, "expectancy_r": 0.42, "coverage_pct_of_year": 3.1, "sample_flag": "LOW_SAMPLE",
         "baseline_expectancy_r": 0.02, "delta_vs_year_baseline_expectancy": 0.40, "parent_expectancy_r": 0.1,
         "child_expectancy_r": 0.42, "delta_expectancy_r": 0.32, "retained_of_parent_pct": 18.0},
        {"year": 2023, "period_type": "CONFIRMATION", "total": 45, "decided": 44, "win_rate": 0.39, "wilson_low": 0.26,
         "wilson_high": 0.54, "expectancy_r": 0.18, "coverage_pct_of_year": 3.4, "sample_flag": "LOW_SAMPLE",
         "baseline_expectancy_r": 0.05, "delta_vs_year_baseline_expectancy": 0.13, "parent_expectancy_r": 0.07,
         "child_expectancy_r": 0.18, "delta_expectancy_r": 0.11, "retained_of_parent_pct": 19.0},
    ]
    rolling = [
        {"label": "2022-2023", "window_type": "2y", "decided": 82, "win_rate": 0.43, "wilson_low": 0.33,
         "wilson_high": 0.54, "expectancy_r": 0.29, "coverage_pct_of_window": 3.2, "sample_flag": "LOW_SAMPLE",
         "baseline_expectancy_r": 0.03, "delta_vs_window_baseline_expectancy": 0.26, "parent_expectancy_r": 0.08,
         "delta_expectancy_r": 0.21, "retained_of_parent_pct": 18.5},
    ]
    return {"summary": summary, "yearly": yearly, "rolling": rolling}


def _execution_payload(period):
    analysis = {
        "candidate_id": CID, "run_id": RUN_ID, "target_r": 2.0, "rule_description": _candidate()["filter_description"],
        "period_scope": period, "matched_setups": 80, "tradeable_setups": 60, "untradeable_setups": 20,
        "tradeability_rate": 0.75, "gross_decided_trades": 58, "decided_trades": 57, "gross_wr": 0.45,
        "executable_wr": 0.42, "gross_expectancy_r": 0.35, "fee_adjusted_expectancy_r": 0.31,
        "all_in_net_expectancy_r": 0.2, "gross_total_r": 20.3, "net_total_r": 11.4, "gross_pnl_usd": 5000.0,
        "net_pnl_usd": 2800.0, "fee_drag_r": 2.3, "execution_drag_r": 6.6, "total_drag_r": 8.9,
        "fee_drag_usd": 540.0, "execution_drag_usd": 1660.0, "outcome_changed_count": 3, "outcome_changed_pct": 5.0,
        "zero_contract_setups": 20, "invalid_setups": 0, "avg_planned_risk_usd": 250.0, "avg_risk_ticks": 22.5,
        "avg_contracts": 2.4,
        "risk_tick_buckets": [{"bucket": "20-30", "eligible_n": 40, "tradeable_n": 30, "tradeability_rate": 0.75,
                               "avg_contracts": 2.1, "gross_wr": 0.45, "slipped_wr": 0.41, "fee_cost_r": 0.04,
                               "slippage_drag_r": 0.1, "net_expectancy_r": 0.2, "outcome_change_rate": 0.05}],
        "transition_matrix": [{"from_outcome": "WIN", "to_outcome": "LOSS", "count": 3, "pct_of_tradeable": 5.0}],
    }
    scenarios = [
        {"scenario": f"{profile} scenario", "slippage_profile": profile, "fee_profile": "prop_firm_standard",
         "tradeable_setups": 60, "decided_trades": 57, "wr": 0.42, "expectancy_r": value, "total_r": value * 57,
         "net_pnl_usd": value * 14000, "fee_drag_r": 2.3, "execution_drag_r": 1.0, "total_drag_r": 3.3,
         "outcome_shift_pct": 4.0}
        for profile, value in (("zero", 0.35), ("zero", 0.31), ("light", 0.26), ("moderate", 0.2), ("heavy", 0.09), ("stress", -0.2))
    ]
    return {"available": True, "scope": "candidate", "analysis": analysis, "scenarios": scenarios}


def _install_routes(page, model):
    requests: list[tuple[str, dict[str, str]]] = []
    page.api_requests = requests
    page.api_methods = []

    def missing_payload(query):
        return {
            "available": False, "reason": "managed_results_missing", "target_r": 2.0,
            "direction_mode": query.get("direction_mode", "original"),
            "break_even_trigger_r": float(query["break_even_trigger_r"]),
            "execution_model_version": "v1", "resolution": "1m",
            "completed": 0, "total": 1000, "missing": 1000,
            "message": "Managed replay results have not been generated for this configuration.",
        }

    def handle(route):
        parsed = urlparse(route.request.url)
        path, query = parsed.path, {key: values[-1] for key, values in parse_qs(parsed.query).items()}
        requests.append((path, query))
        page.api_methods.append((route.request.method, path))
        runs_prefix = f"/api/research/combinations/runs/{RUN_ID}"
        payload, status = None, 200
        if path == "/api/replay/managed-results/run":
            model["managed_ready"] = True
            model["managed_request"] = route.request.post_data_json
            payload = {"status": "COMPLETE", "available": True, "completed": 1000, "total": 1000,
                       "progress_pct": 100.0, "cached": False}
        elif path == "/api/research/combinations" and model.get("classic_overview"):
            payload = {
                "defaults": {
                    "discovery_end": "2019-12-31", "max_depth": 3, "min_decided": 250,
                    "min_retained_pct": 2.0, "min_total": 250, "top_k": 25,
                    "backend": "auto",
                },
                "available_targets": [{"target_r": 2.0}],
                "runs": [_run_detail()],
                "active_status": {"status": "IDLE"},
            }
        elif path.endswith("/status"):
            payload = {"status": "IDLE"}
        elif path == runs_prefix:
            payload = _run_detail()
        elif path == f"{runs_prefix}/candidates":
            if query.get("break_even_trigger_r") and model.get("managed_missing") and not model.get("managed_ready"):
                payload, status = missing_payload(query), 409
            else:
                payload = {"matching": 1, "rows": [_candidate()], "discovery_baseline": _run_detail()["discovery_baseline"],
                           "confirmation_baseline": _run_detail()["confirmation_baseline"]}
        elif path.startswith(f"{runs_prefix}/candidates/"):
            parts = path[len(f"{runs_prefix}/candidates/"):].split("/")
            cid, resource = parts[0], (parts[1] if len(parts) > 1 else "")
            if cid not in (CID, PARENT, UNAUDITED):
                payload, status = {"error": f"Candidate '{cid}' not found in run '{RUN_ID}'"}, 404
            elif resource == "":
                be = float(query["break_even_trigger_r"]) if "break_even_trigger_r" in query else None
                if be and model.get("managed_missing") and not model.get("managed_ready"):
                    payload, status = missing_payload(query), 409
                else:
                    payload = _candidate(cid, query.get("direction_mode", "original"), be)
            elif resource == "population":
                payload = _population(query.get("period", "confirmation"), query.get("direction_mode", "original"))
            elif resource == "start-paths":
                if model.get("passthrough_paths"):
                    route.continue_()
                    return
                starts = query.get("paths", "all")
                be = float(query["break_even_trigger_r"]) if "break_even_trigger_r" in query else None
                if be and model.get("managed_missing") and not model.get("managed_ready"):
                    payload, status = missing_payload(query), 409
                else:
                    payload = _paths(starts, query.get("period_scope", "confirmation"), query.get("direction_mode", "original"), be)
        elif path.startswith("/api/research/combinations/runs/"):
            payload, status = {"error": "Combination run not found"}, 404
        elif path == "/api/research/stability/runs":
            payload = [{"stability_run_id": "SR-ws", "source_run_id": RUN_ID, "scope": "confirmation",
                        "created_at": "2026-09-30T10:00:00+00:00", "target_r": 2.0, "candidate_count": 3,
                        "runtime_seconds": 5}]
        elif path == f"/api/research/stability/runs/SR-ws/candidate/{CID}":
            payload = _stability_detail()
        elif path.startswith("/api/research/stability/runs/SR-ws/candidate/"):
            payload, status = {"error": "not in audit"}, 404
        elif path == "/api/replay/fee-profiles":
            payload = {"profiles": [{"name": "prop_firm_standard", "description": "Prop fees"},
                                    {"name": "retail_standard", "description": "Retail fees"}]}
        elif path == "/api/replay/slippage-profiles":
            payload = {"profiles": [{"name": "moderate", "description": "Moderate", "entry_slippage_ticks": 2},
                                    {"name": "heavy", "description": "Heavy", "entry_slippage_ticks": 4}]}
        elif path == "/api/execution-cost-analysis":
            payload = _execution_payload(query.get("period_scope", "all"))
            payload["analysis"]["net_pnl_usd"] = float(query.get("risk_budget_usd", 300)) * 10
        else:
            route.continue_()
            return
        route.fulfill(status=status, json=payload)

    page.route("**/api/**", handle)
    return requests


def _calls(page, suffix):
    return [query for path, query in page.api_requests if path.endswith(suffix)]


def _layout_findings(page):
    return page.evaluate(
        """() => {
            const visible = (node) => {
                const style = getComputedStyle(node);
                const rect = node.getBoundingClientRect();
                return style.display !== 'none' && style.visibility !== 'hidden' && rect.width > 0 && rect.height > 0;
            };
            const major = [...document.querySelectorAll('.shell-main, .candidate-header, .research-panel')].filter(visible);
            const outside = major.filter((node) => {
                const rect = node.getBoundingClientRect();
                return rect.left < -1 || rect.right > innerWidth + 1;
            }).map((node) => node.id || node.className);
            const overlaps = [];
            for (let i = 0; i < major.length; i += 1) for (let j = i + 1; j < major.length; j += 1) {
                if (major[i].parentElement !== major[j].parentElement) continue;
                const a = major[i].getBoundingClientRect(), b = major[j].getBoundingClientRect();
                if (Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1
                    && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1) {
                    overlaps.push([major[i].id || major[i].className, major[j].id || major[j].className]);
                }
            }
            const chartOverflow = [...document.querySelectorAll('.candidate-chart svg, .candidate-chart canvas')]
                .filter(visible).filter((node) => {
                    const panel = node.closest('.research-panel');
                    if (!panel) return false;
                    const rect = node.getBoundingClientRect(), bounds = panel.getBoundingClientRect();
                    return rect.left < bounds.left - 1 || rect.right > bounds.right + 1;
                }).length;
            const viewportOutside = [...document.body.querySelectorAll('*')]
                .filter(visible).filter((node) => {
                    const rect = node.getBoundingClientRect();
                    if (rect.left >= -1 && rect.right <= innerWidth + 1) return false;
                    for (let parent = node.parentElement; parent && parent !== document.body; parent = parent.parentElement) {
                        const overflow = getComputedStyle(parent).overflowX;
                        if (['auto', 'scroll', 'hidden', 'clip'].includes(overflow)) return false;
                    }
                    return true;
                }).slice(0, 8).map((node) => node.id || `${node.tagName.toLowerCase()}.${node.className}`);
            const primary = document.querySelector('.candidate-tabs a[aria-current="page"], .candidate-tabs a');
            const primaryStyle = primary ? getComputedStyle(primary) : null;
            return {
                documentOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
                outside, overlaps, chartOverflow, viewportOutside,
                primaryUsable: Boolean(primary && visible(primary) && primaryStyle.pointerEvents !== 'none'),
            };
        }"""
    )


def _lens_calls(page, cid=CID):
    return [query for path, query in page.api_requests if path.endswith(f"/candidates/{cid}")]


def test_run_table_opens_workspace_and_summary_lens_round_trip(served, page):
    _install_routes(page, {})
    page.goto(f"{served}/research/runs/{RUN_ID}", wait_until="networkidle")
    page.wait_for_selector(f"#research-candidate-body a[data-open-candidate='{CID}']")
    open_link = page.locator(f"#research-candidate-body a[data-open-candidate='{CID}']")
    assert open_link.get_attribute("href") == f"{WORKSPACE}/{CID}/summary"
    assert "btn-primary" in open_link.get_attribute("class")
    stability_link = page.locator(f"#research-candidate-body tr[data-candidate-id='{CID}'] a", has_text="Stability")
    assert stability_link.get_attribute("href") == f"{WORKSPACE}/{CID}/stability"
    open_link.click()
    page.wait_for_url(f"**{WORKSPACE}/{CID}/summary")
    page.wait_for_function("() => !document.getElementById('summary-metrics-wrap').hidden")

    # Persistent header: identity, run context, provenance and parent.
    assert page.locator("#candidate-rule").inner_text() == "Instrument = ES AND Risk ≥ 12 ticks"
    header = page.locator("#candidate-header").inner_text()
    assert "2.00R · locked to run" in header
    assert "combination-v1" in header and "v2" in header
    assert "2012-01-04 → 2019-12-31" in header and "2020-01-01 → 2021-06-30" in header
    assert "Pareto frontier, Top expectancy" in page.locator("#candidate-provenance").inner_text()
    assert "◆ Pareto · original discovery" in page.locator("#candidate-identity-badges").inner_text()
    assert page.locator("#candidate-identity-meta [data-candidate-parent-link]").get_attribute("href") == f"{WORKSPACE}/{PARENT}/summary"
    predicates = page.locator("#summary-predicate-body").inner_text()
    assert "risk_ticks" in predicates and ">=" in predicates and "12" in predicates and "310 (38.8%)" in predicates
    assert "1,616,614" in page.locator("#summary-interpretation-warning").inner_text()
    assert page.locator("#candidate-headline-discovery-exp").inner_text() == "+0.800R"
    assert page.locator("#candidate-headline-confirmation-exp").inner_text() == "+0.700R"
    assert page.locator("#candidate-lens-notice").is_hidden()
    assert page.locator("#summary-metrics-body", has_text="Break-even exits").count() == 0

    # Valid BE thresholds only (strictly below the +2R target).
    options = page.locator("#candidate-break-even option").evaluate_all("(items) => items.map((item) => item.value)")
    assert options == ["off", "0.5", "0.75", "1.0", "1.25", "1.5"]

    page.click("#candidate-direction button[data-direction='reverse']")
    page.wait_for_function("() => document.getElementById('candidate-headline-discovery-exp').textContent === '-0.600R'")
    assert "direction=reverse" in page.url
    page.select_option("#candidate-break-even", "1.0")
    page.wait_for_function("() => document.getElementById('candidate-headline-discovery-exp').textContent === '-0.400R'")
    page.wait_for_function("() => !document.getElementById('summary-metrics-wrap').hidden")
    assert "direction=reverse" in page.url and "be=1.0" in page.url
    assert page.locator("#summary-metrics-body", has_text="Break-even exits").count() == 1
    assert "Reverse" in page.locator("#summary-semantics").inner_text() and "BE @ +1.0R" in page.locator("#summary-semantics").inner_text()
    assert _lens_calls(page)[-1] == {"direction_mode": "reverse", "break_even_trigger_r": "1"}
    # Provenance stays original-direction; the lens never re-selects.
    assert "◆ Pareto · original discovery" in page.locator("#candidate-identity-badges").inner_text()
    for tab in ("summary", "population", "stability", "execution", "paths"):
        href = page.locator(f".candidate-tabs [data-candidate-tab-link='{tab}']").get_attribute("href")
        assert href == f"{WORKSPACE}/{CID}/{tab}?direction=reverse&be=1.0", tab
    assert page.locator("#candidate-breadcrumb-run").get_attribute("href") == f"/research/runs/{RUN_ID}?direction=reverse&break_even=1"

    page.reload(wait_until="networkidle")
    page.wait_for_function("() => document.getElementById('candidate-headline-discovery-exp').textContent === '-0.400R'")
    assert page.locator("#candidate-direction button.active").inner_text() == "Reverse"
    assert page.locator("#candidate-break-even").input_value() == "1.0"

    page.click(".candidate-tabs [data-candidate-tab-link='paths']")
    page.wait_for_url(f"**{WORKSPACE}/{CID}/paths?direction=reverse&be=1.0*")
    page.wait_for_function("() => !document.getElementById('paths-content').hidden")
    assert page.locator("#candidate-direction button.active").inner_text() == "Reverse"
    assert not page.console_errors


def test_invalid_break_even_is_reported_and_never_requested(served, page):
    _install_routes(page, {})
    page.goto(f"{served}{WORKSPACE}/{CID}/summary?be=2.0&direction=reverse", wait_until="networkidle")
    page.wait_for_function("() => !document.getElementById('summary-metrics-wrap').hidden")
    warning = page.locator("#candidate-lens-warning")
    assert warning.is_visible() and "'2.0' is not a valid threshold" in warning.inner_text()
    assert "be=" not in page.url and "direction=reverse" in page.url
    assert all("break_even_trigger_r" not in query for query in _lens_calls(page))
    assert page.locator("#candidate-break-even").input_value() == "off"
    assert not page.console_errors


def test_missing_break_even_requires_explicit_generation_and_reloads_candidate_and_run(served, page):
    model = {"managed_missing": True, "managed_ready": False}
    _install_routes(page, model)
    page.goto(f"{served}{WORKSPACE}/{CID}/summary", wait_until="networkidle")
    page.select_option("#candidate-break-even", "1.0")
    prompt = page.locator("#candidate-managed-state .managed-results-card[data-state='missing']")
    prompt.wait_for()
    assert "Break-even results are not generated" in prompt.inner_text()
    assert "Target: +2.0R" in prompt.inner_text()
    assert "Management: BE @ +1.0R" in prompt.inner_text()
    assert not [item for item in page.api_methods if item == ("POST", "/api/replay/managed-results/run")]
    prompt.get_by_role("button", name="Generate Managed Results").click()
    page.wait_for_function("() => document.getElementById('candidate-headline-discovery-exp').textContent === '+0.450R'")
    assert model["managed_request"] == {
        "target_r": 2.0, "direction_mode": "original", "break_even_trigger_r": 1,
        "execution_model_version": "v1", "resolution": "1m",
    }
    assert page.api_methods.count(("POST", "/api/replay/managed-results/run")) == 1
    assert page.locator("#candidate-managed-state").is_hidden()

    model["managed_ready"] = False
    page.goto(f"{served}/research/runs/{RUN_ID}", wait_until="networkidle")
    page.select_option("#research-break-even", "1")
    run_prompt = page.locator("#research-managed-state .managed-results-card[data-state='missing']")
    run_prompt.wait_for()
    assert "Break-even results are not generated" in run_prompt.inner_text()
    run_prompt.get_by_role("button", name="Generate Managed Results").click()
    page.wait_for_selector(f"#research-candidate-body a[data-open-candidate='{CID}']")
    assert page.locator("#research-managed-state").is_hidden()
    assert page.api_methods.count(("POST", "/api/replay/managed-results/run")) == 2
    unexpected = [error for error in page.console_errors if "409" not in error]
    assert not unexpected



def test_invalid_run_and_candidate_show_local_states(served, page):
    _install_routes(page, {})
    page.goto(f"{served}/research/runs/CR-missing/candidates/{CID}/paths", wait_until="networkidle")
    state = page.locator("#candidate-paths [data-state='invalid-run']")
    state.wait_for()
    assert "Run CR-missing was not found" in state.inner_text()
    assert page.locator("#candidate-direction button").first.is_disabled()

    page.goto(f"{served}{WORKSPACE}/C-missing/stability", wait_until="networkidle")
    state = page.locator("#candidate-stability [data-state='invalid-candidate']")
    state.wait_for()
    assert "Candidate C-missing was not found" in state.inner_text()
    assert state.locator("a").get_attribute("href") == f"/research/runs/{RUN_ID}"
    unexpected = [error for error in page.console_errors if "404" not in error]
    assert not unexpected


def test_population_tab_period_lens_notice_and_explorer_links(served, page):
    _install_routes(page, {})
    page.goto(f"{served}{WORKSPACE}/{CID}/population?direction=reverse&be=1.0", wait_until="networkidle")
    page.wait_for_function("() => !document.getElementById('population-results').hidden")
    first = _calls(page, "/population")[0]
    assert first == {"period": "confirmation", "direction_mode": "reverse"}
    assert "period=confirmation" in page.url
    notice = page.locator("#candidate-lens-notice")
    assert notice.is_visible()
    assert "Break-even management is not supported by the population slice" in notice.inner_text()
    assert "Reverse + BE @ +1.0R" in notice.inner_text()
    assert page.locator("#population-semantics").inner_text().split() == ["Showing", "Reverse", "Unmanaged"]
    assert "-0.500R" in page.locator("#population-body").inner_text()
    assert "52.10%–64.30%" in page.locator("#population-body").inner_text()

    browse = page.locator('#population-browse').get_attribute('href')
    explorer = page.locator("#population-explorer").get_attribute("href")
    browse_payload = _handoff_state(browse, 'population')
    explorer_payload = _handoff_state(explorer, 'state')
    assert urlparse(browse).path == '/setups'
    assert urlparse(explorer).path == '/explorer'
    assert browse_payload == explorer_payload
    assert explorer_payload['target'] == 2.0 and explorer_payload['direction_mode'] == 'reverse'
    assert explorer_payload['filters'] == _candidate()['filters'] + EXACT_PERIODS['confirmation']
    assert explorer_payload['source_candidate'] == CID and explorer_payload['source_run'] == RUN_ID
    assert explorer_payload['period'] == 'confirmation'
    assert explorer_payload['source_break_even'] == 1.0 and explorer_payload['unmanaged_warning'] is True

    page.click("#population-period button[data-period='discovery']")
    page.wait_for_function("() => location.search.includes('period=discovery')")
    page.wait_for_function("() => !document.getElementById('population-results').hidden")
    assert _calls(page, "/population")[-1] == {"period": "discovery", "direction_mode": "reverse"}
    page.click("#population-period button[data-period='all']")
    page.wait_for_function("() => location.search.includes('period=all')")
    assert _calls(page, "/population")[-1]["period"] == "all"

    # Changing only break-even keeps the unmanaged slice; the notice follows the lens.
    count = len(_calls(page, "/population"))
    page.select_option("#candidate-break-even", "off")
    page.wait_for_function("() => document.getElementById('candidate-lens-notice').hidden")
    assert len(_calls(page, "/population")) == count
    assert not page.console_errors


def test_stability_tab_renders_stored_audit_and_empty_state(served, page):
    _install_routes(page, {})
    page.goto(f"{served}{WORKSPACE}/{CID}/stability?direction=reverse", wait_until="networkidle")
    page.wait_for_function("() => !document.getElementById('stability-content').hidden")
    assert page.locator("#stability-flags .flag-badge").all_inner_texts() == [
        "Coverage: Broad", "Annual: Mostly Positive", "Confirmation: Mixed", "Sample: Small"]
    cards = page.locator("#stability-cards").text_content()  # titles are uppercased by CSS only
    assert "Confirmation Stability (2020–2021)" in cards and "+0.310R" in cards
    assert page.locator("#stability-annual-body tr").count() == 2
    assert "SR-ws" in page.locator("#stability-audit").inner_text()
    assert "1,616,614" in page.locator("#stability-warning").inner_text()
    assert page.locator("#stability-chart svg circle").count() == 2
    notice = page.locator("#candidate-lens-notice")
    assert notice.is_visible() and "Original direction / unmanaged outcomes only" in notice.inner_text()
    assert page.locator("#stability-semantics").inner_text().split() == ["Showing", "Original", "Unmanaged"]

    page.click("#stability-tab-rolling")
    assert page.locator("#stability-panel-rolling").is_visible() and page.locator("#stability-panel-annual").is_hidden()
    assert "view=rolling" in page.url
    page.reload(wait_until="networkidle")
    page.wait_for_function("() => !document.getElementById('stability-content').hidden")
    assert page.locator("#stability-panel-rolling").is_visible()
    assert "2022-2023" in page.locator("#stability-rolling-body").inner_text()

    page.goto(f"{served}{WORKSPACE}/{UNAUDITED}/stability", wait_until="networkidle")
    empty = page.locator("#stability-state [data-state='no-data']")
    empty.wait_for()
    assert "No stability audit available for this candidate/run." in empty.inner_text()
    assert empty.locator("a").get_attribute("href") == f"/research/runs/{RUN_ID}#research-stability"
    assert not any(path.endswith("/stability/run") for path, _ in page.api_requests)
    unexpected = [error for error in page.console_errors if "404" not in error]
    assert not unexpected


def test_execution_tab_locks_target_and_restores_assumptions(served, page):
    _install_routes(page, {})
    page.goto(f"{served}{WORKSPACE}/{CID}/execution?direction=reverse&be=1.0", wait_until="networkidle")
    page.wait_for_function("() => !document.getElementById('cand-exec-results').hidden")
    first = _calls(page, "/api/execution-cost-analysis")[0]
    assert first == {"scope": "candidate", "run_id": RUN_ID, "candidate_id": CID, "period_scope": "confirmation",
                     "risk_budget_usd": "300", "fee_profile": "prop_firm_standard", "slippage_profile": "moderate"}
    target = page.locator("#cand-exec-target")
    assert target.is_disabled() and target.input_value().startswith("2.00 R · locked")
    assert page.locator("#exec-cand-2t-exp").inner_text() == "+0.200R"
    assert page.locator("#exec-scenarios-tbody tr").count() == 6
    assert page.locator("#exec-scenarios-tbody tr").first.locator("td").nth(10).inner_text() == "+19.95R"
    assert page.locator("#exec-transitions-tbody").inner_text().startswith("WIN")
    notice = page.locator("#candidate-lens-notice")
    assert notice.is_visible() and "Original / unmanaged candidate outcomes" in notice.inner_text()
    assert "exec-candidate-run" not in page.content()

    page.fill("#cand-exec-budget", "450")
    page.locator("#cand-exec-budget").dispatch_event("change")
    page.select_option("#cand-exec-fee-profile", "retail_standard")
    page.select_option("#cand-exec-penalty-profile", "heavy")
    page.select_option("#cand-exec-period", "all")
    page.wait_for_function("() => document.getElementById('exec-kpi-net-pnl').textContent.includes('4,500')")
    last = _calls(page, "/api/execution-cost-analysis")[-1]
    assert last["risk_budget_usd"] == "450" and last["fee_profile"] == "retail_standard"
    assert last["slippage_profile"] == "heavy" and last["period_scope"] == "all" and "target_r" not in last
    for fragment in ("risk_budget_usd=450", "fee_profile=retail_standard", "penalty_profile=heavy", "period=all"):
        assert fragment in page.url
    page.reload(wait_until="networkidle")
    page.wait_for_function("() => !document.getElementById('cand-exec-results').hidden")
    assert page.locator("#cand-exec-budget").input_value() == "450"
    assert page.locator("#cand-exec-fee-profile").input_value() == "retail_standard"
    assert page.locator("#cand-exec-penalty-profile").input_value() == "heavy"
    assert page.locator("#cand-exec-period").input_value() == "all"
    assert not page.console_errors


def test_paths_tab_defaults_starts_history_and_lens(served, page):
    _install_routes(page, {})
    page.goto(f"{served}{WORKSPACE}/{CID}/paths", wait_until="networkidle")
    page.wait_for_function("() => !document.getElementById('paths-content').hidden")
    calls = _calls(page, "/start-paths")
    assert calls[0]["paths"] == "all" and calls[0]["period_scope"] == "confirmation" and calls[0]["direction_mode"] == "original"
    expected = _paths("all")
    assert page.locator("#paths-body tr").count() == len(expected["paths"])
    # Each representative renders separate gross and execution-adjusted net lines.
    assert page.locator("#paths-chart svg path").count() == 2 * len(expected["representative_paths"])
    assert page.locator("#paths-distribution .candidate-dist-row").count() == len(expected["terminal_r_distribution"])
    dependence = page.locator("#paths-dependence").inner_text()
    assert "not independent trials" in dependence and "null" not in dependence
    links = page.locator('#paths-body tr').first.locator('a')
    for index, field in enumerate(('first_setup_id', 'last_setup_id')):
        href = links.nth(index).get_attribute('href')
        assert urlparse(href).path == f"/setups/{expected['paths'][0][field]}"
        payload = _handoff_state(href, 'population')
        assert payload['filters'] == _candidate()['filters'] + EXACT_PERIODS['confirmation']
        assert payload['source_candidate'] == CID and payload['source_run'] == RUN_ID
        assert payload['period'] == 'confirmation'

    # Sorting by terminal R (descending first).
    page.click("#paths-table th[data-sort='gross_terminal_r']")
    values = [float(text.replace("R", "")) for text in page.locator("#paths-body tr td:nth-child(4)").all_inner_texts()]
    assert values == sorted(values, reverse=True)

    page.click("#paths-starts-buttons button[data-starts='50']")
    page.wait_for_function("() => location.search.includes('paths=50')")
    page.wait_for_function("() => !document.getElementById('paths-content').hidden")
    assert _calls(page, "/start-paths")[-1]["paths"] == "50"
    assert page.locator("#paths-body tr").count() == len(_paths("50")["paths"])

    page.click("#paths-period button[data-period='all']")
    page.wait_for_function("() => location.search.includes('period=all')")
    page.click("#candidate-direction button[data-direction='reverse']")
    page.select_option("#candidate-break-even", "1.0")
    page.wait_for_function("() => document.getElementById('paths-semantics').textContent.includes('BE @ +1.0R')")
    assert _calls(page, "/start-paths")[-1]["direction_mode"] == "reverse"
    assert _calls(page, "/start-paths")[-1]["break_even_trigger_r"] == "1"
    assert page.locator("#candidate-lens-notice").is_hidden()

    page.reload(wait_until="networkidle")
    page.wait_for_function("() => !document.getElementById('paths-content').hidden")
    assert page.locator("#paths-starts-buttons button.active").inner_text() == "50"
    assert page.locator("#paths-period button.active").inner_text() == "All"
    assert _calls(page, "/start-paths")[-1]["direction_mode"] == "reverse"
    assert not page.console_errors


def test_paths_newer_request_wins_over_slow_stale_response(served, page, monkeypatch):
    def fake_start_paths(run_id, candidate_id):
        starts = request.args.get("paths", "all")
        if starts == "50":
            time.sleep(1.5)
        return jsonify(_paths(starts))

    monkeypatch.setitem(dashboard_app.app.view_functions, "api_combination_candidate_start_paths", fake_start_paths)
    _install_routes(page, {"passthrough_paths": True})
    page.goto(f"{served}{WORKSPACE}/{CID}/paths", wait_until="networkidle")
    page.wait_for_function("() => !document.getElementById('paths-content').hidden")
    page.click("#paths-starts-buttons button[data-starts='50']")
    page.click("#paths-starts-buttons button[data-starts='100']")
    page.wait_for_function("() => !document.getElementById('paths-content').hidden")
    page.wait_for_timeout(2000)
    expected = _paths("100")["selected_start_count"]
    assert f"Analyzed {expected:,} of 100 eligible" in page.locator("#paths-summary-sub").inner_text()
    assert page.locator("#paths-starts-buttons button.active").inner_text() == "100" and "paths=100" in page.url
    assert not [error for error in page.console_errors if "abort" not in error.lower()]


@pytest.mark.parametrize(
    ("width", "height"),
    ((1440, 900), (1200, 800), (1024, 768), (430, 932)),
)
def test_candidate_workspaces_have_no_page_overflow_or_panel_overlap(served, page, width, height):
    """Every candidate tab keeps overflow local and its primary tab/control usable."""
    _install_routes(page, {})
    page.set_viewport_size({"width": width, "height": height})

    for tab in ("summary", "population", "stability", "execution", "paths"):
        page.goto(f"{served}{WORKSPACE}/{CID}/{tab}", wait_until="networkidle")
        page.wait_for_function(
            "() => document.getElementById('candidate-rule')?.textContent !== 'Loading frozen rule…'"
        )
        if tab == "paths":
            page.wait_for_function("() => !document.getElementById('paths-content').hidden")
        findings = _layout_findings(page)
        assert findings == {
            "documentOverflow": 0,
            "outside": [],
            "overlaps": [],
            "chartOverflow": 0,
            "viewportOutside": [],
            "primaryUsable": True,
        }, (width, tab, findings)
