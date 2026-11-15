"""Playwright coverage for Prop Evaluation inside Candidate 30-Day Paths.

The real pages and APIs run against a throwaway DuckDB (canonical setups and bar views over the real
Parquet files; stored outcomes, with fill / exit prices added here, live only in the temporary database).
Nothing touches data/research.duckdb.
"""

from __future__ import annotations

import threading
import time
from urllib.parse import parse_qs, urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402
from src.dashboard.queries import get_dashboard_db  # noqa: E402
from src.research import combination_store as store  # noqa: E402
from src.research.combination_search import SearchConfig, run_search  # noqa: E402
from tests.dashboard.test_stage6_workspaces_ui import (  # noqa: E402,F401  (fixtures reused as-is)
    _seed,
    idle_job_managers,
    page,
)

COUNT_TABLES = ("setups", "fixed_r_results", "setup_features", "combination_runs", "combination_results")
PRICED = """
UPDATE fixed_r_results SET
    fill_price = signal_entry_reference,
    fill_time = order_creation_ts,
    exit_time = order_creation_ts + INTERVAL 30 MINUTE,
    exit_price = CASE
        WHEN outcome = 'WIN' THEN signal_entry_reference
             + CASE WHEN side = 'buy' THEN 1 ELSE -1 END * effective_target_r * abs(signal_entry_reference - structural_stop_price)
        WHEN outcome = 'LOSS' THEN structural_stop_price
    END
"""


# Serves the dashboard over views of the canonical Parquet data (data/setups, data/bars), which this repository does not ship.
# The browser test needs that private data, so it is not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


@pytest.fixture
def served_run(tmp_path, monkeypatch):
    con = get_dashboard_db(tmp_path / "research.duckdb")
    _seed(con)
    con.execute(PRICED)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    result = run_search(
        con,
        SearchConfig(target_r=2.0, discovery_end="2019-12-31", max_depth=1, min_total=100, min_decided=50,
                     min_retained_pct=0.5, top_k=5),
        persist=True,
    )
    candidate = store.get_candidates(con, result["run_id"])["rows"][0]["candidate_id"]
    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        yield {
            "con": con,
            "url": f"{base}/research/runs/{result['run_id']}/candidates/{candidate}/paths",
            "run_id": result["run_id"],
        }
    finally:
        server.shutdown()
        thread.join(timeout=5)
        con.close()


def _open(page, served, query: str = "") -> None:
    page.goto(f"{served['url']}?penalty_profile=zero{query}", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('candidate-rule')?.textContent !== 'Loading frozen rule…'", timeout=30000)


def _open_prop(page, served, query: str = "") -> None:
    _open(page, served, f"&analysis=prop{query}")
    page.wait_for_selector("#prop-run:not([disabled])", timeout=30000)


def _run(page) -> None:
    page.click("#prop-run")
    page.wait_for_selector("#prop-results:not([hidden])", timeout=90000)


def _prop_requests(page) -> list[dict]:
    return [{k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
            for method, url in page.requests if "/prop-paths" in url and "start_date" not in url]


def _overflow(page) -> dict:
    return page.evaluate(
        """() => {
            const de = document.documentElement;
            const vw = de.clientWidth;
            const outside = [];
            for (const sel of ['#paths-prop .research-panel', '#prop-curves canvas', '#prop-curves svg', '#prop-detail-curve svg']) {
                document.querySelectorAll(sel).forEach((node) => {
                    const r = node.getBoundingClientRect();
                    if (r.width && (r.right > vw + 1 || r.left < -1)) outside.push(sel);
                });
            }
            return { page: de.scrollWidth - vw, outside };
        }"""
    )


# ---------------------------------------------------------------------------
# Mode switch and URL state
# ---------------------------------------------------------------------------


def test_strategy_is_the_default_and_mode_switch_round_trips_through_the_url(served_run, page):
    _open(page, served_run)
    page.wait_for_selector("#paths-content:not([hidden])", timeout=90000)
    assert page.locator("#paths-analysis button.active").inner_text() == "Strategy"
    assert page.locator("#paths-prop").is_hidden() and page.locator("#paths-risk-budget-field").is_visible()
    assert "analysis" not in page.url

    page.click("#paths-analysis button[data-analysis='prop']")
    page.wait_for_selector("#prop-run:not([disabled])")
    assert page.locator("#paths-strategy").is_hidden() and page.locator("#paths-prop").is_visible()
    assert page.locator("#paths-risk-budget-field").is_hidden()
    assert "analysis=prop" in page.url

    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#prop-run:not([disabled])", timeout=30000)
    assert page.locator("#paths-analysis button.active").inner_text() == "Prop Evaluation"

    page.click("#paths-analysis button[data-analysis='strategy']")
    page.wait_for_selector("#paths-content:not([hidden])", timeout=90000)
    assert "analysis" not in page.url and "rulebook" not in page.url
    assert not page.console_errors


def test_account_presets_load_complete_rulebooks_and_editing_makes_it_custom(served_run, page):
    _open_prop(page, served_run)
    assert [page.input_value(f"#{i}") for i in ("prop-balance", "prop-target", "prop-max-loss")] == ["50000", "3000", "2000"]
    assert page.input_value("#prop-trailing") == "eod" and page.input_value("#prop-trail-lock") == "50000"

    page.select_option("#prop-rulebook", "custom_150k")
    assert [page.input_value(f"#{i}") for i in ("prop-balance", "prop-target", "prop-max-loss", "prop-trail-lock")] == [
        "150000", "9000", "4500", "150000"]
    assert "rulebook=custom_150k" in page.url

    page.fill("#prop-target", "7000")
    page.locator("#prop-target").dispatch_event("change")
    assert page.input_value("#prop-rulebook") == "custom"
    assert "rulebook=custom" in page.url and "target=7000" in page.url

    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#prop-run:not([disabled])", timeout=30000)
    assert page.input_value("#prop-rulebook") == "custom" and page.input_value("#prop-target") == "7000"
    assert page.input_value("#prop-balance") == "150000"                    # custom is a diff over the 50K base


def test_daily_loss_limit_toggle_and_trailing_options(served_run, page):
    _open_prop(page, served_run)
    assert page.locator("#prop-dll").is_disabled()
    page.check("#prop-dll-enabled")
    assert page.locator("#prop-dll").is_enabled() and page.input_value("#prop-dll") == "1000"
    assert "dll=1000" in page.url and page.input_value("#prop-rulebook") == "custom"
    options = page.locator("#prop-trailing option").all_inner_texts()
    assert len(options) == 3 and not any("ntraday" in o for o in options)


def test_risk_policy_selector_divisor_and_floor_inputs_and_restore(served_run, page):
    _open_prop(page, served_run)
    assert page.input_value("#prop-risk-policy") == "buffer_divisor"
    assert page.input_value("#prop-divisor") == "3" and page.input_value("#prop-floor") == "300"
    assert "floor is not clamped" in page.locator("#prop-risk-explain").inner_text()

    page.fill("#prop-divisor", "4")
    page.locator("#prop-divisor").dispatch_event("change")
    page.fill("#prop-floor", "250")
    page.locator("#prop-floor").dispatch_event("change")
    assert "remaining MLL buffer / 4" in page.locator("#prop-risk-explain").inner_text()
    assert "divisor=4" in page.url and "floor=250" in page.url

    page.select_option("#prop-risk-policy", "fixed")
    assert page.locator("#prop-risk-usd").is_visible() and page.locator("#prop-divisor").is_hidden()
    page.fill("#prop-risk-usd", "400")
    page.locator("#prop-risk-usd").dispatch_event("change")
    assert "risk_policy=fixed" in page.url and "risk_usd=400" in page.url

    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#prop-run:not([disabled])", timeout=30000)
    assert page.input_value("#prop-risk-policy") == "fixed" and page.input_value("#prop-risk-usd") == "400"
    assert page.input_value("#prop-divisor") == "4" and page.input_value("#prop-floor") == "250"


# ---------------------------------------------------------------------------
# Running, results, detail
# ---------------------------------------------------------------------------


def test_run_sends_shared_execution_settings_and_renders_every_result_section(served_run, page):
    _open_prop(page, served_run)
    page.select_option("#paths-fee-profile", "retail_standard")
    page.select_option("#paths-penalty-profile", "zero")
    page.click("#paths-starts-buttons button[data-starts='50']")
    assert page.locator("#prop-results").is_hidden()                        # nothing runs until the explicit action
    assert not _prop_requests(page)

    _run(page)
    request = _prop_requests(page)[-1]
    assert request["fee_profile"] == "retail_standard" and request["penalty_profile"] == "zero"
    assert request["paths"] == "50" and request["period_scope"] == "confirmation"
    assert request["risk_policy"] == "buffer_divisor" and request["divisor"] == "3" and request["floor_usd"] == "300"
    assert request["starting_balance_usd"] == "50000" and request["profit_target_usd"] == "3000"
    for key in ("fee_profile=retail_standard", "penalty_profile=zero", "paths=50", "run=1"):
        assert key in page.url

    cards = page.locator("#prop-outcome-cards .prop-card")
    assert cards.count() == 5
    assert page.locator("[data-card='mode']").inner_text().startswith("MOST COMMON OUTCOME")
    assert page.locator("#prop-body tr").count() == 50
    assert page.locator("#prop-pnl-dist .prop-dist-row").count() > 0 and page.locator("#prop-dd-dist .prop-dist-row").count() > 0
    assert "Fixed bins of" in page.locator("#prop-pnl-sub").inner_text()
    assert page.locator("#prop-curves canvas").count() == 2 and page.locator("#prop-curves svg.prop-hist-svg").count() == 1
    assert "Starting budget" in page.locator("#prop-risk-diag").inner_text()
    assert "Median max drawdown" in page.locator("#prop-stats").inner_text()
    assert page.locator("#prop-compare-panel").is_hidden()
    assert not page.console_errors

    # Sorting by terminal P&L (descending first).
    page.click("#prop-table th[data-sort='terminal_pnl']")
    values = [float(t.replace("$", "").replace(",", "").replace("+", "").replace("−", "-"))
              for t in page.locator("#prop-body tr td:nth-child(11)").all_inner_texts()]
    assert values == sorted(values, reverse=True)


def test_loading_state_is_visible_while_the_simulation_runs(served_run, page):
    _open_prop(page, served_run)
    page.route("**/prop-paths*", lambda route: (time.sleep(1.2), route.continue_()))
    page.click("#prop-run")
    page.wait_for_selector("#prop-state [data-state='loading']", timeout=5000)
    assert page.locator("#prop-run").is_disabled()
    page.wait_for_selector("#prop-results:not([hidden])", timeout=90000)
    assert page.locator("#prop-state [data-state]").count() == 0 and page.locator("#prop-run").is_enabled()


def test_validation_and_server_errors_show_an_error_state_without_results(served_run, page):
    _open_prop(page, served_run)
    page.fill("#prop-max-loss", "60000")
    page.locator("#prop-max-loss").dispatch_event("change")
    page.click("#prop-run")
    error = page.locator("#prop-state [data-state='error']")
    error.wait_for()
    assert "smaller than the starting balance" in error.inner_text()
    assert not _prop_requests(page) and page.locator("#prop-results").is_hidden()

    page.fill("#prop-max-loss", "2000")
    page.locator("#prop-max-loss").dispatch_event("change")
    page.route("**/prop-paths*", lambda route: route.fulfill(status=500, content_type="application/json", body='{"error": "boom"}'))
    page.click("#prop-run")
    page.locator("#prop-state [data-state='error']").wait_for()
    assert "boom" in page.locator("#prop-state").inner_text() and page.locator("#prop-results").is_hidden()


def test_changing_a_setting_marks_results_stale_and_run_restores_them(served_run, page):
    _open_prop(page, served_run, "&paths=50")
    _run(page)
    assert page.locator("#prop-stale").is_hidden() and "run=1" in page.url
    page.fill("#prop-floor", "500")
    page.locator("#prop-floor").dispatch_event("change")
    assert page.locator("#prop-stale").is_visible() and "run=1" not in page.url and "floor=500" in page.url
    _run(page)
    assert page.locator("#prop-stale").is_hidden()
    assert _prop_requests(page)[-1]["floor_usd"] == "500"


def test_shared_controls_mark_results_stale_and_run_flag_reloads_results(served_run, page):
    _open_prop(page, served_run, "&paths=50")
    _run(page)
    page.click("#paths-period button[data-period='all']")
    assert page.locator("#prop-stale").is_visible()
    page.reload(wait_until="domcontentloaded")
    page.wait_for_selector("#prop-run:not([disabled])", timeout=30000)
    assert page.locator("#prop-results").is_hidden()                         # `run` was cleared when settings changed

    _run(page)
    page.reload(wait_until="domcontentloaded")                              # run=1 present: results come back on their own
    page.wait_for_selector("#prop-results:not([hidden])", timeout=90000)
    assert page.locator("#prop-body tr").count() == 50
    assert _prop_requests(page)[-1]["period_scope"] == "all"


def test_path_detail_expands_on_demand_with_trade_rows_and_setup_links(served_run, page):
    _open_prop(page, served_run, "&paths=100")
    _run(page)
    page.click("#prop-table th[data-sort='trades_taken']")
    first = page.locator("#prop-body tr").first
    start = first.locator("button.prop-inspect").get_attribute("data-start")
    assert page.locator("#prop-detail-panel").is_hidden()
    first.locator("button.prop-inspect").click()
    page.wait_for_selector("#prop-detail-body tr", timeout=60000)
    assert page.locator("#prop-detail-panel").is_visible() and start in page.locator("#prop-detail-title").inner_text()
    detail_requests = [url for _, url in page.requests if "start_date=" in url]
    assert len(detail_requests) == 1 and f"start_date={start}" in detail_requests[0]
    header = [h.strip() for h in page.locator("#prop-detail-table thead th").all_inner_texts()]
    for column in ("Balance Before", "Threshold", "Buffer Before", "Risk Budget", "Stop Ticks", "Contracts", "Fees",
                   "Gross R", "Net P&L", "Balance After", "Buffer After", "State"):
        assert column in header
    assert page.locator("#prop-detail-curve svg").count() == 1
    link = page.locator("#prop-detail-body a.candidate-setup-link").first
    assert urlparse(link.get_attribute("href")).path.startswith("/setups/SIG-")
    page.click("#prop-detail-close")
    assert page.locator("#prop-detail-panel").is_hidden()


def test_table_setup_links_open_the_setups_workspace(served_run, page):
    _open_prop(page, served_run, "&paths=100")
    _run(page)
    page.click("#prop-table th[data-sort='trades_taken']")
    link = page.locator("#prop-body a.candidate-setup-link").first
    assert urlparse(link.get_attribute("href")).path.startswith("/setups/SIG-")
    assert "population=" in link.get_attribute("href")


def test_zero_trade_windows_render_cleanly(served_run, page):
    _open_prop(page, served_run, "&period=all")
    _run(page)
    rows = page.locator("#prop-body tr")
    zero = [rows.nth(i) for i in range(min(rows.count(), 400))
            if rows.nth(i).locator("td:nth-child(7)").inner_text().startswith("0 (zero-trade)")]
    if zero:                                                               # the seeded data may not leave empty 30-day windows
        cells = zero[0].locator("td").all_inner_texts()
        assert "Expired" in cells[3] and cells[4] == "—" and cells[18] == "—" and cells[19] == "—"


def test_compare_account_sizes_renders_three_complete_columns(served_run, page):
    _open_prop(page, served_run, "&paths=50")
    page.check("#prop-compare")
    assert "compare=1" in page.url
    _run(page)
    assert _prop_requests(page)[-1]["compare"] == "accounts"
    assert page.locator("#prop-compare-panel").is_visible()
    header = page.locator("#prop-compare-table thead th").all_inner_texts()
    assert header[1:] == ["Custom 50K", "Custom 100K", "Custom 150K"]
    text = page.locator("#prop-compare-table").inner_text()
    for label in ("Pass %", "Fail %", "Expire %", "Median terminal P&L", "Median max drawdown", "Median risk / trade"):
        assert label in text


@pytest.mark.parametrize("lens", ["&be=1", "&direction=reverse&be=1"])
def test_unsupported_lens_shows_the_exact_notice_and_blocks_the_run(served_run, page, lens):
    _open(page, served_run, f"&analysis=prop{lens}")
    notice = page.locator("#prop-lens-notice")
    notice.wait_for()
    assert "Prop-account simulation is available for Original and Reverse with break-even Off" in notice.inner_text()
    assert page.locator("#prop-run").is_disabled() and page.locator("#prop-results").is_hidden()
    assert not _prop_requests(page)


def test_reverse_lens_is_no_longer_blocked_and_runs_the_stored_reverse_replay(served_run, page):
    served_run["con"].execute(PRICED.replace("fixed_r_results", "reverse_fixed_r_results"))
    _open(page, served_run, "&analysis=prop&direction=reverse&paths=50")
    page.wait_for_selector("#prop-run:not([disabled])", timeout=30000)
    assert page.locator("#prop-lens-notice").is_hidden()
    _run(page)
    assert _prop_requests(page)[-1]["direction_mode"] == "reverse"
    assert page.locator("#prop-results").is_visible() and not page.console_errors


def test_reverse_lens_without_stored_reverse_replay_shows_an_explicit_error_not_original_results(served_run, page):
    served_run["con"].execute("DELETE FROM reverse_fixed_r_results")
    _open(page, served_run, "&analysis=prop&direction=reverse&paths=50")
    page.wait_for_selector("#prop-run:not([disabled])", timeout=30000)
    page.click("#prop-run")
    page.wait_for_selector("#prop-state [data-state='error']", timeout=60000)
    assert "Reverse" in page.locator("#prop-state").inner_text() and page.locator("#prop-results").is_hidden()


def test_warnings_and_rulebook_disclaimer_are_visible(served_run, page):
    _open_prop(page, served_run)
    warnings = page.locator("#prop-warnings").inner_text()
    assert "overlap and are not independent trials" in warnings and "multiple-testing" in warnings
    assert "deterministic sensitivity assumptions" in warnings and "not a probability" in warnings
    assert "only as accurate as the configured rules" in page.locator("#prop-config-note").inner_text()


def test_prop_ui_is_read_only(served_run, page):
    con = served_run["con"]
    before = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in COUNT_TABLES}
    _open_prop(page, served_run, "&paths=50")
    page.check("#prop-compare")
    _run(page)
    page.locator("#prop-body button.prop-inspect").first.click()
    page.wait_for_selector("#prop-detail-body tr", timeout=60000)
    assert {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in COUNT_TABLES} == before
    assert not [m for m, _ in page.requests if m != "GET"]


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("width", "height"), ((1920, 1080), (1366, 768), (1024, 768), (430, 932)))
def test_prop_mode_keeps_overflow_local_at_every_viewport(served_run, page, width, height):
    page.set_viewport_size({"width": width, "height": height})
    _open_prop(page, served_run, "&paths=50")
    assert _overflow(page) == {"page": 0, "outside": []}                    # configuration panel alone
    page.check("#prop-compare")
    _run(page)
    page.locator("#prop-body button.prop-inspect").first.click()
    page.wait_for_selector("#prop-detail-body tr", timeout=60000)
    found = _overflow(page)
    assert found["page"] <= 0, found                                       # no document-level horizontal scroll
    assert found["outside"] == [], found
    assert page.locator("#prop-run").is_visible() and page.locator("#prop-run").bounding_box()["x"] >= 0
    wrap = page.locator("#prop-table").locator("xpath=ancestor::div[contains(@class,'research-table-wrap')]")
    assert wrap.evaluate("n => getComputedStyle(n).overflowX") in ("auto", "scroll")
