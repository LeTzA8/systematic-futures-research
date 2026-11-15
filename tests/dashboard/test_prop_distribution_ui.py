"""Playwright coverage for the Prop Evaluation path distribution: every account path on one canvas, the
ending-balance histogram on the right sharing its balance scale, optional overlays, and the DLL lockout diagnostics.

Real pages and APIs on a throwaway DuckDB (same harness as test_setup_simulation_ui.py); nothing touches
data/research.duckdb.  The Current setup matches every opportunity (several per session), so a small daily loss
limit really produces lockouts and refused opportunities.
"""

from __future__ import annotations

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from src.research.setup_definitions import current_setup_definition, save_setup_definition  # noqa: E402
from tests.dashboard.test_prop_paths_ui import PRICED  # noqa: E402
from tests.dashboard.test_setup_simulation_ui import (  # noqa: E402,F401  (fixtures and helpers reused as-is)
    QUICK,
    idle_job_managers,
    open_sim,
    overflow,
    page,
    run_sim,
    served,
    served_run,
    _seed,
)


# Serves the dashboard over views of the canonical Parquet data (data/setups, data/bars), which this repository does not ship.
# The browser test needs that private data, so it is not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


@pytest.fixture
def lab(served_run):
    con = served_run["con"]
    con.execute(PRICED)
    definition = save_setup_definition(con, current_setup_definition())
    return {**served_run, "setup_id": definition.id}


def run_prop(page, lab, query: str = "") -> int:
    """Run Prop Evaluation (all eligible starts) and wait for the chart; returns the number of evaluations."""
    open_sim(page, lab, f"{QUICK}&mode=prop{query}")
    run_sim(page)
    page.wait_for_function("() => document.getElementById('prop-curves')?.dataset.pathsDrawn !== undefined", timeout=60000)
    return int(page.locator("#prop-table-count").inner_text().replace(",", ""))


INKED = """(selector) => {
    const c = document.querySelector(selector);
    const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
    let n = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i]) n += 1;
    return n;
}"""
HIST_TOTAL = "() => [...document.querySelectorAll('.prop-hist-bin')].reduce((s, b) => s + Number(b.dataset.count), 0)"


# ---------------------------------------------------------------------------
# 1-3. every path is drawn; the histogram total equals the number of starts
# ---------------------------------------------------------------------------


def test_every_simulated_path_is_drawn_on_the_canvas(lab, page):
    n = run_prop(page, lab)
    assert n > 100
    assert "All eligible paths" in page.locator("#sim-provenance").inner_text()          # nothing was sampled upstream
    assert page.locator("#prop-curves canvas").count() == 2
    assert page.locator("#prop-curves").get_attribute("data-paths-drawn") == str(n)
    assert page.evaluate(INKED, ".prop-paths-base") > 2_000                               # the canvas actually holds ink
    assert float(page.locator("#prop-curves").get_attribute("data-render-ms")) >= 0
    assert page.locator("#prop-paths-sub").inner_text().startswith(f"All {n:,} simulated start paths")
    assert not page.console_errors


def test_the_ending_balance_histogram_renders_and_its_total_equals_the_number_of_starts(lab, page):
    n = run_prop(page, lab)
    assert page.locator("svg.prop-hist-svg").count() == 1 and page.locator(".prop-hist-bin").count() >= 1
    assert page.evaluate(HIST_TOTAL) == n
    stats = page.locator("#prop-dist-stats").inner_text()
    assert f"{n:,}" in stats and "Total frequency" in stats
    outcome_totals = page.evaluate("""() => ['PASSED','FAILED','EXPIRED'].map(o =>
        [...document.querySelectorAll(`.prop-hist-seg[data-outcome='${o}']`)].reduce((s, e) => s + Number(e.dataset.count), 0))""")
    assert sum(outcome_totals) == n                                                       # grouping preserves N exactly
    for outcome, total in zip(("PASSED", "FAILED", "EXPIRED"), outcome_totals):
        shown = page.locator(f"#prop-outcome-cards [data-card='{outcome.lower()}']").inner_text()
        assert f"{total:,} OF {n:,}" in shown.upper()                                    # ...and agrees with the outcome cards
    legend = page.locator("#prop-curves-legend").inner_text()
    assert "Passed (" in legend and "Failed (" in legend and "Expired (" in legend


def test_distribution_statistics_are_listed_with_neutral_wording(lab, page):
    run_prop(page, lab)
    text = page.locator("#prop-paths-panel").inner_text().lower()                        # headings are upper-cased by CSS
    for label in ("N (every start path)", "Mean", "Median", "Standard deviation", "Skewness", "Excess kurtosis",
                  "Freedman–Diaconis", "Bin width", "Ending balance distribution"):
        assert label.lower() in text, label
    note = page.locator("#prop-dist-note").inner_text()
    assert "not a claim that the balances are normally distributed" in note and "ddof = 0" in note
    assert "bell curve" not in text and "is normally distributed" not in text
    page.locator(".prop-table-view summary").click()
    assert page.locator("#prop-hist-table tbody tr").count() == page.locator(".prop-hist-bin").count()   # table twin of the chart


# ---------------------------------------------------------------------------
# 4-5. optional overlays
# ---------------------------------------------------------------------------


def test_fitted_normal_reference_is_an_optional_clearly_labelled_overlay(lab, page):
    run_prop(page, lab)
    assert page.locator(".prop-hist-normal").count() == 0 and not page.locator("#prop-opt-normal").is_checked()
    page.check("#prop-opt-normal")
    assert page.locator(".prop-hist-normal").count() == 1
    legend = page.locator("#prop-curves-legend").inner_text()
    assert "Fitted normal reference" in legend and "observed mean and standard deviation" in legend
    assert page.evaluate(HIST_TOTAL) == int(page.locator("#prop-table-count").inner_text().replace(",", ""))   # bars unchanged
    page.uncheck("#prop-opt-normal")
    assert page.locator(".prop-hist-normal").count() == 0 and not page.console_errors


def test_percentile_overlay_is_optional_and_the_paths_stay_primary(lab, page):
    run_prop(page, lab)
    assert page.evaluate(INKED, ".prop-paths-overlay") == 0                               # off by default: raw paths only
    assert page.locator("#prop-opt-tails").is_disabled()
    base_before = page.evaluate(INKED, ".prop-paths-base")
    page.check("#prop-opt-percentiles")
    on = page.evaluate(INKED, ".prop-paths-overlay")
    assert on > 0 and page.locator("#prop-opt-tails").is_enabled()
    legend = page.locator("#prop-curves-legend").inner_text()
    assert "Median" in legend and "25th – 75th percentile" in legend and "10th – 90th" not in legend
    page.check("#prop-opt-tails")
    assert page.evaluate(INKED, ".prop-paths-overlay") > on and "10th – 90th percentile" in page.locator("#prop-curves-legend").inner_text()
    assert page.evaluate(INKED, ".prop-paths-base") == base_before                         # overlays never repaint the paths
    page.uncheck("#prop-opt-percentiles")
    assert page.evaluate(INKED, ".prop-paths-overlay") == 0 and page.locator("#prop-opt-tails").is_disabled()
    assert not page.console_errors


def test_colour_by_outcome_can_be_turned_off_without_changing_the_totals(lab, page):
    n = run_prop(page, lab)
    assert page.locator(".prop-hist-seg[data-outcome='ALL']").count() == 0
    page.uncheck("#prop-opt-outcome")
    assert page.locator(".prop-hist-seg[data-outcome='PASSED']").count() == 0 and page.locator(".prop-hist-seg[data-outcome='ALL']").count() >= 1
    assert page.evaluate(HIST_TOTAL) == n
    assert "All simulated paths" in page.locator("#prop-curves-legend").inner_text()
    page.check("#prop-opt-outcome")
    assert page.locator(".prop-hist-seg[data-outcome='ALL']").count() == 0


# ---------------------------------------------------------------------------
# 6-7. DLL lockout metric and path inspection
# ---------------------------------------------------------------------------


def test_dll_lockout_diagnostics_are_visible_and_dll_is_not_a_failure_reason(lab, page):
    run_prop(page, lab, "&dll=100")
    diag = page.locator("#prop-dll-diag").inner_text()
    assert "DAILY LOSS LIMIT · $100" in diag.upper() and "Paths with ≥ 1 lockout" in diag
    for label in ("Total lockout events", "Lockouts per path (mean / median / max)", "Opportunities skipped by a lockout"):
        assert label in diag
    assert "the account stays active" in diag
    reasons = page.locator("#prop-risk-diag").inner_text()
    assert "Failed — MLL" in reasons and "Failed — DLL" not in reasons
    assert not page.console_errors


def test_dll_diagnostics_say_off_when_there_is_no_limit(lab, page):
    run_prop(page, lab)
    assert "Off for this account" in page.locator("#prop-dll-diag").inner_text()
    assert page.locator("#prop-body td.prop-warn").count() == 0                            # no DLL Locks cells are highlighted


def test_path_inspector_shows_dll_lockouts_and_skipped_opportunities(lab, page):
    run_prop(page, lab, "&dll=100")
    page.click("#prop-table th[data-sort='dll_lockouts']")                                 # most lockouts first
    first = page.locator("#prop-body tr").first
    assert int(first.locator("td:nth-child(9)").inner_text()) > 0                          # the DLL Locks column
    start = first.locator("button.prop-inspect").get_attribute("data-start")
    first.locator("button.prop-inspect").click()
    page.wait_for_selector("#prop-detail-panel:not([hidden]) #prop-detail-body tr", timeout=60000)
    summary = page.locator("#prop-detail-summary").inner_text()
    assert start in summary and "DLL lockouts" in summary and "DLL lockout sessions" in summary
    assert "Terminal balance" in summary and "Max drawdown" in summary and "Trades taken" in summary
    assert "Pass date" in summary or "Failure date" in summary or "Window end" in summary
    states = page.locator("#prop-detail-body tr td:last-child").all_inner_texts()
    assert any("DLL locked" in s for s in states)                                          # a settled trade that locked the session
    assert not any("FAILED" in s and "DLL" in s for s in states)                              # DLL is never a failure state
    assert "ACTIVE · DLL locked" in " ".join(states)
    page.click("#prop-detail-close")


# ---------------------------------------------------------------------------
# path interaction: hover, click-through to the existing inspector, highlight chips
# ---------------------------------------------------------------------------


def find_path_on_canvas(page, x_fraction: float = 0.18):
    """Move down a vertical line across the plot until the nearest-path layer reports a path; return (x, y) in page px."""
    page.locator(".prop-paths-overlay").scroll_into_view_if_needed()
    page.evaluate("() => document.querySelector('.prop-paths-overlay').scrollIntoView({ block: 'center' })")   # clear of the sticky header
    box = page.locator(".prop-paths-overlay").bounding_box()
    x = box["x"] + box["width"] * x_fraction
    for step in range(10, 90, 2):
        y = box["y"] + box["height"] * step / 100
        page.mouse.move(x, y)
        page.wait_for_timeout(40)
        if page.locator(".prop-chart-tip").is_visible():
            return x, y
    raise AssertionError("no path found under the pointer")


def test_hovering_a_path_shows_its_facts_and_clicking_opens_the_existing_inspector(lab, page):
    run_prop(page, lab, "&dll=100")
    x, y = find_path_on_canvas(page)
    tip = page.locator(".prop-chart-tip").inner_text()
    assert "terminal" in tip and ("Passed" in tip or "Failed" in tip or "Expired" in tip) and "start 20" in tip
    assert "Max drawdown" in tip and "trade" in tip
    assert page.evaluate(INKED, ".prop-paths-overlay") > 0                                  # the hovered path is emphasised
    page.mouse.click(x, y)
    page.wait_for_selector("#prop-detail-panel:not([hidden]) #prop-detail-body tr", timeout=60000)
    selected = page.locator("#prop-selected")
    assert selected.is_visible() and "Terminal balance" in selected.inner_text() and "DLL lockouts" in selected.inner_text()
    start = page.locator("#prop-selected .prop-selected-fact strong").first.inner_text()
    assert start in page.locator("#prop-detail-title").inner_text()                          # same path in the existing inspector
    page.locator("#prop-selected button", has_text="Clear").click()
    assert page.locator("#prop-selected").is_hidden()
    page.mouse.move(5, 5)
    assert page.locator(".prop-chart-tip").is_hidden()


def test_highlight_chips_are_optional_emphasis_and_do_not_dominate_the_chart(lab, page):
    run_prop(page, lab)
    chips = page.locator("#prop-focus .prop-chip")
    assert chips.count() >= 2
    labels = chips.all_inner_texts()
    assert any(label.startswith("Fastest pass") for label in labels) or any(label.startswith("Median") for label in labels)
    assert page.locator("#prop-selected").is_hidden() and page.evaluate(INKED, ".prop-paths-overlay") == 0   # nothing highlighted by default
    chips.first.click()
    assert page.locator("#prop-selected").is_visible()
    assert chips.first.get_attribute("aria-pressed") == "true" and page.evaluate(INKED, ".prop-paths-overlay") > 0
    assert page.locator("#prop-detail-panel").is_hidden()                                    # highlighting alone does not open the inspector
    page.locator("#prop-selected button", has_text="Inspect trades").click()
    page.wait_for_selector("#prop-detail-panel:not([hidden]) #prop-detail-body tr", timeout=60000)


# ---------------------------------------------------------------------------
# 8-9. Strategy mode untouched; stale behaviour unchanged
# ---------------------------------------------------------------------------


def test_strategy_mode_is_unaffected(lab, page):
    open_sim(page, lab, QUICK)
    run_sim(page)
    page.wait_for_selector("#paths-content:not([hidden])")
    assert page.locator("#sim-prop-results").is_hidden() and page.locator("#prop-results").is_hidden()
    assert page.locator("#prop-curves").get_attribute("data-paths-drawn") is None             # the prop chart never ran
    assert page.locator("#paths-summary-container").inner_text() and page.locator("#paths-body tr").count() > 0
    assert not page.console_errors


def test_changing_a_control_after_a_prop_run_still_marks_results_stale(lab, page):
    n = run_prop(page, lab)
    assert page.locator("#sim-stale").is_hidden()
    page.check("#sim-dll-enabled")
    assert page.locator("#sim-stale").is_visible() and "sim-results-stale" in page.locator("#sim-results").get_attribute("class")
    assert page.locator("#prop-curves canvas").count() == 2 and page.evaluate(HIST_TOTAL) == n   # old results stay visible, marked stale
    run_sim(page)
    page.wait_for_function("() => !document.getElementById('sim-stale') || document.getElementById('sim-stale').hidden")
    assert "DAILY LOSS LIMIT" in page.locator("#prop-dll-diag").inner_text().upper()
    assert page.evaluate(HIST_TOTAL) == n and not page.console_errors


# ---------------------------------------------------------------------------
# 10-13. layout at three viewports; shared scale; no document-level overflow
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("width", "height"), ((1920, 1080), (1366, 768), (1024, 768)))
def test_chart_and_histogram_fit_every_viewport_and_share_the_balance_scale(lab, page, width, height):
    page.set_viewport_size({"width": width, "height": height})
    n = run_prop(page, lab, "&dll=100")
    assert overflow(page) <= 1                                                              # no document-level horizontal scroll
    geometry = page.evaluate("""() => {
        const r = (s) => document.querySelector(s).getBoundingClientRect();
        const plot = r('.prop-paths-plot'), hist = r('.prop-hist'), layout = r('#prop-curves');
        return { plot: [plot.left, plot.top, plot.width, plot.height], hist: [hist.left, hist.top, hist.width, hist.height],
                 layout: [layout.left, layout.right], vw: document.documentElement.clientWidth,
                 canvas: [document.querySelector('.prop-paths-base').width, document.querySelector('.prop-paths-base').height],
                 histH: document.querySelector('.prop-hist-svg').getBoundingClientRect().height };
    }""")
    assert abs(geometry["plot"][1] - geometry["hist"][1]) < 1 and abs(geometry["plot"][3] - geometry["hist"][3]) < 1   # same y extent
    assert abs(geometry["histH"] - geometry["plot"][3]) < 1                                  # the svg is as tall as the plot
    assert geometry["hist"][0] >= geometry["plot"][0] + geometry["plot"][2] - 1             # the histogram sits to the right
    assert geometry["layout"][0] >= -1 and geometry["layout"][1] <= geometry["vw"] + 1
    assert geometry["hist"][2] >= 90 and geometry["plot"][2] >= 400                         # both stay legible
    assert geometry["plot"][3] >= 300                                                       # the axis band is inside the height
    # Histogram gridlines are the path chart's gridlines: the first one sits at the same y inside both panels.
    grid_y = page.evaluate("() => Number(document.querySelector('.prop-hist-grid').getAttribute('y1'))")
    assert 0 < grid_y < geometry["plot"][3]
    assert page.evaluate(HIST_TOTAL) == n and page.locator("#prop-curves").get_attribute("data-paths-drawn") == str(n)
    assert float(page.locator("#prop-curves").get_attribute("data-render-ms")) < 2_000     # no multi-second chart render
    assert not page.console_errors


def test_the_chart_redraws_when_the_window_is_resized(lab, page):
    page.set_viewport_size({"width": 1366, "height": 768})
    n = run_prop(page, lab)
    wide = page.evaluate("() => document.querySelector('.prop-paths-base').width")
    page.set_viewport_size({"width": 1024, "height": 768})
    page.wait_for_function("(w) => document.querySelector('.prop-paths-base').width < w", arg=wide, timeout=10000)
    assert overflow(page) <= 1 and page.evaluate(HIST_TOTAL) == n
    assert page.evaluate(INKED, ".prop-paths-base") > 2_000
    assert not page.console_errors
