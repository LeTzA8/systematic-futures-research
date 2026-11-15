"""Playwright coverage for the Candidate Pool (several Research runs) in the Automation planner, run page and result page.

Synthetic in-memory world only (the Research runs are seeded next to ``RV2-TESTRUN``); the app is in TESTING mode so
``POST /api/automation/run`` runs inside its request.  Nothing touches ``data/research.duckdb``.
"""

from __future__ import annotations

import re
import threading

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402
from tests.automation.conftest import FIXED_300, seed_research_run  # noqa: E402
from tests.automation.test_ui import set_checks, toggle_strategy  # noqa: E402
from tests.dashboard.test_stage6_workspaces_ui import idle_job_managers, page  # noqa: E402,F401  (fixtures reused as-is)


@pytest.fixture
def served(pools, monkeypatch):
    monkeypatch.setattr(dashboard_app, "_db_con", pools["con"])
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {**pools, "url": f"http://127.0.0.1:{server.server_port}"}
    finally:
        server.shutdown()
        thread.join(timeout=5)


def open_pool(page, served, query="source=research_runs"):
    page.goto(f"{served['url']}/automation/new?{query}", wait_until="domcontentloaded")
    page.wait_for_function("() => document.querySelectorAll('#auto-strategies .auto-strategy').length === 6", timeout=60000)
    page.wait_for_selector("#auto-runs-body tr")


def text(page, selector):
    return page.locator(selector).inner_text().replace(",", "").strip()


def wait_text(page, selector, expected):
    page.wait_for_function(
        "([sel, want]) => document.querySelector(sel)?.textContent.replace(/,/g, '').trim() === want", arg=[selector, expected], timeout=60000)


def pick_runs(page, *runs):
    for run in runs:
        page.check(f"input[data-run-check='{run}']")


def bounded(page, min_days=("0",)):
    set_checks(page, "auto-target-rs", ["2"])
    toggle_strategy(page, "fixed_target", True)
    set_checks(page, "auto-min-days", list(min_days))


# --- the planner ------------------------------------------------------------------------------------------------------------------------


def test_research_runs_are_listed_with_what_identifies_them(served, page):
    open_pool(page, served)
    assert page.locator("#auto-source-mode button[data-source=research_runs]").get_attribute("aria-pressed") == "true"
    assert page.locator("#auto-runs-body tr").count() == 3
    row = page.locator(f"#auto-runs-body tr[data-run='{served['c']}']").inner_text()
    assert served["c"] in row and "2017-12-31" in row and "2018-01-01" in row and "$50,000 balance" in row and "3R" in row
    assert "min days 3" in row and "Not recorded" not in page.locator(f"#auto-runs-body tr[data-run='{served['b']}']").inner_text().split("\n")[0]
    assert "Not recorded" in page.locator(f"#auto-runs-body tr[data-run='{served['a']}']").inner_text()          # a run that recorded no rulebook
    assert page.locator("#auto-pool-summary").is_hidden()                                                       # nothing chosen yet
    assert not page.console_errors


def test_the_pool_summary_shows_every_count_and_the_total_before_anything_runs(served, page):
    open_pool(page, served)
    bounded(page, ("0", "3"))
    pick_runs(page, served["a"], served["b"], served["c"])
    wait_text(page, "#pool-unique", "4")
    assert [text(page, f"#pool-{k}") for k in ("runs", "raw", "duplicates", "unique")] == ["3", "6", "2", "4"]
    wait_text(page, "#pool-per-candidate", "2")
    assert text(page, "#pool-total") == "4 × 2 = 8"
    assert "Union of Pareto candidates" in text(page, "#auto-pool-title")
    per_run = {r.get_attribute("data-run"): r.inner_text() for r in page.locator("#pool-per-run tbody tr").all()}
    assert set(per_run) == {served["a"], served["b"], served["c"]} and all("Pareto: 2" in v for v in per_run.values())
    assert "not a new global Pareto frontier" in page.locator("#pool-note").inner_text()
    assert page.locator("#auto-pool-selection input[value=pareto]").is_checked()                                  # Pareto is the default
    wait_text(page, "#size-total-configs", "8")
    assert "Research candidates selected: 4" in page.locator("#auto-candidate-count").inner_text()
    assert page.locator("#auto-run-btn").is_enabled()
    assert not page.console_errors


def test_all_retained_changes_the_pool_and_the_scale_is_obvious(served, page):
    open_pool(page, served)
    bounded(page)
    pick_runs(page, served["a"], served["b"], served["c"])
    wait_text(page, "#pool-unique", "4")
    page.check("#auto-pool-selection input[value=all_retained]")
    wait_text(page, "#pool-raw", "10")
    assert text(page, "#pool-unique") == "6" and text(page, "#pool-duplicates") == "4"
    wait_text(page, "#pool-total", "6 × 1 = 6")


def test_different_source_contexts_are_warned_about_but_never_block_the_pool(served, page):
    open_pool(page, served)
    bounded(page)
    pick_runs(page, served["b"], served["c"])
    page.wait_for_selector("#pool-context:not([hidden])", timeout=60000)
    warning = page.locator("#pool-context").inner_text()
    assert "Source Research runs used different account contexts." in warning
    assert "Minimum trading days" in warning and served["b"] in warning and served["c"] in warning
    assert "Target R used by Research" in warning and "Automation uses its OWN frozen deployment" in warning
    wait_text(page, "#size-total-configs", "4")                                                   # the differing contexts did not block sizing
    assert page.locator("#auto-run-btn").is_enabled()
    page.uncheck(f"input[data-run-check='{served['c']}']")
    page.wait_for_selector("#pool-context", state="hidden", timeout=60000)                                     # one run: nothing to compare


def test_manual_selection_is_grouped_by_run_filtered_on_the_server_and_collapses_a_shared_candidate_once(served, page):
    open_pool(page, served)
    bounded(page)
    pick_runs(page, served["a"], served["c"])
    page.check("#auto-pool-selection input[value=selected]")
    page.wait_for_selector(f"details[data-pick-run='{served['a']}'] tbody tr", timeout=60000)
    assert page.locator(f"details[data-pick-run='{served['a']}'] tbody tr").count() == 4
    assert page.locator(f"details[data-pick-run='{served['c']}'] tbody tr").count() == 3
    assert text(page, "#auto-candidate-count") == "Research candidates selected: 0"
    page.check(f"input[data-pool-pick][data-run='{served['a']}'][data-result='RR-NQ-ORIG-F300']")
    page.check(f"input[data-pool-pick][data-run='{served['c']}'][data-result='RC-NQ-ORIG-F300']")
    wait_text(page, "#pool-raw", "2")
    assert text(page, "#pool-unique") == "1" and text(page, "#pool-duplicates") == "1"            # one candidate, both sources kept
    wait_text(page, "#auto-candidate-count", "Research candidates selected: 1")
    assert "+1 more source" in page.locator("#auto-candidates-body").inner_text()
    page.fill("#auto-pool-pick-filter", "nq")                                                    # the filter runs on the server
    page.wait_for_function(f"() => document.querySelectorAll(\"details[data-pick-run='{served['a']}'] tbody tr\").length === 2", timeout=30000)
    page.select_option("#auto-pool-pick-direction", "reverse")
    page.wait_for_function(f"() => document.querySelectorAll(\"details[data-pick-run='{served['a']}'] tbody tr\").length === 0", timeout=30000)
    assert any("/candidates?" in u and "q=nq" in u for m, u in page.requests)
    page.click("#auto-pool-pick-clear")
    wait_text(page, "#auto-pool-picked", "0 selected")


def test_runs_with_different_periods_require_explicit_automation_periods(served, page):
    con = served["con"]
    seed_research_run(con, "RV2-POOL-OTHER", [{"result_id": "RO-1", "setup_id": served["es"], "label": "ES setups", "direction": "original",
                                              "risk": FIXED_300, "pareto": True, "d_pass": 40.0}],
                      period={"discovery": {"start": None, "end": "2016-12-31"}, "confirmation": {"start": "2017-01-01", "end": None}})
    try:
        open_pool(page, served)
        bounded(page)
        pick_runs(page, served["a"], "RV2-POOL-OTHER")
        page.wait_for_selector("#auto-period-note:not([hidden])", timeout=60000)             # shown once BOTH runs are resolved
        assert page.locator("#auto-period-policy input[value=common]").is_disabled()
        assert page.locator("#auto-period-policy input[value=explicit]").is_checked()
        assert "different periods" in page.locator("#auto-period-note").inner_text()
        assert page.locator("#auto-discovery-end").input_value() == ""                                  # nothing was picked for the user
        wait_text(page, "#pool-unique", "2")                                                           # the pool itself is still shown
        assert text(page, "#pool-raw") == "3" and text(page, "#pool-duplicates") == "1"
        page.wait_for_function("() => document.getElementById('auto-size-error').textContent.includes('Explicit Automation periods')", timeout=60000)
        assert page.locator("#auto-run-btn").is_disabled()
        page.fill("#auto-discovery-end", "2017-12-31")
        page.dispatch_event("#auto-discovery-end", "change")
        wait_text(page, "#size-total-configs", "2")
        assert page.locator("#auto-run-btn").is_enabled()
    finally:
        con.execute("DELETE FROM research_v2_results WHERE run_id = 'RV2-POOL-OTHER'")
        con.execute("DELETE FROM research_v2_runs WHERE run_id = 'RV2-POOL-OTHER'")


def test_runs_that_share_a_period_default_to_it_and_it_cannot_be_overridden_silently(served, page):
    open_pool(page, served)
    bounded(page)
    pick_runs(page, served["a"], served["b"])
    page.wait_for_selector("#auto-period-policy:not([hidden])", timeout=60000)
    page.wait_for_function("() => document.getElementById('auto-discovery-end').disabled === true", timeout=30000)       # the common period is the default
    assert page.locator("#auto-period-policy input[value=common]").is_checked()
    assert page.locator("#auto-discovery-end").input_value() == "2017-12-31"
    assert "Discovery to 2017-12-31" in page.locator("#auto-period-common").inner_text()
    wait_text(page, "#size-total-configs", "3")                  # A's two + B's two, one shared: three unique candidates


def test_the_url_can_preselect_runs_and_the_selection(served, page):
    open_pool(page, served, f"source=research_runs&research_runs={served['a']},{served['c']}&selection=all_retained")
    wait_text(page, "#pool-runs", "2")
    assert page.locator("#auto-pool-selection input[value=all_retained]").is_checked()
    assert page.locator(f"input[data-run-check='{served['b']}']").is_checked() is False


# --- run page / result page -------------------------------------------------------------------------------------------------------------


def run_pool_automation(page, served):
    open_pool(page, served)
    bounded(page)
    set_checks(page, "auto-dll-usd", ["off"])
    pick_runs(page, served["a"], served["b"], served["c"])
    wait_text(page, "#size-total-configs", "4")
    page.click("#auto-run-btn")
    page.wait_for_url(re.compile(r"/automation/runs/AUT-[0-9a-f]+$"), timeout=300000)
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 4", timeout=60000)


def test_the_run_page_shows_the_frozen_pool_its_sources_filters_and_groupings(served, page):
    run_pool_automation(page, served)
    assert "4 Research candidates" in page.locator("#auto-run-sub").inner_text()
    card = page.locator("#auto-pool-card")
    assert card.is_visible() and "Union of Pareto candidates" in card.inner_text()
    counts = card.locator("#auto-pool-card-counts").inner_text().replace("\n", " ")
    assert "Raw candidate references 6" in counts and "Semantic duplicates 2" in counts and "Unique candidates 4" in counts
    assert "Candidates found in several runs 2" in counts and "Common period" in counts
    assert page.locator("#auto-pool-card-runs tbody tr").count() == 3
    assert "different contexts" in page.locator("#auto-pool-card-context").inner_text()
    assert "not a new global Pareto frontier" in page.locator("#auto-pool-card-note").inner_text()
    assert "Candidate Pool" in page.locator("#auto-frozen-space").inner_text() and "Union of Pareto candidates" in page.locator("#auto-frozen-space").inner_text()
    assert page.locator("#auto-run-backlinks details.auto-sources summary").inner_text() == "Research Sources (3 runs)"

    # The paged frozen candidates, filterable by source run, each with every source.
    assert page.locator("#auto-frozen-candidates tbody tr").count() == 4
    assert page.locator("#auto-frozen-candidates details.auto-sources").count() == 2
    page.select_option("#auto-cand-source-run", served["c"])
    page.wait_for_function("() => document.querySelectorAll('#auto-frozen-candidates tbody tr').length === 2", timeout=30000)

    # A result matches a filter for ANY of its source runs; the shared candidate is returned once.
    page.select_option("#filter-source_run", served["a"])
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 2", timeout=30000)
    page.select_option("#filter-source_run", served["b"])
    page.wait_for_function("() => document.getElementById('auto-results-body').textContent.includes('Fixed $500 per trade')", timeout=30000)
    assert page.locator("#auto-results-body tr").count() == 2
    shared = page.locator("#auto-results-body tr details.auto-sources")
    assert shared.count() == 1 and shared.locator("li").count() == 2
    page.fill("#filter-source_result", "RC-NQ-ORIG-F300")
    page.dispatch_event("#filter-source_result", "change")
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 0", timeout=30000)
    page.click("#filter-reset-btn")
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 4", timeout=30000)
    assert page.locator("#filter-risk_policy_id option").count() >= 3

    # Group by candidate: one row per semantic candidate with its source count.
    page.click("#auto-view-toggle button[data-view=groups]")
    page.wait_for_function("() => document.querySelectorAll('#auto-groups-body tr').length === 4", timeout=30000)
    assert page.locator("#auto-groups-body", has_text="Sources: 2 Research results").count() == 1
    assert page.locator("#auto-groups-body tr", has_text="Sources: 2 Research results").count() == 2

    # Group by source run: a view over provenance, never duplicating the results.
    page.click("#auto-view-toggle button[data-view=source_runs]")
    page.wait_for_function("() => document.querySelectorAll('#auto-source-runs-body tr').length === 3", timeout=30000)
    assert "view over provenance" in page.locator("#auto-results-sub").inner_text()
    page.click(f"#auto-source-runs-body tr[data-source-run='{served['b']}'] button[data-show-source-run]")
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 2", timeout=30000)
    assert page.locator("#filter-source_run").input_value() == served["b"]
    assert "Best" not in page.content() and "Optimal" not in page.content() and "Combined Pareto" not in page.content()
    assert not page.console_errors


def test_a_result_of_a_pooled_candidate_links_every_research_source(served, page):
    run_pool_automation(page, served)
    page.select_option("#filter-source_run", served["a"])
    page.wait_for_function("() => document.querySelectorAll('#auto-results-body tr').length === 2", timeout=30000)
    shared = page.locator("#auto-results-body tr").filter(has=page.locator("details.auto-sources")).filter(has_text="Original").first
    shared.locator("a", has_text="Inspect").click()
    page.wait_for_url(re.compile(r"/results/AR-"), timeout=60000)
    page.wait_for_selector("#auto-res-sources")
    sources = page.locator("#auto-res-sources")
    assert sources.locator("summary").inner_text() == "Research Sources (2)"
    links = [a.get_attribute("href") for a in sources.locator("a").all()]
    assert f"/research/v2/runs/{served['a']}" in links and f"/research/v2/runs/{served['b']}" in links
    assert f"/research/v2/runs/{served['a']}/results/RR-ES-ORIG-F300" in links and f"/research/v2/runs/{served['b']}/results/RB-ES-ORIG-F300" in links
    assert "Discovery Pareto" in sources.text_content() and "taken as Pareto candidates" in sources.text_content()
    assert page.locator("#auto-res-backlink-sources").count() == 1                      # the two single buttons are replaced by the collapsed list
    assert page.locator("#auto-back-research-run").is_hidden() and page.locator("#auto-back-candidate").is_hidden()
    assert page.locator("#auto-back-run").is_visible()
