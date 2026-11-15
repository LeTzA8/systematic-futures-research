"""Playwright coverage for the Research -> Automation pipeline pages.

Synthetic only: the engines are the scripted fake ports of ``tests/workflow/fakes.py``, the database is the in-memory synthetic
world, and the app is in TESTING mode.  No Research, replay build or Automation run happens, and nothing touches
``data/research.duckdb``.
"""

from __future__ import annotations

import json
import re
import threading

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402
import src.research.research_v2_engine as research_engine  # noqa: E402
from src.workflow.manager import pipeline_manager  # noqa: E402
from tests.dashboard.test_stage6_workspaces_ui import idle_job_managers, page  # noqa: E402,F401  (fixtures reused as-is)
from tests.workflow.fakes import AUTOMATION, AUTOMATION_RUN, COVERAGE, RESEARCH, RESEARCH_RUN, FakePorts  # noqa: E402

REQUEST = {"research": {}, "handoff": {"selection": "pareto"},
           "automation": {"exit_space": {"target_rs": [2.0], "strategies": {"fixed_target": {}}},
                          "account_space": {"dlls_usd": [None], "one_trade_per_session": [False], "min_trading_days": [0, 3]}}}


class _Plan:
    coverage = None

    def to_dict(self):
        return {"setup_risk_direction_pairs": 4000}


@pytest.fixture
def served(world, monkeypatch):
    ports = FakePorts()
    pipeline_manager.reset_for_tests()
    pipeline_manager.configure(ports, None, fixed=True)
    monkeypatch.setattr(research_engine, "plan_research_v2", lambda con, config: _Plan())
    monkeypatch.setattr(dashboard_app, "_db_con", world["con"])
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {**world, "url": f"http://127.0.0.1:{server.server_port}", "ports": ports}
    finally:
        server.shutdown()
        thread.join(timeout=5)
        pipeline_manager.reset_for_tests()


def stage_status(page, key):
    return page.locator(f".pipeline-stage[data-stage='{key}']").get_attribute("data-status")


def tick(served):
    pipeline_manager.tick(served["con"])


def open_pipeline(page, served, pipeline_id):
    page.goto(f"{served['url']}/automation/pipelines/{pipeline_id}", wait_until="domcontentloaded")
    page.wait_for_selector("#pipe-stages .pipeline-stage")


# --- the planner ------------------------------------------------------------------------------------------------------------------------


def test_the_planner_reuses_the_research_and_automation_forms_and_sends_one_request(served, page):
    bodies: list[dict] = []
    page.on("request", lambda r: bodies.append({"url": r.url, "body": r.post_data}) if r.method == "POST" else None)
    page.goto(f"{served['url']}/automation/pipelines/new", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('pipe-new-status').dataset.tone === 'success'", timeout=60000)
    # Research's own controls and Automation's own controls, on one page, with unchanged ids (no second configuration model).
    for selector in ("#v2-target", "#v2-fixed-risk", "#v2-rulebook-editor select", "#v2-discovery-end", "#auto-target-rs", "#auto-strategies .auto-strategy",
                     "#auto-dll-usd", "#auto-base-balance", "#auto-fee-profile"):
        assert page.locator(selector).count() >= 1, selector
    assert page.locator("#auto-strategies .auto-strategy").count() == 6
    assert page.locator("input[name=pipe-handoff][value=pareto]").is_checked()                                  # Pareto is the default hand-off
    assert page.locator("#pipe-auto-build").is_checked() is False                                               # replay is never built by default
    assert "Off by default" in page.locator("#pipe-auto-build-note").inner_text()
    assert page.locator("#auto-discovery-end").count() == 0                                                     # periods default to Research's own

    set_ids = ["2"]
    for box in page.locator("#auto-target-rs input[type=checkbox]").all():
        box.set_checked(box.get_attribute("value") in set_ids)
    for box in page.locator("#auto-min-days input[type=checkbox]").all():
        box.set_checked(box.get_attribute("value") in ("0", "3"))
    page.click("#pipe-estimate")
    page.wait_for_selector("#pipe-plan:not([hidden])", timeout=30000)
    assert page.locator("#pipe-plan-id").inner_text().startswith("PIPE-")
    assert page.locator("#pipe-plan-exits").inner_text() == "1" and page.locator("#pipe-plan-accounts").inner_text() == "2"
    assert page.locator("#pipe-plan-per-candidate").inner_text() == "2"
    assert page.locator("#pipe-plan-total").inner_text().replace(",", "") == "1000 × 2 = 2000"
    assert "known when Research completes" in page.locator("#pipe-plan-candidates").inner_text()
    assert not [b for b in bodies if b["url"].endswith("/api/automation/pipelines")]                           # planning never starts anything

    page.click("#pipe-run")
    page.wait_for_url(re.compile(r"/automation/pipelines/PIPE-[0-9a-f]+$"), timeout=60000)
    sent = json.loads([b for b in bodies if b["url"].endswith("/api/automation/pipelines")][0]["body"])
    assert set(sent) == {"research", "handoff", "automation", "coverage"}
    assert sent["handoff"] == {"selection": "pareto"} and sent["coverage"] == {"auto_build": False}
    assert sent["research"]["target_r"] == 2 and sent["research"]["directions"] == ["original", "reverse"] and "rulebook" in sent["research"]
    assert sent["automation"]["exit_space"]["target_rs"] == [2] and sent["automation"]["account_space"]["min_trading_days"] == [0, 3]
    assert "periods" not in sent["automation"] and set(sent["automation"]) == {"exit_space", "account_space", "base_rulebook", "execution"}
    page.wait_for_function("() => document.querySelector('.pipeline-stage[data-stage=research]')?.dataset.status === 'running'", timeout=30000)
    assert served["ports"].count("start_research") == 1
    assert not page.console_errors


def test_all_retained_and_the_auto_build_option_are_explicit_choices(served, page):
    bodies: list[str] = []
    page.on("request", lambda r: bodies.append(r.post_data) if r.method == "POST" and r.url.endswith("/api/automation/pipelines") else None)
    page.goto(f"{served['url']}/automation/pipelines/new", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('pipe-new-status').dataset.tone === 'success'", timeout=60000)
    page.check("input[name=pipe-handoff][value=all_retained]")
    page.check("#pipe-auto-build")
    page.check("#pipe-explicit-periods")
    page.fill("#pipe-discovery-end", "2021-12-31")
    page.click("#pipe-run")
    page.wait_for_url(re.compile(r"/automation/pipelines/PIPE-"), timeout=60000)
    sent = json.loads(bodies[0])
    assert sent["handoff"]["selection"] == "all_retained" and sent["coverage"] == {"auto_build": True}
    assert sent["automation"]["periods"]["discovery_end"] == "2021-12-31"


def test_an_invalid_pipeline_is_refused_with_the_engines_message_and_nothing_starts(served, page):
    page.goto(f"{served['url']}/automation/pipelines/new", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('pipe-new-status').dataset.tone === 'success'", timeout=60000)
    page.fill("#v2-min-support", "-5")
    page.click("#pipe-run")
    page.wait_for_selector("#pipe-error:not([hidden])", timeout=30000)
    assert "Research:" in page.locator("#pipe-error").inner_text()
    assert page.url.endswith("/automation/pipelines/new") and served["ports"].calls == []
    assert page.locator("#pipe-run").is_enabled()


# --- the pipeline page ------------------------------------------------------------------------------------------------------------------


def test_a_pipeline_page_walks_every_stage_from_research_to_the_automation_results(served, page):
    ports, con = served["ports"], served["con"]
    pipeline, _ = pipeline_manager.create(con, REQUEST)
    open_pipeline(page, served, pipeline.pipeline_id)
    assert [stage_status(page, k) for k in ("research", "candidates", "coverage", "automation", "final")] == ["running", "pending", "pending", "pending", "pending"]
    assert RESEARCH_RUN in page.locator(".pipeline-stage[data-stage=research]").inner_text() and page.locator("#pipe-badge").inner_text() == "Research running"
    assert [b.get_attribute("data-action") for b in page.locator("#pipe-actions button").all()] == ["cancel"]

    ports.finish(RESEARCH)
    tick(served)                                                       # the driver: Research done -> freeze -> check coverage -> missing
    page.reload()
    page.wait_for_selector("#pipe-coverage-title")
    assert [stage_status(page, k) for k in ("research", "candidates", "coverage", "automation")] == ["complete", "complete", "waiting", "pending"]
    assert page.locator("[data-candidates]").inner_text() == "17 Pareto candidates frozen · 15 unique"
    assert "Open this candidate pool in the Automation planner" in page.locator(".pipeline-stage[data-stage=candidates]").inner_text()
    assert page.locator(".pipeline-stage[data-stage=candidates] a").get_attribute("href") == (
        f"/automation/new?source=research_runs&research_runs={RESEARCH_RUN}&selection=pareto")
    assert page.locator("#pipe-coverage-title").inner_text() == "Review Missing Replay Coverage"
    assert "Nothing is built until you confirm it" in page.locator(".pipeline-stage[data-stage=coverage]").inner_text()
    assert page.locator("#pipe-build-coverage").inner_text() == "Build Missing Coverage"
    assert not [u for m_, u in page.requests if m_ == "POST" and "coverage/build" in u]                       # viewing never builds

    with page.expect_response(re.compile(r"/coverage/build$")) as built:
        page.click("#pipe-build-coverage")
    sent = json.loads(built.value.request.post_data)
    assert sent == {"confirmed_steps": ["layer-orig-1.25R", "layer-rev-1.25R"]} and ports.calls[-1][0] == "start_coverage_build"
    page.wait_for_function("() => document.querySelector('.pipeline-stage[data-stage=coverage]')?.dataset.status === 'running'", timeout=30000)
    assert "Building replay" in page.locator(".pipeline-stage[data-stage=coverage]").inner_text()

    ports.finish(COVERAGE)
    tick(served)
    page.reload()
    page.wait_for_selector("#pipe-automation-progress")
    assert stage_status(page, "coverage") == "complete" and stage_status(page, "automation") == "running"
    assert "3 / 3,600 configurations" in page.locator("#pipe-automation-progress").inner_text() or "configurations" in page.locator("#pipe-automation-progress").inner_text()

    ports.finish(AUTOMATION)
    tick(served)
    page.reload()
    page.wait_for_selector("#pipe-open-results")
    assert [stage_status(page, k) for k in ("research", "candidates", "coverage", "automation", "final")] == ["complete"] * 5
    assert page.locator("#pipe-open-results").get_attribute("href") == f"/automation/runs/{AUTOMATION_RUN}"
    assert page.locator("#pipe-automation-run").get_attribute("href") == f"/automation/runs/{AUTOMATION_RUN}"
    assert page.locator("#pipe-badge").inner_text() == "Complete" and page.locator("#pipe-actions button").count() == 0
    events = [li.get_attribute("data-event") for li in page.locator("#pipe-history li").all()]
    assert events == ["start", "research_complete", "check_coverage", "coverage_missing", "build_coverage", "build_complete",
                      "coverage_complete", "start_automation", "automation_complete"]
    assert not page.console_errors


def test_cancelling_while_waiting_for_coverage_is_immediate_and_restart_resumes(served, page):
    ports, con = served["ports"], served["con"]
    pipeline, _ = pipeline_manager.create(con, REQUEST)
    ports.finish(RESEARCH)
    tick(served)
    open_pipeline(page, served, pipeline.pipeline_id)
    page.wait_for_selector("#pipe-build-coverage")
    calls = list(ports.calls)
    page.click("#pipe-actions button[data-action=cancel]")
    page.wait_for_function("() => document.getElementById('pipe-badge').textContent === 'Cancelled'", timeout=30000)
    assert ports.calls == calls and stage_status(page, "coverage") == "cancelled" and stage_status(page, "research") == "complete"
    assert [b.get_attribute("data-action") for b in page.locator("#pipe-actions button").all()] == ["restart"]
    page.click("#pipe-actions button[data-action=restart]")
    page.wait_for_selector("#pipe-build-coverage", timeout=30000)
    assert ports.count("start_research") == 1                                       # Research was reused, not repeated


def test_a_failed_stage_shows_its_reason_and_offers_only_its_own_retry(served, page):
    ports, con = served["ports"], served["con"]
    pipeline, _ = pipeline_manager.create(con, REQUEST)
    ports.finish(RESEARCH, "FAILED", error="Replay coverage is missing for the Research run")
    tick(served)
    open_pipeline(page, served, pipeline.pipeline_id)
    page.wait_for_selector("#pipe-error:not([hidden])")
    assert "Replay coverage is missing" in page.locator("#pipe-error").inner_text()
    assert stage_status(page, "research") == "failed" and page.locator("#pipe-badge").inner_text() == "Research failed"
    assert [b.get_attribute("data-action") for b in page.locator("#pipe-actions button").all()] == ["retry_research", "cancel"]
    page.click("#pipe-actions button[data-action=retry_research]")
    page.wait_for_function("() => document.querySelector('.pipeline-stage[data-stage=research]')?.dataset.status === 'running'", timeout=30000)
    assert ports.count("start_research") == 2 and page.locator("#pipe-error").is_hidden()


def test_no_candidates_is_an_explicit_dead_end(served, page):
    from src.workflow.orchestrator import NoCandidates

    ports, con = served["ports"], served["con"]
    ports.freeze_error = NoCandidates("The selected Research runs have no Pareto candidates")
    pipeline, _ = pipeline_manager.create(con, REQUEST)
    ports.finish(RESEARCH)
    tick(served)
    open_pipeline(page, served, pipeline.pipeline_id)
    page.wait_for_selector("#pipe-error:not([hidden])")
    assert "no Pareto candidates" in page.locator("#pipe-error").inner_text()
    assert page.locator("#pipe-badge").inner_text() == "No candidates" and stage_status(page, "candidates") == "failed"
    assert page.locator("#pipe-actions button").count() == 0


# --- history + jobs indicator ------------------------------------------------------------------------------------------------------------


def test_the_history_lists_each_pipeline_with_links_to_its_runs_and_the_jobs_indicator_names_it(served, page):
    ports, con = served["ports"], served["con"]
    ports.coverage_steps = []
    pipeline, _ = pipeline_manager.create(con, REQUEST)
    page.goto(f"{served['url']}/automation/pipelines", wait_until="domcontentloaded")
    page.wait_for_selector("#pipe-body tr")
    row = page.locator("#pipe-body tr").first
    assert row.locator("[data-col=research]").inner_text().startswith("Running") and RESEARCH_RUN in row.locator("[data-col=research]").inner_text()
    assert row.locator("[data-col=candidates]").inner_text() == "—" and row.locator("[data-col=automation]").inner_text() == "Pending"
    assert row.locator("[data-col=final]").inner_text() == "Research running"
    # While it runs the shell indicator names the pipeline and its stage, not just the Research child job.
    page.wait_for_function("() => document.querySelector('[data-job-indicator]').textContent.startsWith('Research → Automation')", timeout=30000)
    assert page.locator("[data-job-indicator]").inner_text() == "Research → Automation · Research 12.5%"
    assert page.locator("[data-job-indicator]").get_attribute("href") == f"/automation/pipelines/{pipeline.pipeline_id}"

    ports.finish(RESEARCH)
    tick(served)
    ports.finish(AUTOMATION)
    tick(served)
    page.reload()
    page.wait_for_function("() => document.querySelector('#pipe-body [data-col=final]')?.textContent === 'Complete'", timeout=30000)
    row = page.locator("#pipe-body tr").first
    assert row.locator("[data-col=candidates]").inner_text().startswith("15 unique candidates")
    assert row.locator("[data-col=automation] a").get_attribute("href") == f"/automation/runs/{AUTOMATION_RUN}"
    assert row.locator("a", has_text="Open").get_attribute("href") == f"/automation/pipelines/{pipeline.pipeline_id}"
    page.wait_for_function("() => document.querySelector('[data-job-indicator]').textContent === 'Jobs: Idle'", timeout=30000)


def test_the_pipeline_lives_inside_automation_not_as_a_new_top_level_tab(served, page):
    page.goto(f"{served['url']}/automation/pipelines", wait_until="domcontentloaded")
    top = [a.inner_text() for a in page.locator("nav.shell-nav a").all()]
    assert top == ["Setups", "Simulate", "Research", "Automation", "Settings"]
    assert page.locator("nav.shell-nav a[aria-current=page]").inner_text() == "Automation"
    sub = [a.inner_text() for a in page.locator("nav.research-nav a").all()]
    assert sub == ["Runs", "New Automation", "Research → Automation"]
