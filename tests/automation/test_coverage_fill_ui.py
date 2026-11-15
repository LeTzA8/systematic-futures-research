"""Playwright coverage for Fill Missing Coverage in the Automation planner, against a synthetic in-memory world.

Hermetic: the dashboard runs over this module's own in-memory DuckDB (``writable_world``), so building replay writes only there.
The app is in TESTING mode, so the build route finishes inside its request; the progress view is exercised with a synthetic status
endpoint (``page.route``) instead.  Nothing touches ``data/research.duckdb``, real replay, real bars or a real Automation run.
"""

from __future__ import annotations

import json
import threading

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.automation.coverage_build as coverage_build  # noqa: E402
import src.dashboard.app as dashboard_app  # noqa: E402
from src.automation.coverage_build import coverage_build_manager  # noqa: E402
from src.automation.runner import automation_manager  # noqa: E402
from src.replay.store_guard import replay_store_guard  # noqa: E402
from tests.automation.conftest import RESEARCH_RUN_ID  # noqa: E402
from tests.automation.test_coverage_build import inventory  # noqa: E402
from tests.automation.test_ui import add_custom, open_planner, set_checks, toggle_strategy, wait_total  # noqa: E402
from tests.dashboard.test_stage6_workspaces_ui import idle_job_managers, page  # noqa: E402,F401  (fixtures reused as-is)


@pytest.fixture(autouse=True)
def _idle():
    coverage_build_manager.reset_for_tests()
    replay_store_guard.reset_for_tests()
    yield
    coverage_build_manager.reset_for_tests()
    replay_store_guard.reset_for_tests()


@pytest.fixture
def served(writable_world, monkeypatch):
    monkeypatch.setattr(dashboard_app, "_db_con", writable_world["con"])
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {**writable_world, "url": f"http://127.0.0.1:{server.server_port}"}
    finally:
        server.shutdown()
        thread.join(timeout=5)


def fixed_targets(page, *targets: str) -> None:
    """Fixed target only, with exactly these Target R values (custom values are added exactly, never rounded)."""
    open_candidates(page)
    set_checks(page, "auto-target-rs", [])
    for target in targets:
        add_custom(page, "auto-target-rs", target)
    toggle_strategy(page, "fixed_target", True)
    wait_total(page, 2 * len(targets))


def open_candidates(page) -> None:
    page.wait_for_function("() => document.getElementById('auto-candidate-count').textContent.includes(': 2')", timeout=60000)


def check_coverage(page, tone: str) -> None:
    page.click("#auto-coverage-btn")
    page.wait_for_function(f"() => document.getElementById('auto-coverage-status').dataset.tone === '{tone}'", timeout=120000)


def posts(page, suffix: str) -> list[str]:
    return [u for m, u in page.requests if m == "POST" and u.endswith(suffix)]


def texts(page, selector: str) -> list[str]:
    return [e.inner_text().strip() for e in page.locator(selector).all()]


# --- the missing-coverage panel ---------------------------------------------------------------------------------------------


def test_missing_stored_replay_lists_the_exact_layers_and_offers_the_fill_button(served, page):
    open_planner(page, served)
    fixed_targets(page, "1.25", "2")
    assert page.locator("#auto-fill-btn").is_hidden()                          # nothing is offered before a coverage check
    check_coverage(page, "error")
    assert page.locator("#auto-fill-btn").is_visible() and page.locator("#auto-fill-btn").inner_text() == "Fill Missing Coverage"
    assert "Fill Missing Coverage builds exactly the missing stored replay" in page.locator("#auto-coverage-status").inner_text()
    # The unique layers, not one row per candidate: Original and Reverse 1.25R are missing; 2R is stored for both.
    missing = [" ".join(r.split()) for r in texts(page, ".coverage-stored[data-kind=missing] tbody tr")]
    assert len(missing) == 2 and missing[0].startswith("Original 1.25R Moderate ✗ Missing stored replay")
    assert missing[1].startswith("Reverse 1.25R Moderate ✗ Missing stored replay")
    assert "Missing Fixed-Target Replay" in page.locator(".coverage-stored[data-kind=missing]").inner_text()
    covered = page.locator(".coverage-stored[data-kind=covered]")
    assert "Covered fixed-target replay (2)" in covered.locator("summary").inner_text()
    assert page.locator("#auto-fill-panel").is_hidden() and page.locator("#auto-run-btn").is_visible()
    # Checking coverage and selecting values never builds anything.
    assert not posts(page, "/api/automation/coverage/build") and not posts(page, "/api/automation/run")
    assert not page.console_errors


def test_complete_coverage_has_no_fill_button(served, page):
    open_planner(page, served)
    fixed_targets(page, "2")
    check_coverage(page, "success")
    assert page.locator("#auto-fill-btn").is_hidden()
    assert "complete replay coverage" in page.locator("#auto-coverage-status").inner_text()
    assert page.locator(".coverage-stored[data-kind=missing]").count() == 0
    assert page.locator(".coverage-stored[data-kind=covered]").count() == 1


def test_managed_exits_are_runtime_generated_and_never_offer_a_stored_replay_build(served, page):
    open_planner(page, served)
    open_candidates(page)
    set_checks(page, "auto-target-rs", [])
    add_custom(page, "auto-target-rs", "1.25")
    toggle_strategy(page, "fixed_target", False)
    toggle_strategy(page, "break_even", True)
    toggle_strategy(page, "r_trail", True)
    page.wait_for_function("() => document.getElementById('size-total-configs').textContent.replace(/,/g, '').trim() !== '—'", timeout=60000)
    check_coverage(page, "success")
    assert page.locator("#auto-fill-btn").is_hidden()
    box = page.locator(".coverage-managed-box").inner_text()
    assert "runtime-generated from canonical 1m bars" in box and "generated at run time" in box
    assert "no stored replay build needed" in box and "never stored as replay" in box
    assert page.locator(".coverage-stored").count() == 0                       # no 1.25R stored layer was requested
    assert not posts(page, "/api/automation/coverage/plan")


def test_missing_source_bars_are_reported_as_not_repairable_and_offer_no_fill(served, page):
    synthetic = {
        "all_covered": False, "total_checks": 1, "covered_checks": 0, "missing_checks": 1, "notices": [], "fill_available": False,
        "checks": [{"candidate_key": "c1", "candidate_label": "ES setups", "kind": "managed_bars", "strategy": "r_trail", "label": "R Trail (3 configurations) · one-minute bars",
                    "status": "missing", "covered": 0, "matched": 40, "reason": "The canonical one-minute bars (bars_1m) are not available in this database"}],
        "stored_requirements": [],
        "managed_requirements": [{"strategy": "r_trail", "label": "R Trail (3 configurations) · one-minute bars", "status": "missing", "blocking": True,
                                  "candidates_total": 1, "candidates_missing": 1, "reason": "The canonical one-minute bars (bars_1m) are not available in this database"}],
    }
    page.route("**/api/automation/preflight", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(synthetic)))
    open_planner(page, served)
    open_candidates(page)
    check_coverage(page, "error")
    assert page.locator("#auto-fill-btn").is_hidden()
    managed = page.locator(".coverage-managed li[data-status=missing]").inner_text()
    assert "Missing source bars. Cannot be repaired from Automation" in managed and "bars_1m" in managed
    assert not posts(page, "/api/automation/coverage/plan")


# --- confirmation -----------------------------------------------------------------------------------------------------------


def test_the_button_opens_the_exact_build_plan_and_builds_nothing(served, page):
    before = inventory(served["con"])
    open_planner(page, served)
    fixed_targets(page, "1.25", "2")
    check_coverage(page, "error")
    page.click("#auto-fill-btn")
    page.wait_for_function("() => !document.getElementById('auto-fill-plan').hidden && !document.getElementById('auto-fill-build').hidden", timeout=120000)
    assert "Fill Missing Replay Coverage" in page.locator("#auto-fill-plan h4").inner_text()
    assert "Requested missing combinations: 2" in page.locator("#auto-fill-plan-body .fill-count").inner_text()
    assert texts(page, ".fill-requested li") == ["Original · 1.25R · Moderate", "Reverse · 1.25R · Moderate"]
    assert texts(page, ".fill-prereqs li") == ["Original · 1.25R · Gross", "Reverse · 1.25R · Gross"]       # dependency work is shown
    body = page.locator("#auto-fill-plan-body").inner_text()
    assert "Existing covered rows will not be rebuilt" in body and "Required prerequisite builds: 2" in body
    assert "Existing combinations: 2" in body and "Expected setups per layer:" in body
    assert page.locator("#auto-fill-build").inner_text() == "Build Missing Coverage" and page.locator("#auto-fill-cancel").inner_text() == "Cancel"
    assert not posts(page, "/api/automation/coverage/build")                   # the click opened a plan; it built nothing
    page.click("#auto-fill-cancel")
    assert page.locator("#auto-fill-panel").is_hidden() and not posts(page, "/api/automation/coverage/build")
    assert inventory(served["con"]) == before
    assert not page.console_errors


def test_changing_the_settings_closes_a_stale_plan(served, page):
    open_planner(page, served)
    fixed_targets(page, "1.35", "2")
    check_coverage(page, "error")
    page.click("#auto-fill-btn")
    page.wait_for_function("() => !document.getElementById('auto-fill-build').hidden", timeout=120000)
    add_custom(page, "auto-target-rs", "1.55")                                  # the plan on screen no longer matches the form
    page.wait_for_function("() => document.getElementById('auto-fill-panel').hidden && document.getElementById('auto-fill-btn').hidden", timeout=30000)
    assert not posts(page, "/api/automation/coverage/build")


# --- build, completion, recheck ---------------------------------------------------------------------------------------------


def test_build_completes_rechecks_coverage_and_never_starts_automation(served, page):
    open_planner(page, served)
    fixed_targets(page, "1.4", "2")
    check_coverage(page, "error")
    page.click("#auto-fill-btn")
    page.wait_for_function("() => !document.getElementById('auto-fill-build').hidden", timeout=120000)
    page.click("#auto-fill-build")
    # The planner re-reads the SAME preflight when the job finishes: no manual browser refresh.
    page.wait_for_function("() => document.getElementById('auto-coverage-status').dataset.tone === 'success'", timeout=300000)
    assert "complete replay coverage" in page.locator("#auto-coverage-status").inner_text()
    assert page.locator("#auto-fill-btn").is_hidden() and page.locator(".coverage-stored[data-kind=missing]").count() == 0
    assert page.locator(".coverage-stored[data-kind=covered] tbody tr").count() == 4        # 1.4R and 2R, both directions
    assert page.locator("#auto-fill-stage").inner_text() == "Completed"
    assert page.locator("#auto-fill-counts").inner_text() == "4 / 4"
    assert texts(page, "#auto-fill-steps li[data-status=done]") and len(page.locator("#auto-fill-steps li[data-status=done]").all()) == 4
    message = page.locator("#auto-fill-message").inner_text()
    assert "verified by re-running the preflight" in message and "Automation was not started" in message
    assert page.locator("#auto-run-btn").is_enabled()
    # One build request, then a coverage re-check after it; Automation was never started and has no run.
    order = [(m, u.rsplit("/api/", 1)[-1]) for m, u in page.requests if "/api/automation/" in u and m == "POST"]
    build_at = order.index(("POST", "automation/coverage/build"))
    assert ("POST", "automation/preflight") in order[build_at + 1:]
    assert not posts(page, "/api/automation/run") and automation_manager.get_status()["status"] == "IDLE"
    # The build is a job of its own in the shared registry (the shell Jobs indicator), and Automation is idle.
    status = json.loads(page.evaluate("async () => JSON.stringify(await (await fetch('/api/automation/coverage/build/status')).json())"))
    assert status["job_state"] == "complete" and status["stage_label"] == "Completed"
    jobs = json.loads(page.evaluate("async () => JSON.stringify(await (await fetch('/api/system/status?sections=jobs')).json())"))
    kinds = {m["kind"]: m["state"]["job_state"] for m in jobs["jobs"]["managers"]}
    assert kinds["replay_coverage"] == "complete" and kinds["automation"] == "idle"
    assert not page.console_errors


def test_a_stale_second_build_request_says_nothing_to_build_and_writes_nothing(served, page):
    bodies: list[str] = []
    page.on("request", lambda r: bodies.append(r.post_data) if r.method == "POST" and r.url.endswith("/api/automation/coverage/build") else None)
    open_planner(page, served)
    fixed_targets(page, "1.45", "2")
    check_coverage(page, "error")
    page.click("#auto-fill-btn")
    page.wait_for_function("() => !document.getElementById('auto-fill-build').hidden", timeout=120000)
    page.click("#auto-fill-build")
    page.wait_for_function("() => document.getElementById('auto-coverage-status').dataset.tone === 'success'", timeout=300000)
    assert len(bodies) == 1
    built = inventory(served["con"])
    # Another tab (or a double click) sends the same confirmed request again: the server finds nothing left to build.
    answer = page.evaluate(
        "async (body) => { const r = await fetch('/api/automation/coverage/build', {method: 'POST', headers: {'Content-Type': 'application/json'}, body}); "
        "return {status: r.status, data: await r.json()}; }", bodies[0])
    assert answer["status"] == 200 and answer["data"]["nothing_to_build"] is True
    assert answer["data"]["message"] == "Nothing to build. Coverage is already complete."
    assert inventory(served["con"]) == built


def test_a_failed_job_shows_the_exact_failure_and_keeps_finished_layers(served, page, monkeypatch):
    real = coverage_build.build_layer

    def flaky(con, layer, **kwargs):
        if layer.direction == "reverse" and not layer.is_gross:
            raise RuntimeError("synthetic disk error")
        return real(con, layer, **kwargs)

    monkeypatch.setattr(coverage_build, "build_layer", flaky)
    open_planner(page, served)
    fixed_targets(page, "1.65", "2")
    check_coverage(page, "error")
    page.click("#auto-fill-btn")
    page.wait_for_function("() => !document.getElementById('auto-fill-build').hidden", timeout=120000)
    page.click("#auto-fill-build")
    page.wait_for_function("() => document.getElementById('auto-fill-message').dataset.tone === 'error'", timeout=300000)
    message = page.locator("#auto-fill-message").inner_text()
    assert "Replay build failed while generating Reverse · 1.65R · Moderate." in message
    assert "Existing completed coverage was preserved." in message and "synthetic disk error" in message and "retry" in message
    assert page.locator("#auto-fill-steps li[data-status=failed]").inner_text().startswith("✗ Reverse · 1.65R · Moderate")
    assert page.locator("#auto-fill-stage").inner_text() == "Failed"
    # The planner re-read coverage: the layers that did build are covered, the failed one is still listed as missing.
    page.wait_for_function("() => document.getElementById('auto-coverage-status').dataset.tone === 'error'", timeout=120000)
    missing = [" ".join(r.split()) for r in texts(page, ".coverage-stored[data-kind=missing] tbody tr")]
    assert len(missing) == 1 and missing[0].startswith("Reverse 1.65R Moderate")
    assert page.locator("#auto-fill-btn").is_visible()                          # retry is possible
    assert not posts(page, "/api/automation/run")


# --- progress (synthetic job status) ------------------------------------------------------------------------------------------


def synthetic_job(status="BUILDING", **extra):
    steps = [
        {"key": "reverse|1.5000|zero|v1|1m", "label": "Reverse · 1.5R · Gross", "role": "prerequisite", "status": "done", "setups_done": 1234, "setups_total": 1234, "seconds": 42.0, "error": None},
        {"key": "reverse|1.5000|moderate|v1|1m", "label": "Reverse · 1.5R · Moderate", "role": "requested", "status": "building", "setups_done": 617, "setups_total": 1234, "seconds": None, "error": None},
        {"key": "reverse|3.0000|zero|v1|1m", "label": "Reverse · 3R · Gross", "role": "prerequisite", "status": "pending", "setups_done": 0, "setups_total": None, "seconds": None, "error": None},
        {"key": "reverse|3.0000|moderate|v1|1m", "label": "Reverse · 3R · Moderate", "role": "requested", "status": "pending", "setups_done": 0, "setups_total": None, "seconds": None, "error": None},
    ]
    return {"status": status, "job_state": "running", "stage": "building", "stage_label": "Building replay", "message": "Building Reverse · 1.5R · Moderate (2 of 4)…",
            "progress_pct": 37.5, "completed_work": 1, "total_work": 4, "elapsed_seconds": 75.0, "cancelling": False,
            "current_step": {"key": steps[1]["key"], "label": "Reverse · 1.5R · Moderate", "role": "requested", "index": 2, "total": 4},
            "steps": steps, "error": None, "verification": None, "nothing_to_build": False, **extra}


def test_a_running_build_is_shown_with_stage_current_layer_progress_and_cancel(served, page):
    state = {"payload": synthetic_job()}
    page.route("**/api/automation/coverage/build/status", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps(state["payload"])))
    page.route("**/api/automation/coverage/build/cancel", lambda route: route.fulfill(status=200, content_type="application/json", body=json.dumps({"success": True})))
    open_planner(page, served)                                                  # attaches to the running build on load
    page.wait_for_function("() => !document.getElementById('auto-fill-job').hidden", timeout=60000)
    assert page.locator("#auto-fill-stage").inner_text() == "Building replay"
    assert "Reverse · 1.5R · Moderate (2 of 4)" in page.locator("#auto-fill-current").inner_text()
    assert page.locator("#auto-fill-counts").inner_text() == "1 / 4" and page.locator("#auto-fill-elapsed").inner_text() == "1m 15s"
    assert page.locator("#auto-fill-bar").evaluate("e => e.style.width") == "37.5%"
    steps = [" ".join(t.split()) for t in texts(page, "#auto-fill-steps li")]
    assert steps[0].startswith("✓ Reverse · 1.5R · Gross (prerequisite) — built") and steps[1].startswith("◔ Reverse · 1.5R · Moderate — building 50%")
    assert steps[2].startswith("○ Reverse · 3R · Gross") and "waiting" in steps[2]
    assert page.locator("#auto-fill-stop").is_visible() and page.locator("#auto-fill-close").is_hidden()
    assert page.locator("#auto-run-btn").is_visible()                           # a running build never starts or replaces Automation
    with page.expect_request("**/api/automation/coverage/build/cancel"):
        page.click("#auto-fill-stop")
    # The job finishes: the planner re-reads coverage (its own endpoint) and shows the verified result.
    state["payload"] = synthetic_job("COMPLETE", job_state="complete", stage="complete", stage_label="Completed", progress_pct=100.0, completed_work=4,
                                     message="Replay coverage is complete (verified by re-running the preflight).", current_step=None)
    page.wait_for_function("() => document.getElementById('auto-fill-stage').textContent === 'Completed'", timeout=30000)
    assert "Automation was not started" in page.locator("#auto-fill-message").inner_text()
    assert page.locator("#auto-fill-close").is_visible() and page.locator("#auto-fill-stop").is_hidden()
    assert not posts(page, "/api/automation/run")


def test_a_plan_that_changed_is_shown_again_for_confirmation(served, page):
    open_planner(page, served)
    fixed_targets(page, "1.75", "2")
    check_coverage(page, "error")
    page.click("#auto-fill-btn")
    page.wait_for_function("() => !document.getElementById('auto-fill-build').hidden", timeout=120000)
    changed = {"error": "The replay that would be built has changed since it was confirmed.", "code": "plan_changed", "unconfirmed": ["x"],
               "plan": {"plan_id": "RC-new", "nothing_to_build": False, "buildable": True, "message": "1 replay layer will be built.",
                        "step_keys": ["original|1.7500|zero|v1|1m"], "steps": [], "builds": [], "errors": [], "summary": {"missing_combinations": 1, "existing_combinations": 0, "prerequisite_builds": 0},
                        "missing": [{"key": "original|1.7500|zero|v1|1m", "label": "Original · 1.75R · Gross", "buildable": True}], "prerequisites": []}}
    page.route("**/api/automation/coverage/build", lambda route: route.fulfill(status=409, content_type="application/json", body=json.dumps(changed)))
    page.click("#auto-fill-build")
    page.wait_for_function("() => document.getElementById('auto-fill-plan-body').textContent.includes('changed since you opened this plan')", timeout=30000)
    assert texts(page, ".fill-requested li") == ["Original · 1.75R · Gross"]
    assert page.locator("#auto-fill-build").is_visible()
    assert not posts(page, "/api/automation/run")
