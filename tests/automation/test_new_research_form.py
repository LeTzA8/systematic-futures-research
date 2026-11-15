"""New Research's form and request, on the synthetic world (the shared Research form module must change nothing it sends).

The Research -> Automation pipeline planner reuses this form (``js/core/research-form.js``); this test pins the request body New
Research itself produces from the default controls, so extracting the form can never alter what Research receives.
"""

from __future__ import annotations

import json
import os
import threading

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402
from tests.dashboard.test_stage6_workspaces_ui import idle_job_managers, page  # noqa: E402,F401  (fixtures reused as-is)

STUB_PLAN = {
    "setup_risk_direction_pairs": 10, "search": {"predicate_count": 3, "unique_masks": 4, "identical_mask_collapses": 1},
    "risk_policies": 2, "directions": ["original", "reverse"], "screening_simulations": 5,
    "period": {"discovery": {"eligible_starts": 7}, "confirmation": {"eligible_starts": 3}},
    "config": {"rulebook": {"starting_balance_usd": 50000, "profit_target_usd": 3000, "max_loss_usd": 2000, "trailing_mode": "static",
                            "daily_loss_limit_usd": None, "minimum_trading_days": 0}, "rulebook_display_name": "Custom"},
}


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


def test_new_research_sends_the_same_request_from_its_default_controls(served, page):
    captured: list[dict] = []

    def stub(route):
        captured.append(json.loads(route.request.post_data))
        route.fulfill(status=200, content_type="application/json", body=json.dumps(STUB_PLAN))

    page.route("**/api/research/v2/estimate", stub)
    page.goto(f"{served['url']}/research/v2/new", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('research-v2-new-status').dataset.tone === 'success'", timeout=60000)
    for selector in ("#research-v2-families input", "#v2-directions input", "#v2-max-depth", "#v2-fixed-risk", "#v2-rulebook-editor select",
                     "#v2-one-trade", "#v2-discovery-end", "#v2-max-survivors"):
        assert page.locator(selector).count() >= 1, selector
    page.click("#v2-estimate")
    page.wait_for_selector("#v2-plan:not([hidden])", timeout=30000)
    assert "10 Setup × Risk × Direction pairs" in page.locator("#v2-plan").inner_text()
    body = captured[0]
    assert body["target_r"] == 2 and body["directions"] == ["original", "reverse"] and body["one_trade_per_session"] is False
    assert body["fee_profile"] == "prop_firm_standard" and body["penalty_profile"] == "moderate"
    assert body["discovery_end"] == "2019-12-31" and body["confirmation_end"] is None and body["max_survivors"] == 1000
    assert body["risk"]["fixed"] == [100, 200, 300, 400, 500] and body["risk"]["buffer"]["divisors"] == [2, 3, 4, 5, 6]
    assert set(body["rulebook"]) >= {"starting_balance_usd", "profit_target_usd", "max_loss_usd", "trailing_mode"}
    assert len(body["families"]) >= 1 and body["min_support"] == 250 and body["screening_starts"] == 100 and body["retention_z"] == 2
    capture_path = os.environ.get("RESEARCH_FORM_CAPTURE")
    if capture_path:
        with open(capture_path, "w") as handle:
            json.dump(body, handle, sort_keys=True, indent=1)
    assert not page.console_errors


def test_a_preselected_rulebook_in_the_url_is_applied_or_reported(served, page):
    page.goto(f"{served['url']}/research/v2/new?rulebook=NOPE-NOT-A-RULEBOOK", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('research-v2-new-status').dataset.tone === 'error'", timeout=60000)
    assert "was not found" in page.locator("#research-v2-new-status").inner_text()
