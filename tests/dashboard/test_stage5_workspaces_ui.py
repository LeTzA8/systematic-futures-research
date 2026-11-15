"""Playwright smoke coverage for the Stage 5 Setups and Explorer workspaces.

The real Flask pages run against a throwaway DuckDB.  Canonical setup and bar
views remain read-only; stored outcomes, features, and manual reviews live only
in the temporary database created for this test.
"""

from __future__ import annotations

import base64
import json
import re
import threading
from urllib.parse import parse_qs, urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402
from src.dashboard.queries import get_dashboard_db  # noqa: E402
from src.replay.results import init_reverse_results_table  # noqa: E402
from src.research.feature_schema import FEATURE_VERSION  # noqa: E402


SETUP_ID = "SIG-20240102-0001"
INITIAL_REVIEW = "Existing isolated Stage 5 review"
UPDATED_REVIEW = "Updated by the isolated Stage 5 browser smoke"


# Serves the dashboard over views of the canonical Parquet data (data/setups, data/bars), which this repository does not ship.
# The browser test needs that private data, so it is not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


@pytest.fixture
def served(tmp_path, monkeypatch):
    """Serve Stage 5 against canonical views plus isolated stored-result data."""
    con = get_dashboard_db(tmp_path / "research.duckdb")
    con.execute(
        """
        INSERT INTO setup_features
        SELECT setup_id, ?, (n % 37) + 1, n % 4, (n % 19) + 1, (n % 23) + 2,
               ((n % 9) + 1) / 10.0, (n % 29) + 1, ((n % 7) + 1) / 8.0,
               (n % 44) + 1, ((n % 41) - 20) / 10000.0,
               (n % 300) + 40, (n % 50) + 1
        FROM (
            SELECT setup_id, row_number() OVER (ORDER BY setup_id) AS n
            FROM setups_sequenced
        )
        """,
        [FEATURE_VERSION],
    )

    # Explorer reads stored results only.  Seed its supported built-in targets
    # for both directions without running or persisting a replay batch.
    init_reverse_results_table(con)
    for table, salt in (("fixed_r_results", "original"), ("reverse_fixed_r_results", "reverse")):
        con.execute(
            f"""
            INSERT INTO {table} (
                setup_id, policy_name, target_r, execution_model_version,
                resolution, side, instrument, signal_entry_reference,
                order_creation_ts, structural_stop_price, outcome,
                effective_target_r, bars_examined
            )
            SELECT
                s.setup_id, 'FixedR', targets.target_r, 'v1', '1m', s.side,
                s.instrument, s.entry_price, s.order_creation_ts,
                s.structural_stop_price,
                CASE
                    WHEN hash(s.setup_id || ?) % 20 = 0 THEN 'AMBIGUOUS'
                    WHEN hash(s.setup_id || ?) % 3 = 0 THEN 'WIN'
                    ELSE 'LOSS'
                END,
                targets.target_r, 5
            FROM setups s
            CROSS JOIN (VALUES (1.0), (1.5), (2.0), (3.0)) targets(target_r)
            """,
            [salt, salt],
        )

    con.execute(
        """
        INSERT INTO setup_reviews (setup_id, review_status, review_notes)
        VALUES (?, 'Correct', ?)
        """,
        [SETUP_ID, INITIAL_REVIEW],
    )

    monkeypatch.setattr(dashboard_app, "_db_con", con)
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {
            "url": f"http://127.0.0.1:{server.server_port}",
            "client": dashboard_app.app.test_client(),
        }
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

        browser_page = browser.new_page(viewport={"width": 1600, "height": 1200})
        errors: list[str] = []
        request_urls: list[str] = []
        browser_page.on(
            "console",
            lambda message: errors.append(message.text) if message.type == "error" else None,
        )
        browser_page.on("pageerror", lambda error: errors.append(str(error)))
        browser_page.on("request", lambda request: request_urls.append(request.url))
        browser_page.console_errors = errors
        browser_page.request_urls = request_urls
        yield browser_page
        browser.close()


def _decode_url_state(url: str, parameter: str) -> dict:
    encoded = parse_qs(urlparse(url).query)[parameter][0]
    padded = encoded + "=" * (-len(encoded) % 4)
    return json.loads(base64.urlsafe_b64decode(padded).decode("utf-8"))


def _wait_explorer(page) -> None:
    page.wait_for_function(
        """() => {
            const results = document.getElementById('explorer-results');
            const rows = document.querySelectorAll('#explorer-population-body tr');
            return results && !results.hidden && rows.length > 0;
        }""",
        timeout=30000,
    )


def _wait_setup(page, setup_id: str | None = None) -> str:
    page.wait_for_function(
        """(expected) => {
            const content = document.getElementById('setup-detail-content');
            const title = document.getElementById('setup-title')?.textContent.trim();
            return content && !content.hidden && title && title !== '—'
                && (!expected || title === expected);
        }""",
        arg=setup_id,
        timeout=30000,
    )
    return page.locator("#setup-title").inner_text().strip()


def _replay_requests(page) -> list[str]:
    # The shell's global job indicator polls /status on every page; it is not a setup replay.
    return [url for url in page.request_urls if "/api/replay/fixed-r/" in url and "/fixed-r/status" not in url]


def test_stage5_explorer_and_setups_browser_workflow(served, page) -> None:
    base = served["url"]

    # Explorer loads real summary metrics and a bounded setup page.
    page.goto(f"{base}/explorer", wait_until="domcontentloaded")
    _wait_explorer(page)
    assert page.locator("#explorer-metrics-body tr").count() >= 13
    assert "Total setups" in page.locator("#explorer-metrics-body").inner_text()
    assert page.locator("#explorer-population-body tr").count() == 50
    assert _decode_url_state(page.url, "state") == {
        "target": 2,
        "filters": [],
        "direction_mode": "original",
    }

    # Target, direction, and filter changes each produce a shareable URL state.
    with page.expect_response(
        lambda response: response.url.endswith("/api/analysis/slice")
        and response.request.method == "POST"
    ) as target_response:
        page.select_option("#explorer-target", "1.5")
    assert target_response.value.ok
    _wait_explorer(page)
    assert page.locator("#explorer-target-label").inner_text() == "+1.50R"

    with page.expect_response(
        lambda response: response.url.endswith("/api/analysis/slice")
        and response.request.method == "POST"
    ) as direction_response:
        page.locator("#explorer-direction [data-direction='reverse']").click()
    assert direction_response.value.ok
    _wait_explorer(page)
    assert page.locator("#explorer-direction-label").inner_text() == "Reverse"

    page.click("#explorer-add-filter")
    filter_panel = page.locator("#explorer-filter-panel")
    filter_panel.get_by_role("button", name="Side", exact=True).click()
    with page.expect_response(
        lambda response: response.url.endswith("/api/analysis/slice")
        and response.request.method == "POST"
    ) as filter_response:
        filter_panel.get_by_role("button", name="buy", exact=True).click()
    assert filter_response.value.ok
    _wait_explorer(page)
    assert "Side = buy" in page.locator("#explorer-filter-chips").inner_text()

    explorer_url = page.url
    expected_population = {
        "target": 1.5,
        "filters": [{"field": "side", "operator": "=", "value": "buy"}],
        "direction_mode": "reverse",
    }
    assert _decode_url_state(explorer_url, "state") == expected_population

    # Reload restores controls, summary, and matching setup rows from the URL.
    page.reload(wait_until="domcontentloaded")
    _wait_explorer(page)
    assert page.locator("#explorer-target").input_value() == "1.5"
    assert page.locator("#explorer-direction [data-direction='reverse']").get_attribute("aria-pressed") == "true"
    assert "Side = buy" in page.locator("#explorer-filter-chips").inner_text()
    assert _decode_url_state(page.url, "state") == expected_population

    # A result row carries the exact population to Setups; a Setup reload keeps
    # bounded previous/next navigation and Return to Explorer restores the rule.
    first_setup_link = page.locator("#explorer-population-body a").first
    setup_href = first_setup_link.get_attribute("href")
    assert setup_href and setup_href.startswith("/setups/")
    assert _decode_url_state(setup_href, "population") == expected_population
    first_setup_link.click()
    page.wait_for_url(re.compile(r"/setups/[^?]+\?population="), timeout=30000)
    linked_setup_id = _wait_setup(page)
    page.wait_for_function(
        "() => !document.getElementById('setup-position').textContent.trim().startsWith('—')",
        timeout=30000,
    )
    assert "filtered population" in page.locator("#setup-population-label").inner_text()
    assert "reverse direction" in page.locator("#setup-population-label").inner_text()
    assert "linked Explorer population" in page.locator("#setup-navigation-note").inner_text()
    linked_url = page.url

    page.reload(wait_until="domcontentloaded")
    _wait_setup(page, linked_setup_id)
    page.wait_for_function(
        "() => document.getElementById('setup-navigation-note').textContent.includes('linked Explorer population')",
        timeout=30000,
    )
    assert page.url == linked_url
    assert _decode_url_state(page.url, "population") == expected_population

    page.click("#setups-return-explorer")
    page.wait_for_url(re.compile(r"/explorer\?state="), timeout=30000)
    _wait_explorer(page)
    assert _decode_url_state(page.url, "state") == expected_population
    assert "Side = buy" in page.locator("#explorer-filter-chips").inner_text()

    with page.expect_response(
        lambda response: response.url.endswith("/api/analysis/slice")
        and response.request.method == "POST"
    ) as remove_response:
        page.get_by_role("button", name=re.compile(r"^Remove Side = buy$")).click()
    assert remove_response.value.ok
    _wait_explorer(page)
    assert "No filters" in page.locator("#explorer-filter-chips").inner_text()
    restored_without_filter = _decode_url_state(page.url, "state")
    assert restored_without_filter == {
        "target": 1.5,
        "filters": [],
        "direction_mode": "reverse",
    }

    # The standalone landing supports jump-to-ID and canonical prev/next.
    page.goto(f"{base}/setups", wait_until="networkidle")
    assert page.locator("#setups-landing").is_visible()
    page.fill("#setup-id-search", SETUP_ID)
    page.locator("#setups-landing [data-setup-search]").get_by_role("button", name="Open setup").click()
    _wait_setup(page, SETUP_ID)
    assert urlparse(page.url).path == f"/setups/{SETUP_ID}"
    assert page.locator("input[name='setup_review_status'][value='Correct']").is_checked()
    assert page.locator("#setup-review-notes").input_value() == INITIAL_REVIEW

    page.wait_for_function("() => !document.getElementById('setup-next').disabled", timeout=30000)
    page.click("#setup-next")
    page.wait_for_function(
        "(original) => document.getElementById('setup-title').textContent.trim() !== original"
        " && !document.getElementById('setup-detail-content').hidden",
        arg=SETUP_ID,
        timeout=30000,
    )
    next_setup_id = page.locator("#setup-title").inner_text().strip()
    assert next_setup_id != SETUP_ID
    page.wait_for_function("() => !document.getElementById('setup-prev').disabled", timeout=30000)
    page.click("#setup-prev")
    _wait_setup(page, SETUP_ID)

    # A direct deep link is reload-safe and renders both chart canvases.
    page.goto(f"{base}/setups/{SETUP_ID}", wait_until="domcontentloaded")
    _wait_setup(page, SETUP_ID)
    page.wait_for_function(
        """() => document.querySelectorAll('#setup-chart-nq canvas').length > 0
            && document.querySelectorAll('#setup-chart-es canvas').length > 0
            && document.getElementById('setup-chart-status').textContent.includes('loaded')
            && document.getElementById('setup-replay-outcome').textContent.trim() !== '—'
            && document.getElementById('setup-replay-status').textContent.includes('Canonical 1m replay loaded')""",
        timeout=30000,
    )
    initial_outcome = page.locator("#setup-replay-outcome").inner_text()
    initial_replay_status = page.locator("#setup-replay-status").inner_text()

    # Keep the one-second payload compact, then prove timeframe changes issue
    # only bar requests: replay request count and numerical UI remain unchanged.
    page.select_option("#setup-chart-lookback", "15")
    page.select_option("#setup-chart-lookforward", "15")
    page.wait_for_function(
        "() => document.getElementById('setup-chart-status').textContent.includes('Canonical 1-minute chart bars loaded')",
        timeout=30000,
    )
    replay_count = len(_replay_requests(page))
    with page.expect_response(
        lambda response: "/bars?" in response.url and "timeframe=1s" in response.url
    ) as one_second_response:
        page.locator("[data-chart-timeframe='1s']").click()
    assert one_second_response.value.ok
    page.wait_for_function(
        "() => document.getElementById('setup-resolution-badge').textContent === 'Chart 1s'"
        " && document.getElementById('setup-chart-status').textContent.includes('1s display bars loaded')",
        timeout=60000,
    )
    assert page.locator("#setup-replay-outcome").inner_text() == initial_outcome
    assert page.locator("#setup-replay-status").inner_text() == initial_replay_status
    assert len(_replay_requests(page)) == replay_count

    with page.expect_response(
        lambda response: "/bars?" in response.url and "timeframe=1m" in response.url
    ) as one_minute_response:
        page.locator("[data-chart-timeframe='1m']").click()
    assert one_minute_response.value.ok
    page.wait_for_function(
        "() => document.getElementById('setup-resolution-badge').textContent === 'Chart 1m'"
        " && document.getElementById('setup-chart-status').textContent.includes('Canonical 1-minute chart bars loaded')",
        timeout=30000,
    )
    assert page.locator("#setup-replay-outcome").inner_text() == initial_outcome
    assert len(_replay_requests(page)) == replay_count
    assert all(parse_qs(urlparse(url).query).get("resolution") == ["1m"] for url in _replay_requests(page))

    # Manual review uses the existing endpoint/table and survives a full reload.
    page.check("input[name='setup_review_status'][value='Incorrect']")
    page.fill("#setup-review-notes", UPDATED_REVIEW)
    with page.expect_response(
        lambda response: response.url.endswith(f"/api/setup/{SETUP_ID}/review")
        and response.request.method == "POST"
    ) as review_response:
        page.click("#setup-review-save")
    assert review_response.value.ok
    page.wait_for_function(
        "() => document.getElementById('setup-review-save-status').textContent.includes('Review saved')",
        timeout=15000,
    )
    assert page.locator("#setup-review-form-badge").text_content() == "Incorrect"

    page.reload(wait_until="domcontentloaded")
    _wait_setup(page, SETUP_ID)
    assert page.locator("input[name='setup_review_status'][value='Incorrect']").is_checked()
    assert page.locator("#setup-review-notes").input_value() == UPDATED_REVIEW
    assert page.locator("#setup-review-form-badge").text_content() == "Incorrect"

    page.wait_for_function(
        "() => document.getElementById('setup-chart-status').textContent.includes('loaded')"
        " && document.getElementById('setup-replay-status').textContent.includes('Canonical 1m replay loaded')",
        timeout=30000,
    )
    assert page.console_errors == []
