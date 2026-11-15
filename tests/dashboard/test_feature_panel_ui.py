"""Browser test: the Setup Features panel always shows the displayed setup's stored values.

Serves the real dashboard (Flask app + static JS) from a background thread against a
throwaway DuckDB (views over canonical data + deterministic synthetic feature rows),
then drives navigation in headless Chrome. Skipped when Playwright/Chrome is missing.
"""

from __future__ import annotations

import threading

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402
from src.dashboard.queries import get_dashboard_db  # noqa: E402
from src.research.feature_schema import FEATURE_VERSION  # noqa: E402

# Needs the private research database (setups parquet and stored results); not runnable from a clean checkout.
pytestmark = pytest.mark.real_data

NULLABLE = ("return_30m", "range_60m_ticks")


@pytest.fixture
def served(tmp_path, monkeypatch):
    con = get_dashboard_db(tmp_path / "research.duckdb")
    # Deterministic, per-setup-distinct stored values (no feature logic involved).
    con.execute(
        """
        INSERT INTO setup_features
        SELECT setup_id, ?, (n % 44) + 1, ((n % 41) - 20) / 10000.0, (n % 300) + 40
        FROM (SELECT setup_id, row_number() OVER (ORDER BY setup_id) AS n FROM setups_sequenced)
        """,
        [FEATURE_VERSION],
    )
    con.execute(
        """
        INSERT INTO fixed_r_results (
            setup_id, policy_name, target_r, execution_model_version, resolution, side,
            instrument, signal_entry_reference, order_creation_ts, structural_stop_price,
            outcome, effective_target_r, bars_examined
        )
        SELECT setup_id, 'FixedR', 2.0, 'v1', '1m', side, instrument,
               entry_price, order_creation_ts, structural_stop_price,
               CASE WHEN hash(setup_id) % 3 = 0 THEN 'WIN' ELSE 'LOSS' END,
               2.0, 5
        FROM setups
        """
    )
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    client = dashboard_app.app.test_client()
    listed = [s["setup_id"] for s in client.post("/api/analysis/slice/setups", json={"target_r": 2.0, "filters": []}).get_json()["setups"]]
    null_setup = listed[2]
    con.execute(f"UPDATE setup_features SET {', '.join(f'{c} = NULL' for c in NULLABLE)} WHERE setup_id = ?",
                [null_setup])

    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {
            "url": f"http://127.0.0.1:{server.server_port}",
            "client": client,
            "first_setup": listed[0],
            "null_setup": null_setup,
        }
    finally:
        server.shutdown()
        thread.join(timeout=5)
        con.close()


@pytest.fixture
def page():
    with playwright_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome", headless=True)
        except Exception:
            try:
                browser = p.chromium.launch(headless=True)
            except Exception as exc:  # no browser installed
                pytest.skip(f"no Chromium available for Playwright: {exc}")
        pg = browser.new_page(viewport={"width": 1500, "height": 1100})
        errors: list[str] = []
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.console_errors = errors
        yield pg
        browser.close()


def _expected(client, setup_id) -> dict[str, str]:
    data = client.get(f"/api/setup/{setup_id}").get_json()
    return {i["field"]: i["display"] for g in data["feature_panel"]["groups"] for i in g["items"]}


def _wait_synced(pg, previous: str | None = None) -> str:
    """Wait until metadata and panel show the same (new) setup, then return its id."""
    pg.wait_for_function(
        """(prev) => {
            const id = document.getElementById('setup-title').textContent.trim();
            const values = document.querySelectorAll('#setup-features-grid [data-field]');
            return id && id !== 'â€”' && id !== prev && values.length === 4;
        }""",
        arg=previous,
        timeout=15000,
    )
    return pg.locator("#setup-title").inner_text().strip()


def _panel(pg) -> dict[str, str]:
    cells = pg.locator("#setup-features-grid [data-field]")
    return {cells.nth(i).get_attribute("data-field"): cells.nth(i).inner_text() for i in range(cells.count())}


def _assert_panel_matches(pg, client, setup_id):
    shown = _panel(pg)
    assert len(shown) == 4
    assert shown == _expected(client, setup_id)
    assert pg.locator("#setup-title").inner_text().strip() == setup_id


def test_feature_panel_tracks_navigation_and_formats_values(served, page):
    client = served["client"]
    page.goto(f"{served['url']}/setups/{served['first_setup']}", wait_until="networkidle")

    first = _wait_synced(page)
    _assert_panel_matches(page, client, first)
    shown = _panel(page)
    assert shown["risk_ticks"].endswith(" ticks") and shown["range_60m_ticks"].endswith(" ticks")
    assert shown["return_30m"].endswith("%")
    assert shown["minutes_since_open"].endswith(" min")

    page.click("#setup-next")
    second = _wait_synced(page, first)
    _assert_panel_matches(page, client, second)

    page.click("#setup-prev")
    back = _wait_synced(page, second)
    assert back == first
    _assert_panel_matches(page, client, back)

    page.click("#setup-random")
    rand = _wait_synced(page, back)  # (1-in-18k chance Random re-picks the same setup)
    _assert_panel_matches(page, client, rand)

    # Setup search/select -> the setup whose NULL-able features are all NULL.
    null_setup = served["null_setup"]
    page.fill("#setup-id-search-detail", null_setup)
    page.press("#setup-id-search-detail", "Enter")
    page.wait_for_function(
        "(id) => document.getElementById('setup-title').textContent.trim() === id"
        " && document.querySelectorAll('#setup-features-grid [data-field]').length === 4",
        arg=null_setup,
        timeout=15000,
    )
    _assert_panel_matches(page, client, null_setup)
    shown = _panel(page)
    for field in NULLABLE:
        assert shown[field] == "—"
    assert "null" not in page.locator("#setup-features-grid").inner_text().lower()
    assert "nan" not in page.locator("#setup-features-grid").inner_text().lower()

    assert page.console_errors == []


def test_feature_panel_reports_unbuilt_features_without_breaking_page(served, page):
    dashboard_app._db_con.execute("DELETE FROM setup_features")
    page.goto(f"{served['url']}/setups/{served['first_setup']}", wait_until="networkidle")
    setup_id = _wait_synced(page)
    shown = _panel(page)
    assert shown["risk_ticks"].endswith("ticks")  # canonical value still available
    assert all(v == "—" for k, v in shown.items() if k != "risk_ticks")
    assert "not been built" in page.locator("#setup-features-state").inner_text().lower()
    assert page.locator("#setup-entry-price").inner_text() not in ("", "â€”")  # metadata still rendered
    assert setup_id
    assert page.console_errors == []
