"""TradingView Lightweight Charts v5.2.1 is bundled with the dashboard; its license terms must stay satisfied.

The upstream terms (https://github.com/tradingview/lightweight-charts/tree/v5.2.1#license) require naming TradingView as the
product creator, showing the NOTICE text and linking to https://www.tradingview.com/ on a page users can reach, and keeping the
license. These tests pin the bundle, its notice files and the attribution on every page that draws a chart.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import duckdb
import pytest

import src.dashboard.app as dashboard_app

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ROOT / "src" / "dashboard" / "templates"
JS = ROOT / "src" / "dashboard" / "static" / "js"
VENDOR = JS / "vendor"
BUNDLE = VENDOR / "lightweight-charts.standalone.production.js"

# SHA-256 of dist/lightweight-charts.standalone.production.js in the npm package lightweight-charts@5.2.1.
BUNDLE_SHA256 = "e21cc5caa0226ef30bd8549c50b9ef926615f2a4ee6b4e486353477a55f598cf"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE setups (setup_id VARCHAR)")
    con.execute("INSERT INTO setups VALUES ('SIG-20240102-0001')")
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    try:
        with dashboard_app.app.test_client() as test_client:
            yield test_client
    finally:
        con.close()


def test_the_bundle_is_the_unmodified_upstream_file_with_its_copyright_header():
    data = BUNDLE.read_bytes()
    assert hashlib.sha256(data).hexdigest() == BUNDLE_SHA256
    header = data[:300].decode("utf-8")
    assert "TradingView Lightweight Charts" in header and "v5.2.1" in header
    assert "Copyright (c) 2026 TradingView, Inc." in header
    assert "Apache License 2.0" in header


def test_the_upstream_license_and_notice_files_are_shipped_next_to_the_bundle():
    license_text = (VENDOR / "lightweight-charts-LICENSE.txt").read_text(encoding="utf-8")
    assert "Apache License" in license_text and "Version 2.0, January 2004" in license_text
    assert (VENDOR / "lightweight-charts-NOTICE.txt").read_text(encoding="utf-8") == (
        "TradingView Lightweight Charts™\nCopyright (с) 2025 TradingView, Inc. https://www.tradingview.com/\n"
    )


def test_bundled_dependency_notices_are_listed():
    notices = (VENDOR / "THIRD_PARTY_NOTICES.txt").read_text(encoding="utf-8")
    assert "fancy-canvas 2.1.0" in notices and "Permission is hereby granted, free of charge" in notices
    assert "tslib 2.8.1" in notices and "Permission to use, copy, modify, and/or distribute this software" in notices
    assert BUNDLE_SHA256 in notices


def test_every_template_that_loads_the_library_carries_the_attribution():
    loaders = [p for p in TEMPLATES.rglob("*.html") if "lightweight-charts" in p.read_text(encoding="utf-8")]
    assert loaders, "expected at least one page that draws charts"
    for path in loaders:
        html = path.read_text(encoding="utf-8")
        assert "TradingView Lightweight Charts" in html, path
        assert "https://www.tradingview.com/" in html, path
        assert "lightweight-charts-LICENSE.txt" in html and "lightweight-charts-NOTICE.txt" in html, path


def test_charts_leave_the_tradingview_attribution_logo_on():
    source = (JS / "pages" / "setups" / "charts.js").read_text(encoding="utf-8")
    assert re.search(r"attributionLogo:\s*true", source)
    assert not re.search(r"attributionLogo:\s*false", source)


def test_the_chart_page_shows_the_notice_and_links_resolve_to_readable_text(client):
    html = client.get("/setups/SIG-20240102-0001").get_data(as_text=True)
    assert "Copyright (с) 2025 TradingView, Inc." in html
    assert "<a href='https://www.tradingview.com/'" in html
    for href in re.findall(r"href='(/static/js/vendor/[^']+)'", html):
        response = client.get(href)
        assert response.status_code == 200, href
        assert response.mimetype == "text/plain", href
