"""Focused Stage 5 contracts for the Setups workspace and Results Explorer.

The API tests use the synthetic combination database, never ``data/research.duckdb``.
The legacy unpaged slice response remains the parity oracle for the new bounded
Explorer page and population navigator contracts.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

import src.dashboard.app as dashboard_app


ROOT = Path(__file__).resolve().parents[2]
STATIC = ROOT / "src" / "dashboard" / "static"
SETUPS_JS = STATIC / "js" / "pages" / "setups"
EXPLORER_JS = STATIC / "js" / "pages" / "explorer"


@pytest.fixture
def stage5_api(combination_rows, combination_db, monkeypatch):
    """Isolated stored-result population for Stage 5 route/API tests."""
    rows = combination_rows.iloc[:180].copy()
    con = combination_db(rows)
    con.execute(
        """
        CREATE TABLE setup_reviews (
            setup_id VARCHAR PRIMARY KEY,
            review_status VARCHAR NOT NULL,
            review_notes VARCHAR,
            reviewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    # Read-only Stage 5 endpoints must not alter any canonical/research result
    # population. The synthetic fixture does not otherwise need these tables.
    existing = {row[0] for row in con.execute("SHOW TABLES").fetchall()}
    for table in ("combination_runs", "combination_results", "managed_fixed_r_results"):
        if table not in existing:
            con.execute(f"CREATE TABLE {table} (sentinel INTEGER)")
            con.execute(f"INSERT INTO {table} VALUES (1)")

    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        yield client, con


def _json(response):
    text = response.get_data(as_text=True)
    assert "NaN" not in text and "Infinity" not in text
    return response.get_json()


def _ordered_setup_ids(con) -> list[str]:
    return [
        row[0]
        for row in con.execute(
            "SELECT setup_id FROM setups ORDER BY signal_ts, setup_id"
        ).fetchall()
    ]


def test_setups_explorer_routes_and_canonical_deep_link(stage5_api) -> None:
    client, con = stage5_api
    setup_id = _ordered_setup_ids(con)[3]

    landing = client.get("/setups")
    detail = client.get(f"/setups/{setup_id}")
    unknown = client.get("/setups/NOT-A-CANONICAL-SETUP")
    explorer = client.get("/explorer")

    assert landing.status_code == detail.status_code == explorer.status_code == 200
    assert unknown.status_code == 404
    assert b"id='setups-workspace'" in landing.data
    assert b"id='setups-workspace'" in detail.data
    assert f"data-setup-id='{setup_id}'".encode() in detail.data
    assert b"data-setup-id='NOT-A-CANONICAL-SETUP'" in unknown.data
    assert b"id='explorer-page'" in explorer.data
    assert b"Migration in progress" not in landing.data + explorer.data

    canonical = client.get(
        f"/setups?setup_id={setup_id}&population=kept&source=research",
        follow_redirects=False,
    )
    assert canonical.status_code in (301, 302, 303, 307, 308)
    location = urlparse(canonical.headers["Location"])
    assert location.path == f"/setups/{setup_id}"
    assert parse_qs(location.query) == {"population": ["kept"], "source": ["research"]}


def test_canonical_navigation_is_bounded_ordered_and_validated(stage5_api) -> None:
    client, con = stage5_api
    expected = _ordered_setup_ids(con)

    first = _json(client.get("/api/setups/navigation"))
    assert first == {
        "source": "all",
        "count": len(expected),
        "position": 1,
        "setup_id": expected[0],
        "previous_setup_id": None,
        "next_setup_id": expected[1],
        "first_setup_id": expected[0],
        "last_setup_id": expected[-1],
        "in_population": True,
        "review_status": None,
    }

    index = len(expected) // 2
    middle = _json(client.get(f"/api/setups/navigation?setup_id={expected[index]}"))
    assert middle["count"] == len(expected)
    assert middle["position"] == index + 1
    assert middle["setup_id"] == expected[index]
    assert middle["previous_setup_id"] == expected[index - 1]
    assert middle["next_setup_id"] == expected[index + 1]

    missing = client.get("/api/setups/navigation?setup_id=missing")
    assert missing.status_code == 404
    assert "not found" in _json(missing)["error"].lower()


def test_slice_navigation_matches_the_legacy_explorer_population(stage5_api) -> None:
    client, con = stage5_api
    payload = {
        "target_r": 2.0,
        "direction_mode": "original",
        "filters": [{"field": "instrument", "operator": "=", "value": "NQ"}],
    }
    legacy = _json(client.post("/api/analysis/slice/setups", json=payload))
    ids = [row["setup_id"] for row in legacy["setups"]]
    assert len(ids) > 3

    index = len(ids) // 2
    navigation = _json(
        client.post(
            "/api/analysis/slice/navigation",
            json={**payload, "setup_id": ids[index]},
        )
    )
    assert navigation["source"] == "explorer"
    assert navigation["count"] == legacy["count"] == len(ids)
    assert navigation["position"] == index + 1
    assert navigation["setup_id"] == ids[index]
    assert navigation["previous_setup_id"] == ids[index - 1]
    assert navigation["next_setup_id"] == ids[index + 1]
    assert navigation["first_setup_id"] == ids[0]
    assert navigation["last_setup_id"] == ids[-1]
    assert navigation["in_population"] is True
    assert navigation["filters"] == payload["filters"]
    assert navigation["direction_mode"] == "original"
    assert navigation["resolution"] == "1m"

    all_ids = _ordered_setup_ids(con)
    outside = next(setup_id for setup_id in all_ids if setup_id not in set(ids))
    outside_response = _json(
        client.post(
            "/api/analysis/slice/navigation",
            json={**payload, "setup_id": outside},
        )
    )
    assert outside_response["count"] == len(ids)
    assert outside_response["setup_id"] is None
    assert outside_response["position"] is None
    assert outside_response["in_population"] is False
    assert outside_response["first_setup_id"] == ids[0]

    missing = client.post(
        "/api/analysis/slice/navigation",
        json={**payload, "setup_id": "missing"},
    )
    assert missing.status_code == 404


def test_paged_slice_rows_match_legacy_ids_metrics_and_outcomes(stage5_api) -> None:
    client, _ = stage5_api
    payload = {
        "target_r": 2.0,
        "direction_mode": "original",
        "filters": [{"field": "side", "operator": "=", "value": "buy"}],
    }
    legacy = _json(client.post("/api/analysis/slice/setups", json=payload))
    summary = _json(client.post("/api/analysis/slice", json=payload))
    assert legacy["count"] == summary["filtered"]["total"] > 25

    offset, limit = 7, 19
    page = _json(
        client.post(
            "/api/analysis/slice/setups",
            json={**payload, "offset": offset, "limit": limit},
        )
    )
    expected_ids = [row["setup_id"] for row in legacy["setups"]][offset : offset + limit]
    assert page["count"] == legacy["count"]
    assert page["page_count"] == len(expected_ids) == limit
    assert page["offset"] == offset and page["limit"] == limit
    assert page["has_more"] is (offset + limit < legacy["count"])
    assert [row["setup_id"] for row in page["setups"]] == expected_ids
    assert page["direction_mode"] == "original"

    required = {
        "setup_id", "session_date", "side", "instrument", "signal_ts",
        "review_status", "outcome", "exit_reason", "r_multiple",
    }
    assert all(required <= row.keys() for row in page["setups"])
    for row in page["setups"]:
        expected_r = 2.0 if row["outcome"] == "WIN" else -1.0 if row["outcome"] == "LOSS" else None
        assert row["r_multiple"] == expected_r

    final_offset = max(0, legacy["count"] - 3)
    final_page = _json(
        client.post(
            "/api/analysis/slice/setups",
            json={**payload, "offset": final_offset, "limit": 19},
        )
    )
    assert final_page["page_count"] == legacy["count"] - final_offset
    assert final_page["has_more"] is False


@pytest.mark.parametrize(
    "paging,error",
    (
        ({"limit": True}, "integers"),
        ({"limit": 0}, "between 1 and 200"),
        ({"limit": 201}, "between 1 and 200"),
        ({"offset": -1}, "non-negative"),
        ({"offset": 1.5}, "integers"),
    ),
)
def test_paged_slice_rejects_unsafe_bounds(stage5_api, paging, error) -> None:
    client, _ = stage5_api
    response = client.post(
        "/api/analysis/slice/setups",
        json={"target_r": 2.0, "filters": [], **paging},
    )
    assert response.status_code == 400
    assert error in _json(response)["error"]


def test_stage5_pages_use_page_local_static_architecture(stage5_api) -> None:
    client, con = stage5_api
    setup_id = _ordered_setup_ids(con)[0]
    pages = {
        "/setups": ("/static/css/setups.css", "/static/js/pages/setups/detail.js"),
        f"/setups/{setup_id}": ("/static/css/setups.css", "/static/js/pages/setups/detail.js"),
        "/explorer": ("/static/css/explorer.css", "/static/js/pages/explorer/index.js"),
    }
    for path, assets in pages.items():
        html = client.get(path).get_data(as_text=True)
        assert "/static/css/shell.css" in html and "/static/js/shell.js" in html
        assert all(asset in html for asset in assets)
        assert "/static/js/dashboard.js" not in html
        assert "Migration in progress" not in html

    assets = (
        "/static/css/setups.css",
        "/static/css/explorer.css",
        "/static/js/core/population.js",
        "/static/js/pages/setups/shared.js",
        "/static/js/pages/setups/navigator.js",
        "/static/js/pages/setups/charts.js",
        "/static/js/pages/setups/review.js",
        "/static/js/pages/setups/detail.js",
        "/static/js/pages/explorer/filters.js",
        "/static/js/pages/explorer/results.js",
        "/static/js/pages/explorer/population.js",
        "/static/js/pages/explorer/index.js",
    )
    for asset in assets:
        assert client.get(asset).status_code == 200, asset


def test_population_url_contract_and_stale_response_guards() -> None:
    population = (STATIC / "js" / "core" / "population.js").read_text(encoding="utf-8")
    setup_entry = (SETUPS_JS / "detail.js").read_text(encoding="utf-8")
    navigator = (SETUPS_JS / "navigator.js").read_text(encoding="utf-8")
    charts = (SETUPS_JS / "charts.js").read_text(encoding="utf-8")
    explorer = (EXPLORER_JS / "index.js").read_text(encoding="utf-8")
    explorer_population = (EXPLORER_JS / "population.js").read_text(encoding="utf-8")

    assert "encodePopulationState" in population and "decodePopulationState" in population
    assert "buildExplorerHref" in population and "buildSetupHref" in population
    assert "?state=" in population and "?population=" in population
    assert "readPopulation" in setup_entry and "explorerHref" in setup_entry
    assert "history.pushState" in setup_entry or "history.replaceState" in setup_entry
    assert "encodePopulationState" in explorer and "replaceState" in explorer
    assert "#slice=" not in explorer  # retired hash state must not remain a hidden product contract

    for source in (setup_entry, navigator, charts, explorer, explorer_population):
        assert "AbortController" in source
        assert "version" in source.lower()
    assert "/classic" not in setup_entry + navigator + charts + explorer_population
    assert "dashboard.js" not in setup_entry + navigator + charts + explorer


def test_chart_timeframe_is_display_only_and_replay_is_pinned_to_1m() -> None:
    shared = (SETUPS_JS / "shared.js").read_text(encoding="utf-8")
    charts = (SETUPS_JS / "charts.js").read_text(encoding="utf-8")
    template = (ROOT / "src" / "dashboard" / "templates" / "setups" / "detail.html").read_text(encoding="utf-8")

    bars = shared.split("export function fetchBars", 1)[1].split("export function fetchReplay", 1)[0]
    replay = shared.split("export function fetchReplay", 1)[1].split("export function fetchExecutionProfiles", 1)[0]
    assert "export const REPLAY_RESOLUTION = '1m'" in shared
    assert "timeframe" in bars and "/bars" in bars
    assert "resolution: REPLAY_RESOLUTION" in replay
    assert "timeframe" not in replay and "chartTimeframe" not in replay
    assert "fetchReplay" not in charts and "/api/replay" not in charts
    assert "fetchBars" in charts and "data-chart-timeframe" in charts
    assert "Chart timeframe changes display bars only" in template
    assert "Canonical 1m numerical evaluation" in template


def test_stage5_reads_preserve_all_canonical_table_counts(stage5_api) -> None:
    client, con = stage5_api
    tables = (
        "setups",
        "fixed_r_results",
        "combination_runs",
        "combination_results",
        "managed_fixed_r_results",
    )
    before = {table: con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in tables}
    setup_id = _ordered_setup_ids(con)[10]
    payload = {"target_r": 2.0, "filters": [], "direction_mode": "original"}

    assert client.get("/setups").status_code == 200
    assert client.get(f"/setups/{setup_id}").status_code == 200
    assert client.get("/explorer").status_code == 200
    assert client.get(f"/api/setups/navigation?setup_id={setup_id}").status_code == 200
    assert client.post(
        "/api/analysis/slice/navigation", json={**payload, "setup_id": setup_id}
    ).status_code == 200
    assert client.post(
        "/api/analysis/slice/setups", json={**payload, "limit": 25, "offset": 0}
    ).status_code == 200

    after = {table: con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] for table in tables}
    assert after == before
