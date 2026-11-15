"""Tests for Temporal Robustness & Stability Dashboard API endpoints."""

from __future__ import annotations

import pytest

import src.dashboard.app as dashboard_app
from src.research.combination_config import DEFAULT_DISCOVERY_END
from src.research.combination_search import SearchConfig, run_search
from src.research.combination_stability import StabilityConfig, run_stability_audit


@pytest.fixture
def api(combination_rows, combination_db, no_replay, monkeypatch):
    con = combination_db(combination_rows)
    con.execute(
        "CREATE TABLE IF NOT EXISTS setup_reviews (setup_id VARCHAR PRIMARY KEY, review_status VARCHAR NOT NULL, "
        "review_notes VARCHAR, reviewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        yield client, con


def _json(response):
    text = response.get_data(as_text=True)
    assert "NaN" not in text and "Infinity" not in text
    return response.get_json()


def test_stability_runs_empty(api):
    client, _ = api
    res = client.get("/api/research/stability/runs")
    assert res.status_code == 200
    data = _json(res)
    assert isinstance(data, list)
    assert len(data) == 0


def test_stability_status_idle(api):
    client, _ = api
    res = client.get("/api/research/stability/status")
    assert res.status_code == 200
    data = _json(res)
    assert "status" in data
    assert "progress_pct" in data
    assert data["status"].upper() == "IDLE"


def test_walkforward_status_idle(api):
    client, _ = api
    res = client.get("/api/research/walkforward/status")
    assert res.status_code == 200
    data = _json(res)
    assert "status" in data
    assert "progress_pct" in data
    assert data["status"].upper() == "IDLE"


def test_stability_end_to_end_api(api):
    client, con = api

    # 1. Run a small combination search first so we have candidates
    search_cfg = SearchConfig(
        target_r=2.0,
        discovery_end="2018-12-31",
        max_depth=2,
        min_total=30,
        min_decided=30,
        min_retained_pct=1.0,
        top_k=5,
    )
    search_res = run_search(con, search_cfg, persist=True)
    combo_run_id = search_res["run_id"]

    # 2. Run stability audit synchronously via run_stability_audit
    stab_cfg = StabilityConfig(
        source_run_id=combo_run_id,
        scope="confirmation",
        annual=True,
        rolling_2y=True,
        rolling_3y=True,
        parent_comparison=True,
    )
    stab_res = run_stability_audit(con, stab_cfg, persist=True)
    stab_run_id = stab_res["stability_run_id"]

    # 3. Test GET /api/research/stability/runs
    res = client.get("/api/research/stability/runs")
    assert res.status_code == 200
    data = _json(res)
    assert len(data) == 1
    assert data[0]["stability_run_id"] == stab_run_id
    assert data[0]["candidate_count"] > 0

    # 4. Test GET /api/research/stability/runs/<stab_run_id>
    res = client.get(f"/api/research/stability/runs/{stab_run_id}")
    assert res.status_code == 200
    data = _json(res)
    assert data["stability_run_id"] == stab_run_id
    assert len(data["candidates"]) > 0
    candidate_id = data["candidates"][0]["candidate_id"]

    # 5. Test GET /api/research/stability/runs/<stab_run_id>/candidate/<candidate_id>
    res = client.get(f"/api/research/stability/runs/{stab_run_id}/candidate/{candidate_id}")
    assert res.status_code == 200
    cand_data = _json(res)
    assert cand_data["summary"]["candidate_id"] == candidate_id
    assert "summary" in cand_data
    assert "yearly" in cand_data
    assert len(cand_data["yearly"]) > 0
    assert "rolling" in cand_data
    assert "sample_flag" in cand_data["yearly"][0]
    assert "period_type" in cand_data["yearly"][0]
