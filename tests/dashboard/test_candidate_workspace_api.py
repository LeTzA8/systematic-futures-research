"""Backend contracts behind the Candidate Workspace.

These run on the synthetic research database (tests/combination_fixtures.py).
"""

from __future__ import annotations

from urllib.parse import urlencode

import duckdb
import pytest

import src.dashboard.app as dashboard_app
from src.research import combination_store as store
from src.research.path_simulator import simulate_candidate_start_paths

SMALL = {"discovery_end": "2018-12-31", "min_total": 30, "min_decided": 30, "min_retained_pct": 1.0, "top_k": 10}
COUNTS = ("total", "wins", "losses", "ambiguous", "no_exit", "invalid_at_entry", "no_data", "decided")


def _json(response):
    text = response.get_data(as_text=True)
    assert "NaN" not in text and "Infinity" not in text
    return response.get_json()


@pytest.fixture
def api(combination_rows, combination_db, no_replay, monkeypatch):
    con = combination_db(combination_rows)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        run = _json(client.post("/api/research/combinations/run", json={"target_r": 2.0, **SMALL}))
        yield client, con, run


def _confirmed(client, run_id):
    return _json(client.get(f"/api/research/combinations/runs/{run_id}/candidates"))["rows"]


def test_candidate_detail_carries_the_stored_run_baselines(api):
    client, _, run = api
    detail = _json(client.get(f"/api/research/combinations/runs/{run['run_id']}"))
    row = _confirmed(client, run["run_id"])[0]
    candidate = _json(client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates/{row['candidate_id']}"))
    assert candidate["direction_mode"] == "original" and candidate["break_even_trigger_r"] is None
    assert candidate["discovery_baseline"] == detail["discovery_baseline"]
    assert candidate["confirmation_baseline"] == detail["confirmation_baseline"]
    for period in ("discovery", "confirmation"):
        assert candidate[f"{period}_expectancy_delta_r"] == pytest.approx(
            candidate[f"{period}_expectancy_r"] - candidate[f"{period}_baseline"]["expectancy_r"], rel=1e-12)
        for key in COUNTS:
            assert candidate[f"{period}_{key}"] == row[f"{period}_{key}"]


def test_run_detail_exposes_exact_period_filters(api):
    client, _, run = api
    detail = _json(client.get(f"/api/research/combinations/runs/{run['run_id']}"))
    exact = detail["exact_period_filters"]
    assert exact["all"] == []
    assert exact["discovery"] == [{"field": "session_date", "operator": "between",
                                   "value": [detail["discovery_start"], detail["discovery_end"]]}]
    assert exact["confirmation"] == [{"field": "session_date", "operator": "between",
                                      "value": [detail["confirmation_start"], detail["confirmation_end"]]}]
    # The open-ended splits used by the classic Load button are unchanged.
    assert detail["period_filters"]["confirmation"] == [{"field": "session_date", "operator": ">=", "value": detail["confirmation_start"]}]


def test_population_defaults_to_confirmation_and_matches_the_frozen_candidate(api):
    client, _, run = api
    run_id = run["run_id"]
    rows = _confirmed(client, run_id)
    assert rows
    for row in rows[:8]:
        base = f"/api/research/combinations/runs/{run_id}/candidates/{row['candidate_id']}/population"
        default = _json(client.get(base))
        assert default["period"] == "confirmation"
        assert default["target_r"] == pytest.approx(float(run["target_r"]))
        assert default["lens_support"] == {"direction": True, "break_even": False}
        assert default["break_even_trigger_r"] is None
        assert default["candidate_filters"] == row["filters"]
        for period in ("discovery", "confirmation"):
            data = default if period == "confirmation" else _json(client.get(f"{base}?period={period}"))
            for key in COUNTS:
                assert data["matched"][key] == row[f"{period}_{key}"], (row["candidate_id"], period, key)
            assert data["matched"]["expectancy_r"] == pytest.approx(row[f"{period}_expectancy_r"], rel=1e-12)
            assert data["comparison"]["expectancy_delta_r"] == pytest.approx(row[f"{period}_expectancy_delta_r"], rel=1e-12)
            assert data["comparison"]["retained_pct"] == pytest.approx(row[f"{period}_retained_pct"], rel=1e-12)
            assert data["filters"] == row["filters"] + data["period_filters"]
        everything = _json(client.get(f"{base}?period=all"))
        assert everything["period_filters"] == []
        assert everything["matched"]["total"] == row["discovery_total"] + row["confirmation_total"]


def test_population_rejects_break_even_and_bad_requests(api):
    client, _, run = api
    run_id = run["run_id"]
    cid = _confirmed(client, run_id)[0]["candidate_id"]
    base = f"/api/research/combinations/runs/{run_id}/candidates/{cid}/population"
    refused = client.get(f"{base}?break_even_trigger_r=1.0")
    assert refused.status_code == 400 and "not supported" in refused.get_json()["error"]
    assert client.get(f"{base}?break_even_trigger_r=off").status_code == 200
    assert client.get(f"{base}?period=later").status_code == 400
    assert client.get(f"{base}?direction_mode=sideways").status_code == 400
    assert client.get(f"/api/research/combinations/runs/{run_id}/candidates/C-missing/population").status_code == 404
    assert client.get(f"/api/research/combinations/runs/CR-missing/candidates/{cid}/population").status_code == 404


@pytest.mark.parametrize("paths", ["all", 25])
def test_start_paths_endpoint_used_by_the_paths_tab_matches_the_simulator(api, paths):
    client, con, run = api
    run_id = run["run_id"]
    cid = _confirmed(client, run_id)[0]["candidate_id"]
    # Path simulation reads an independent market-session calendar; replace the
    # fixture's bar-access tripwire with isolated daily timestamps.
    con.execute("DROP VIEW bars_1m")
    con.execute(
        "CREATE TABLE bars_1m AS SELECT gs AS ts_event FROM "
        "generate_series(TIMESTAMPTZ '2012-01-01 23:00:00+00', "
        "TIMESTAMPTZ '2022-12-31 23:00:00+00', INTERVAL 1 DAY) AS t(gs)"
    )
    requested = None if paths == "all" else paths
    for period in ("confirmation", "all"):
        query = urlencode({"paths": paths, "period_scope": period, "direction_mode": "original"})
        served = _json(client.get(f"/api/research/combinations/runs/{run_id}/candidates/{cid}/start-paths?{query}"))
        direct = simulate_candidate_start_paths(con, run_id=run_id, candidate_id=cid, period_scope=period,
                                                requested_paths=requested).to_dict()
        assert served == direct
        assert served["window_days"] == 30
