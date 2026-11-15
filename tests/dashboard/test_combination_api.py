"""Flask API for Combination Research, and loading candidates into the Results Explorer.

Runs against a synthetic in-memory research database (tests/combination_fixtures.py),
so it never touches data/research.duckdb and never replays anything.
"""

from __future__ import annotations

import pytest

import src.dashboard.app as dashboard_app
from src.research import combination_config as defaults
from src.research.combination_matrix import ROW_ORDER
from src.replay.slicing import population_query

SMALL = {"discovery_end": "2018-12-31", "min_total": 30, "min_decided": 30, "min_retained_pct": 1.0, "top_k": 10}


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
    assert "NaN" not in text and "Infinity" not in text  # browsers reject non-standard JSON
    return response.get_json()


def test_overview_lists_targets_defaults_and_runs(api):
    client, con = api
    data = _json(client.get("/api/research/combinations"))
    assert data["runs"] == []
    assert data["dataset"] == {"id": "canonical_setups", "label": "Canonical Setup Dataset"}
    assert data["datasets"] == [data["dataset"]]
    assert data["available_targets"] == [{"target_r": 2.0, "setups": con.execute("SELECT count(*) FROM setups").fetchone()[0]}]
    assert data["defaults"]["discovery_end"] == defaults.DEFAULT_DISCOVERY_END
    assert data["defaults"]["min_decided"] == defaults.DEFAULT_MIN_DECIDED
    assert data["defaults"]["max_supported_depth"] == 3


def test_estimate_reports_plan_without_storing(api):
    client, con = api
    res = client.post("/api/research/combinations/estimate", json={"target_r": 2.0, **SMALL})
    data = _json(res)
    assert res.status_code == 200
    assert data["split"]["discovery_end"] == "2018-12-31"
    assert data["loaded_setups"] == con.execute("SELECT count(*) FROM setups").fetchone()[0]
    assert data["total_candidates"] == sum(d["after_pruning"] for d in data["search_space"])
    assert data["constraints"] == {"min_total": 30, "min_decided": 30, "min_retained_pct": 1.0}
    assert data["dataset"]["id"] == "canonical_setups"
    tables = {t[0] for t in con.execute("SHOW TABLES").fetchall()}
    assert "combination_runs" not in tables


@pytest.mark.parametrize(
    "body, message",
    [
        ({"target_r": 3.0}, "Evaluate all setups for this target first"),
        ({"max_depth": 4}, "max_depth"),
        ({"discovery_end": "2030-01-01"}, "No confirmation setups"),
        ({"min_decided": "abc"}, "min_decided"),
        ({"dataset_id": "unknown_population"}, "Unsupported research dataset"),
    ],
)
def test_estimate_and_run_reject_bad_requests(api, body, message):
    client, _ = api
    for url in ("/api/research/combinations/estimate", "/api/research/combinations/run"):
        res = client.post(url, json=body)
        assert res.status_code == 400 and message in res.get_json()["error"]


def test_run_detail_and_candidates(api):
    client, _ = api
    res = client.post("/api/research/combinations/run", json={"target_r": 2.0, **SMALL})
    run = _json(res)
    assert res.status_code == 200 and run["already_existed"] is False
    assert run["candidates_evaluated"] > run["eligible_candidates"] > run["pareto_candidates"] > 0

    again = _json(client.post("/api/research/combinations/run", json={"target_r": 2.0, **SMALL}))
    assert again["already_existed"] is True and again["run_id"] == run["run_id"]
    assert [r["run_id"] for r in _json(client.get("/api/research/combinations"))["runs"]] == [run["run_id"]]

    detail = _json(client.get(f"/api/research/combinations/runs/{run['run_id']}"))
    assert detail["dataset_id"] == "canonical_setups"
    assert len(detail["predicates"]) == detail["predicate_count"]
    assert detail["period_filters"]["discovery"] == [{"field": "session_date", "operator": "<=", "value": "2018-12-31"}]
    assert detail["period_filters"]["confirmation"] == [{"field": "session_date", "operator": ">=", "value": "2019-01-01"}]
    assert detail["discovery_baseline"]["total"] == detail["discovery_setups"]
    assert client.get("/api/research/combinations/runs/CR-missing").status_code == 404

    base = f"/api/research/combinations/runs/{run['run_id']}/candidates"
    confirmed = _json(client.get(base))
    assert confirmed["view"] == "confirmation" and confirmed["matching"] == run["confirmation_candidates"]
    exp = [r["discovery_expectancy_r"] for r in confirmed["rows"]]
    assert exp == sorted(exp, reverse=True)
    assert all(r["confirmation_evaluated"] and r["confirmation_total"] is not None for r in confirmed["rows"])

    pareto = _json(client.get(f"{base}?view=pareto&sort=discovery_decided&order=asc"))
    assert pareto["matching"] == run["pareto_candidates"] and all(r["is_pareto"] for r in pareto["rows"])
    decided = [r["discovery_decided"] for r in pareto["rows"]]
    assert decided == sorted(decided)

    eligible = _json(client.get(f"{base}?view=eligible&limit=7"))
    assert eligible["matching"] == run["eligible_candidates"] and len(eligible["rows"]) == 7

    assert client.get(f"{base}?sort=filter_description").status_code == 400
    assert client.get(f"{base}?view=bogus").status_code == 400
    assert client.get("/api/research/combinations/runs/CR-missing/candidates").status_code == 404


def test_loaded_candidate_reproduces_its_numbers_in_the_results_explorer(api):
    """What the Load button does: candidate filters (+ period filter) -> /api/analysis/slice."""
    client, _ = api
    run = _json(client.post("/api/research/combinations/run", json={"target_r": 2.0, **SMALL}))
    detail = _json(client.get(f"/api/research/combinations/runs/{run['run_id']}"))
    rows = _json(client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates"))["rows"]
    assert rows
    for row in rows[:10]:
        for period in ("discovery", "confirmation"):
            filters = row["filters"] + detail["period_filters"][period]
            sliced = _json(client.post("/api/analysis/slice", json={"target_r": 2.0, "filters": filters}))["filtered"]
            for key in ("total", "wins", "losses", "ambiguous", "no_exit", "invalid_at_entry", "no_data", "decided"):
                assert sliced[key] == row[f"{period}_{key}"], (row["filter_description"], period, key)
            assert sliced["expectancy_r"] == pytest.approx(row[f"{period}_expectancy_r"], rel=1e-12)
        full = _json(client.post("/api/analysis/slice", json={"target_r": 2.0, "filters": row["filters"]}))
        assert full["filter_id"] == row["filter_id"]  # Explorer "Filter ID" == candidate filter_id
        assert full["filter_description"] == row["filter_description"]
        assert full["filtered"]["total"] == row["discovery_total"] + row["confirmation_total"]


def test_navigator_lists_exactly_the_explorer_population(api):
    client, con = api
    filters = [{"field": "setup_sequence", "operator": "=", "value": 1},
               {"field": "range_60m_ticks", "operator": ">=", "value": 4},
               {"field": "session_date", "operator": "between", "value": ["2017-01-01", "2018-06-30"]}]
    listed = _json(client.post("/api/analysis/slice/setups", json={"target_r": 2.0, "filters": filters}))
    sliced = _json(client.post("/api/analysis/slice", json={"target_r": 2.0, "filters": filters}))
    assert listed["count"] == sliced["filtered"]["total"] > 0
    sql, params = population_query("s.setup_id", 2.0, filters, order_by=ROW_ORDER)
    assert {s["setup_id"] for s in listed["setups"]} == {r[0] for r in con.execute(sql, params).fetchall()}
    sweeps = [s["signal_ts"] for s in listed["setups"]]
    assert sweeps == sorted(sweeps)
    assert all("2017-01-01" <= s["session_date"] <= "2018-06-30" for s in listed["setups"])

    bad = client.post("/api/analysis/slice/setups", json={"target_r": 2.0, "filters": [{"field": "nope"}]})
    assert bad.status_code == 400


def test_every_sortable_table_header_is_accepted(api):
    import re
    from pathlib import Path

    client, _ = api
    run = _json(client.post("/api/research/combinations/run", json={"target_r": 2.0, **SMALL}))
    template = Path(dashboard_app.__file__).parent / "templates" / "research" / "run.html"
    section = template.read_text(encoding="utf-8").split("id='research-candidate-table'")[1].split("</thead>")[0]
    keys = set(re.findall(r"data-sort=['\"]([a-z_]+)['\"]", section))
    assert {"depth", "discovery_expectancy_r", "confirmation_expectancy_r", "is_pareto"} <= keys
    for key in keys:
        for order in ("desc", "asc"):
            res = client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates"
                             f"?view=confirmation&sort={key}&order={order}")
            assert res.status_code == 200, (key, res.get_json())
            values = [r[key] for r in _json(res)["rows"] if r[key] is not None]
            assert values == sorted(values, reverse=order == "desc"), key


def test_run_timestamps_are_utc_and_numeric_strings_accepted(api):
    client, con = api
    con.execute("SET TimeZone = 'Asia/Singapore'")  # the reader must not depend on the session zone
    run = _json(client.post("/api/research/combinations/run",
                            json={"target_r": "2", **SMALL, "max_depth": "2.0", "min_decided": "30"}))
    assert run["max_depth"] == 2 and run["min_decided"] == 30
    assert run["created_at"].endswith("+00:00")
    assert _json(client.get("/api/research/combinations"))["runs"][0]["created_at"].endswith("+00:00")


def test_session_date_filter_is_validated(api):
    client, _ = api
    for value, op in ((["2019-01-01", "2018-01-01"], "between"), ("01/02/2018", ">="), ("2018-02-30", "<=")):
        res = client.post("/api/analysis/slice", json={"target_r": 2.0,
                                                       "filters": [{"field": "session_date", "operator": op,
                                                                    "value": value}]})
        assert res.status_code == 400
    ok = _json(client.post("/api/analysis/slice", json={
        "target_r": 2.0, "filters": [{"field": "session_date", "operator": "<=", "value": "2018-12-31"}]}))
    assert ok["filter_description"] == "Session date ≤ 2018-12-31"


def test_start_paths_api(api):
    client, con = api
    # Path simulation intentionally reads an independent market-session calendar;
    # replace the fixture's bar-access tripwire with isolated daily timestamps.
    con.execute("DROP VIEW bars_1m")
    con.execute(
        "CREATE TABLE bars_1m AS SELECT gs AS ts_event FROM "
        "generate_series(TIMESTAMPTZ '2012-01-01 23:00:00+00', "
        "TIMESTAMPTZ '2022-12-31 23:00:00+00', INTERVAL 1 DAY) AS t(gs)"
    )
    run = _json(client.post("/api/research/combinations/run", json={"target_r": 2.0, **SMALL, "max_depth": 1}))
    cands = _json(client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates"))["rows"]
    assert len(cands) > 0
    cand_id = cands[0]["candidate_id"]

    # Test valid simulation
    res = client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates/{cand_id}/start-paths?horizon_trades=25&paths=25")
    assert res.status_code == 200
    data = _json(res)
    assert data["candidate_id"] == cand_id
    assert data["window_days"] == 30 and data["horizon_trades"] == 30
    if data["has_sufficient_history"]:
        assert data["summary"] is not None
        assert data["summary"]["total_valid_start_paths"] > 0
        assert len(data["representative_paths"]) > 0
        assert len(data["terminal_r_distribution"]) == 6
        assert len(data["paths"]) == data["selected_start_count"] == 25

    # The retired horizon parameter remains load-compatible but never changes the fixed window.
    res_old = client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates/{cand_id}/start-paths?horizon_trades=99999&paths=1")
    assert res_old.status_code == 200
    assert _json(res_old)["window_days"] == 30
