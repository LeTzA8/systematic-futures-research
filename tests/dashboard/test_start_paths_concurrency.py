"""Candidate-page path requests overlap; they must never conflict on the shared DuckDB catalog.

``test_flow_overview_new_research_run_candidate_paths_setup`` failed intermittently with HTTP 500: the candidate page
fires several ``/start-paths`` (and ``/prop-paths``) requests at once, each ran ``CREATE OR REPLACE VIEW
v_all_execution_outcomes`` on a cursor of the dashboard's single shared connection, and two overlapping replacements
aborted one request with "Catalog write-write conflict on alter".

Everything here runs the real Flask routes against the synthetic combination database.  Overlap is forced with
``tests/duckdb_race.py`` (the first request to run the view DDL keeps its transaction open until the others have tried
the same statement), so code that issues the DDL concurrently fails every run.
"""

from __future__ import annotations

import http.client
import json
import threading
from urllib.parse import urlencode

import pytest
from werkzeug.serving import make_server

import src.dashboard.app as dashboard_app
from tests.duckdb_race import DDL_STATEMENT, CollisionProbe, ProbedConnection, run_concurrently

VIEW = "v_all_execution_outcomes"
SMALL = {"discovery_end": "2018-12-31", "min_total": 30, "min_decided": 30, "min_retained_pct": 1.0, "top_k": 10}
LENSES = (
    {"period": "all", "penalty_profile": "zero"},
    {"period": "confirmation", "penalty_profile": "zero"},
    {"period": "all", "penalty_profile": "moderate"},
    {"period": "confirmation", "penalty_profile": "moderate"},
)


def _json(response):
    assert response.status_code == 200, response.get_data(as_text=True)
    return response.get_json()


@pytest.fixture
def paths_env(combination_rows, combination_db, no_replay, monkeypatch):
    """(real connection, candidate base URL).  The candidate run is created before any probing starts."""
    from tests.combination_fixtures import add_original_penalty_results, prepare_simulation_db

    con = combination_db(combination_rows)
    prepare_simulation_db(con)
    add_original_penalty_results(con, "moderate")
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        run = _json(client.post("/api/research/combinations/run", json={"target_r": 2.0, **SMALL}))
        cid = _json(client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates"))["rows"][0]["candidate_id"]
    return con, f"/api/research/combinations/runs/{run['run_id']}/candidates/{cid}"


def _probe_requests(monkeypatch, con, **kwargs) -> CollisionProbe:
    probe = CollisionProbe(**kwargs)
    monkeypatch.setattr(dashboard_app, "_db_con", ProbedConnection(con, probe))
    return probe


def _view_sql(con):
    row = con.execute("SELECT sql FROM duckdb_views() WHERE view_name = ? AND NOT internal", [VIEW]).fetchone()
    return row[0] if row else None


def _get(path, **params):
    """One request from its own thread, with its own client (clients are not shared between threads)."""
    def request():
        with dashboard_app.app.test_client() as client:
            response = client.get(f"{path}?{urlencode(params)}")
            return response.status_code, response.get_data(as_text=True)
    return request


def _serial_reference(base, lenses=LENSES):
    """The payloads of the same requests issued one after another."""
    reference = []
    with dashboard_app.app.test_client() as client:
        for lens in lenses:
            response = client.get(f"{base}/start-paths?{urlencode(lens)}")
            reference.append((response.status_code, response.get_data(as_text=True)))
    return reference


def _assert_all_ok(outcomes):
    errors = [e for _, e in outcomes if e is not None]
    assert errors == [], errors
    statuses = [result[0] for result, _ in outcomes]
    assert set(statuses) == {200}, [(s, r[1][:300]) for (r, _), s in zip(outcomes, statuses) if s != 200]


# ---------------------------------------------------------------------------
# Two simultaneous requests
# ---------------------------------------------------------------------------


def test_two_simultaneous_start_paths_requests_when_the_view_is_missing(paths_env, monkeypatch):
    con, base = paths_env
    con.execute(f"DROP VIEW IF EXISTS {VIEW}")
    reference = _serial_reference(base, LENSES[:2])
    con.execute(f"DROP VIEW IF EXISTS {VIEW}")
    probe = _probe_requests(monkeypatch, con, parties=2, hold_seconds=0.5)

    outcomes = run_concurrently([_get(f"{base}/start-paths", **lens) for lens in LENSES[:2]])

    _assert_all_ok(outcomes)
    assert probe.conflicts == []
    assert probe.attempts == 1, "exactly one request creates the view; the other finds it in place"
    assert [result for result, _ in outcomes] == reference
    assert _view_sql(con) is not None


def test_two_simultaneous_start_paths_requests_when_the_view_exists(paths_env, monkeypatch):
    con, base = paths_env
    reference = _serial_reference(base, LENSES[:2])
    assert _view_sql(con) is not None
    probe = _probe_requests(monkeypatch, con, parties=2, hold_seconds=0.3)

    outcomes = run_concurrently([_get(f"{base}/start-paths", **lens) for lens in LENSES[:2]])

    _assert_all_ok(outcomes)
    assert probe.attempts == 0 and probe.conflicts == []
    assert [result for result, _ in outcomes] == reference


# ---------------------------------------------------------------------------
# What the candidate page does: several overlapping path requests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("view_state", ["missing", "present"])
def test_candidate_page_burst_of_start_paths_and_prop_paths_requests(paths_env, monkeypatch, view_state):
    con, base = paths_env
    reference = _serial_reference(base)
    if view_state == "missing":
        con.execute(f"DROP VIEW IF EXISTS {VIEW}")
    probe = _probe_requests(monkeypatch, con, parties=8, hold_seconds=0.5)

    requests = [_get(f"{base}/start-paths", **lens) for lens in LENSES]
    requests += [_get(f"{base}/prop-paths", period_scope=lens["period"], penalty_profile=lens["penalty_profile"])
                 for lens in LENSES]
    outcomes = run_concurrently(requests)

    _assert_all_ok(outcomes)
    assert probe.conflicts == []
    assert probe.attempts == (1 if view_state == "missing" else 0)
    # Start-paths answers are exactly what the same requests return one at a time.
    assert [result for result, _ in outcomes[:len(LENSES)]] == reference


def test_repeated_bursts_return_stable_results(paths_env, monkeypatch):
    con, base = paths_env
    reference = _serial_reference(base)
    probe = _probe_requests(monkeypatch, con, parties=len(LENSES), hold_seconds=0.05)
    for round_ in range(4):
        if round_ % 2 == 0:
            con.execute(f"DROP VIEW IF EXISTS {VIEW}")
        outcomes = run_concurrently([_get(f"{base}/start-paths", **lens) for lens in LENSES])
        _assert_all_ok(outcomes)
        assert [result for result, _ in outcomes] == reference
    assert probe.conflicts == []


# ---------------------------------------------------------------------------
# Ordinary GET requests do not write to the catalog
# ---------------------------------------------------------------------------


def _catalog(con):
    relations = con.execute("SELECT table_name, table_type FROM information_schema.tables ORDER BY 1").fetchall()
    return relations, _view_sql(con)


def test_a_get_on_an_initialised_database_does_not_touch_the_catalog(paths_env, monkeypatch):
    con, base = paths_env
    _serial_reference(base, LENSES[:1])                     # warm: the first request may legitimately create the view
    before = _catalog(con)
    probe = _probe_requests(monkeypatch, con)

    with dashboard_app.app.test_client() as client:
        for lens in LENSES:
            _json(client.get(f"{base}/start-paths?{urlencode(lens)}"))
            _json(client.get(f"{base}/prop-paths?{urlencode({'period_scope': lens['period'], 'penalty_profile': lens['penalty_profile']})}"))

    replaced = [s for s in probe.statements if "CREATE OR REPLACE VIEW v_all_execution_outcomes" in s]
    assert replaced == [], "a read replaced the unified execution view"
    # Other stores still issue idempotent ``CREATE TABLE IF NOT EXISTS`` on every request (no-ops on existing tables);
    # only this view's replacement was the conflicting write, and no catalog entry may have changed.
    assert _catalog(con) == before


def test_request_leaves_the_shared_connection_outside_any_transaction(paths_env, monkeypatch):
    con, base = paths_env
    con.execute(f"DROP VIEW IF EXISTS {VIEW}")
    _probe_requests(monkeypatch, con, parties=1, hold_seconds=0.0)
    with dashboard_app.app.test_client() as client:
        _json(client.get(f"{base}/start-paths?{urlencode(LENSES[0])}"))
    cursor = con.cursor()
    cursor.execute("BEGIN TRANSACTION")                     # raises if a request leaked an open transaction
    cursor.execute("ROLLBACK")


# ---------------------------------------------------------------------------
# A failing initialisation is an error response, never an empty candidate list
# ---------------------------------------------------------------------------


def test_initialisation_failure_returns_an_error_then_the_next_request_succeeds(paths_env, monkeypatch):
    con, base = paths_env
    con.execute(f"DROP VIEW IF EXISTS {VIEW}")
    probe = CollisionProbe(hold_seconds=0.0)
    failed = {"done": False}

    class FailOnce(ProbedConnection):
        def cursor(self):
            cursor = super().cursor()
            real_execute = cursor.execute

            def execute(query, *args, **kwargs):
                if probe.pattern.search(query) and not failed["done"]:
                    failed["done"] = True
                    raise RuntimeError("injected view failure")
                return real_execute(query, *args, **kwargs)

            cursor.execute = execute
            return cursor

    monkeypatch.setattr(dashboard_app, "_db_con", FailOnce(con, probe))
    with dashboard_app.app.test_client() as client:
        first = client.get(f"{base}/start-paths?{urlencode(LENSES[0])}")
        assert first.status_code == 500 and "injected view failure" in first.get_json()["error"]
        second = client.get(f"{base}/start-paths?{urlencode(LENSES[0])}")
        assert second.status_code == 200 and second.get_json()["paths"]
    assert _view_sql(con) is not None


# ---------------------------------------------------------------------------
# Threaded server lifecycle (the shape of the real dashboard process)
# ---------------------------------------------------------------------------


def test_threaded_server_answers_overlapping_requests_and_shuts_down_cleanly(paths_env, monkeypatch):
    con, base = paths_env
    reference = [json.loads(body) for _, body in _serial_reference(base)]
    con.execute(f"DROP VIEW IF EXISTS {VIEW}")
    probe = _probe_requests(monkeypatch, con, parties=len(LENSES), hold_seconds=0.5)
    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    port = server.server_port

    def fetch(lens):
        def request():
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
            try:
                connection.request("GET", f"{base}/start-paths?{urlencode(lens)}")
                response = connection.getresponse()
                return response.status, json.loads(response.read())
            finally:
                connection.close()
        return request

    try:
        outcomes = run_concurrently([fetch(lens) for lens in LENSES])
    finally:
        server.shutdown()
        server.server_close()
        serving.join(10)

    assert not serving.is_alive(), "server thread did not stop"
    assert [e for _, e in outcomes if e is not None] == []
    assert [result[0] for result, _ in outcomes] == [200] * len(LENSES)
    assert [result[1] for result, _ in outcomes] == reference
    assert probe.conflicts == [] and probe.attempts == 1
    lingering = [t for t in threading.enumerate() if t.name.startswith("Thread-") and t.is_alive() and t is not serving
                 and t.daemon is False]
    assert lingering == [], "request threads outlived the server"
