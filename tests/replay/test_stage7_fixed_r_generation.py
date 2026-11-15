"""Tests for Stage 7 Fixed-R Generation Replay Manager and Status Tracking."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pytest

import src.dashboard.app as dashboard_app
from src.replay.fixed_r_runner import FixedRReplayBusyError, FixedRReplayConfig, FixedRReplayManager
from src.replay.results import fixed_r_results_cache_status, init_results_table


@pytest.fixture
def isolated_db(tmp_path):
    db_file = str(tmp_path / "test_fixed_r.duckdb")
    con = duckdb.connect(db_file)
    init_results_table(con)
    # Create setups table with a few dummy setups
    con.execute(
        """
        CREATE TABLE setups (
            setup_id VARCHAR PRIMARY KEY,
            session_date DATE,
            order_creation_ts TIMESTAMP,
            signal_ts TIMESTAMP,
            side VARCHAR,
            instrument VARCHAR,
            entry_reference_price DOUBLE,
            structural_stop_price DOUBLE,
            risk_ticks INTEGER
        );
        """
    )
    con.execute(
        """
        INSERT INTO setups VALUES
        ('S1', '2023-01-02', '2023-01-02 10:00:00', '2023-01-02 09:59:00', 'buy', 'NQ', 15000.0, 14980.0, 80),
        ('S2', '2023-01-03', '2023-01-03 10:00:00', '2023-01-03 09:59:00', 'buy', 'NQ', 15100.0, 15080.0, 80);
        """
    )
    yield con, db_file
    con.close()


def test_fixed_r_results_cache_status(isolated_db):
    con, _ = isolated_db

    # Initially 0 results for target_r=2.5
    status = fixed_r_results_cache_status(con, target_r=2.5, execution_model_version="v1", resolution="1m")
    assert status["total_setups"] == 2
    assert status["cached_results"] == 0
    assert status["is_complete"] is False

    # Insert 1 result (partial cache)
    con.execute(
        """
        INSERT INTO fixed_r_results (
            setup_id, policy_name, target_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            structural_stop_price, outcome, effective_target_r, bars_examined
        ) VALUES (
            'S1', 'fixed_r', 2.5, 'v1', '1m', 'buy', 'NQ', 15000.0,
            '2023-01-02 10:00:00+00', 14980.0, 'WIN', 2.5, 1
        )
        """
    )
    status_partial = fixed_r_results_cache_status(con, target_r=2.5, execution_model_version="v1", resolution="1m")
    assert status_partial["cached_results"] == 1
    assert status_partial["is_complete"] is False

    # Insert remaining result (complete cache)
    con.execute(
        """
        INSERT INTO fixed_r_results (
            setup_id, policy_name, target_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            structural_stop_price, outcome, effective_target_r, bars_examined
        ) VALUES (
            'S2', 'fixed_r', 2.5, 'v1', '1m', 'buy', 'NQ', 15100.0,
            '2023-01-03 10:00:00+00', 15080.0, 'LOSS', 2.5, 1
        )
        """
    )
    status_complete = fixed_r_results_cache_status(con, target_r=2.5, execution_model_version="v1", resolution="1m")
    assert status_complete["cached_results"] == 2
    assert status_complete["is_complete"] is True


def test_manager_detects_already_complete_cached(isolated_db):
    con, db_file = isolated_db
    con.execute(
        """
        INSERT INTO fixed_r_results (
            setup_id, policy_name, target_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            structural_stop_price, outcome, effective_target_r, bars_examined
        ) VALUES
            ('S1', 'fixed_r', 2.0, 'v1', '1m', 'buy', 'NQ', 15000.0, '2023-01-02 10:00:00+00', 14980.0, 'WIN', 2.0, 1),
            ('S2', 'fixed_r', 2.0, 'v1', '1m', 'buy', 'NQ', 15100.0, '2023-01-03 10:00:00+00', 15080.0, 'LOSS', 2.0, 1)
        """
    )

    manager = FixedRReplayManager()
    res = manager.run_sync(FixedRReplayConfig(2.0, "v1", "1m"), con)
    assert res["status"] == "COMPLETE"
    assert res["cached"] is True
    assert res["message"] == "Fixed-R results were already cached."


def test_manager_prevents_duplicate_concurrent_jobs(isolated_db):
    con, db_file = isolated_db
    manager = FixedRReplayManager()

    first = FixedRReplayConfig(3.0)
    manager._begin(first)
    duplicate = manager.start_run(first, db_file)
    assert duplicate["already_running"] is True

    with pytest.raises(FixedRReplayBusyError):
        manager.start_run(FixedRReplayConfig(4.0), db_file)


def test_manager_cancel():
    manager = FixedRReplayManager()
    manager._begin(FixedRReplayConfig(3.0))
    status = manager.cancel_run()
    assert status["success"] is True
    assert manager._cancel_flag.is_set()
    assert "Cancellation requested" in manager.get_status()["message"]


def _insert_complete_cache(con, target_r: float) -> None:
    con.execute(
        """
        INSERT INTO fixed_r_results (
            setup_id, policy_name, target_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            structural_stop_price, outcome, effective_target_r, bars_examined
        ) VALUES
            ('S1', 'fixed_r', ?, 'v1', '1m', 'buy', 'NQ', 15000.0, '2023-01-02 10:00:00+00', 14980.0, 'WIN', ?, 1),
            ('S2', 'fixed_r', ?, 'v1', '1m', 'buy', 'NQ', 15100.0, '2023-01-03 10:00:00+00', 15080.0, 'LOSS', ?, 1)
        """,
        [target_r, target_r, target_r, target_r],
    )


def test_fixed_r_get_is_observational_and_returns_structured_cache_miss(isolated_db, monkeypatch):
    con, _ = isolated_db
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    before = con.execute("SELECT count(*) FROM fixed_r_results").fetchone()[0]

    with dashboard_app.app.test_client() as client:
        response = client.get("/api/replay/fixed-r/S1?target_r=7.25&resolution=1m")
        unknown = client.get("/api/replay/fixed-r/UNKNOWN?target_r=7.25&resolution=1m")

    assert response.status_code == 409
    assert response.get_json() == {
        "available": False,
        "reason": "fixed_r_results_missing",
        "target_r": 7.25,
        "execution_model_version": "v1",
        "resolution": "1m",
        "completed": 0,
        "total": 2,
        "missing": 2,
        "message": "Fixed-R results for target 7.25R have not been generated.",
        "generation_endpoint": "/api/replay/fixed-r/generate",
        "status_endpoint": "/api/replay/fixed-r/status",
    }
    assert unknown.status_code == 404
    assert con.execute("SELECT count(*) FROM fixed_r_results").fetchone()[0] == before


def test_fixed_r_generate_reuses_complete_cache_without_starting_replay(isolated_db, monkeypatch):
    con, _ = isolated_db
    _insert_complete_cache(con, 6.5)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True

    def unexpected_start(*_args, **_kwargs):
        raise AssertionError("a complete cache must not start replay")

    monkeypatch.setattr(
        "src.replay.fixed_r_runner.fixed_r_replay_manager.start_run",
        unexpected_start,
    )
    with dashboard_app.app.test_client() as client:
        response = client.post(
            "/api/replay/fixed-r/generate",
            json={"target_r": 6.5, "execution_model_version": "v1", "resolution": "1m"},
        )
        invalid = client.post("/api/replay/fixed-r/generate", json={"target_r": -1})

    payload = response.get_json()
    assert response.status_code == 200
    assert payload["status"] == "COMPLETE" and payload["cached"] is True
    assert payload["completed"] == payload["total"] == 2
    assert invalid.status_code == 400


def test_setups_reuses_shared_fixed_r_generation_state():
    root = Path(__file__).resolve().parents[2]
    template = (root / "src/dashboard/templates/setups/detail.html").read_text(encoding="utf-8")
    source = (root / "src/dashboard/static/js/pages/setups/detail.js").read_text(encoding="utf-8")

    assert "setup-fixed-r-card" in template
    assert "showFixedRResultsUnavailable" in source
    assert "isFixedRResultsMissing(error.payload)" in source
    assert "onComplete: () => loadReplay(setupId)" in source
