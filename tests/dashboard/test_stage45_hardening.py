"""Focused Stage 4.5 regressions for execution profiles and managed replay safety."""

from __future__ import annotations

from pathlib import Path

import pytest

import src.dashboard.app as dashboard_app
import src.replay.managed_runner as managed_runner
from src.replay.managed_runner import (
    ManagedReplayBusyError,
    ManagedReplayConfig,
    ManagedReplayManager,
)
from src.replay.results import init_managed_results_table, managed_results_cache_status
from src.replay.slippage import get_slippage_profile


SMALL = {
    "discovery_end": "2018-12-31",
    "min_total": 30,
    "min_decided": 30,
    "min_retained_pct": 1.0,
    "top_k": 10,
}


@pytest.fixture
def hardening_api(combination_rows, combination_db, no_replay, monkeypatch):
    con = combination_db(combination_rows)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    managed_runner.managed_replay_manager.reset_for_tests()
    with dashboard_app.app.test_client() as client:
        run = client.post("/api/research/combinations/run", json={"target_r": 2.0, **SMALL}).get_json()
        yield client, con, run
    managed_runner.managed_replay_manager.reset_for_tests()


def _managed_count(con, *, be=1.0, direction="original"):
    if not con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = 'managed_fixed_r_results'"
    ).fetchone()[0]:
        return 0
    return con.execute(
        """SELECT count(*) FROM managed_fixed_r_results
           WHERE target_r = 2.0 AND direction_mode = ? AND break_even_trigger_r = ?
             AND execution_model_version = 'v1' AND resolution = '1m'""",
        [direction, be],
    ).fetchone()[0]


def _populate_managed(con, *, be=1.0, direction="original", limit=None):
    init_managed_results_table(con)
    limit_sql = "" if limit is None else f" LIMIT {int(limit)}"
    con.execute(
        f"""
        INSERT INTO managed_fixed_r_results (
            setup_id, policy_name, target_r, direction_mode, break_even_trigger_r,
            execution_model_version, resolution, side, instrument,
            signal_entry_reference, order_creation_ts, fill_time, fill_price,
            structural_stop_price, be_activation_price, risk_points, risk_ticks,
            target_distance_ticks, effective_target_r, target_price, outcome,
            exit_time, exit_price, exit_reason, bars_examined
        )
        SELECT setup_id, policy_name, target_r, ?, ?, execution_model_version,
               resolution, side, instrument, signal_entry_reference,
               order_creation_ts, fill_time, fill_price, structural_stop_price,
               NULL, risk_points, risk_ticks, target_distance_ticks,
               effective_target_r, target_price, outcome, exit_time, exit_price,
               exit_reason, bars_examined
        FROM fixed_r_results WHERE target_r = 2.0 ORDER BY setup_id{limit_sql}
        """,
        [direction, be],
    )


def _candidate_url(run, candidate_id, *, be=1.0, direction="original"):
    return (
        f"/api/research/combinations/runs/{run['run_id']}/candidates/{candidate_id}"
        f"?direction_mode={direction}&break_even_trigger_r={be}"
    )


def test_profile_catalogue_is_canonical_and_aliases_still_resolve(hardening_api):
    client, _, _ = hardening_api
    profiles = client.get("/api/replay/slippage-profiles").get_json()["profiles"]
    assert [profile["name"] for profile in profiles] == ["zero", "light", "moderate", "heavy", "stress"]
    assert [profile["label"] for profile in profiles] == [
        "Reference / Zero", "Light 1t", "Moderate 2t", "Heavy 4t", "Stress 8t",
    ]
    assert len({profile["name"] for profile in profiles}) == len(profiles)
    for alias, canonical in (("ideal", "zero"), ("stress_4t", "heavy"), ("stress_8t", "stress")):
        assert get_slippage_profile(alias) is get_slippage_profile(canonical)


def test_missing_managed_get_is_structured_read_only_and_partial_is_not_complete(hardening_api):
    client, con, run = hardening_api
    candidate = client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates").get_json()["rows"][0]
    before = {
        table: con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in ("setups", "fixed_r_results", "combination_runs", "combination_results")
    }
    response = client.get(_candidate_url(run, candidate["candidate_id"]))
    assert response.status_code == 409
    payload = response.get_json()
    assert payload["available"] is False
    assert payload["reason"] == "managed_results_missing"
    assert payload["target_r"] == 2.0
    assert payload["direction_mode"] == "original"
    assert payload["break_even_trigger_r"] == 1.0
    assert payload["completed"] == 0 and payload["missing"] == payload["total"] > 0
    assert _managed_count(con) == 0
    assert before == {
        table: con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        for table in before
    }

    _populate_managed(con, limit=1)
    partial = managed_results_cache_status(
        con, target_r=2.0, direction_mode="original", break_even_trigger_r=1.0
    )
    assert partial["available"] is False
    assert partial["completed"] == 1 and partial["missing"] == partial["total"] - 1
    assert client.get(_candidate_url(run, candidate["candidate_id"])).status_code == 409


def test_cached_managed_get_succeeds_normally(hardening_api):
    client, con, run = hardening_api
    candidate = client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates").get_json()["rows"][0]
    _populate_managed(con)
    status = managed_results_cache_status(
        con, target_r=2.0, direction_mode="original", break_even_trigger_r=1.0
    )
    assert status["available"] is True
    response = client.get(_candidate_url(run, candidate["candidate_id"]))
    assert response.status_code == 200
    assert response.get_json()["break_even_trigger_r"] == 1.0


def test_explicit_post_generates_once_persists_full_cache_and_unlocks_get(hardening_api, monkeypatch):
    client, con, run = hardening_api
    candidate = client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates").get_json()["rows"][0]
    calls = []

    def fake_replay(**kwargs):
        calls.append(kwargs)
        _populate_managed(
            kwargs["con"],
            be=kwargs["break_even_trigger_r"],
            direction=kwargs["direction_mode"],
        )
        total = kwargs["con"].execute("SELECT count(*) FROM setups").fetchone()[0]
        kwargs["progress_callback"](total, total)
        return None, []

    monkeypatch.setattr(managed_runner, "run_fixed_r_all_setups", fake_replay)
    request_body = {
        "target_r": 2.0,
        "direction_mode": "original",
        "break_even_trigger_r": 1.0,
        "execution_model_version": "v1",
        "resolution": "1m",
    }
    started = client.post("/api/replay/managed-results/run", json=request_body)
    assert started.status_code == 200
    state = started.get_json()
    assert state["status"] == "COMPLETE" and state["cached"] is False
    expected = con.execute("SELECT count(*) FROM setups").fetchone()[0]
    assert state["completed"] == state["total"] == expected
    assert _managed_count(con) == expected
    assert len(calls) == 1
    assert calls[0]["target_r"] == 2.0
    assert calls[0]["direction_mode"] == "original"
    assert calls[0]["break_even_trigger_r"] == 1.0
    assert calls[0]["resolution"] == "1m"

    cached = client.post("/api/replay/managed-results/run", json=request_body)
    assert cached.status_code == 200
    assert cached.get_json()["cached"] is True
    assert len(calls) == 1
    assert client.get(_candidate_url(run, candidate["candidate_id"])).status_code == 200


def test_managed_replay_duplicate_conflict_and_failure_states(hardening_api, monkeypatch):
    _, con, _ = hardening_api
    config = ManagedReplayConfig.from_mapping({
        "target_r": 2.0, "direction_mode": "original", "break_even_trigger_r": 0.75,
    })
    manager = ManagedReplayManager()
    _, started = manager._begin(config)
    duplicate, duplicate_started = manager._begin(config)
    assert started is True and duplicate_started is False and duplicate["already_running"] is True
    with pytest.raises(ManagedReplayBusyError, match="another configuration"):
        manager._begin(ManagedReplayConfig.from_mapping({
            "target_r": 2.0, "direction_mode": "reverse", "break_even_trigger_r": 0.75,
        }))

    failed = ManagedReplayManager()
    monkeypatch.setattr(managed_runner, "run_fixed_r_all_setups", lambda **kwargs: (_ for _ in ()).throw(RuntimeError("synthetic failure")))
    state = failed.run_sync(config, con)
    assert state["status"] == "FAILED"
    assert "synthetic failure" in state["error"] and "synthetic failure" in state["message"]


def test_stage45_frontends_expose_generation_flow_and_share_total_r_renderer():
    root = Path(__file__).resolve().parents[2]
    renderer = (root / "src/dashboard/static/js/pages/execution-render.js").read_text(encoding="utf-8")
    execution = (root / "src/dashboard/static/js/pages/execution.js").read_text(encoding="utf-8")
    candidate_execution = (root / "src/dashboard/static/js/pages/candidate/execution.js").read_text(encoding="utf-8")
    managed_ui = (root / "src/dashboard/static/js/core/managed-results.js").read_text(encoding="utf-8")
    assert "rValue(scenario.total_r, 2)" in renderer
    assert "scenario.net_total_r" not in renderer
    assert "renderAnalysis(payload)" in execution and "renderAnalysis(payload)" in candidate_execution
    assert "Generate Managed Results" in managed_ui
    assert "/api/replay/managed-results/run" in managed_ui
    assert not (root / "src/dashboard/static/js/dashboard.js").exists()
