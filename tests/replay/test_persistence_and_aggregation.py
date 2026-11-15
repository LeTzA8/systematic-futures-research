"""Unit tests for Fixed-R aggregation and DuckDB persistence."""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from src.replay.fixed_r import FixedROutcome
from src.replay.results import (
    FixedRSummary,
    init_results_table,
    load_results,
    save_results,
    summarize_fixed_r,
)


def _make_dummy_outcome(setup_id: str, outcome: str, target_r: float = 2.0) -> FixedROutcome:
    return FixedROutcome(
        setup_id=setup_id,
        policy_name="FixedR",
        target_r=target_r,
        execution_model_version="v1",
        resolution="1m",
        side="buy",
        instrument="NQ",
        signal_entry_reference=100.0,
        order_creation_ts=pd.Timestamp("2026-02-06 14:30:00+00:00"),
        fill_time=pd.Timestamp("2026-02-06 14:30:00+00:00"),
        fill_price=100.0,
        structural_stop_price=95.0,
        risk_points=5.0,
        risk_ticks=20,
        target_distance_ticks=int(20 * target_r),
        effective_target_r=target_r,
        target_price=100.0 + 5.0 * target_r,
        outcome=outcome,
        exit_time=pd.Timestamp("2026-02-06 14:35:00+00:00") if outcome in ("WIN", "LOSS", "AMBIGUOUS") else None,
        exit_price=110.0 if outcome == "WIN" else (95.0 if outcome == "LOSS" else None),
        exit_reason="TARGET" if outcome == "WIN" else ("STOP" if outcome == "LOSS" else outcome),
        bars_examined=5,
    )


def test_aggregation_strict_decided_win_rate():
    """Verify win rate is computed strictly as wins / (wins + losses).
    
    Given 6 WIN, 4 LOSS, 2 AMBIGUOUS, 1 NO_EXIT:
      wins = 6
      losses = 4
      decided = 10
      win_rate = 6 / 10 = 60.0% (not 6 / 13 = 46.15%).
    """
    outcomes = (
        [_make_dummy_outcome(f"W-{i}", "WIN") for i in range(6)]
        + [_make_dummy_outcome(f"L-{i}", "LOSS") for i in range(4)]
        + [_make_dummy_outcome(f"A-{i}", "AMBIGUOUS") for i in range(2)]
        + [_make_dummy_outcome(f"N-{i}", "NO_EXIT") for i in range(1)]
    )

    summary = summarize_fixed_r(outcomes)

    assert summary.total_evaluated == 13
    assert summary.wins == 6
    assert summary.losses == 4
    assert summary.ambiguous == 2
    assert summary.no_exit == 1
    assert summary.decided_trades == 10
    assert summary.win_rate == pytest.approx(0.60)
    assert summary.ambiguous_rate == pytest.approx(2 / 13)


def test_persistence_in_memory_duckdb():
    """Verify writing, upserting, and loading outcomes in DuckDB."""
    con = duckdb.connect(":memory:")
    init_results_table(con)

    outcomes_2r = [
        _make_dummy_outcome("SETUP-001", "WIN", target_r=2.0),
        _make_dummy_outcome("SETUP-002", "LOSS", target_r=2.0),
    ]
    save_results(con, outcomes_2r)

    # Verify rows written
    df_2r = load_results(con, target_r=2.0)
    assert len(df_2r) == 2
    assert set(df_2r["setup_id"]) == {"SETUP-001", "SETUP-002"}

    # Add outcomes with target_r = 1.0 (must not overwrite 2.0)
    outcomes_1r = [
        _make_dummy_outcome("SETUP-001", "WIN", target_r=1.0),
        _make_dummy_outcome("SETUP-002", "WIN", target_r=1.0),
        _make_dummy_outcome("SETUP-003", "LOSS", target_r=1.0),
    ]
    save_results(con, outcomes_1r)

    df_2r_again = load_results(con, target_r=2.0)
    df_1r = load_results(con, target_r=1.0)
    assert len(df_2r_again) == 2
    assert len(df_1r) == 3

    # Rerunning same policy on SETUP-001 with different outcome upserts deterministically
    updated_outcomes_2r = [
        _make_dummy_outcome("SETUP-001", "LOSS", target_r=2.0),
    ]
    save_results(con, updated_outcomes_2r)

    df_2r_updated = load_results(con, target_r=2.0)
    assert len(df_2r_updated) == 2
    setup_1 = df_2r_updated[df_2r_updated["setup_id"] == "SETUP-001"].iloc[0]
    assert setup_1["outcome"] == "LOSS"
