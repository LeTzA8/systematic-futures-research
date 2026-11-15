"""Tests for historical start-point path simulator."""

from __future__ import annotations

import duckdb
import numpy as np
import pytest
from datetime import date, timedelta

from src.research.path_simulator import (
    simulate_start_paths,
    simulate_candidate_start_paths,
    PathRecord,
    StartPathSummary,
)


# ---------------------------------------------------------------------------
# Unit tests on pure simulation engine
# ---------------------------------------------------------------------------


def test_1_simple_path_construction():
    """Verify exact sliding window paths for realized R: [+2, -1, +2, -1, -1] with horizon 3."""
    r = [+2.0, -1.0, +2.0, -1.0, -1.0]
    trade_ids = ["T1", "T2", "T3", "T4", "T5"]
    dates = ["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-04", "2020-01-05"]

    summary, rep, buckets, paths, non_ov = simulate_start_paths(
        trade_ids=trade_ids,
        timestamps=dates,
        realized_r=r,
        horizon_trades=3,
        include_cumulative_series=True,
    )

    assert summary is not None
    assert summary.total_valid_start_paths == 3
    assert len(paths) == 3

    # Check path slices
    assert paths[0].start_setup_id == "T1" and paths[0].end_setup_id == "T3"
    assert paths[1].start_setup_id == "T2" and paths[1].end_setup_id == "T4"
    assert paths[2].start_setup_id == "T3" and paths[2].end_setup_id == "T5"

    assert paths[0].cumulative_r == [0.0, 2.0, 1.0, 3.0]
    assert paths[1].cumulative_r == [0.0, -1.0, 1.0, 0.0]
    assert paths[2].cumulative_r == [0.0, 2.0, 1.0, 0.0]


def test_2_terminal_r():
    """Terminal R of [+2, -1, +2, -1, -1] with horizon 3 must be +3R, 0R, 0R."""
    r = [+2.0, -1.0, +2.0, -1.0, -1.0]
    trade_ids = [f"T{i}" for i in range(1, 6)]
    dates = [f"2020-01-0{i}" for i in range(1, 6)]

    _, _, _, paths, _ = simulate_start_paths(trade_ids, dates, r, horizon_trades=3)
    assert paths[0].terminal_r == pytest.approx(3.0)
    assert paths[1].terminal_r == pytest.approx(0.0)
    assert paths[2].terminal_r == pytest.approx(0.0)

    assert paths[0].profitable is True and paths[0].breakeven is False and paths[0].losing is False
    assert paths[1].profitable is False and paths[1].breakeven is True and paths[1].losing is False
    assert paths[2].profitable is False and paths[2].breakeven is True and paths[2].losing is False


def test_3_chronological_order():
    """Verify paths strictly maintain chronological sequence without reordering."""
    r = [1.0, 2.0, 3.0, 4.0, 5.0]
    trade_ids = ["A", "B", "C", "D", "E"]
    dates = ["2021-01-01", "2021-01-02", "2021-01-03", "2021-01-04", "2021-01-05"]

    _, _, _, paths, _ = simulate_start_paths(trade_ids, dates, r, horizon_trades=2)
    assert len(paths) == 4
    for i, p in enumerate(paths):
        assert p.start_trade_index == i
        assert p.end_trade_index == i + 1
        assert p.start_setup_id == trade_ids[i]
        assert p.end_setup_id == trade_ids[i + 1]


def test_4_no_shuffling():
    """Realized R sequence is preserved identically without permutation or sampling."""
    r = [-1.0, -1.0, +2.0, -1.0, +2.0, +2.0]
    trade_ids = [f"T{i}" for i in range(len(r))]
    dates = [f"2021-01-{i:02d}" for i in range(1, len(r) + 1)]

    _, _, _, paths, _ = simulate_start_paths(trade_ids, dates, r, horizon_trades=4, include_cumulative_series=True)
    # Path 0: [-1, -1, +2, -1] -> terminal -1
    # Path 1: [-1, +2, -1, +2] -> terminal +2
    # Path 2: [+2, -1, +2, +2] -> terminal +5
    assert paths[0].terminal_r == pytest.approx(-1.0)
    assert paths[1].terminal_r == pytest.approx(2.0)
    assert paths[2].terminal_r == pytest.approx(5.0)


def test_5_path_count():
    """For M trades and H horizon: paths = M - H + 1."""
    m, h = 600, 100
    r = np.ones(m)
    trade_ids = [f"T{i}" for i in range(m)]
    dates = [f"D{i}" for i in range(m)]

    summary, _, _, paths, _ = simulate_start_paths(trade_ids, dates, r, horizon_trades=h)
    assert summary is not None
    assert summary.total_valid_start_paths == m - h + 1
    assert len(paths) == 501


def test_6_insufficient_history():
    """M < H produces clear response without shortened paths."""
    m, h = 45, 50
    r = np.ones(m)
    trade_ids = [f"T{i}" for i in range(m)]
    dates = [f"D{i}" for i in range(m)]

    summary, rep, buckets, paths, non_ov = simulate_start_paths(trade_ids, dates, r, horizon_trades=h)
    assert summary is None
    assert rep == []
    assert buckets == []
    assert paths == []
    assert non_ov is None


def test_7_max_drawdown():
    """Verify max drawdown against prompt's hand-calculated cumulative sequence.
    Example:
      cumulative: 0, +2, +1, -1, +1
      running peak: 0, 2, 2, 2, 2
      drawdowns: 0, 0, 1, 3, 1
      max drawdown: 3R
    """
    # Cumulative R: [0, 2, 1, -1, 1] means realized R deltas are: [+2, -1, -2, +2]
    r = [+2.0, -1.0, -2.0, +2.0]
    trade_ids = ["T1", "T2", "T3", "T4"]
    dates = ["D1", "D2", "D3", "D4"]

    _, _, _, paths, _ = simulate_start_paths(trade_ids, dates, r, horizon_trades=4, include_cumulative_series=True)
    assert len(paths) == 1
    assert paths[0].cumulative_r == [0.0, 2.0, 1.0, -1.0, 1.0]
    assert paths[0].max_drawdown_r == pytest.approx(3.0)
    assert paths[0].terminal_r == pytest.approx(1.0)


def test_8_profitable_path_rate():
    """Verify exact denominator and profitable rate."""
    # 4 paths: +2, -1, +1, 0
    r = [+2.0, -3.0, +2.0, -1.0]
    # H = 1: 4 paths: [+2] (prof), [-3] (loss), [+2] (prof), [-1] (loss) -> 2/4 = 50%
    trade_ids = ["T1", "T2", "T3", "T4"]
    dates = ["D1", "D2", "D3", "D4"]

    summary, _, _, _, _ = simulate_start_paths(trade_ids, dates, r, horizon_trades=1)
    assert summary is not None
    assert summary.total_valid_start_paths == 4
    assert summary.profitable_paths == 2
    assert summary.profitable_path_pct == pytest.approx(50.0)
    assert summary.losing_paths == 2
    assert summary.losing_path_pct == pytest.approx(50.0)


def test_11_overlap():
    """Starting index advances exactly one trade in exhaustive mode."""
    r = [1.0] * 10
    trade_ids = [f"T{i}" for i in range(10)]
    dates = [f"D{i}" for i in range(10)]

    _, _, _, paths, _ = simulate_start_paths(trade_ids, dates, r, horizon_trades=5)
    for i in range(len(paths) - 1):
        assert paths[i + 1].start_trade_index == paths[i].start_trade_index + 1
        assert paths[i + 1].end_trade_index == paths[i].end_trade_index + 1


def test_13_repeatability():
    """Same inputs produce identical outputs (100% deterministic)."""
    np.random.seed(42)
    r = np.random.choice([2.0, -1.0], size=200, p=[0.4, 0.6])
    trade_ids = [f"T{i}" for i in range(200)]
    dates = [f"D{i}" for i in range(200)]

    res1 = simulate_start_paths(trade_ids, dates, r, horizon_trades=50)
    res2 = simulate_start_paths(trade_ids, dates, r, horizon_trades=50)

    assert res1[0] == res2[0]  # StartPathSummary equality
    assert len(res1[3]) == len(res2[3])
    for p1, p2 in zip(res1[3], res2[3]):
        assert p1.terminal_r == p2.terminal_r
        assert p1.max_drawdown_r == p2.max_drawdown_r


# ---------------------------------------------------------------------------
# Integration tests on real research database
# ---------------------------------------------------------------------------
