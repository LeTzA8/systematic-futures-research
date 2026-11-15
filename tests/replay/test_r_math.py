"""Unit tests for Fixed-R math and tradable-tick ceil rounding."""

from __future__ import annotations

import math
import pandas as pd
import pytest

from src.replay.fixed_r import FixedRPolicy, replay_setup, to_price, to_ticks
from src.replay.path import BarRecord


def test_tradable_tick_ceil_rounding_odd_ticks_1_5r():
    """Verify that target_distance_ticks = ceil(target_r * risk_ticks).
    
    When risk is 19 ticks (4.75 pts) and target_r = 1.5:
      1.5 * 19 = 28.5 ticks.
      ceil(28.5) = 29 ticks.
      effective_target_r = 29 / 19 = 1.5263.
      A requested 1.5R target is never rounded inward to 28 ticks (1.4737R).
    """
    setup = {
        "setup_id": "MATH-001",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 1000.0,
        "structural_stop_price": 995.25,  # 4.75 pts = 19 ticks
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    bars = [
        BarRecord(
            pd.Timestamp("2026-02-06 14:30:00+00:00"),
            open=1000.0,
            high=1008.0,  # 29 ticks = 7.25 pts -> 1007.25
            low=998.0,
            close=1007.5,
        ),
    ]
    policy = FixedRPolicy(target_r=1.5)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.risk_ticks == 19
    assert outcome.target_distance_ticks == 29
    assert math.isclose(outcome.effective_target_r, 29 / 19, rel_tol=1e-4)
    assert outcome.target_price == 1007.25
    assert outcome.outcome == "WIN"
    assert outcome.exit_price == 1007.25


def test_integer_target_multiples():
    """Verify 1.0R, 2.0R, 3.0R integer tick multiples for Long and Short."""
    # NQ Long: Fill = 18000.0, Stop = 17980.0 -> Risk = 20.0 pts = 80 ticks
    setup_long = {
        "setup_id": "MATH-002",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 18000.0,
        "structural_stop_price": 17980.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    bar_long = [BarRecord(pd.Timestamp("2026-02-06 14:30:00+00:00"), 18000.0, 18001.0, 17999.0, 18000.0)]

    for r_mult, expected_pts in [(1.0, 20.0), (2.0, 40.0), (3.0, 60.0)]:
        pol = FixedRPolicy(target_r=r_mult)
        res = replay_setup(setup_long, bar_long, policy=pol)
        assert res.risk_ticks == 80
        assert res.target_distance_ticks == int(80 * r_mult)
        assert res.target_price == 18000.0 + expected_pts
        assert res.effective_target_r == r_mult

    # ES Short: Fill = 5000.0, Stop = 5010.0 -> Risk = 10.0 pts = 40 ticks
    setup_short = {
        "setup_id": "MATH-003",
        "side": "sell",
        "instrument": "ES",
        "entry_price": 5000.0,
        "structural_stop_price": 5010.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    bar_short = [BarRecord(pd.Timestamp("2026-02-06 14:30:00+00:00"), 5000.0, 5001.0, 4999.0, 5000.0)]

    for r_mult, expected_pts in [(1.0, 10.0), (2.0, 20.0), (3.0, 30.0)]:
        pol = FixedRPolicy(target_r=r_mult)
        res = replay_setup(setup_short, bar_short, policy=pol)
        assert res.risk_ticks == 40
        assert res.target_distance_ticks == int(40 * r_mult)
        assert res.target_price == 5000.0 - expected_pts
        assert res.effective_target_r == r_mult


def test_tick_conversions():
    """Verify tick to price and price to tick functions."""
    assert to_ticks(100.0) == 400
    assert to_ticks(100.25) == 401
    assert to_ticks(100.5) == 402
    assert to_ticks(100.75) == 403

    assert to_price(400) == 100.0
    assert to_price(401) == 100.25
    assert to_price(402) == 100.5
    assert to_price(403) == 100.75
