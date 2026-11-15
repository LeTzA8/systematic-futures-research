"""Tests for Reverse Trade Geometry, Sizing Parity, and True Replay Mechanics.

Validates the 10 Core Reverse Replay Requirements:
1. Direction Flip: LONG -> SHORT, SHORT -> LONG.
2. Same Entry Time: Identical order_creation_ts.
3. Same Entry Reference: Identical canonical entry_price reference.
4. Stop Mirroring: entry=100, long stop=98 -> reverse short stop=102; entry=100, short stop=105 -> reverse long stop=95.
5. Risk Distance Parity: abs(entry - stop) ticks are identical.
6. Sizing Parity: Under same risk budget, contracts are identical for original vs reverse.
7. True Replay vs Outcome Inversion: Synthetic path showing WIN is not simply converted to LOSS and vice-versa.
8. Target Direction: Reverse short target lies below entry; reverse long target lies above entry.
9. Same-Bar Ambiguity: Touching both mirrored target and mirrored stop in same bar yields AMBIGUOUS.
10. NO_EXIT: Replay boundary reached without hitting target or stop yields NO_EXIT.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.replay.fixed_r import (
    FixedROutcome,
    FixedRPolicy,
    build_reversed_trade_geometry,
    replay_setup,
)
from src.replay.path import BarRecord, ReplayConfig
from src.replay.position_sizing import size_position, size_position_from_setup


def test_1_direction_flip():
    """1. DIRECTION FLIP: Original LONG -> reverse SHORT; Original SHORT -> reverse LONG."""
    long_setup = {
        "setup_id": "S1",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 95.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    short_setup = {
        "setup_id": "S2",
        "side": "sell",
        "instrument": "ES",
        "entry_price": 5000.0,
        "structural_stop_price": 5010.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }

    rev_long = build_reversed_trade_geometry(long_setup)
    assert rev_long["side"] == "sell"
    assert rev_long["reverse_side"] == "sell"

    rev_short = build_reversed_trade_geometry(short_setup)
    assert rev_short["side"] == "buy"
    assert rev_short["reverse_side"] == "buy"


def test_2_same_entry_time():
    """2. SAME ENTRY TIME: Reverse uses identical order_creation_ts."""
    ts = pd.Timestamp("2026-02-06 15:45:00+00:00")
    setup = {
        "setup_id": "S1",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 98.0,
        "order_creation_ts": ts,
    }
    rev = build_reversed_trade_geometry(setup)
    assert rev["order_creation_ts"] == ts

    bars = [BarRecord(ts, 100.0, 105.0, 99.5, 103.0)]
    pol_orig = FixedRPolicy(target_r=2.0, direction_mode="original")
    pol_rev = FixedRPolicy(target_r=2.0, direction_mode="reverse")

    out_orig = replay_setup(setup, bars, pol_orig)
    out_rev = replay_setup(setup, bars, pol_rev)

    assert out_orig.order_creation_ts == out_rev.order_creation_ts == ts
    assert out_orig.fill_time == out_rev.fill_time == ts


def test_3_same_entry_reference():
    """3. SAME ENTRY REFERENCE: Reverse canonical entry reference equals original."""
    setup = {
        "setup_id": "S1",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 1234.50,
        "structural_stop_price": 1230.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    rev = build_reversed_trade_geometry(setup)
    assert rev["entry_price"] == 1234.50
    assert rev["reverse_entry_reference"] == 1234.50


def test_4_stop_mirroring():
    """4. STOP MIRRORING:
    If entry = 100, original long stop = 98 -> reverse short stop = 102.
    If entry = 100, original short stop = 105 -> reverse long stop = 95.
    """
    long_s = {
        "setup_id": "S1",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 98.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    rev_long = build_reversed_trade_geometry(long_s)
    assert rev_long["structural_stop_price"] == 102.0
    assert rev_long["reverse_stop"] == 102.0

    short_s = {
        "setup_id": "S2",
        "side": "sell",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 105.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    rev_short = build_reversed_trade_geometry(short_s)
    assert rev_short["structural_stop_price"] == 95.0
    assert rev_short["reverse_stop"] == 95.0


def test_5_risk_distance_parity():
    """5. RISK DISTANCE PARITY: Reverse structural risk ticks == original structural risk ticks."""
    setup = {
        "setup_id": "S1",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 15000.25,
        "structural_stop_price": 14980.50,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    rev = build_reversed_trade_geometry(setup)
    orig_ticks = abs(int(round(setup["entry_price"] / 0.25)) - int(round(setup["structural_stop_price"] / 0.25)))
    assert rev["structural_distance_ticks"] == orig_ticks


def test_6_sizing_parity():
    """6. SIZING PARITY: Under same risk budget, contracts are identical for original vs reverse."""
    budget = 1000.0
    long_setup = {
        "setup_id": "S1",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 15000.0,
        "structural_stop_price": 14985.0,  # 15 pts = 60 ticks
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    rev_setup = build_reversed_trade_geometry(long_setup)

    sizing_orig = size_position_from_setup(long_setup, risk_budget_usd=budget)
    sizing_rev = size_position_from_setup(rev_setup, risk_budget_usd=budget)

    assert sizing_orig.sizing_risk_ticks == sizing_rev.sizing_risk_ticks
    assert sizing_orig.contracts == sizing_rev.contracts
    assert sizing_orig.planned_position_risk_usd == sizing_rev.planned_position_risk_usd
    assert sizing_orig.unused_risk_budget_usd == sizing_rev.unused_risk_budget_usd
    assert sizing_orig.is_tradeable == sizing_rev.is_tradeable == True


def test_7_true_replay_not_outcome_inversion():
    """7. TRUE REPLAY: Construct synthetic path proving reverse is NOT simple WIN<->LOSS swap.
    
    Case A: Original LONG hits target at +2R -> WIN.
    Reversed SHORT: Stop is at 98.0 -> 102.0. If market rallies up from 100 to 104,
    both original long (+2R target at 104) and reverse short (stop at 102 hit) are decided.
    Here original is WIN and reverse is LOSS.
    
    Case B (asymmetry): Original LONG has stop at 96 (-1R) and target at 108 (+2R).
    Market moves: 100 -> 103 -> 95.
    Original LONG reaches 103 (does NOT reach 108), then drops to 95 -> LOSS.
    Reversed SHORT has stop at 104 and target at 92.
    Market reached 103 (did NOT touch reverse stop 104), then dropped to 95 (did NOT touch reverse target 92),
    then session ends.
    Original = LOSS, Reversed = NO_EXIT!
    This proves mathematically that original LOSS != reverse WIN.
    """
    ts = pd.Timestamp("2026-02-06 14:30:00+00:00")
    setup = {
        "setup_id": "ASYM-001",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 96.0,  # Risk = 4 pts. +2R target = 108.0
        "order_creation_ts": ts,
    }
    # Reverse short: entry = 100.0, stop = 104.0, target = 92.0
    # Bars wander: high 103 (below 104 stop), low 95 (above 92 target), but original long stop 96 is hit!
    bars = [
        BarRecord(ts, 100.0, 103.0, 99.0, 101.0),
        BarRecord(ts + pd.Timedelta(minutes=1), 101.0, 101.5, 95.0, 95.5),  # Low 95 hits orig stop 96!
    ]

    out_orig = replay_setup(setup, bars, FixedRPolicy(target_r=2.0, direction_mode="original"))
    out_rev = replay_setup(setup, bars, FixedRPolicy(target_r=2.0, direction_mode="reverse"))

    assert out_orig.outcome == "LOSS"
    assert out_rev.outcome == "NO_EXIT"  # Not WIN! Reverse did not hit target (92) nor stop (104).


def test_8_target_direction():
    """8. TARGET DIRECTION: Reverse short target below entry; reverse long target above entry."""
    ts = pd.Timestamp("2026-02-06 14:30:00+00:00")
    long_s = {
        "setup_id": "L1",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 95.0,
        "order_creation_ts": ts,
    }
    short_s = {
        "setup_id": "S1",
        "side": "sell",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 105.0,
        "order_creation_ts": ts,
    }
    bar = [BarRecord(ts, 100.0, 100.25, 99.75, 100.0)]

    # Reverse long_s becomes SHORT
    out_rev_short = replay_setup(long_s, bar, FixedRPolicy(target_r=2.0, direction_mode="reverse"))
    assert out_rev_short.side == "sell"
    assert out_rev_short.target_price < out_rev_short.fill_price

    # Reverse short_s becomes LONG
    out_rev_long = replay_setup(short_s, bar, FixedRPolicy(target_r=2.0, direction_mode="reverse"))
    assert out_rev_long.side == "buy"
    assert out_rev_long.target_price > out_rev_long.fill_price


def test_9_ambiguity_handling():
    """9. AMBIGUITY: Touching both target and stop within same bar produces AMBIGUOUS."""
    ts = pd.Timestamp("2026-02-06 14:30:00+00:00")
    setup = {
        "setup_id": "AMB-01",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 95.0,
        "order_creation_ts": ts,
    }
    # Reverse short: stop = 105.0, target = 90.0
    # Bar touches both 106.0 and 89.0
    bars = [BarRecord(ts, 100.0, 106.0, 89.0, 95.0)]

    out_rev = replay_setup(setup, bars, FixedRPolicy(target_r=2.0, direction_mode="reverse"))
    assert out_rev.outcome == "AMBIGUOUS"
    assert out_rev.exit_reason == "AMBIGUOUS"


def test_10_no_exit_behavior():
    """10. NO_EXIT: Neither target nor stop hit before session end yields NO_EXIT."""
    ts = pd.Timestamp("2026-02-06 14:30:00+00:00")
    setup = {
        "setup_id": "NE-01",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 90.0,
        "order_creation_ts": ts,
    }
    # Reverse short: stop = 110.0, target = 80.0
    # Bars fluctuate narrowly: 99 - 101
    bars = [
        BarRecord(ts, 100.0, 101.0, 99.0, 100.0),
        BarRecord(ts + pd.Timedelta(minutes=1), 100.0, 100.5, 99.5, 100.25),
    ]

    out_rev = replay_setup(setup, bars, FixedRPolicy(target_r=2.0, direction_mode="reverse"))
    assert out_rev.outcome == "NO_EXIT"
    assert out_rev.exit_reason == "SESSION_CLOSE"
