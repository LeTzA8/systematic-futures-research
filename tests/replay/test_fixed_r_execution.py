"""Unit tests for Long and Short Fixed-R execution logic, ambiguity, and chronology."""

from __future__ import annotations

import pandas as pd
import pytest

from src.replay.fixed_r import FixedRPolicy, replay_setup
from src.replay.path import BarRecord


def test_long_target_hit_first():
    """Long trade reaching target before stop -> WIN."""
    setup = {
        "setup_id": "LONG-001",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 96.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    # Risk = 4 pts (16 ticks), 2R = 8 pts, Target = 108.0, Stop = 96.0
    bars = [
        BarRecord(pd.Timestamp("2026-02-06 14:30:00+00:00"), 100.0, 102.0, 99.0, 101.0),
        BarRecord(pd.Timestamp("2026-02-06 14:31:00+00:00"), 101.0, 105.0, 100.5, 104.0),
        BarRecord(pd.Timestamp("2026-02-06 14:32:00+00:00"), 104.0, 108.25, 103.0, 107.5),
        BarRecord(pd.Timestamp("2026-02-06 14:33:00+00:00"), 107.5, 107.5, 95.0, 95.0),  # Later drop to stop
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.outcome == "WIN"
    assert outcome.exit_time == pd.Timestamp("2026-02-06 14:32:00+00:00")
    assert outcome.exit_price == 108.0
    assert outcome.exit_reason == "TARGET"
    assert outcome.bars_examined == 3


def test_long_stop_hit_first():
    """Long trade reaching stop before target -> LOSS."""
    setup = {
        "setup_id": "LONG-002",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 96.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    bars = [
        BarRecord(pd.Timestamp("2026-02-06 14:30:00+00:00"), 100.0, 102.0, 99.0, 101.0),
        BarRecord(pd.Timestamp("2026-02-06 14:31:00+00:00"), 101.0, 102.0, 95.75, 96.0),  # Stop breached
        BarRecord(pd.Timestamp("2026-02-06 14:32:00+00:00"), 96.0, 120.0, 96.0, 115.0),   # Later rally to target
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.outcome == "LOSS"
    assert outcome.exit_time == pd.Timestamp("2026-02-06 14:31:00+00:00")
    assert outcome.exit_price == 96.0
    assert outcome.exit_reason == "STOP"
    assert outcome.bars_examined == 2


def test_long_ambiguous_same_bar():
    """Long trade where both stop and target touched in the same 1m bar -> AMBIGUOUS."""
    setup = {
        "setup_id": "LONG-003",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 96.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    # Bar 2 spans 95.0 to 110.0 (Stop 96.0, Target 108.0)
    bars = [
        BarRecord(pd.Timestamp("2026-02-06 14:30:00+00:00"), 100.0, 102.0, 99.0, 101.0),
        BarRecord(pd.Timestamp("2026-02-06 14:31:00+00:00"), 101.0, 110.0, 95.0, 102.0),
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.outcome == "AMBIGUOUS"
    assert outcome.exit_time == pd.Timestamp("2026-02-06 14:31:00+00:00")
    assert outcome.exit_price is None
    assert outcome.exit_reason == "AMBIGUOUS"
    assert outcome.bars_examined == 2


def test_long_no_exit_before_boundary():
    """Neither stop nor target reached by end of replayed bars -> NO_EXIT."""
    setup = {
        "setup_id": "LONG-004",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 96.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    bars = [
        BarRecord(pd.Timestamp("2026-02-06 14:30:00+00:00"), 100.0, 102.0, 99.0, 101.0),
        BarRecord(pd.Timestamp("2026-02-06 14:31:00+00:00"), 101.0, 103.0, 100.0, 102.0),
        BarRecord(pd.Timestamp("2026-02-06 14:32:00+00:00"), 102.0, 104.0, 101.0, 103.0),
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.outcome == "NO_EXIT"
    assert outcome.exit_reason == "SESSION_CLOSE"
    assert outcome.exit_price is None
    assert outcome.bars_examined == 3


def test_short_target_hit_first():
    """Short trade reaching target before stop -> WIN."""
    setup = {
        "setup_id": "SHORT-001",
        "side": "sell",
        "instrument": "ES",
        "entry_price": 5000.0,
        "structural_stop_price": 5004.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    # Risk = 4 pts (16 ticks), 2R = 8 pts, Target = 4992.0, Stop = 5004.0
    bars = [
        BarRecord(pd.Timestamp("2026-02-06 14:30:00+00:00"), 5000.0, 5001.0, 4998.0, 4999.0),
        BarRecord(pd.Timestamp("2026-02-06 14:31:00+00:00"), 4999.0, 4999.5, 4995.0, 4996.0),
        BarRecord(pd.Timestamp("2026-02-06 14:32:00+00:00"), 4996.0, 4996.5, 4991.75, 4992.5),
        BarRecord(pd.Timestamp("2026-02-06 14:33:00+00:00"), 4992.5, 5010.0, 4992.0, 5008.0),  # Later spike to stop
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.outcome == "WIN"
    assert outcome.exit_time == pd.Timestamp("2026-02-06 14:32:00+00:00")
    assert outcome.exit_price == 4992.0
    assert outcome.exit_reason == "TARGET"
    assert outcome.bars_examined == 3


def test_short_stop_hit_first():
    """Short trade reaching stop before target -> LOSS."""
    setup = {
        "setup_id": "SHORT-002",
        "side": "sell",
        "instrument": "ES",
        "entry_price": 5000.0,
        "structural_stop_price": 5004.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    bars = [
        BarRecord(pd.Timestamp("2026-02-06 14:30:00+00:00"), 5000.0, 5001.0, 4998.0, 4999.0),
        BarRecord(pd.Timestamp("2026-02-06 14:31:00+00:00"), 4999.0, 5004.25, 4998.0, 5003.0),  # Stop hit
        BarRecord(pd.Timestamp("2026-02-06 14:32:00+00:00"), 5003.0, 5003.0, 4980.0, 4982.0),   # Later drop to target
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.outcome == "LOSS"
    assert outcome.exit_time == pd.Timestamp("2026-02-06 14:31:00+00:00")
    assert outcome.exit_price == 5004.0
    assert outcome.exit_reason == "STOP"
    assert outcome.bars_examined == 2


def test_short_ambiguous_same_bar():
    """Short trade where both stop and target touched in same bar -> AMBIGUOUS."""
    setup = {
        "setup_id": "SHORT-003",
        "side": "sell",
        "instrument": "ES",
        "entry_price": 5000.0,
        "structural_stop_price": 5004.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    # Bar spans 4990.0 to 5005.0 (Stop 5004.0, Target 4992.0)
    bars = [
        BarRecord(pd.Timestamp("2026-02-06 14:30:00+00:00"), 5000.0, 5005.0, 4990.0, 5001.0),
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.outcome == "AMBIGUOUS"
    assert outcome.exit_reason == "AMBIGUOUS"
    assert outcome.exit_price is None


def test_short_no_exit_before_boundary():
    """Short trade with neither hit -> NO_EXIT."""
    setup = {
        "setup_id": "SHORT-004",
        "side": "sell",
        "instrument": "ES",
        "entry_price": 5000.0,
        "structural_stop_price": 5004.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    bars = [
        BarRecord(pd.Timestamp("2026-02-06 14:30:00+00:00"), 5000.0, 5002.0, 4998.0, 4999.0),
        BarRecord(pd.Timestamp("2026-02-06 14:31:00+00:00"), 4999.0, 5001.0, 4997.0, 4998.0),
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.outcome == "NO_EXIT"
    assert outcome.exit_reason == "SESSION_CLOSE"
