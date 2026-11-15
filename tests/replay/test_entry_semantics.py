"""Unit tests for fill and entry semantics in Fixed-R replay."""

from __future__ import annotations

import pandas as pd
import pytest

from src.replay.fixed_r import FixedRPolicy, replay_setup
from src.replay.path import BarRecord, ReplayConfig


def test_fill_at_order_creation_ts_bar_open():
    """Verify fill occurs at the OPEN of the bar at order_creation_ts."""
    setup = {
        "setup_id": "TEST-001",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,  # Reclaim close
        "structural_stop_price": 95.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    bars = [
        BarRecord(
            ts_event=pd.Timestamp("2026-02-06 14:30:00+00:00"),
            open=101.5,  # Bar opens higher than reclaim close
            high=102.0,
            low=101.0,
            close=101.5,
        ),
        BarRecord(
            ts_event=pd.Timestamp("2026-02-06 14:31:00+00:00"),
            open=101.5,
            high=120.0,  # hits target
            low=101.0,
            close=115.0,
        ),
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.fill_time == pd.Timestamp("2026-02-06 14:30:00+00:00")
    assert outcome.fill_price == 101.5
    assert outcome.signal_entry_reference == 100.0
    # Risk recalculated from fill (101.5 - 95.0 = 6.5)
    assert outcome.risk_points == 6.5
    assert outcome.risk_ticks == 26
    # Target: 101.5 + 2.0 * 6.5 = 114.5
    assert outcome.target_price == 114.5
    assert outcome.outcome == "WIN"
    assert outcome.exit_price == 114.5
    assert outcome.exit_reason == "TARGET"


def test_missing_order_active_bar_uses_subsequent_valid_bar():
    """If the exact order_creation_ts bar is missing, use the first subsequent valid bar."""
    setup = {
        "setup_id": "TEST-002",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 90.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    # Bar at 14:30 is missing, next bar is 14:33
    bars = [
        BarRecord(
            ts_event=pd.Timestamp("2026-02-06 14:33:00+00:00"),
            open=102.0,
            high=103.0,
            low=101.0,
            close=102.5,
        ),
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.fill_time == pd.Timestamp("2026-02-06 14:33:00+00:00")
    assert outcome.fill_price == 102.0
    assert outcome.signal_entry_reference == 100.0
    assert outcome.risk_points == 12.0
    assert outcome.risk_ticks == 48


def test_invalid_at_entry_when_fill_breaches_stop_long():
    """If market gaps below stop at entry for Long, risk <= 0 -> INVALID_AT_ENTRY."""
    setup = {
        "setup_id": "TEST-003",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 98.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    # Gaps down below structural stop
    bars = [
        BarRecord(
            ts_event=pd.Timestamp("2026-02-06 14:30:00+00:00"),
            open=97.0,
            high=97.5,
            low=96.0,
            close=96.5,
        ),
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.outcome == "INVALID_AT_ENTRY"
    assert outcome.exit_reason == "INVALID_RISK"
    assert outcome.risk_points == -1.0
    assert outcome.fill_price == 97.0


def test_invalid_at_entry_when_fill_breaches_stop_short():
    """If market gaps above stop at entry for Short, risk <= 0 -> INVALID_AT_ENTRY."""
    setup = {
        "setup_id": "TEST-004",
        "side": "sell",
        "instrument": "ES",
        "entry_price": 5000.0,
        "structural_stop_price": 5005.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    # Gaps up above structural stop
    bars = [
        BarRecord(
            ts_event=pd.Timestamp("2026-02-06 14:30:00+00:00"),
            open=5006.0,
            high=5007.0,
            low=5005.5,
            close=5006.0,
        ),
    ]
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, bars, policy=policy)

    assert outcome.outcome == "INVALID_AT_ENTRY"
    assert outcome.exit_reason == "INVALID_RISK"
    assert outcome.risk_points == -1.0


def test_no_data_when_bar_stream_empty():
    """If no bars exist after order creation, outcome is NO_DATA."""
    setup = {
        "setup_id": "TEST-005",
        "side": "buy",
        "instrument": "NQ",
        "entry_price": 100.0,
        "structural_stop_price": 95.0,
        "order_creation_ts": pd.Timestamp("2026-02-06 14:30:00+00:00"),
    }
    policy = FixedRPolicy(target_r=2.0)
    outcome = replay_setup(setup, [], policy=policy)

    assert outcome.outcome == "NO_DATA"
    assert outcome.exit_reason == "NO_DATA"
    assert outcome.fill_time is None
    assert outcome.fill_price is None
    assert outcome.bars_examined == 0
