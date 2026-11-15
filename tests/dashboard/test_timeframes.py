"""Timeframe bucket alignment: the explicit clock-alignment convention of the chart timeframes."""

from __future__ import annotations

import pandas as pd

from src.dashboard.queries import get_bucket_start


def test_bucket_start_clock_alignment_conventions() -> None:
    """Requirement: Explicitly defined and tested clock alignment.

    5m: 09:30, 09:35, 09:40...
    15m: 09:30, 09:45, 10:00...
    30m: 09:30, 10:00...
    1h:  09:00, 10:00...
    """
    ts = pd.Timestamp("2026-01-20 09:32:45", tz="UTC")

    # 1s: truncated to second
    b_1s = get_bucket_start(ts, "1s")
    assert b_1s == pd.Timestamp("2026-01-20 09:32:45", tz="UTC")

    # 1m: truncated to minute
    b_1m = get_bucket_start(ts, "1m")
    assert b_1m == pd.Timestamp("2026-01-20 09:32:00", tz="UTC")

    # 5m: 09:32 falls in 09:30
    b_5m = get_bucket_start(ts, "5m")
    assert b_5m == pd.Timestamp("2026-01-20 09:30:00", tz="UTC")

    # 15m: 09:32 falls in 09:30 (next is 09:45)
    b_15m = get_bucket_start(ts, "15m")
    assert b_15m == pd.Timestamp("2026-01-20 09:30:00", tz="UTC")

    # 30m: 09:32 falls in 09:30 (next is 10:00)
    b_30m = get_bucket_start(ts, "30m")
    assert b_30m == pd.Timestamp("2026-01-20 09:30:00", tz="UTC")

    # 1h: 09:32 falls in 09:00 (next is 10:00)
    b_1h = get_bucket_start(ts, "1h")
    assert b_1h == pd.Timestamp("2026-01-20 09:00:00", tz="UTC")

    # Test top of the hour edge
    ts_edge = pd.Timestamp("2026-01-20 10:00:00", tz="UTC")
    assert get_bucket_start(ts_edge, "5m") == pd.Timestamp("2026-01-20 10:00:00", tz="UTC")
    assert get_bucket_start(ts_edge, "15m") == pd.Timestamp("2026-01-20 10:00:00", tz="UTC")
    assert get_bucket_start(ts_edge, "30m") == pd.Timestamp("2026-01-20 10:00:00", tz="UTC")
    assert get_bucket_start(ts_edge, "1h") == pd.Timestamp("2026-01-20 10:00:00", tz="UTC")


