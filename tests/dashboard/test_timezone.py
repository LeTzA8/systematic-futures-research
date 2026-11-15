"""Timezone conversion unit tests for setup inspector dashboard.

Validates that canonical UTC timestamps are converted to Asia/Singapore (SGT, UTC+8)
accurately across United States daylight-saving time (DST) transition periods.
"""

from __future__ import annotations

from datetime import datetime
import pandas as pd
import pytest

from src.dashboard.queries import format_sgt_display, utc_to_sgt


def test_utc_to_sgt_during_us_summer_edt() -> None:
    """During U.S. Eastern Daylight Time (EDT, UTC-4), 09:30 NY open is 13:30 UTC.
    
    13:30 UTC corresponds to 21:30 SGT (UTC+8).
    """
    # 2026-03-09 is the Monday immediately after US Spring Forward
    ny_ts = pd.Timestamp("2026-03-09 09:30:00", tz="America/New_York")
    utc_ts = ny_ts.tz_convert("UTC")
    assert utc_ts == pd.Timestamp("2026-03-09 13:30:00", tz="UTC")

    sgt_ts = utc_to_sgt(utc_ts)
    assert sgt_ts.hour == 21
    assert sgt_ts.minute == 30
    assert sgt_ts.day == 9
    assert sgt_ts.month == 3
    assert sgt_ts.year == 2026
    assert str(sgt_ts.tz) == "Asia/Singapore"
    assert sgt_ts.utcoffset().total_seconds() == 8 * 3600


def test_utc_to_sgt_during_us_winter_est() -> None:
    """During U.S. Eastern Standard Time (EST, UTC-5), 09:30 NY open is 14:30 UTC.
    
    14:30 UTC corresponds to 22:30 SGT (UTC+8).
    """
    # 2026-11-02 is the Monday immediately after US Fall Back
    ny_ts = pd.Timestamp("2026-11-02 09:30:00", tz="America/New_York")
    utc_ts = ny_ts.tz_convert("UTC")
    assert utc_ts == pd.Timestamp("2026-11-02 14:30:00", tz="UTC")

    sgt_ts = utc_to_sgt(utc_ts)
    assert sgt_ts.hour == 22
    assert sgt_ts.minute == 30
    assert sgt_ts.day == 2
    assert sgt_ts.month == 11
    assert sgt_ts.year == 2026
    assert str(sgt_ts.tz) == "Asia/Singapore"
    assert sgt_ts.utcoffset().total_seconds() == 8 * 3600


def test_format_sgt_display_pattern() -> None:
    """Ensure formatting strictly adheres to requested 'DD Mon YYYY, HH:MM SGT'."""
    utc_ts = pd.Timestamp("2026-09-22 13:34:00", tz="UTC")
    display_str = format_sgt_display(utc_ts)
    assert display_str == "22 Sep 2026, 21:34 SGT"


def test_utc_to_sgt_handles_naive_and_datetime() -> None:
    """Naive timestamps assumed UTC or python datetime objects are safely converted."""
    naive = pd.Timestamp("2026-06-15 12:00:00")
    sgt = utc_to_sgt(naive)
    assert sgt.hour == 20
    assert sgt.minute == 0
    assert str(sgt.tz) == "Asia/Singapore"

    py_dt = datetime(2026, 6, 15, 12, 0, 0)
    sgt_dt = utc_to_sgt(py_dt)
    assert sgt_dt.hour == 20
    assert str(sgt_dt.tz) == "Asia/Singapore"


def test_utc_to_sgt_rejects_null() -> None:
    with pytest.raises(ValueError, match="Timestamp cannot be null"):
        utc_to_sgt(None)
