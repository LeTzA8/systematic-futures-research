"""Unit tests for market data ingestion, aggregation, reconciliation, and canonical bar storage."""

from __future__ import annotations

from datetime import date
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import pytest

from src.market_data.ingest import (
    apply_front_schedule,
    build_front_schedule,
    build_roll_sessions,
)
from src.market_data.bars import (
    aggregate_seconds_to_minutes,
    export_canonical_bars,
    reconcile_minute_bars,
)


def _sample_raw_1m() -> pd.DataFrame:
    # 2 days: 2026-06-10 and 2026-06-11
    # On 2026-06-10, NQM6 has volume 1000, NQU6 has volume 500
    # On 2026-06-11, NQM6 has volume 400, NQU6 has volume 1200 (roll!)
    # Same for ESM6 / ESU6
    rows = []
    times = [
        ("2026-06-10 14:00:00", "NQM6", 100.0, 1000.0),
        ("2026-06-10 14:00:00", "NQU6", 102.0, 500.0),
        ("2026-06-10 14:00:00", "ESM6", 200.0, 2000.0),
        ("2026-06-10 14:00:00", "ESU6", 201.0, 800.0),
        ("2026-06-11 14:00:00", "NQM6", 101.0, 400.0),
        ("2026-06-11 14:00:00", "NQU6", 103.0, 1200.0),
        ("2026-06-11 14:00:00", "ESM6", 201.0, 600.0),
        ("2026-06-11 14:00:00", "ESU6", 202.0, 2500.0),
    ]
    for ts, sym, pr, vol in times:
        rows.append({
            "ts_event": pd.Timestamp(ts, tz="UTC"),
            "open": pr,
            "high": pr + 0.5,
            "low": pr - 0.5,
            "close": pr + 0.25,
            "volume": vol,
            "symbol": sym,
            "root": sym[:2],
        })
    df = pd.DataFrame(rows).set_index("ts_event")
    return df


def test_build_front_schedule():
    raw = _sample_raw_1m()
    sched = build_front_schedule(raw)
    assert len(sched) == 4

    nq_day1 = sched[(sched["root"] == "NQ") & (sched["utc_date"] == date(2026, 6, 10))]
    assert nq_day1["front_symbol"].iloc[0] == "NQM6"

    nq_day2 = sched[(sched["root"] == "NQ") & (sched["utc_date"] == date(2026, 6, 11))]
    assert nq_day2["front_symbol"].iloc[0] == "NQU6"

    es_day1 = sched[(sched["root"] == "ES") & (sched["utc_date"] == date(2026, 6, 10))]
    assert es_day1["front_symbol"].iloc[0] == "ESM6"

    es_day2 = sched[(sched["root"] == "ES") & (sched["utc_date"] == date(2026, 6, 11))]
    assert es_day2["front_symbol"].iloc[0] == "ESU6"


def test_apply_front_schedule():
    raw = _sample_raw_1m()
    sched = build_front_schedule(raw)
    front = apply_front_schedule(raw, sched)

    assert "NQ" in front and "ES" in front
    assert len(front["NQ"]) == 2
    assert front["NQ"].iloc[0]["symbol"] == "NQM6"
    assert front["NQ"].iloc[1]["symbol"] == "NQU6"


def test_aggregate_seconds_to_minutes():
    # 60 1s bars for one minute [14:00:00, 14:01:00)
    timestamps = pd.date_range("2026-06-10 14:00:00", periods=60, freq="1s", tz="UTC")
    # Prices: start 100.0, high 105.0 at s=15, low 98.0 at s=45, close 102.0 at s=59
    opens = [100.0] * 60
    highs = [101.0] * 60
    highs[15] = 105.0
    lows = [99.5] * 60
    lows[45] = 98.0
    closes = [100.5] * 60
    closes[59] = 102.0
    volumes = [2.0] * 60

    df_1s = pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "symbol": ["NQM6"] * 60,
        },
        index=timestamps.rename("ts_event"),
    )

    aggregated = aggregate_seconds_to_minutes({"NQ": df_1s})
    nq_1m = aggregated["NQ"]
    assert len(nq_1m) == 1
    minute_bar = nq_1m.iloc[0]
    assert minute_bar["open"] == 100.0
    assert minute_bar["high"] == 105.0
    assert minute_bar["low"] == 98.0
    assert minute_bar["close"] == 102.0
    assert minute_bar["volume"] == 120.0
    assert minute_bar["symbol"] == "NQM6"


def test_reconcile_minute_bars():
    t1 = pd.Timestamp("2026-06-10 14:00:00", tz="UTC")
    t2 = pd.Timestamp("2026-06-10 14:01:00", tz="UTC")

    native = {
        "NQ": pd.DataFrame(
            {"open": [100.0, 101.0], "high": [102.0, 103.0], "low": [99.0, 100.0], "close": [101.0, 102.0], "volume": [10.0, 20.0]},
            index=pd.DatetimeIndex([t1, t2], name="ts_event"),
        ),
        "ES": pd.DataFrame(
            {"open": [200.0, 201.0], "high": [202.0, 203.0], "low": [199.0, 200.0], "close": [201.0, 202.0], "volume": [15.0, 25.0]},
            index=pd.DatetimeIndex([t1, t2], name="ts_event"),
        ),
    }

    derived_identical = {
        "NQ": native["NQ"].copy(),
        "ES": native["ES"].copy(),
    }

    report = reconcile_minute_bars(native, derived_identical)
    assert report["passed"] is True
    assert report["roots"]["NQ"]["passed"] is True
    assert report["roots"]["ES"]["passed"] is True

    # Intentionally introduce mismatch
    derived_bad = {
        "NQ": native["NQ"].copy(),
        "ES": native["ES"].copy(),
    }
    derived_bad["NQ"].at[t2, "close"] = 105.0  # Mismatch!
    report_bad = reconcile_minute_bars(native, derived_bad)
    assert report_bad["passed"] is False
    assert report_bad["roots"]["NQ"]["passed"] is False


def test_canonical_bars_no_1510_mutation():
    """Verify that export_canonical_bars stores true exchange prices without 15:10 CT cutoff mutation."""
    # 15:10 CT = 20:10 UTC (during CDT)
    t_1510 = pd.Timestamp("2026-06-10 20:10:00", tz="UTC")
    df = pd.DataFrame(
        {
            "open": [100.0],
            "high": [105.0],  # Must NOT be flattened to open (100.0)
            "low": [95.0],   # Must NOT be flattened to open (100.0)
            "close": [102.0], # Must NOT be flattened to open (100.0)
            "volume": [50.0],
            "symbol": ["NQM6"],
        },
        index=pd.DatetimeIndex([t_1510], name="ts_event"),
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        written = export_canonical_bars({"NQ": df}, "1m", tmpdir)
        assert len(written) == 1
        parquet_file = written[0]

        loaded = pd.read_parquet(parquet_file)
        assert len(loaded) == 1
        row = loaded.iloc[0]
        assert row["open"] == 100.0
        assert row["high"] == 105.0
        assert row["low"] == 95.0
        assert row["close"] == 102.0
        assert row["volume"] == 50.0
        assert row["contract"] == "NQM6"
