"""Canonical chronological market-data path retrieval.

Provides chronological market observations after a setup becomes actionable.
Knows nothing about R targets, win/loss, trailing stops, prop rules, or position sizing.

Replay boundary convention:
Replay from simulated fill until 16:00 CT Globex session close.
Evaluate bars with ts_event < 16:00 CT; if neither stop nor target has resolved before then,
classify NO_EXIT.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from typing import Iterator

import duckdb
import pandas as pd


@dataclass(frozen=True)
class BarRecord:
    """Canonical chronological bar observation."""
    ts_event: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass(frozen=True)
class ReplayConfig:
    """Configuration for chronological replay.
    
    Default rule:
    Replay from simulated fill until 16:00 CT Globex session close.
    Evaluate bars with ts_event < 16:00 CT; if neither stop nor target has resolved before then,
    classify NO_EXIT.
    """
    exit_time: time = time(16, 0)
    timezone: str = "America/Chicago"
    resolution: str = "1m"


def get_replay_session_boundary(
    order_creation_ts: pd.Timestamp | str,
    exit_time: time = time(16, 0),
    tz_name: str = "America/Chicago",
) -> pd.Timestamp:
    """Compute the UTC timestamp corresponding to the Globex daily session close boundary.
    
    For ES/NQ, 16:00 CT marks the Globex daily close and start of the maintenance break.
    Bars with ts_event < session_end are eligible for simulation.
    """
    ts = pd.Timestamp(order_creation_ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    local_ts = ts.tz_convert(tz_name)
    local_boundary = pd.Timestamp(
        datetime.combine(local_ts.date(), exit_time), tz=tz_name
    )
    return local_boundary.tz_convert("UTC")


def iterate_bars(
    con: duckdb.DuckDBPyConnection,
    instrument: str,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    resolution: str = "1m",
) -> Iterator[BarRecord]:
    """Dynamically query and yield chronological canonical bars from DuckDB.
    
    Args:
        con: Active DuckDB connection with views bars_1m and/or bars_1s.
        instrument: Traded instrument root ('NQ' or 'ES').
        start: Earliest timestamp (inclusive, typically order_creation_ts).
        end: Latest timestamp (exclusive, typically session exit boundary).
        resolution: '1m' or '1s'.
    """
    view_name = "bars_1m" if resolution == "1m" else "bars_1s"
    
    start_ts = pd.Timestamp(start)
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    else:
        start_ts = start_ts.tz_convert("UTC")
        
    end_ts = pd.Timestamp(end)
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    else:
        end_ts = end_ts.tz_convert("UTC")
        
    query = f"""
        SELECT ts_event, open, high, low, close, volume
        FROM {view_name}
        WHERE instrument = ? AND ts_event >= ? AND ts_event < ?
        ORDER BY ts_event
    """
    cursor = con.execute(query, [instrument.upper(), start_ts, end_ts])
    while row := cursor.fetchone():
        yield BarRecord(
            ts_event=pd.Timestamp(row[0]),
            open=float(row[1]),
            high=float(row[2]),
            low=float(row[3]),
            close=float(row[4]),
            volume=float(row[5]) if row[5] is not None else 0.0,
        )


def get_bars_for_interval(
    con: duckdb.DuckDBPyConnection,
    instrument: str,
    start: pd.Timestamp | str,
    end: pd.Timestamp | str,
    resolution: str = "1m",
) -> list[BarRecord]:
    """Retrieve all canonical bars for an interval as a list."""
    return list(iterate_bars(con, instrument, start, end, resolution=resolution))
