"""An illustrative signal that feeds the engine. It is not a trading strategy.

Rule: a completed one-minute bar whose range is at least ``MIN_RANGE_TICKS`` creates an order one minute later,
in the direction of the bar's body. Entry is the bar's close and the stop is the opposite end of the bar.
At most one setup is emitted per instrument per hour.

It exists so every stage after setup detection (replay, validation, dashboard) can be exercised on any bar data.
Swap it for your own source by writing a table with the columns in ``schema.CANONICAL_SETUP_COLUMNS``.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Mapping

import pandas as pd

from .schema import CanonicalSetup

EXAMPLE_SIGNAL_VERSION = "example-range-bar-v1"
MIN_RANGE_TICKS = 16
TICK_SIZE = 0.25
UTC = "UTC"


def _ticks(value: float) -> int:
    scaled = value / TICK_SIZE
    rounded = int(round(scaled))
    if abs(scaled - rounded) > 1e-8:
        raise ValueError(f"Price {value} is not aligned to tick size {TICK_SIZE}")
    return rounded


def generate_example_setups(
    frames_1m: Mapping[str, pd.DataFrame],
    roll_sessions: pd.DataFrame | None = None,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[list[CanonicalSetup], dict[str, Any]]:
    """Return canonical setups for each instrument in ``frames_1m`` (UTC-indexed 1m bars with a ``symbol`` column)."""
    roll_lookup: dict[tuple[date, str], dict[str, Any]] = {}
    if roll_sessions is not None:
        roll_lookup = {(row.session_date, row.root): row._asdict() for row in roll_sessions.itertuples(index=False)}

    setups: list[CanonicalSetup] = []
    for instrument, frame in sorted(frames_1m.items()):
        frame = frame.sort_index(kind="stable")
        if frame.index.tz is None:
            frame.index = frame.index.tz_localize(UTC)
        last_hour = None
        for ts, bar in frame.iterrows():
            session_date = ts.tz_convert("America/New_York").date()
            if (start_date and session_date < start_date) or (end_date and session_date > end_date):
                continue
            high, low, open_, close = float(bar["high"]), float(bar["low"]), float(bar["open"]), float(bar["close"])
            risk_ticks = _ticks(high) - _ticks(low)
            if risk_ticks < MIN_RANGE_TICKS or close == open_:
                continue
            hour = ts.floor("h")
            if hour == last_hour:
                continue
            last_hour = hour
            buy = close > open_
            stop = low if buy else high
            roll = roll_lookup.get((session_date, instrument), {})
            setups.append(CanonicalSetup(
                setup_id=f"{instrument}-{ts:%Y%m%dT%H%M}-{'B' if buy else 'S'}",
                session_date=session_date,
                side="buy" if buy else "sell",
                instrument=instrument,
                instrument_contract=roll.get("symbol") or str(bar.get("symbol", instrument)),
                signal_ts=ts.tz_convert(UTC),
                confirm_ts=ts.tz_convert(UTC),
                order_creation_ts=(ts + pd.Timedelta(minutes=1)).tz_convert(UTC),
                entry_price=close,
                structural_stop_price=stop,
                risk_points=abs(close - stop),
                entry_ticks=_ticks(close),
                structural_stop_ticks=_ticks(stop),
                risk_ticks=_ticks(abs(close - stop)),
                is_roll_date=bool(roll.get("is_roll_date", False)),
                is_roll_adjacent=bool(roll.get("is_roll_adjacent", False)),
                signal_version=EXAMPLE_SIGNAL_VERSION,
            ))
    return setups, {"accepted_setups": len(setups)}
