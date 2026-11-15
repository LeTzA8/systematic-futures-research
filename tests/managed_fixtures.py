"""A synthetic research database with REAL one-minute OHLC bars, for managed-exit tests.

The combination fixtures stub the bar views (they only need market-data coverage).  Managed exits replay actual bars, so this
builds a self-consistent world from the same synthetic setup population:

* one deterministic random-walk session of ``bars_1m`` per (session, instrument) that has setups, 09:30 NY to 16:00 CT;
* ``entry_price`` / ``structural_stop_price`` on every setup, taken from the bar open at its order time;
* the stored fixed-R tables (gross, Original + Reverse, plus the Moderate execution-penalty rows) produced by the repository's
  own replay entry points, so a stored result and a generated one are the same state machine over the same bars.

Nothing here touches the project's real database or data directory: everything is an in-memory DuckDB.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from tests.combination_fixtures import NY

BAR_MINUTES = 330          # 09:30 NY .. 16:00 CT is 5.5 hours of one-minute bars (the replay boundary closes the rest)
PRICE_START = {"NQ": 15000.0, "ES": 4500.0}


def _quantize(values: np.ndarray) -> np.ndarray:
    return np.round(values * 4.0) / 4.0


def build_bars(rows: pd.DataFrame, seed: int = 11) -> pd.DataFrame:
    """One random-walk session per (session_date, instrument): columns instrument, ts_event, open, high, low, close, volume."""
    rng = np.random.default_rng(seed)
    frames = []
    for (session, instrument), _ in rows.groupby(["session_date", "instrument"], sort=True):
        open_ts = (pd.Timestamp(session).tz_localize(NY) + pd.Timedelta(hours=9, minutes=30)).tz_convert("UTC")
        n = BAR_MINUTES
        steps = rng.normal(0.0, 1.2, n)                       # about 5 ticks of standard deviation per minute
        close = PRICE_START[str(instrument)] + np.cumsum(steps)
        close = _quantize(close)
        open_ = np.concatenate([[close[0] - steps[0]], close[:-1]])
        open_ = _quantize(open_)
        spread = np.abs(rng.normal(0.0, 0.9, (n, 2)))
        high = _quantize(np.maximum(open_, close) + spread[:, 0])
        low = _quantize(np.minimum(open_, close) - spread[:, 1])
        frames.append(pd.DataFrame({
            "instrument": str(instrument),
            "ts_event": pd.date_range(open_ts, periods=n, freq="min"),
            "open": open_, "high": high, "low": low, "close": close, "volume": 100.0,
        }))
    return pd.concat(frames, ignore_index=True)


def build_managed_db(rows: pd.DataFrame, combination_db, *, seed: int = 11, stored_targets=(2.0,), stored_penalties=("moderate",)):
    """In-memory DuckDB: setups with geometry, real bars, features and consistent stored fixed-R results.

    ``combination_db`` is the combination fixture factory (it builds ``setups``, ``setup_features`` and the matching views).
    """
    from src.replay.results import (
        batch_run_reverse_fixed_r, batch_run_slipped_fixed_r, init_results_table, run_fixed_r_all_setups,
    )
    from src.research_db import create_setups_sequenced_view

    con = combination_db(rows, target_rs=(2.0,))
    # The combination builder stores random outcomes and tripwire bar views: replace both with a consistent world.
    con.execute("DELETE FROM fixed_r_results")
    con.execute("DROP VIEW bars_1m")
    bars = build_bars(rows, seed)
    con.register("_bars", bars)
    con.execute("CREATE TABLE bars_1m AS SELECT * FROM _bars")
    con.unregister("_bars")

    # Geometry: the fill reference is the bar open at the order time; the stop sits risk_ticks away on the losing side.
    con.execute("ALTER TABLE setups ADD COLUMN entry_price DOUBLE")
    con.execute("ALTER TABLE setups ADD COLUMN structural_stop_price DOUBLE")
    con.execute(
        "UPDATE setups SET entry_price = b.open FROM bars_1m b "
        "WHERE b.instrument = setups.instrument AND b.ts_event = setups.order_creation_ts"
    )
    con.execute(
        "UPDATE setups SET structural_stop_price = CASE WHEN side = 'buy' THEN entry_price - risk_ticks * 0.25 "
        "ELSE entry_price + risk_ticks * 0.25 END"
    )
    con.execute("ALTER TABLE setups ADD COLUMN structural_stop_ticks INTEGER")
    con.execute("UPDATE setups SET structural_stop_ticks = risk_ticks")
    con.execute("ALTER TABLE setups ADD COLUMN confirm_ts TIMESTAMPTZ")
    con.execute("UPDATE setups SET confirm_ts = order_creation_ts - INTERVAL 1 MINUTE")
    create_setups_sequenced_view(con)

    init_results_table(con)
    for target in stored_targets:
        run_fixed_r_all_setups(target_r=target, con=con, persist=True)
        batch_run_reverse_fixed_r(con, target_rs=(target,), persist=True)
        batch_run_slipped_fixed_r(con, target_rs=(target,), slippage_profiles=stored_penalties, persist=True)
        batch_run_slipped_fixed_r(con, target_rs=(target,), slippage_profiles=stored_penalties, persist=True, direction_mode="reverse")
    return con
