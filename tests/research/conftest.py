"""Shared synthetic-market fixtures for the research feature-layer tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

NY = "America/New_York"


def cme_clock_index(start: str, end: str) -> pd.DatetimeIndex:
    """Every minute the CME equity-futures clock trades in [start, end) NY time."""
    index = pd.date_range(pd.Timestamp(start, tz=NY), pd.Timestamp(end, tz=NY), freq="min", inclusive="left")
    weekday = index.dayofweek
    minute = index.hour * 60 + index.minute
    open_mask = (
        ((weekday <= 3) & ((minute < 17 * 60) | (minute >= 18 * 60)))
        | ((weekday == 4) & (minute < 17 * 60))
        | ((weekday == 6) & (minute >= 18 * 60))
    )
    return index[open_mask]


def synthetic_market(
    start: str = "2024-01-07 18:00",
    end: str = "2024-01-20 00:00",
    seed: int = 11,
    drop_fraction: float = 0.002,
) -> dict[str, pd.DataFrame]:
    """Correlated NQ/ES random walks on the CME clock, tick-aligned, UTC-indexed.

    NQ and ES share a common factor plus independent noise, so they diverge often
    enough for the example signal to fire on both instruments. A few random minutes are dropped
    independently per instrument so non-common bars and incomplete windows occur.
    """
    rng = np.random.default_rng(seed)
    index = cme_clock_index(start, end)
    n = len(index)
    common = rng.normal(0.0, 1.0, n)
    frames: dict[str, pd.DataFrame] = {}
    for name, base_ticks, beta, idio, contract in (
        ("NQ", 16000 * 4, 3.0, 2.0, "NQH4"),
        ("ES", 4700 * 4, 1.0, 0.8, "ESH4"),
    ):
        steps = np.rint(beta * common + idio * rng.normal(0.0, 1.0, n)).astype(np.int64)
        close = base_ticks + np.cumsum(steps)
        open_ = np.concatenate([[base_ticks], close[:-1]])
        high = np.maximum(open_, close) + rng.geometric(0.5, n) - 1
        low = np.minimum(open_, close) - (rng.geometric(0.5, n) - 1)
        frame = pd.DataFrame(
            {
                "open": open_ * 0.25,
                "high": high * 0.25,
                "low": low * 0.25,
                "close": close * 0.25,
                "volume": rng.integers(1, 500, n),
                "symbol": contract,
            },
            index=index.tz_convert("UTC").rename("ts_event"),
        )
        keep = rng.random(n) >= drop_fraction
        frames[name] = frame.loc[keep]
    return frames


@pytest.fixture(scope="session")
def market() -> dict[str, pd.DataFrame]:
    return synthetic_market()
