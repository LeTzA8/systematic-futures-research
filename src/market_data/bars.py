"""Canonical bar aggregation, reconciliation, and partitioned Parquet storage.

Guarantees pure market data bars without simulator-specific mutations or artificial cutoff bars.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROOTS = ("NQ", "ES")
PRICE_COLUMNS = ("open", "high", "low", "close")
OHLCV = ("open", "high", "low", "close", "volume")


def aggregate_seconds_to_minutes(
    frames_1s: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Aggregate 1-second bars into standard left-labeled 1-minute OHLCV bars.

    Each 1m bar at timestamp T covers [T, T + 1m).
    """
    result: dict[str, pd.DataFrame] = {}
    aggregation = {
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
        "symbol": "first",
    }
    for root, frame in frames_1s.items():
        minute = frame.resample(
            "1min", origin="epoch", closed="left", label="left"
        ).agg(aggregation)
        minute = minute.dropna(subset=list(PRICE_COLUMNS))
        minute.index = minute.index.rename("ts_event")
        result[root] = minute
    return result


def reconcile_minute_bars(
    native: Mapping[str, pd.DataFrame],
    derived: Mapping[str, pd.DataFrame],
    *,
    tick_size: float = 0.25,
    sample_limit: int = 25,
) -> dict[str, Any]:
    """Reconcile native 1m bars against 1s-aggregated 1m bars."""
    report: dict[str, Any] = {"roots": {}, "passed": True}
    for root in ROOTS:
        left = native[root]
        right = derived[root]
        common = left.index.intersection(right.index).sort_values()
        missing_native = right.index.difference(left.index)
        missing_derived = left.index.difference(right.index)
        mismatches: list[dict[str, Any]] = []
        if len(common):
            for column in PRICE_COLUMNS:
                left_ticks = np.rint(left.loc[common, column].to_numpy() / tick_size)
                right_ticks = np.rint(right.loc[common, column].to_numpy() / tick_size)
                bad = np.flatnonzero(left_ticks != right_ticks)
                for position in bad[: max(0, sample_limit - len(mismatches))]:
                    timestamp = common[int(position)]
                    mismatches.append(
                        {
                            "timestamp": str(timestamp),
                            "column": column,
                            "native": float(left.at[timestamp, column]),
                            "derived": float(right.at[timestamp, column]),
                        }
                    )
            left_volume = left.loc[common, "volume"].to_numpy(dtype=float)
            right_volume = right.loc[common, "volume"].to_numpy(dtype=float)
            volume_bad = np.flatnonzero(~np.isclose(left_volume, right_volume))
        else:
            volume_bad = np.array([], dtype=int)

        root_pass = (
            len(missing_native) == 0
            and len(missing_derived) == 0
            and not mismatches
            and len(volume_bad) == 0
        )
        report["roots"][root] = {
            "native_bars": len(left),
            "derived_bars": len(right),
            "common_bars": len(common),
            "missing_from_native": len(missing_native),
            "missing_from_derived": len(missing_derived),
            "price_mismatch_samples": mismatches,
            "volume_mismatch_count": int(len(volume_bad)),
            "passed": root_pass,
        }
        report["passed"] = bool(report["passed"] and root_pass)
    return report


def export_canonical_bars(
    frames: Mapping[str, pd.DataFrame],
    resolution: str,
    output_dir: str | Path,
) -> list[Path]:
    """Write canonical bars to partitioned Parquet files by instrument and year.

    Pure market data only: no 15:10 cutoff alterations or simulation artifacts.
    """
    base_dir = Path(output_dir) / resolution
    written_files: list[Path] = []

    for root, frame in frames.items():
        if frame.empty:
            continue
        df = frame.copy().reset_index()
        # Ensure standard column names
        df["instrument"] = root
        df["contract"] = df["symbol"]
        df["year"] = pd.DatetimeIndex(df["ts_event"]).year

        # Standard column order
        cols = [
            "ts_event",
            "instrument",
            "contract",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "year",
        ]
        df_clean = df[cols].copy()

        for year, group in df_clean.groupby("year"):
            partition_dir = base_dir / f"instrument={root}" / f"year={year}"
            partition_dir.mkdir(parents=True, exist_ok=True)
            target_file = partition_dir / "bars.parquet"
            temp_file = partition_dir / f".bars.{os.getpid()}.tmp"

            group.drop(columns=["instrument"], inplace=False).to_parquet(
                temp_file, index=False, engine="pyarrow"
            )
            os.replace(temp_file, target_file)
            written_files.append(target_file)

    return written_files
