"""Canonical setup table: one row per order the replay layer will simulate.

A row holds only facts known at or before ``order_creation_ts``. It never holds a trade outcome, a forward path or a
post-entry excursion. Any signal source can feed the engine by writing this table.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
import os
from pathlib import Path
from typing import Any, Sequence

import pandas as pd


@dataclass(frozen=True, slots=True)
class CanonicalSetup:
    setup_id: str
    session_date: date
    side: str                      # "buy" or "sell"
    instrument: str
    instrument_contract: str
    signal_ts: pd.Timestamp        # bar in which the signal condition was first observed
    confirm_ts: pd.Timestamp       # bar whose completion confirmed it
    order_creation_ts: pd.Timestamp
    entry_price: float
    structural_stop_price: float
    risk_points: float
    entry_ticks: int
    structural_stop_ticks: int
    risk_ticks: int
    is_roll_date: bool
    is_roll_adjacent: bool
    signal_version: str
    dataset_version: str = "v1.0-canonical"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CANONICAL_SETUP_COLUMNS = [
    "setup_id",
    "session_date",
    "side",
    "instrument",
    "instrument_contract",
    "signal_ts",
    "confirm_ts",
    "order_creation_ts",
    "entry_price",
    "structural_stop_price",
    "risk_points",
    "entry_ticks",
    "structural_stop_ticks",
    "risk_ticks",
    "is_roll_date",
    "is_roll_adjacent",
    "signal_version",
    "dataset_version",
]


def export_canonical_setups(setups: Sequence[CanonicalSetup], output_path: str | Path) -> Path:
    """Write canonical setups to a Parquet file (atomic replace)."""
    target_path = Path(output_path).resolve()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    rows = [s.to_dict() for s in setups]
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=CANONICAL_SETUP_COLUMNS)
    df = df[CANONICAL_SETUP_COLUMNS]

    temp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    df.to_parquet(temp_path, index=False, engine="pyarrow")
    os.replace(temp_path, target_path)
    return target_path
