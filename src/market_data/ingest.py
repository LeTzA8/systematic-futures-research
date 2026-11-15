"""Raw Databento DBN ingestion module for outright NQ and ES futures.

Reads .dbn.zst source files, validates integrity against provenance metadata,
extracts outright quarterly contracts, builds the daily-volume front contract schedule,
and applies it across native resolutions.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHICAGO = "America/Chicago"
NEW_YORK = "America/New_York"
UTC = "UTC"
OHLCV = ("open", "high", "low", "close", "volume")
PRICE_COLUMNS = ("open", "high", "low", "close")
ROOTS = ("NQ", "ES")
OUTRIGHT_RE = re.compile(r"^(NQ|ES)[HMUZ]\d$")


class IngestError(RuntimeError):
    """Raised when an ingestion invariant or file verification fails."""


@dataclass(frozen=True)
class SourceInspection:
    resolution: str
    path: str
    bytes: int
    sha256: str
    dbn_version: int
    dataset: str
    schema: str
    symbols: tuple[str, ...]
    start_utc: str
    end_utc_exclusive: str | None
    partial_count: int
    not_found_count: int
    mapping_count: int


def sha256_file(path: str | Path, *, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def _iso_utc(value: int | None) -> str | None:
    if value is None:
        return None
    return pd.Timestamp(value, unit="ns", tz=UTC).isoformat()


def inspect_source(
    path: str | Path,
    resolution: str,
    *,
    expected: Mapping[str, Any] | None = None,
    verify_hash: bool = False,
) -> SourceInspection:
    """Inspect and validate metadata from a Databento DBN archive."""
    try:
        import databento as db
    except ImportError as exc:
        raise IngestError(
            "Databento ingestion requires the 'databento' package; "
            "install requirements-preprocess.txt"
        ) from exc

    file_path = Path(path).resolve()
    if not file_path.is_file():
        raise IngestError(f"Missing {resolution} source file: {file_path}")

    actual_hash = sha256_file(file_path) if verify_hash else "not-computed"
    if expected and verify_hash:
        expected_hash = expected.get("sha256", "")
        if expected_hash and actual_hash.casefold() != expected_hash.casefold():
            raise IngestError(
                f"{resolution} source hash mismatch: expected {expected_hash}, "
                f"got {actual_hash}"
            )

    store = db.DBNStore.from_file(file_path)
    metadata = store.metadata
    inspection = SourceInspection(
        resolution=resolution,
        path=str(file_path),
        bytes=file_path.stat().st_size,
        sha256=actual_hash,
        dbn_version=int(metadata.version),
        dataset=str(metadata.dataset),
        schema=str(metadata.schema),
        symbols=tuple(str(symbol) for symbol in metadata.symbols),
        start_utc=_iso_utc(int(metadata.start)) or "",
        end_utc_exclusive=(
            _iso_utc(int(metadata.end)) if metadata.end is not None else None
        ),
        partial_count=len(metadata.partial),
        not_found_count=len(metadata.not_found),
        mapping_count=len(metadata.mappings),
    )

    if expected:
        checks = {}
        if "bytes" in expected:
            checks["bytes"] = inspection.bytes == int(expected["bytes"])
        if "dbn_version" in expected:
            checks["dbn_version"] = inspection.dbn_version == int(expected["dbn_version"])
        if "dataset" in expected:
            checks["dataset"] = inspection.dataset == expected["dataset"]
        if "schema" in expected:
            checks["schema"] = inspection.schema.casefold() == expected["schema"].casefold()
        if "symbols" in expected:
            checks["symbols"] = set(inspection.symbols) == set(expected["symbols"])
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise IngestError(
                f"{resolution} DBN metadata differs from expected configuration: {failed}"
            )

    return inspection


def _iter_dbn_chunks(store: Any, chunk_rows: int) -> Iterator[pd.DataFrame]:
    converted = store.to_df(count=chunk_rows, tz=UTC)
    if isinstance(converted, pd.DataFrame):
        yield converted
        return
    yield from converted


def _normalize_chunk_index(chunk: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(chunk.index, pd.DatetimeIndex):
        if "ts_event" not in chunk.columns:
            raise IngestError("DBN chunk has neither DatetimeIndex nor ts_event")
        chunk = chunk.set_index("ts_event")
    index = pd.DatetimeIndex(chunk.index)
    index = index.tz_localize(UTC) if index.tz is None else index.tz_convert(UTC)
    result = chunk.copy()
    result.index = index.rename("ts_event")
    return result


def read_outright_bars(
    path: str | Path,
    *,
    expected_schema: str,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    chunk_rows: int = 500_000,
) -> pd.DataFrame:
    """Stream a bounded set of outright NQ/ES records from one DBN archive."""
    if start_utc.tzinfo is None or end_utc.tzinfo is None:
        raise ValueError("Read bounds must be timezone-aware")
    if start_utc >= end_utc:
        raise ValueError("Read start must precede read end")

    try:
        import databento as db
    except ImportError as exc:
        raise IngestError("databento is required to read DBN") from exc

    store = db.DBNStore.from_file(Path(path))
    if str(store.metadata.schema).casefold() != expected_schema.casefold():
        raise IngestError(
            f"{path} schema is {store.metadata.schema}, expected {expected_schema}"
        )

    pieces: list[pd.DataFrame] = []
    required = set(OHLCV) | {"symbol"}
    for raw_chunk in _iter_dbn_chunks(store, chunk_rows):
        chunk = _normalize_chunk_index(raw_chunk)
        missing = sorted(required.difference(chunk.columns))
        if missing:
            raise IngestError(f"DBN chunk missing columns: {missing}")
        if len(chunk) and chunk.index.min() >= end_utc:
            break
        bounded = chunk.loc[(chunk.index >= start_utc) & (chunk.index < end_utc)]
        if bounded.empty:
            continue
        symbols = bounded["symbol"].astype("string")
        mask = symbols.str.fullmatch(OUTRIGHT_RE.pattern).fillna(False)
        if bool(mask.any()):
            selected = bounded.loc[mask, [*OHLCV, "symbol"]].copy()
            selected["root"] = selected["symbol"].astype(str).str[:2]
            pieces.append(selected)

    if not pieces:
        raise IngestError(
            f"No outright NQ/ES records in {path} for [{start_utc}, {end_utc})"
        )

    result = pd.concat(pieces, axis="index").sort_index(kind="stable")
    if result.index.has_duplicates:
        duplicate_columns = ["root", "symbol"]
        keyed = result.reset_index().duplicated(
            subset=["ts_event", *duplicate_columns], keep=False
        )
        if bool(keyed.any()):
            sample = result.reset_index().loc[keyed].head(3).to_dict("records")
            raise IngestError(f"Duplicate DBN bars after filtering: {sample}")
    return result


def build_front_schedule(raw_1m: pd.DataFrame) -> pd.DataFrame:
    """Build the daily-volume front contract schedule from authoritative 1m data.

    Follows the deterministic convention: maximum summed volume per root and UTC date;
    ties broken by lexical symbol order.
    """
    working = raw_1m.reset_index().copy()
    working["utc_date"] = pd.DatetimeIndex(working["ts_event"]).date
    totals = (
        working.groupby(["root", "utc_date", "symbol"], observed=True)["volume"]
        .sum()
        .rename("daily_volume")
        .reset_index()
    )
    chosen = (
        totals.sort_values(
            ["root", "utc_date", "daily_volume", "symbol"],
            ascending=[True, True, False, True],
            kind="stable",
        )
        .drop_duplicates(["root", "utc_date"], keep="first")
        .rename(columns={"symbol": "front_symbol"})
        .sort_values(["root", "utc_date"], kind="stable")
        .reset_index(drop=True)
    )
    if chosen.empty:
        raise IngestError("Front-contract schedule is empty")
    return chosen


def apply_front_schedule(
    raw: pd.DataFrame,
    schedule: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Filter raw outright bars to the authoritative front contract for each instrument."""
    working = raw.reset_index().copy()
    working["utc_date"] = pd.DatetimeIndex(working["ts_event"]).date
    merged = working.merge(
        schedule.loc[:, ["root", "utc_date", "front_symbol"]],
        on=["root", "utc_date"],
        how="left",
        validate="many_to_one",
    )
    selected = merged.loc[merged["symbol"].eq(merged["front_symbol"])].copy()
    result: dict[str, pd.DataFrame] = {}
    for root in ROOTS:
        frame = selected.loc[selected["root"].eq(root)].copy()
        frame = frame.set_index("ts_event").sort_index(kind="stable")
        if frame.empty:
            raise IngestError(f"Front schedule selected no {root} records")
        if frame.index.has_duplicates:
            duplicate = frame.index[frame.index.duplicated(keep=False)][0]
            raise IngestError(
                f"Front schedule leaves duplicate {root} timestamp {duplicate}"
            )
        result[root] = frame.loc[:, [*OHLCV, "symbol"]]
    return result


def build_roll_sessions(front_1m: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Identify roll dates and adjacent sessions during the RTH entry window."""
    rows: list[dict[str, Any]] = []
    for root in ROOTS:
        frame = front_1m[root]
        local = frame.index.tz_convert(CHICAGO)
        minute = local.hour * 60 + local.minute
        mask = (minute >= 8 * 60 + 30) & (minute < 9 * 60 + 15)
        entry = frame.loc[mask, ["symbol"]].copy()
        entry["session_date"] = local[mask].date
        counts = (
            entry.reset_index()
            .groupby(["session_date", "symbol"], observed=True)
            .size()
            .rename("bar_count")
            .reset_index()
        )
        chosen = (
            counts.sort_values(
                ["session_date", "bar_count", "symbol"],
                ascending=[True, False, True],
                kind="stable",
            )
            .drop_duplicates("session_date", keep="first")
            .sort_values("session_date", kind="stable")
            .reset_index(drop=True)
        )
        chosen["root"] = root
        chosen["is_roll_date"] = chosen["symbol"].ne(chosen["symbol"].shift())
        if len(chosen):
            chosen.loc[0, "is_roll_date"] = False
        adjacent = np.zeros(len(chosen), dtype=bool)
        for position in np.flatnonzero(chosen["is_roll_date"].to_numpy()):
            adjacent[max(0, position - 1) : min(len(chosen), position + 2)] = True
        chosen["is_roll_adjacent"] = adjacent
        rows.extend(chosen.to_dict("records"))
    return pd.DataFrame(rows).sort_values(
        ["session_date", "root"], kind="stable"
    ).reset_index(drop=True)
