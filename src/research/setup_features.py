"""Entry-time feature layer for canonical setups.

    canonical_setups.parquet  +  canonical 1m bars (Parquet)
                  |
                  v
      deterministic per-setup feature builder (this module)
                  |
                  v
      DuckDB `setup_features` (derived, rebuildable, keyed by setup_id)

The feature layer answers one question: *what was objectively true at order_creation_ts?* It never reads execution
outcomes (fixed_r_results, fill prices) and never writes to canonical data.

Look-ahead rule
---------------
Every feature is computed from ``known`` bars only: traded-instrument 1m bars with ``ts_event < order_creation_ts``
(the bar that *starts* at order_creation_ts is excluded). Historical windows are therefore
``[order_creation_ts - N minutes, order_creation_ts)``.

Units
-----
Price distances are integer ticks (0.25 points for ES and NQ); a price that is not tick-aligned is rejected, not
rounded. ``return_30m`` is a decimal proportion (0.0032 == +0.32%).

Usage
-----
    python -m src.research.setup_features --rebuild     # build + validate + replace table
    python -m src.research.setup_features --check       # build + validate, write nothing
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time
import hashlib
import json
from pathlib import Path
import sys
import time as wall_time
from typing import Any, Mapping

import duckdb
import pandas as pd

from src.research.feature_schema import (
    FEATURE_COLUMN_TYPES,
    FEATURE_COLUMNS,
    FEATURE_VERSION,
    TABLE_COLUMNS,
    replace_setup_features,
)
from src.research_db import (
    DEFAULT_BARS_1M_PATTERN,
    DEFAULT_DB_PATH,
    DEFAULT_SETUPS_PARQUET,
)

MINUTE = pd.Timedelta(minutes=1)
RETURN_WINDOW_MINUTES = 30
RANGE_WINDOW_MINUTES = 60
NEW_YORK = "America/New_York"
TICK_SIZE = 0.25

# Bars loaded before each chunk of sessions; must exceed the longest feature window.
LOOKBACK_MARGIN = pd.Timedelta(days=2)


def _ticks(value: float) -> int:
    scaled = float(value) / TICK_SIZE
    rounded = int(round(scaled))
    if abs(scaled - rounded) > 1e-8:
        raise ValueError(f"Price {value} is not aligned to tick size {TICK_SIZE}")
    return rounded


@dataclass(frozen=True)
class SetupFeatures:
    """One row of `setup_features`. None means "not derivable", never a default."""

    setup_id: str
    feature_version: str
    minutes_since_open: int | None = None
    return_30m: float | None = None
    range_60m_ticks: int | None = None


@dataclass
class FeatureComputation:
    """Features for one setup plus everything needed to audit them."""

    features: SetupFeatures
    null_reasons: dict[str, str] = field(default_factory=dict)
    issues: list[tuple[str, str]] = field(default_factory=list)  # (check, detail)
    max_bar_ts_used: pd.Timestamp | None = None


# ---------------------------------------------------------------------------
# Per-setup computation
# ---------------------------------------------------------------------------


def _utc(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _is_whole_minute(ts: pd.Timestamp) -> bool:
    return ts.second == 0 and ts.microsecond == 0 and ts.nanosecond == 0


def _trailing_window(known: pd.DataFrame, end: pd.Timestamp, minutes: int) -> pd.DataFrame:
    """Bars in [end - minutes, end) from an already-truncated frame."""
    start_pos = int(known.index.searchsorted(end - pd.Timedelta(minutes=minutes), side="left"))
    return known.iloc[start_pos:]


def _window_null_reason(window: pd.DataFrame, minutes: int) -> str | None:
    """Missing-bar policy: no forward fill; a window must be complete and one contract."""
    if len(window) != minutes:
        return f"incomplete_{minutes}m_window"
    if "contract" in window.columns and window["contract"].nunique(dropna=False) > 1:
        return "contract_change_in_window"
    return None


def compute_setup_features(setup: Mapping[str, Any], traded_bars: pd.DataFrame) -> FeatureComputation:
    """Compute every derived feature for one canonical setup.

    ``traded_bars`` are the traded instrument's canonical 1m bars (tz-aware index, open/high/low/close, optional
    contract). They are truncated to ``ts < order_creation_ts`` before anything is read.
    """
    setup_id = str(setup["setup_id"])
    values: dict[str, Any] = {}
    null_reasons: dict[str, str] = {}
    issues: list[tuple[str, str]] = []
    used: list[pd.Timestamp] = []

    def fail(check: str, detail: str) -> None:
        issues.append((check, detail))

    signal_ts = _utc(setup["signal_ts"])
    confirm_ts = _utc(setup["confirm_ts"])
    order_ts = _utc(setup["order_creation_ts"])

    # The only bars any feature may read.
    known = traded_bars.iloc[: int(traded_bars.index.searchsorted(order_ts, side="left"))]

    # --- timing -----------------------------------------------------------
    if not all(_is_whole_minute(ts) for ts in (signal_ts, confirm_ts, order_ts)):
        fail("timestamp_not_minute_aligned", f"{signal_ts} / {confirm_ts} / {order_ts}")
    if not signal_ts <= confirm_ts < order_ts:
        fail("timing_order_invalid", f"signal={signal_ts} confirm={confirm_ts} order={order_ts}")
    if order_ts != confirm_ts + MINUTE:
        fail("order_creation_not_confirm_plus_1m", f"confirm={confirm_ts} order={order_ts}")
    if "contract" in known.columns and setup.get("instrument_contract") and confirm_ts in known.index:
        bar_contract = str(known.at[confirm_ts, "contract"])
        if bar_contract != str(setup["instrument_contract"]):
            fail("contract_mismatch", f"bar={bar_contract} canonical={setup['instrument_contract']}")

    # --- time since the 09:30 New York open ---------------------------------
    session_date = setup["session_date"]
    if isinstance(session_date, (datetime, pd.Timestamp)):
        session_date = pd.Timestamp(session_date).date()
    ny_open = pd.Timestamp(datetime.combine(session_date, time(9, 30)), tz=NEW_YORK)
    if order_ts.tz_convert(NEW_YORK).date() != session_date:
        fail("session_date_mismatch", f"order_ts={order_ts} session_date={session_date}")
        null_reasons["minutes_since_open"] = "session_date_mismatch"
    else:
        values["minutes_since_open"] = int((order_ts - ny_open) // MINUTE)

    # --- trailing context windows ------------------------------------------
    window_30 = _trailing_window(known, order_ts, RETURN_WINDOW_MINUTES)
    reason = _window_null_reason(window_30, RETURN_WINDOW_MINUTES)
    if reason:
        null_reasons["return_30m"] = reason
    else:
        used.extend(window_30.index)
        values["return_30m"] = float(window_30["close"].iloc[-1]) / float(window_30["open"].iloc[0]) - 1.0

    window_60 = _trailing_window(known, order_ts, RANGE_WINDOW_MINUTES)
    reason = _window_null_reason(window_60, RANGE_WINDOW_MINUTES)
    if reason:
        null_reasons["range_60m_ticks"] = reason
    else:
        used.extend(window_60.index)
        try:
            values["range_60m_ticks"] = _ticks(window_60["high"].max()) - _ticks(window_60["low"].min())
        except ValueError as exc:
            fail("bar_price_not_tick_aligned", str(exc))
            null_reasons["range_60m_ticks"] = "bar_price_not_tick_aligned"

    max_used = max(used) if used else None
    if max_used is not None and max_used >= order_ts:
        fail("lookahead_bar_used", f"max_bar_ts_used={max_used} order_creation_ts={order_ts}")

    return FeatureComputation(
        features=SetupFeatures(setup_id=setup_id, feature_version=FEATURE_VERSION, **values),
        null_reasons=null_reasons,
        issues=issues,
        max_bar_ts_used=max_used,
    )


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def load_canonical_setups(setups_path: str | Path = DEFAULT_SETUPS_PARQUET) -> pd.DataFrame:
    frame = pd.read_parquet(setups_path)
    for column in ("signal_ts", "confirm_ts", "order_creation_ts"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    frame["session_date"] = pd.to_datetime(frame["session_date"]).dt.date
    return frame


def load_bars_1m(
    bars_pattern: str | Path,
    instrument: str,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
) -> pd.DataFrame:
    """Canonical 1m bars for one instrument in [start_utc, end_utc), UTC index."""
    con = duckdb.connect()
    try:
        con.execute("SET TimeZone='UTC'")
        pattern = Path(bars_pattern).resolve().as_posix().replace("'", "''")
        frame = con.execute(
            f"""
            SELECT ts_event, open, high, low, close, volume, contract
            FROM read_parquet('{pattern}', hive_partitioning=1)
            WHERE instrument = ?
              AND year BETWEEN ? AND ?
              AND ts_event >= ? AND ts_event < ?
            ORDER BY ts_event
            """,
            [instrument, start_utc.year, end_utc.year, start_utc, end_utc],
        ).df()
    finally:
        con.close()
    frame["ts_event"] = pd.to_datetime(frame["ts_event"], utc=True)
    return frame.set_index("ts_event")


@dataclass
class BuildResult:
    rows: pd.DataFrame
    report: dict[str, Any]

    @property
    def validation_failures(self) -> int:
        return int(sum(self.report["validation"]["failures_by_check"].values()))


def _chunk_by_year(setups: pd.DataFrame) -> list[pd.DataFrame]:
    years = pd.Series([d.year for d in setups["session_date"]], index=setups.index)
    return [group for _, group in setups.groupby(years, sort=True)]


def build_setup_features(
    setups: pd.DataFrame,
    *,
    bars_pattern: str | Path = DEFAULT_BARS_1M_PATTERN,
    log: Any = print,
) -> BuildResult:
    """Compute features for every row of ``setups`` (canonical schema).

    Pure with respect to storage: reads canonical bars, returns rows + report, writes nothing.
    """
    started = wall_time.perf_counter()
    feature_rows: list[dict[str, Any]] = []
    null_reasons: dict[str, Counter] = {name: Counter() for name in FEATURE_COLUMNS}
    issues: list[tuple[str | None, str, str]] = []
    lookahead_checked = 0

    duplicate_ids = sorted(setups.loc[setups["setup_id"].duplicated(), "setup_id"].unique())
    for setup_id in duplicate_ids:
        issues.append((setup_id, "duplicate_canonical_setup_id", "setup_id appears more than once"))

    for chunk in _chunk_by_year(setups):
        first_day = min(chunk["session_date"])
        last_day = max(chunk["session_date"])
        start_utc = pd.Timestamp(first_day, tz="UTC") - LOOKBACK_MARGIN
        end_utc = pd.Timestamp(last_day, tz="UTC") + pd.Timedelta(days=2)
        frames = {
            inst: load_bars_1m(bars_pattern, inst, start_utc, end_utc)
            for inst in sorted(chunk["instrument"].unique())
        }
        for setup in chunk.to_dict("records"):
            result = compute_setup_features(setup, frames[setup["instrument"]])
            lookahead_checked += 1
            feature_rows.append(asdict(result.features))
            for name in FEATURE_COLUMNS:
                if getattr(result.features, name) is None:
                    null_reasons[name][result.null_reasons.get(name, "unexplained")] += 1
            for check, detail in result.issues:
                issues.append((setup["setup_id"], check, detail))
        log(f"  {first_day.year}: {len(chunk):>5} setups ({wall_time.perf_counter() - started:6.1f}s elapsed)")

    rows = pd.DataFrame(feature_rows, columns=list(TABLE_COLUMNS))
    rows = rows.sort_values("setup_id", kind="stable").reset_index(drop=True)
    for name, sql_type in FEATURE_COLUMN_TYPES:
        if sql_type == "INTEGER":
            rows[name] = rows[name].astype("Int64")

    canonical_ids = set(setups["setup_id"])
    feature_ids = set(rows["setup_id"])
    failures_by_check = Counter(check for _, check, _ in issues)
    report = {
        "feature_version": FEATURE_VERSION,
        "canonical_setups": int(len(setups)),
        "feature_rows": int(len(rows)),
        "missing_setup_ids": sorted(canonical_ids - feature_ids),
        "extra_setup_ids": sorted(feature_ids - canonical_ids),
        "duplicate_feature_setup_ids": sorted(rows.loc[rows["setup_id"].duplicated(), "setup_id"]),
        "coverage": {
            "risk_ticks (canonical passthrough)": {
                "non_null": int(setups["risk_ticks"].notna().sum()),
                "null": int(setups["risk_ticks"].isna().sum()),
                "null_reasons": {},
            },
            **{
                name: {
                    "non_null": int(rows[name].notna().sum()),
                    "null": int(rows[name].isna().sum()),
                    "null_reasons": dict(null_reasons[name].most_common()),
                }
                for name in FEATURE_COLUMNS
            },
        },
        "validation": {
            "failures_by_check": dict(failures_by_check.most_common()),
            "failure_samples": [
                {"setup_id": sid, "check": check, "detail": detail} for sid, check, detail in issues[:25]
            ],
            "lookahead_checked_setups": lookahead_checked,
        },
        "build_seconds": round(wall_time.perf_counter() - started, 2),
    }
    return BuildResult(rows=rows, report=report)


def format_report(report: dict[str, Any]) -> str:
    total = report["canonical_setups"]
    lines = [
        f"Feature version:   {report['feature_version']}",
        f"Canonical setups:  {total:,}",
        f"Feature rows:      {report['feature_rows']:,}",
        f"Missing IDs: {len(report['missing_setup_ids'])}   Extra IDs: {len(report['extra_setup_ids'])}   "
        f"Duplicate IDs: {len(report['duplicate_feature_setup_ids'])}",
        "",
        f"{'feature':<44}{'non-null':>18}{'null':>8}  null reasons",
    ]
    for name, cov in report["coverage"].items():
        reasons = ", ".join(f"{r}={n:,}" for r, n in cov["null_reasons"].items())
        lines.append(f"{name:<44}{cov['non_null']:>9,} / {total:<6,}{cov['null']:>8,}  {reasons}")
    lines += [
        "",
        f"Look-ahead check: {report['validation']['lookahead_checked_setups']:,} setups checked "
        "(max bar ts used < order_creation_ts)",
    ]
    failures = report["validation"]["failures_by_check"]
    if failures:
        lines.append("VALIDATION FAILURES:")
        lines += [f"  {check}: {count:,}" for check, count in failures.items()]
        lines += [f"    e.g. {s['setup_id']}: {s['check']} ({s['detail']})" for s in report["validation"]["failure_samples"][:10]]
    else:
        lines.append("Validation failures: none")
    lines.append(f"Build time: {report['build_seconds']:.1f}s")
    return "\n".join(lines)


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rebuild_setup_features(
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
    setups_path: str | Path = DEFAULT_SETUPS_PARQUET,
    bars_pattern: str | Path = DEFAULT_BARS_1M_PATTERN,
    write: bool = True,
    allow_validation_failures: bool = False,
    start_date: date | None = None,
    end_date: date | None = None,
    log: Any = print,
) -> BuildResult:
    """Build features for all canonical setups and (optionally) replace the table."""
    setups = load_canonical_setups(setups_path)
    partial = start_date is not None or end_date is not None
    if partial:
        if write:
            raise ValueError("A date-restricted build cannot be written: the table must cover every setup.")
        mask = pd.Series(True, index=setups.index)
        if start_date is not None:
            mask &= setups["session_date"] >= start_date
        if end_date is not None:
            mask &= setups["session_date"] <= end_date
        setups = setups.loc[mask].reset_index(drop=True)

    log(f"Building setup_features {FEATURE_VERSION} for {len(setups):,} canonical setups...")
    result = build_setup_features(setups, bars_pattern=bars_pattern, log=log)
    log("")
    log(format_report(result.report))

    if not write:
        return result
    if result.validation_failures and not allow_validation_failures:
        raise RuntimeError(
            f"{result.validation_failures} validation failure(s); setup_features NOT written. "
            "Fix the data or rerun with --allow-validation-failures."
        )

    try:
        con = duckdb.connect(str(db_path))
    except duckdb.IOException as exc:
        raise RuntimeError(
            f"Cannot open {db_path} for writing (is the dashboard running? DuckDB allows one writer). {exc}"
        ) from exc
    try:
        replace_setup_features(
            con,
            result.rows,
            {
                "feature_version": FEATURE_VERSION,
                "built_at": pd.Timestamp.now(tz="UTC"),
                "canonical_setups": result.report["canonical_setups"],
                "feature_rows": result.report["feature_rows"],
                "canonical_setups_sha256": _sha256(setups_path),
                "signal_version": str(setups["signal_version"].iloc[0]) if len(setups) else None,
                "build_seconds": result.report["build_seconds"],
                "report_json": json.dumps(result.report, default=str),
            },
        )
        written = con.execute("SELECT count(*) FROM setup_features").fetchone()[0]
    finally:
        con.close()
    log(f"Wrote setup_features: {written:,} rows x {len(TABLE_COLUMNS)} columns -> {db_path}")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the derived setup_features table.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rebuild", action="store_true", help="Build, validate and replace setup_features.")
    mode.add_argument("--check", action="store_true", help="Build and validate only; write nothing.")
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH))
    parser.add_argument("--setups-path", default=str(DEFAULT_SETUPS_PARQUET))
    parser.add_argument("--bars-1m-pattern", default=str(DEFAULT_BARS_1M_PATTERN))
    parser.add_argument("--start-date", default=None, help="--check only: restrict to sessions on/after this date.")
    parser.add_argument("--end-date", default=None, help="--check only: restrict to sessions on/before this date.")
    parser.add_argument("--allow-validation-failures", action="store_true")
    parser.add_argument("--report-json", default=None, help="Also write the build report to this path.")
    args = parser.parse_args(argv)

    try:
        result = rebuild_setup_features(
            db_path=args.db_path,
            setups_path=args.setups_path,
            bars_pattern=args.bars_1m_pattern,
            write=args.rebuild,
            allow_validation_failures=args.allow_validation_failures,
            start_date=date.fromisoformat(args.start_date) if args.start_date else None,
            end_date=date.fromisoformat(args.end_date) if args.end_date else None,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(result.report, indent=2, default=str), encoding="utf-8")
    return 1 if result.validation_failures else 0


if __name__ == "__main__":
    sys.exit(main())
