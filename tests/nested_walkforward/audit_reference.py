"""Independent references for the Level A audit: written from the DOCUMENTED rules, importing nothing from ``src``.

Everything here is a second implementation of a rule the production code also implements, so agreement is evidence and not a
tautology.  The production helpers they shadow:

* the session calendar            ``src.research.session_calendar.cme_equity_session_dates``  (weekdays minus New Year's Day,
                                   Christmas Day, observed on the adjacent weekday, and Good Friday)
* eligible account starts         ``src.nested_walkforward.folds.segment_starts``
* the session label of a bar      ``session_coverage`` (bars from 18:00 New York belong to the NEXT session date)
* the lexicographic ranking       ``src.nested_walkforward.selection``  (written here with a comparator, not a key tuple)
* the study digests               ``src.nested_walkforward.manifest.digest``

The calendar uses ``dateutil.easter`` for Good Friday (the production code has its own Meeus implementation), so a regression in
either would show up as a disagreement.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import cmp_to_key
import hashlib
import json
from typing import Any, Iterable, Optional, Sequence

from dateutil.easter import easter

WINDOW_DAYS = 30


# --- calendar ---------------------------------------------------------------------------------------------------------------------


def observed(day: date) -> date:
    """A fixed-date holiday that falls on a weekend is observed on the adjacent weekday: Saturday -> Friday, Sunday -> Monday."""
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def closures(first_year: int, last_year: int) -> set[date]:
    out: set[date] = set()
    for year in range(first_year - 1, last_year + 2):
        out.add(observed(date(year, 1, 1)))
        out.add(observed(date(year, 12, 25)))
        out.add(easter(year) - timedelta(days=2))             # Good Friday
    return out


def sessions(start: date, end: date) -> list[date]:
    """Every session date in ``[start, end]``: a weekday that is not a full closure."""
    closed = closures(start.year, end.year)
    out, day = [], start
    while day <= end:
        if day.weekday() < 5 and day not in closed:
            out.append(day)
        day += timedelta(days=1)
    return out


def starts(seg_start: date, seg_end: date, coverage_start: date, coverage_end: date, window: int = WINDOW_DAYS) -> list[date]:
    """Account starts whose whole ``[D, D + window - 1]`` path lies inside the segment AND inside the data's coverage."""
    lo = max(seg_start, coverage_start)
    hi = min(seg_end, coverage_end)
    return [d for d in sessions(lo, hi) if d + timedelta(days=window - 1) <= hi]


def window_days(start: date, window: int = WINDOW_DAYS) -> tuple[date, date]:
    """The first and last calendar day of a window: 30 calendar days, both ends included."""
    return start, start + timedelta(days=window - 1)


def in_window(day: date, start: date, window: int = WINDOW_DAYS) -> bool:
    first, last = window_days(start, window)
    return first <= day <= last


def session_of_bar(ts: Any) -> date:
    """CME equity session of a UTC instant: New York local date, +1 day from 18:00 New York."""
    import pandas as pd

    local = pd.Timestamp(ts).tz_convert("America/New_York")
    return local.date() + timedelta(days=1 if local.hour >= 18 else 0)


def coverage_from_bars(con: Any, *, upto: Optional[date] = None) -> tuple[date, date]:
    """First and last session covered by the bars, computed in pandas rather than SQL."""
    frame = con.execute("SELECT ts_event FROM bars_1m").df()
    labels = sorted({session_of_bar(ts) for ts in frame["ts_event"]})
    if upto is not None:
        labels = [d for d in labels if d <= upto]
    return labels[0], labels[-1]


# --- digests -----------------------------------------------------------------------------------------------------------------------


def stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def starts_hash(days: Iterable[date]) -> str:
    return digest([str(d) for d in days])


# --- ranking ------------------------------------------------------------------------------------------------------------------------

EXIT_ORDER = ("fixed_2r", "fixed_3r", "managed_3r")


def _cmp(a: Any, b: Any) -> int:
    return (a > b) - (a < b)


def cents(mean_pnl: float) -> int:
    """Mean ending P&L in whole cents: round half to even on the cent, as ``round()`` does."""
    return int(round(mean_pnl * 100))


def compare_arms(x: dict[str, Any], y: dict[str, Any]) -> int:
    """Training-stage order: more passes, fewer failures, higher mean P&L (cents), more support, then the key."""
    for field, better in (("passed", "high"), ("failed", "low")):
        if x[field] != y[field]:
            return _cmp(y[field], x[field]) if better == "high" else _cmp(x[field], y[field])
    if cents(x["mean_pnl"]) != cents(y["mean_pnl"]):
        return _cmp(cents(y["mean_pnl"]), cents(x["mean_pnl"]))
    if x["support"] != y["support"]:
        return _cmp(y["support"], x["support"])
    return _cmp(x["key"], y["key"])


def compare_deployments(x: dict[str, Any], y: dict[str, Any]) -> int:
    """Deployment-stage order: the same first four components, then the candidate's training rank, the fixed exit order, the key."""
    for field, better in (("passed", "high"), ("failed", "low")):
        if x[field] != y[field]:
            return _cmp(y[field], x[field]) if better == "high" else _cmp(x[field], y[field])
    if cents(x["mean_pnl"]) != cents(y["mean_pnl"]):
        return _cmp(cents(y["mean_pnl"]), cents(x["mean_pnl"]))
    if x["support"] != y["support"]:
        return _cmp(y["support"], x["support"])
    if x["training_rank"] != y["training_rank"]:
        return _cmp(x["training_rank"], y["training_rank"])
    if x["exit"] != y["exit"]:
        return _cmp(EXIT_ORDER.index(x["exit"]), EXIT_ORDER.index(y["exit"]))
    return _cmp(x["key"], y["key"])


def rank_arms(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=cmp_to_key(compare_arms))


def rank_deployments(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=cmp_to_key(compare_deployments))


def eligible(row: dict[str, Any], *, min_support: int, min_starts: int) -> bool:
    return row["evaluations"] >= min_starts and row["support"] >= min_support
