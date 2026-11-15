"""Chronological fold geometry: training, inner validation and outer test, with strict account-window containment.

Each fold of test year ``Y`` is three calendar segments, contiguous and non-overlapping::

    training    first covered session ... Dec 31 of Y-2        (Research-style candidate selection)
    inner       Jan 1 .. Dec 31 of Y-1                          (deployment / exit-policy selection)
    outer       Jan 1 .. Dec 31 of Y                            (evaluated once, on the frozen choice)

Segments are inclusive session-date ranges; ``Segment.half_open()`` gives the equivalent ``[start, end + 1 day)``.

Account windows.  A prop evaluation is a 30-calendar-day path ``[D, D + 29]``.  A path that started near the end of a segment would
settle trades from the NEXT segment, so every account start is required to fit entirely inside the segment that uses it:
``start >= segment.start`` and ``start + 29 days <= segment.end``.  This is the shared ``get_eligible_start_dates`` rule; no
other start generator exists here.  Disjoint start DATES are not disjoint OUTCOME windows, which is why containment, not
disjointness, is the criterion that is tested.

Coverage.  Which folds exist depends on data AVAILABILITY only (never on an outcome): a test year must be complete, and the
inner year and a minimum training span must exist before it.  Coverage handed to a segment is cut at the segment's own end.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Optional, Sequence

from src.nested_walkforward.manifest import MAX_FOLDS, ManifestError, digest
from src.research.path_simulator import EVALUATION_WINDOW_DAYS, get_eligible_start_dates

ONE_DAY = timedelta(days=1)
YEAR_COMPLETE_FROM_DAY = (12, 24)          # a year is complete once coverage reaches Dec 24 (the last sessions of a year)


class FoldError(ManifestError):
    """A requested fold cannot exist (a user error: wrong year, too little history or incomplete data)."""


@dataclass(frozen=True)
class Segment:
    name: str
    start: date          # inclusive
    end: date            # inclusive

    def contains(self, day: date) -> bool:
        return self.start <= day <= self.end

    def half_open(self) -> tuple[date, date]:
        """``[start, end + 1 day)``: the same range as a half-open interval."""
        return self.start, self.end + ONE_DAY

    def window_fits(self, start: date, window_days: int = EVALUATION_WINDOW_DAYS) -> bool:
        """The whole ``[start, start + window_days)`` evaluation window lies inside this segment."""
        return self.start <= start and start + timedelta(days=window_days) <= self.end + ONE_DAY

    def to_dict(self) -> dict[str, str]:
        return {"start": str(self.start), "end": str(self.end)}


@dataclass(frozen=True)
class FoldSpec:
    test_year: int
    training: Segment
    inner: Segment
    outer: Segment

    @property
    def fold_id(self) -> str:
        return "FOLD-" + digest([self.training.to_dict(), self.inner.to_dict(), self.outer.to_dict()])[:12]

    @property
    def selection_cutoff(self) -> date:
        """The last session whose data selection may see.  Nothing after it influences a choice."""
        return self.inner.end

    def segments(self) -> tuple[Segment, Segment, Segment]:
        return self.training, self.inner, self.outer

    def to_dict(self) -> dict[str, Any]:
        return {"fold_id": self.fold_id, "test_year": self.test_year, "training": self.training.to_dict(),
                "inner": self.inner.to_dict(), "outer": self.outer.to_dict(), "selection_cutoff": str(self.selection_cutoff)}


def year_complete(year: int, coverage_start: date, coverage_end: date) -> bool:
    """A calendar year with coverage from its first day to (at least) its last sessions."""
    return coverage_start <= date(year, 1, 1) and coverage_end >= date(year, *YEAR_COMPLETE_FROM_DAY)


def complete_years(coverage_start: date, coverage_end: date) -> list[int]:
    return [y for y in range(coverage_start.year, coverage_end.year + 1) if year_complete(y, coverage_start, coverage_end)]


def eligible_test_years(coverage_start: date, coverage_end: date, min_training_years: int) -> list[int]:
    """Years that can be a test year: complete, with a complete inner year and enough earlier history for training."""
    out = []
    for year in complete_years(coverage_start, coverage_end):
        if year_complete(year - 1, coverage_start, coverage_end):
            training_end = date(year - 2, 12, 31)
            if training_end >= coverage_start and (training_end - coverage_start).days >= 365.25 * min_training_years:
                out.append(year)
    return out


def build_fold(test_year: int, coverage_start: date, coverage_end: date, min_training_years: int) -> FoldSpec:
    if isinstance(test_year, bool) or not isinstance(test_year, int):
        raise FoldError("a test year must be an integer")
    valid = eligible_test_years(coverage_start, coverage_end, min_training_years)
    if test_year not in valid:
        raise FoldError(
            f"Test year {test_year} cannot be a fold: it needs complete data for {test_year} and {test_year - 1} and at least "
            f"{min_training_years} year(s) of training before {test_year - 1}. Available test years: "
            f"{valid[0]}-{valid[-1]}" if valid else f"Test year {test_year} cannot be a fold: no year has enough history")
    return FoldSpec(
        test_year=test_year,
        training=Segment("training", coverage_start, date(test_year - 2, 12, 31)),
        inner=Segment("inner", date(test_year - 1, 1, 1), date(test_year - 1, 12, 31)),
        outer=Segment("outer", date(test_year, 1, 1), date(test_year, 12, 31)))


def build_schedule(test_years: Sequence[int], coverage_start: date, coverage_end: date, min_training_years: int) -> list[FoldSpec]:
    """The folds of an explicit, sorted, duplicate-free list of test years (the caller must name them; nothing is implied)."""
    years = list(test_years)
    if not years:
        raise FoldError("Name at least one test year; a full schedule is never started implicitly")
    if len(set(years)) != len(years):
        raise FoldError("test years must be unique")
    if len(years) > MAX_FOLDS:
        raise FoldError(f"at most {MAX_FOLDS} folds per study")
    return [build_fold(y, coverage_start, coverage_end, min_training_years) for y in sorted(years)]


def segment_starts(segment: Segment, coverage_start: date, coverage_end: date) -> list[date]:
    """Account starts whose entire 30-day window fits inside ``segment`` (the shared eligible-start rule, coverage cut at its end)."""
    return get_eligible_start_dates(
        segment.start, segment.end, window_days=EVALUATION_WINDOW_DAYS,
        coverage_start=coverage_start, coverage_end=min(coverage_end, segment.end))


def starts_digest(starts: Sequence[date]) -> str:
    return digest([str(d) for d in starts])


def session_coverage(con: Any, *, upto: Optional[date] = None) -> tuple[date, date]:
    """First / last CME equity session date backed by canonical one-minute bars, optionally cut at ``upto`` (inclusive).

    The same session-date convention as ``market_data_session_coverage`` (bars from 18:00 New York belong to the next session).  With
    ``upto`` the last session is the last one on or before it, so a segment never learns how far the data extends after it.
    """
    bound = "" if upto is None else "WHERE session_date <= ?"
    params = [] if upto is None else [str(upto)]
    first, last = con.execute(
        f"""
        WITH local_bars AS (SELECT ts_event AT TIME ZONE 'America/New_York' AS local_ts FROM bars_1m),
        sessions AS (
            SELECT CAST(local_ts AS DATE) + CASE WHEN EXTRACT(hour FROM local_ts) >= 18 THEN 1 ELSE 0 END AS session_date
            FROM local_bars)
        SELECT min(session_date), max(session_date) FROM sessions {bound}
        """, params).fetchone()
    if first is None or last is None:
        raise FoldError("Canonical 1m market bars have no usable session coverage.")
    return first, last
