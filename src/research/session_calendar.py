"""CME equity session calendar used to place account-attempt start dates."""

from __future__ import annotations

from datetime import date, timedelta


def cme_equity_session_dates(start: date, end: date) -> tuple[date, ...]:
    """Return NY-local weekdays excluding specified full CME closures.

    Partial-holiday sessions remain present.  Fixed-date weekend holidays use
    their adjacent observed weekday.
    """

    if not isinstance(start, date) or not isinstance(end, date):
        raise TypeError("calendar bounds must be dates")
    if end < start:
        raise ValueError("calendar end cannot precede start")
    closures: set[date] = set()
    for year in range(start.year - 1, end.year + 2):
        closures.add(_observed_fixed_holiday(date(year, 1, 1)))
        closures.add(_observed_fixed_holiday(date(year, 12, 25)))
        closures.add(_easter_sunday(year) - timedelta(days=2))
    values: list[date] = []
    cursor = start
    while cursor <= end:
        if cursor.weekday() < 5 and cursor not in closures:
            values.append(cursor)
        cursor += timedelta(days=1)
    return tuple(values)


def _observed_fixed_holiday(value: date) -> date:
    if value.weekday() == 5:
        return value - timedelta(days=1)
    if value.weekday() == 6:
        return value + timedelta(days=1)
    return value


def _easter_sunday(year: int) -> date:
    """Gregorian Easter (Meeus/Jones/Butcher), valid for this dataset."""

    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = (h + ell - 7 * m + 114) % 31 + 1
    return date(year, month, day)
