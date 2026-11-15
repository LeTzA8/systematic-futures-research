"""A controlled multi-year synthetic world for the nested walk-forward, and an independent account oracle.

Events (ES, 40-tick risk, one contract risks $500) arrive weekly: a Tuesday long on Tuesday, a Wednesday long on Wednesday and a
Thursday short on Thursday, from 2012 to 2017.  Each event follows one of five scripted path KINDS whose net P&L per contract is derived
by hand (moderate penalties: fill 5000.5 / 4999.5, a stop-out loses 11 points, the 2R target is 21 points, the 3R target 31.5
points, $4.50 round-turn fees, NO_EXIT pays $2.25):

    kind   Original (long)                               Reverse (short)
           Fixed 2R   Fixed 3R   Managed 3R              all three exits
    W3     +1,045.50  +1,570.50  +1,570.50               -554.50
    W2     +1,045.50    -554.50    -554.50               -554.50
    W25    +1,045.50    -554.50     -29.50               -554.50     (break-even stop exits flat: 0.5 point worse, fees)
    D3       -554.50    -554.50    -554.50               +1,045.50 / +1,570.50 / +1,570.50
    CHOP      -2.25      -2.25      -2.25                  -2.25     (NO_EXIT: entry fee only)

``oracle_account`` replays a prop window from those numbers with its own integer-cent arithmetic.  It shares no code with
the production simulator, so agreement is evidence, not a tautology.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Callable, Optional, Sequence

import pandas as pd

from tests.sensitivity.world import Script, build_market

# (open, high, low, close) rows in the long orientation; a short event mirrors every price around 5000.
PATHS = {
    "W3": [(5000.0, 5033.0, 5001.0, 5032.0)],
    "W2": [(5000.0, 5022.0, 5001.0, 5010.0), (5010.0, 5011.0, 4988.0, 4990.0)],
    "W25": [(5000.0, 5027.0, 5001.0, 5020.0), (5020.0, 5021.0, 4999.0, 5000.0), (5000.0, 5001.0, 4988.0, 4989.0)],
    "D3": [(5000.0, 5003.0, 4988.0, 4989.0), (4989.0, 4990.0, 4967.0, 4968.0)],
    "CHOP": [(5000.0, 5004.0, 4997.0, 5001.0)] * 3,
}
# net dollars for ONE contract: kind -> direction -> exit policy
PNL = {
    "W3": {"original": {"fixed_2r": 1045.50, "fixed_3r": 1570.50, "managed_3r": 1570.50}, "reverse": dict.fromkeys(("fixed_2r", "fixed_3r", "managed_3r"), -554.50)},
    "W2": {"original": {"fixed_2r": 1045.50, "fixed_3r": -554.50, "managed_3r": -554.50}, "reverse": dict.fromkeys(("fixed_2r", "fixed_3r", "managed_3r"), -554.50)},
    "W25": {"original": {"fixed_2r": 1045.50, "fixed_3r": -554.50, "managed_3r": -29.50}, "reverse": dict.fromkeys(("fixed_2r", "fixed_3r", "managed_3r"), -554.50)},
    "D3": {"original": dict.fromkeys(("fixed_2r", "fixed_3r", "managed_3r"), -554.50), "reverse": {"fixed_2r": 1045.50, "fixed_3r": 1570.50, "managed_3r": 1570.50}},
    "CHOP": {d: dict.fromkeys(("fixed_2r", "fixed_3r", "managed_3r"), -2.25) for d in ("original", "reverse")},
}
LEVEL_WEEKDAY = {"Tue": 1, "Wed": 2, "Thu": 3}          # Tue, Wed, Thu
LEVEL_SIDE = {"Tue": "buy", "Wed": "buy", "Thu": "sell"}
FILLER = ("2011-12-30", "2017-12-30")                      # daily bars outside every replay window: the calendar's coverage


def mirrored(rows):
    return [(10000.0 - o, 10000.0 - l, 10000.0 - h, 10000.0 - c) for o, h, l, c in rows]


@dataclass(frozen=True)
class Event:
    setup_id: str
    session: date
    level: str
    kind: str

    @property
    def side(self) -> str:
        return LEVEL_SIDE[self.level]


KindFn = Callable[[int, str, int], str]        # (year, level, index within the year) -> kind


def schedule(first_year: int = 2012, last_year: int = 2017) -> list[tuple[date, str, int]]:
    """Every (date, level, index-in-year) of the world: weekly events, plus events on the last day of 2013 and 2014."""
    out = []
    for level, weekday in LEVEL_WEEKDAY.items():
        counters: dict[int, int] = {}
        days = pd.date_range(f"{first_year}-01-01", f"{last_year}-12-28", freq=f"W-{['MON','TUE','WED','THU','FRI'][weekday]}")
        for day in days:
            d = day.date()
            if (d.month, d.day) in ((1, 1), (12, 25)):
                continue
            n = counters.get(d.year, 0)
            counters[d.year] = n + 1
            out.append((d, level, n))
    return sorted(out)


def build_events(kind_for: KindFn, *, first_year: int = 2012, last_year: int = 2017) -> list[Event]:
    return [Event(f"W{d:%Y%m%d}-{level[:2]}", d, level, kind_for(d.year, level, n)) for d, level, n in schedule(first_year, last_year)]


def scripts_of(events: Sequence[Event], *, relabel: Optional[Callable[[Event], str]] = None) -> list[Script]:
    out = []
    for e in events:
        rows = PATHS[e.kind] if e.side == "buy" else mirrored(PATHS[e.kind])
        level = relabel(e) if relabel else e.level
        # A class is a weekday here, so relabelling an event moves it to the weekday of its new class (at a distinct minute).
        session = e.session + timedelta(days=LEVEL_WEEKDAY[level] - LEVEL_WEEKDAY[e.level])
        minute = 1 if level == e.level else 1 + 10 * list(LEVEL_WEEKDAY).index(level)
        out.append(Script(e.setup_id, str(session), rows, side=e.side, risk_ticks=40, minute=minute))
    return out


def build_world(kind_for: KindFn, *, relabel: Optional[Callable[[Event], str]] = None):
    """(connection, events): the market layer only; the walk-forward resolves registry predicates itself."""
    events = build_events(kind_for)
    return build_market(scripts_of(events, relabel=relabel), filler=FILLER), events


# ---------------------------------------------------------------------------------------------------------------------
# The independent oracle (integer cents; no import from src.research.prop_simulator)
# ---------------------------------------------------------------------------------------------------------------------

START_CENTS, TARGET_CENTS, FLOOR_CENTS = 5_000_000, 5_300_000, 4_800_000      # $50,000 start, $53,000 target, static $48,000 floor
MIN_DAYS = 3


def contracts_for(policy: str, balance_cents: int) -> int:
    """Whole contracts at $500 a contract.  ``fixed500``: always one.  ``buffer3``: floor(max(buffer / 3, $300) / $500)."""
    if policy == "fixed500":
        return 1
    buffer_cents = balance_cents - FLOOR_CENTS
    return int(max(buffer_cents / 3.0, 30_000.0) // 50_000)


def oracle_account(events: Sequence[Event], start: date, *, direction: str, exit_policy: str, policy: str) -> dict:
    """One 30-day account over ``events`` (already limited to the arm's opportunities), settling each at its own session."""
    last = start + timedelta(days=29)
    balance, days, taken = START_CENTS, set(), 0
    for e in sorted((e for e in events if start <= e.session <= last), key=lambda e: (e.session, e.setup_id)):
        contracts = contracts_for(policy, balance)
        if contracts <= 0:
            continue
        cents = int(round(PNL[e.kind][direction][exit_policy] * 100)) * contracts
        balance += cents
        days.add(e.session)
        taken += 1
        if balance <= FLOOR_CENTS:
            return {"outcome": "FAILED", "balance": balance, "taken": taken}
        if balance >= TARGET_CENTS and len(days) >= MIN_DAYS:
            return {"outcome": "PASSED", "balance": balance, "taken": taken}
    return {"outcome": "EXPIRED", "balance": balance, "taken": taken}


def oracle_arm(events: Sequence[Event], starts: Sequence[date], **arm) -> dict:
    results = [oracle_account(events, s, **arm) for s in starts]
    return {"evaluations": len(results), **{k.lower(): sum(r["outcome"] == k for r in results) for k in ("PASSED", "FAILED", "EXPIRED")},
            "mean_pnl": sum(r["balance"] - START_CENTS for r in results) / len(results) / 100.0 if results else 0.0}
