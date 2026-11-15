"""Controlled synthetic worlds for the Level A audit (anti-leakage, chronology, determinism).

Nothing here touches ``data/``: every world is an in-memory DuckDB built from scripted one-minute bars through the same builders the
existing walk-forward tests use (``tests.nested_walkforward.world`` and ``tests.sensitivity.world``).  This module only adds worlds
and manifests; it changes no existing fixture.

The A / B / C world (fold test year 2015: training 2012-2013, inner 2014, outer 2015)::

    candidate            training 2012-13         inner 2014            outer 2015
    A  Tuesday  (long)    W3  - strongest          D3  - collapses       CHOP - flat
    B  Wednesday     (long)    W3 with a loss every 4th W3 - second       W3 - best of the shortlist      D3 - collapses
    C  Thursday     (short)   CHOP - never passes      W3 - best overall     W3 - best overall

* Training ranks A first and B second, so the shortlist is {A, B} and C is excluded.
* Inner validation of the shortlist favours B (A has collapsed) even though C would be best: C was never shortlisted.
* The outer year favours C (and not B): the frozen choice (B) must not be replaced by anything the outer year says.

Kinds are defined in ``tests.nested_walkforward.world`` (net dollars per contract are derived by hand there).
"""

from __future__ import annotations

from typing import Callable, Optional

from src.nested_walkforward.manifest import (
    PROVENANCE_PREDEFINED,
    PROVENANCE_RETROSPECTIVE,
    AccountSpec,
    CandidateEntry,
    Manifest,
    ReferenceArm,
    RiskEntry,
    SelectionRules,
)
from tests.nested_walkforward.world import build_world, oracle_arm  # noqa: F401  (re-exported for the tests)

KindFn = Callable[[int, str, int], str]

# one risk policy keeps the arms to 3 candidates x 2 directions = 6 and sizes every trade at exactly one contract ($500 risk)
FIXED_500 = RiskEntry("fixed", {"risk_usd": 500.0}, "fixed $500: always one contract on the synthetic 40-tick geometry")
BUFFER_3 = RiskEntry("buffer_divisor", {"divisor": 3.0, "floor_usd": 300.0}, "buffer / 3, $300 floor")

TRAIN_YEARS = (2012, 2013)
INNER_YEAR = 2014
OUTER_YEAR = 2015


def abc_kind(*, training: Optional[dict] = None, inner: Optional[dict] = None, outer: Optional[dict] = None,
             later: Optional[dict] = None) -> KindFn:
    """The A/B/C regimes as a ``kind_for`` function; each stage's table can be overridden to build a mutated world.

    ``later`` is the table for every year after the outer year (2016 and 2017), default: everything flat.
    """
    base_training = {"Tue": lambda n: "W3", "Wed": lambda n: "D3" if n % 4 == 3 else "W3", "Thu": lambda n: "CHOP"}
    base_inner = {"Tue": lambda n: "D3", "Wed": lambda n: "W3", "Thu": lambda n: "W3"}
    base_outer = {"Tue": lambda n: "CHOP", "Wed": lambda n: "D3", "Thu": lambda n: "W3"}
    base_later = {"Tue": lambda n: "CHOP", "Wed": lambda n: "CHOP", "Thu": lambda n: "CHOP"}
    tables = {"training": {**base_training, **(training or {})}, "inner": {**base_inner, **(inner or {})},
              "outer": {**base_outer, **(outer or {})}, "later": {**base_later, **(later or {})}}

    def kind_for(year: int, level: str, n: int) -> str:
        if year in TRAIN_YEARS:
            stage = "training"
        elif year == INNER_YEAR:
            stage = "inner"
        elif year == OUTER_YEAR:
            stage = "outer"
        else:
            stage = "later"
        return tables[stage][level](n)

    return kind_for


def abc_world(**tables):
    """(connection, events) of the A/B/C world; keyword arguments override stage tables (see ``abc_kind``)."""
    return build_world(abc_kind(**tables))


def entries() -> list[CandidateEntry]:
    return [CandidateEntry("A_tue", "A: Tuesday setups", PROVENANCE_RETROSPECTIVE, predicate_ids=("weekday.tue",)),
            CandidateEntry("B_wed", "B: Wednesday setups", PROVENANCE_RETROSPECTIVE, predicate_ids=("weekday.wed",)),
            CandidateEntry("C_thu", "C: Thursday setups", PROVENANCE_RETROSPECTIVE, predicate_ids=("weekday.thu",))]


def abc_manifest(*, candidates=None, risks=(FIXED_500,), selection: Optional[SelectionRules] = None,
                 reference: Optional[ReferenceArm] = None, directions=("original", "reverse")) -> Manifest:
    """Three candidates x one risk policy x both directions = 6 arms; shortlist of 2; no reference arm unless asked."""
    return Manifest(
        name="abc-audit", candidates=tuple(candidates or entries()), risk_policies=tuple(risks), directions=tuple(directions),
        account=AccountSpec(trailing_mode="static", trailing_lock_threshold_usd=None, minimum_trading_days=3),
        selection=selection or SelectionRules(shortlist_size=2, min_training_support=40, min_inner_support=20, min_starts=20,
                                              min_training_years=1),
        reference=reference)


def baseline_entry() -> CandidateEntry:
    return CandidateEntry("baseline_all", "baseline: all events", PROVENANCE_PREDEFINED, predicate_ids=())


# ---------------------------------------------------------------------------------------------------------------------
# Dated worlds: events placed on exact calendar dates (boundaries, leap day, DST) and same-session series
# ---------------------------------------------------------------------------------------------------------------------

from datetime import date  # noqa: E402

from tests.nested_walkforward.world import FILLER, Event, scripts_of  # noqa: E402
from tests.sensitivity.world import Script, build_market  # noqa: E402

FLOORS_OFF = SelectionRules(shortlist_size=1, min_training_support=1, min_inner_support=1, min_starts=1, min_training_years=1)


def dated_events(specs) -> list[Event]:
    """``specs``: (date, kind) or (date, kind, level); every event is a Tuesday long unless a level is named."""
    out = []
    for i, spec in enumerate(specs):
        day, kind, *rest = spec
        level = rest[0] if rest else "Tue"
        out.append(Event(f"E{day:%Y%m%d}-{i:02d}", day, level, kind))
    return out


def dated_world(specs):
    """(connection, events): one scripted event per spec on its exact session date; daily filler bars give the calendar its coverage."""
    events = dated_events(specs)
    return build_market(scripts_of(events), filler=FILLER), events


def baseline_manifest(*, exit_name: str = "fixed_2r", risk: RiskEntry = FIXED_500, selection: Optional[SelectionRules] = None) -> Manifest:
    """The baseline alone, one risk policy, Original only, floors at 1; the reference arm evaluates it on every outer year."""
    return Manifest(
        name="dated-audit", candidates=(baseline_entry(),), risk_policies=(risk,), directions=("original",),
        account=AccountSpec(trailing_mode="static", trailing_lock_threshold_usd=None, minimum_trading_days=3),
        selection=selection or FLOORS_OFF, reference=ReferenceArm("baseline_all", 0, "original", exit_name))


def shared_series_world(day: date, series, orders):
    """One session, one instrument, one continuous bar series; each ``(setup_id, minute)`` order is placed INTO that series.

    ``series`` is the list of (open, high, low, close) rows from 09:31 New York; the first order owns the bars and the others own
    none (their entry price is whatever the series shows at their minute), so every later event replays the same continuing bars.
    """
    scripts = []
    for k, (setup_id, minute) in enumerate(orders):
        scripts.append(Script(setup_id, str(day), list(series) if k == 0 else [], side="buy", risk_ticks=40, minute=minute))
    return build_market(scripts, filler=FILLER)


def tie_entries() -> list[CandidateEntry]:
    """The two candidates of the tie world: the bullish events and the bearish events."""
    return [CandidateEntry("A_bull", "A: bullish setups", PROVENANCE_RETROSPECTIVE, predicate_ids=("direction.bullish",)),
            CandidateEntry("B_bear", "B: bearish setups", PROVENANCE_RETROSPECTIVE, predicate_ids=("direction.bearish",))]


def tie_world():
    """Every Tuesday has a long (09:31) and a short (09:40) whose path is the long's mirror image, so the two candidates are an exact tie.

    Both candidates therefore have equal passes, failures, mean ending P&L and support in every segment; only the candidate key,
    then (in the deployment stage) the training rank and the exit order can separate them.
    """
    import pandas as pd

    from tests.nested_walkforward.world import PATHS, mirrored

    scripts = []
    for stamp in pd.date_range("2012-01-01", "2017-12-28", freq="W-TUE"):
        day = stamp.date()
        if (day.month, day.day) in ((1, 1), (12, 25)):
            continue
        scripts.append(Script(f"T{day:%Y%m%d}-bu", str(day), PATHS["W3"], side="buy", risk_ticks=40, minute=1))
        scripts.append(Script(f"T{day:%Y%m%d}-be", str(day), mirrored(PATHS["W3"]), side="sell", risk_ticks=40, minute=10))
    return build_market(scripts, filler=FILLER)


def tie_manifest(**kw) -> Manifest:
    return abc_manifest(candidates=kw.pop("candidates", tie_entries()), **kw)


# ---------------------------------------------------------------------------------------------------------------------
# The managed world: Managed 3R is the strict inner winner, and the outer year contains arming-bar ambiguities S3 reads differently
# ---------------------------------------------------------------------------------------------------------------------

def register_managed_kinds() -> None:
    """``M1``: Fixed 2R wins at the first bar (+1,045.50), Fixed 3R never resolves (NO_EXIT), Managed 3R arms at 2.5R and a previous-bar trail
    exits above 2R (a larger win than Fixed 2R).  ``ARMSTOP``: the first bar reaches the 2.5R arm AND the live stop: AMBIGUOUS under S0
    (booked flat minus the round-turn fee), a stop-out under S3's next-bar reading."""
    from tests.nested_walkforward import world as w
    w.PATHS.setdefault("M1", [(5000.0, 5027.0, 5001.0, 5026.0), (5026.0, 5031.0, 5024.0, 5030.0), (5030.0, 5031.0, 5023.0, 5024.0)])
    w.PATHS.setdefault("ARMSTOP", [(5000.0, 5027.0, 4989.0, 5020.0)])


def managed_kind(*, outer_ambiguous_every: int = 3):
    """Tuesday only: every year M1, except the outer year (2015) where every ``outer_ambiguous_every``-th event is an ARMSTOP."""
    register_managed_kinds()

    def kind_for(year: int, level: str, n: int) -> str:
        if level != "Tue":
            return "CHOP"
        if year == OUTER_YEAR and n % outer_ambiguous_every == outer_ambiguous_every - 1:
            return "ARMSTOP"
        return "M1"

    return kind_for


def managed_world(**kw):
    register_managed_kinds()
    return build_world(managed_kind(**kw))


def managed_manifest(**kw) -> Manifest:
    return abc_manifest(candidates=[entries()[0]], directions=("original",), **kw)
