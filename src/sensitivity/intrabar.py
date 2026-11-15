"""Intrabar-sequence resolution of OHLC-ambiguous bars (``ambiguity-sequences-v1``).

The authoritative walker (:func:`src.replay.managed_exit.walk_managed_exit`) books a bar ``AMBIGUOUS`` whenever the order of
events inside one one-minute bar would change the answer and one-minute OHLC cannot say which came first.  This module
answers the *feasibility* question the walker deliberately does not: which orders are consistent with the bar, and what
does each one produce under the walker's own rules?

Feasible interpretations
------------------------
An OHLC bar is a path ``open -> ... -> close`` that visits its high and its low.  Whatever happened inside the minute, the two
extremes were first reached in one of two orders, so there are exactly two canonical sequences (the path between waypoints is
monotone):

    ADVERSE_FIRST      open -> adverse extreme -> favourable extreme -> close
    FAVOURABLE_FIRST   open -> favourable extreme -> adverse extreme -> close

"Adverse" and "favourable" are relative to the trade, in direction-normalised ticks ``u`` (``u = side * (price - fill)``), so a
long and a short are the same problem.  Each sequence is replayed against the levels that were ACTIVE when the bar opened:

* the live stop (the one the walker would have used; a stop calculated from this bar is never live inside it, so a trail or
  a lock is never activated retroactively);
* the hard target;
* the break-even arm level while break-even is still pending.  The walker's break-even rules 12-13 exist precisely because
  break-even may take effect the moment the arm level is touched; a sequence therefore arms break-even at the first touch of
  the arm level, never earlier, and the stop it installs (the entry level) is live from that touch onward.

Touching a level at the OPEN is not an ordering question: a bar that opens at or through the live stop has stopped the trade
before anything else can happen, and one that opens at or through the target has filled it.  Both sequences then agree.

Choosing between the two outcomes
---------------------------------
When the sequences disagree the outcome is genuinely unknowable from one-minute bars.  Scenarios only differ in which feasible
outcome they book, ranked by what the trade ends with:

    hard target  >  trade continues (break-even armed)  >  a stop exit, higher exit level first

``continues`` is ranked above any stop exit because the stop it carries is the very stop the alternative would have been
exited at (a trade that survives with break-even armed can end no lower).  Ties go to ADVERSE_FIRST, in every scenario.

Nothing here prices a trade, applies slippage or fees, or touches an account: the walker prices the answer with the shared
slippage layer and the shared account simulator settles it.  A scenario is a *sensitivity* of the booked outcome, not a bound
on a stateful pass rate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional

from src.replay.managed_exit import (
    KIND_STOP,
    KIND_TARGET,
    RESOLVE_CONTINUE,
    SOURCE_BREAK_EVEN,
    AmbiguityResolution,
    AmbiguousBar,
)

SEQUENCES_VERSION = "ambiguity-sequences-v1"

ADVERSE_FIRST = "ADVERSE_FIRST"
FAVOURABLE_FIRST = "FAVOURABLE_FIRST"
SEQUENCES = (ADVERSE_FIRST, FAVOURABLE_FIRST)

MODE_ADVERSE = "adverse"
MODE_FAVOURABLE = "favourable"
MODES = (MODE_ADVERSE, MODE_FAVOURABLE)


@dataclass(frozen=True)
class Branch:
    """What one canonical sequence does to the trade inside the bar."""

    kind: str                       # KIND_TARGET | KIND_STOP | RESOLVE_CONTINUE
    stop_u: int = 0                 # KIND_STOP: the level hit
    stop_source: str = ""           # KIND_STOP: the rule that installed it
    break_even_armed: bool = False  # break-even was armed inside the bar

    @property
    def outcome(self) -> tuple[str, int, str]:
        """What the trade ends with; two sequences that agree on this are not an ordering question."""
        return (self.kind, self.stop_u if self.kind == KIND_STOP else 0, self.stop_source if self.kind == KIND_STOP else "")


def _arm_break_even(stop: int, source: str) -> tuple[int, str]:
    """The walker's own break-even stop: the entry level, never lowering a better stop."""
    return (0, SOURCE_BREAK_EVEN) if stop < 0 else (stop, source)


def run_sequence(bar: AmbiguousBar, order: str) -> Optional[Branch]:
    """Replay one canonical intrabar sequence; ``None`` when the bar cannot be sequenced (missing / inconsistent OHLC)."""
    if bar.close_u is None or bar.adverse_u > bar.favourable_u:
        return None
    o, lo, hi, c = bar.open_u, bar.adverse_u, bar.favourable_u, bar.close_u
    if not (lo <= o <= hi and lo <= c <= hi):
        return None                                   # open / close outside the bar's own range: do not guess
    stop, source = bar.stop_u, bar.stop_source
    pending, armed = bar.break_even_pending, False
    arm, target = bar.break_even_arm_u, bar.target_u

    # Levels touched AT the open need no ordering: the stop that is live has been hit, or the target has been filled.
    if o <= stop:
        return Branch(KIND_STOP, stop, source, armed)
    if o >= target:
        return Branch(KIND_TARGET, 0, "", armed)
    if pending and o >= arm:
        pending, armed = False, True
        stop, source = _arm_break_even(stop, source)

    path = (o, lo, hi, c) if order == ADVERSE_FIRST else (o, hi, lo, c)
    here = o
    for there in path[1:]:
        if there > here:                              # up-leg: the arm level, then the target, in price order
            if pending and here < arm <= there:
                pending, armed = False, True
                stop, source = _arm_break_even(stop, source)
            if here < target <= there:
                return Branch(KIND_TARGET, 0, "", armed)
        elif there < here:                            # down-leg: only the stop that is live can be reached
            if there <= stop:
                return Branch(KIND_STOP, stop, source, armed)
        here = there
    return Branch(RESOLVE_CONTINUE, 0, "", armed)


def _rank(branch: Branch) -> tuple[int, int]:
    """Higher is more favourable to the trade: target, then a surviving trade, then stops by exit level."""
    if branch.kind == KIND_TARGET:
        return (2, 0)
    if branch.kind == RESOLVE_CONTINUE:
        return (1, 0)
    return (0, branch.stop_u)


def choose(adverse_first: Branch, favourable_first: Branch, mode: str) -> Branch:
    """The scenario's pick: lowest rank for ``adverse``, highest for ``favourable``; ties to ADVERSE_FIRST."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    a, f = _rank(adverse_first), _rank(favourable_first)
    if mode == MODE_ADVERSE:
        return favourable_first if f < a else adverse_first
    return favourable_first if f > a else adverse_first


def to_resolution(branch: Branch) -> AmbiguityResolution:
    if branch.kind == RESOLVE_CONTINUE:
        return AmbiguityResolution(RESOLVE_CONTINUE, break_even_armed=True)
    if branch.kind == KIND_TARGET:
        return AmbiguityResolution(KIND_TARGET, break_even_armed=branch.break_even_armed)
    return AmbiguityResolution(KIND_STOP, stop_u=branch.stop_u, stop_source=branch.stop_source,
                               break_even_armed=branch.break_even_armed)


class SequenceResolver:
    """The opt-in resolver the walker calls for one scenario (``mode``), counting what it met.

    Callable with :class:`~src.replay.managed_exit.AmbiguousBar`.  ``counts`` is a flat, JSON-friendly tally:
    ``bars`` (ambiguous bars met), ``determinate`` (both sequences agree: settled by the bar's open and range alone),
    ``sequence_dependent`` (they disagree: genuinely unknowable), ``unresolved`` (left AMBIGUOUS), plus ``trigger:<rule>`` and
    ``booked:<kind>`` tallies.
    """

    def __init__(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.counts: Counter[str] = Counter()

    def __call__(self, bar: AmbiguousBar) -> Optional[AmbiguityResolution]:
        self.counts["bars"] += 1
        self.counts[f"trigger:{bar.trigger}"] += 1
        a, f = run_sequence(bar, ADVERSE_FIRST), run_sequence(bar, FAVOURABLE_FIRST)
        if a is None or f is None:
            self.counts["unresolved"] += 1
            return None
        self.counts["determinate" if a.outcome == f.outcome else "sequence_dependent"] += 1
        picked = choose(a, f, self.mode)
        self.counts[f"booked:{picked.kind}"] += 1
        return to_resolution(picked)
