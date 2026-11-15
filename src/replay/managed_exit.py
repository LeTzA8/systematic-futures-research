"""The one managed-exit bar walker (completed one-minute bars, deterministic, no pandas / DuckDB).

Fixed-R replay (:func:`src.replay.fixed_r.replay_setup`) resolves a trade against chronological one-minute bars.  Every
managed variant -- break-even, trailing stops, profit lock -- is this one state machine; nothing else in the project moves a
stop.  Automation only *requests* managed replays through the shared replay layer; it contains no trade-management maths.

The market-data constraint (CRITICAL)
-------------------------------------
Only one-minute bars exist for the whole research period.  An OHLC bar does not say in which order its high and low were
printed, so this module never infers an intrabar ordering.  It uses the following deterministic rules:

1. **Completed-bar updates.**  A stop adjustment is calculated from a *completed* bar (its high / low / cumulative favourable
   extreme) at the end of that bar.
2. **Next-bar activation.**  An adjusted stop becomes active on the NEXT bar; during the bar that produced it the previous
   stop is the live one.  A stop is therefore never applied retroactively inside the bar that triggered it (a candle that
   both reaches the arm point and trades back through the newly calculated stop is NOT stopped out by that new stop).
3. **Ratchet only.**  A stop only ever moves in the favourable direction (up for a long, down for a short); it is never
   widened and a lower computed candidate is ignored.
4. **Stop vs target in one bar is ambiguous.**  If the live stop and the hard target are both touched by the same bar the
   outcome is ``AMBIGUOUS`` (existing fixed-R rule; no intrabar order is guessed).
5. **Break-even keeps its established rules.**  While break-even is not yet armed, the bar that reaches the arm point is also
   ``AMBIGUOUS`` if it touched the live stop (rule 13 of the break-even specification), or touched the entry level the
   break-even stop would sit at (rule 12).  This is exactly the replay that already produced ``managed_fixed_r_results``;
   break-even means the same thing in Strategy mode, Prop Evaluation and Automation.  A break-even-only configuration of
   this walker is identical to that replay (pinned by the break-even specification tests).  Trailing and profit-lock stages
   follow rules 1-4 only.
6. **Gap fills for installed stops.**  A stop installed by a trail or a lock was computed from the *previous* bar, so it can
   already lie beyond the market when the next bar opens (for example an R-trail stop above the retraced close).  Such a stop
   fills at the next bar's open, never at the unreachable better level.  The initial and break-even stops keep the replay's
   existing convention (they fill at the stop level plus the stop-slippage penalty).

Long and short share one code path: prices are mapped to ``u = side * (price_ticks - fill_ticks)`` so "favourable" is
always larger ``u``.  All thresholds are integer ticks.

The walker returns *what happened* (kind, level, source), never a dollar amount: entry/exit slippage and fees are applied by
the caller with the existing slippage and fee layers, so Automation cannot drift from the rest of the project.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Optional, Protocol

from src.replay.exit_management import (
    ExitManagement,
    TRAIL_PREV_BAR,
    TRAIL_R_DISTANCE,
)
from src.replay.ticks import TICK_SIZE, to_ticks

# What ended the walk.
KIND_TARGET = "TARGET"
KIND_STOP = "STOP"
KIND_AMBIGUOUS = "AMBIGUOUS"
KIND_NO_EXIT = "NO_EXIT"

# Which rule set the stop that was live.
SOURCE_INITIAL = "INITIAL"
SOURCE_BREAK_EVEN = "BREAK_EVEN"
SOURCE_TRAIL = "TRAIL"
SOURCE_LOCK = "LOCK"

# Which of the walker's rules flagged a bar as ambiguous (only meaningful to an opt-in resolver).
TRIGGER_STOP_AND_TARGET = "STOP_AND_TARGET"        # the live stop and the hard target in one bar (rule 4)
TRIGGER_ARM_AND_STOP = "ARM_AND_STOP"              # the break-even arming bar also touched the live stop (rule 13)
TRIGGER_ARM_AND_ENTRY = "ARM_AND_ENTRY"            # the break-even arming bar also touched the entry level (rule 12)

# What an opt-in resolver may answer for an ambiguous bar.  ``None`` (or an unknown answer) leaves the bar AMBIGUOUS.
RESOLVE_CONTINUE = "CONTINUE"                      # no exit on this bar; break-even is armed (only for TRIGGER_ARM_AND_ENTRY)

_EPS = 1e-9


class BarLike(Protocol):
    open: float
    high: float
    low: float


@dataclass(frozen=True)
class AmbiguousBar:
    """What the walker knew when it met an ambiguous bar, in direction-normalised ticks (``u``: favourable is larger).

    ``u = side * (price_ticks - fill_ticks)``, so a long and a short are the same problem.  ``adverse_u`` / ``favourable_u``
    are the bar's extremes against / with the trade.  ``stop_u`` is the stop that was LIVE when the bar opened (a stop
    installed from this bar is never live inside it).  Nothing here is an outcome: it is the input of a resolver.
    """

    trigger: str
    open_u: int
    favourable_u: int
    adverse_u: int
    close_u: Optional[int]
    stop_u: int
    stop_source: str
    target_u: int
    break_even_pending: bool
    break_even_arm_u: int


@dataclass(frozen=True)
class AmbiguityResolution:
    """A resolver's answer: the trade ends at the hard target, ends at a stop, or continues (see ``RESOLVE_CONTINUE``)."""

    kind: str                                       # KIND_TARGET | KIND_STOP | RESOLVE_CONTINUE
    stop_u: int = 0                                 # KIND_STOP: the level that was hit (direction-normalised ticks)
    stop_source: str = SOURCE_INITIAL               # KIND_STOP: which rule installed it
    break_even_armed: bool = False                  # break-even was armed inside the bar before the trade ended


AmbiguityResolver = Callable[[AmbiguousBar], Optional[AmbiguityResolution]]


@dataclass(frozen=True)
class ManagedWalk:
    """The result of walking one trade's bars."""

    kind: str
    bars_examined: int
    # Index (0 = the fill bar) of the bar that ended the trade; None when the replay boundary arrived first.
    exit_bar_index: Optional[int]
    # Price ticks of the exit level: the target for TARGET, the stop (or the bar open when a trail/lock stop was already
    # beyond the market) for STOP; None for AMBIGUOUS / NO_EXIT.
    exit_ticks: Optional[int]
    # The stop that was live at the end (or at the exit bar), in price ticks, and what installed it.
    stop_ticks: int
    stop_source: str
    # Break-even stage armed (the legacy ``be_active`` flag).
    be_armed: bool


def arm_threshold_ticks(r: float, risk_ticks: int) -> int:
    """Favourable ticks needed to arm at ``r`` R: ceil, never tighter than asked.

    Every arm point (break-even, trail, lock) uses this ONE rule, so BE -> Trail with equal arm points arms at the same tick.
    The epsilon only absorbs binary-float noise (``2.2 * 25`` is ``55.00000000000001``: a 2.2R arm at 25 ticks of risk is 55
    ticks, not 56).  For every R value that is exact in binary (0.25 steps, the break-even options) it equals the replay's
    plain ``ceil``; the hard TARGET keeps the stored replay's plain ``ceil`` so generated and stored results stay identical.
    """
    return math.ceil(r * risk_ticks - _EPS)


_ceil_ticks = arm_threshold_ticks


def _floor_ticks(r: float, risk_ticks: int) -> int:
    return math.floor(r * risk_ticks + _EPS)


def walk_managed_exit(
    *,
    is_long: bool,
    fill_ticks: int,
    stop_ticks: int,
    target_ticks: int,
    risk_ticks: int,
    exit_management: ExitManagement,
    bars: Iterable[BarLike],
    tick_size: float = TICK_SIZE,
    resolve_ambiguity: Optional[AmbiguityResolver] = None,
) -> ManagedWalk:
    """Walk ``bars`` (the fill bar first) under ``exit_management`` and report how the trade ended.

    ``risk_ticks`` is the executed risk (fill to structural stop); every R-denominated parameter is measured against it.

    ``resolve_ambiguity`` is an OPT-IN extension point for explicitly versioned sensitivity studies.  Left at ``None`` (every
    production caller) the walker is exactly the one documented above and an ambiguous bar ends the walk as ``AMBIGUOUS``.  A
    resolver is called once per bar the walker would otherwise book as ``AMBIGUOUS`` and may end the trade at the hard
    target or at a stop, or let it continue; an answer of ``None`` leaves the bar ``AMBIGUOUS``.  It never changes a bar
    the walker could decide.
    """
    em = exit_management
    sign = 1 if is_long else -1

    # --- direction-normalised geometry (u = sign * (ticks - fill_ticks); favourable = larger u) -----------------------
    stop_u = sign * (stop_ticks - fill_ticks)               # initially -risk_ticks
    target_u = sign * (target_ticks - fill_ticks)           # the target distance
    stop = stop_u
    stop_source = SOURCE_INITIAL

    be_pending = em.has_break_even
    be_armed = False
    be_arm_u = arm_threshold_ticks(em.be_arm_r, risk_ticks) if em.has_break_even else 0
    trail_armed = False
    trail_arm_u = _ceil_ticks(em.trail_arm_r, risk_ticks) if em.has_trail else 0
    trail_distance_u = (
        _ceil_ticks(em.trail_distance_r, risk_ticks) if em.has_trail and em.trail_mode == TRAIL_R_DISTANCE else 0
    )
    lock_pending = em.has_lock
    lock_arm_u = _ceil_ticks(em.lock_arm_r, risk_ticks) if em.has_lock else 0
    lock_u = _floor_ticks(em.lock_r, risk_ticks) if em.has_lock else 0

    best = 0                                               # best favourable u over the COMPLETED bars (fill = 0)
    examined = 0

    def to_price_ticks(u: int) -> int:
        return fill_ticks + sign * u

    for index, bar in enumerate(bars):
        examined += 1
        high_ticks, low_ticks = to_ticks(bar.high, tick_size), to_ticks(bar.low, tick_size)
        fav_u = sign * ((high_ticks if is_long else low_ticks) - fill_ticks)
        adv_u = sign * ((low_ticks if is_long else high_ticks) - fill_ticks)

        hit_stop = adv_u <= stop                           # the stop that was live when this bar opened
        hit_target = fav_u >= target_u

        if be_pending:
            # Break-even specification rules 12-14 (kept verbatim): the bar that arms break-even is classified
            # conservatively wherever the order of events inside it would matter.
            hit_arm = fav_u >= be_arm_u
            hit_be_level = adv_u <= 0
            if hit_stop and (hit_arm or hit_target):
                resolved = _ambiguous_bar(
                    resolve_ambiguity, TRIGGER_STOP_AND_TARGET if hit_target else TRIGGER_ARM_AND_STOP, bar, index, examined,
                    sign=sign, fill_ticks=fill_ticks, tick_size=tick_size, stop=stop, stop_source=stop_source,
                    target_u=target_u, be_pending=True, be_arm_u=be_arm_u, be_armed=False, target_ticks=target_ticks)
                if resolved is not None:
                    return resolved
                return ManagedWalk(KIND_AMBIGUOUS, examined, index, None, to_price_ticks(stop), stop_source, False)
            if hit_stop:
                return _stopped(index, examined, to_price_ticks(stop), stop, stop_source, be_armed, bar, tick_size, sign, fill_ticks)
            if hit_arm:
                if hit_be_level:
                    resolved = _ambiguous_bar(
                        resolve_ambiguity, TRIGGER_ARM_AND_ENTRY, bar, index, examined,
                        sign=sign, fill_ticks=fill_ticks, tick_size=tick_size, stop=stop, stop_source=stop_source,
                        target_u=target_u, be_pending=True, be_arm_u=be_arm_u, be_armed=False, target_ticks=target_ticks)
                    if resolved is _CONTINUES:
                        # The resolver let the trade continue: break-even is armed, exactly as on a clean arming bar.
                        be_pending = False
                        be_armed = True
                    elif resolved is not None:
                        return resolved
                    else:
                        return ManagedWalk(KIND_AMBIGUOUS, examined, index, None, to_price_ticks(stop), stop_source, False)
                else:
                    if hit_target:
                        return ManagedWalk(KIND_TARGET, examined, index, target_ticks, to_price_ticks(stop), stop_source, be_armed)
                    be_pending = False
                    be_armed = True
        else:
            if hit_stop and hit_target:
                resolved = _ambiguous_bar(
                    resolve_ambiguity, TRIGGER_STOP_AND_TARGET, bar, index, examined,
                    sign=sign, fill_ticks=fill_ticks, tick_size=tick_size, stop=stop, stop_source=stop_source,
                    target_u=target_u, be_pending=False, be_arm_u=0, be_armed=be_armed, target_ticks=target_ticks)
                if resolved is not None:
                    return resolved
                return ManagedWalk(KIND_AMBIGUOUS, examined, index, None, to_price_ticks(stop), stop_source, be_armed)
            if hit_target:
                return ManagedWalk(KIND_TARGET, examined, index, target_ticks, to_price_ticks(stop), stop_source, be_armed)
            if hit_stop:
                return _stopped(index, examined, to_price_ticks(stop), stop, stop_source, be_armed, bar, tick_size, sign, fill_ticks)

        # --- no exit on this bar: update the stop from the COMPLETED bar; it is first live on the NEXT bar ------------
        if fav_u > best:
            best = fav_u
        if be_armed and stop < 0:
            stop, stop_source = 0, SOURCE_BREAK_EVEN
        if em.has_trail:
            if not trail_armed and best >= trail_arm_u and not be_pending:
                trail_armed = True
            if trail_armed:
                candidate = best - trail_distance_u if em.trail_mode == TRAIL_R_DISTANCE else adv_u
                if candidate > stop:                       # ratchet only: never widen
                    stop, stop_source = candidate, SOURCE_TRAIL
        if lock_pending and best >= lock_arm_u:
            lock_pending = False
            if lock_u > stop:
                stop, stop_source = lock_u, SOURCE_LOCK

    return ManagedWalk(KIND_NO_EXIT, examined, None, None, to_price_ticks(stop), stop_source, be_armed)


def _stopped(
    index: int, examined: int, stop_price_ticks: int, stop_u: int, source: str, be_armed: bool,
    bar: BarLike, tick_size: float, sign: int, fill_ticks: int,
) -> ManagedWalk:
    """A stop exit.  Trail / lock stops installed from the previous bar fill at the open when it is already beyond them."""
    exit_ticks = stop_price_ticks
    if source in (SOURCE_TRAIL, SOURCE_LOCK):
        open_u = sign * (to_ticks(bar.open, tick_size) - fill_ticks)
        if open_u <= stop_u:                                # the bar opened at / through the stop
            exit_ticks = fill_ticks + sign * open_u
    return ManagedWalk(KIND_STOP, examined, index, exit_ticks, stop_price_ticks, source, be_armed)


class _Continues:
    """Sentinel: a resolver let the trade continue past an ambiguous bar (break-even armed inside it)."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "<continues>"


_CONTINUES = _Continues()


def _ambiguous_bar(
    resolver: Optional[AmbiguityResolver], trigger: str, bar: BarLike, index: int, examined: int, *,
    sign: int, fill_ticks: int, tick_size: float, stop: int, stop_source: str, target_u: int,
    be_pending: bool, be_arm_u: int, be_armed: bool, target_ticks: int,
) -> "Optional[ManagedWalk | _Continues]":
    """Ask the opt-in resolver about an ambiguous bar.

    Returns the finished walk (target or stop), ``_CONTINUES``, or ``None`` when there is no resolver or it declines, in which
    case the caller books the bar ``AMBIGUOUS`` exactly as the walker always has.
    """
    if resolver is None:
        return None
    is_long = sign == 1
    high_ticks, low_ticks = to_ticks(bar.high, tick_size), to_ticks(bar.low, tick_size)
    close = getattr(bar, "close", None)
    context = AmbiguousBar(
        trigger=trigger,
        open_u=sign * (to_ticks(bar.open, tick_size) - fill_ticks),
        favourable_u=sign * ((high_ticks if is_long else low_ticks) - fill_ticks),
        adverse_u=sign * ((low_ticks if is_long else high_ticks) - fill_ticks),
        close_u=None if close is None else sign * (to_ticks(close, tick_size) - fill_ticks),
        stop_u=stop, stop_source=stop_source, target_u=target_u,
        break_even_pending=be_pending, break_even_arm_u=be_arm_u,
    )
    answer = resolver(context)
    if answer is None:
        return None
    if answer.kind == KIND_TARGET:
        return ManagedWalk(KIND_TARGET, examined, index, target_ticks, fill_ticks + sign * stop, stop_source, be_armed)
    if answer.kind == KIND_STOP:
        level = answer.stop_u
        return _stopped(index, examined, fill_ticks + sign * level, level, answer.stop_source,
                        be_armed or answer.break_even_armed, bar, tick_size, sign, fill_ticks)
    if answer.kind == RESOLVE_CONTINUE and trigger == TRIGGER_ARM_AND_ENTRY:
        return _CONTINUES
    return None
