"""FROZEN reference (f8bc3e5): the authoritative S0 walker, used only as a parity oracle by tests/sensitivity.

The one managed-exit bar walker (completed one-minute bars, deterministic, no pandas / DuckDB).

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
from typing import Iterable, Optional, Protocol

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

_EPS = 1e-9


class BarLike(Protocol):
    open: float
    high: float
    low: float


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
) -> ManagedWalk:
    """Walk ``bars`` (the fill bar first) under ``exit_management`` and report how the trade ended.

    ``risk_ticks`` is the executed risk (fill to structural stop); every R-denominated parameter is measured against it.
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
                return ManagedWalk(KIND_AMBIGUOUS, examined, index, None, to_price_ticks(stop), stop_source, False)
            if hit_stop:
                return _stopped(index, examined, to_price_ticks(stop), stop, stop_source, be_armed, bar, tick_size, sign, fill_ticks)
            if hit_arm:
                if hit_be_level:
                    return ManagedWalk(KIND_AMBIGUOUS, examined, index, None, to_price_ticks(stop), stop_source, False)
                if hit_target:
                    return ManagedWalk(KIND_TARGET, examined, index, target_ticks, to_price_ticks(stop), stop_source, be_armed)
                be_pending = False
                be_armed = True
        else:
            if hit_stop and hit_target:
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
