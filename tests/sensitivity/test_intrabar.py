"""Intrabar sequence resolution: hand-built OHLC fixtures, an independent tick-stepping oracle and S0 differential parity.

Geometry (ES, tick 0.25), as in tests/replay/test_managed_exit.py::

    long   entry 5000, structural stop 4990 -> R = 40 ticks;  +1R 5010, +2R 5020, +3R 5030
    short  entry 5000, structural stop 5010 -> R = 40 ticks;  +1R 4990, +2R 4980, +3R 4970

The first bar's open is the fill.  Every expected value below is derived by hand from the bar and the rule, not by calling the
implementation under test.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import math

import numpy as np
import pandas as pd
import pytest

from src.replay.exit_management import ExitManagement
from src.replay.fixed_r import FixedRPolicy, replay_setup
from src.replay.managed_exit import (
    KIND_STOP,
    KIND_TARGET,
    RESOLVE_CONTINUE,
    SOURCE_BREAK_EVEN,
    SOURCE_INITIAL,
    SOURCE_TRAIL,
    TRIGGER_ARM_AND_ENTRY,
    TRIGGER_ARM_AND_STOP,
    TRIGGER_STOP_AND_TARGET,
    AmbiguousBar,
)
from src.replay.path import BarRecord
from src.replay.slippage import get_slippage_profile
from src.sensitivity.intrabar import (
    ADVERSE_FIRST,
    FAVOURABLE_FIRST,
    MODE_ADVERSE,
    MODE_FAVOURABLE,
    Branch,
    SequenceResolver,
    choose,
    run_sequence,
)
from src.sensitivity.scenarios import S0, S1, S2
from tests.replay.test_managed_exit import LONG, SHORT, bars
from tests.sensitivity.reference_s0 import fixed_r_v1 as reference

BE_1R = ExitManagement.break_even(1.0)


def play(setup, rows, policy, scenario=S0, slippage=None):
    return replay_setup(setup, bars(*rows), policy, slippage=slippage, ambiguity=scenario.resolver())


def trio(setup, rows, policy, slippage=None):
    return tuple(play(setup, rows, policy, s, slippage) for s in (S0, S1, S2))


# --- A. the clear cases are untouched -----------------------------------------------------------------------------------

def test_clear_stop_first_loss_is_identical_in_every_scenario():
    s0, s1, s2 = trio(LONG, [(5000, 5003, 4989, 4991)], FixedRPolicy(2))
    assert s0.outcome == "LOSS" and s0.exit_price == 4990
    assert asdict(s0) == asdict(s1) == asdict(s2)


def test_clear_target_first_win_is_identical_in_every_scenario():
    s0, s1, s2 = trio(LONG, [(5000, 5021, 4999, 5020)], FixedRPolicy(2))
    assert s0.outcome == "WIN" and s0.exit_price == 5020
    assert asdict(s0) == asdict(s1) == asdict(s2)


def test_a_resolver_is_never_consulted_for_a_trade_without_an_ambiguous_bar():
    resolver = SequenceResolver(MODE_ADVERSE)
    out = replay_setup(LONG, bars((5000, 5003, 4989, 4991)), FixedRPolicy(2), ambiguity=resolver)
    assert out.outcome == "LOSS" and resolver.counts["bars"] == 0


# --- B. stop and target in one bar ----------------------------------------------------------------------------------------

def test_same_bar_stop_and_target_adverse_books_the_stop_favourable_the_target():
    s0, s1, s2 = trio(LONG, [(5000, 5021, 4989, 5005)], FixedRPolicy(2))
    assert s0.outcome == "AMBIGUOUS" and s0.exit_price is None
    assert (s1.outcome, s1.exit_reason, s1.exit_price) == ("LOSS", "STOP", 4990)
    assert (s2.outcome, s2.exit_reason, s2.exit_price) == ("WIN", "TARGET", 5020)
    # the same bar, hence the same settlement time, in every scenario
    assert s0.exit_time == s1.exit_time == s2.exit_time == pd.Timestamp("2024-01-15 10:00:00+00:00")


def test_short_is_the_exact_mirror_of_long():
    long_out = trio(LONG, [(5000, 5021, 4989, 5005)], FixedRPolicy(2))
    short_out = trio(SHORT, [(5000, 5011, 4979, 4995)], FixedRPolicy(2))
    for a, b in zip(long_out, short_out):
        assert a.outcome == b.outcome and a.exit_reason == b.exit_reason
        if a.exit_price is not None:
            assert 10000 - a.exit_price == b.exit_price


def test_fixed_2r_versus_fixed_3r_geometry_changes_whether_the_bar_is_ambiguous():
    rows = [(5000, 5026, 4989, 5005)]                 # reaches +2.6R and the stop
    s0, s1, s2 = trio(LONG, rows, FixedRPolicy(2))
    assert s0.outcome == "AMBIGUOUS" and (s1.outcome, s2.outcome) == ("LOSS", "WIN")
    t0, t1, t2 = trio(LONG, rows, FixedRPolicy(3))    # +3R = 5030 is not reached: only the stop is
    assert t0.outcome == t1.outcome == t2.outcome == "LOSS"


# --- C. bar-open constraints and gaps ----------------------------------------------------------------------------------

def test_a_bar_opening_through_the_stop_stopped_the_trade_before_the_target_could_print():
    rows = [(5000, 5003, 4998, 5001), (4985, 5025, 4984, 5010)]
    s0, s1, s2 = trio(LONG, rows, FixedRPolicy(2))
    assert s0.outcome == "AMBIGUOUS"
    for s in (s1, s2):                                # both feasible orders agree: this is not an assumption
        assert (s.outcome, s.exit_price) == ("LOSS", 4990)


def test_a_bar_opening_through_the_target_filled_it_before_the_stop_could_print():
    rows = [(5000, 5003, 4998, 5001), (5022, 5030, 4985, 5010)]
    s0, s1, s2 = trio(LONG, rows, FixedRPolicy(2))
    assert s0.outcome == "AMBIGUOUS"
    for s in (s1, s2):
        assert (s.outcome, s.exit_price) == ("WIN", 5020)   # the target level, never the better gap open


def test_determinate_and_sequence_dependent_bars_are_counted_separately():
    gap = SequenceResolver(MODE_ADVERSE)
    replay_setup(LONG, bars((5000, 5003, 4998, 5001), (4985, 5025, 4984, 5010)), FixedRPolicy(2), ambiguity=gap)
    assert (gap.counts["determinate"], gap.counts["sequence_dependent"]) == (1, 0)
    unknowable = SequenceResolver(MODE_ADVERSE)
    replay_setup(LONG, bars((5000, 5021, 4989, 5005)), FixedRPolicy(2), ambiguity=unknowable)
    assert (unknowable.counts["determinate"], unknowable.counts["sequence_dependent"]) == (0, 1)
    assert unknowable.counts[f"trigger:{TRIGGER_STOP_AND_TARGET}"] == 1


# --- D. break-even arming bar ---------------------------------------------------------------------------------------------

def test_a_clean_arming_bar_is_not_ambiguous_and_nothing_changes():
    rows = [(5000, 5004, 4999, 5003), (5003, 5011, 5002, 5010), (5010, 5011, 4999, 5000)]
    s0, s1, s2 = trio(LONG, rows, FixedRPolicy(2, exit_management=BE_1R))
    assert s0.outcome == "BREAK_EVEN"
    assert asdict(s0) == asdict(s1) == asdict(s2)


def test_arming_bar_that_also_touches_the_entry_level_continues_or_exits_at_entry():
    # bar 2 reaches the +1R arm (5010) and the entry level (4999 <= 5000) but neither the stop nor the target
    rows = [(5000, 5004, 5000.5, 5002), (5002, 5012, 4999, 5005)]
    s0, s1, s2 = trio(LONG, rows, FixedRPolicy(2, exit_management=BE_1R))
    assert s0.outcome == "AMBIGUOUS" and s0.exit_time == pd.Timestamp("2024-01-15 10:01:00+00:00")
    # adverse: price arms break-even on the way up, then falls back through the entry: flat at the entry fill
    assert (s1.outcome, s1.exit_reason, s1.exit_price) == ("BREAK_EVEN", "BREAK_EVEN", 5000)
    assert s1.be_active and s1.exit_time == pd.Timestamp("2024-01-15 10:01:00+00:00")
    # favourable: the dip came BEFORE the arm; the trade survives with break-even armed (no more bars: NO_EXIT)
    assert s2.outcome == "NO_EXIT" and s2.be_active


def test_a_surviving_arming_bar_then_resolves_on_later_bars_with_its_own_chronology():
    rally = [(5000, 5004, 5000.5, 5002), (5002, 5012, 4999, 5005), (5005, 5021, 5004, 5020)]
    _, s1, s2 = trio(LONG, rally, FixedRPolicy(2, exit_management=BE_1R))
    assert (s1.outcome, s1.exit_time) == ("BREAK_EVEN", pd.Timestamp("2024-01-15 10:01:00+00:00"))
    assert (s2.outcome, s2.exit_price, s2.exit_time) == ("WIN", 5020, pd.Timestamp("2024-01-15 10:02:00+00:00"))
    fade = [(5000, 5004, 5000.5, 5002), (5002, 5012, 4999, 5005), (5005, 5006, 4999.75, 5000.5)]
    _, f1, f2 = trio(LONG, fade, FixedRPolicy(2, exit_management=BE_1R))
    assert f1.outcome == f2.outcome == "BREAK_EVEN"
    assert f1.exit_time < f2.exit_time                # the survivor settles one bar later


def test_arming_bar_that_also_touches_the_initial_stop_is_a_loss_or_a_break_even():
    # test_13 of the break-even specification: reaches +1R and the -1R stop in one bar
    s0, s1, s2 = trio(LONG, [(5000, 5012, 4988, 5002)], FixedRPolicy(2, exit_management=BE_1R))
    assert s0.outcome == "AMBIGUOUS"
    assert (s1.outcome, s1.exit_price) == ("LOSS", 4990)
    assert (s2.outcome, s2.exit_price) == ("BREAK_EVEN", 5000)


def test_entry_arm_and_target_in_one_bar_is_a_win_in_both_feasible_orders():
    rows = [(5000, 5004, 5000.5, 5002), (5002, 5022, 4999, 5018)]
    s0, s1, s2 = trio(LONG, rows, FixedRPolicy(2, exit_management=BE_1R))
    assert s0.outcome == "AMBIGUOUS"
    assert (s1.outcome, s1.exit_price) == (s2.outcome, s2.exit_price) == ("WIN", 5020)


# --- E. trailing is never activated retroactively -----------------------------------------------------------------------------

MANAGED_3R = ExitManagement(strategy="be_then_trail", be_arm_r=2.5, trail_arm_r=2.5, trail_mode="prev_bar")


def test_trail_stop_installed_from_the_previous_bar_is_the_live_stop_and_gap_fills_at_the_open():
    # bar 2 arms 2.5R (5025) and prints a new high; the prev-bar trail is calculated from bar 2 and is live from bar 3.
    rows = [(5000, 5004, 4998, 5003), (5003, 5026, 5002, 5024), (5024, 5031, 5001, 5020)]
    out = trio(LONG, rows, FixedRPolicy(3, exit_management=MANAGED_3R))
    # bar 3 touches the 3R target (5030) and the trail stop (5002 = bar 2's low, first live on bar 3): ambiguous in S0
    assert out[0].outcome == "AMBIGUOUS"
    assert (out[1].outcome, out[1].exit_reason, out[1].exit_price) == ("MANAGED_EXIT", "TRAIL_STOP", 5002)
    assert (out[2].outcome, out[2].exit_price) == ("WIN", 5030)
    # the trail never reached back into bar 2: bar 2 itself did not exit although its low (5002) equals the new trail level
    assert out[1].bars_examined == 3


def test_a_trail_stop_already_beyond_the_market_fills_at_the_open_in_the_adverse_scenario():
    rows = [(5000, 5004, 4998, 5003), (5003, 5026, 5002, 5024), (5000, 5031, 4999, 5020)]
    out = trio(LONG, rows, FixedRPolicy(3, exit_management=MANAGED_3R))
    assert out[0].outcome == "AMBIGUOUS"
    # the bar opens at 5000, below the 5002 trail stop installed by bar 2: filled at the open, never at the unreachable 5002
    assert (out[1].outcome, out[1].exit_price) == ("MANAGED_EXIT", 5000)


def test_a_ratcheted_trail_is_the_live_stop_when_a_later_bar_is_ambiguous():
    # bar 1 arms break-even + trail (2.5R = 5025); the trail (previous bar's low) ratchets 5002 -> 5010 over bars 1-2 and never widens;
    # bar 3 then touches that RATCHETED stop (5010) and the 3R target (5030).
    rows = [(5000, 5004, 4998, 5003), (5003, 5026, 5002, 5024), (5024, 5027, 5010, 5026), (5026, 5031, 5009, 5028)]
    s0, s1, s2 = trio(LONG, rows, FixedRPolicy(3, exit_management=MANAGED_3R))
    assert s0.outcome == "AMBIGUOUS" and s0.exit_time == pd.Timestamp("2024-01-15 10:03:00+00:00") and s0.stop_trigger_price == 5010
    assert (s1.outcome, s1.exit_reason, s1.exit_price) == ("MANAGED_EXIT", "TRAIL_STOP", 5010)       # not the 5002 of bar 1, not the 4990 stop
    assert (s2.outcome, s2.exit_price) == ("WIN", 5030) and s1.bars_examined == s2.bars_examined == 4


# --- F. execution layers ------------------------------------------------------------------------------------------------------

def test_slippage_is_applied_to_the_resolved_exit_with_the_shared_layer():
    moderate = get_slippage_profile("moderate")       # 2 adverse entry / stop ticks, no target slippage
    s0, s1, s2 = trio(LONG, [(5000, 5025, 4985, 5005)], FixedRPolicy(2), slippage=moderate)
    # fill 5000.5 (2 ticks adverse); risk 42 ticks -> target 84 ticks = 5021.5, stop 4990; stop fills 2 ticks worse
    assert s0.fill_price == 5000.5 and s0.outcome == "AMBIGUOUS"
    assert (s1.outcome, s1.exit_price) == ("LOSS", 4989.5)
    assert (s2.outcome, s2.exit_price) == ("WIN", 5021.5)


def test_no_exit_is_not_touched_by_any_ambiguity_scenario():
    rows = [(5000, 5004, 4998, 5003), (5003, 5008, 4995, 5001)]
    s0, s1, s2 = trio(LONG, rows, FixedRPolicy(2))
    assert s0.outcome == "NO_EXIT"
    assert asdict(s0) == asdict(s1) == asdict(s2)


# --- G. the engine against an independent tick-stepping oracle -----------------------------------------------------------------

def _oracle(bar: AmbiguousBar, order: str):
    """Walk the canonical path one tick at a time (a different algorithm from run_sequence's leg / level events)."""
    o, lo, hi, c = bar.open_u, bar.adverse_u, bar.favourable_u, bar.close_u
    waypoints = [o, lo, hi, c] if order == ADVERSE_FIRST else [o, hi, lo, c]
    stop, source, pending, armed = bar.stop_u, bar.stop_source, bar.break_even_pending, False
    visited = [o]
    for a, b in zip(waypoints, waypoints[1:]):
        step = 1 if b > a else -1
        visited.extend(range(a + step, b + step, step) if a != b else [])
    for price in visited:
        if price >= bar.target_u:
            return (KIND_TARGET, 0, "")
        if pending and price >= bar.break_even_arm_u:
            pending, armed = False, True
            if stop < 0:
                stop, source = 0, SOURCE_BREAK_EVEN
        if price <= stop:
            return (KIND_STOP, stop, source)
    return (RESOLVE_CONTINUE, 0, "")


def _random_bars(rng, n):
    out = []
    while len(out) < n:
        risk = int(rng.integers(8, 60))
        stop = -risk
        target = int(risk * rng.choice([1.5, 2, 3]))
        arm = int(rng.integers(1, max(2, target - 1)))
        pending = bool(rng.integers(0, 2))
        installed = rng.choice([SOURCE_INITIAL, SOURCE_TRAIL])
        live = stop if not pending or installed == SOURCE_INITIAL else stop
        lo = int(rng.integers(-2 * risk, risk))
        hi = int(rng.integers(max(lo, -risk // 2), 2 * target))
        if hi < lo:
            continue
        o = int(rng.integers(lo, hi + 1))
        c = int(rng.integers(lo, hi + 1))
        out.append(AmbiguousBar(
            trigger=TRIGGER_STOP_AND_TARGET, open_u=o, favourable_u=hi, adverse_u=lo, close_u=c, stop_u=live,
            stop_source=SOURCE_INITIAL, target_u=target, break_even_pending=pending, break_even_arm_u=arm if pending else 0))
    return out


def test_sequence_engine_matches_the_independent_tick_oracle_on_random_bars():
    rng = np.random.default_rng(20261010)
    checked = 0
    for bar in _random_bars(rng, 4000):
        if bar.break_even_pending and not bar.break_even_arm_u < bar.target_u:
            continue
        for order in (ADVERSE_FIRST, FAVOURABLE_FIRST):
            got = run_sequence(bar, order)
            assert got is not None
            assert (got.kind, got.stop_u if got.kind == KIND_STOP else 0, got.stop_source if got.kind == KIND_STOP else "") \
                == _oracle(bar, order), (bar, order)
            checked += 1
    assert checked > 7000


def test_choose_ranks_target_over_survival_over_stop_exits_and_ties_go_to_adverse_first():
    win, live = Branch(KIND_TARGET), Branch(RESOLVE_CONTINUE, break_even_armed=True)
    flat, loss = Branch(KIND_STOP, 0, SOURCE_BREAK_EVEN, True), Branch(KIND_STOP, -40, SOURCE_INITIAL)
    assert choose(loss, win, MODE_ADVERSE) is loss and choose(loss, win, MODE_FAVOURABLE) is win
    assert choose(live, flat, MODE_ADVERSE) is flat and choose(live, flat, MODE_FAVOURABLE) is live
    assert choose(flat, loss, MODE_ADVERSE) is loss and choose(flat, loss, MODE_FAVOURABLE) is flat
    twin = Branch(KIND_STOP, -40, SOURCE_INITIAL, True)
    assert choose(loss, twin, MODE_ADVERSE) is loss and choose(loss, twin, MODE_FAVOURABLE) is loss


@pytest.mark.parametrize("broken", [
    dict(close_u=None), dict(adverse_u=50, favourable_u=10), dict(open_u=999), dict(close_u=-999)])
def test_inconsistent_or_missing_ohlc_is_never_guessed(broken):
    base = AmbiguousBar(TRIGGER_STOP_AND_TARGET, 0, 90, -50, 5, -40, SOURCE_INITIAL, 80, False, 0)
    assert run_sequence(replace(base, **broken), ADVERSE_FIRST) is None
    resolver = SequenceResolver(MODE_ADVERSE)
    assert resolver(replace(base, **broken)) is None and resolver.counts["unresolved"] == 1


def test_an_unresolved_bar_stays_ambiguous_exactly_as_in_s0():
    class Decline:
        def __call__(self, bar):
            return None
    out = replay_setup(LONG, bars((5000, 5021, 4989, 5005)), FixedRPolicy(2), ambiguity=Decline())
    assert out.outcome == "AMBIGUOUS" and out.exit_price is None


# --- H. differential parity with the frozen S0 reference ------------------------------------------------------------------------

POLICIES = [
    FixedRPolicy(2), FixedRPolicy(3), FixedRPolicy(1.5),
    FixedRPolicy(2, break_even_trigger_r=1.0), FixedRPolicy(2, break_even_trigger_r=0.5),
    FixedRPolicy(3, exit_management=MANAGED_3R),
    FixedRPolicy(3, exit_management=ExitManagement(strategy="be_then_trail", be_arm_r=1.0, trail_arm_r=1.5, trail_mode="prev_bar")),
    FixedRPolicy(3, exit_management=ExitManagement(strategy="be_then_trail", be_arm_r=1.0, trail_arm_r=1.5,
                                                   trail_mode="r_distance", trail_distance_r=0.75)),
    FixedRPolicy(3, exit_management=ExitManagement(strategy="r_trail", trail_arm_r=1.0, trail_distance_r=0.5)),
    FixedRPolicy(3, exit_management=ExitManagement(strategy="prev_bar_trail", trail_arm_r=1.0)),
    FixedRPolicy(3, exit_management=ExitManagement(strategy="profit_lock", lock_arm_r=1.0, lock_r=0.25)),
]


def _random_path(rng, side, n=40):
    """A random-walk session; the per-minute volatility (in ticks) varies so bars range from quiet to wide enough to touch
    a 1R stop and a 2-3R target in one minute."""
    vol = float(rng.choice([4, 8, 14, 22, 32]))
    price, rows = 5000.0 + float(rng.integers(-3, 4)) * 0.25, []
    for _ in range(n):
        o = price
        drift = float(rng.normal(0, vol)) * 0.25
        c = o + drift
        hi = max(o, c) + abs(float(rng.normal(0, vol))) * 0.25
        lo = min(o, c) - abs(float(rng.normal(0, vol))) * 0.25
        q = lambda v: round(v * 4) / 4
        rows.append((q(o), q(hi), q(lo), q(c)))
        price = q(c)
    return rows


def _setup(side):
    return LONG if side == "buy" else SHORT


def _fields(outcome):
    d = asdict(outcome)
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}


def _move(o):
    if o.outcome in ("WIN", "LOSS", "BREAK_EVEN", "MANAGED_EXIT") and o.exit_price is not None:
        return (o.exit_price - o.fill_price) * (1 if o.side == "buy" else -1)
    return 0.0


def test_s0_is_the_frozen_reference_and_s1_s2_only_differ_where_s0_is_ambiguous():
    rng = np.random.default_rng(7)
    ambiguous = decided = 0
    for case in range(3000):
        side = "buy" if case % 2 == 0 else "sell"
        policy = POLICIES[case % len(POLICIES)]
        slip = None if case % 3 else get_slippage_profile("moderate")
        rows = _random_path(rng, side)
        setup = _setup(side)
        ref = reference.replay_setup(setup, bars(*rows), reference.FixedRPolicy(
            policy.target_r, break_even_trigger_r=policy.break_even_trigger_r, exit_management=policy.exit_management), slippage=slip)
        s0 = play(setup, rows, policy, S0, slip)
        assert _fields(s0) == _fields(ref)                           # the modified code, no resolver == frozen f8bc3e5
        s1, s2 = play(setup, rows, policy, S1, slip), play(setup, rows, policy, S2, slip)
        if s0.outcome != "AMBIGUOUS":
            assert _fields(s1) == _fields(s2) == _fields(s0)         # not one byte moves unless a bar was ambiguous
            decided += 1
            continue
        ambiguous += 1
        assert _move(s1) <= _move(s2) + 1e-9                         # adverse never beats favourable on the same trade
        for s in (s1, s2):
            assert s.exit_time is None or s.exit_time >= s0.exit_time
            assert s.fill_price == s0.fill_price and s.target_price == s0.target_price
    assert ambiguous > 100 and decided > 400


def test_long_short_mirror_property_under_every_scenario():
    rng = np.random.default_rng(99)
    for case in range(600):
        policy = POLICIES[case % len(POLICIES)]
        rows = _random_path(rng, "buy")
        mirror = [(10000 - o, 10000 - l, 10000 - h, 10000 - c) for o, h, l, c in rows]
        for scenario in (S0, S1, S2):
            a, b = play(LONG, rows, policy, scenario), play(SHORT, mirror, policy, scenario)
            assert (a.outcome, a.exit_reason, a.exit_time, a.bars_examined, a.be_active) == \
                   (b.outcome, b.exit_reason, b.exit_time, b.bars_examined, b.be_active)
            if a.exit_price is not None:
                assert 10000 - a.exit_price == b.exit_price
