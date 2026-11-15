"""One-minute managed exits: the completed-bar / next-bar rule, ratchet, previous-bar extreme, R distance, lock.

Tiny hand-built bar sequences.  Geometry used throughout (ES, tick 0.25):

    long   entry 5000, structural stop 4990   ->  R = 10 pts = 40 ticks,  +1R = 5010, +2R = 5020, +3R = 5030
    short  entry 5000, structural stop 5010   ->  R = 10 pts = 40 ticks,  +1R = 4990, +2R = 4980, +3R = 4970

The first bar's open is the fill (no entry slippage unless a profile says so).  The rule under test:

    a stop calculated from a COMPLETED bar is first live on the NEXT bar -- never inside the bar that produced it.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.replay.exit_management import (
    ExitManagement,
    ExitManagementError,
    STRATEGY_BE_THEN_TRAIL,
    STRATEGY_PREV_BAR_TRAIL,
    STRATEGY_PROFIT_LOCK,
    STRATEGY_R_TRAIL,
    TRAIL_PREV_BAR,
    TRAIL_R_DISTANCE,
)
from src.replay.fixed_r import FixedRPolicy, replay_setup
from src.replay.path import BarRecord
from src.replay.slippage import SlippageProfile

LONG = {"setup_id": "L", "side": "buy", "instrument": "ES", "entry_price": 5000.0,
        "structural_stop_price": 4990.0, "order_creation_ts": "2024-01-15 10:00:00+00:00"}
SHORT = {"setup_id": "S", "side": "sell", "instrument": "ES", "entry_price": 5000.0,
         "structural_stop_price": 5010.0, "order_creation_ts": "2024-01-15 10:00:00+00:00"}


def bars(*rows):
    start = pd.Timestamp("2024-01-15 10:00:00", tz="UTC")
    return [BarRecord(ts_event=start + pd.Timedelta(minutes=i), open=o, high=h, low=l, close=c, volume=1.0)
            for i, (o, h, l, c) in enumerate(rows)]


def run(setup, rows, em, target_r=3.0, slippage=None):
    return replay_setup(setup, bars(*rows), FixedRPolicy(target_r=target_r, exit_management=em), slippage=slippage)


def r_trail(arm, distance):
    return ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=arm, trail_distance_r=distance)


def prev_bar(arm):
    return ExitManagement(strategy=STRATEGY_PREV_BAR_TRAIL, trail_arm_r=arm)


# --- D. stop calculated from bar N is first active on bar N+1 ---------------------------------------------------------

def test_a_stop_calculated_from_bar_n_is_first_active_on_bar_n_plus_1_long():
    out = run(LONG, [
        (5000, 5004, 4998, 5003),    # 0: nothing armed
        (5003, 5012, 5002, 5010),    # 1: high 5012 reaches the +1R arm; new stop = 5012 - 0.5R(5 pts) = 5007, live from bar 2
        (5010, 5011, 5006, 5008),    # 2: low 5006 <= 5007 -> stopped by the stop calculated from bar 1
    ], r_trail(1.0, 0.5))
    assert out.outcome == "MANAGED_EXIT" and out.exit_reason == "TRAIL_STOP"
    assert out.bars_examined == 3
    assert out.exit_price == 5007.0 and out.stop_trigger_price == 5007.0
    assert out.exit_time == pd.Timestamp("2024-01-15 10:02:00", tz="UTC")
    assert out.exit_strategy == "r_trail" and out.exit_policy_id.startswith("XP-")


def test_a_stop_calculated_from_bar_n_is_first_active_on_bar_n_plus_1_short():
    out = run(SHORT, [
        (5000, 5002, 4996, 4997),
        (4997, 4998, 4988, 4990),    # 1: low 4988 reaches +1R (4990); new stop = 4988 + 5 = 4993, live from bar 2
        (4990, 4994, 4989, 4992),    # 2: high 4994 >= 4993 -> stopped
    ], r_trail(1.0, 0.5))
    assert out.outcome == "MANAGED_EXIT" and out.bars_examined == 3
    assert out.exit_price == 4993.0


def test_the_new_stop_is_never_applied_retroactively_inside_the_bar_that_produced_it():
    # Bar 1 reaches the arm AND trades back through the stop it just calculated (low 5000 <= 5007).  The order inside
    # the candle is unknown, so the new stop must not apply there: the trade survives bar 1.
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5012, 5000, 5011),    # arms (stop -> 5007 for bar 2) but its own low is below that stop
        (5011, 5013, 5009, 5012),    # bar 2: low 5009 > 5007 -> still open; stop is recalculated from bar 2 -> 5008
        (5012, 5012, 5007.75, 5009), # bar 3: low 5007.75 <= 5008 -> stopped at the ratcheted level
    ], r_trail(1.0, 0.5))
    assert out.bars_examined == 4, "bar 1 must NOT have been stopped out by its own newly calculated stop"
    assert out.exit_price == 5008.0 and out.exit_reason == "TRAIL_STOP"


def test_the_arming_bar_that_also_hits_the_initial_stop_is_stopped_by_the_initial_stop_not_ambiguous():
    # Only the live stop matters inside a bar: the structural stop was live, price traded through it.
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5012, 4989, 5000),    # reaches the arm and the structural stop in one bar
    ], r_trail(1.0, 0.5))
    assert out.outcome == "LOSS" and out.exit_reason == "STOP" and out.exit_price == 4990.0 and out.bars_examined == 2


# --- E. ratchet: the stop never widens --------------------------------------------------------------------------------

def test_the_trail_never_moves_below_the_structural_stop_or_below_a_stop_already_set_long():
    # Arm at 0.5R with a 2R distance: the candidate (extreme - 2R) is below the structural stop, so it is ignored.
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5006, 4995, 4996),    # arms at 5005; candidate 5006 - 20 pts = 4986 < 4990 -> stop stays 4990
        (4996, 4997, 4989, 4990),    # low 4989 <= 4990 -> the ORIGINAL stop (a trail never widened it)
    ], r_trail(0.5, 2.0))
    assert out.outcome == "LOSS" and out.exit_reason == "STOP" and out.exit_price == 4990.0


def test_a_lower_favourable_extreme_never_lowers_the_stop_long_and_short():
    for setup, rows, expected in (
        (LONG, [
            (5000, 5004, 4998, 5003),
            (5003, 5016, 5005, 5014),     # extreme 5016 -> stop 5011 (0.5R trail)
            (5014, 5014, 5012, 5013),     # lower high: candidate would be 5009 -> ignored, stop stays 5011
            (5013, 5013, 5010.5, 5011),   # low 5010.5 <= 5011 -> stopped at 5011 (not at 5009)
        ], 5011.0),
        (SHORT, [
            (5000, 5002, 4996, 4997),
            (4997, 4998, 4984, 4986),     # extreme 4984 -> stop 4989
            (4986, 4988, 4986, 4987),     # higher low: candidate 4991 -> ignored, stop stays 4989
            (4987, 4989.5, 4987, 4988),   # high 4989.5 >= 4989 -> stopped at 4989
        ], 4989.0),
    ):
        out = run(setup, rows, r_trail(1.0, 0.5))
        assert out.exit_reason == "TRAIL_STOP" and out.exit_price == expected and out.bars_examined == 4


# --- F. previous-bar extreme -------------------------------------------------------------------------------------------

def test_previous_bar_trail_uses_the_prior_completed_bar_low_for_a_long():
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5012, 5002, 5010),    # arms; stop for bar 2 = bar 1's low 5002
        (5010, 5011, 5006, 5008),    # no hit (5006 > 5002); stop for bar 3 = bar 2's low 5006
        (5008, 5009, 5004, 5005),    # low 5004 <= 5006 -> stopped at 5006 (bar 2's low), not at 5002 / 5004
    ], prev_bar(1.0))
    assert out.exit_reason == "TRAIL_STOP" and out.exit_price == 5006.0 and out.bars_examined == 4


def test_previous_bar_trail_uses_the_prior_completed_bar_high_for_a_short():
    out = run(SHORT, [
        (5000, 5002, 4996, 4997),
        (4997, 4998, 4988, 4990),    # arms; stop for bar 2 = bar 1's high 4998
        (4990, 4994, 4989, 4992),    # no hit (4994 < 4998); stop for bar 3 = bar 2's high 4994
        (4992, 4995, 4990, 4993),    # high 4995 >= 4994 -> stopped at 4994
    ], prev_bar(1.0))
    assert out.exit_reason == "TRAIL_STOP" and out.exit_price == 4994.0 and out.bars_examined == 4


def test_previous_bar_trail_stop_is_also_not_applied_inside_the_arming_bar():
    # The arming bar's own low (5002) is the stop for bar 2; bar 1 itself traded at 5002 yet is not stopped.
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5012, 5002, 5010),
        (5010, 5030.5, 5009, 5030),  # bar 2 reaches the hard target
    ], prev_bar(1.0))
    assert out.outcome == "WIN" and out.exit_reason == "TARGET" and out.exit_price == 5030.0


# --- G. exact R-distance arithmetic ------------------------------------------------------------------------------------

def test_r_distance_is_measured_in_ticks_of_the_executed_risk_and_rounds_the_distance_up():
    # Risk 7.75 pts = 31 ticks.  0.5R = 15.5 ticks -> 16 ticks (4.0 pts, rounded up: the stop is never tighter than asked).
    setup = {**LONG, "entry_price": 5000.0, "structural_stop_price": 4992.25}
    out = run(setup, [
        (5000, 5004, 4998, 5003),
        (5003, 5009, 5002, 5008),    # +1R = 5000 + 7.75 = 5007.75 -> arm; extreme 5009 -> stop 5009 - 4.0 = 5005
        (5008, 5008.5, 5004.75, 5005),
    ], r_trail(1.0, 0.5), target_r=3.0)
    assert out.risk_ticks == 31
    assert out.exit_reason == "TRAIL_STOP" and out.exit_price == 5005.0


def test_every_arm_point_rounds_up_but_is_not_pushed_a_tick_further_by_binary_float_noise():
    import math

    from src.replay.managed_exit import arm_threshold_ticks

    assert 2.2 * 25 > 55 and math.ceil(2.2 * 25) == 56    # the float product is 55.00000000000001 and a plain ceil says 56 ...
    assert arm_threshold_ticks(2.2, 25) == 55             # ... yet a 2.2R arm at 25 ticks of risk is exactly 55 ticks
    assert arm_threshold_ticks(0.28, 25) == 7 and arm_threshold_ticks(1.12, 25) == 28
    assert arm_threshold_ticks(0.5, 31) == 16             # a genuine fraction still rounds UP (15.5 -> 16)
    assert arm_threshold_ticks(1.0, 40) == 40 and arm_threshold_ticks(0.25, 7) == 2
    assert arm_threshold_ticks(1.1, 10) == 11 and arm_threshold_ticks(0.01, 10) == 1


def test_a_noise_exact_arm_point_arms_on_the_bar_that_reaches_it():
    # Risk 6.25 pts = 25 ticks.  2.2R = 55 ticks = 13.75 pts, so a bar that reaches +13.75 arms the trail (a plain ceil wanted 56).
    setup = {**LONG, "structural_stop_price": 4993.75}
    out = run(setup, [
        (5000, 5013.75, 4999.5, 5013),       # extreme = exactly the arm point -> armed; trail stop = 5013.75 - 1.75 = 5012
        (5013, 5013.25, 5011.5, 5012.25),    # the trail stop (5012) is live on this bar and it trades through it
    ], r_trail(2.2, 0.28), target_r=4.0)
    assert out.risk_ticks == 25
    assert out.exit_reason == "TRAIL_STOP" and out.exit_price == 5012.0


def test_the_trail_arms_only_once_the_arm_point_is_reached_by_a_completed_bar():
    out = run(LONG, [
        (5000, 5009.75, 4998, 5003),   # high 5009.75 < +1R (5010): not armed, stop stays 4990
        (5003, 5008, 4997, 4999),
        (4999, 5000, 4989.75, 4990),   # structural stop hit
    ], r_trail(1.0, 0.5))
    assert out.outcome == "LOSS" and out.exit_price == 4990.0


# --- H. break-even (existing documented rules) --------------------------------------------------------------------------

def test_break_even_does_not_move_the_stop_until_the_next_bar_and_keeps_its_ambiguity_rules():
    be = ExitManagement.break_even(1.0)
    # Arm on a clean bar (low stays above the entry): BE is live from the next bar.
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5012, 5002, 5010),    # arms BE (+1R); its low 5002 stays above the entry
        (5010, 5011, 4999, 5000),    # BE stop (the entry fill 5000) is first live here
    ], be, target_r=2.0)
    assert out.outcome == "BREAK_EVEN" and out.exit_price == 5000.0 and out.bars_examined == 3 and out.be_active
    # The arming bar that also touches the entry level is ambiguous (existing specification rule 12) -- it is NOT stopped.
    out = run(LONG, [(5000, 5004, 4998, 5003), (5003, 5012, 4999, 5010)], be, target_r=2.0)
    assert out.outcome == "AMBIGUOUS" and out.be_active is False
    # The arming bar that also touches the initial stop is ambiguous (rule 13).
    out = run(LONG, [(5000, 5004, 4998, 5003), (5003, 5012, 4989, 5010)], be, target_r=2.0)
    assert out.outcome == "AMBIGUOUS"


def test_a_break_even_exit_management_is_the_legacy_break_even_lens_exactly():
    rows = [(5000, 5004, 4998, 5003), (5003, 5012, 5002, 5010), (5010, 5011, 4999, 5000)]
    for setup in (LONG,):
        legacy = replay_setup(setup, bars(*rows), FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0))
        general = replay_setup(setup, bars(*rows), FixedRPolicy(target_r=2.0, exit_management=ExitManagement.break_even(1.0)))
        assert legacy.to_dict() == general.to_dict()


# --- stop vs target, hard target, the replay boundary -------------------------------------------------------------------

def test_stop_and_target_touched_by_the_same_bar_is_ambiguous_under_a_trail():
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5012, 5002, 5010),    # stop becomes 5007
        (5010, 5031, 5006, 5020),    # touches both the stop (5006 <= 5007) and the +3R target (5030)
    ], r_trail(1.0, 0.5))
    assert out.outcome == "AMBIGUOUS" and out.exit_price is None and out.exit_reason == "AMBIGUOUS"
    assert out.exit_time == pd.Timestamp("2024-01-15 10:02:00", tz="UTC")


def test_the_hard_target_still_ends_a_trailing_trade():
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5012, 5002, 5010),
        (5010, 5031, 5008, 5030),    # +3R reached, the 5007 stop untouched
    ], r_trail(1.0, 0.5))
    assert out.outcome == "WIN" and out.exit_reason == "TARGET" and out.exit_price == 5030.0


def test_no_exit_when_the_replay_boundary_arrives_first_and_reports_the_live_stop():
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5012, 5002, 5010),
        (5010, 5011, 5009, 5010),
    ], r_trail(1.0, 0.5))
    assert out.outcome == "NO_EXIT" and out.exit_reason == "SESSION_CLOSE" and out.exit_time is None and out.exit_price is None
    assert out.stop_trigger_price == 5007.0           # the stop in force when the bars ran out


# --- gaps: a stop installed from the previous bar can already be beyond the market ---------------------------------------

def test_a_trail_stop_already_beyond_the_market_fills_at_the_next_open_not_at_the_unreachable_stop():
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5012, 5002, 5006),    # arms; stop 5007 is ABOVE the close (the bar retraced) -> unreachable fill
        (5004, 5005, 5003, 5004),    # opens at 5004, already through the 5007 stop
    ], r_trail(1.0, 0.5))
    assert out.exit_reason == "TRAIL_STOP" and out.exit_price == 5004.0       # the open, not 5007


def test_the_initial_stop_keeps_the_replays_existing_stop_level_fill_convention():
    out = run(LONG, [(5000, 5004, 4998, 5003), (4985, 4986, 4984, 4985)], r_trail(1.0, 0.5))
    assert out.outcome == "LOSS" and out.exit_price == 4990.0               # existing convention: the stop level


# --- profit lock and break-even then trail -------------------------------------------------------------------------------

def test_profit_lock_moves_the_stop_to_the_locked_r_on_the_next_bar():
    em = ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.5, lock_r=0.5)
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5016, 5003, 5014),    # +1.5R = 5015 reached; its own low 5003 is below the lock level 5005 but irrelevant
        (5014, 5014.5, 5004, 5006),  # lock stop 5005 live here: low 5004 <= 5005
    ], em)
    assert out.outcome == "MANAGED_EXIT" and out.exit_reason == "LOCK_STOP"
    assert out.exit_price == 5005.0 and out.bars_examined == 3                  # +0.5R


def test_be_then_trail_breaks_even_first_then_trails_from_its_own_arm_point():
    em = ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=2.0,
                        trail_mode=TRAIL_R_DISTANCE, trail_distance_r=0.5)
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5011, 5002, 5010),    # BE arms cleanly -> stop 5000 from bar 2
        (5010, 5021, 5003, 5020),    # trail arm (+2R = 5020) reached: stop = 5021 - 5 = 5016 from bar 3
        (5020, 5022, 5015, 5016),    # low 5015 <= 5016 -> exit at the trail stop
    ], em, target_r=4.0)
    assert out.be_active is True
    assert out.exit_reason == "TRAIL_STOP" and out.exit_price == 5016.0 and out.bars_examined == 4


def test_be_then_trail_with_previous_bar_mode():
    em = ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=1.5, trail_mode=TRAIL_PREV_BAR)
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5011, 5002, 5010),    # BE arms -> stop 5000
        (5010, 5016, 5008, 5015),    # +1.5R = 5015 reached -> stop = bar 2's low 5008
        (5015, 5016, 5007, 5008),    # low 5007 <= 5008 -> stopped at 5008 (profit +0.8R)
    ], em, target_r=3.0)
    assert out.exit_reason == "TRAIL_STOP" and out.exit_price == 5008.0


def test_the_break_even_stop_is_the_floor_under_a_trail_that_starts_below_it():
    # 2R trail distance keeps the trail candidate below the entry; the BE stop (entry) stays the live stop.
    em = ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=1.0,
                        trail_mode=TRAIL_R_DISTANCE, trail_distance_r=2.0)
    out = run(LONG, [
        (5000, 5004, 4998, 5003),
        (5003, 5011, 5002, 5010),    # BE arm and trail arm on the same bar; candidate 5011 - 20 pts = 4991 < BE 5000
        (5010, 5011, 4999, 5000),
    ], em, target_r=3.0)
    assert out.outcome == "BREAK_EVEN" and out.exit_reason == "BREAK_EVEN" and out.exit_price == 5000.0


# --- execution penalty: the same slippage layer ---------------------------------------------------------------------------

def test_stop_slippage_is_applied_to_managed_stop_exits_and_target_slippage_to_targets():
    profile = SlippageProfile(name="t", stop_slippage_ticks=2, target_slippage_ticks=1)
    rows = [(5000, 5004, 4998, 5003), (5003, 5012, 5002, 5010), (5010, 5011, 5006, 5008)]
    out = run(LONG, rows, r_trail(1.0, 0.5), slippage=profile)
    assert out.exit_price == 5007.0 - 0.5                                     # 2 ticks adverse on a long's sell stop
    out_short = run(SHORT, [(5000, 5002, 4996, 4997), (4997, 4998, 4988, 4990), (4990, 4994, 4989, 4992)],
                    r_trail(1.0, 0.5), slippage=profile)
    assert out_short.exit_price == 4993.0 + 0.5                               # adverse for a short
    target = run(LONG, rows[:2] + [(5010, 5031, 5008, 5030)], r_trail(1.0, 0.5), slippage=profile)
    assert target.outcome == "WIN" and target.exit_price == 5030.0 - 0.25


def test_the_executed_fill_with_entry_slippage_sets_the_risk_every_r_parameter_is_measured_against():
    profile = SlippageProfile(name="t", entry_slippage_ticks=2)               # long fills 2 ticks (0.5) worse: 5000.5
    out = run(LONG, [(5000, 5004, 4998, 5003)], r_trail(1.0, 0.5), slippage=profile)
    assert out.fill_price == 5000.5 and out.risk_ticks == 42                   # (5000.5 - 4990) / 0.25


# --- policy validation ------------------------------------------------------------------------------------------------------

def test_a_policy_takes_break_even_trigger_or_exit_management_never_both_and_arms_must_precede_the_target():
    with pytest.raises(ValueError, match="either break_even_trigger_r or exit_management"):
        FixedRPolicy(target_r=3.0, break_even_trigger_r=1.0, exit_management=r_trail(1.0, 0.5))
    with pytest.raises(ExitManagementError, match="strictly below"):
        FixedRPolicy(target_r=1.5, exit_management=r_trail(1.5, 0.5))
    with pytest.raises(ExitManagementError, match="strictly below"):
        FixedRPolicy(target_r=2.0, exit_management=ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=2.0, lock_r=0.5))
    # The plain fixed target is the unmanaged replay.
    assert FixedRPolicy(target_r=2.0, exit_management=ExitManagement()).managed_exit is None


# --- properties over random bar sequences: no lookahead, ratchet only ----------------------------------------------------

import random  # noqa: E402

from src.replay.managed_exit import KIND_NO_EXIT, walk_managed_exit  # noqa: E402

_EVERY_STRATEGY = (
    r_trail(0.5, 0.25), r_trail(1.0, 0.75), r_trail(1.5, 1.5), prev_bar(0.5), prev_bar(1.5),
    ExitManagement.break_even(0.75),
    ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.0, lock_r=0.25),
    ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=0.5, trail_arm_r=1.0, trail_mode=TRAIL_R_DISTANCE, trail_distance_r=0.5),
    ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=1.0, trail_mode=TRAIL_PREV_BAR),
)


def _random_bars(rng, is_long, n):
    out, px = [], 5000.0
    sign = 1 if is_long else -1
    for _ in range(n):
        drift = rng.gauss(0.6 * sign, 2.5)
        close = px + drift
        high = max(px, close) + abs(rng.gauss(0, 1.5))
        low = min(px, close) - abs(rng.gauss(0, 1.5))
        q = lambda v: round(v * 4) / 4  # noqa: E731
        out.append(BarRecord(ts_event=pd.Timestamp("2024-01-15 10:00:00", tz="UTC") + pd.Timedelta(minutes=len(out)),
                             open=q(px), high=q(high), low=q(low), close=q(close), volume=1.0))
        px = q(close)
    return out


def _walk(is_long, em, bar_list):
    fill, risk = 20000, 40
    return walk_managed_exit(
        is_long=is_long, fill_ticks=fill, stop_ticks=fill - risk if is_long else fill + risk,
        target_ticks=fill + 120 if is_long else fill - 120, risk_ticks=risk, exit_management=em, bars=bar_list,
    )


@pytest.mark.parametrize("em", _EVERY_STRATEGY, ids=lambda e: e.label())
@pytest.mark.parametrize("is_long", (True, False))
def test_a_stop_is_a_function_of_earlier_bars_only_and_only_ever_ratchets(em, is_long):
    rng = random.Random(f"{em.policy_id()}-{is_long}")
    exits_checked = 0
    for _ in range(120):
        sequence = _random_bars(rng, is_long, rng.choice([5, 12, 30, 60]))
        full = _walk(is_long, em, sequence)

        # Ratchet: over growing prefixes the stop in force only moves in the favourable direction.
        previous = None
        for end in range(1, len(sequence) + 1):
            part = _walk(is_long, em, sequence[:end])
            if part.kind != KIND_NO_EXIT:
                break
            if previous is not None:
                assert (part.stop_ticks >= previous) if is_long else (part.stop_ticks <= previous)
            previous = part.stop_ticks

        # No lookahead: the stop that decided bar k was fully determined by bars 0..k-1, and no earlier bar ended the trade.
        if full.exit_bar_index is not None:
            before = _walk(is_long, em, sequence[:full.exit_bar_index])
            if full.exit_bar_index > 0:
                assert before.kind == KIND_NO_EXIT
                assert before.stop_ticks == full.stop_ticks
            exits_checked += 1
    assert exits_checked > 20, "the random corpus must actually exercise exits"
