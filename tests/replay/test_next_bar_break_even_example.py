"""Regression test for ``examples/next_bar_break_even.py``.

A break-even stop calculated from a completed bar must be live from the NEXT bar.  The example's bar 1 reaches the
+1R trigger and also trades back through the entry price; if the new stop were applied inside that bar the trade
would end on bar 1 instead of bar 3.
"""

import pandas as pd

from examples.next_bar_break_even import make_bars, replay, stop_after_each_bar
from src.sensitivity.scenarios import S1
from src.replay.fixed_r import FixedRPolicy, replay_setup
from examples.next_bar_break_even import BREAK_EVEN, SETUP, TARGET_R

TICK = 0.25


def test_the_stop_after_the_trigger_bar_is_break_even_but_was_not_live_inside_it():
    walks = stop_after_each_bar()
    initial_stop, after_bar_0, after_bar_1 = 4990.0, walks[0], walks[1]
    assert not after_bar_0.be_armed and after_bar_0.stop_ticks * TICK == initial_stop
    # Bar 1 completes with the trigger reached: the trade survives it and the stop moves to the entry price.
    assert after_bar_1.kind == "NO_EXIT" and after_bar_1.be_armed
    assert after_bar_1.stop_ticks * TICK == 5000.0
    # The bar-1 low (4999) is below that new stop, so only a retroactive stop could have ended the trade here.
    assert make_bars()[1].low < 5000.0


def test_the_trade_ends_at_break_even_on_the_bar_after_the_stop_became_live():
    out = replay()
    bars = make_bars()
    assert out.outcome == "BREAK_EVEN" and out.exit_price == 5000.0
    assert out.bars_examined == 4 and out.be_active is True
    assert out.exit_time == bars[3].ts_event            # bar 2 survives (its low 5006 is above 5000); bar 3 stops


def test_applying_the_stop_inside_the_trigger_bar_gives_a_different_answer():
    bars = make_bars()
    retroactive = replay_setup(SETUP, bars, FixedRPolicy(target_r=TARGET_R, exit_management=BREAK_EVEN),
                               ambiguity=S1.resolver())
    assert retroactive.exit_time == bars[1].ts_event     # the old reading: out on the trigger bar
    assert replay().exit_time == bars[3].ts_event        # the next-bar reading: out two bars later
    assert replay().exit_time - retroactive.exit_time == pd.Timedelta(minutes=2)


def test_without_a_resolver_the_same_bars_are_ambiguous_not_guessed():
    out = replay(next_bar_be=False)
    assert out.outcome == "AMBIGUOUS" and out.bars_examined == 2
