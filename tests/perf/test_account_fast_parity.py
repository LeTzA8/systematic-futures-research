"""The accelerated account kernel must reproduce the authoritative simulator exactly, field for field.

Every comparison is against ``simulate_prop_evaluation`` itself (unmodified), over seeded random worlds that include the
cases an optimisation could silently get wrong.  A single differing field of a single evaluation fails the test.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.perf.account_fast import FastAccountSimulator
from src.perf.synthetic import build_synthetic_study
from src.research.prop_simulator import PropTradeBook, simulate_prop_evaluation
from tests.perf.random_accounts import differences, random_world, same_value


def _compare_world(world) -> tuple[int, dict[str, int]]:
    book = PropTradeBook(world["trades"])
    sim = FastAccountSimulator(world["rulebook"], world["policy"], world["fee"], one_trade_per_session=world["one_trade_per_session"])
    cbook = sim.compile_book(book)
    assert cbook is not None
    outcomes: dict[str, int] = {}
    for start in world["starts"]:
        want = simulate_prop_evaluation(
            book, start, world["rulebook"], world["policy"], world["fee"], record_curves=False,
            one_trade_per_session=world["one_trade_per_session"], _sizing_cache={})
        got = sim.simulate(cbook, start)
        assert differences(want, got) == [], f"start {start}"
        outcomes[want.outcome] = outcomes.get(want.outcome, 0) + 1
    return len(world["starts"]), outcomes


@pytest.mark.parametrize("block", range(8))
def test_random_worlds_match_the_authoritative_simulator(block):
    total, seen = 0, {}
    for seed in range(block * 40, block * 40 + 40):
        n, outcomes = _compare_world(random_world(seed))
        total += n
        for key, value in outcomes.items():
            seen[key] = seen.get(key, 0) + value
    assert total > 1_000


def test_the_random_worlds_exercise_every_terminal_state_and_skip_reason():
    """Guard against a generator that stops reaching the branches the parity claim depends on."""
    seen_outcomes: dict[str, int] = {}
    skips = dict(zero=0, invalid=0, policy=0, dll=0, open=0, lockouts=0, floor=0)
    for seed in range(320):
        world = random_world(seed)
        book = PropTradeBook(world["trades"])
        for start in world["starts"]:
            r = simulate_prop_evaluation(book, start, world["rulebook"], world["policy"], world["fee"], record_curves=False,
                                         one_trade_per_session=world["one_trade_per_session"], _sizing_cache={})
            seen_outcomes[r.outcome] = seen_outcomes.get(r.outcome, 0) + 1
            skips["zero"] += r.skipped_zero_contracts
            skips["invalid"] += r.skipped_invalid
            skips["policy"] += r.skipped_trading_policy
            skips["dll"] += r.skipped_dll_lockout
            skips["open"] += r.trades_open_at_end
            skips["lockouts"] += r.dll_lockouts
            skips["floor"] += r.floor_attempts
    assert {"PASSED", "FAILED", "EXPIRED"} <= set(seen_outcomes)
    assert all(count > 0 for count in skips.values()), skips


@pytest.mark.parametrize("preset", ["tiny", "small"])
@pytest.mark.parametrize("seed", [1, 2])
def test_synthetic_study_books_match_for_every_policy_direction_and_period(preset, seed):
    study = build_synthetic_study(preset, seed)
    sim = FastAccountSimulator(study.rulebook, study.risk_policy, study.fee_profile, one_trade_per_session=study.one_trade_per_session)
    compared = 0
    for direction_books in study.books.values():
        for book in direction_books.values():
            for dates in study.starts.values():
                got = sim.simulate_many(book, dates)
                assert got is not None
                for start, result in zip(dates, got):
                    want = simulate_prop_evaluation(book, start, study.rulebook, study.risk_policy, study.fee_profile,
                                                    record_curves=False, one_trade_per_session=study.one_trade_per_session,
                                                    _sizing_cache={})
                    assert differences(want, result) == []
                    compared += 1
    assert compared > 50


def test_one_trade_per_session_and_static_trailing_study_variants_match():
    for kwargs in ({"one_trade_per_session": True}, {"trailing_mode": "static"}, {"trailing_mode": "realized", "daily_loss_limit": None},
                   {"minimum_days": 0, "daily_loss_limit": 400.0}):
        study = build_synthetic_study("small", 5, **kwargs)
        sim = FastAccountSimulator(study.rulebook, study.risk_policy, study.fee_profile, one_trade_per_session=study.one_trade_per_session)
        book = study.books["selected"]["original"]
        for start, result in zip(study.starts["confirmation"], sim.simulate_many(book, study.starts["confirmation"])):
            want = simulate_prop_evaluation(book, start, study.rulebook, study.risk_policy, study.fee_profile, record_curves=False,
                                            one_trade_per_session=study.one_trade_per_session, _sizing_cache={})
            assert differences(want, result) == [], kwargs


def test_contract_floor_is_decided_at_the_exact_boundary():
    """``floor(budget / risk_per_contract)`` must never round a budget one ulp short of a whole contract up to it."""
    import math
    from src.research.prop_simulator import FixedDollarRiskPolicy, PropRuleBook, PropTrade
    from src.replay.fees import get_fee_profile

    order = pd.Timestamp("2020-01-07 15:00", tz="UTC")
    trade = PropTrade(setup_id="B1", session_date=date(2020, 1, 7), order_ts=order, exit_ts=order + pd.Timedelta(minutes=5),
                      exit_session=date(2020, 1, 7), instrument="NQ", side="buy", signal_entry_reference=15_000.0,
                      structural_stop_price=14_999.5, outcome_gross="WIN", gross_r=1.0, outcome_slipped="WIN",
                      fill_price=15_000.0, exit_price=15_003.0)          # two ticks of risk = $10.00 per NQ contract
    rulebook = PropRuleBook("b", "b", 50_000.0, 3_000.0, 2_000.0)
    fee = get_fee_profile("zero_fee")
    for budget, contracts in ((10.0, 1), (math.nextafter(10.0, 0.0), 0), (math.nextafter(10.0, 20.0), 1), (29.999999999999996, 2)):
        policy = FixedDollarRiskPolicy(budget)
        want = simulate_prop_evaluation([trade], date(2020, 1, 6), rulebook, policy, fee, record_curves=False, _sizing_cache={})
        got = FastAccountSimulator(rulebook, policy, fee).simulate_many([trade], [date(2020, 1, 6)])[0]
        assert differences(want, got) == []
        assert (got.contract_values or [0])[0] == contracts, budget


def test_session_pnl_rounding_decides_the_daily_loss_limit_at_a_binary_inexact_boundary():
    """-0.10 then -0.70 sums to -0.7999999999999999 unrounded; the account rounds to cents, so it locks at a -0.80 limit."""
    from src.research.prop_simulator import FixedDollarRiskPolicy, PropRuleBook, PropTrade
    from src.replay.fees import FeeProfile, FeeSchedule

    fee = FeeProfile(name="cents", default_schedule=FeeSchedule(exchange_fee_usd_per_contract_side=0.05),
                     instrument_schedules={"NQ": FeeSchedule(exchange_fee_usd_per_contract_side=0.05)})
    base = pd.Timestamp("2020-01-07 15:00", tz="UTC")

    def trade(n: int, risk_ticks: int) -> PropTrade:
        order = base + pd.Timedelta(minutes=10 * n)
        return PropTrade(setup_id=f"T{n}", session_date=date(2020, 1, 7), order_ts=order, exit_ts=order + pd.Timedelta(minutes=1),
                         exit_session=date(2020, 1, 7), instrument="NQ", side="buy", signal_entry_reference=15_000.0,
                         structural_stop_price=15_000.0 - risk_ticks * 0.25, outcome_gross="AMBIGUOUS", gross_r=0.0,
                         outcome_slipped="AMBIGUOUS", fill_price=15_000.0, exit_price=float("nan"))
    # $5 per tick, Fixed $35: 7 ticks -> 1 contract (fee 0.10 round turn), 1 tick -> 7 contracts (fee 0.70)
    trades = [trade(0, 7), trade(1, 1), trade(2, 7)]
    rulebook = PropRuleBook("c", "c", 50_000.0, 3_000.0, 2_000.0, daily_loss_limit_usd=0.8)
    policy = FixedDollarRiskPolicy(35.0)
    want = simulate_prop_evaluation(trades, date(2020, 1, 6), rulebook, policy, fee, record_curves=False, _sizing_cache={})
    assert want.dll_lockouts == 1 and want.skipped_dll_lockout == 1, "the boundary was not reached"
    got = FastAccountSimulator(rulebook, policy, fee).simulate_many(trades, [date(2020, 1, 6)])[0]
    assert differences(want, got) == []


def test_a_settlement_session_one_day_past_the_window_stays_open():
    """An exit that books on the session after the window's last day is open at the end, not settled -- exactly one day."""
    from src.research.prop_simulator import FixedDollarRiskPolicy, PropRuleBook, PropTrade
    from src.replay.fees import get_fee_profile

    start, last_day = date(2020, 1, 6), date(2020, 2, 4)

    def trade(n: int, exit_session: date) -> PropTrade:
        order = pd.Timestamp("2020-02-04 15:00", tz="UTC") + pd.Timedelta(minutes=60 * n)
        return PropTrade(setup_id=f"E{n}", session_date=last_day, order_ts=order, exit_ts=order + pd.Timedelta(minutes=5),
                         exit_session=exit_session, instrument="NQ", side="buy", signal_entry_reference=15_000.0,
                         structural_stop_price=14_990.0, outcome_gross="WIN", gross_r=1.0, outcome_slipped="WIN",
                         fill_price=15_000.0, exit_price=15_010.0)
    rulebook, policy, fee = PropRuleBook("e", "e", 50_000.0, 3_000.0, 2_000.0), FixedDollarRiskPolicy(300.0), get_fee_profile("zero_fee")
    for exit_session, open_at_end in ((last_day, 0), (date(2020, 2, 5), 2), (date(2020, 2, 6), 2)):
        trades = [trade(0, exit_session), trade(1, exit_session)]
        want = simulate_prop_evaluation(trades, start, rulebook, policy, fee, record_curves=False, _sizing_cache={})
        assert want.trades_open_at_end == open_at_end
        got = FastAccountSimulator(rulebook, policy, fee).simulate_many(trades, [start])[0]
        assert differences(want, got) == []


def test_compile_is_cached_by_trade_identity_and_reused_across_books():
    study = build_synthetic_study("tiny", 3)
    sim = FastAccountSimulator(study.rulebook, study.risk_policy, study.fee_profile)
    original = study.books["selected"]["original"]
    first = sim.compile_book(original)
    again = sim.compile_book(PropTradeBook.from_sorted(original.trades[::2]))        # a different book over the same trades
    assert again is not None and all(a is b for a, b in zip(again.trades, first.trades[::2]))


# ---------------------------------------------------------------------------
# Inputs the kernel refuses (the caller then uses the authoritative function)
# ---------------------------------------------------------------------------


def test_mixed_timezone_awareness_is_not_compiled():
    """Integer nanoseconds order aware instants only; an aware order time with a naive exit time must go to the original."""
    from dataclasses import replace
    world = random_world(11, awkward=False)
    trades = list(world["trades"]) or list(random_world(12, awkward=False)["trades"])
    naive = pd.Timestamp("2020-01-07 10:00:00")
    trades[0] = replace(trades[0], exit_ts=naive)
    sim = FastAccountSimulator(world["rulebook"], world["policy"], world["fee"])
    assert sim.compile_book(trades) is None
    assert sim.simulate_many(trades, [date(2020, 1, 6)]) is None


def test_non_timestamp_instants_are_not_compiled():
    from dataclasses import replace
    from datetime import datetime
    world = random_world(21, awkward=False)
    trades = list(world["trades"]) or random_world(22, awkward=False)["trades"]
    trades[0] = replace(trades[0], order_ts=datetime(2020, 1, 7, 15, 0))
    sim = FastAccountSimulator(world["rulebook"], world["policy"], world["fee"])
    assert sim.compile_book(trades) is None


def test_same_value_helper_is_strict_about_numbers():
    nan = float("nan")
    assert same_value(nan, nan) and same_value(pd.NaT, pd.NaT) and not same_value(pd.NaT, None)
    assert not same_value(1, 1.0) and same_value(1.5, 1.5) and not same_value([1, 2], [1, 3])
