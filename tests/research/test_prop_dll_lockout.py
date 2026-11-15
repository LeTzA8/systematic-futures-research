"""Daily loss limit (DLL) is a session LOCKOUT, not an account failure.

Hand-built NQ trades with ``zero_fee`` and a fixed $600 risk budget: tick 0.25 = $5, so a 10-point stop is
40 ticks = $200 per contract -> 3 contracts, a LOSS costs $600 and a +2R WIN earns $1,200.

Account used unless stated: $50,000, +$3,000 target ($53,000), static $4,000 MLL ($46,000), DLL $500.
"""

from __future__ import annotations

from datetime import date
import random

import numpy as np
import pandas as pd
import pytest

import src.research.prop_simulator as prop
from src.replay.fees import get_fee_profile
from src.research.prop_simulator import (
    FixedDollarRiskPolicy,
    PropAccountState,
    PropRuleBook,
    PropTrade,
    PropTradeBook,
    aggregate_prop_results,
    cme_session_date,
    simulate_prop_evaluation,
    simulate_prop_start_paths,
)

ZERO = get_fee_profile("zero_fee")
RISK = FixedDollarRiskPolicy(600)
DLL_500 = PropRuleBook("d", "DLL 500", 50_000, 3_000, 4_000, "static", None, 500)
NO_DLL = PropRuleBook("n", "No DLL", 50_000, 3_000, 4_000, "static")
START = date(2024, 3, 1)


def trade(day: int, outcome: str = "LOSS", *, hour: int = 14, minute: int = 0, hold: int = 60, stop_pts: float = 10.0,
          month: int = 3) -> PropTrade:
    order = pd.Timestamp(2024, month, day, hour, minute, tz="UTC")
    exit_ts = order + pd.Timedelta(minutes=hold)
    ref = 20000.0
    return PropTrade(
        setup_id=f"T{month:02d}{day:02d}{hour:02d}{minute:02d}", session_date=date(2024, month, day),
        order_ts=order, exit_ts=exit_ts, exit_session=cme_session_date(exit_ts), instrument="NQ", side="buy",
        signal_entry_reference=ref, structural_stop_price=ref - stop_pts, outcome_gross=outcome,
        gross_r={"WIN": 2.0, "LOSS": -1.0}[outcome], outcome_slipped=outcome, fill_price=ref,
        exit_price=ref + 2 * stop_pts if outcome == "WIN" else ref - stop_pts,
    )


def run(trades, rulebook=DLL_500, **kw):
    return simulate_prop_evaluation(PropTradeBook(trades), START, rulebook, RISK, ZERO, record_trades=True, **kw)


def statuses(result):
    return [r.status for r in result.records]


# ---------------------------------------------------------------------------
# Account state: trigger, lockout, reset, check order
# ---------------------------------------------------------------------------


def test_dll_is_not_a_terminal_state_or_failure_reason():
    assert not hasattr(prop, "FAIL_DLL")
    assert prop.OUTCOME_ORDER == ("PASSED", "FAILED", "EXPIRED")
    state = PropAccountState(DLL_500)
    state.settle(date(2024, 3, 1), -700)
    assert state.status == "ACTIVE" and state.failure_reason is None and state.dll_locked is True


def test_reaching_the_limit_exactly_locks_but_one_dollar_short_does_not():
    short = PropAccountState(DLL_500)
    short.settle(date(2024, 3, 1), -499.99)
    assert short.dll_locked is False
    exact = PropAccountState(DLL_500)
    exact.settle(date(2024, 3, 1), -500)                                  # the threshold keeps its old meaning: <= -limit
    assert exact.dll_locked is True and exact.status == "ACTIVE"


def test_session_pnl_accumulates_toward_the_limit_and_a_win_does_not_unlock():
    state = PropAccountState(DLL_500)
    state.settle(date(2024, 3, 1), -300)
    state.settle(date(2024, 3, 1), -250)                                  # -550 across two trades
    assert state.dll_locked is True and state.dll_lockouts == 1
    state.settle(date(2024, 3, 1), 2_000)                                 # a later win in the same session
    assert state.dll_locked is True and state.dll_lockouts == 1           # still locked; counted once


def test_lockout_clears_and_session_pnl_resets_at_the_next_session_but_balance_carries_over():
    state = PropAccountState(DLL_500)
    state.settle(date(2024, 3, 1), -600)
    assert state.dll_locked and state.session_pnl == -600
    state.advance_to(date(2024, 3, 4))
    assert (state.dll_locked, state.session_pnl, state.status) == (False, 0.0, "ACTIVE")
    assert state.balance == 49_400 and state.threshold == 46_000            # the evaluation continues from the same account
    state.settle(date(2024, 3, 4), -600)                                  # a fresh session can lock again
    assert state.dll_locked and state.dll_lockouts == 2
    assert state.dll_lockout_sessions == [date(2024, 3, 1), date(2024, 3, 4)]


def test_dll_never_overrides_a_genuine_mll_failure_on_the_same_trade():
    tight = PropRuleBook("t", "tight", 50_000, 3_000, 500, "static", None, 500)       # MLL at 49,500
    state = PropAccountState(tight)
    state.settle(date(2024, 3, 1), -600)                                  # breaches BOTH the DLL and the MLL
    assert (state.status, state.failure_reason) == ("FAILED", "MLL")
    assert state.dll_locked is False and state.dll_lockouts == 0
    assert state.ended_trades_settled == 1


def test_dll_never_overrides_a_pass_on_the_same_trade():
    rb = PropRuleBook("p", "min days", 50_000, 3_000, 4_000, "static", None, 500, 2)
    state = PropAccountState(rb)
    state.settle(date(2024, 3, 1), 4_500)                                 # above target but only 1 trading day
    assert state.status == "ACTIVE"
    state.settle(date(2024, 3, 4), -600)                                  # 53,900 >= target, 2 days, session -600 <= -500
    assert state.status == "PASSED" and state.dll_locked is False


@pytest.mark.parametrize("mode,lock", [("eod", 50_000), ("realized", None), ("static", None)])
def test_the_lockout_never_changes_balance_trailing_threshold_or_mll_state(mode, lock):
    """The same settlements with and without a DLL leave the account (balance / trailing / MLL) identical."""
    with_dll = PropAccountState(PropRuleBook("a", "a", 50_000, 9_000, 2_000, mode, lock, 500))
    without = PropAccountState(PropRuleBook("b", "b", 50_000, 9_000, 2_000, mode, lock))
    for state in (with_dll, without):
        state.settle(date(2024, 3, 1), 1_200)
        state.settle(date(2024, 3, 1), -1_700)                            # session -500: the DLL account locks here
        state.advance_to(date(2024, 3, 4))
        state.settle(date(2024, 3, 4), 3_000)
        state.advance_to(date(2024, 3, 5))
    assert with_dll.dll_lockouts == 1 and without.dll_lockouts == 0
    for attr in ("balance", "threshold", "peak_balance", "status", "max_drawdown_usd", "max_runup_usd",
                 "min_remaining_buffer_usd", "trades_settled"):
        assert getattr(with_dll, attr) == getattr(without, attr), attr


def test_dll_disabled_never_locks():
    state = PropAccountState(NO_DLL)
    state.settle(date(2024, 3, 1), -3_000)
    assert state.dll_locked is False and state.status == "ACTIVE"


# ---------------------------------------------------------------------------
# Case A. DLL not reached: behaviour identical to a rulebook without a DLL
# ---------------------------------------------------------------------------


def test_case_a_dll_not_reached_is_identical_to_no_dll():
    rb = PropRuleBook("a", "DLL 1000", 50_000, 3_000, 4_000, "static", None, 1_000)    # a single -600 loss never reaches it
    trades = [trade(1, "LOSS"), trade(2, "WIN"), trade(3, "LOSS"), trade(4, "WIN")]
    with_dll, without = run(trades, rb), run(trades, NO_DLL)
    assert with_dll.dll_lockouts == 0 and with_dll.skipped_dll_lockout == 0
    assert with_dll.detail_dict(50_000) == {**without.detail_dict(50_000)}


# ---------------------------------------------------------------------------
# Case B. DLL reached: ACTIVE, locked, no more trades that session
# ---------------------------------------------------------------------------


def test_case_b_dll_reached_stays_active_and_takes_no_more_trades_that_session():
    res = run([trade(1, hour=14), trade(1, hour=16), trade(1, "WIN", hour=18)])      # all three in session 2024-03-01
    assert statuses(res) == ["SETTLED", "SKIPPED_DLL_LOCKOUT", "SKIPPED_DLL_LOCKOUT"]
    first, skipped = res.records[0], res.records[1]
    assert first.dll_locked is True and first.state_after == "ACTIVE"
    assert skipped.contracts == 0 and skipped.net_pnl_usd is None and skipped.risk_budget_usd == 0 and skipped.dll_locked
    assert res.outcome == "EXPIRED" and res.failure_reason is None
    assert (res.dll_lockouts, res.skipped_dll_lockout, res.dll_lockouts_with_skips) == (1, 2, 1)
    assert res.trades_taken == 1 and res.terminal_balance == 49_400
    assert res.risk_values == [pytest.approx(600)]                          # skipped opportunities never reached sizing
    assert res.detail_dict(50_000)["dll_lockout_dates"] == ["2024-03-01"]


def test_a_locked_session_with_no_later_opportunity_costs_nothing():
    res = run([trade(1)])
    assert res.dll_lockouts == 1 and res.skipped_dll_lockout == 0 and res.dll_lockouts_with_skips == 0


def test_overlapping_open_trades_still_settle_after_the_lock_and_the_lock_counts_once():
    # Both are ordered before either closes, so neither can be refused; both settle in the same session.
    res = run([trade(1, hour=14, minute=0, hold=180), trade(1, hour=14, minute=30, hold=180)])
    assert statuses(res) == ["SETTLED", "SETTLED"]
    assert res.dll_lockouts == 1 and res.skipped_dll_lockout == 0 and res.terminal_balance == 48_800


# ---------------------------------------------------------------------------
# Case C. Next session: lock cleared, trading resumes
# ---------------------------------------------------------------------------


def test_case_c_next_session_clears_the_lock_and_trading_resumes():
    res = run([trade(1), trade(1, hour=16), trade(2, "WIN")])
    assert statuses(res) == ["SETTLED", "SKIPPED_DLL_LOCKOUT", "SETTLED"]
    resumed = res.records[2]
    assert resumed.contracts == 3 and resumed.dll_locked is False and resumed.balance_before == 49_400
    assert resumed.balance_after == 50_600                                  # continues from the existing balance
    assert res.dll_lockouts == 1 and res.terminal_balance == 50_600


def test_a_lock_expires_at_the_boundary_even_over_a_weekend_gap():
    res = run([trade(1), trade(1, hour=16), trade(4, "WIN")])                # 2024-03-04 is the next trading session
    assert statuses(res) == ["SETTLED", "SKIPPED_DLL_LOCKOUT", "SETTLED"]


# ---------------------------------------------------------------------------
# Case D. DLL + MLL on the same trade
# ---------------------------------------------------------------------------


def test_case_d_dll_and_mll_breached_on_one_trade_fails_on_mll():
    tight = PropRuleBook("t", "tight", 50_000, 3_000, 500, "static", None, 500)
    res = run([trade(1), trade(1, hour=16), trade(2, "WIN")], tight)
    assert res.outcome == "FAILED" and res.failure_reason == "MLL"
    assert res.dll_lockouts == 0 and res.skipped_dll_lockout == 0           # never ACTIVE + locked
    assert statuses(res) == ["SETTLED"] and res.outcome_trades == 1


# ---------------------------------------------------------------------------
# Case E. DLL reached, then a later session reaches the target
# ---------------------------------------------------------------------------


def test_case_e_a_locked_session_does_not_prevent_a_later_pass():
    res = run([trade(1), trade(1, hour=16), trade(2, "WIN"), trade(3, "WIN"), trade(4, "WIN")])
    assert res.outcome == "PASSED" and res.failure_reason is None
    assert res.terminal_balance == 53_000 and res.outcome_day == 4 and res.outcome_trades == 4
    assert res.dll_lockouts == 1 and res.skipped_dll_lockout == 1


# ---------------------------------------------------------------------------
# Case F. Zero-contract opportunities neither trigger nor consume DLL capacity
# ---------------------------------------------------------------------------


def test_case_f_zero_contract_skip_before_the_lock_realises_nothing_and_does_not_lock():
    huge_stop = dict(stop_pts=60.0)                                         # $1,200 per contract > the $600 budget
    res = run([trade(1, hour=12, **huge_stop), trade(1, hour=13, **huge_stop), trade(1, hour=14)])
    assert statuses(res) == ["SKIPPED_ZERO_CONTRACTS", "SKIPPED_ZERO_CONTRACTS", "SETTLED"]
    assert res.skipped_zero_contracts == 2 and res.dll_lockouts == 1       # only the real -600 trade locked
    assert res.records[0].net_pnl_usd is None and res.records[1].net_pnl_usd is None


def test_case_f_zero_contract_opportunities_alone_never_lock_however_many_there_are():
    res = run([trade(1, hour=h, stop_pts=60.0) for h in range(9, 17)])
    assert res.skipped_zero_contracts == 8 and res.dll_lockouts == 0 and res.skipped_dll_lockout == 0
    assert res.terminal_balance == 50_000 and res.trades_taken == 0


def test_case_f_once_locked_the_opportunity_never_reaches_sizing_so_it_is_a_dll_skip_not_a_zero_contract_skip():
    res = run([trade(1), trade(1, hour=16, stop_pts=60.0)])
    assert statuses(res) == ["SETTLED", "SKIPPED_DLL_LOCKOUT"] and res.skipped_zero_contracts == 0


def test_case_f_a_zero_contract_skip_does_not_use_the_one_trade_slot_or_change_the_lock_state():
    res = run([trade(1, hour=12, stop_pts=60.0), trade(1, hour=14)], one_trade_per_session=True)
    assert statuses(res) == ["SKIPPED_ZERO_CONTRACTS", "SETTLED"] and res.dll_lockouts == 1
    assert res.records[0].dll_locked is False


# ---------------------------------------------------------------------------
# Case G. One-trade-per-session and the DLL are separate rules with separate skip reasons
# ---------------------------------------------------------------------------


def test_case_g_dll_skip_reason_without_the_trading_policy():
    res = run([trade(1), trade(1, hour=16)])
    assert statuses(res) == ["SETTLED", "SKIPPED_DLL_LOCKOUT"]
    assert (res.skipped_trading_policy, res.skipped_dll_lockout) == (0, 1)


def test_case_g_with_both_rules_the_trading_policy_is_reported_and_the_dll_skip_count_stays_exact():
    res = run([trade(1), trade(1, hour=16)], one_trade_per_session=True)
    assert statuses(res) == ["SETTLED", "SKIPPED_TRADING_POLICY"]
    assert (res.skipped_trading_policy, res.skipped_dll_lockout) == (1, 0)   # the lockout denied nothing extra
    assert res.dll_lockouts == 1


def test_case_g_a_dll_skip_with_the_trading_policy_on_when_the_slot_is_not_the_reason():
    # The losing trade is ordered in session Mar 1 (17:00 ET) but closes after the 18:00 ET roll, so it settles
    # in session Mar 2.  The Mar 2 opportunity then meets a lockout while Mar 2's one-trade slot is still free.
    def raw(setup_id, order, exit_, session, exit_session):
        return PropTrade(
            setup_id=setup_id, session_date=session, order_ts=pd.Timestamp(order, tz="UTC"),
            exit_ts=pd.Timestamp(exit_, tz="UTC"), exit_session=exit_session, instrument="NQ", side="buy",
            signal_entry_reference=20000.0, structural_stop_price=19990.0, outcome_gross="LOSS", gross_r=-1.0,
            outcome_slipped="LOSS", fill_price=20000.0, exit_price=19990.0,
        )

    late = raw("LATE", "2024-03-01 21:00", "2024-03-01 23:30", date(2024, 3, 1), date(2024, 3, 2))    # 16:00 ET -> 18:30 ET
    follow = raw("FOLLOW", "2024-03-01 23:45", "2024-03-02 00:30", date(2024, 3, 2), date(2024, 3, 2))  # 18:45 ET: session Mar 2
    assert cme_session_date(late.exit_ts) == date(2024, 3, 2) and cme_session_date(follow.order_ts) == date(2024, 3, 2)
    res = run([late, follow], one_trade_per_session=True)
    assert statuses(res) == ["SETTLED", "SKIPPED_DLL_LOCKOUT"]
    assert (res.skipped_trading_policy, res.skipped_dll_lockout) == (0, 1)


# ---------------------------------------------------------------------------
# Aggregation and diagnostics
# ---------------------------------------------------------------------------


@pytest.fixture
def mixed_paths():
    book = PropTradeBook([
        trade(1), trade(1, hour=16), trade(1, hour=18),                    # window A: lock, then two lost opportunities
        trade(2, "WIN"),
        trade(10, month=4), trade(11, "WIN", month=4),                     # window B: lock with nothing to skip
        trade(2, "WIN", month=5),                                          # window C: never reaches the limit
    ])
    starts = [date(2024, 3, 1), date(2024, 4, 10), date(2024, 5, 1), date(2024, 7, 1)]
    results = simulate_prop_start_paths(book, starts, DLL_500, RISK, ZERO)
    return results, aggregate_prop_results(results, DLL_500, RISK)


def test_dll_diagnostics_count_paths_events_and_skipped_opportunities(mixed_paths):
    results, agg = mixed_paths
    assert [r.dll_lockouts for r in results] == [1, 1, 0, 0]
    assert [r.skipped_dll_lockout for r in results] == [2, 0, 0, 0]
    dll = agg["dll"]
    assert dll["enabled"] is True and dll["limit_usd"] == 500
    assert dll["paths_with_lockout"] == 2 and dll["pct_paths_with_lockout"] == 50.0
    assert dll["total_lockouts"] == 2 and dll["mean_lockouts_per_path"] == 0.5 and dll["median_lockouts_per_path"] == 0.5
    assert dll["max_lockouts_per_path"] == 1 and dll["opportunities_skipped"] == 2
    assert dll["sessions_losing_opportunities"] == 1 and dll["mean_sessions_losing_opportunities_per_path"] == 0.25
    assert agg["trade_layers"]["skipped_dll_lockout"] == 2
    assert "does not fail the evaluation" in dll["note"]


def test_dll_diagnostics_are_zero_when_the_rule_is_off(mixed_paths):
    results, _ = mixed_paths
    off = aggregate_prop_results(simulate_prop_start_paths(
        PropTradeBook([trade(1), trade(1, hour=16)]), [START], NO_DLL, RISK, ZERO), NO_DLL, RISK)["dll"]
    assert off["enabled"] is False and off["limit_usd"] is None
    assert (off["paths_with_lockout"], off["total_lockouts"], off["opportunities_skipped"]) == (0, 0, 0)


def test_outcome_totals_and_path_count_are_unchanged_by_the_lockout(mixed_paths):
    results, agg = mixed_paths
    assert agg["evaluations"] == len(results) == 4
    assert sum(agg["counts"].values()) == 4 and sum(r["count"] for r in agg["outcome_distribution"]) == 4
    assert agg["failure_reasons"] == {} or set(agg["failure_reasons"]) == {"MLL"}


def test_terminal_balance_distribution_covers_every_path_including_zero_trade_ones(mixed_paths):
    results, agg = mixed_paths
    dist = agg["terminal_balance_distribution"]
    assert dist["stats"]["n"] == dist["histogram"]["n"] == len(results) == 4
    assert sum(b["count"] for b in dist["histogram"]["bins"]) == 4
    for b in dist["histogram"]["bins"]:
        assert sum(b["groups"].values()) == b["count"]                       # outcome grouping preserves every bin total
    assert min(r.terminal_balance for r in results) == dist["stats"]["min"]
    assert dist["stats"]["max"] == max(r.terminal_balance for r in results)
    assert any(r.trades_taken == 0 for r in results)                          # the zero-trade window is in the population


def test_row_and_detail_payloads_expose_the_lockout_to_the_path_inspector(mixed_paths):
    results, _ = mixed_paths
    row = results[0].row_dict()
    assert row["dll_lockouts"] == 1 and row["skipped_dll_lockout"] == 2
    detail = simulate_prop_evaluation(PropTradeBook([trade(1), trade(1, hour=16)]), START, DLL_500, RISK, ZERO,
                                      record_trades=True).detail_dict(50_000)
    assert detail["dll_lockouts"] == 1 and detail["dll_lockout_dates"] == ["2024-03-01"]
    assert [t["status"] for t in detail["trades"]] == ["SETTLED", "SKIPPED_DLL_LOCKOUT"]
    assert [t["dll_locked"] for t in detail["trades"]] == [True, True]


# ---------------------------------------------------------------------------
# Parity with the previous rule: the lockout is the ONLY thing that changed
# ---------------------------------------------------------------------------


class LegacyTerminalDllState(PropAccountState):
    """The pre-lockout rule, kept only to prove parity: reaching the DLL FAILED the account (checked before PASS)."""

    def settle(self, session, pnl_usd, ts=None):
        if not self.active:
            return
        self.advance_to(session)
        self.balance = round(self.balance + float(pnl_usd), 2)
        self.session_pnl = round(self.session_pnl + float(pnl_usd), 2)
        self.trades_settled += 1
        self.trading_days.add(session)
        self._balance_high = max(self._balance_high, self.balance)
        self._balance_low = min(self._balance_low, self.balance)
        self.max_drawdown_usd = max(self.max_drawdown_usd, self._balance_high - self.balance)
        self.max_runup_usd = max(self.max_runup_usd, self.balance - self._balance_low)
        if self.rulebook.trailing_mode == prop.TRAILING_REALIZED:
            self.peak_balance = max(self.peak_balance, self.balance)
            self._trail()
        self.min_remaining_buffer_usd = min(self.min_remaining_buffer_usd, self.remaining_buffer_usd)
        if self.balance <= self.threshold:
            self._end("FAILED", session, ts, "MLL")
        elif self.rulebook.daily_loss_limit_usd is not None and self.session_pnl <= -self.rulebook.daily_loss_limit_usd:
            self._end("FAILED", session, ts, "DLL")
        elif self.balance >= self.rulebook.target_balance_usd and len(self.trading_days) >= self.rulebook.minimum_trading_days:
            self._end("PASSED", session, ts, None)


def random_book(seed: int, days: int = 70, per_day: int = 4) -> PropTradeBook:
    rng = random.Random(seed)
    trades = []
    for offset in range(days):
        day = date(2024, 3, 1) + pd.Timedelta(days=offset).to_pytimedelta()
        if day.weekday() >= 5:
            continue
        for k in range(rng.randint(0, per_day)):
            hour = 13 + 2 * k
            trades.append(trade(day.day, rng.choice(["WIN", "LOSS", "LOSS"]), hour=hour, month=day.month,
                                stop_pts=rng.choice([4.0, 6.0, 10.0]), hold=rng.choice([30, 90, 240])))
    return PropTradeBook(trades)


COMPARE = ("outcome", "terminal_balance", "terminal_pnl", "trades_taken", "trades_settled", "max_drawdown_usd",
           "min_remaining_buffer_usd", "outcome_day", "outcome_trades", "failure_reason")


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("rulebook", [
    PropRuleBook("s", "static", 50_000, 3_000, 2_500, "static", None, 700),
    PropRuleBook("e", "eod", 50_000, 3_000, 2_000, "eod", 50_000, 500),
    PropRuleBook("r", "realized", 50_000, 3_000, 2_000, "realized", None, 600, 2),
])
def test_paths_untouched_by_the_dll_are_identical_to_the_old_rule_and_affected_paths_differ_only_after_the_lock(
    seed, rulebook, monkeypatch,
):
    book = random_book(seed)
    starts = [date(2024, 3, 1) + pd.Timedelta(days=7 * i).to_pytimedelta() for i in range(8)]
    new = simulate_prop_start_paths(book, starts, rulebook, RISK, ZERO)
    new_detail = [simulate_prop_evaluation(book, s, rulebook, RISK, ZERO, record_trades=True, path_id=i + 1)
                  for i, s in enumerate(starts)]
    monkeypatch.setattr(prop, "PropAccountState", LegacyTerminalDllState)
    legacy = simulate_prop_start_paths(book, starts, rulebook, RISK, ZERO)
    legacy_detail = [simulate_prop_evaluation(book, s, rulebook, RISK, ZERO, record_trades=True, path_id=i + 1)
                     for i, s in enumerate(starts)]
    untouched = affected = pass_wins = 0
    for n_row, l_row, n_det, l_det in zip(new, legacy, new_detail, legacy_detail):
        legacy_dll_fail = l_row.outcome == "FAILED" and l_row.failure_reason == "DLL"
        if n_row.dll_lockouts == 0 and not legacy_dll_fail:
            untouched += 1
            assert {k: getattr(n_row, k) for k in COMPARE} == {k: getattr(l_row, k) for k in COMPARE}
            assert n_det.curve(50_000) == l_det.curve(50_000)
        elif n_row.dll_lockouts == 0:
            # The only other way to differ: the trade that breached the DLL also reached the target.  The old rule
            # let the DLL win; the lockout never overrides a PASS.
            pass_wins += 1
            assert n_row.outcome == "PASSED" and n_row.terminal_balance == l_row.terminal_balance
        else:
            affected += 1
            # The old rule ended the evaluation as FAILED/DLL at the first lockout; every trade it settled is
            # settled identically on the new path (which then keeps going).
            assert legacy_dll_fail
            new_settled = {r.setup_id: r.balance_after for r in n_det.records if r.status == "SETTLED"}
            for rec in l_det.records:
                if rec.status == "SETTLED":
                    assert new_settled.get(rec.setup_id) == rec.balance_after
            assert n_det.dll_lockout_dates[0] == l_row.outcome_session
    assert untouched + affected + pass_wins == len(starts)


def test_the_parity_scenarios_actually_exercise_both_branches():
    rulebook = PropRuleBook("s", "static", 50_000, 3_000, 2_500, "static", None, 700)
    starts = [date(2024, 3, 1) + pd.Timedelta(days=7 * i).to_pytimedelta() for i in range(8)]
    hits = sum(r.dll_lockouts > 0 for seed in range(6) for r in simulate_prop_start_paths(random_book(seed), starts, rulebook, RISK, ZERO))
    assert 0 < hits < 6 * len(starts)


def test_dll_disabled_results_match_the_legacy_state_exactly(monkeypatch):
    book = random_book(3)
    starts = [date(2024, 3, 1) + pd.Timedelta(days=7 * i).to_pytimedelta() for i in range(8)]
    new = [r.row_dict() for r in simulate_prop_start_paths(book, starts, NO_DLL, RISK, ZERO)]
    monkeypatch.setattr(prop, "PropAccountState", LegacyTerminalDllState)
    legacy = [r.row_dict() for r in simulate_prop_start_paths(book, starts, NO_DLL, RISK, ZERO)]
    assert new == legacy
