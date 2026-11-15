"""Account rules under each scenario: the SAME shared simulator, recomputed from the scenario's own trade book.

Each test builds the scenario's market book from scripted bars (replay -> opt-in resolver -> PropTrade), then runs the shared
``simulate_prop_evaluation`` with per-trade records, and compares the records with hand-derived expectations.  Economics
(moderate penalty, $2.25 per contract per side, ES $50 per point, $12.50 per tick)::

    stop-out at the 4990 stop (fill 5000.5, exit 4989.5)  -550.00 per contract   +31.5-point win (5032)  +1,575.00
    AMBIGUOUS booked flat                                  0.00                    fees 4.50 per contract round turn
"""

from __future__ import annotations

from datetime import date

import pytest

from src.replay.exit_management import ExitManagement
from src.replay.fees import get_fee_profile
from src.replay.managed_trades import ManagedReplaySource
from src.research.prop_simulator import (
    FixedDollarRiskPolicy,
    PropRuleBook,
    RemainingBufferRiskPolicy,
    load_replayed_prop_trades,
    simulate_prop_evaluation,
)
from src.sensitivity.scenarios import S0, S1, S2
from src.sensitivity.source import ScenarioReplaySource
from tests.sensitivity.world import AMBIGUOUS_BAR, Script, build_market, quiet, win

MANAGED_3R = ExitManagement(strategy="be_then_trail", be_arm_r=2.5, trail_arm_r=2.5, trail_mode="prev_bar")
FEES = get_fee_profile("prop_firm_standard")
FIXED_500 = FixedDollarRiskPolicy(500.0)                 # always one contract at 40 ticks: isolates the account rules
BUFFER_3 = RemainingBufferRiskPolicy(3.0, 300.0)
START = date(2016, 1, 6)


def rulebook(*, dll=None, days=3, max_loss=2000.0, target=3000.0):
    return PropRuleBook(rulebook_id="t", display_name="t", starting_balance_usd=50000.0, profit_target_usd=target,
                        max_loss_usd=max_loss, trailing_mode="static", trailing_lock_threshold_usd=None,
                        daily_loss_limit_usd=dll, minimum_trading_days=days)


def book_for(con, scripts, scenario, *, direction="original", target=3.0, management=MANAGED_3R):
    ids = [s.setup_id for s in scripts]
    source = ScenarioReplaySource(ManagedReplaySource(con, ids, resolution="1m"), scenario)
    return load_replayed_prop_trades(
        con, setup_ids=ids, target_r=target, exit_management=management, penalty_profile="moderate",
        direction_mode=direction, source=source), source


def account(book, rb, risk, *, start=START, one_trade=False):
    return simulate_prop_evaluation(book, start, rb, risk, FEES, record_trades=True, record_curves=False,
                                    one_trade_per_session=one_trade)


def statuses(result):
    return [r.status for r in result.records]


def run_all(scripts, rb, risk, **kw):
    con = build_market(scripts)
    try:
        return {s.id: account(book_for(con, scripts, s)[0], rb, risk, **kw) for s in (S0, S1, S2)}
    finally:
        con.close()


# --- daily loss limit, several opportunities in one session ---------------------------------------------------------------

def test_dll_lockout_follows_the_scenarios_booking_and_denies_the_same_session_opportunity():
    scripts = [Script("A1", "2016-01-06", [AMBIGUOUS_BAR], minute=1), Script("A2", "2016-01-06", [win()], minute=10)]
    out = run_all(scripts, rulebook(dll=500.0), FIXED_500)
    assert statuses(out["S0"]) == ["SETTLED", "SETTLED"] and out["S0"].dll_lockouts == 0
    assert statuses(out["S2"]) == ["SETTLED", "SETTLED"] and out["S2"].dll_lockouts == 0
    # S1: -550 - 4.50 reaches the $500 daily limit; the second opportunity of the SAME session is denied, not sized
    assert statuses(out["S1"]) == ["SETTLED", "SKIPPED_DLL_LOCKOUT"]
    assert out["S1"].dll_lockouts == 1 and out["S1"].skipped_dll_lockout == 1 and out["S1"].trades_taken == 1
    assert out["S0"].terminal_pnl == pytest.approx(-4.50 + 1570.50)
    assert out["S2"].terminal_pnl == pytest.approx(2 * 1570.50)
    assert out["S1"].terminal_pnl == pytest.approx(-554.50)


# --- MLL failure, minimum days, pass / fail cut-offs, expiry ----------------------------------------------------------------

FIVE_AMBIGUOUS = [Script(f"M{i}", d, [AMBIGUOUS_BAR]) for i, d in enumerate(
    ["2016-01-06", "2016-01-07", "2016-01-08", "2016-01-11", "2016-01-12"])]


def test_mll_failure_in_s1_pass_in_s2_and_expiry_in_s0_with_later_trades_cut_off():
    out = run_all(FIVE_AMBIGUOUS, rulebook(), FIXED_500)
    s0, s1, s2 = out["S0"], out["S1"], out["S2"]
    # S0: five flat bookings (-4.50 each) never move the account: it expires holding every opportunity
    assert (s0.outcome, s0.trades_taken, s0.terminal_pnl) == ("EXPIRED", 5, pytest.approx(-22.50))
    # S1: 4 x -554.50 = -2,218.00 breaches the $2,000 buffer on the FOURTH settlement; the fifth is never taken
    assert (s1.outcome, s1.failure_reason, s1.trades_taken, s1.trades_settled) == ("FAILED", "MLL", 4, 4)
    assert s1.terminal_pnl == pytest.approx(-2218.00)
    # S2: +1,570.50 per win. After two wins the balance (53,141) is above the target but only TWO days are settled;
    # the account passes on the third, and the fourth and fifth opportunities are never taken.
    assert (s2.outcome, s2.trades_taken, s2.outcome_day, s2.outcome_trades) == ("PASSED", 3, 3, 3)
    assert s2.terminal_pnl == pytest.approx(3 * 1570.50)


def test_minimum_days_gate_the_pass_even_when_the_balance_target_is_reached():
    out = run_all(FIVE_AMBIGUOUS, rulebook(days=0), FIXED_500)
    assert (out["S2"].outcome, out["S2"].outcome_day, out["S2"].trades_taken) == ("PASSED", 2, 2)   # no day gate: day 2
    gated = run_all(FIVE_AMBIGUOUS, rulebook(days=3), FIXED_500)
    assert (gated["S2"].outcome, gated["S2"].outcome_day) == ("PASSED", 3)


def test_a_one_trade_per_session_policy_is_applied_per_scenario():
    scripts = [Script("A1", "2016-01-06", [AMBIGUOUS_BAR], minute=1), Script("A2", "2016-01-06", [win()], minute=10)]
    out = run_all(scripts, rulebook(), FIXED_500, one_trade=True)
    for result in out.values():
        assert statuses(result) == ["SETTLED", "SKIPPED_TRADING_POLICY"]


# --- zero contracts, overlapping settlement -------------------------------------------------------------------------------------

def test_zero_contract_skips_book_nothing_and_cannot_move_the_account():
    scripts = [Script("Z1", "2016-01-06", [AMBIGUOUS_BAR]), Script("Z2", "2016-01-07", [win()])]
    out = run_all(scripts, rulebook(), BUFFER_3)
    assert statuses(out["S1"]) == ["SETTLED", "SKIPPED_ZERO_CONTRACTS"]       # 481.83 budget < 500 per contract
    assert out["S1"].skipped_zero_contracts == 1 and out["S1"].terminal_pnl == pytest.approx(-554.50)
    assert statuses(out["S0"]) == ["SETTLED", "SETTLED"]


def rising_bars(n: int, *, low0: float = 5009.0) -> list[tuple[float, float, float, float]]:
    """Bars whose lows rise 0.25 a bar under a flat 5014.5 high: a previous-bar trail is never touched, no target is reached."""
    return [(low0 + 0.25 * k + 1.0, 5014.5, low0 + 0.25 * k, low0 + 0.25 * k + 1.0) for k in range(n)]


def test_overlapping_settlement_uses_the_scenario_exit_time_not_the_arming_bar():
    # O1 (ES, 20-tick risk = $250 a contract): bar 0 reaches the break-even arm and dips to the entry; then 19 quiet bars
    # and a bar through the +3R target.  O2 (NQ, 40-tick risk = $200 a contract) is ordered at minute 10, mid-trade.
    o1 = Script("O1", "2016-01-06", [(5000.0, 5014.5, 4999.0, 5010.0)] + rising_bars(19) + [(5014.0, 5018.0, 5014.0, 5017.5)],
                risk_ticks=20, minute=1)
    o2 = Script("O2", "2016-01-06", [win(15000.0, up=40.0)], instrument="NQ", risk_ticks=40, minute=10)
    con = build_market([o1, o2])
    try:
        results, books = {}, {}
        for scenario in (S0, S1, S2):
            books[scenario.id], _ = book_for(con, [o1, o2], scenario)
            results[scenario.id] = account(books[scenario.id], rulebook(), BUFFER_3)
    finally:
        con.close()
    exits = {sid: {t.setup_id: t for t in b.trades} for sid, b in books.items()}
    # S0 / S1 settle O1 on its arming bar (minute 1), before O2 is ordered (minute 10); S2 lets O1 run to minute 21
    assert exits["S0"]["O1"].outcome_slipped == "AMBIGUOUS" and exits["S1"]["O1"].outcome_slipped == "BREAK_EVEN"
    assert exits["S2"]["O1"].outcome_slipped == "WIN" and exits["S2"]["O1"].exit_price == 5017.0
    assert exits["S0"]["O1"].exit_ts < exits["S2"]["O2"].order_ts < exits["S2"]["O1"].exit_ts
    assert exits["S1"]["O1"].exit_ts < exits["S1"]["O2"].order_ts
    contracts = {sid: [r.contracts for r in res.records] for sid, res in results.items()}
    # O1: budget 666.67 at $250 -> 2 contracts everywhere.  O2 ($200 a contract) is sized from the state AT ITS ORDER TIME:
    # S0 (flat, -9.00) and S1 (break-even, -59.00) have settled O1 and still size 3; S2's win has NOT settled yet, so it also
    # sizes 3, not the 6 a settled +1,641 would give.
    assert contracts == {"S0": [2, 3], "S1": [2, 3], "S2": [2, 3]}
    assert [r.status for r in results["S2"].records] == ["SETTLED", "SETTLED"]
    # S2 hand P&L: O1 16.5 points x $50 x 2 - $9.00 = 1,641.00; O2 31.5 points x $20 x 3 - $13.50 = 1,876.50
    assert results["S2"].terminal_pnl == pytest.approx(1641.00 + 1876.50)
    assert results["S0"].terminal_pnl == pytest.approx(-9.00 + 1876.50)
    assert results["S1"].terminal_pnl == pytest.approx(-59.00 + 1876.50)
    # the same session settles O2 (minute 10) before O1 (minute 21) in S2, so O1 is the LAST settlement of the account
    assert results["S2"].records[0].balance_after == pytest.approx(50000.0 + 1876.50 + 1641.00)


# --- NO_EXIT: executable boundary information ------------------------------------------------------------------------------------

def test_no_exit_audit_distinguishes_a_valid_boundary_mark_from_insufficient_information():
    full = Script("N1", "2016-01-06", quiet(449))                              # bars through 15:59 CT: the boundary is observed
    short = Script("N2", "2016-01-07", quiet(10))                              # the feed ends 7 hours before the boundary
    holey = Script("N3", "2016-01-08", quiet(100) + [None] * 7 + quiet(342))   # a 7-minute hole on the way
    con = build_market([full, short, holey])
    try:
        for scenario in (S0, S1, S2):                                         # NO_EXIT is untouched by every scenario
            book, source = book_for(con, [full, short, holey], scenario)
            audit = source.records[("original", 3.0, MANAGED_3R)]["slipped"]["no_exit"]
            assert audit["no_exit_trades"] == 3 and audit["with_executable_mark"] == 3
            assert audit["last_bar_staleness_minutes"]["buckets"]["<= 0 min"] == 2          # N1 and N3 observe the boundary
            assert audit["last_bar_staleness_minutes"]["buckets"]["> 60 min"] == 1          # N2 does not
            assert audit["with_unobserved_minutes"] == 1 and audit["max_unobserved_minutes_in_one_run"] == 7
            assert audit["unobserved_minutes_total"] == 7
            # unbooked mark: the scripts enter at the first bar's open (5002, filled 5002.5 after slippage), risk 10.5 points,
            # and the last observed close is 5004
            assert audit["unbooked_mark_r_before_costs"]["median"] == pytest.approx((5004.0 - 5002.5) / 10.5)
            assert audit["booked_by_the_account"].startswith("flat minus an entry-only fee")
            assert {t.outcome_slipped for t in book.trades} == {"NO_EXIT"}
            assert all(t.exit_ts is None for t in book.trades)          # settled at the order time by the existing fallback
    finally:
        con.close()
