"""Prop-evaluation simulator: rulebooks, risk policies, account state machine, sizing/execution reuse,
window semantics and aggregates.

All account scenarios use tiny hand-built trade lists and ``zero_fee`` so every number can be verified
by hand. NQ: tick 0.25, $5/tick = $20/point. A 10-point stop is 40 ticks = $200 per contract; a +2R WIN
earns 20 points = $400 per contract and a LOSS costs $200 per contract.
"""

from __future__ import annotations

from datetime import date, timedelta
import inspect
import math

import numpy as np
import pandas as pd
import pytest

import src.research.prop_simulator as prop
from src.replay.execution_analysis import slipped_trade_dollar, slipped_trade_dollars
from src.replay.fees import get_fee_profile
from src.research.prop_simulator import (
    FixedDollarRiskPolicy,
    PropAccountState,
    PropConfigError,
    PropRuleBook,
    PropTrade,
    PropTradeBook,
    RemainingBufferRiskPolicy,
    aggregate_prop_results,
    cme_session_date,
    risk_policy_from_mapping,
    simulate_prop_evaluation,
    simulate_prop_start_paths,
)

ZERO = get_fee_profile("zero_fee")
POLICY = RemainingBufferRiskPolicy(3, 300)
STATIC_50K = PropRuleBook("a", "Example A", 50_000, 3_000, 2_000, "static")


def trade(day: int, outcome: str, *, month: int = 3, n: int = 0, stop_pts: float = 10.0, inst: str = "NQ",
          hour: int = 14, hold_minutes: int = 60, exit_day_offset: int = 0) -> PropTrade:
    """One long NQ trade: entry 20000, stop ``stop_pts`` below, WIN = +2R, LOSS = stopped out."""
    order = pd.Timestamp(2024, month, day, hour, n, tz="UTC")
    exit_ts = order + pd.Timedelta(minutes=hold_minutes) + pd.Timedelta(days=exit_day_offset)
    ref = 20000.0
    exit_price = {"WIN": ref + 2 * stop_pts, "LOSS": ref - stop_pts}.get(outcome, float("nan"))
    return PropTrade(
        setup_id=f"T{month:02d}{day:02d}{n:02d}",
        session_date=date(2024, month, day),
        order_ts=order,
        exit_ts=None if outcome == "NO_EXIT" else exit_ts,
        exit_session=cme_session_date(exit_ts) if outcome != "NO_EXIT" else date(2024, month, day),
        instrument=inst, side="buy",
        signal_entry_reference=ref, structural_stop_price=ref - stop_pts,
        outcome_gross=outcome, gross_r={"WIN": 2.0, "LOSS": -1.0}.get(outcome, 0.0),
        outcome_slipped=outcome, fill_price=ref, exit_price=exit_price,
    )


def run(trades, start=date(2024, 3, 1), rulebook=STATIC_50K, policy=POLICY, fee=ZERO, **kw):
    return simulate_prop_evaluation(PropTradeBook(trades), start, rulebook, policy, fee, record_trades=True, **kw)


# ---------------------------------------------------------------------------
# Rulebooks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("key,balance,target,loss", [("custom_50k", 50_000, 3_000, 2_000),
                                                      ("custom_100k", 100_000, 6_000, 3_000),
                                                      ("custom_150k", 150_000, 9_000, 4_500)])
def test_bundled_presets_are_complete_valid_and_not_official(key, balance, target, loss):
    rb = prop.PROP_RULEBOOK_PRESETS[key]
    assert (rb.starting_balance_usd, rb.profit_target_usd, rb.max_loss_usd) == (balance, target, loss)
    assert rb.initial_threshold_usd == balance - loss and rb.target_balance_usd == balance + target
    assert rb.trailing_mode == "eod" and rb.trailing_lock_threshold_usd == balance
    assert rb.is_official is False and "not an official" in rb.notes


def test_custom_rulebook_from_mapping_and_round_trip():
    rb = PropRuleBook.from_mapping({"rulebook_id": "custom", "starting_balance_usd": "25000",
                                    "profit_target_usd": 1500, "max_loss_usd": 1000, "trailing_mode": "realized",
                                    "daily_loss_limit_usd": "600", "trailing_lock_usd": None})
    assert rb.trailing_mode == "realized" and rb.daily_loss_limit_usd == 600.0
    assert PropRuleBook.from_mapping(rb.to_dict()) == rb


@pytest.mark.parametrize("override", [{"profit_target_usd": 0}, {"profit_target_usd": -5}, {"max_loss_usd": 0},
                                      {"max_loss_usd": 50_000}, {"starting_balance_usd": 0},
                                      {"profit_target_usd": float("nan")}, {"daily_loss_limit_usd": -1},
                                      {"minimum_trading_days": -1}])
def test_invalid_rulebooks_are_rejected(override):
    base = dict(rulebook_id="x", display_name="x", starting_balance_usd=50_000, profit_target_usd=3_000, max_loss_usd=2_000)
    with pytest.raises(PropConfigError):
        PropRuleBook(**{**base, **override})


@pytest.mark.parametrize("mode", ["intraday", "intraday_trailing", "unrealized"])
def test_unsupported_trailing_modes_are_rejected_cleanly(mode):
    with pytest.raises(PropConfigError, match="Unsupported trailing mode"):
        PropRuleBook("x", "x", 50_000, 3_000, 2_000, mode)
    with pytest.raises(PropConfigError, match="Unknown trailing mode"):
        PropRuleBook("x", "x", 50_000, 3_000, 2_000, "mystery")


def test_lock_level_rules():
    with pytest.raises(PropConfigError, match="only applies"):
        PropRuleBook("x", "x", 50_000, 3_000, 2_000, "static", 50_000)
    with pytest.raises(PropConfigError, match="below the initial failure threshold"):
        PropRuleBook("x", "x", 50_000, 3_000, 2_000, "eod", 47_000)


def test_dll_off_by_default_and_enabled_when_configured():
    assert STATIC_50K.daily_loss_limit_usd is None
    assert PropRuleBook("x", "x", 50_000, 3_000, 2_000, "static", None, 500).daily_loss_limit_usd == 500


# ---------------------------------------------------------------------------
# Risk policies
# ---------------------------------------------------------------------------


def test_buffer_policy_examples_from_the_spec():
    assert POLICY.risk_budget_usd(remaining_buffer_usd=1800, balance_usd=0) == 600
    assert POLICY.risk_budget_usd(remaining_buffer_usd=450, balance_usd=0) == 300   # 450/3 = 150 -> floor wins
    assert POLICY.risk_budget_usd(remaining_buffer_usd=2000, balance_usd=0) == pytest.approx(666.6667, rel=1e-6)


def test_floor_is_not_clamped_to_the_remaining_buffer():
    # Only $200 left: the floor still asks for $300, deliberately more than the whole buffer.
    assert POLICY.risk_budget_usd(remaining_buffer_usd=200, balance_usd=0) == 300
    assert POLICY.is_floor_binding(200) is True


def test_exactly_at_the_floor_boundary_is_not_floor_controlled():
    assert POLICY.risk_budget_usd(remaining_buffer_usd=900, balance_usd=0) == 300
    assert POLICY.is_floor_binding(900) is False and POLICY.is_floor_binding(899.99) is True


def test_fixed_policy_ignores_account_state():
    fixed = FixedDollarRiskPolicy(300)
    assert fixed.risk_budget_usd(remaining_buffer_usd=50, balance_usd=1) == 300
    assert fixed.risk_budget_usd(remaining_buffer_usd=5000, balance_usd=1) == 300
    assert fixed.is_floor_binding(1) is False


@pytest.mark.parametrize("factory", [lambda: RemainingBufferRiskPolicy(0, 300), lambda: RemainingBufferRiskPolicy(-3, 300),
                                     lambda: RemainingBufferRiskPolicy(3, -1), lambda: FixedDollarRiskPolicy(0),
                                     lambda: RemainingBufferRiskPolicy(float("nan"), 300)])
def test_invalid_policies_are_rejected(factory):
    with pytest.raises(PropConfigError):
        factory()


def test_policy_output_is_deterministic_and_presets_resolve():
    assert [POLICY.risk_budget_usd(remaining_buffer_usd=b, balance_usd=0) for b in (1200, 450, 900)] == [400, 300, 300]
    label, current = prop.RISK_POLICY_PRESETS[prop.CURRENT_RISK_PRESET_ID]
    assert "Buffer / 3" in label and "$300 floor" in label
    assert (current.divisor, current.floor_usd) == (3.0, 300.0)
    assert risk_policy_from_mapping({"policy": "fixed", "risk_usd": 300}) == FixedDollarRiskPolicy(300)
    with pytest.raises(PropConfigError):
        risk_policy_from_mapping({"policy": "kelly"})


# ---------------------------------------------------------------------------
# Account state
# ---------------------------------------------------------------------------


def test_initial_state_and_balance_updates():
    s = PropAccountState(STATIC_50K)
    assert (s.balance, s.threshold, s.remaining_buffer_usd, s.status) == (50_000, 48_000, 2_000, "ACTIVE")
    s.settle(date(2024, 3, 1), 500)
    assert (s.balance, s.remaining_buffer_usd) == (50_500, 2_500)
    s.settle(date(2024, 3, 1), -800)
    assert (s.balance, s.remaining_buffer_usd, s.max_drawdown_usd, s.max_runup_usd) == (49_700, 1_700, 800, 500)


def test_static_threshold_never_moves():
    s = PropAccountState(STATIC_50K)
    s.settle(date(2024, 3, 1), 2_000)
    s.advance_to(date(2024, 3, 5))
    assert s.threshold == 48_000


def test_eod_trailing_updates_only_at_the_session_boundary_and_locks():
    rb = PropRuleBook("x", "x", 50_000, 5_000, 2_000, "eod", 50_000)
    s = PropAccountState(rb)
    s.settle(date(2024, 3, 1), 1_200)
    assert s.threshold == 48_000                      # not until the session ends
    s.advance_to(date(2024, 3, 2))
    assert s.threshold == 49_200                      # 51_200 - 2_000
    s.settle(date(2024, 3, 2), 2_000)
    s.advance_to(date(2024, 3, 3))
    assert s.threshold == 50_000                      # 53_200 - 2_000 = 51_200, capped by the lock level


def test_realized_trailing_updates_after_every_closed_trade():
    rb = PropRuleBook("x", "x", 50_000, 5_000, 2_000, "realized")
    s = PropAccountState(rb)
    s.settle(date(2024, 3, 1), 1_200)
    assert s.threshold == 49_200
    s.settle(date(2024, 3, 1), -500)
    assert s.threshold == 49_200                      # never moves down


def test_pass_fail_and_failure_reason_recorded_and_terminal():
    s = PropAccountState(STATIC_50K)
    s.settle(date(2024, 3, 1), -2_000)
    assert (s.status, s.failure_reason) == ("FAILED", "MLL") and s.ended_trades_settled == 1
    s.settle(date(2024, 3, 2), 9_999)                 # a later win cannot revive it
    assert s.status == "FAILED" and s.balance == 48_000
    p = PropAccountState(STATIC_50K)
    p.settle(date(2024, 3, 1), 3_000)
    assert (p.status, p.failure_reason) == ("PASSED", None)
    p.settle(date(2024, 3, 2), -9_999)                # a later loss cannot undo it
    assert p.status == "PASSED" and p.balance == 53_000


def test_daily_loss_limit_uses_session_pnl_and_resets_each_session():
    rb = PropRuleBook("x", "x", 50_000, 9_000, 4_000, "static", None, 500)
    s = PropAccountState(rb)
    s.settle(date(2024, 3, 1), -300)
    s.advance_to(date(2024, 3, 4))
    s.settle(date(2024, 3, 4), -300)                  # new session: not -600 combined
    assert s.status == "ACTIVE" and not s.dll_locked
    s.settle(date(2024, 3, 4), -250)                  # -550 in this session: locked, NOT failed
    assert (s.status, s.failure_reason, s.dll_locked) == ("ACTIVE", None, True)
    s.advance_to(date(2024, 3, 5))                    # the next session clears the lock and the session P&L
    assert (s.status, s.dll_locked, s.session_pnl) == ("ACTIVE", False, 0.0)
    off = PropAccountState(STATIC_50K)
    off.settle(date(2024, 3, 1), -1_900)
    assert off.status == "ACTIVE" and not off.dll_locked   # DLL off: only MLL applies


def test_minimum_trading_days_delays_the_pass():
    rb = PropRuleBook("x", "x", 50_000, 3_000, 2_000, "static", None, None, 2)
    s = PropAccountState(rb)
    s.settle(date(2024, 3, 1), 3_100)
    assert s.status == "ACTIVE"
    s.settle(date(2024, 3, 4), 10)
    assert s.status == "PASSED" and s.trading_days == {date(2024, 3, 1), date(2024, 3, 4)}


def test_expire_only_affects_active_accounts():
    s = PropAccountState(STATIC_50K)
    s.expire()
    assert s.status == "EXPIRED"
    f = PropAccountState(STATIC_50K)
    f.settle(date(2024, 3, 1), -5_000)
    f.expire()
    assert f.status == "FAILED"


# ---------------------------------------------------------------------------
# Hand-verified scenarios (spec example A: $50,000, +$3,000 target, $48,000 threshold, buffer / 3, $300 floor)
# ---------------------------------------------------------------------------


def test_scenario_a_immediate_loss_sequence_reaches_the_floor_and_fails():
    res = run([trade(d, "LOSS") for d in range(1, 9)])
    assert res.outcome == "FAILED" and res.failure_reason == "MLL"
    recs = [r for r in res.records if r.status == "SETTLED"]
    assert [r.contracts for r in recs] == [3, 2, 1, 1, 1, 1, 1]          # 7 trades, then the 8th is never taken
    assert [r.balance_after for r in recs] == [49_400, 49_000, 48_800, 48_600, 48_400, 48_200, 48_000]
    assert [round(r.buffer_before) for r in recs] == [2000, 1400, 1000, 800, 600, 400, 200]
    assert [round(r.risk_budget_usd, 2) for r in recs] == [666.67, 466.67, 333.33, 300, 300, 300, 300]
    assert [r.at_floor for r in recs] == [False, False, False, True, True, True, True]
    assert res.outcome_trades == 7 and res.outcome_day == 7 and res.terminal_pnl == -2_000
    assert res.trades_taken == 7 and len(res.records) == 7             # the 8th loss was never attempted
    assert res.max_drawdown_usd == 2_000 and res.min_remaining_buffer_usd == 0
    assert res.floor_attempts == 4 and res.buffer_at_first_floor == 800


def test_scenario_b_winning_sequence_passes_and_stops_taking_trades():
    res = run([trade(1, "WIN"), trade(2, "WIN"), trade(3, "LOSS"), trade(4, "LOSS")])
    recs = res.records
    assert [r.contracts for r in recs] == [3, 5]                       # 666.67/200 = 3; then 1066.67/200 = 5
    assert [r.balance_after for r in recs] == [51_200, 53_200]
    assert res.outcome == "PASSED" and res.outcome_trades == 2 and res.outcome_day == 2
    assert res.terminal_balance == 53_200 and len(recs) == 2           # the later hypothetical losses never happen


def test_scenario_c_mixed_sequence_feeds_back_into_sizing():
    res = run([trade(1, "LOSS"), trade(2, "WIN"), trade(3, "LOSS")])
    assert [r.contracts for r in res.records] == [3, 2, 3]
    assert [r.balance_after for r in res.records] == [49_400, 50_200, 49_600]
    assert res.outcome == "EXPIRED" and res.terminal_pnl == -400 and res.outcome_day is None


def test_scenario_d_floor_activation_changes_subsequent_risk():
    res = run([trade(d, "LOSS") for d in range(1, 5)])
    assert [r.at_floor for r in res.records] == [False, False, False, True]
    # 4th trade: buffer 800 -> 800/3 = 266.67 < 300, so the floor sets the budget (not the buffer rule).
    assert res.records[3].risk_budget_usd == 300 and res.records[3].buffer_before == 800


def test_scenario_e_pass_before_window_end_and_f_fail_before_window_end():
    passed = run([trade(1, "WIN"), trade(2, "WIN"), trade(20, "LOSS")])
    assert passed.outcome == "PASSED" and passed.outcome_session == date(2024, 3, 2)
    failed = run([trade(d, "LOSS") for d in range(1, 8)] + [trade(25, "WIN")])
    assert failed.outcome == "FAILED" and failed.terminal_balance == 48_000


def test_scenario_g_zero_trade_window_expires():
    res = run([])
    assert res.outcome == "EXPIRED" and res.terminal_pnl == 0 and res.trades_taken == 0
    assert res.risk_values == [] and res.first_setup_id is None and res.records == []
    assert res.row_dict()["mean_risk_usd"] is None and res.row_dict()["pct_trades_at_floor"] is None


def test_no_target_and_no_failure_expires():
    res = run([trade(1, "WIN", stop_pts=10), trade(2, "LOSS")])
    # 3 contracts win +1,200; the second trade is then sized from the larger buffer (5 contracts) and loses 1,000.
    assert res.outcome == "EXPIRED" and res.terminal_balance == 51_200 - 1_000


# ---------------------------------------------------------------------------
# Sizing and execution reuse
# ---------------------------------------------------------------------------


def test_risk_budget_is_passed_to_the_authoritative_sizer(monkeypatch):
    seen = []
    real = prop.size_position

    def spy(instrument, budget, ref, stop, *a, **k):
        seen.append((instrument, budget, ref, stop))
        return real(instrument, budget, ref, stop, *a, **k)

    monkeypatch.setattr(prop, "size_position", spy)
    run([trade(1, "LOSS"), trade(2, "LOSS")])
    assert [round(b, 2) for _, b, _, _ in seen] == [666.67, 466.67]
    assert all(ref == 20000.0 and stop == 19990.0 for _, _, ref, stop in seen)


def test_integer_contracts_and_heterogeneous_stops_give_heterogeneous_sizes():
    res = run([trade(1, "LOSS", stop_pts=10), trade(2, "LOSS", stop_pts=2.5), trade(3, "LOSS", stop_pts=5)])
    assert all(isinstance(r.contracts, int) for r in res.records)
    # 40-, 10- and 20-tick stops ($200 / $50 / $100 per contract) against budgets 666.67 / 466.67 / 316.67.
    assert [r.stop_ticks for r in res.records] == [40, 10, 20]
    assert [r.contracts for r in res.records] == [3, 9, 3]


def test_zero_contract_trade_is_skipped_and_recorded_not_forced_to_one_contract():
    res = run([trade(1, "WIN", stop_pts=60)])                          # 240 ticks = $1,200 per contract > $666 budget
    assert res.outcome == "EXPIRED" and res.trades_taken == 0 and res.skipped_zero_contracts == 1
    rec = res.records[0]
    assert rec.status == "SKIPPED_ZERO_CONTRACTS" and rec.contracts == 0 and rec.net_pnl_usd is None
    assert res.terminal_balance == 50_000


def test_fixed_policy_sizes_every_trade_the_same_regardless_of_account_state():
    res = run([trade(1, "LOSS"), trade(2, "LOSS"), trade(3, "LOSS")], policy=FixedDollarRiskPolicy(300))
    assert [r.contracts for r in res.records] == [1, 1, 1] and {r.risk_budget_usd for r in res.records} == {300}


def test_fees_are_applied_by_the_shared_execution_helper():
    fees = get_fee_profile("prop_firm_standard")
    per_side = fees.get_schedule("NQ").total_per_contract_side_usd
    res = run([trade(1, "WIN")], fee=fees)
    rec = res.records[0]
    assert rec.contracts == 3 and rec.fee_usd == pytest.approx(3 * per_side * 2)
    assert rec.net_pnl_usd == pytest.approx(1_200 - 3 * per_side * 2)
    open_only = run([trade(1, "NO_EXIT")], fee=fees).records[0]
    assert open_only.fee_usd == pytest.approx(3 * per_side)            # entry fee only, no exit leg
    assert open_only.net_pnl_usd == pytest.approx(-3 * per_side)


def test_simulator_contains_no_local_sizing_fee_or_penalty_formula():
    source = inspect.getsource(prop)
    for forbidden in ("total_per_contract_side_usd", "np.floor", "math.floor(budget", "tick_value", "point_value",
                      "slippage_ticks", "0.25"):
        assert forbidden not in source, forbidden
    assert "size_position(" in source and "slipped_trade_dollar(" in source


@pytest.mark.parametrize("instrument,is_buy,outcome,exit_price", [
    ("NQ", True, "WIN", 105.125),
    ("NQ", False, "LOSS", 105.125),
    ("ES", True, "LOSS", 94.875),
    ("ES", False, "WIN", 94.875),
    ("NQ", True, "NO_EXIT", float("nan")),
])
def test_scalar_execution_helper_matches_the_authoritative_vector_helper(instrument, is_buy, outcome, exit_price):
    fees = get_fee_profile("prop_firm_standard")
    vector = slipped_trade_dollars(
        contracts=[3], instrument=[instrument], is_buy=[is_buy], outcome_slipped=[outcome],
        fill_price=[100.0], exit_price=[exit_price], fee_profile=fees,
    )
    net, fee = slipped_trade_dollar(
        contracts=3, instrument=instrument, is_buy=is_buy, outcome_slipped=outcome,
        fill_price=100.0, exit_price=exit_price, fee_profile=fees,
    )
    assert net == pytest.approx(float(vector["net_pnl_usd"][0]))
    assert fee == pytest.approx(float(vector["fee_usd"][0]))


def test_scalar_two_decimal_rounding_is_bit_identical_to_numpy_including_ties():
    import numpy as np
    from src.replay.execution_analysis import _round2

    rng = np.random.default_rng(11)
    values = list(rng.normal(0, 4000, 20000)) + list(np.arange(-500, 500, 0.005)) + [0.0, -0.0, 0.125, 0.375, 2.675, 1e-9, 123456.785]
    for value in values:
        assert _round2(float(value)) == float(np.round(float(value), 2)), value
    assert np.isnan(_round2(float("nan"))) and _round2(float("inf")) == float("inf")


def test_trade_without_usable_prices_is_skipped_as_invalid_and_never_poisons_the_balance():
    broken = trade(1, "WIN")
    broken = PropTrade(**{**broken.__dict__, "exit_price": float("nan")})
    res = run([broken, trade(2, "WIN")])
    assert res.skipped_invalid == 1 and res.records[0].status == "SKIPPED_INVALID"
    assert math.isfinite(res.terminal_balance) and res.trades_taken == 1


# ---------------------------------------------------------------------------
# Dynamic feedback and determinism
# ---------------------------------------------------------------------------


def test_identical_trade_sequences_diverge_under_different_account_states():
    after_win = run([trade(1, "WIN", stop_pts=10), trade(2, "LOSS")])
    after_loss = run([trade(1, "LOSS", stop_pts=10), trade(2, "LOSS")])
    assert after_win.records[1].contracts == 5 and after_loss.records[1].contracts == 2
    assert after_win.records[1].risk_budget_usd > after_loss.records[1].risk_budget_usd


def test_deterministic_for_identical_inputs():
    trades = [trade(1, "LOSS"), trade(2, "WIN"), trade(4, "LOSS"), trade(9, "WIN")]
    a, b = run(trades), run(trades)
    assert a.detail_dict(50_000) == b.detail_dict(50_000)


# ---------------------------------------------------------------------------
# Event ordering: overlap, window bounds and open-at-end
# ---------------------------------------------------------------------------


def test_overlapping_trade_is_sized_without_seeing_the_open_trades_result():
    first = trade(1, "LOSS", hold_minutes=180)                                   # opens 14:00, closes 17:00
    second = trade(1, "LOSS", n=30, hold_minutes=30)                             # opens 14:30 while first is open
    third = trade(1, "LOSS", n=0, hour=18)                                       # opens 18:00 after both closed
    res = run([first, second, third])
    by_id = {r.setup_id: r for r in res.records}
    assert by_id[second.setup_id].balance_before == 50_000                       # no peek at first's -600
    assert by_id[second.setup_id].contracts == 3
    assert by_id[third.setup_id].balance_before == pytest.approx(50_000 - 600 - 600)


def test_window_is_half_open_thirty_calendar_days():
    start = date(2024, 3, 1)
    inside = [trade(1, "LOSS", month=3), trade(30, "LOSS", month=3)]
    outside_before = trade(29, "LOSS", month=2)
    outside_after = trade(31, "LOSS", month=3)                                   # start + 30 days
    res = run([outside_before, *inside, outside_after], start=start)
    assert [r.setup_id for r in res.records] == [t.setup_id for t in inside]
    assert res.end_date == start + timedelta(days=29) == date(2024, 3, 30)


def test_trade_closing_after_the_window_is_reported_open_not_settled():
    late = trade(30, "LOSS", month=3, exit_day_offset=3)
    res = run([late])
    assert res.trades_taken == 1 and res.trades_settled == 0 and res.trades_open_at_end == 1
    assert res.terminal_balance == 50_000 and res.records[0].status == "OPEN_AT_END"


def test_trades_open_when_the_evaluation_ends_are_not_settled():
    quick = PropRuleBook("q", "Quick", 50_000, 1_000, 2_000, "static")
    winner = trade(1, "WIN", hold_minutes=10)                                    # opens 14:00, +1,200 at 14:10 -> PASS
    still_open = trade(1, "LOSS", n=5, hold_minutes=600)                         # opens 14:05, would close long after
    never_taken = trade(1, "WIN", n=30, hour=15)                                 # ordered after the evaluation ended
    res = run([winner, still_open, never_taken], rulebook=quick)
    assert res.outcome == "PASSED" and res.outcome_trades == 1
    assert (res.trades_taken, res.trades_settled, res.trades_open_at_end) == (2, 1, 1)
    assert [r.status for r in res.records] == ["SETTLED", "OPEN_AT_END"]         # the third trade is never attempted
    assert res.terminal_balance == 51_200                                        # the open trade's result is excluded


# ---------------------------------------------------------------------------
# Batch + aggregates
# ---------------------------------------------------------------------------


@pytest.fixture
def three_paths():
    jan = [trade(2, "WIN", month=1), trade(3, "WIN", month=1)]                    # passes on session 3 of its window
    mar = [trade(d, "LOSS", month=3) for d in range(1, 8)]                         # fails on session 7
    book = PropTradeBook(jan + mar)
    starts = [date(2024, 1, 1), date(2024, 3, 1), date(2024, 6, 1)]
    results = simulate_prop_start_paths(book, starts, STATIC_50K, POLICY, ZERO)
    return results, aggregate_prop_results(results, STATIC_50K, POLICY)


def test_aggregate_outcome_counts_percentages_and_modal_outcome(three_paths):
    results, agg = three_paths
    assert [r.outcome for r in results] == ["PASSED", "FAILED", "EXPIRED"]
    assert agg["counts"] == {"PASSED": 1, "FAILED": 1, "EXPIRED": 1}
    assert sum(agg["pct"].values()) == pytest.approx(100.0, abs=0.02)
    assert agg["mode"]["tied"] is True and agg["mode"]["values"] == ["PASSED", "FAILED", "EXPIRED"]
    assert agg["mode"]["pct"] == pytest.approx(33.3)


def test_aggregate_pnl_drawdown_runup_and_timing(three_paths):
    _, agg = three_paths
    assert agg["terminal_pnl"]["mean"] == pytest.approx((3_200 - 2_000 + 0) / 3, abs=0.01)
    assert agg["terminal_pnl"]["median"] == 0
    assert agg["terminal_pnl"]["p10"] == pytest.approx(np.percentile([3200, -2000, 0], 10), abs=0.01)
    assert agg["terminal_pnl"]["p90"] == pytest.approx(np.percentile([3200, -2000, 0], 90), abs=0.01)
    assert agg["max_drawdown_usd"] == {"median": 0, "p90": pytest.approx(1_600), "worst": 2_000}
    assert agg["max_runup_usd"]["median"] == 0 and agg["max_runup_usd"]["p90"] == pytest.approx(2_560)
    assert agg["pass_days"]["median"] == 3 and agg["pass_days"]["n"] == 1
    assert agg["fail_days"]["median"] == 7 and agg["fail_days"]["n"] == 1
    assert agg["trades_to_pass_median"] == 2 and agg["trades_to_fail_median"] == 7
    assert agg["trades_per_evaluation"]["median"] == 2 and agg["zero_trade_windows"] == 1


def test_aggregate_risk_floor_and_contract_diagnostics(three_paths):
    _, agg = three_paths
    risk = agg["risk"]
    assert risk["starting_budget_usd"] == pytest.approx(666.67) and risk["attempts"] == 9
    assert risk["median"] == pytest.approx(333.33) and risk["min"] == 300 and risk["max"] == pytest.approx(1066.67)
    assert risk["pct_trades_at_floor"] == pytest.approx(44.4)             # 4 of 9 attempts
    assert risk["pct_evaluations_hitting_floor"] == 50.0                   # 1 of the 2 windows that traded
    assert risk["median_buffer_at_first_floor_usd"] == 800
    assert agg["contracts"]["median"] == 1 and agg["contracts"]["skipped_zero_contracts"] == 0
    assert agg["failure_reasons"] == {"MLL": {"count": 1, "pct": 100.0}}


def test_failure_breakdown_only_ever_lists_mll_even_with_a_daily_loss_limit():
    dll = PropRuleBook("x", "x", 50_000, 9_000, 1_000, "static", None, 500)
    # A -600 loss reaches the $500 DLL (locked, still active; the 16:00 trade is skipped); the next session's -600
    # loss then takes the balance through the static $49,000 MLL, the only way this account can fail.
    book = PropTradeBook([trade(1, "LOSS", stop_pts=10), trade(1, "LOSS", hour=16, stop_pts=10),
                          trade(2, "LOSS", stop_pts=10)])
    res = simulate_prop_start_paths(book, [date(2024, 3, 1)], dll, FixedDollarRiskPolicy(600), ZERO)
    assert (res[0].outcome, res[0].failure_reason, res[0].dll_lockouts, res[0].skipped_dll_lockout) == ("FAILED", "MLL", 1, 1)
    agg = aggregate_prop_results(res, dll, FixedDollarRiskPolicy(600))
    assert agg["failure_reasons"] == {"MLL": {"count": 1, "pct": 100.0}} and "DLL" not in agg["failure_reasons"]
    no_dll = aggregate_prop_results(res, STATIC_50K, POLICY)
    assert set(no_dll["failure_reasons"]) <= {"MLL"}


def test_histograms_report_their_bin_width_and_cover_every_value(three_paths):
    _, agg = three_paths
    dist = agg["terminal_pnl_distribution"]
    assert dist["bin_width"] > 0 and sum(b["count"] for b in dist["bins"]) == 3
    assert sum(b["pct"] for b in dist["bins"]) == pytest.approx(100.0, abs=0.05)


def test_empty_batch_aggregate_is_safe():
    assert aggregate_prop_results([], STATIC_50K, POLICY) == {"evaluations": 0}


def test_session_date_follows_the_eighteen_hundred_new_york_convention():
    assert cme_session_date(pd.Timestamp("2024-03-04 22:59", tz="UTC")) == date(2024, 3, 4)   # 17:59 ET
    assert cme_session_date(pd.Timestamp("2024-03-04 23:00", tz="UTC")) == date(2024, 3, 5)   # 18:00 ET
    assert cme_session_date(pd.Timestamp("2024-03-04 14:00")) == date(2024, 3, 4)             # naive treated as UTC
