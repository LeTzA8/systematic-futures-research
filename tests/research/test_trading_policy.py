"""TradingPolicy: ``one trade per session`` is stateful simulation behaviour, not a setup condition.

Hand-built NQ trades with ``zero_fee`` so every number is checkable: tick 0.25 = $5, so a 10-point stop is
40 ticks = $200/contract and a +2R WIN earns $400/contract.
"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from src.replay.fees import get_fee_profile
from src.research.prop_simulator import (
    FixedDollarRiskPolicy,
    PropRuleBook,
    PropTrade,
    PropTradeBook,
    aggregate_prop_results,
    cme_session_date,
    simulate_prop_evaluation,
    simulate_prop_start_paths,
)
from src.research.simulation_request import TradingPolicy
from src.research.setup_definitions import SetupDefinition, Predicate

ZERO = get_fee_profile("zero_fee")
RULEBOOK = PropRuleBook("a", "Example", 50_000, 3_000, 2_000, "static")
POLICY = FixedDollarRiskPolicy(400)


def trade(day: int, n: int, outcome: str = "WIN", *, stop_pts: float = 10.0) -> PropTrade:
    order = pd.Timestamp(2024, 3, day, 14, n, tz="UTC")
    exit_ts = order + pd.Timedelta(minutes=30)
    ref = 20000.0
    return PropTrade(
        setup_id=f"T{day:02d}{n:02d}", session_date=date(2024, 3, day), order_ts=order, exit_ts=exit_ts,
        exit_session=cme_session_date(exit_ts), instrument="NQ", side="buy", signal_entry_reference=ref,
        structural_stop_price=ref - stop_pts, outcome_gross=outcome, gross_r={"WIN": 2.0, "LOSS": -1.0}[outcome],
        outcome_slipped=outcome, fill_price=ref, exit_price=ref + 2 * stop_pts if outcome == "WIN" else ref - stop_pts,
    )


def run(trades, **kw):
    return simulate_prop_evaluation(PropTradeBook(trades), date(2024, 3, 1), RULEBOOK, POLICY, ZERO, record_trades=True, **kw)


def statuses(result):
    return [(r.setup_id, r.status) for r in result.records]


# -- policy object ----------------------------------------------------------------------------------


def test_default_trading_policy_trades_every_matched_opportunity():
    assert TradingPolicy().one_trade_per_session is False and "Every matched" in TradingPolicy().describe()


def test_the_rule_lives_on_the_trading_policy_not_on_the_setup_definition():
    # A setup condition is a point-in-time predicate over the catalog; the cap is not one and cannot be built as one.
    with pytest.raises(ValueError, match="Unknown Feature Catalog ID"):
        Predicate("one_trade_per_session", "=", True)
    definition = SetupDefinition.build(name="x", predicates=[Predicate("instrument", "=", "ES")])
    assert not any("session" in p.feature_id and "trade" in p.feature_id for p in definition.predicates)


# -- prop account loop ------------------------------------------------------------------------------


def test_off_by_default_every_same_session_opportunity_is_attempted():
    result = run([trade(4, 0), trade(4, 5), trade(4, 10)])
    assert result.trades_taken == 3 and result.skipped_trading_policy == 0
    assert len(result.risk_values) == 3


def test_on_only_the_first_taken_trade_of_each_session_is_traded():
    result = run([trade(4, 0), trade(4, 5), trade(4, 10), trade(5, 0), trade(5, 5)], one_trade_per_session=True)
    assert result.trades_taken == 2 and result.skipped_trading_policy == 3
    assert statuses(result) == [
        ("T0400", "SETTLED"), ("T0405", "SKIPPED_TRADING_POLICY"), ("T0410", "SKIPPED_TRADING_POLICY"),
        ("T0500", "SETTLED"), ("T0505", "SKIPPED_TRADING_POLICY"),
    ]
    # Skipped opportunities never reach sizing, so they are not risk attempts.
    assert len(result.risk_values) == 2
    skipped = [r for r in result.records if r.status == "SKIPPED_TRADING_POLICY"]
    assert all(r.contracts == 0 and r.net_pnl_usd is None and r.risk_budget_usd == 0 for r in skipped)


def test_the_slot_is_consumed_by_a_taken_trade_not_by_one_skipped_for_size():
    huge_stop = trade(4, 0, stop_pts=100.0)           # $2000/contract > $400 budget -> zero contracts
    result = run([huge_stop, trade(4, 5)], one_trade_per_session=True)
    assert statuses(result) == [("T0400", "SKIPPED_ZERO_CONTRACTS"), ("T0405", "SETTLED")]
    assert result.skipped_zero_contracts == 1 and result.skipped_trading_policy == 0 and result.trades_taken == 1


def test_the_policy_changes_pnl_only_by_removing_trades():
    base = run([trade(4, 0), trade(4, 5, "LOSS")])
    capped = run([trade(4, 0), trade(4, 5, "LOSS")], one_trade_per_session=True)
    assert base.terminal_pnl == pytest.approx(800 - 400) and capped.terminal_pnl == pytest.approx(800)


def test_policy_skips_are_aggregated_next_to_the_other_trade_layers():
    book = PropTradeBook([trade(4, 0), trade(4, 5), trade(5, 0)])
    starts = [date(2024, 3, 1), date(2024, 3, 2)]
    on = simulate_prop_start_paths(book, starts, RULEBOOK, POLICY, ZERO, one_trade_per_session=True)
    off = simulate_prop_start_paths(book, starts, RULEBOOK, POLICY, ZERO)
    layers_on = aggregate_prop_results(on, RULEBOOK, POLICY)["trade_layers"]
    layers_off = aggregate_prop_results(off, RULEBOOK, POLICY)["trade_layers"]
    assert layers_off["skipped_trading_policy"] == 0 and layers_off["taken"] == 6
    assert layers_on == {"attempts": 4, "taken": 4, "settled": 4, "skipped_zero_contracts": 0,
                         "skipped_invalid": 0, "skipped_trading_policy": 2, "skipped_dll_lockout": 0}
    assert on[0].row_dict()["skipped_trading_policy"] == 1
