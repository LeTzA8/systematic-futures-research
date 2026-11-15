"""Pure keyed randomization, statistical conventions and chronology counterexamples."""
from datetime import date, timedelta
from dataclasses import replace
import math
import pandas as pd
import pytest
from src.baseline.config import BaselineRequest, random_side
from src.baseline.statistics import distribution, compare
from src.baseline.engine import selected_book
from src.replay.exit_management import ExitManagement
from src.replay.fixed_r import replay_setup, FixedRPolicy, build_reversed_trade_geometry
from src.replay.path import BarRecord
from src.replay.fees import get_fee_profile
from src.research.prop_simulator import (
    PropTrade, PropTradeBook, PropRuleBook, FixedDollarRiskPolicy, RemainingBufferRiskPolicy,
    simulate_prop_evaluation,
)


def test_keyed_coin_is_reproducible_order_invariant_fair_and_unbalanced():
    ids = [f"s{i}" for i in range(10000)]
    first = {sid: random_side(123, 0, sid) for sid in ids}
    assert first == {sid: random_side(123, 0, sid) for sid in reversed(ids)}
    buys = sum(side == "buy" for side in first.values())
    assert 4800 < buys < 5200 and buys != 5000
    assert {random_side(123, t, "s1") for t in range(100)} == {"buy", "sell"}
    assert first != {sid: random_side(123, 1, sid) for sid in ids}
    # Future movement, scheduling, fills, windows and exit policy are not assignment inputs.
    assert random_side(123, 0, "s1") == first["s1"]


@pytest.mark.parametrize("trials", [True, 0, -1, 2001, 1.5, "10"])
def test_trial_limits(trials):
    with pytest.raises(ValueError):
        BaselineRequest("run", "result", "a"*64, trials=trials)


@pytest.mark.parametrize("seed", [True, -1, 2**63, 1.5])
def test_seed_limits(seed):
    with pytest.raises(ValueError):
        BaselineRequest("run", "result", "a"*64, seed=seed)


def test_counts_percentiles_population_sd_and_tied_mc_tails():
    d = distribution([0, 25, 50, 75, 100])
    assert d["mean"] == d["median"] == 50
    assert d["sd"] == pytest.approx(math.sqrt(1250))
    assert d["percentiles"] == {"p5":5,"p25":25,"p50":50,"p75":75,"p95":95}
    c = compare(50, [0,50,50,100])
    assert c["ties"] == 2 and c["midrank_percentile"] == 50
    assert c["upper_tail_mc"] == c["lower_tail_mc"] == 4/5
    assert c["fraction_matching_or_exceeding"] == 3/4
    assert compare(101,[0,100])["upper_tail_mc"] == 1/3
    assert compare(-1,[0,100])["lower_tail_mc"] == 1/3
    for value in (0,100):
        d = distribution([value]*10)
        assert d["sd"] == 0 and d["min"] == d["max"] == value
        assert compare(value,[value]*10)["upper_tail_mc"] == 1
    assert distribution([])["n"] == 0
    assert compare(None,[]) is None
    assert distribution([50])["sd"] == 0


@pytest.mark.parametrize("side", ["buy", "sell"])
def test_shared_replay_mirrors_stops_targets_and_slippage(side):
    ts = pd.Timestamp("2020-01-02T15:00:00Z")
    setup={"setup_id":"s", "session_date":date(2020,1,2), "instrument":"NQ", "side":side,
           "entry_price":100., "structural_stop_price":98. if side=="buy" else 102., "order_creation_ts":ts}
    reverse=build_reversed_trade_geometry(setup)
    assert reverse["side"] != side
    assert abs(reverse["entry_price"]-reverse["structural_stop_price"]) == 2
    for direction in ("original", "reverse"):
        out=replay_setup(setup,[BarRecord(ts,100,100.25,99.75,100)],FixedRPolicy(2,direction_mode=direction),slippage="moderate")
        assert out.fill_price > 100 if out.side=="buy" else out.fill_price < 100
        assert out.structural_stop_price < 100 if out.side=="buy" else out.structural_stop_price > 100
        assert abs(out.target_price-out.fill_price) == out.target_distance_ticks*.25
        assert out.target_distance_ticks == math.ceil(2*out.risk_ticks)
    assert replay_setup(setup,[],FixedRPolicy(2)).outcome == "NO_DATA"
    # Same-bar stop/target touch stays ambiguous under actual shared execution.
    out=replay_setup(setup,[BarRecord(ts,100,105,95,100)],FixedRPolicy(2))
    assert out.outcome == "AMBIGUOUS"


def trade(sid, day, win, side="buy"):
    ts = pd.Timestamp(day).tz_localize("UTC")+pd.Timedelta(hours=15)
    return PropTrade(sid,day,ts,ts+pd.Timedelta(minutes=1),day,"NQ",side,100.,98. if side=="buy" else 102.,
                     "WIN" if win else "LOSS",2. if win else -1.,"WIN" if win else "LOSS",100.,
                     (104. if win else 98.) if side=="buy" else (96. if win else 102.))


def test_account_survival_never_filters_random_universe_and_reverse_survival_case():
    day=date(2020,1,2)
    orig=PropTradeBook([trade("s1",day,False),trade("s2",day+timedelta(days=1),True),trade("s3",day+timedelta(days=2),True)])
    rev=PropTradeBook([trade("s1",day,True,"sell"),trade("s2",day+timedelta(days=1),False,"sell"),trade("s3",day+timedelta(days=2),True,"sell")])
    rb=PropRuleBook(rulebook_id="test",display_name="Test",starting_balance_usd=50000,profit_target_usd=700,max_loss_usd=200)
    policy=FixedDollarRiskPolicy(200)
    fee=get_fee_profile("zero_fee")
    original=simulate_prop_evaluation(orig,day,rb,policy,fee,record_trades=True)
    assert original.outcome == "FAILED" and original.trades_taken == 1 and original.terminal_pnl == -200
    assigned={"s1":"sell","s2":"buy","s3":"buy"}
    book=selected_book(["s1","s2","s3"],assigned,{sid:"buy" for sid in assigned},{"original":orig,"reverse":rev})
    random=simulate_prop_evaluation(book,day,rb,policy,fee,record_trades=True)
    assert random.outcome == "PASSED" and random.trades_taken == 2 and random.terminal_pnl == 800
    # An alternative random policy fails before the successful reverse arm's later trades.
    assigned["s1"]="buy"
    failing=selected_book(["s1","s2","s3"],assigned,{sid:"buy" for sid in assigned},{"original":orig,"reverse":rev})
    assert simulate_prop_evaluation(failing,day,rb,policy,fee).trades_taken == 1
    reverse=simulate_prop_evaluation(rev,day,rb,policy,fee)
    assert reverse.trades_taken == 3 and reverse.outcome == "EXPIRED" and reverse.terminal_pnl == 600


def test_dynamic_sizing_dll_session_policy_and_minimum_days_remain_authoritative():
    day=date(2020,1,2)
    first=trade("s1",day,False)
    second=replace(trade("s2",day,True),order_ts=first.order_ts+pd.Timedelta(minutes=2),exit_ts=first.order_ts+pd.Timedelta(minutes=3))
    third=trade("s3",day+timedelta(days=1),True)
    book=PropTradeBook([first,second,third])
    rb=PropRuleBook(rulebook_id="test",display_name="Test",starting_balance_usd=50000,profit_target_usd=100,max_loss_usd=1000,daily_loss_limit_usd=200,minimum_trading_days=3)
    result=simulate_prop_evaluation(book,day,rb,FixedDollarRiskPolicy(200),get_fee_profile("zero_fee"),record_trades=True)
    assert result.skipped_dll_lockout == 1 and result.trades_taken == 2 and result.outcome == "EXPIRED"
    assert result.terminal_pnl == 200
    one=simulate_prop_evaluation(book,day,replace(rb,daily_loss_limit_usd=None),FixedDollarRiskPolicy(200),get_fee_profile("zero_fee"),one_trade_per_session=True)
    assert one.skipped_trading_policy == 1
    dyn=simulate_prop_evaluation(book,day,replace(rb,daily_loss_limit_usd=None),RemainingBufferRiskPolicy(2,0),get_fee_profile("zero_fee"),record_trades=True)
    assert dyn.contract_values[0] != dyn.contract_values[1]


def test_unavailable_side_is_not_an_inherited_original_fill():
    day=date(2020,1,2); t=trade("s1",day,True)
    books={"original":PropTradeBook([t]),"reverse":PropTradeBook([])}
    selected=selected_book(["s1"],{"s1":"sell"},{"s1":"buy"},books)
    assert len(selected) == 0
