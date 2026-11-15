"""The account-path payload: every evaluation's curve comes from the simulator, nothing is sampled or dropped.

Same hand-built NQ trades as the DLL tests: fixed $600 risk -> 3 contracts, LOSS = -$600, WIN = +$1,200.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.replay.fees import get_fee_profile
from src.research.prop_simulator import (
    FixedDollarRiskPolicy,
    PropRuleBook,
    PropTrade,
    PropTradeBook,
    aggregate_prop_results,
    build_account_paths,
    cme_session_date,
    session_day_position,
    simulate_prop_evaluation,
    simulate_prop_start_paths,
)

ZERO = get_fee_profile("zero_fee")
RISK = FixedDollarRiskPolicy(600)
RULEBOOK = PropRuleBook("d", "DLL 500", 50_000, 3_000, 4_000, "static", None, 500)


def trade(day: int, outcome: str = "LOSS", *, hour: int = 14, hold: int = 60, month: int = 3) -> PropTrade:
    order = pd.Timestamp(2024, month, day, hour, 0, tz="UTC")
    exit_ts = order + pd.Timedelta(minutes=hold)
    return PropTrade(
        setup_id=f"T{month:02d}{day:02d}{hour:02d}", session_date=date(2024, month, day), order_ts=order, exit_ts=exit_ts,
        exit_session=cme_session_date(exit_ts), instrument="NQ", side="buy", signal_entry_reference=20000.0,
        structural_stop_price=19990.0, outcome_gross=outcome, gross_r={"WIN": 2.0, "LOSS": -1.0}[outcome],
        outcome_slipped=outcome, fill_price=20000.0, exit_price=20020.0 if outcome == "WIN" else 19990.0,
    )


@pytest.fixture
def sample():
    book = PropTradeBook([
        trade(1), trade(1, hour=16), trade(3, "WIN"),                         # A: loss + lockout, then a win two days later
        trade(10, month=4), trade(11, "WIN", month=4), trade(12, "WIN", month=4), trade(13, "WIN", month=4),   # B: passes
        trade(2, month=6), trade(3, month=6), trade(4, month=6), trade(5, month=6), trade(6, month=6),      # C: fails on MLL
        trade(7, month=6), trade(8, month=6), trade(9, month=6), trade(10, month=6),
    ])
    starts = [date(2024, 3, 1), date(2024, 4, 10), date(2024, 6, 1), date(2024, 8, 1)]    # D: no trades at all
    results = simulate_prop_start_paths(book, starts, RULEBOOK, RISK, ZERO)
    return book, starts, results


def test_the_curve_is_built_from_settlement_points_recorded_by_the_simulator(sample):
    _, _, results = sample
    a = results[0]
    # 15:00 UTC in March is 10:00 EST, 16 hours into the session that opened at 18:00 the evening before: 16/24 = 0.6667.
    assert a.curve_points == [(0.0, 50_000.0), (0.6667, 49_400.0), (2.6667, 50_600.0)]
    assert a.curve(50_000) == [[0.0, 50_000.0], [0.6667, 49_400.0], [2.6667, 50_600.0], [30.0, 50_600.0]]   # expired: to the window end
    d = results[3]
    assert d.curve(50_000) == [[0.0, 50_000.0], [30.0, 50_000.0]]              # a zero-trade window still has a curve
    assert [p[1] for p in results[2].curve(50_000)][-1] == results[2].terminal_balance


def test_a_passed_or_failed_curve_ends_at_the_settlement_that_ended_it(sample):
    _, _, results = sample
    passed, failed = results[1], results[2]
    assert (passed.outcome, passed.outcome_day) == ("PASSED", 4)
    # 15:00 UTC in April is 11:00 EDT: 17 hours into the session = 0.7083, on the 4th session (offset 3).
    assert passed.end_x == 3.7083 and passed.curve(50_000)[-1] == [3.7083, passed.terminal_balance]
    assert failed.outcome == "FAILED" and failed.end_x == 7.7083 == failed.curve(50_000)[-1][0]
    assert failed.outcome_day == 8                                              # the evaluation's 8th calendar day
    assert results[0].end_x == 30.0 and results[3].end_x == 30.0                # expired windows end at the window's end


def test_settlements_on_one_session_are_spread_along_the_axis_not_stacked_on_one_day():
    book = PropTradeBook([trade(1, hour=13, hold=30), trade(1, hour=15, hold=30), trade(1, hour=17, hold=30)])
    res = simulate_prop_evaluation(book, date(2024, 3, 1), PropRuleBook("x", "x", 50_000, 9_000, 4_000, "static"),
                                   RISK, ZERO, record_trades=True)
    xs = [x for x, _ in res.curve_points[1:]]
    assert len(xs) == 3 and len(set(xs)) == 3 and xs == sorted(xs) and all(0 < x < 1 for x in xs)
    # 13:30, 15:30 and 17:30 UTC = 08:30, 10:30, 12:30 EST = 14.5, 16.5 and 18.5 hours into the session
    assert xs == [round(14.5 / 24, 4), round(16.5 / 24, 4), round(18.5 / 24, 4)]


def test_session_day_position_follows_the_eighteen_hundred_new_york_session():
    mon = date(2024, 3, 1)
    # the session opens 18:00 New York the previous evening (23:00 UTC in winter, 22:00 UTC in summer)
    assert session_day_position(pd.Timestamp("2024-02-29 23:00", tz="UTC"), mon, mon) == 0.0
    assert session_day_position(pd.Timestamp("2024-03-01 15:00", tz="UTC"), mon, mon) == pytest.approx(16 / 24)
    assert session_day_position(pd.Timestamp("2024-03-01 22:59", tz="UTC"), mon, mon) == pytest.approx(23.98 / 24, abs=2e-3)
    summer = date(2024, 7, 1)
    assert session_day_position(pd.Timestamp("2024-06-30 22:00", tz="UTC"), summer, summer) == 0.0
    # the DST change (2024-03-10, 02:00) does not move the 18:00 open: Monday 03-11 opens Sunday 03-10 22:00 UTC
    after_dst = date(2024, 3, 11)
    assert session_day_position(pd.Timestamp("2024-03-10 22:00", tz="UTC"), after_dst, after_dst) == 0.0
    assert session_day_position(pd.Timestamp("2024-03-11 14:00", tz="UTC"), after_dst, after_dst) == pytest.approx(16 / 24)
    # a later session adds whole days (a weekend is two empty days of the 30-day window)
    assert session_day_position(pd.Timestamp("2024-03-04 15:00", tz="UTC"), date(2024, 3, 4), mon) == pytest.approx(3 + 16 / 24)
    # instants outside the session are clamped inside it rather than leaking into a neighbouring day
    assert session_day_position(pd.Timestamp("2024-02-29 12:00", tz="UTC"), mon, mon) == 0.0
    assert session_day_position(pd.Timestamp("2024-03-02 12:00", tz="UTC"), mon, mon) == 0.9999
    assert session_day_position(pd.Timestamp("2024-03-01 15:00"), mon, mon) == pytest.approx(16 / 24)   # naive means UTC


def test_the_detail_and_summary_curves_are_the_same_data(sample):
    book, starts, results = sample
    for path, start in zip(results, starts):
        detail = simulate_prop_evaluation(book, start, RULEBOOK, RISK, ZERO, path_id=path.path_id, record_trades=True)
        assert detail.detail_dict(50_000)["curve"] == path.curve(50_000)


def test_every_path_is_present_in_the_payload_and_none_is_sampled(sample):
    _, _, results = sample
    payload = build_account_paths(results, RULEBOOK)
    n = len(results)
    assert payload["format"] == "step_points_csr_v2" and payload["path_count"] == n == 4
    assert payload["path_ids"] == [r.path_id for r in results]
    assert len(payload["row_offsets"]) == n + 1 and payload["row_offsets"][0] == 0
    assert payload["row_offsets"][-1] == len(payload["x"]) == len(payload["y"])
    assert payload["end_x"] == [r.end_x for r in results]
    offsets = payload["row_offsets"]
    for i, result in enumerate(results):
        xs, ys = payload["x"][offsets[i]:offsets[i + 1]], payload["y"][offsets[i]:offsets[i + 1]]
        assert [[x, y] for x, y in zip(xs, ys)] == result.curve(50_000)        # identical to the per-path curve, point for point
        assert (xs[0], ys[0]) == (0.0, 50_000.0)                                 # every path starts at the starting balance
        assert ys[-1] == result.terminal_balance and xs[-1] == result.end_x   # ...and ends at its terminal balance
        assert xs == sorted(xs)


def test_terminal_balances_in_the_payload_equal_the_summary_population(sample):
    _, _, results = sample
    payload = build_account_paths(results, RULEBOOK)
    offsets = payload["row_offsets"]
    ends = [payload["y"][offsets[i + 1] - 1] for i in range(len(results))]
    agg = aggregate_prop_results(results, RULEBOOK, RISK)
    assert sorted(ends) == sorted(r.terminal_balance for r in results)
    assert len(ends) == agg["terminal_balance_distribution"]["stats"]["n"] == agg["evaluations"]
    assert sum(b["count"] for b in agg["terminal_balance_distribution"]["histogram"]["bins"]) == len(ends)


def test_reference_lines_come_from_the_rulebook(sample):
    _, _, results = sample
    assert build_account_paths(results, RULEBOOK)["reference_lines"] == {
        "starting_balance_usd": 50_000.0, "profit_target_balance_usd": 53_000.0,
        "initial_failure_threshold_usd": 46_000.0, "trailing_lock_threshold_usd": None,
    }
    eod = PropRuleBook("e", "eod", 50_000, 3_000, 2_000, "eod", 50_000)
    assert build_account_paths(results, eod)["reference_lines"]["trailing_lock_threshold_usd"] == 50_000


def test_percentile_bands_are_cross_sectional_balances_that_hold_after_an_evaluation_ends(sample):
    _, _, results = sample
    bands = build_account_paths(results, RULEBOOK)["percentile_bands"]
    # Sampled at the day boundaries x = 0 .. 30 (31 points); boundary d is the balance after everything settled by then.
    assert bands["x"] == list(range(31)) and bands["quantiles"] == [10, 25, 50, 75, 90]
    values = bands["values"]
    assert set(values) == {"p10", "p25", "p50", "p75", "p90"} and all(len(v) == 31 for v in values.values())
    for boundary in range(31):
        column = [values[k][boundary] for k in ("p10", "p25", "p50", "p75", "p90")]
        assert column == sorted(column)
    assert values["p50"][-1] == pytest.approx(float(np.median([r.terminal_balance for r in results])))   # window end = terminal balances
    # Boundary 0: nothing has settled yet, so everyone is at the starting balance.
    assert all(values[f"p{level}"][0] == 50_000.0 for level in (10, 25, 50, 75, 90))
    # Boundary 1 (end of day 1), derived by hand: A lost $600 at x = 0.6667 (49,400), B lost $600 at x = 0.7083 (49,400),
    # C's first trade is on the second day (x = 1.7083, still 50,000) and D never trades (50,000).
    end_day1 = [49_400.0, 49_400.0, 50_000.0, 50_000.0]
    for level in (10, 25, 50, 75, 90):
        assert values[f"p{level}"][1] == pytest.approx(float(np.percentile(end_day1, level)))
    assert values["p50"][1] == 49_700.0
    # Boundary 4 (end of day 4): A 49,400 -> +1,200 at x = 2.6667 = 50,600; B passes at x = 3.7083
    # (49,400 + 3 x 1,200 = 53,000) and holds it; C lost $600 at x = 1.7083, 2.7083 and 3.7083 = 48,200; D is flat at 50,000.
    end_day4 = [48_200.0, 50_000.0, 50_600.0, 53_000.0]
    assert results[1].terminal_balance == 53_000.0 and results[1].end_x == 3.7083
    for level in (10, 25, 50, 75, 90):
        assert values[f"p{level}"][4] == pytest.approx(float(np.percentile(end_day4, level)))
    assert values["p50"][4] == 50_300.0


def test_an_empty_batch_produces_an_empty_but_well_formed_payload():
    payload = build_account_paths([], RULEBOOK)
    assert payload["path_count"] == 0 and payload["row_offsets"] == [0] and payload["x"] == [] and payload["y"] == []
    assert payload["percentile_bands"]["values"] == {}


def test_payload_is_deterministic_and_json_safe(sample):
    import json
    _, _, results = sample
    first, second = build_account_paths(results, RULEBOOK), build_account_paths(results, RULEBOOK)
    assert first == second
    json.dumps(first, allow_nan=False)                                         # no NaN / Infinity can reach the browser


def test_payload_size_grows_with_settled_trades_not_with_the_window_length(sample):
    _, _, results = sample
    payload = build_account_paths(results, RULEBOOK)
    assert len(payload["x"]) == sum(len(r.curve(50_000)) for r in results)
    assert len(payload["x"]) < sum(r.trades_settled + 2 for r in results) + len(results)
