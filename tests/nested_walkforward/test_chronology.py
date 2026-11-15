"""Chronology of the Level A folds: segment geometry, 30-day window membership and account behaviour on scripted calendars.

Two layers.  (1) Pure calendar tests compare the production start generator with an independent session calendar
(``audit_reference``: Good Friday from ``dateutil``, its own holiday observation rule) for EVERY eligible fold of a real-sized
history.  (2) End-to-end tests place events on exact dates (leap day, DST edges, year ends) in an in-memory world, run the real
engine and compare every account's outcome with hand-derived values and an integer-cent oracle that shares no code with the simulator.

Account conventions: $50,000 start, $3,000 target, static $2,000 floor, three minimum trading days, one contract at fixed $500 risk
(unless a buffer policy is named); the Original Fixed-2R win nets +$1,045.50, the Fixed-3R win +$1,570.50, a stop-out -$554.50 and
an unresolved (NO_EXIT) trade -$2.25 (``tests/nested_walkforward/world.py`` derives each by hand).
"""

from __future__ import annotations

from collections import Counter
from datetime import date, timedelta

import pytest

from src.nested_walkforward.books import TradeCache
from src.nested_walkforward.engine import WalkForwardRequest, run_walkforward
from src.nested_walkforward.folds import (
    Segment,
    build_fold,
    eligible_test_years,
    segment_starts,
    year_complete,
)
from src.nested_walkforward.manifest import AccountSpec, SelectionRules
from tests.nested_walkforward import audit_reference as ref
from tests.nested_walkforward.audit_world import (
    BUFFER_3,
    FLOORS_OFF,
    abc_world,
    abc_manifest,
    dated_world,
    baseline_manifest,
    shared_series_world,
)
from tests.nested_walkforward.world import oracle_account

COVER_START, COVER_END = date(2010, 6, 7), date(2026, 10, 13)       # the history the project documents (calendar only; no data read)


# ---------------------------------------------------------------------------------------------------------------------
# 1. Pure calendar: production geometry == independent geometry, for every eligible fold
# ---------------------------------------------------------------------------------------------------------------------


def independent_eligible_years(cov_start: date, cov_end: date, min_training_years: int) -> list[int]:
    """A test year Y needs: coverage from Jan 1 of Y-1 through (at least) Dec 24 of Y, and training of >= N*365.25 days ending Dec 31 of Y-2."""
    out = []
    for y in range(cov_start.year, cov_end.year + 1):
        complete_y = cov_start <= date(y, 1, 1) and cov_end >= date(y, 12, 24)
        complete_prev = cov_start <= date(y - 1, 1, 1) and cov_end >= date(y - 1, 12, 24)
        training_days = (date(y - 2, 12, 31) - cov_start).days
        if complete_y and complete_prev and training_days >= 365.25 * min_training_years:
            out.append(y)
    return out


def test_the_eligible_test_years_follow_the_documented_rule_on_the_documented_history():
    assert eligible_test_years(COVER_START, COVER_END, 3) == independent_eligible_years(COVER_START, COVER_END, 3) == list(range(2015, 2026))
    for years in (1, 2, 3, 5, 8):
        assert eligible_test_years(COVER_START, COVER_END, years) == independent_eligible_years(COVER_START, COVER_END, years)
    assert 2026 not in eligible_test_years(COVER_START, COVER_END, 1)                  # the incomplete year is never a fold
    assert not year_complete(2010, COVER_START, COVER_END)                              # the first, partial year can only train


@pytest.mark.parametrize("coverage_end", [date(2026, 10, 13), date(2025, 12, 23), date(2025, 12, 24), date(2025, 12, 31), date(2024, 6, 3)])
def test_the_year_completeness_boundary_is_december_24(coverage_end):
    assert eligible_test_years(COVER_START, coverage_end, 3) == independent_eligible_years(COVER_START, coverage_end, 3)
    assert (2025 in eligible_test_years(COVER_START, coverage_end, 3)) == (coverage_end >= date(2025, 12, 24))


def test_every_segment_of_every_eligible_fold_has_exactly_the_independent_start_list():
    checked = 0
    for year in eligible_test_years(COVER_START, COVER_END, 3):
        fold = build_fold(year, COVER_START, COVER_END, 3)
        # geometry written out by hand: training ... Dec 31 of Y-2, inner = Y-1, outer = Y
        assert (fold.training.start, fold.training.end) == (COVER_START, date(year - 2, 12, 31))
        assert (fold.inner.start, fold.inner.end) == (date(year - 1, 1, 1), date(year - 1, 12, 31))
        assert (fold.outer.start, fold.outer.end) == (date(year, 1, 1), date(year, 12, 31))
        assert fold.selection_cutoff == date(year - 1, 12, 31)
        for segment in fold.segments():
            cut = min(COVER_END, segment.end)
            got = segment_starts(segment, COVER_START, cut)
            want = ref.starts(segment.start, segment.end, COVER_START, cut)
            assert got == want, (year, segment.name)
            assert got == sorted(set(got))                                          # unique, chronological
            assert got and got[0] >= segment.start and got[-1] + timedelta(days=29) <= segment.end
            later = [d for d in ref.sessions(got[-1] + timedelta(days=1), segment.end) if d + timedelta(days=29) <= segment.end]
            assert later == []                                                      # complete: no admissible start was left out
            checked += 1
    assert checked == 33


@pytest.mark.parametrize("year, first, last", [
    (2016, date(2016, 1, 4), date(2016, 12, 2)),       # leap year; Jan 1 is a Friday closure; Dec 2 + 29 days = Dec 31
    (2018, date(2018, 1, 2), date(2018, 11, 30)),      # Jan 1 Monday closed; Sunday Dec 2 is no session, so the last start is Friday Nov 30
    (2019, date(2019, 1, 2), date(2019, 12, 2)),
    (2021, date(2021, 1, 4), date(2021, 12, 2)),
    (2022, date(2022, 1, 3), date(2022, 12, 2)),       # Jan 1 2022 is a Saturday, observed Fri 31 Dec 2021, so 3 Jan is the first session
])
def test_first_and_last_account_starts_of_a_calendar_year(year, first, last):
    segment = Segment("outer", date(year, 1, 1), date(year, 12, 31))
    starts = segment_starts(segment, COVER_START, COVER_END)
    assert (starts[0], starts[-1]) == (first, last)
    assert starts == ref.starts(segment.start, segment.end, COVER_START, COVER_END)
    assert starts[-1] + timedelta(days=29) <= date(year, 12, 31)


def test_a_thirty_calendar_day_window_ends_on_day_thirty_including_the_leap_day():
    assert ref.window_days(date(2016, 2, 1)) == (date(2016, 2, 1), date(2016, 3, 1))        # 2016 has a Feb 29: Feb 1 + 29 days = Mar 1
    assert ref.window_days(date(2015, 2, 1)) == (date(2015, 2, 1), date(2015, 3, 2))        # 2015 does not
    assert ref.in_window(date(2016, 3, 1), date(2016, 2, 1)) and not ref.in_window(date(2016, 3, 2), date(2016, 2, 1))


# ---------------------------------------------------------------------------------------------------------------------
# 2. End to end on exact dates: every start of the outer year against the oracle
# ---------------------------------------------------------------------------------------------------------------------


def fold_2016(specs, manifest=None):
    con, events = dated_world(specs)
    try:
        result = run_walkforward(con, WalkForwardRequest(manifest or baseline_manifest(), (2016,)))
        fold = result["folds"][0]
        return fold, events, ref.coverage_from_bars(con)
    finally:
        con.close()


def expected_starts_2016(coverage):
    return ref.starts(date(2016, 1, 1), date(2016, 12, 31), coverage[0], min(coverage[1], date(2016, 12, 31)))


EDGE_EVENTS = [
    (date(2016, 1, 4), "W3"),        # first session of the year (Jan 1 is a holiday)
    (date(2016, 2, 29), "W3"),       # leap day
    (date(2016, 3, 1), "W3"),
    (date(2016, 3, 2), "W3"),
    (date(2016, 3, 11), "W2"),       # Friday before US daylight saving began (Sun 13 Mar)
    (date(2016, 3, 14), "D3"),       # Monday after it
    (date(2016, 11, 4), "W25"),      # Friday before US daylight saving ended (Sun 6 Nov)
    (date(2016, 11, 7), "CHOP"),     # Monday after it: an unresolved (NO_EXIT) trade
    (date(2016, 12, 2), "W3"),       # the last admissible account start
    (date(2016, 12, 30), "W3"),      # last session of the year: in a window only when the start is Dec 1 or Dec 2
]


def test_every_outer_start_and_outcome_matches_the_oracle_across_leap_day_dst_and_year_edges():
    fold, events, coverage = fold_2016(EDGE_EVENTS)
    want_starts = expected_starts_2016(coverage)
    per_start = fold["outer"]["reference"]["per_start"]
    assert [date.fromisoformat(p["start"]) for p in per_start] == want_starts              # all and only the admissible starts, in order
    assert fold["starts"]["outer"]["count"] == len(want_starts) == 239
    assert (per_start[0]["start"], per_start[-1]["start"]) == ("2016-01-04", "2016-12-02")
    for p in per_start:
        start = date.fromisoformat(p["start"])
        inside = [e for e in events if ref.in_window(e.session, start)]
        want = oracle_account(inside, start, direction="original", exit_policy="fixed_2r", policy="fixed500")
        assert (p["outcome"], round(p["ending_pnl"], 2)) == (want["outcome"], round((want["balance"] - 5_000_000) / 100.0, 2)), p["start"]


def pnl_of(fold, start):
    return next(p for p in fold["outer"]["reference"]["per_start"] if p["start"] == start)


def test_leap_day_window_membership_with_literal_values():
    fold, _events, _cov = fold_2016(EDGE_EVENTS)
    # window of Feb 1 is Feb 1 .. Mar 1 (leap year): holds the Feb 29 and Mar 1 wins (+1,045.50 each), not Mar 2
    assert (pnl_of(fold, "2016-02-01")["outcome"], pnl_of(fold, "2016-02-01")["ending_pnl"]) == ("EXPIRED", 2091.0)
    # window of Feb 2 is Feb 2 .. Mar 2: three wins on three trading days reach the $3,000 target on the third
    assert (pnl_of(fold, "2016-02-02")["outcome"], pnl_of(fold, "2016-02-02")["ending_pnl"]) == ("PASSED", 3136.5)
    # window of Jan 29 ends Feb 27: it never sees the leap day
    assert (pnl_of(fold, "2016-01-29")["outcome"], pnl_of(fold, "2016-01-29")["ending_pnl"]) == ("EXPIRED", 0.0)


def test_year_end_window_membership_with_literal_values():
    fold, _events, _cov = fold_2016(EDGE_EVENTS)
    # Dec 30 is the 30th day of the window starting Dec 1 and the 29th of the one starting Dec 2; Nov 30 + 29 days = Dec 29, so that window
    # sees the Dec 2 win only
    assert pnl_of(fold, "2016-11-30")["ending_pnl"] == 1045.5
    assert pnl_of(fold, "2016-12-01")["ending_pnl"] == 2091.0                   # Dec 2 and Dec 30 wins
    assert pnl_of(fold, "2016-12-02")["ending_pnl"] == 2091.0
    assert max(date.fromisoformat(p["start"]) for p in fold["outer"]["reference"]["per_start"]) == date(2016, 12, 2)


def test_no_window_borrows_an_outcome_from_outside_its_own_year():
    """A big win on the last day of 2015 and the first of 2017 must not appear in any 2016 window, and 2016 starts never reach 2017."""
    specs = [(date(2015, 12, 31), "W3"), (date(2016, 6, 15), "W3"), (date(2017, 1, 3), "W3")]
    fold, _events, coverage = fold_2016(specs)
    per_start = fold["outer"]["reference"]["per_start"]
    assert {p["ending_pnl"] for p in per_start} <= {0.0, 1045.5}                    # only the 15 Jun event is ever seen
    assert all(date.fromisoformat(p["start"]) + timedelta(days=29) <= date(2016, 12, 31) for p in per_start)
    assert sum(p["ending_pnl"] > 0 for p in per_start) == sum(ref.in_window(date(2016, 6, 15), date.fromisoformat(p["start"])) for p in per_start)


# ---------------------------------------------------------------------------------------------------------------------
# 3. Account rules inside a window, with literal hand-derived values
# ---------------------------------------------------------------------------------------------------------------------


def outer_reference(specs, *, exit_name="fixed_2r", account=None, risk=None):
    manifest = baseline_manifest(exit_name=exit_name, **({"risk": risk} if risk else {}))
    if account is not None:
        from dataclasses import replace
        manifest = replace(manifest, account=account)
    fold, _events, _cov = fold_2016(specs, manifest)
    return fold["outer"]["reference"]["per_start"]


def test_minimum_trading_days_the_target_is_not_passed_on_the_second_day():
    """W3 on Mon 6 Jun and Tue 7 Jun (Fixed 3R, +1,570.50 each) leave the balance above the $3,000 target after two days; the third day decides."""
    per_start = outer_reference([(date(2016, 6, 6), "W3"), (date(2016, 6, 7), "W3"), (date(2016, 6, 8), "CHOP")], exit_name="fixed_3r")
    by = {p["start"]: p for p in per_start}
    assert (by["2016-05-09"]["outcome"], by["2016-05-09"]["ending_pnl"]) == ("EXPIRED", 3141.0)       # window ends 7 Jun: only two trading days, target met but not passed
    assert (by["2016-05-10"]["outcome"], by["2016-05-10"]["ending_pnl"]) == ("PASSED", 3138.75)       # window reaches 8 Jun: the third day (CHOP, -2.25) passes it
    assert (by["2016-06-07"]["outcome"], by["2016-06-07"]["ending_pnl"]) == ("EXPIRED", 1568.25)      # starts after the first win
    assert Counter(p["outcome"] for p in per_start)["PASSED"] == 20                                    # the 20 weekdays 10 May .. 6 Jun


def test_maximum_loss_ends_the_account_and_later_trades_are_never_taken():
    """Four stop-outs (4 x 554.50 = 2,218.00 > the $2,000 floor) fail the account on the fourth; the Friday win never rescues it."""
    specs = [(date(2016, 6, 6), "D3"), (date(2016, 6, 7), "D3"), (date(2016, 6, 8), "D3"), (date(2016, 6, 9), "D3"), (date(2016, 6, 10), "W3")]
    by = {p["start"]: p for p in outer_reference(specs)}
    assert (by["2016-06-06"]["outcome"], by["2016-06-06"]["ending_pnl"], by["2016-06-06"]["trades_taken"]) == ("FAILED", -2218.0, 4)
    assert (by["2016-05-11"]["outcome"], by["2016-05-11"]["ending_pnl"]) == ("FAILED", -2218.0)
    assert (by["2016-05-10"]["outcome"], by["2016-05-10"]["ending_pnl"]) == ("EXPIRED", -1663.5)       # window ends 8 Jun: three losses only
    assert (by["2016-06-07"]["outcome"], by["2016-06-07"]["ending_pnl"]) == ("EXPIRED", -618.0)        # three losses then the win
    assert sum(p["outcome"] == "FAILED" for p in by.values()) == 19


def test_expiry_a_window_with_too_few_trades_ends_expired_not_passed():
    by = {p["start"]: p for p in outer_reference([(date(2016, 9, 6), "W3"), (date(2016, 9, 7), "W3")])}
    assert (by["2016-09-06"]["outcome"], by["2016-09-06"]["ending_pnl"]) == ("EXPIRED", 2091.0)
    assert all(p["outcome"] == "EXPIRED" for p in by.values())
    assert sum(p["ending_pnl"] == 0.0 for p in by.values()) == len(by) - sum(ref.in_window(date(2016, 9, 6), date.fromisoformat(s)) or
                                                                              ref.in_window(date(2016, 9, 7), date.fromisoformat(s)) for s in by)


def test_every_start_is_reported_even_when_its_window_holds_no_market_event():
    per_start = outer_reference([(date(2016, 6, 15), "W3")])
    assert len(per_start) == 239 and sum(p["ending_pnl"] == 0.0 for p in per_start) > 200      # empty windows are accounts that expire flat


# ---------------------------------------------------------------------------------------------------------------------
# 4. Same-session opportunities and overlapping positions
# ---------------------------------------------------------------------------------------------------------------------

# one continuous ES series from 09:31 New York; orders at minutes 1, 2 and 5 share it (entry 5000, 40-tick stop, Fixed 2R target 5021.5)
SERIES = [(5000.0, 5006.0, 5001.0, 5004.0), (5000.0, 5006.0, 5001.0, 5004.0), (5004.0, 5033.0, 5005.0, 5032.0),
          (5004.0, 5006.0, 5001.0, 5004.0), (5000.0, 5033.0, 5001.0, 5032.0)]
ORDERS = [("S-A", 1), ("S-B", 2), ("S-C", 5)]
SESSION = date(2016, 6, 7)


def test_overlapping_positions_are_sized_before_the_open_trade_settles():
    """A (09:31) and B (09:32) both exit at 09:33; C (09:35) is ordered after they settled.

    Buffer / 3 sizing: A and B see a $2,000 buffer (1 contract each, +1,045.50); C sees $4,091 (2 contracts, +2,091.00): +4,182.00.
    Had A settled before B was sized, B would trade 2 contracts and C 3 and the total would be +6,273.00.
    """
    con = shared_series_world(SESSION, SERIES, ORDERS)
    try:
        book = TradeCache(baseline_manifest().execution).book(con, [o[0] for o in ORDERS], "original", "fixed_2r")
        a, b, c = [next(t for t in book.trades if t.setup_id == i) for i in ("S-A", "S-B", "S-C")]
        assert a.order_ts < b.order_ts < a.exit_ts == b.exit_ts < c.order_ts                 # A is still open when B is ordered
        fold = run_walkforward(con, WalkForwardRequest(baseline_manifest(risk=BUFFER_3), (2016,)))["folds"][0]
    finally:
        con.close()
    per_start = fold["outer"]["reference"]["per_start"]
    assert Counter((p["outcome"], p["ending_pnl"]) for p in per_start) == Counter({("EXPIRED", 0.0): 217, ("EXPIRED", 4182.0): 22})
    assert all((p["ending_pnl"] == 4182.0) == ref.in_window(SESSION, date.fromisoformat(p["start"])) for p in per_start)
    assert all(p["trades_taken"] == 3 for p in per_start if p["ending_pnl"] == 4182.0)


def test_one_trade_per_session_skips_the_later_opportunities_of_the_session():
    con = shared_series_world(SESSION, SERIES, ORDERS)
    try:
        account = AccountSpec(trailing_mode="static", trailing_lock_threshold_usd=None, minimum_trading_days=3, one_trade_per_session=True)
        from dataclasses import replace
        manifest = replace(baseline_manifest(risk=BUFFER_3), account=account)
        fold = run_walkforward(con, WalkForwardRequest(manifest, (2016,)))["folds"][0]
    finally:
        con.close()
    taken = [p for p in fold["outer"]["reference"]["per_start"] if p["ending_pnl"] != 0.0]
    assert len(taken) == 22 and {(p["ending_pnl"], p["trades_taken"]) for p in taken} == {(1045.5, 1)}


# ---------------------------------------------------------------------------------------------------------------------
# 5. Segment boundaries and the trades themselves
# ---------------------------------------------------------------------------------------------------------------------


def test_events_on_the_last_and_first_days_of_a_segment_belong_to_exactly_one_segment():
    specs = [(date(2012, 6, 5), "W3"), (date(2013, 12, 30), "W3"), (date(2013, 12, 31), "W3"),
             (date(2014, 1, 2), "W3"), (date(2014, 12, 30), "W3"), (date(2014, 12, 31), "W3"),
             (date(2015, 1, 2), "W3"), (date(2015, 12, 31), "W3")]
    con, _events = dated_world(specs)
    try:
        fold = run_walkforward(con, WalkForwardRequest(baseline_manifest(), (2015,)))["folds"][0]
    finally:
        con.close()
    assert fold["training"]["segment"]["end"] == "2013-12-31" and fold["inner"]["segment"] == {"start": "2014-01-01", "end": "2014-12-31"}
    assert [r["support"] for r in fold["training"]["arms"]] == [3]                       # Jun 2012, Dec 30, Dec 31 2013
    assert [r["support"] for r in fold["inner"]["deployments"]] == [3, 3, 3]            # Jan 2, Dec 30, Dec 31 2014 (three exits)
    assert fold["outer"]["reference"]["support"] == 2                                    # Jan 2 and Dec 31 2015


def test_trades_on_the_days_around_daylight_saving_carry_the_right_session_and_instant():
    specs = [(date(2016, 3, 11), "W3"), (date(2016, 3, 14), "W3"), (date(2016, 11, 4), "W3"), (date(2016, 11, 7), "CHOP")]
    con, events = dated_world(specs)
    try:
        book = TradeCache(baseline_manifest().execution).book(con, [e.setup_id for e in events], "original", "fixed_2r")
    finally:
        con.close()
    by_day = {t.session_date: t for t in book.trades}
    # 09:31 New York: 14:31 UTC in winter (EST), 13:31 UTC in summer (EDT)
    assert [by_day[date(2016, 3, 11)].order_ts.hour, by_day[date(2016, 3, 14)].order_ts.hour] == [14, 13]
    assert [by_day[date(2016, 11, 4)].order_ts.hour, by_day[date(2016, 11, 7)].order_ts.hour] == [13, 14]
    assert all(t.exit_session == t.session_date for t in book.trades)                    # every trade settles in the session it was opened in
    chop = by_day[date(2016, 11, 7)]
    assert chop.outcome_gross == "NO_EXIT" and chop.exit_ts is None                      # an unresolved position: settled at the order time


def test_missing_bars_stop_the_study_before_any_fold_even_when_the_gap_is_in_an_unselected_candidates_outer_year():
    """Documented behaviour: availability of OUTER-year bars gates the whole study (nothing is selected), but never changes what is selected."""
    con, events = abc_world()
    try:
        victim = next(e for e in events if e.level == "Thu" and e.session.year == 2015)
        con.execute("DELETE FROM bars_1m WHERE instrument = 'ES' AND CAST(ts_event AS DATE) BETWEEN ? AND ?",
                    [str(victim.session), str(victim.session + timedelta(days=1))])
        messages = []
        with pytest.raises(ValueError, match="bars are missing"):
            run_walkforward(con, WalkForwardRequest(abc_manifest(), (2015,)), progress=lambda message, pct: messages.append(message))
        assert messages == ["Resolve the frozen candidate manifest"]                      # no fold, no training, no replay
    finally:
        con.close()


def test_insufficient_account_starts_end_a_fold_as_no_selection_with_the_calendar_reason():
    con, _events = abc_world()
    try:
        fold_probe = run_walkforward(con, WalkForwardRequest(abc_manifest(), (2015,)))["folds"][0]["starts"]
        inner_only = abc_manifest(selection=SelectionRules(shortlist_size=2, min_training_support=40, min_inner_support=20,
                                                          min_starts=fold_probe["inner"]["count"] + 1, min_training_years=1))
        fold = run_walkforward(con, WalkForwardRequest(inner_only, (2015,)))["folds"][0]
        assert fold["state"] == "NO_SELECTION" and fold["frozen"] is None
        assert fold["no_selection_reason"] == f"the inner-validation segment has fewer than {fold_probe['inner']['count'] + 1} eligible account starts"
        training_too = abc_manifest(selection=SelectionRules(shortlist_size=2, min_training_support=40, min_inner_support=20,
                                                            min_starts=fold_probe["training"]["count"] + 1, min_training_years=1))
        fold = run_walkforward(con, WalkForwardRequest(training_too, (2015,)))["folds"][0]
        assert fold["no_selection_reason"] == f"the training segment has fewer than {fold_probe['training']['count'] + 1} eligible account starts"
        assert fold["training"]["arms_evaluated"] == 0                                   # nothing was replayed or simulated for training
    finally:
        con.close()
