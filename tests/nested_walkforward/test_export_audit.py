"""The independent export auditor (``scripts/audit_nested_walkforward_export.py``): clean on real study output, loud on every tamper.

The auditor imports nothing from ``src``.  Here it audits what the production engine exports for several synthetic studies (a tie, an
alias, a NO_SELECTION fold, a reference arm, several folds), then each of a series of deliberate corruptions of that JSON must be
reported under the expected category -- a quiet auditor would prove nothing.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest
from dateutil.easter import easter

from src.nested_walkforward.engine import WalkForwardRequest, run_walkforward
from src.nested_walkforward.manifest import CandidateEntry, PROVENANCE_RETROSPECTIVE, ReferenceArm, SelectionRules
from tests.nested_walkforward import audit_reference as ref
from tests.nested_walkforward import leakage_checks as lc
from tests.nested_walkforward.audit_world import abc_kind, abc_manifest, abc_world, baseline_entry, entries, tie_manifest, tie_world
from tests.nested_walkforward.world import FILLER, build_events, scripts_of
from tests.sensitivity.world import build_market

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("audit_nested_walkforward_export", ROOT / "scripts" / "audit_nested_walkforward_export.py")
auditor = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = auditor
_spec.loader.exec_module(auditor)


def export(con, years, manifest) -> dict:
    """What the API hands out: the result as strict JSON, re-read."""
    result = run_walkforward(con, WalkForwardRequest(manifest, tuple(years)))
    return json.loads(json.dumps(result, allow_nan=False))


@pytest.fixture(scope="module")
def studies():
    out = {}
    con, _events = abc_world()
    try:
        out["abc"] = export(con, (2015, 2016, 2017), abc_manifest(reference=ReferenceArm("A_tue", 0, "original", "fixed_2r")))
        out["abc_alias"] = export(con, (2015,), abc_manifest(candidates=[baseline_entry(), CandidateEntry(
            "market_es", "identical to the baseline in an all-ES world", PROVENANCE_RETROSPECTIVE, predicate_ids=("market.es",)), entries()[0]],
            directions=("original",)))
        out["no_selection"] = export(con, (2015, 2016), abc_manifest(selection=SelectionRules(
            shortlist_size=2, min_training_support=40, min_inner_support=60, min_starts=20, min_training_years=1),
            reference=ReferenceArm("A_tue", 0, "original", "fixed_2r")))
        out["empty_training"] = export(con, (2015,), abc_manifest(selection=SelectionRules(
            shortlist_size=2, min_training_support=400, min_inner_support=20, min_starts=20, min_training_years=1)))
        out["short_starts"] = export(con, (2015,), abc_manifest(selection=SelectionRules(
            shortlist_size=2, min_training_support=40, min_inner_support=20, min_starts=300, min_training_years=1)))
    finally:
        con.close()
    tie = tie_world()
    try:
        out["tie"] = export(tie, (2015, 2016), tie_manifest())
    finally:
        tie.close()
    return out


# --- the auditor's own calendar ------------------------------------------------------------------------------------------------------------

def test_the_auditors_calendar_agrees_with_dateutil_and_with_the_test_reference_for_fifty_years():
    for year in range(1995, 2046):
        assert auditor.easter_sunday(year) == easter(year)
    assert auditor.sessions_between(date(1995, 1, 1), date(2045, 12, 31)) == ref.sessions(date(1995, 1, 1), date(2045, 12, 31))


# --- clean exports ----------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["abc", "abc_alias", "no_selection", "empty_training", "short_starts", "tie"])
def test_the_auditor_finds_nothing_in_an_honest_export(studies, name):
    report = auditor.audit(studies[name])
    assert report.findings == [] and report.checks > 40, report.findings


def bar_sessions(con) -> list[date]:
    """Every session that has a bar: the independent query of the Windows audits (New York date; bars from 18:00 belong to the next session)."""
    rows = con.execute("""WITH b AS (SELECT ts_event AT TIME ZONE 'America/New_York' AS t FROM bars_1m),
        s AS (SELECT CAST(t AS DATE) + CASE WHEN EXTRACT(hour FROM t) >= 18 THEN 1 ELSE 0 END AS d FROM b) SELECT DISTINCT d FROM s ORDER BY d""").fetchall()
    return [r[0] for r in rows]


def frozen_start_days(sessions) -> list[date]:
    """The bar sessions RESTRICTED to the frozen start calendar: the primary ``--sessions`` input."""
    allowed = set(ref.sessions(min(sessions), max(sessions)))
    return [d for d in sessions if d in allowed]


def as_text(days) -> list[str]:
    return [str(d) for d in days]


def test_the_auditor_accepts_the_exact_session_lists_taken_from_the_bars():
    """The synthetic world's bars include weekend filler sessions (2016-12-31 is a bar session here), so the RAW list qualifies the coverage."""
    con, _events = abc_world()
    try:
        payload = export(con, (2015, 2016), abc_manifest())
        raw = bar_sessions(con)
    finally:
        con.close()
    frozen = frozen_start_days(raw)
    assert date(2016, 12, 31) in raw and date(2016, 12, 31) not in frozen              # a bar session the frozen calendar does not use as a start day
    assert auditor.audit(payload, as_text(frozen), as_text(raw)).findings == []
    # without --coverage-sessions the coverage is taken from the restricted list only: one session short of the engine's, a documented finding
    short = auditor.audit(payload, as_text(frozen))
    assert short.categories == {"starts"} and "2016-12-02" in short.findings[0][2]


def test_the_exact_calendar_comparison_notices_a_session_the_data_does_not_have():
    con, _events = abc_world()
    try:
        payload = export(con, (2015,), abc_manifest())
    finally:
        con.close()
    calendar = [d for d in ref.sessions(date(2011, 12, 31), date(2017, 12, 31)) if d != date(2015, 6, 17)]
    assert "starts" in auditor.audit(payload, [str(d) for d in calendar]).categories


def test_the_checks_cover_the_no_selection_precedence(studies):
    reasons = {studies[n]["folds"][0]["no_selection_reason"] for n in ("no_selection", "empty_training", "short_starts")}
    assert len(reasons) == 3                                                          # the three documented precedence branches were all exercised


# --- every tamper is reported ----------------------------------------------------------------------------------------------------------------

def tamper(studies, name, mutate, year_index=0):
    payload = copy.deepcopy(studies[name])
    mutate(payload, payload["folds"][year_index])
    return auditor.audit(payload)


def set_path(fold, path, value):
    node = fold
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value


TAMPERS = [
    ("the shortlist order is swapped", "abc", lambda p, f: f["training"].__setitem__("shortlist", f["training"]["shortlist"][::-1]), {"ranking"}),
    ("a training arm gains a pass", "abc", lambda p, f: f["training"]["arms"][0].__setitem__("passed", f["training"]["arms"][0]["passed"] + 1), {"digest", "consistency"}),
    ("two arms exchange ranks", "abc", lambda p, f: (f["training"]["arms"][0].__setitem__("rank", 2), f["training"]["arms"][1].__setitem__("rank", 1)), {"ranking"}),
    ("the frozen exit policy is changed", "abc", lambda p, f: f["frozen"].__setitem__("exit_policy", "fixed_2r"), {"leakage", "rule", "digest"}),
    ("inner validation names a different winner", "abc", lambda p, f: f["inner"].__setitem__("selected", {"candidate_key": f["inner"]["deployments"][-1]["candidate_key"], "exit_policy": "fixed_2r"}), {"ranking"}),
    ("an unshortlisted candidate appears in inner validation", "abc", lambda p, f: f["inner"]["deployments"][0].__setitem__("candidate_key", "WFC-0000000000000000"), {"leakage", "rule"}),
    ("the selection digest is replaced", "abc", lambda p, f: f.__setitem__("selection_digest", "0" * 64), {"digest", "identity"}),
    ("the study id is replaced", "abc", lambda p, f: p.__setitem__("study_id", "WFN-" + "0" * 20), {"identity"}),
    ("an outer start is moved by one day", "abc", lambda p, f: f["outer"]["reference"]["per_start"][10].__setitem__("start", (date.fromisoformat(f["outer"]["reference"]["per_start"][10]["start"]) + timedelta(days=1)).isoformat()), {"starts"}),
    ("an extra start whose window ends in the next year is appended", "abc",
     lambda p, f: f["outer"]["reference"]["per_start"].append({**f["outer"]["reference"]["per_start"][-1], "start": f"{f['test_year']}-12-15"}), {"leakage", "starts"}),
    ("a start is dropped", "abc", lambda p, f: f["outer"]["reference"]["per_start"].pop(5), {"starts"}),
    ("an account outcome is flipped without the counts", "abc", lambda p, f: f["outer"]["test"]["per_start"][3].__setitem__("outcome", "PASSED" if f["outer"]["test"]["per_start"][3]["outcome"] != "PASSED" else "FAILED"), {"score"}),
    ("the mean ending P&L is inflated", "abc", lambda p, f: f["outer"]["test"].__setitem__("mean_ending_pnl", f["outer"]["test"]["mean_ending_pnl"] + 100.0), {"score"}),
    ("trades taken is changed", "abc", lambda p, f: f["outer"]["test"].__setitem__("trades_taken", f["outer"]["test"]["trades_taken"] + 1), {"score"}),
    ("training is extended into the inner year", "abc", lambda p, f: f["training"]["segment"].__setitem__("end", f["inner"]["segment"]["end"]), {"geometry", "identity", "digest"}),
    ("the cut-off is moved into the outer year", "abc", lambda p, f: f.__setitem__("selection_cutoff", f["outer"]["segment"]["end"]), {"geometry"}),
    ("the fold id is replaced", "abc", lambda p, f: f.__setitem__("fold_id", "FOLD-000000000000"), {"identity"}),
    ("a NO_SELECTION fold gains a frozen choice", "no_selection", lambda p, f: f.__setitem__("frozen", {"candidate_key": "WFC-x", "exit_policy": "fixed_2r", "target_r": 2.0}), {"rule", "digest"}),
    ("a NO_SELECTION fold is relabelled COMPLETE", "no_selection", lambda p, f: f.__setitem__("state", "COMPLETE"), {"rule"}),
    ("the NO_SELECTION reason is rewritten", "empty_training", lambda p, f: f.__setitem__("no_selection_reason", "no inner-validation deployment met the support floors"), {"rule"}),
    ("an alias is pointed at a different keeper", "abc_alias", lambda p, f: next(a for a in f["training"]["arms"] if a["alias_of"]).__setitem__("alias_of", next(a for a in f["training"]["arms"] if a["support"] != next(b for b in f["training"]["arms"] if b["alias_of"])["support"])["candidate_key"]), {"rule"}),
    ("an alias flag is erased", "abc_alias", lambda p, f: next(a for a in f["training"]["arms"] if a["alias_of"]).__setitem__("alias_of", None), {"rule", "ranking"}),
    ("the pooled passes are inflated", "abc", lambda p, f: p["aggregate"]["selected_pooled_outer"]["counts"].__setitem__("PASSED", p["aggregate"]["selected_pooled_outer"]["counts"]["PASSED"] + 5), {"aggregate"}),
    ("the identity forgets a fold", "abc", lambda p, f: p["identity"]["folds"].pop(), {"identity"}),
    ("a floor is silently lowered", "no_selection", lambda p, f: p["manifest"]["selection"].__setitem__("min_inner_support", 1), {"rule", "ranking"}),
]


@pytest.mark.parametrize("label, name, mutate, expected", TAMPERS, ids=[t[0] for t in TAMPERS])
def test_every_deliberate_corruption_of_an_export_is_reported(studies, label, name, mutate, expected):
    report = tamper(studies, name, mutate)
    assert report.findings, f"nothing reported for: {label}"
    assert report.categories & expected, f"{label}: reported {sorted(report.categories)}, expected one of {sorted(expected)}"


def test_a_malformed_export_is_a_finding_not_a_crash():
    report = auditor.audit({"folds": []})
    assert "structure" in report.categories


def test_the_command_line_exit_codes(tmp_path, studies, capsys):
    good = tmp_path / "good.json"
    good.write_text(json.dumps(studies["abc"]))
    assert auditor.main([str(good), "--quiet"]) == 0
    bad_payload = copy.deepcopy(studies["abc"])
    bad_payload["folds"][0]["selection_digest"] = "f" * 64
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(bad_payload))
    assert auditor.main([str(bad)]) == 1
    assert "[digest]" in capsys.readouterr().out
    assert auditor.main([str(tmp_path / "missing.json")]) == 2


# --- the supplied session list and the bar-coverage cut (G13) ---------------------------------------------------------------------------------
#
# The engine hands a segment the coverage ``min(segment end, last bar session on or before it)`` and admits a start only if its whole
# 30-calendar-day window ends on or before that date.  The auditor derives the same expected list from the supplied bar sessions
# alone.  The tests below build start lists whose bookkeeping (count, SHA-256, tallies) is internally CONSISTENT, so that only the
# comparison with the supplied session list can object: a forger who keeps the books straight is the case that matters.

SESSIONS_2016 = ref.sessions(date(2015, 11, 1), date(2016, 12, 30))                # 2016-12-31 is a Saturday: the last bar session is the 30th
SEGMENT_2016 = ("2016-01-01", "2016-12-31")


def honest_2016() -> list[date]:
    return [d for d in SESSIONS_2016 if date(2016, 1, 1) <= d <= date(2016, 12, 1)]


def start_audit(starts, *, sessions=SESSIONS_2016, coverage=None, segment=SEGMENT_2016):
    """Audit ONE per-start block that lists ``starts`` with consistent bookkeeping, against the supplied session lists."""
    rows = [{"start": str(d), "outcome": "FAILED", "ending_pnl": -1500.0, "trades_taken": 3, "max_drawdown": 2000.0} for d in starts]
    n = len(rows)
    block = {"per_start": rows, "evaluations": n, "counts": {"PASSED": 0, "FAILED": n, "EXPIRED": 0}, "mean_ending_pnl": -1500.0, "trades_taken": 3 * n,
             "pass_pct": 0.0}
    recorded = {"count": n, "sha256": auditor.digest([str(d) for d in starts])}
    report = auditor.Report()
    auditor._per_start(block, {"start": segment[0], "end": segment[1]}, recorded, None if sessions is None else sorted(set(sessions)), "synthetic", report,
                       None if coverage is None else sorted(set(coverage)))
    return report


def clipped_world(last_filler: str, *, drop_bar: str | None = None, drop_events_on: date | None = None):
    """The A/B/C world with its daily filler bars ending at ``last_filler`` 23:00 UTC (the next session), optionally one filler bar removed
    and optionally the (weekly) event of one session day removed, so that this session has no bar at all."""
    events = [e for e in build_events(abc_kind()) if e.session != drop_events_on]
    con = build_market(scripts_of(events), filler=(FILLER[0], last_filler))
    if drop_bar:
        con.execute(f"DELETE FROM bars_1m WHERE instrument = 'NQ' AND ts_event = TIMESTAMPTZ '{drop_bar}'")
    return con


@pytest.fixture(scope="module")
def weekend_end():
    """Fold years 2015 and 2016 where the bars end on Friday 2016-12-30 and 2016-12-31 is a Saturday without bars."""
    con = clipped_world("2016-12-29")
    try:
        payload = export(con, (2015, 2016), abc_manifest(reference=ReferenceArm("A_tue", 0, "original", "fixed_2r")))
        raw = bar_sessions(con)
    finally:
        con.close()
    return payload, raw


# A. weekend segment end ------------------------------------------------------------------------------------------------------------------------

def test_a_segment_that_ends_on_a_saturday_stops_its_starts_at_the_last_bar_session(weekend_end):
    payload, raw = weekend_end
    fold = next(f for f in payload["folds"] if f["test_year"] == 2016)
    assert date(2016, 12, 31).weekday() == 5 and max(d for d in raw if d <= date(2016, 12, 31)) == date(2016, 12, 30)
    assert {fold["outer"][arm]["per_start"][-1]["start"] for arm in ("test", "reference")} == {"2016-12-01"}      # not 2016-12-02: that window ends on 2016-12-31
    frozen = frozen_start_days(raw)
    assert auditor.audit(payload, as_text(frozen), as_text(raw)).findings == []
    assert auditor.audit(payload, as_text(frozen)).findings == []                      # here the restricted list reaches the same last session
    assert auditor.expected_starts(frozen, date(2016, 1, 1), date(2016, 12, 31))[0][-1] == date(2016, 12, 1)


def test_an_export_that_also_started_on_december_second_is_rejected_by_the_session_comparison(weekend_end):
    payload, raw = weekend_end
    forged = copy.deepcopy(payload)
    fold = next(f for f in forged["folds"] if f["test_year"] == 2016)
    for arm in ("test", "reference"):
        fold["outer"][arm]["per_start"].append({**fold["outer"][arm]["per_start"][-1], "start": "2016-12-02"})
    assert "starts" in auditor.audit(forged, as_text(frozen_start_days(raw)), as_text(raw)).categories


# B. the year's last calendar session has no bars ------------------------------------------------------------------------------------------------

def test_a_year_end_session_without_bars_stops_the_starts_at_the_previous_session():
    con = clipped_world(FILLER[1], drop_bar="2015-12-30 23:00:00+00", drop_events_on=date(2015, 12, 31))    # no filler bar and no event on the Thursday session
    try:
        payload = export(con, (2015,), abc_manifest(reference=ReferenceArm("A_tue", 0, "original", "fixed_2r")))
        raw = bar_sessions(con)
    finally:
        con.close()
    assert date(2015, 12, 31).weekday() == 3 and date(2015, 12, 31) not in raw and date(2015, 12, 30) in raw
    assert {payload["folds"][0]["outer"][arm]["per_start"][-1]["start"] for arm in ("test", "reference")} == {"2015-12-01"}
    frozen = frozen_start_days(raw)
    assert auditor.audit(payload, as_text(frozen), as_text(raw)).findings == []
    claimed = sorted(set(frozen) | {date(2015, 12, 31)})                               # a session list that claims bars the data does not have
    assert "starts" in auditor.audit(payload, as_text(claimed)).categories


def test_2014_12_31_absent_from_the_bars_gives_december_first_as_the_last_start():
    sessions = [d for d in ref.sessions(date(2014, 10, 1), date(2014, 12, 30))]        # the real data: the last 2014 bar session is the 30th
    starts, end = auditor.expected_starts(sessions, date(2014, 1, 1), date(2014, 12, 31))
    assert end == date(2014, 12, 30) and starts[-1] == date(2014, 12, 1)


# C. a normal segment end keeps the normal behaviour ---------------------------------------------------------------------------------------------

def test_a_segment_that_ends_on_a_trading_session_keeps_the_normal_last_start():
    con, _events = abc_world()
    try:
        payload = export(con, (2015,), abc_manifest(reference=ReferenceArm("A_tue", 0, "original", "fixed_2r")))
        raw = bar_sessions(con)
    finally:
        con.close()
    assert date(2015, 12, 31).weekday() == 3 and date(2015, 12, 31) in raw
    assert payload["folds"][0]["outer"]["reference"]["per_start"][-1]["start"] == "2015-12-02"
    assert auditor.audit(payload, as_text(frozen_start_days(raw)), as_text(raw)).findings == []
    starts, end = auditor.expected_starts(ref.sessions(date(2014, 11, 1), date(2015, 12, 31)), date(2015, 1, 1), date(2015, 12, 31))
    assert end == date(2015, 12, 31) and starts[-1] == date(2015, 12, 2)


# D. leap year ---------------------------------------------------------------------------------------------------------------------------------

def test_february_29_and_the_thirty_calendar_day_window():
    every_day = [date(2016, 1, 1) + timedelta(days=i) for i in range(120)]
    starts, end = auditor.expected_starts(every_day, date(2016, 1, 1), date(2016, 2, 29))
    assert end == date(2016, 2, 29) and starts[-1] == date(2016, 1, 31)                 # [Jan 31, Feb 29] is exactly 30 calendar days in a leap year
    plain = [date(2015, 1, 1) + timedelta(days=i) for i in range(120)]
    starts, end = auditor.expected_starts(plain, date(2015, 1, 1), date(2015, 2, 28))
    assert end == date(2015, 2, 28) and starts[-1] == date(2015, 1, 30)                 # [Jan 30, Feb 28] in a common year
    weekdays = [d for d in every_day if d.weekday() < 5]
    starts, end = auditor.expected_starts(weekdays, date(2016, 1, 1), date(2016, 2, 29))
    assert starts[-1] == date(2016, 1, 29)                                              # Jan 31 is a Sunday: the last SESSION start is Friday the 29th
    assert date(2016, 2, 1) not in starts                                               # a Monday start would end on Mar 1, outside the segment


# E-H. missing, extra, repeated and mis-ordered starts, with straight books ----------------------------------------------------------------------

def test_the_honest_2016_list_passes_and_ends_on_december_first():
    assert start_audit(honest_2016()).findings == [] and honest_2016()[-1] == date(2016, 12, 1)


@pytest.mark.parametrize("where, index", [("first", 0), ("middle", 120), ("last", -1)])
def test_a_missing_required_start_is_rejected_even_with_consistent_bookkeeping(where, index):
    starts = honest_2016()
    del starts[index]
    assert "starts" in start_audit(starts).categories
    if where != "middle":                                                               # a hole at either end is invisible without the exact list
        assert start_audit(starts, sessions=None).findings == []


def test_the_december_second_start_the_engine_excludes_is_rejected():
    starts = honest_2016() + [date(2016, 12, 2)]
    report = start_audit(starts)
    assert "starts" in report.categories and "2016-12-02" in report.findings[0][2]
    assert start_audit(starts, sessions=None).findings == []                            # its window ends on 2016-12-31, inside the segment: only coverage objects


@pytest.mark.parametrize("extra", [date(2016, 3, 25), date(2016, 7, 2)], ids=["good friday", "saturday"])
def test_a_start_on_a_closed_or_non_session_day_is_rejected(extra):
    assert "starts" in start_audit(sorted(honest_2016() + [extra])).categories


def test_a_duplicated_start_is_rejected():
    starts = honest_2016()
    starts.insert(5, starts[5])
    assert "starts" in start_audit(starts).categories


def test_unordered_starts_are_rejected():
    starts = honest_2016()
    starts[3], starts[40] = starts[40], starts[3]
    assert "starts" in start_audit(starts).categories


# I. Good Friday ---------------------------------------------------------------------------------------------------------------------------------

def test_the_raw_list_that_holds_a_good_friday_is_disclosed_and_the_frozen_list_passes():
    segment = ("2015-01-01", "2015-12-31")
    frozen = ref.sessions(date(2014, 11, 1), date(2015, 12, 31))                         # Good Friday 2015-04-03 is not a start day of the frozen calendar
    raw = sorted(set(frozen) | {date(2015, 4, 3)})                                       # ...but the bars hold a partial session that day
    honest = [d for d in frozen if date(2015, 1, 1) <= d <= date(2015, 12, 2)]
    assert start_audit(honest, sessions=frozen, segment=segment).findings == []
    assert start_audit(honest, sessions=frozen, coverage=raw, segment=segment).findings == []
    report = start_audit(honest, sessions=raw, segment=segment)
    assert "starts" in report.categories and "2015-04-03" in report.findings[0][2]       # disclosed, never absorbed


# J. empty and partial coverage ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("label, sessions", [
    ("no sessions at all", []),
    ("sessions that all end before the segment", ref.sessions(date(2015, 1, 1), date(2015, 12, 31))),
    ("sessions that all begin after the segment", ref.sessions(date(2017, 1, 2), date(2017, 3, 1)))])
def test_empty_coverage_is_a_finding_and_never_permission_to_accept_starts(label, sessions):
    for starts in (honest_2016(), []):
        report = start_audit(starts, sessions=sessions)
        assert "starts" in report.categories and "coverage is empty" in report.findings[0][2], label


def test_a_valid_shorter_coverage_is_not_an_empty_one():
    shorter = ref.sessions(date(2015, 11, 1), date(2016, 6, 30))                         # data that stops mid-segment
    expected = [d for d in shorter if date(2016, 1, 1) <= d <= date(2016, 6, 1)]
    assert start_audit(expected, sessions=shorter).findings == []
    report = start_audit(honest_2016(), sessions=shorter)                                # half a year of data does not admit a full year of starts
    assert "starts" in report.categories and "coverage is empty" not in report.findings[0][2]


# K. starts built with another coverage endpoint -------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("coverage_end", [date(2016, 11, 30), date(2016, 12, 23), date(2016, 12, 31)])
def test_starts_generated_with_a_different_effective_coverage_endpoint_are_detected(coverage_end):
    forged = [d for d in ref.sessions(date(2015, 11, 1), date(2016, 12, 31)) if date(2016, 1, 1) <= d <= coverage_end - timedelta(days=29)]
    assert forged != honest_2016()
    assert "starts" in start_audit(forged).categories


def test_coverage_comes_from_the_supplied_sessions_never_from_the_exported_starts():
    """A list that stops early cannot lower the bar for itself: the data reach decides, not the maximum exported start."""
    early = [d for d in honest_2016() if d <= date(2016, 9, 1)]
    assert "starts" in start_audit(early).categories
    assert auditor.expected_starts(SESSIONS_2016, date(2016, 1, 1), date(2016, 12, 31))[1] == date(2016, 12, 30)


# the optional coverage list ---------------------------------------------------------------------------------------------------------------------

def test_a_raw_bar_session_beyond_the_restricted_list_moves_the_coverage_only_when_it_is_supplied():
    """2021-12-31 is a Friday with bars that the frozen calendar does not use as a start day (New Year's Day observed)."""
    frozen = [d for d in ref.sessions(date(2021, 10, 1), date(2021, 12, 31))]
    raw = sorted(set(frozen) | {date(2021, 12, 31)})
    assert date(2021, 12, 31) not in frozen
    assert auditor.expected_starts(frozen, date(2021, 1, 1), date(2021, 12, 31), raw)[0][-1] == date(2021, 12, 2)
    assert auditor.expected_starts(frozen, date(2021, 1, 1), date(2021, 12, 31))[0][-1] == date(2021, 12, 1)       # default: from the restricted list
    engine_like = [d for d in frozen if d <= date(2021, 12, 2)]
    assert start_audit(engine_like, sessions=frozen, coverage=raw, segment=("2021-01-01", "2021-12-31")).findings == []


def test_a_coverage_list_without_a_session_list_is_a_finding():
    con, _events = abc_world()
    try:
        payload = export(con, (2015,), abc_manifest())
    finally:
        con.close()
    assert "starts" in auditor.audit(payload, None, ["2015-12-31"]).categories


def test_the_command_line_takes_the_two_lists(tmp_path, weekend_end, capsys):
    payload, raw = weekend_end
    files = {name: tmp_path / name for name in ("export.json", "frozen.json", "raw.json")}
    files["export.json"].write_text(json.dumps(payload))
    files["frozen.json"].write_text(json.dumps(as_text(frozen_start_days(raw))))
    files["raw.json"].write_text(json.dumps(as_text(raw)))
    assert auditor.main([str(files["export.json"]), "--sessions", str(files["frozen.json"]), "--coverage-sessions", str(files["raw.json"]), "--quiet"]) == 0
    assert auditor.main([str(files["export.json"]), "--sessions", str(files["raw.json"])]) == 1               # the raw list as the start days: weekends are not start days
    assert "[starts]" in capsys.readouterr().out
    assert auditor.main([str(files["export.json"]), "--sessions", str(tmp_path / "absent.json")]) == 2
