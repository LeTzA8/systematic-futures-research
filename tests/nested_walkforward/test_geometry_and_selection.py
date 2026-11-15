"""Fold geometry, boundary containment, the lexicographic selection rule and manifest identity (all pure; no database)."""

from __future__ import annotations

import itertools
import random
from datetime import date, timedelta

import pytest

from src.nested_walkforward.folds import (
    FoldError,
    Segment,
    build_fold,
    build_schedule,
    complete_years,
    eligible_test_years,
    segment_starts,
    starts_digest,
    year_complete,
)
from src.nested_walkforward.manifest import (
    MAX_CANDIDATES,
    CandidateEntry,
    Manifest,
    ManifestError,
    PROVENANCE_PREDEFINED,
    RiskEntry,
    SelectionRules,
    reference_manifest,
)
from src.nested_walkforward.selection import ArmMetrics, dedupe_aliases, select_deployment, shortlist

COVER_START, COVER_END = date(2010, 6, 1), date(2026, 7, 10)


# --- fold geometry --------------------------------------------------------------------------------------------------------------

def test_the_documented_default_schedule_is_exactly_the_requested_table():
    years = eligible_test_years(COVER_START, COVER_END, 3)
    assert years[0] == 2015 and years[-1] == 2025 and 2026 not in years          # 2026 is incomplete: never a fold
    fold = build_fold(2019, COVER_START, COVER_END, 3)
    assert (fold.training.start, fold.training.end) == (date(2010, 6, 1), date(2017, 12, 31))
    assert (fold.inner.start, fold.inner.end) == (date(2018, 1, 1), date(2018, 12, 31))
    assert (fold.outer.start, fold.outer.end) == (date(2019, 1, 1), date(2019, 12, 31))
    assert fold.selection_cutoff == date(2018, 12, 31)


def test_first_partial_year_belongs_to_training_and_cannot_be_a_test_year():
    assert not year_complete(2010, COVER_START, COVER_END)                       # coverage starts in June
    assert 2010 not in complete_years(COVER_START, COVER_END)
    fold = build_fold(2015, COVER_START, COVER_END, 3)
    assert fold.training.start == COVER_START                                    # the partial year trains
    with pytest.raises(FoldError):
        build_fold(2013, COVER_START, COVER_END, 3)                              # too little training history
    with pytest.raises(FoldError):
        build_fold(2026, COVER_START, COVER_END, 3)                              # the incomplete final year


def test_later_folds_expand_the_training_window_and_segments_are_contiguous():
    folds = build_schedule([2021, 2019, 2020], COVER_START, COVER_END, 3)         # sorted regardless of how they were named
    assert [f.test_year for f in folds] == [2019, 2020, 2021]
    for earlier, later in zip(folds, folds[1:]):
        assert later.training.start == earlier.training.start
        assert later.training.end == earlier.training.end.replace(year=earlier.training.end.year + 1)
    for fold in folds:
        assert fold.training.end + timedelta(days=1) == fold.inner.start
        assert fold.inner.end + timedelta(days=1) == fold.outer.start
        assert fold.training.half_open()[1] == fold.inner.half_open()[0]          # half-open intervals tile exactly


def test_a_full_schedule_is_never_started_implicitly():
    with pytest.raises(FoldError, match="at least one test year"):
        build_schedule([], COVER_START, COVER_END, 3)
    with pytest.raises(FoldError, match="unique"):
        build_schedule([2019, 2019], COVER_START, COVER_END, 3)
    with pytest.raises(FoldError, match="at most"):
        build_schedule(list(range(2012, 2025)), COVER_START, COVER_END, 1)


def test_account_windows_never_cross_a_segment_boundary_with_exact_boundary_starts():
    fold = build_fold(2019, COVER_START, COVER_END, 3)
    for segment in fold.segments():
        starts = segment_starts(segment, COVER_START, min(COVER_END, segment.end))
        assert starts and all(segment.window_fits(s) for s in starts)
        assert all(s + timedelta(days=29) <= segment.end for s in starts)            # independent arithmetic
        assert all(segment.start <= s for s in starts)
    # exact boundary: the outer year's window starting on Mon 2019-12-02 ends on Dec 31 itself and fits; Dec 3 would reach Jan 1
    outer = fold.outer
    last_fit = outer.end - timedelta(days=29)
    starts = segment_starts(outer, COVER_START, COVER_END)
    assert last_fit == date(2019, 12, 2) and last_fit in starts
    assert outer.window_fits(last_fit) and not outer.window_fits(last_fit + timedelta(days=1))
    assert date(2019, 12, 3) not in starts and max(starts) == last_fit
    # when the exact boundary day is not a session (Sunday 2018-12-02) the previous session start is the last, and still fits
    inner_starts = segment_starts(fold.inner, COVER_START, COVER_END)
    assert date(2018, 12, 2) not in inner_starts and max(inner_starts) == date(2018, 11, 30)
    assert fold.inner.window_fits(max(inner_starts)) and not fold.inner.window_fits(date(2018, 12, 3))
    assert not fold.inner.window_fits(fold.inner.start - timedelta(days=1))         # one day early belongs to the training segment


def test_start_lists_are_content_addressed():
    a = [date(2019, 1, 2), date(2019, 1, 3)]
    assert starts_digest(a) == starts_digest(list(a)) != starts_digest(a[::-1])


# --- selection rules ----------------------------------------------------------------------------------------------------------------

def arm(key, passed, failed=0, mean=0.0, support=200, *, exit_policy="fixed_2r", risk="RP-a", direction="original", digest="m", rank=0, n=100):
    return ArmMetrics(key, f"SD-{key}", risk, direction, support, n, passed, failed, n - passed - failed, mean, exit_policy, digest, rank)


def test_rank_is_pass_then_failures_then_pnl_then_support_then_key():
    arms = [arm("C", 10, 5, 100.0, 300, digest="c"), arm("B", 10, 5, 100.0, 300, digest="b"), arm("A", 12, 9, -50.0, 50, digest="a"),
            arm("D", 10, 4, -999.0, 10, digest="d"), arm("E", 10, 5, 101.0, 10, digest="e")]
    ranked = shortlist(arms, size=5, min_support=1, min_starts=1)["ranked"]
    assert ranked == ["A", "D", "E", "B", "C"]        # more passes; fewer fails; higher P&L; (B, C tie on all three) key order


def test_selection_is_independent_of_the_order_arms_arrive_in():
    arms = [arm(f"K{i}", 5 + i % 3, i % 4, float(i % 5), 100 + i, digest=f"m{i}") for i in range(12)]
    expected = shortlist(arms, size=2, min_support=1, min_starts=1)
    for _ in range(25):
        shuffled = arms[:]
        random.Random(_).shuffle(shuffled)
        assert shortlist(shuffled, size=2, min_support=1, min_starts=1)["shortlist"] == expected["shortlist"]
        assert shortlist(shuffled, size=2, min_support=1, min_starts=1)["ranked"] == expected["ranked"]


def test_duplicate_opportunity_arms_are_one_hypothesis_and_the_smallest_key_survives():
    twins = [arm("Z", 9, digest="same"), arm("A", 9, digest="same"), arm("M", 9, digest="other"), arm("Q", 9, digest="same", risk="RP-b")]
    assert dedupe_aliases(twins) == {"Z": "A"}                               # different risk policy is a different arm
    result = shortlist(twins, size=3, min_support=1, min_starts=1)
    assert {r["candidate_key"]: r["alias_of"] for r in result["arms"]}["Z"] == "A"
    assert "Z" not in result["ranked"] and "A" in result["ranked"]


def test_floors_make_arms_ineligible_and_an_empty_stage_is_no_selection_not_a_fallback():
    result = shortlist([arm("A", 50, support=10), arm("B", 40, support=99)], size=2, min_support=100, min_starts=20)
    assert result["shortlist"] == [] and result["eligible"] == 0
    assert all(not r["eligible"] and "fewer than 100" in r["ineligible_reason"] for r in result["arms"])
    short_history = shortlist([arm("A", 5, n=19)], size=2, min_support=1, min_starts=20)
    assert short_history["shortlist"] == [] and "fewer than 20 eligible account starts" in short_history["arms"][0]["ineligible_reason"]
    nothing = select_deployment([arm("A", 5, support=3)], min_support=30, min_starts=20)
    assert nothing["selected"] is None


def test_deployment_tiebreak_goes_to_training_rank_then_the_fixed_exit_order_then_the_key():
    same = dict(passed=7, failed=1, mean=10.0)
    tied = [arm("B", **same, exit_policy="managed_3r", rank=1), arm("B", **same, exit_policy="fixed_3r", rank=1),
            arm("A", **same, exit_policy="fixed_2r", rank=2)]
    chosen = select_deployment(tied, min_support=1, min_starts=1)
    assert chosen["selected"] == {"candidate_key": "B", "exit_policy": "fixed_3r"}          # training rank 1 beats 2; fixed_3r before managed
    assert [t["separated_by"] for t in chosen["tie_trace"]][0] == "exit policy order"
    better = select_deployment([*tied, arm("A", 8, 1, 10.0, exit_policy="fixed_2r", rank=2)], min_support=1, min_starts=1)
    assert better["selected"] == {"candidate_key": "A", "exit_policy": "fixed_2r"}          # passes outrank every tie-break


# --- manifest ----------------------------------------------------------------------------------------------------------------------

def entry(key, ids, why="why"):
    return CandidateEntry(key, why, PROVENANCE_PREDEFINED, predicate_ids=tuple(ids))


def manifest(candidates, risks=None, **kw):
    risks = risks or (RiskEntry("fixed", {"risk_usd": 300.0}, "r"),)
    return Manifest(name="t", candidates=tuple(candidates), risk_policies=tuple(risks), **kw)


def test_the_default_manifest_is_the_bounded_24_arm_6_deployment_design_with_a_written_reason_per_candidate():
    m = reference_manifest()
    assert (len(m.candidates), len(m.risk_policies), m.arms, m.inner_deployments) == (6, 2, 24, 6)
    assert all(c.rationale and c.provenance for c in m.candidates)
    assert m.candidates[0].provenance == PROVENANCE_PREDEFINED and all(c.provenance == "retrospective" for c in m.candidates[1:])
    assert "first-listed" in m.candidates[1].rationale.lower() and "retrospective exposure" in m.candidates[1].rationale.lower()
    assert len({r.key for r in m.resolve()}) == 24


def test_manifest_identity_is_semantic_not_order_names_or_prose():
    base = [entry("a", ["weekday.tue"]), entry("b", ["weekday.wed"]), entry("c", [])]
    risks = (RiskEntry("fixed", {"risk_usd": 300.0}, "x"), RiskEntry("buffer_divisor", {"divisor": 3.0, "floor_usd": 300.0}, "y"))
    first = manifest(base, risks)
    for perm in itertools.permutations(base):
        for r in (risks, risks[::-1]):
            assert manifest(perm, r).manifest_id() == first.manifest_id()
    renamed = [entry("zz", ["weekday.tue"], "other prose"), entry("yy", ["weekday.wed"]), entry("xx", [])]
    assert manifest(renamed, risks).manifest_id() == first.manifest_id()
    assert manifest(base[:2], risks).manifest_id() != first.manifest_id()
    assert manifest(base, risks, selection=SelectionRules(min_training_support=101)).manifest_id() != first.manifest_id()


def test_manifest_bounds_and_strictness():
    many = [entry(f"c{i}", []) for i in range(MAX_CANDIDATES + 1)]
    with pytest.raises(ManifestError, match="1 to 6 candidates"):
        manifest(many)
    with pytest.raises(ManifestError, match="risk policies"):
        manifest([entry("a", [])], [RiskEntry("fixed", {"risk_usd": v}, "r") for v in (100.0, 200.0, 300.0)])
    with pytest.raises(ManifestError, match="rationale"):
        CandidateEntry("a", " ", PROVENANCE_PREDEFINED, predicate_ids=())
    with pytest.raises(ManifestError, match="exactly one"):
        CandidateEntry("a", "why", PROVENANCE_PREDEFINED)
    with pytest.raises(ManifestError, match="unique"):
        manifest([entry("a", []), entry("a", ["weekday.wed"])])
    with pytest.raises(ManifestError, match="SelectionRules|shortlist"):
        SelectionRules(shortlist_size=3)
    with pytest.raises(ManifestError, match="Unknown"):
        Manifest.from_payload({**reference_manifest().to_dict(), "optimise": True})
    with pytest.raises(ManifestError, match="same SetupDefinition"):
        manifest([entry("a", ["weekday.wed"]), entry("b", ["weekday.wed"])]).resolve()
    with pytest.raises(ManifestError):
        manifest([entry("a", ["weekday.tue", "weekday.wed"])]).resolve()             # a contradiction is refused, never searched


def test_manifest_round_trips_through_its_own_payload():
    m = reference_manifest()
    again = Manifest.from_payload(m.to_dict())
    assert again.manifest_id() == m.manifest_id() and again.to_dict() == m.to_dict()
