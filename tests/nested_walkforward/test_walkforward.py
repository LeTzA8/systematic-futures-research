"""Nested walk-forward over a controlled multi-year synthetic world: oracle agreement, chronology, leakage and mutation.

Regimes (kinds are defined in ``world.py``): Tuesday longs win through 2014 and lose (D3) in 2015-2016, Wednesday longs lose from 2013
(so Wednesday reverse wins), Thursday shorts vary.  Every number compared below is produced by an independent integer-cent oracle.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from itertools import permutations

import pytest

from src.nested_walkforward import engine as wf_engine
from src.nested_walkforward.books import TradeCache, trade_signature
from src.nested_walkforward.engine import (
    STATE_COMPLETE,
    STATE_NO_SELECTION,
    WalkForwardCancelled,
    WalkForwardRequest,
    plan_walkforward,
    run_walkforward,
)
from src.nested_walkforward.folds import Segment, segment_starts, session_coverage
from src.nested_walkforward.manifest import (
    PROVENANCE_PREDEFINED,
    PROVENANCE_RETROSPECTIVE,
    AccountSpec,
    CandidateEntry,
    EXIT_POLICIES,
    Manifest,
    ReferenceArm,
    RiskEntry,
    SelectionRules,
)
from src.research import research_v2_predicates as registry
from src.research.risk_policies import RiskPolicyDefinition
from tests.nested_walkforward.world import build_events, build_world, oracle_arm

KINDS = {
    "Tue": {2012: "W3", 2013: "W3", 2014: "W3", 2015: "D3", 2016: "D3", 2017: "W2"},
    "Wed": {2012: "W3", 2013: "D3", 2014: "CHOP", 2015: "D3", 2016: "D3", 2017: "W3"},
    "Thu": {2012: "CHOP", 2013: "W25", 2014: "W2", 2015: "CHOP", 2016: "D3", 2017: "W3"},
}


def base_kind(year, level, n):
    return KINDS[level][year]


def entries():
    return [CandidateEntry("baseline_all", "baseline", PROVENANCE_PREDEFINED, predicate_ids=()),
            CandidateEntry("weekday_tue", "tue", PROVENANCE_RETROSPECTIVE, predicate_ids=("weekday.tue",)),
            CandidateEntry("weekday_wed", "wed", PROVENANCE_RETROSPECTIVE, predicate_ids=("weekday.wed",)),
            CandidateEntry("direction_bullish", "bullish", PROVENANCE_RETROSPECTIVE, predicate_ids=("direction.bullish",)),
            CandidateEntry("market_es", "ES: identical opportunities to the baseline alone (an alias)", PROVENANCE_RETROSPECTIVE,
                           predicate_ids=("market.es",))]


RISKS = (RiskEntry("buffer_divisor", {"divisor": 3.0, "floor_usd": 300.0}, "buffer / 3"), RiskEntry("fixed", {"risk_usd": 500.0}, "fixed $500"))


def manifest(*, candidates=None, risks=None, selection=None, reference=ReferenceArm("baseline_all", 0, "original", "fixed_2r")):
    return Manifest(name="synthetic", candidates=tuple(candidates or entries()), risk_policies=tuple(risks or RISKS),
                    account=AccountSpec(trailing_mode="static", trailing_lock_threshold_usd=None, minimum_trading_days=3),
                    selection=selection or SelectionRules(shortlist_size=2, min_training_support=50, min_inner_support=20, min_starts=20,
                                                          min_training_years=1),
                    reference=reference)


YEARS = (2015, 2016, 2017)
MEMBER = {registry.build_setup_definition(()).id: lambda e: True,
          registry.build_setup_definition(("weekday.tue",)).id: lambda e: e.level == "Tue",
          registry.build_setup_definition(("weekday.wed",)).id: lambda e: e.level == "Wed",
          registry.build_setup_definition(("direction.bullish",)).id: lambda e: e.side == "buy",
          registry.build_setup_definition(("market.es",)).id: lambda e: True}
POLICY = {RiskPolicyDefinition.build(name="a", type="buffer_divisor", parameters={"divisor": 3.0, "floor_usd": 300.0}).id: "buffer3",
          RiskPolicyDefinition.build(name="b", type="fixed", parameters={"risk_usd": 500.0}).id: "fixed500"}


def study(con, years=YEARS, man=None, **kw):
    return run_walkforward(con, WalkForwardRequest(man or manifest(), tuple(years)), **kw)


@pytest.fixture(scope="module")
def world():
    con, events = build_world(base_kind)
    yield con, events
    con.close()


@pytest.fixture(scope="module")
def base(world):
    con, _ = world
    return study(con)


def stable(result):
    return {k: v for k, v in result.items() if k != "runtime_seconds"}


def seg(d):
    return Segment("s", date.fromisoformat(d["start"]), date.fromisoformat(d["end"]))


def starts_of(con, segment):
    return segment_starts(segment, session_coverage(con)[0], session_coverage(con, upto=segment.end)[1])


def members(events, definition_id, segment):
    return [e for e in events if MEMBER[definition_id](e) and segment.contains(e.session)]


# --- 1. the engine agrees with an independent oracle, number for number -------------------------------------------------------------------

def test_every_training_arm_inner_deployment_and_outer_result_matches_the_independent_oracle(world, base):
    con, events = world
    for fold in base["folds"]:
        training, inner, outer = seg(fold["training"]["segment"]), seg(fold["inner"]["segment"]), seg(fold["outer"]["segment"])
        t_starts, i_starts, o_starts = starts_of(con, training), starts_of(con, inner), starts_of(con, outer)
        assert [fold["starts"][k]["count"] for k in ("training", "inner", "outer")] == [len(t_starts), len(i_starts), len(o_starts)]
        rank_input = []
        for row in fold["training"]["arms"]:
            member_events = members(events, row["setup_definition_id"], training)
            expected = oracle_arm(member_events, t_starts, direction=row["direction"], exit_policy="fixed_2r", policy=POLICY[row["risk_policy_id"]])
            assert (row["passed"], row["failed"], row["expired"], row["evaluations"], row["support"]) == (
                expected["passed"], expected["failed"], expected["expired"], len(t_starts), len(member_events)), row
            assert row["mean_ending_pnl"] == pytest.approx(expected["mean_pnl"], abs=1e-6)
            rank_input.append((row, frozenset(e.setup_id for e in member_events)))
        # aliases: identical opportunities + risk + direction -> the smallest candidate key survives
        groups = {}
        for row, ids in rank_input:
            groups.setdefault((ids, row["risk_policy_id"], row["direction"]), []).append(row["candidate_key"])
        survivors = {min(keys) for keys in groups.values()}
        eligible = [row for row, _ in rank_input if row["candidate_key"] in survivors and row["support"] >= 50]
        eligible.sort(key=lambda r: (-r["passed"], r["failed"], -round(r["mean_ending_pnl"] * 100), -r["support"], r["candidate_key"]))
        assert [r["candidate_key"] for r in eligible] == fold["training"]["ranked"]
        assert fold["training"]["shortlist"] == [r["candidate_key"] for r in eligible[:2]]
        assert {r["candidate_key"]: r["alias_of"] for r in fold["training"]["arms"] if r["alias_of"]} == {
            k: min(keys) for keys in groups.values() for k in keys if len(keys) > 1 and k != min(keys)}
        for row in fold["inner"]["deployments"]:
            member_events = members(events, row["setup_definition_id"], inner)
            expected = oracle_arm(member_events, i_starts, direction=row["direction"], exit_policy=row["exit_policy"],
                                  policy=POLICY[row["risk_policy_id"]])
            assert (row["passed"], row["failed"], row["expired"]) == (expected["passed"], expected["failed"], expected["expired"]), row
            assert row["mean_ending_pnl"] == pytest.approx(expected["mean_pnl"], abs=1e-6)
        frozen = fold["frozen"]
        order = sorted(fold["inner"]["deployments"], key=lambda r: (-r["passed"], r["failed"], -round(r["mean_ending_pnl"] * 100), -r["support"],
                                                                  fold["training"]["shortlist"].index(r["candidate_key"]),
                                                                  list(EXIT_POLICIES).index(r["exit_policy"]), r["candidate_key"]))
        assert (frozen["candidate_key"], frozen["exit_policy"]) == (order[0]["candidate_key"], order[0]["exit_policy"])
        member_events = members(events, frozen["setup_definition_id"], outer)
        expected = oracle_arm(member_events, o_starts, direction=frozen["direction"], exit_policy=frozen["exit_policy"], policy=POLICY[frozen["risk_policy_id"]])
        test = fold["outer"]["test"]
        assert (test["counts"]["PASSED"], test["counts"]["FAILED"], test["counts"]["EXPIRED"]) == (expected["passed"], expected["failed"], expected["expired"])
        assert test["mean_ending_pnl"] == pytest.approx(expected["mean_pnl"], abs=1e-6)
        ref = oracle_arm(members(events, registry.build_setup_definition(()).id, outer), o_starts, direction="original", exit_policy="fixed_2r", policy="buffer3")
        assert fold["outer"]["reference"]["counts"]["PASSED"] == ref["passed"] and fold["outer"]["reference"]["mean_ending_pnl"] == pytest.approx(ref["mean_pnl"], abs=1e-6)


def test_the_designed_regimes_produce_different_winners_and_a_failed_frozen_choice(base):
    by_year = {f["test_year"]: f for f in base["folds"]}
    assert all(f["state"] == STATE_COMPLETE for f in by_year.values())
    # 2015: Tuesday was perfect in 2012-2014, so the frozen Tuesday long chose Fixed 3R (the larger mean P&L of W3) ... and then Tuesday flipped to D3
    f15 = by_year[2015]["frozen"]
    assert (f15["setup"], f15["direction"], f15["exit_policy"]) == ("Research · Tuesday", "original", "fixed_3r")
    assert by_year[2015]["outer"]["test"]["counts"]["PASSED"] == 0                            # the regime changed: the selection did not survive
    assert by_year[2017]["outer"]["test"]["counts"]["PASSED"] > 0                              # a later year it works again (W2 wins at 2R)
    assert by_year[2017]["frozen"]["exit_policy"] == "fixed_2r"                                # inner 2016 was all losses: tie goes to the first exit
    assert base["aggregate"]["exit_policy_frequency"] == {"fixed_3r": 1, "fixed_2r": 2}
    assert [r["test_year"] for r in base["aggregate"]["by_year"]] == [2015, 2016, 2017]


# --- 2. chronology: selection is bounded by its cutoff and the outer year is evaluated only after the freeze ----------------------------------

def test_selection_requests_only_events_up_to_its_cutoff_and_the_outer_stage_evaluates_the_frozen_choice(world, monkeypatch):
    con, events = world
    session_of = {e.setup_id: e.session for e in events}
    state = {"fold": None, "phase": "selection"}
    calls = []
    real = TradeCache.book

    def progress(message, pct):
        if message.startswith("Fold "):
            state["fold"] = int(message.split("test ")[1].split(")")[0])
            state["phase"] = "outer" if ": outer test" in message else "selection"

    def spy(self, con_, ids, direction, exit_name, **kw):
        ids = list(ids)
        calls.append((state["fold"], state["phase"], direction, exit_name, ids))
        return real(self, con_, ids, direction, exit_name, **kw)

    monkeypatch.setattr(TradeCache, "book", spy)
    result = study(con, progress=progress)
    for year, phase, direction, exit_name, ids in calls:
        dates = [session_of[i] for i in ids]
        if phase == "selection":
            assert max(dates) <= date(year - 2 + 1, 12, 31) and max(dates) <= date(year - 1, 12, 31)      # nothing after the inner year
        else:
            assert min(dates) >= date(year, 1, 1) and max(dates) <= date(year, 12, 31)                    # only the test year
    for fold in result["folds"]:
        outer_calls = [c for c in calls if c[0] == fold["test_year"] and c[1] == "outer"]
        frozen = fold["frozen"]
        # the first outer call is the frozen deployment (direction / exit), the second the pre-registered reference
        assert (outer_calls[0][2], outer_calls[0][3]) == (frozen["direction"], frozen["exit_policy"])
        assert (outer_calls[1][2], outer_calls[1][3]) == ("original", "fixed_2r")


def test_the_outer_year_is_not_replayed_until_the_choice_is_frozen(world, monkeypatch):
    con, events = world
    session_of = {e.setup_id: e.session for e in events}
    seen_outer_before_freeze = []
    state = {"phase": "selection", "year": None}
    real = TradeCache.book

    def progress(message, pct):
        if message.startswith("Fold "):
            state["year"] = int(message.split("test ")[1].split(")")[0])
            state["phase"] = "outer" if ": outer test" in message else "selection"

    def spy(self, con_, ids, direction, exit_name, **kw):
        if state["phase"] == "selection" and any(session_of[i].year >= state["year"] for i in ids):
            seen_outer_before_freeze.append((state["year"], direction, exit_name))
        return real(self, con_, ids, direction, exit_name, **kw)

    monkeypatch.setattr(TradeCache, "book", spy)
    study(con, years=(2015,), progress=progress)
    assert seen_outer_before_freeze == []


# --- 3. the future-mutation test: rewriting the outer year must not move a single selected byte --------------------------------------------------

def selection_view(record):
    return json.dumps({k: v for k, v in record.items() if k != "outer"}, sort_keys=True, default=str)


def mutated_world(from_year, kind="D3", relabel=None):
    def kind_for(year, level, n):
        return base_kind(year, level, n) if year < from_year else kind
    return build_world(kind_for, relabel=relabel)


def test_changing_every_outer_outcome_leaves_the_fold_selection_byte_for_byte_identical(world):
    con, _ = world
    original = study(con, years=(2015,))["folds"][0]

    def future_kind(year, level, n):                     # from 2015 on: Tuesday goes flat, and Wednesday longs become extremely profitable
        if year < 2015:
            return base_kind(year, level, n)
        return {"Tue": "CHOP", "Wed": "W3", "Thu": "W3"}[level]

    future, future_events = build_world(future_kind)
    try:
        mutated = study(future, years=(2015,))["folds"][0]
    finally:
        future.close()
    assert selection_view(original) == selection_view(mutated)
    assert original["selection_digest"] == mutated["selection_digest"] and original["frozen"] == mutated["frozen"]
    assert original["selection_inputs"] == mutated["selection_inputs"]
    assert original["training"] == mutated["training"] and original["inner"] == mutated["inner"]
    assert original["outer"]["test"]["mean_ending_pnl"] == -554.5 and mutated["outer"]["test"]["mean_ending_pnl"] != -554.5     # the frozen choice's own result moved
    # ... while a DIFFERENT candidate (the Wednesday long) really would have been extremely profitable out of sample, yet was never chosen
    outer = seg(original["outer"]["segment"])
    wed = oracle_arm([e for e in future_events if e.level == "Wed" and outer.contains(e.session)], starts_of(con, outer),
                     direction="original", exit_policy="fixed_3r", policy="fixed500")
    assert wed["passed"] > 200 and original["frozen"]["setup"] == "Research · Tuesday"


def test_mutating_only_the_last_outer_year_leaves_every_earlier_fold_entirely_unchanged(world, base):
    future, _ = mutated_world(2017, "D3")
    try:
        mutated = study(future)
    finally:
        future.close()
    for earlier, later in zip(base["folds"][:2], mutated["folds"][:2]):
        assert json.dumps(earlier, sort_keys=True, default=str) == json.dumps(later, sort_keys=True, default=str)
    last_a, last_b = base["folds"][2], mutated["folds"][2]
    assert selection_view(last_a) == selection_view(last_b)
    assert last_a["outer"]["test"]["counts"] != last_b["outer"]["test"]["counts"]


def test_changing_outer_year_setup_features_does_not_change_selection(world):
    con, _ = world
    original = study(con, years=(2015,))["folds"][0]
    relabel = lambda e: "Thu" if e.session.year >= 2015 else e.level          # the 2015+ opportunities now belong to other setups
    altered, _ = build_world(base_kind, relabel=relabel)
    try:
        mutated = study(altered, years=(2015,))["folds"][0]
    finally:
        altered.close()
    assert selection_view(original) == selection_view(mutated) and original["selection_digest"] == mutated["selection_digest"]
    assert original["outer"]["test"]["counts"] != mutated["outer"]["test"]["counts"] or original["outer"]["test"]["mean_ending_pnl"] != mutated["outer"]["test"]["mean_ending_pnl"]


def test_changing_training_outcomes_can_change_candidate_selection(world):
    con, _ = world
    original = study(con, years=(2015,))["folds"][0]
    flipped, _ = build_world(lambda y, l, n: ("D3" if (y <= 2013 and l == "Tue") else base_kind(y, l, n)))
    try:
        changed = study(flipped, years=(2015,))["folds"][0]
    finally:
        flipped.close()
    assert original["training"]["shortlist"] != changed["training"]["shortlist"] or original["frozen"] != changed["frozen"]
    assert original["selection_digest"] != changed["selection_digest"]
    assert changed["frozen"]["setup"] != "Research · Tuesday" or changed["frozen"]["direction"] != "original"


def test_changing_inner_validation_outcomes_can_change_the_deployment_but_not_the_training_selection(world):
    con, _ = world
    original = study(con, years=(2015,))["folds"][0]
    altered, _ = build_world(lambda y, l, n: ("W25" if (y == 2014 and l == "Tue") else base_kind(y, l, n)))
    try:
        changed = study(altered, years=(2015,))["folds"][0]
    finally:
        altered.close()
    assert json.dumps(original["training"], sort_keys=True, default=str) == json.dumps(changed["training"], sort_keys=True, default=str)
    assert original["frozen"]["exit_policy"] == "fixed_3r" and changed["frozen"]["exit_policy"] == "fixed_2r"          # W25: only 2R wins
    assert original["selection_digest"] != changed["selection_digest"]


# --- 4. no-selection folds, identity, determinism, failure modes --------------------------------------------------------------------------------

def test_a_fold_without_an_eligible_candidate_is_retained_not_replaced_and_later_folds_expand():
    con, _ = build_world(base_kind)
    try:
        result = study(con, man=manifest(selection=SelectionRules(shortlist_size=2, min_training_support=400, min_inner_support=20, min_starts=20, min_training_years=1)))
    finally:
        con.close()
    first, second = result["folds"][0], result["folds"][1]
    assert first["state"] == STATE_NO_SELECTION and first["no_selection_reason"] == "no training arm met the support floors"
    assert first["frozen"] is None and "test" not in first["outer"] and first["outer"]["reference"]["evaluations"] > 0   # the reference is still reported
    assert second["state"] == STATE_COMPLETE                                                  # the training segment grew, so support appeared
    assert second["training"]["segment"]["start"] == first["training"]["segment"]["start"]
    assert second["training"]["segment"]["end"] > first["training"]["segment"]["end"]
    assert result["aggregate"]["no_selection_folds"] == [2015] and result["aggregate"]["completed_folds"] == 2
    assert result["aggregate"]["no_selection_reasons"] == {"2015": first["no_selection_reason"]}


def test_configuration_order_names_and_prose_do_not_change_identity_or_the_selection(world, base):
    con, _ = world
    renamed = [CandidateEntry(f"x{i}", "other prose", e.provenance, predicate_ids=e.predicate_ids) for i, e in enumerate(entries()[::-1])]
    permuted = manifest(candidates=renamed, risks=RISKS[::-1], reference=ReferenceArm("x4", 1, "original", "fixed_2r"))   # baseline, FIXED risk policy
    assert permuted.manifest_id() == manifest().manifest_id()                      # the same experiment, written differently
    assert WalkForwardRequest(permuted, YEARS[::-1]).request_id == WalkForwardRequest(manifest(), YEARS).request_id
    # ... and a different reference arm is a different experiment
    assert manifest(reference=ReferenceArm("baseline_all", 1, "original", "fixed_2r")).manifest_id() != manifest().manifest_id()
    result = study(con, man=permuted)
    assert result["study_id"] == base["study_id"]
    assert [f["selection_digest"] for f in result["folds"]] == [f["selection_digest"] for f in base["folds"]]
    assert [f["frozen"]["candidate_key"] for f in result["folds"]] == [f["frozen"]["candidate_key"] for f in base["folds"]]
    assert [f["training"]["ranked"] for f in result["folds"]] == [f["training"]["ranked"] for f in base["folds"]]
    assert [f["outer"]["test"]["counts"] for f in result["folds"]] == [f["outer"]["test"]["counts"] for f in base["folds"]]
    for perm in permutations(entries()[:3]):
        assert manifest(candidates=list(perm) + entries()[3:]).manifest_id() == manifest().manifest_id()


def test_a_rerun_is_identical_and_fingerprints_are_stable(world, base):
    con, _ = world
    again = study(con)
    assert stable(again) == stable(base) and again["study_id"] == base["study_id"]
    assert [f["selection_digest"] for f in again["folds"]] == [f["selection_digest"] for f in base["folds"]]
    assert [f["outer"]["test_fingerprint"] for f in again["folds"]] == [f["outer"]["test_fingerprint"] for f in base["folds"]]
    json.dumps(base, allow_nan=False, default=str)


def test_changed_data_changes_the_study_identity_instead_of_serving_a_stale_result(world, base):
    changed, _ = build_world(lambda y, l, n: ("W25" if (y == 2016 and l == "Thu") else base_kind(y, l, n)))
    try:
        other = study(changed)
    finally:
        changed.close()
    assert other["study_id"] != base["study_id"]


def test_missing_bars_fail_explicitly_naming_the_gap(world):
    broken, events = build_world(base_kind)
    try:
        victim = next(e for e in events if e.session.year == 2014 and e.level == "Tue")
        broken.execute("DELETE FROM bars_1m WHERE instrument = 'ES' AND CAST(ts_event AS DATE) BETWEEN ? AND ?",
                       [str(victim.session - timedelta(days=0)), str(victim.session + timedelta(days=1))])
        plan = plan_walkforward(broken, WalkForwardRequest(manifest(), YEARS))
        assert plan["coverage_complete"] is False
        with pytest.raises(ValueError, match="bars are missing"):
            study(broken)
    finally:
        broken.close()


def test_cancellation_leaves_no_partial_result_and_the_legacy_walkforward_is_untouched(world):
    from src.research.combination_walkforward import WalkForwardConfig, compute_wf_run_id, init_walkforward_tables
    con, _ = world
    init_walkforward_tables(con)
    con.execute("DELETE FROM combination_walkforward_runs")
    con.execute("INSERT INTO combination_walkforward_runs (wf_run_id, created_at, wf_version, target_r, execution_model_version, resolution, "
                "start_test_year, end_test_year, min_training_years, total_folds, runtime_seconds) VALUES "
                "('WF-sentinel', now(), 'v1', 2.0, 'v1', '1m', 2020, 2022, 5, 3, 1.0)")
    before = con.execute("SELECT * FROM combination_walkforward_runs").fetchall()
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    results = []
    with pytest.raises(WalkForwardCancelled):
        results.append(study(con, cancel=lambda: True))
    ticks = iter(range(100_000))
    with pytest.raises(WalkForwardCancelled):
        results.append(study(con, cancel=lambda: next(ticks) > 400))                  # cooperative: part-way through the account loops
    assert results == []
    study(con, years=(2015,))
    assert con.execute("SELECT * FROM combination_walkforward_runs").fetchall() == before
    assert {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()} == tables     # no new table anywhere
    assert compute_wf_run_id(WalkForwardConfig()) == "WF-d2972c13d9fa"                  # the legacy run identity, re-pinned for the public edition
    con.execute("DELETE FROM combination_walkforward_runs")


def test_the_event_cache_is_exactly_a_fresh_replay_and_replays_each_event_once(world, base):
    from src.replay.managed_trades import ManagedReplaySource
    from src.research.prop_simulator import load_replayed_prop_trades
    con, events = world
    ids = [e.setup_id for e in events if e.session.year in (2013, 2014)]
    cache = TradeCache(manifest().execution)
    for direction, exit_name in (("original", "fixed_3r"), ("reverse", "managed_3r")):
        cached = cache.book(con, ids, direction, exit_name)
        target, management = EXIT_POLICIES[exit_name]
        fresh = load_replayed_prop_trades(con, setup_ids=ids, target_r=target, exit_management=management, penalty_profile="moderate",
                                          direction_mode=direction, source=ManagedReplaySource(con, ids, resolution="1m"))
        assert [trade_signature(t) for t in cached.trades] == [trade_signature(t) for t in fresh.trades]
        cache.book(con, ids[:50], direction, exit_name)                       # served from cache
        assert cache.replayed[f"{direction}/{exit_name}"] == len(ids)
    assert base["cache"]["events_replayed"]["original/fixed_2r"] == len(events)      # each event replayed once across all three folds


# --- 5. plan, aggregation, honesty ------------------------------------------------------------------------------------------------------------------

def test_the_plan_states_size_geometry_and_availability_before_anything_runs(world):
    con, events = world
    plan = plan_walkforward(con, WalkForwardRequest(manifest(), YEARS))
    assert plan["size"]["folds"] == 3 and plan["size"]["candidate_arms"] == 20 and plan["size"]["inner_deployments_per_fold"] == 6
    assert plan["coverage_complete"] and plan["size"]["workload"] == "small"
    total = 0
    for row in plan["folds"]:
        s = row["starts"]
        expected = 20 * s["training"]["count"] + 6 * s["inner"]["count"] + 2 * s["outer"]["count"]
        assert row["planned_account_evaluations"] == expected
        total += expected
        assert row["starts_meet_floor"] == {"training": True, "inner": True}
    assert plan["size"]["planned_account_evaluations"] == total
    assert plan["size"]["duplicate_event_work_avoided_by_cache"] > 0
    assert plan["coverage"]["eligible_test_years"] == [2014, 2015, 2016, 2017]
    assert "retrospective" in " ".join(plan["limitations"]).lower()


def test_aggregation_pools_only_the_actually_selected_folds(base):
    aggregate = base["aggregate"]
    selected = [f["outer"]["test"] for f in base["folds"] if f["state"] == STATE_COMPLETE]
    pooled = aggregate["selected_pooled_outer"]
    assert pooled["evaluations"] == sum(r["evaluations"] for r in selected)
    assert pooled["counts"]["PASSED"] == sum(r["counts"]["PASSED"] for r in selected)
    reference = aggregate["reference_pooled_outer"]
    assert reference["evaluations"] == sum(f["outer"]["reference"]["evaluations"] for f in base["folds"])
    assert "overlap" in aggregate["interpretation"] and "sequential account" in aggregate["interpretation"]
    candidates_tested = {r["candidate_key"] for f in base["folds"] for r in f["training"]["arms"]}
    assert set(aggregate["candidate_recurrence"]) <= {r["setup_definition_id"] for f in base["folds"] for r in f["training"]["arms"]}
    assert len(candidates_tested) > len(aggregate["candidate_recurrence"])             # unselected candidates never enter the aggregate


def test_a_study_must_name_its_folds_and_respects_the_bounds():
    from src.nested_walkforward.manifest import ManifestError
    with pytest.raises(ManifestError):
        WalkForwardRequest(manifest(), ())
    with pytest.raises(ManifestError):
        WalkForwardRequest(manifest(), tuple(range(2000, 2013)))
    with pytest.raises(ManifestError, match="Unknown"):
        WalkForwardRequest.parse({"test_years": [2015], "optimise": True})
    parsed = WalkForwardRequest.parse({"test_years": [2016, 2015]})
    assert parsed.test_years == (2015, 2016) and parsed.manifest.arms == 24
