"""The Candidate Pool: one or several Research runs -> a frozen, de-duplicated pool with full provenance.

Pure tests build pools from synthetic Research rows (no database).  The resolver tests seed extra Research runs into the synthetic
in-memory world (never ``data/research.duckdb``) and remove them again.
"""

from __future__ import annotations

import json
import random

import pytest

from src.automation.candidate_pool import (
    NOT_RECORDED, PARETO_NOTE, FrozenCandidatePool, build_pool, context_differences, describe_context, describe_pool,
    period_check, resolve_automation_periods, resolve_research_runs, run_context,
)
from src.automation.candidates import (
    CandidateSource, ResearchCandidate, normalize_candidates, resolve_candidate_source, resolve_research_run,
    source_ref,
)
from src.automation.config import AutomationConfigError, parse_automation_config
from tests.automation.conftest import BUFFER_3, FIXED_300, FIXED_500

SETUP_A, SETUP_B = "SD-AAAAAAAAAAAAAAAA", "SD-BBBBBBBBBBBBBBBB"


def row(result_id, setup=SETUP_A, direction="original", risk=FIXED_300, pareto=False, label="Setup", predicates=()):
    """A Research row in the compact form the store reader returns."""
    return {"result_id": result_id, "setup_definition_id": setup, "setup_label": label, "predicate_ids": list(predicates),
            "risk_policy": risk, "direction": direction, "pareto_discovery": pareto}


def keys(pool: FrozenCandidatePool) -> list[str]:
    return [c.candidate_key() for c in pool.candidates]


# --- A / B: one result, one run ----------------------------------------------------------------------------------------------------


def test_a_single_result_is_a_pool_of_one_candidate_with_one_source():
    pool = build_pool({"RV2-A": [row("R1", pareto=True)]}, selection="selected")
    [candidate] = pool.candidates
    assert (pool.raw_source_count, pool.unique_candidate_count, pool.duplicate_count) == (1, 1, 0)
    assert candidate.source_research_run_id == "RV2-A" and candidate.source_research_result_id == "R1"
    assert candidate.provenance() == [source_ref("RV2-A", "R1", pareto_discovery=True, selection="selected")]


def test_a_single_run_pareto_pool_takes_only_the_stored_discovery_pareto_results(world):
    resolved = resolve_research_runs(world["con"], {"research_run_ids": [world["run_id"]]})          # default selection: Pareto
    assert {c.source_research_result_id for c in resolved.candidates} == {"RR-ES-ORIG-F300", "RR-ES-REV-BUF3"}
    assert resolved.source.selection == "pareto" and resolved.source.research_run_ids == (world["run_id"],)
    # Exactly the candidates the one-run resolver freezes: ONE reader, two entry points.
    single = resolve_research_run(world["con"], world["run_id"])
    assert keys_of(resolved.candidates) == keys_of(single.candidates)


def keys_of(candidates) -> list[str]:
    return [c.candidate_key() for c in candidates]


# --- seeded multi-run world --------------------------------------------------------------------------------------------------------


def spec(pools, selection="pareto", runs=("a", "b", "c"), **extra):
    return {"mode": "research_runs", "research_run_ids": [pools[r] for r in runs], "selection": selection, **extra}


# --- C: the union of per-run Pareto sets -------------------------------------------------------------------------------------------


def test_the_pool_is_the_union_of_each_runs_own_pareto_candidates(pools):
    resolved = resolve_candidate_source(pools["con"], spec(pools))
    pool = describe_pool(resolved.candidates, resolved.source)
    # Pareto refs: A has 2, B has 2, C has 2.  Non-Pareto results are not taken from any run.
    assert {s["research_result_id"] for s in resolved.source.requested_sources} == {
        "RR-ES-ORIG-F300", "RR-ES-REV-BUF3", "RB-ES-ORIG-F300", "RB-ES-ORIG-F500", "RC-ES-REV-BUF3", "RC-NQ-ORIG-F300"}
    assert [(r["run_id"], r["refs"], r["pareto_refs"]) for r in pool["per_run"]] == [
        ("RV2-POOL-B", 2, 2), ("RV2-POOL-C", 2, 2), ("RV2-TESTRUN", 2, 2)]
    assert (pool["raw_source_count"], pool["duplicate_count"], pool["unique_candidate_count"]) == (6, 2, 4)
    assert pool["run_count"] == 3 and pool["selection"] == "pareto"


def test_the_union_is_never_described_as_a_global_pareto_frontier(pools):
    resolved = resolve_candidate_source(pools["con"], spec(pools))
    pool = describe_pool(resolved.candidates, resolved.source)
    assert pool["is_global_pareto"] is False and pool["pareto_note"] == PARETO_NOTE
    assert "Union of Pareto candidates" in pool["title"]
    assert "not a new global Pareto frontier" in pool["pareto_note"]
    text = json.dumps(pool).lower()
    assert "combined pareto" not in text and "overall pareto" not in text and "best strategy" not in text


def test_confirmation_metrics_never_decide_what_enters(pools):
    con = pools["con"]
    before = keys_of(resolve_candidate_source(con, spec(pools)).candidates)
    try:
        con.execute("UPDATE research_v2_results SET c_pass = 99.0, c_fail = 0.0 WHERE result_id IN ('RC-ES-ORIG-F300', 'RB-NQ-REV-F300')")
        assert keys_of(resolve_candidate_source(con, spec(pools)).candidates) == before
    finally:
        con.execute("UPDATE research_v2_results SET c_pass = d_pass, c_fail = 30.0 WHERE result_id IN ('RC-ES-ORIG-F300', 'RB-NQ-REV-F300')")


# --- D / E / F: semantic de-duplication -----------------------------------------------------------------------------------------------


def test_the_same_setup_risk_and_direction_collapse_to_one_candidate():
    other_label = {**FIXED_300, "label": "Fixed $300 (renamed)"}
    pool = build_pool({"RV2-A": [row("R1", pareto=True)], "RV2-B": [row("R9", risk=other_label, label="Another name", pareto=True)]},
                      selection="pareto")
    assert pool.unique_candidate_count == 1 and pool.duplicate_count == 1 and pool.raw_source_count == 2


def test_the_same_setup_with_a_different_risk_policy_stays_separate():
    pool = build_pool({"RV2-A": [row("R1", risk=FIXED_300, pareto=True)], "RV2-B": [row("R2", risk=FIXED_500, pareto=True)]},
                      selection="pareto")
    assert pool.unique_candidate_count == 2 and pool.duplicate_count == 0


def test_the_same_setup_and_risk_with_a_different_direction_stays_separate():
    pool = build_pool({"RV2-A": [row("R1", direction="original", pareto=True)],
                       "RV2-B": [row("R2", direction="reverse", pareto=True)]}, selection="pareto")
    assert pool.unique_candidate_count == 2 and {c.direction for c in pool.candidates} == {"original", "reverse"}


def test_a_different_setup_stays_separate():
    pool = build_pool({"RV2-A": [row("R1", setup=SETUP_A)], "RV2-B": [row("R2", setup=SETUP_B)]}, selection="all_retained")
    assert pool.unique_candidate_count == 2


# --- G: provenance survives de-duplication ---------------------------------------------------------------------------------------------


def test_a_collapsed_candidate_keeps_every_source_run_result_and_pareto_flag():
    pool = build_pool({
        "RV2-A": [row("R1", pareto=True)],
        "RV2-B": [row("R8", pareto=False)],
        "RV2-D": [row("R4", pareto=True)],
    }, selection="all_retained")
    [candidate] = pool.candidates
    assert [(s["research_run_id"], s["research_result_id"], s["pareto_discovery"], s["selection"]) for s in candidate.provenance()] == [
        ("RV2-A", "R1", True, "all_retained"), ("RV2-B", "R8", False, "all_retained"), ("RV2-D", "R4", True, "all_retained")]
    assert candidate.merged_research_result_ids == ("R4", "R8")             # the kept (primary) source is the first in canonical order
    assert (candidate.source_research_run_id, candidate.source_research_result_id) == ("RV2-A", "R1")
    assert pool.provenance[candidate.candidate_key()] == tuple(candidate.provenance())
    [dup] = pool.source.duplicates
    assert dup["occurrences"] == 3 and dup["research_run_ids"] == ["RV2-A", "RV2-B", "RV2-D"]
    assert pool.source_result_ids == ("R1", "R4", "R8")
    assert pool.per_run[0]["shared_with_other_runs"] == 1


def test_provenance_round_trips_through_the_frozen_candidate_payload():
    pool = build_pool({"RV2-A": [row("R1", pareto=True)], "RV2-B": [row("R8", pareto=True)]}, selection="pareto")
    [candidate] = pool.candidates
    again = ResearchCandidate.from_payload(json.loads(json.dumps(candidate.to_dict())))
    assert again.provenance() == candidate.provenance() and again.canonical() == candidate.canonical()


def test_a_candidate_that_never_went_through_a_pool_keeps_its_identity_and_reports_legacy_provenance():
    legacy = ResearchCandidate.from_payload({"setup_definition_id": SETUP_A, "direction": "original", "risk_policy": FIXED_300,
                                             "source_research_run_id": "RV2-A", "source_research_result_id": "R1",
                                             "merged_research_result_ids": ["R2"]})
    assert "sources" not in legacy.canonical()                              # the frozen form of every earlier run is unchanged
    assert [(s["research_run_id"], s["research_result_id"]) for s in legacy.provenance()] == [("RV2-A", "R1"), ("RV2-A", "R2")]


# --- H: determinism ---------------------------------------------------------------------------------------------------------------------


def test_the_same_frozen_inputs_give_the_same_pool_identity_and_order_whatever_the_input_order():
    rows_a = [row("R1", pareto=True), row("R2", setup=SETUP_B, direction="reverse", risk=FIXED_500, pareto=True)]
    rows_b = [row("R7", pareto=True), row("R8", risk=BUFFER_3, pareto=True)]
    base = build_pool({"RV2-A": rows_a, "RV2-B": rows_b}, selection="pareto")
    for seed in range(5):
        shuffled_a, shuffled_b = random.Random(seed).sample(rows_a, 2), random.Random(seed + 9).sample(rows_b, 2)
        runs = [("RV2-A", shuffled_a), ("RV2-B", shuffled_b)]
        random.Random(seed).shuffle(runs)
        again = build_pool(dict(runs), selection="pareto")
        assert again.pool_id == base.pool_id and keys(again) == keys(base)
        assert [c.canonical() for c in again.candidates] == [c.canonical() for c in base.candidates]
        assert again.source.canonical() == base.source.canonical()


def test_a_different_selection_mode_or_source_set_changes_the_pool_identity():
    rows = {"RV2-A": [row("R1", pareto=True)], "RV2-B": [row("R2", risk=FIXED_500, pareto=True)]}
    pareto = build_pool(rows, selection="pareto")
    assert build_pool(rows, selection="all_retained").pool_id != pareto.pool_id
    assert build_pool(rows, selection="selected").pool_id != pareto.pool_id
    fewer = build_pool({"RV2-A": rows["RV2-A"]}, selection="pareto")
    assert fewer.pool_id != pareto.pool_id
    other_result = build_pool({**rows, "RV2-B": [row("R3", risk=FIXED_500, pareto=True)]}, selection="pareto")
    assert other_result.pool_id != pareto.pool_id and keys(other_result) == keys(pareto)       # same candidates, other sources


def test_the_pool_enters_the_automation_run_identity(pools):
    resolved = resolve_candidate_source(pools["con"], spec(pools))
    payload = {"candidates": [c.to_dict() for c in resolved.candidates], "source": resolved.source.canonical()}
    first = parse_automation_config(payload).run_id()
    assert parse_automation_config(json.loads(json.dumps(payload))).run_id() == first
    fewer = resolve_candidate_source(pools["con"], spec(pools, runs=("a", "b")))
    other = parse_automation_config({"candidates": [c.to_dict() for c in fewer.candidates], "source": fewer.source.canonical()})
    assert other.run_id() != first


# --- I: all retained ---------------------------------------------------------------------------------------------------------------------


def test_all_retained_takes_every_frozen_result_of_every_selected_run(pools):
    resolved = resolve_candidate_source(pools["con"], spec(pools, selection="all_retained"))
    pool = describe_pool(resolved.candidates, resolved.source)
    assert pool["raw_source_count"] == 4 + 3 + 3 and resolved.source.selection == "all_retained"
    assert [(r["run_id"], r["refs"]) for r in pool["per_run"]] == [("RV2-POOL-B", 3), ("RV2-POOL-C", 3), ("RV2-TESTRUN", 4)]
    assert pool["unique_candidate_count"] == 6          # ES-O-300, ES-O-500, ES-R-BUF3, NQ-O-300, NQ-O-500, NQ-R-300


def test_a_large_pool_warns_without_blocking():
    rows = [row(f"R{i}", setup=f"SD-{i:016x}", pareto=True) for i in range(520)]
    pool = build_pool({"RV2-A": rows}, selection="all_retained")
    assert pool.unique_candidate_count == 520 and "Large Candidate Pool" in pool.size_warning


# --- J: manual selection ----------------------------------------------------------------------------------------------------------------


def test_only_explicitly_selected_results_enter_a_manual_pool_and_a_shared_candidate_collapses_once(pools):
    chosen = [{"research_run_id": pools["a"], "research_result_id": "RR-NQ-ORIG-F300"},
              {"research_run_id": pools["c"], "research_result_id": "RC-NQ-ORIG-F300"},
              {"research_run_id": pools["b"], "research_result_id": "RB-NQ-REV-F300"}]
    resolved = resolve_candidate_source(pools["con"], spec(pools, selection="selected", selected=chosen))
    assert resolved.source.selection == "selected"
    assert {s["research_result_id"] for s in resolved.source.requested_sources} == {"RR-NQ-ORIG-F300", "RC-NQ-ORIG-F300", "RB-NQ-REV-F300"}
    assert len(resolved.candidates) == 2
    shared = next(c for c in resolved.candidates if c.direction == "original")
    assert [(s["research_run_id"], s["research_result_id"]) for s in shared.provenance()] == [
        (pools["c"], "RC-NQ-ORIG-F300"), (pools["a"], "RR-NQ-ORIG-F300")]


def test_a_manual_selection_is_validated_against_its_runs(pools):
    con = pools["con"]
    with pytest.raises(AutomationConfigError, match="Select at least one Research candidate"):
        resolve_candidate_source(con, spec(pools, selection="selected", selected=[]))
    with pytest.raises(AutomationConfigError, match="not found in run"):
        resolve_candidate_source(con, spec(pools, selection="selected", selected=[
            {"research_run_id": pools["a"], "research_result_id": "RC-ES-REV-BUF3"}]))        # a result of another run
    with pytest.raises(AutomationConfigError, match="not selected"):
        resolve_candidate_source(con, spec(pools, runs=("a",), selection="selected", selected=[
            {"research_run_id": pools["b"], "research_result_id": "RB-ES-ORIG-F300"}]))
    with pytest.raises(AutomationConfigError, match="needs a research_run_id and a research_result_id"):
        resolve_candidate_source(con, spec(pools, selection="selected", selected=[{"research_result_id": "x"}]))


def test_runs_and_selections_are_validated(pools):
    con = pools["con"]
    with pytest.raises(AutomationConfigError, match="Select at least one Research run"):
        resolve_candidate_source(con, {"mode": "research_runs", "research_run_ids": []})
    with pytest.raises(AutomationConfigError, match="Research run 'RV2-GHOST' not found"):
        resolve_candidate_source(con, {"mode": "research_runs", "research_run_ids": [pools["a"], "RV2-GHOST"]})
    with pytest.raises(AutomationConfigError, match="selection must be one of"):
        resolve_candidate_source(con, spec(pools, selection="best"))
    with pytest.raises(AutomationConfigError, match="must be a list"):
        resolve_candidate_source(con, {"mode": "research_runs", "research_run_ids": "RV2-A"})


def test_a_run_with_no_pareto_candidates_is_tolerated_but_an_empty_pool_is_refused(pools):
    con = pools["con"]
    con.execute("UPDATE research_v2_results SET pareto_discovery = false WHERE run_id = ?", [pools["b"]])
    try:
        resolved = resolve_candidate_source(con, spec(pools))
        pool = describe_pool(resolved.candidates, resolved.source)
        assert pool["per_run"][0]["run_id"] == pools["b"] and pool["per_run"][0]["refs"] == 0
        with pytest.raises(AutomationConfigError, match="have no Pareto candidates"):
            resolve_candidate_source(con, spec(pools, runs=("b",)))
    finally:
        con.execute("UPDATE research_v2_results SET pareto_discovery = (result_id IN ('RB-ES-ORIG-F300', 'RB-ES-ORIG-F500')) WHERE run_id = ?", [pools["b"]])


def test_resolving_a_pool_is_read_only(pools):
    con = pools["con"]
    tables = ("research_v2_runs", "research_v2_results", "automation_runs", "setup_definitions_v2")

    def snapshot():
        counts = {}
        for table in tables:
            exists = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchone()[0]
            counts[table] = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] if exists else None
        return counts

    before = snapshot()
    resolve_candidate_source(con, spec(pools, selection="all_retained"))
    resolve_candidate_source(con, spec(pools))
    assert snapshot() == before


# --- K: context warnings ---------------------------------------------------------------------------------------------------------------------


def ctx(**overrides):
    base = {"rulebook": {"starting_balance_usd": 50000.0, "profit_target_usd": 3000.0, "max_loss_usd": 2000.0,
                         "trailing_mode": "static", "trailing_lock_threshold_usd": None},
            "daily_loss_limit_usd": None, "minimum_trading_days": 0, "one_trade_per_session": False, "target_r": 2.0,
            "fee_profile": "prop_firm_standard", "penalty_profile": "moderate",
            "periods": {"discovery_start": None, "discovery_end": "2019-12-31", "confirmation_start": "2020-01-01", "confirmation_end": None},
            "versions": {"research_engine": "research-v2-1", "registry": "r1", "simulator": "2"}}
    base.update(overrides)
    return base


def test_runs_with_identical_contexts_raise_no_warning():
    assert context_differences({"A": ctx(), "B": ctx()}) == []
    assert context_differences({"A": ctx()}) == []


def test_different_account_contexts_are_reported_with_each_runs_value():
    differences = context_differences({"RV2-A": ctx(minimum_trading_days=0), "RV2-B": ctx(minimum_trading_days=3)})
    [account] = differences
    assert account["group"] == "account" and account["message"] == "Source Research runs used different account contexts."
    [dimension] = account["dimensions"]
    assert dimension["key"] == "minimum_trading_days"
    assert dimension["values"] == [{"value": "0", "runs": ["RV2-A"]}, {"value": "3", "runs": ["RV2-B"]}]


def test_every_context_dimension_is_checked():
    base = ctx()
    changed = {
        "rulebook": ctx(rulebook={**base["rulebook"], "max_loss_usd": 2500.0}), "daily_loss_limit": ctx(daily_loss_limit_usd=1000.0),
        "one_trade_per_session": ctx(one_trade_per_session=True), "target_r": ctx(target_r=3.0),
        "penalty_profile": ctx(penalty_profile="heavy"), "fee_profile": ctx(fee_profile="zero_fee"),
        "discovery_period": ctx(periods={**base["periods"], "discovery_end": "2021-12-31"}),
        "confirmation_period": ctx(periods={**base["periods"], "confirmation_end": "2024-06-30"}),
        "simulator_version": ctx(versions={**base["versions"], "simulator": "3"}),
        "research_version": ctx(versions={**base["versions"], "research_engine": "research-v2-2"}),
    }
    for key, other in changed.items():
        found = {d["key"] for group in context_differences({"A": base, "B": other}) for d in group["dimensions"]}
        assert key in found, key


def test_a_value_a_run_did_not_record_is_shown_as_not_recorded_never_assumed_equal():
    [group] = context_differences({"A": ctx(), "B": {**ctx(), "target_r": None}})
    [dimension] = group["dimensions"]
    assert {v["value"] for v in dimension["values"]} == {"2R", NOT_RECORDED}


def test_the_stored_run_context_is_read_from_its_own_record(pools):
    from src.research import research_v2_store as store

    context = run_context(store.get_run(pools["con"], pools["c"]))
    assert context["minimum_trading_days"] == 3 and context["target_r"] == 3.0 and context["rulebook"]["max_loss_usd"] == 2000.0
    assert context["periods"]["discovery_end"] == "2017-12-31" and context["periods"]["confirmation_start"] == "2018-01-01"
    plain = run_context(store.get_run(pools["con"], pools["a"]))                     # a run that recorded no rulebook
    assert plain["rulebook"]["max_loss_usd"] is None and describe_context(plain)["rulebook"] == NOT_RECORDED


def test_a_pool_freezes_each_source_runs_context_and_warns_when_they_differ(pools):
    resolved = resolve_candidate_source(pools["con"], spec(pools, runs=("b", "c")))
    assert set(resolved.source.run_contexts) == {pools["b"], pools["c"]}
    pool = describe_pool(resolved.candidates, resolved.source)
    keys_found = {d["key"] for g in pool["context_differences"] for d in g["dimensions"]}
    assert {"minimum_trading_days", "target_r"} <= keys_found
    assert "provenance only" in pool["context_note"]
    # Merging is NOT prevented by the differences.
    assert pool["unique_candidate_count"] > 0
    assert describe_pool(*(lambda r: (r.candidates, r.source))(resolve_candidate_source(pools["con"], spec(pools, runs=("b",)))))["context_differences"] == []


# --- L: periods --------------------------------------------------------------------------------------------------------------------------------


def pool_source(periods_by_run):
    contexts = {run: ctx(periods=periods) for run, periods in periods_by_run.items()}
    return CandidateSource(mode="research_runs", selection="pareto", research_run_ids=tuple(contexts), run_contexts=contexts)


SAME = {"discovery_start": None, "discovery_end": "2019-12-31", "confirmation_start": "2020-01-01", "confirmation_end": None}
OTHER = {"discovery_start": None, "discovery_end": "2021-12-31", "confirmation_start": "2022-01-01", "confirmation_end": None}


def test_runs_that_agree_on_periods_default_to_the_common_period():
    source = pool_source({"A": SAME, "B": dict(SAME)})
    assert period_check(source.run_contexts)["match"] is True
    periods, policy = resolve_automation_periods(source, None, None)
    assert policy == "common" and periods == {"discovery_end": "2019-12-31", "confirmation_start": "2020-01-01"}


def test_runs_with_different_periods_require_explicit_automation_periods():
    source = pool_source({"A": SAME, "B": OTHER})
    check = period_check(source.run_contexts)
    assert check["match"] is False and check["requires_explicit"] is True and len(check["distinct"]) == 2
    with pytest.raises(AutomationConfigError, match="Explicit Automation periods are required") as err:
        resolve_automation_periods(source, None, None)                                  # nothing is chosen on the user's behalf
    assert err.value.code == "period_selection_required"
    with pytest.raises(AutomationConfigError, match="do not share one"):
        resolve_automation_periods(source, None, "common")
    with pytest.raises(AutomationConfigError, match="Explicit Automation periods are required"):
        resolve_automation_periods(source, {"discovery_start": "2020-01-01"}, "explicit")        # no discovery end
    chosen = {"discovery_end": "2022-06-30", "confirmation_start": "2022-07-01"}
    assert resolve_automation_periods(source, chosen, "explicit") == (chosen, "explicit")
    assert resolve_automation_periods(source, chosen, None) == (chosen, "explicit")


def test_the_common_policy_refuses_periods_that_contradict_it_and_a_non_pool_has_no_policy():
    source = pool_source({"A": SAME, "B": dict(SAME)})
    with pytest.raises(AutomationConfigError, match="remove the periods or choose explicit"):
        resolve_automation_periods(source, {"discovery_end": "2020-12-31"}, "common")
    with pytest.raises(AutomationConfigError, match="period_policy must be one of"):
        resolve_automation_periods(source, None, "average")
    single = CandidateSource(mode="research_run", research_run_id="A", selection="pareto")
    requested = {"discovery_end": "2020-12-31"}
    assert resolve_automation_periods(single, requested, None) == (requested, None)
    with pytest.raises(AutomationConfigError, match="only applies to a Candidate Pool"):
        resolve_automation_periods(single, requested, "common")


# --- dedupe primitive ---------------------------------------------------------------------------------------------------------------------------


def test_normalize_candidates_merges_sources_without_touching_legacy_candidates():
    base = dict(setup_definition_id=SETUP_A, direction="original")
    from src.automation.candidates import risk_from_mapping

    policy = risk_from_mapping(FIXED_300)
    legacy = [ResearchCandidate(risk_policy=policy, source_research_run_id="R", source_research_result_id=f"X{i}", **base) for i in (2, 1)]
    out, duplicates = normalize_candidates(legacy)
    assert len(out) == 1 and out[0].sources == () and out[0].merged_research_result_ids == ("X2",)
    assert duplicates == [{"candidate_key": out[0].candidate_key(), "kept": "X1", "merged": ["X2"], "occurrences": 2}]
