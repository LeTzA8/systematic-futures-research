"""The replay coverage build PLAN: requested - existing = exact build, with no fallback, no rounding and no managed replay.

The first half is pure (no database): it feeds the planner what is stored and asserts the plan.  The second half plans against the
shared synthetic world, read-only (nothing here writes a row).
"""

from __future__ import annotations

import duckdb
import pytest

from src.automation.config import parse_automation_config
from src.automation.coverage import check_replay_coverage
from src.automation.coverage_plan import (
    ROLE_PREREQUISITE, ROLE_REQUESTED, RequirementState, plan_coverage_build, plan_from_states, source_bars_state,
)
from src.replay.layer_builder import LayerNotBuildable, ReplayLayer
from tests.automation.conftest import BUFFER_3, FIXED_300, candidate, payload

N = 1000


def state(direction="reverse", target=1.5, penalty="moderate", *, gross=0, penalty_rows=0, matched=N, **extra) -> RequirementState:
    return RequirementState(direction=direction, target_r=target, penalty_profile=penalty, matched=matched,
                            gross_covered=gross, penalty_covered=penalty_rows, **extra)


def labels(plan):
    return [(s.layer.label, s.role) for s in plan.steps]


# --- A. build plan: requested - existing = the exact missing combinations ---------------------------------------------------


def test_the_plan_is_exactly_the_requested_combinations_that_are_not_stored():
    # Moderate: Original 1 / 1.5 / 2 / 3R stored; Reverse only 2R stored (the validated Windows situation).
    states = [state("original", t, gross=N, penalty_rows=N) for t in (1.0, 1.5, 2.0, 3.0)]
    states += [state("reverse", t, gross=N if t == 2.0 else 0, penalty_rows=N if t == 2.0 else 0) for t in (1.0, 1.5, 2.0, 3.0)]
    plan = plan_from_states(states)
    missing = [(r.layer.direction, r.layer.target_r, r.layer.penalty_profile) for r in plan.requirements if not r.complete]
    assert missing == [("reverse", 1.0, "moderate"), ("reverse", 1.5, "moderate"), ("reverse", 3.0, "moderate")]
    covered = [(r.layer.direction, r.layer.target_r) for r in plan.requirements if r.complete]
    assert covered == [("original", 1.0), ("original", 1.5), ("original", 2.0), ("original", 3.0), ("reverse", 2.0)]
    # Only those three need work: three gross prerequisites, then the three Moderate layers.  Nothing for Original, nor Reverse 2R.
    assert {s.layer.direction for s in plan.steps} == {"reverse"} and {s.layer.target_r for s in plan.steps} == {1.0, 1.5, 3.0}
    assert len(plan.steps) == 6 and plan.buildable and not plan.nothing_to_build
    summary = plan.to_dict()["summary"]
    assert summary["missing_combinations"] == 3 and summary["existing_combinations"] == 5 and summary["prerequisite_builds"] == 3


def test_a_partially_stored_layer_is_planned_and_a_complete_one_is_not():
    plan = plan_from_states([state("original", 2.5, penalty="moderate", gross=N, penalty_rows=N - 1)])
    report = plan.requirements[0]
    assert report.status == "partial" and labels(plan) == [("Original · 2.5R · Moderate", ROLE_REQUESTED)]
    assert plan.steps[0].covered == N - 1 and plan.steps[0].to_dict()["missing"] == 1


# --- B. deduplication ------------------------------------------------------------------------------------------------------


def test_the_same_layer_requested_by_many_candidates_is_one_plan_item():
    states = [state("reverse", 2.0, candidates=(f"cand-{i}",)) for i in range(17)] + [
        state("original", 1.0, candidates=(f"cand-{i}",)) for i in range(5)]
    plan = plan_from_states(states)
    assert [r.layer.label for r in plan.requirements] == ["Original · 1R · Moderate", "Reverse · 2R · Moderate"]
    assert len(plan.requirements[1].candidates) == 17                       # one layer, whoever needs it
    assert [s.layer.label for s in plan.steps] == ["Original · 1R · Gross", "Reverse · 2R · Gross", "Original · 1R · Moderate", "Reverse · 2R · Moderate"]


def test_research_candidates_that_share_a_direction_share_the_stored_layer(world):
    cfg = parse_automation_config(payload(
        [candidate(world["es"], "original"), candidate(world["nq"], "original"), candidate(world["nq"], "original", BUFFER_3),
         candidate(world["es"], "reverse", BUFFER_3)], strategies={"fixed_target": {}}, targets=(1.25, 2.0)))
    plan = plan_coverage_build(world["con"], cfg).plan
    assert [(r.layer.direction, r.layer.target_r) for r in plan.requirements] == [
        ("original", 1.25), ("original", 2.0), ("reverse", 1.25), ("reverse", 2.0)]          # 4 layers, not 4 candidates x 2
    assert len(plan.requirements[0].candidates) == 3 and len(plan.requirements[2].candidates) == 1
    # The ids are the UNION over the candidates of a direction (the layer is shared), and 2R is stored for both directions.
    assert [r.status for r in plan.requirements] == ["missing", "complete", "missing", "complete"]
    assert plan.requirements[0].matched > plan.requirements[2].matched or plan.requirements[0].matched >= 100


# --- C. prerequisites ------------------------------------------------------------------------------------------------------


def test_a_penalty_layer_builds_its_gross_layer_first_and_names_it_as_a_prerequisite():
    plan = plan_from_states([state("reverse", 1.0), state("reverse", 1.5)])
    assert labels(plan) == [
        ("Reverse · 1R · Gross", ROLE_PREREQUISITE), ("Reverse · 1.5R · Gross", ROLE_PREREQUISITE),
        ("Reverse · 1R · Moderate", ROLE_REQUESTED), ("Reverse · 1.5R · Moderate", ROLE_REQUESTED)]
    assert plan.to_dict()["prerequisites"][0]["serves"] == ["Reverse · 1R · Moderate"]
    # The gross layer is needed only if it is missing.
    only_penalty = plan_from_states([state("reverse", 1.0, gross=N)])
    assert labels(only_penalty) == [("Reverse · 1R · Moderate", ROLE_REQUESTED)]
    # Gross exists nowhere but the penalty rows do: complete the gross layer only.
    only_gross = plan_from_states([state("original", 5.0, gross=0, penalty_rows=N)])
    assert labels(only_gross) == [("Original · 5R · Gross", ROLE_PREREQUISITE)]


def test_the_zero_penalty_is_the_gross_layer_itself_and_needs_no_penalty_build():
    plan = plan_from_states([state("original", 2.5, penalty="zero")])
    assert labels(plan) == [("Original · 2.5R · Gross", ROLE_REQUESTED)]
    assert plan_from_states([state("original", 2.5, penalty="ideal")]).steps[0].layer.penalty_profile == "zero"


def test_only_the_penalty_the_run_asks_for_is_planned():
    plan = plan_from_states([state("reverse", 1.0, penalty="moderate")])
    assert {s.layer.penalty_profile for s in plan.steps} == {"zero", "moderate"}          # never light / heavy / stress


# --- D. nothing to build -----------------------------------------------------------------------------------------------------


def test_complete_coverage_is_nothing_to_build():
    plan = plan_from_states([state("original", t, gross=N, penalty_rows=N) for t in (1.0, 2.0)] + [state("reverse", 2.0, gross=N, penalty_rows=N)])
    assert plan.steps == () and plan.nothing_to_build and not plan.buildable and plan.errors == ()
    assert plan.message() == "Nothing to build. Coverage is already complete."
    assert plan.to_dict()["missing"] == [] and len(plan.to_dict()["covered"]) == 3


# --- E / F. exact targets, no fallback ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("target", [0.5, 0.75, 1.25, 2.5, 4.0, 5.0])
def test_a_custom_target_stays_exactly_that_target(target):
    plan = plan_from_states([state("reverse", target)])
    assert {s.layer.target_r for s in plan.steps} == {target}
    assert all(f"{target:g}R" in s.layer.label for s in plan.steps)
    assert all(s.layer.key.split("|")[1] == f"{target:.4f}" for s in plan.steps)


def test_a_target_the_coverage_cannot_tell_apart_is_refused_not_rounded():
    plan = plan_from_states([state("reverse", 1.23456)])
    assert plan.steps == () and not plan.nothing_to_build and not plan.buildable
    assert "decimal places" in plan.errors[0]["reason"] and "1.23456" in plan.errors[0]["reason"]
    with pytest.raises(LayerNotBuildable, match="more than 4 decimal"):
        ReplayLayer("reverse", 1.23456, "zero").validate()
    for bad in (0, -1.0, float("nan"), float("inf")):
        assert ReplayLayer("original", bad, "zero").problem()


def test_reverse_never_becomes_original_and_moderate_never_becomes_zero():
    # Original 1.5R Moderate is fully stored; Reverse 1.5R Moderate is not: the plan builds Reverse and leaves Original alone.
    plan = plan_from_states([state("original", 1.5, gross=N, penalty_rows=N), state("reverse", 1.5)])
    assert {s.layer.direction for s in plan.steps} == {"reverse"}
    # Zero-penalty rows (gross) exist but Moderate is requested: the Moderate layer is still planned.
    plan = plan_from_states([state("reverse", 1.5, gross=N, penalty_rows=0)])
    assert labels(plan) == [("Reverse · 1.5R · Moderate", ROLE_REQUESTED)]
    # Nearest stored target is not a substitute: 2R stored does not cover 1.5R.
    plan = plan_from_states([state("reverse", 2.0, gross=N, penalty_rows=N), state("reverse", 1.5)])
    assert {s.layer.target_r for s in plan.steps} == {1.5}


def test_no_other_version_or_resolution_can_be_built_or_borrowed():
    assert "v2" in ReplayLayer("original", 1.0, "zero", "v2").problem()
    assert "resolution" in ReplayLayer("original", 1.0, "zero", "v1", "5m").problem().lower()
    assert "Unknown slippage profile" in ReplayLayer("original", 1.0, "mystery").problem()
    assert "direction" in ReplayLayer("sideways", 1.0, "zero").problem().lower()


# --- G. managed strategies never enter the stored plan -------------------------------------------------------------------------


MANAGED = {"break_even": {"be_arm_rs": [0.5, 1.0]}, "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]},
           "prev_bar_trail": {"trail_arm_rs": [1.0]}, "profit_lock": {"lock_arm_rs": [1.5], "lock_rs": [0.5]}}


def test_managed_strategies_have_no_stored_replay_and_do_not_enter_the_plan(world):
    cfg = parse_automation_config(payload([candidate(world["es"], "reverse", BUFFER_3)], strategies=MANAGED, targets=(1.25, 2.5)))
    context = plan_coverage_build(world["con"], cfg)
    assert context.plan.requirements == () and context.plan.steps == () and context.plan.nothing_to_build
    # The preflight still reports what managed exits need (one-minute bars), as runtime-generated, never as a stored layer.
    coverage = check_replay_coverage(world["con"], cfg, matches_by_setup=context.matches_by_setup)
    assert coverage["stored_requirements"] == [] and coverage["fill_available"] is False
    assert {r["strategy"] for r in coverage["managed_requirements"]} == set(MANAGED)
    assert all(r["status"] == "complete" and not r["blocking"] for r in coverage["managed_requirements"])


def test_mixed_strategies_plan_only_the_fixed_targets(world):
    cfg = parse_automation_config(payload([candidate(world["es"], "reverse", BUFFER_3)],
                                          strategies={"fixed_target": {}, **MANAGED}, targets=(1.25, 2.0)))
    context = plan_coverage_build(world["con"], cfg)
    assert [(r.layer.direction, r.layer.target_r) for r in context.plan.requirements] == [("reverse", 1.25), ("reverse", 2.0)]
    assert {s.layer.target_r for s in context.plan.steps} == {1.25}
    coverage = check_replay_coverage(world["con"], cfg, matches_by_setup=context.matches_by_setup)
    assert coverage["fill_available"] is True
    assert [r["label"] for r in coverage["stored_requirements"] if r["blocking"]] == ["Reverse 1.25R · Moderate"]


# --- H. unsupported source data ---------------------------------------------------------------------------------------------


def test_missing_source_bars_are_an_explicit_error_never_a_build():
    plan = plan_from_states([state("reverse", 1.5, source_problem="The canonical one-minute bars (bars_1m) are not available in this database. "
                                   "Missing source bars cannot be repaired by the replay coverage builder (replay generation is not market-data ingestion).")])
    assert plan.steps == () and not plan.buildable and not plan.nothing_to_build
    assert "cannot be repaired" in plan.errors[0]["reason"] and plan.errors[0]["label"] == "Reverse · 1.5R · Moderate"
    assert plan.requirements[0].to_dict()["buildable"] is False


def test_a_database_without_bars_reports_a_problem_instead_of_manufacturing_no_data_rows():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE setups (setup_id VARCHAR, instrument VARCHAR, order_creation_ts TIMESTAMPTZ, session_date DATE)")
    problem, notice = source_bars_state(con, ["S1", "S2"], "1m")
    assert "bars_1m" in problem and "cannot be repaired" in problem and notice is None
    problem, _ = source_bars_state(con, ["S1"], "1s")
    assert "bars_1s" in problem
    con.close()


def test_the_synthetic_world_has_bars_so_a_missing_layer_is_buildable(world):
    ids = [str(i) for i in world["con"].execute("SELECT setup_id FROM setups LIMIT 50").fetchall() for i in i]
    assert source_bars_state(world["con"], ids, "1m") == (None, None)


def test_a_setup_that_matches_nothing_cannot_be_built():
    plan = plan_from_states([state("original", 1.25, matched=0)])
    assert plan.steps == () and plan.errors[0]["reason"] == "The setup matches no opportunities"


def test_planning_never_writes(world):
    con = world["con"]

    def snapshot():
        tables = [r[0] for r in con.execute("SELECT table_name FROM information_schema.tables WHERE table_type = 'BASE TABLE' ORDER BY 1").fetchall()]
        return {t: con.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0] for t in tables}

    before = snapshot()
    cfg = parse_automation_config(payload([candidate(world["es"], "reverse", BUFFER_3), candidate(world["nq"], "original")],
                                          strategies={"fixed_target": {}, **MANAGED}, targets=(0.75, 1.25, 2.0, 5.0)))
    plan = plan_coverage_build(con, cfg).plan
    assert plan.buildable and snapshot() == before
