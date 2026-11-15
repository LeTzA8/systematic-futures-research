"""Candidate sources: a single Research result, a Research run (Pareto / all retained / selected) and a manual choice."""

from __future__ import annotations

import json

import pytest

from src.automation.candidates import (
    resolve_candidate_source, resolve_manual, resolve_research_result, resolve_research_run, research_run_overview,
)
from src.automation.config import AutomationConfigError, parse_automation_config
from tests.automation.conftest import FIXED_300, FIXED_500, RESEARCH_RUN_ID, seed_research_run


def keys(resolved):
    return [(c.setup_label, c.direction, c.risk_label, c.source_research_result_id) for c in resolved.candidates]


def test_a_single_research_result_carries_exactly_its_setup_risk_policy_direction_and_provenance(world):
    resolved = resolve_research_result(world["con"], world["run_id"], "RR-ES-REV-BUF3")
    [candidate] = resolved.candidates
    assert candidate.setup_definition_id == world["es"] and candidate.direction == "reverse"
    assert candidate.risk_policy.semantic() == {"type": "buffer_divisor", "parameters": {"divisor": 3.0, "floor_usd": 300.0}}
    assert candidate.source_research_run_id == world["run_id"] and candidate.source_research_result_id == "RR-ES-REV-BUF3"
    assert resolved.source.mode == "research_result" and resolved.source.requested_result_ids == ("RR-ES-REV-BUF3",)
    with pytest.raises(AutomationConfigError, match="Research result 'RR-NOPE' not found"):
        resolve_research_result(world["con"], world["run_id"], "RR-NOPE")
    with pytest.raises(AutomationConfigError, match="Research run 'RV-NOPE' not found"):
        resolve_research_result(world["con"], "RV-NOPE", "RR-1")


def test_a_research_run_defaults_to_its_pareto_candidates_using_the_stored_pareto_status(world):
    resolved = resolve_research_run(world["con"], world["run_id"])           # default selection
    assert resolved.source.selection == "pareto"
    assert {c.source_research_result_id for c in resolved.candidates} == {"RR-ES-ORIG-F300", "RR-ES-REV-BUF3"}
    explicit = resolve_research_run(world["con"], world["run_id"], "pareto")
    assert keys(explicit) == keys(resolved)


def test_all_retained_candidates_are_available_for_exhaustive_overnight_work(world):
    resolved = resolve_research_run(world["con"], world["run_id"], "all_retained")
    assert resolved.source.selection == "all_retained" and len(resolved.candidates) == 4
    assert {c.source_research_result_id for c in resolved.candidates} == {e["result_id"] for e in world["entries"]}


def test_a_manual_selection_within_a_run_is_validated_against_the_run(world):
    resolved = resolve_research_run(world["con"], world["run_id"], "selected", ["RR-NQ-ORIG-F500", "RR-ES-ORIG-F300"])
    assert resolved.source.selection == "selected"
    assert {c.source_research_result_id for c in resolved.candidates} == {"RR-NQ-ORIG-F500", "RR-ES-ORIG-F300"}
    assert resolved.source.requested_result_ids == ("RR-ES-ORIG-F300", "RR-NQ-ORIG-F500")
    with pytest.raises(AutomationConfigError, match="not found in run"):
        resolve_research_run(world["con"], world["run_id"], "selected", ["RR-ES-ORIG-F300", "RR-GHOST"])
    with pytest.raises(AutomationConfigError, match="at least one Research candidate"):
        resolve_research_run(world["con"], world["run_id"], "selected", [])
    with pytest.raises(AutomationConfigError, match="selection must be one of"):
        resolve_research_run(world["con"], world["run_id"], "everything")


def test_the_candidate_set_is_frozen_with_the_run_and_not_recomputed_from_current_research_state(world):
    con = world["con"]
    resolved = resolve_research_run(con, world["run_id"])                    # Pareto at this moment
    frozen = [c.to_dict() for c in resolved.candidates]
    config = parse_automation_config({"candidates": frozen, "source": resolved.source.canonical()})
    run_id = config.run_id()
    try:
        # Research state changes afterwards (a different candidate becomes Pareto).
        con.execute("UPDATE research_v2_results SET pareto_discovery = (result_id = 'RR-NQ-ORIG-F500') WHERE run_id = ?", [world["run_id"]])
        assert {c.source_research_result_id for c in resolve_research_run(con, world["run_id"]).candidates} == {"RR-NQ-ORIG-F500"}
        # The already-frozen configuration is untouched: same candidates, same identity.
        again = parse_automation_config({"candidates": frozen, "source": resolved.source.canonical()})
        assert again.run_id() == run_id
        assert {c.source_research_result_id for c in config.candidates} == {"RR-ES-ORIG-F300", "RR-ES-REV-BUF3"}
        assert config.source.requested_result_ids == ("RR-ES-ORIG-F300", "RR-ES-REV-BUF3")
    finally:
        con.execute("UPDATE research_v2_results SET pareto_discovery = (result_id IN ('RR-ES-ORIG-F300', 'RR-ES-REV-BUF3')) "
                    "WHERE run_id = ?", [world["run_id"]])


def test_candidates_that_differ_only_in_risk_policy_or_direction_are_never_merged(world):
    resolved = resolve_research_run(world["con"], world["run_id"], "all_retained")
    nq_setups = [c for c in resolved.candidates if c.setup_definition_id == world["nq"]]
    assert {c.risk_policy.semantic()["parameters"]["risk_usd"] for c in nq_setups} == {300.0, 500.0}
    es_setups = [c for c in resolved.candidates if c.setup_definition_id == world["es"]]
    assert {c.direction for c in es_setups} == {"original", "reverse"}
    assert resolved.source.duplicates == ()


def test_research_results_that_resolve_to_the_same_semantic_candidate_are_deduplicated_with_provenance(world):
    con = world["con"]
    twin = {"result_id": "RR-NQ-ORIG-F300-TWIN", "setup_id": world["nq"], "label": "NQ setups", "direction": "original",
            "risk": {**FIXED_300, "label": "Fixed $300 (same policy, another label)"}, "pareto": False, "d_pass": 20.0}
    try:
        con.execute("DELETE FROM research_v2_runs WHERE run_id = 'RV2-TWIN'")
        seed_research_run(con, "RV2-TWIN", [world["entries"][2], twin])
        resolved = resolve_research_run(con, "RV2-TWIN", "all_retained")
        [only] = resolved.candidates
        assert only.source_research_result_id == "RR-NQ-ORIG-F300"            # first in deterministic order
        assert only.merged_research_result_ids == ("RR-NQ-ORIG-F300-TWIN",)
        assert resolved.source.duplicates[0]["merged"] == ["RR-NQ-ORIG-F300-TWIN"]
        assert resolved.source.requested_result_ids == ("RR-NQ-ORIG-F300", "RR-NQ-ORIG-F300-TWIN")
    finally:
        con.execute("DELETE FROM research_v2_results WHERE run_id = 'RV2-TWIN'")
        con.execute("DELETE FROM research_v2_runs WHERE run_id = 'RV2-TWIN'")


def test_manual_candidates_require_an_explicit_setup_risk_policy_and_direction(world):
    con = world["con"]
    ok = resolve_manual(con, [{"setup_definition_id": world["es"], "direction": "original", "risk_policy": {"type": "fixed", "risk_usd": 300}}])
    [candidate] = ok.candidates
    assert candidate.setup_label == "ES setups" and candidate.source_research_run_id is None
    assert ok.source.mode == "manual"
    for entry, message in (
        ({"direction": "original", "risk_policy": {"type": "fixed", "risk_usd": 300}}, "Choose a Setup"),
        ({"setup_definition_id": world["es"], "risk_policy": {"type": "fixed", "risk_usd": 300}}, "Choose a Direction"),
        ({"setup_definition_id": world["es"], "direction": "original"}, "Choose a Risk Policy"),
        ({"setup_definition_id": "SD-0000000000000000", "direction": "original", "risk_policy": {"type": "fixed", "risk_usd": 300}}, "not found"),
        ({"setup_definition_id": world["es"], "direction": "original", "risk_policy": {"type": "fixed", "risk_usd": -5}}, "Invalid risk policy"),
    ):
        with pytest.raises(AutomationConfigError, match=message):
            resolve_manual(con, [entry])
    with pytest.raises(AutomationConfigError, match="Choose a Setup, a Risk Policy and a Direction"):
        resolve_manual(con, [])


def test_the_source_dispatcher_and_the_run_overview(world):
    con = world["con"]
    assert len(resolve_candidate_source(con, {"mode": "research_run", "research_run_id": world["run_id"]}).candidates) == 2
    assert len(resolve_candidate_source(con, {"mode": "research_result", "research_run_id": world["run_id"],
                                              "research_result_id": "RR-NQ-ORIG-F500"}).candidates) == 1
    with pytest.raises(AutomationConfigError, match="mode must be one of"):
        resolve_candidate_source(con, {"mode": "telepathy"})
    with pytest.raises(AutomationConfigError, match="needs research_run_id and research_result_id"):
        resolve_candidate_source(con, {"mode": "research_result", "research_run_id": world["run_id"]})
    [run] = [r for r in research_run_overview(con) if r["run_id"] == RESEARCH_RUN_ID]
    assert run["retained_count"] == 4 and run["pareto_count"] == 2


def test_resolving_is_read_only(world):
    con = world["con"]
    tables = ("research_v2_runs", "research_v2_results", "setup_definitions_v2", "automation_runs")
    def snapshot():
        out = {}
        for t in tables:
            exists = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [t]).fetchone()[0]
            out[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] if exists else None
        return out
    before = snapshot()
    resolve_research_run(con, world["run_id"], "all_retained")
    resolve_research_result(con, world["run_id"], "RR-ES-ORIG-F300")
    resolve_manual(con, [{"setup_definition_id": world["nq"], "direction": "reverse", "risk_policy": {"type": "fixed", "risk_usd": 300}}])
    assert snapshot() == before
