"""Automation test fixtures: a synthetic research world with real one-minute bars, saved setups and a seeded Research run.

The world comes from ``tests/managed_fixtures.py``: stored Original + Reverse fixed-R tables (gross and Moderate penalty)
produced by the repository's own replay entry points over the same bars managed exits are generated from, so a stored result
and a generated one are the same state machine.  Two SetupDefinitions are saved (ES setups, NQ setups) and a Research V2
run is seeded in the store's real schema so the candidate resolvers read it exactly as in production.

The world is built once per session; tests only ever write ``automation_*`` rows, which an autouse fixture clears afterwards.
"""

from __future__ import annotations

import json

import pytest

from tests.combination_fixtures import build_combination_db, synthetic_combination_rows
from tests.managed_fixtures import build_managed_db

# Session dates in the synthetic population run 2016-01 .. 2019-12; split them so both periods hold trades.
DISCOVERY_END = "2017-12-31"
CONFIRMATION_START = "2018-01-01"
RESEARCH_RUN_ID = "RV2-TESTRUN"

FIXED_300 = {"type": "fixed", "parameters": {"risk_usd": 300.0}, "label": "Fixed $300"}
FIXED_500 = {"type": "fixed", "parameters": {"risk_usd": 500.0}, "label": "Fixed $500"}
BUFFER_3 = {"type": "buffer_divisor", "parameters": {"divisor": 3.0, "floor_usd": 300.0}, "label": "Buffer / 3 · $300 floor"}


def seed_research_run(con, run_id, entries, *, config=None, period=None) -> None:
    """Insert a Research V2 run + results using the store's real schema (no engine run needed).

    ``entries``: ``{result_id, setup_id, label, direction, risk, pareto, d_pass}`` dicts.  ``config`` is merged into the run's
    frozen configuration (rulebook, periods, target R ...) and ``period`` replaces the recorded Discovery / Confirmation period.
    """
    from src.research import research_v2_store as store

    store.init_research_v2_tables(con)
    meta = {
        "run_type": "setup_risk_direction_search", "engine_version": "test", "registry_version": "test",
        "prop_simulator_version": "2",
        "config": {"opportunity_universe": "canonical_setups_v1", "target_r": 2.0, "penalty_profile": "moderate",
                   "min_support": 100, "max_depth": 1, **(config or {})},
        "search": {"unique_masks": 2}, "setup_risk_direction_pairs": len(entries), "full_discovery": {"survivors": len(entries)},
        "freeze": {"candidates": len(entries), "sha256": "x" * 64}, "risk_policies": 3, "directions": ["original", "reverse"],
        "period": period or {"discovery": {"start": None, "end": DISCOVERY_END},
                             "confirmation": {"start": CONFIRMATION_START, "end": None}},
    }
    con.execute(
        f"INSERT INTO {store.RUNS_TABLE} VALUES (?, 'COMPLETE', now(), 1.0, ?, 'test', 'test', '2', 'canonical_setups_v1', ?, ?, ?, ?)",
        [run_id, meta["run_type"], len(entries), "x" * 64, json.dumps(meta["config"]), json.dumps(meta)],
    )
    for e in entries:
        metrics = {"pass_pct": e["d_pass"], "fail_pct": 30.0, "expire_pct": 100.0 - 30.0 - e["d_pass"], "support": 100}
        con.execute(
            f"INSERT INTO {store.RESULTS_TABLE} VALUES (?, ?, ?, ?, ?, '[]', ?, ?, ?, ?, ?, ?, ?, ?, ?, '{{}}', ?, ?, "
            "?, ?, ?, 0.5, 5.0, 100.0, ?, ?, ?, 0.5, 5.0, 100.0, ?, ?)",
            [run_id, e["result_id"], e["setup_id"], "[]", e["label"], 1, False, "RP-" + e["result_id"][-6:],
             json.dumps(e["risk"]), e["risk"]["label"], e["direction"], 100, 100, 200,
             json.dumps(metrics), json.dumps(metrics), e["d_pass"], 30.0, 100.0 - 30.0 - e["d_pass"],
             e["d_pass"], 30.0, 100.0 - 30.0 - e["d_pass"], bool(e["pareto"]), "f" * 64],
        )


def _make_world():
    from src.research.setup_definitions import Predicate, SetupDefinition, init_setup_definition_tables, save_setup_definition

    con = build_managed_db(synthetic_combination_rows(), lambda rows, target_rs=(2.0,): build_combination_db(rows, target_rs))
    init_setup_definition_tables(con)
    es_setups = save_setup_definition(
        con, SetupDefinition.build(name="ES setups", predicates=[Predicate("instrument", "=", "ES")]))
    nq_setups = save_setup_definition(
        con, SetupDefinition.build(name="NQ setups", predicates=[Predicate("instrument", "=", "NQ")]))
    entries = [
        {"result_id": "RR-ES-ORIG-F300", "setup_id": es_setups.id, "label": "ES setups", "direction": "original", "risk": FIXED_300, "pareto": True, "d_pass": 55.0},
        {"result_id": "RR-ES-REV-BUF3", "setup_id": es_setups.id, "label": "ES setups", "direction": "reverse", "risk": BUFFER_3, "pareto": True, "d_pass": 41.0},
        {"result_id": "RR-NQ-ORIG-F300", "setup_id": nq_setups.id, "label": "NQ setups", "direction": "original", "risk": FIXED_300, "pareto": False, "d_pass": 33.0},
        {"result_id": "RR-NQ-ORIG-F500", "setup_id": nq_setups.id, "label": "NQ setups", "direction": "original", "risk": FIXED_500, "pareto": False, "d_pass": 30.0},
    ]
    seed_research_run(con, RESEARCH_RUN_ID, entries)
    return {"con": con, "es": es_setups.id, "nq": nq_setups.id, "run_id": RESEARCH_RUN_ID, "entries": entries}


@pytest.fixture(scope="session")
def world():
    built = _make_world()
    yield built
    built["con"].close()


@pytest.fixture(scope="module")
def writable_world():
    """A private copy of the synthetic world for tests that BUILD replay (the shared ``world`` must stay read-only).

    Everything is an in-memory DuckDB: building a layer here writes only to this module's own database.
    """
    built = _make_world()
    yield built
    built["con"].close()


@pytest.fixture(autouse=True)
def _clean_automation_rows(request):
    """Tests may save runs; the shared world must start every test without any."""
    yield
    if "world" in request.fixturenames:
        con = request.getfixturevalue("world")["con"]
        for table in ("automation_results", "automation_runs"):
            exists = con.execute(
                "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchone()[0]
            if exists:
                con.execute(f"DELETE FROM {table}")
    # A Research -> Automation pipeline left running (or finished) by one test must not refuse / answer the next one.
    for name in ("world", "writable_world"):
        if name in request.fixturenames:
            con = request.getfixturevalue(name)["con"]
            if con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'research_automation_pipelines'").fetchone()[0]:
                con.execute("DELETE FROM research_automation_pipelines")


@pytest.fixture
def pools(world):
    """Two more Research runs beside RV2-TESTRUN, each with its own Pareto set and some candidates shared with the others."""
    con, es_setups, nq_setups = world["con"], world["es"], world["nq"]
    run_b = [
        {"result_id": "RB-ES-ORIG-F300", "setup_id": es_setups, "label": "ES setups", "direction": "original", "risk": FIXED_300, "pareto": True, "d_pass": 52.0},
        {"result_id": "RB-ES-ORIG-F500", "setup_id": es_setups, "label": "ES setups", "direction": "original", "risk": FIXED_500, "pareto": True, "d_pass": 50.0},
        {"result_id": "RB-NQ-REV-F300", "setup_id": nq_setups, "label": "NQ setups", "direction": "reverse", "risk": FIXED_300, "pareto": False, "d_pass": 20.0},
    ]
    run_c = [
        {"result_id": "RC-ES-REV-BUF3", "setup_id": es_setups, "label": "ES setups", "direction": "reverse", "risk": BUFFER_3, "pareto": True, "d_pass": 44.0},
        {"result_id": "RC-NQ-ORIG-F300", "setup_id": nq_setups, "label": "NQ setups", "direction": "original", "risk": FIXED_300, "pareto": True, "d_pass": 36.0},
        {"result_id": "RC-ES-ORIG-F300", "setup_id": es_setups, "label": "ES setups", "direction": "original", "risk": FIXED_300, "pareto": False, "d_pass": 31.0},
    ]
    rulebook = {"starting_balance_usd": 50000.0, "profit_target_usd": 3000.0, "max_loss_usd": 2000.0, "trailing_mode": "static",
                "daily_loss_limit_usd": None, "minimum_trading_days": 0}
    seed_research_run(con, "RV2-POOL-B", run_b, config={"rulebook": rulebook, "trading_policy": {"one_trade_per_session": False}})
    seed_research_run(con, "RV2-POOL-C", run_c, config={"rulebook": {**rulebook, "minimum_trading_days": 3}, "target_r": 3.0,
                                                          "trading_policy": {"one_trade_per_session": False}})
    try:
        yield {**world, "b": "RV2-POOL-B", "c": "RV2-POOL-C", "a": world["run_id"]}
    finally:
        for run in ("RV2-POOL-B", "RV2-POOL-C"):
            con.execute("DELETE FROM research_v2_results WHERE run_id = ?", [run])
            con.execute("DELETE FROM research_v2_runs WHERE run_id = ?", [run])


def candidate(setup_id, direction="original", risk=None, **extra) -> dict:
    """A candidate payload shaped like ``ResearchCandidate.to_dict()`` (what the API freezes)."""
    return {"setup_definition_id": setup_id, "direction": direction, "risk_policy": risk or FIXED_300, **extra}


def space(strategies=None, targets=(2.0,), **account) -> dict:
    """Exit + account search space payloads for a small, bounded experiment."""
    return {
        "exit_space": {"target_rs": list(targets), "strategies": strategies or {"fixed_target": {}}},
        "account_space": {"dlls_usd": [None, 600.0], "one_trade_per_session": [False, True], "min_trading_days": [0, 3], **account},
    }


def payload(candidates, strategies=None, targets=(2.0,), **account) -> dict:
    """A complete Automation request body (what the New Automation page sends)."""
    return {
        "candidates": candidates,
        **space(strategies, targets, **account),
        "base_rulebook": {"starting_balance_usd": 50000.0, "profit_target_usd": 3000.0, "max_loss_usd": 2000.0,
                          "trailing_mode": "static", "trailing_lock_threshold_usd": None},
        "execution": {"fee_profile": "prop_firm_standard", "penalty_profile": "moderate", "resolution": "1m"},
        "periods": {"discovery_end": DISCOVERY_END, "confirmation_start": CONFIRMATION_START},
    }
