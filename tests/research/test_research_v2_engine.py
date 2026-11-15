"""Research V2 engine: staged search, anti-leakage freeze, reuse, parity with the manual simulator.

Runs on the synthetic research database (tests/combination_fixtures.py) with exit prices, bar coverage and stored
Reverse outcomes.  Real-data checks live in test_research_v2_real_data.py.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

import src.research.research_v2_engine as engine
from src.research import research_v2_predicates as reg
from src.research import research_v2_search as search
from src.research.research_v2_config import parse_config
from src.research.research_v2_engine import (
    Candidate,
    Evaluator,
    ResearchV2Cancelled,
    ResearchV2CoverageError,
    compute_run_id,
    freeze_hash,
    pareto_flags,
    pareto_layers,
    plan_research_v2,
    result_identity,
    retain,
    run_research_v2,
)
from src.research.path_simulator import build_window_universe
from src.research.setup_simulation import simulate_setup
from src.research.simulation_request import parse_simulation_request
from tests.combination_fixtures import (
    add_original_penalty_results, add_reverse_results, build_combination_db, install_no_replay, prepare_simulation_db,
    synthetic_combination_rows,
)

SMALL_RISK = {"fixed": [200, 400], "buffer": {"divisors": [3], "floors": [300]}}
BASE = {"discovery_end": "2018-12-31", "min_support": 40, "max_depth": 2, "screening_starts": 20, "penalty_profile": "zero",
        "risk": SMALL_RISK}
HISTORICAL = ("setups", "fixed_r_results", "reverse_fixed_r_results", "setup_features", "combination_runs", "combination_results")


def _prepared_db(con):
    prepare_simulation_db(con)
    add_reverse_results(con, profiles=("moderate",), mirror="invert")
    add_original_penalty_results(con, "moderate")
    return con


@pytest.fixture
def db(combination_rows, combination_db, no_replay):
    return _prepared_db(combination_db(combination_rows))


def cfg(**extra):
    return parse_config({**BASE, **extra})


# The exhaustive engine run is deterministic and expensive.  Tests that only INSPECT a run share these immutable,
# module-scoped results (computed once on an identical, untouched database).  Tests that mutate data, spy on the
# engine, cancel, or use a different configuration still run the real engine themselves.


@pytest.fixture(scope="module")
def shared_runs():
    patch = pytest.MonkeyPatch()
    install_no_replay(patch)
    con = _prepared_db(build_combination_db(synthetic_combination_rows()))
    cache: dict[str, tuple] = {}

    def get(name: str, **extra):
        if name not in cache:
            config = cfg(**extra)
            cache[name] = (config, run_research_v2(con, config))
        return cache[name]

    yield get
    con.close()
    patch.undo()


@pytest.fixture
def run(shared_runs):
    return shared_runs("canonical")


def metric_keys(metrics):
    return {k: v for k, v in metrics.items()}


# --- the staged pipeline ----------------------------------------------------------------------------------------


def test_every_row_is_a_full_frozen_setup_risk_direction_candidate(run):
    config, result = run
    assert result.rows
    policy_ids = {p.id for p in config.policies()}
    for row in result.rows:
        assert row["setup_definition_id"].startswith("SD-") and row["risk_policy_id"] in policy_ids
        assert row["direction"] in ("original", "reverse") and row["result_id"].startswith("RV2R-")
        assert row["discovery"]["evaluations"] > 0 and row["confirmation"]["evaluations"] > 0
        assert row["risk_policy"]["label"] and row["setup_label"]
        assert row["frozen_sha256"] == result.metadata["freeze"]["sha256"]


def test_the_counts_add_up_through_every_stage(run):
    config, result = run
    meta = result.metadata
    pairs = meta["search"]["unique_masks"] * meta["risk_policies"] * len(meta["directions"])
    assert meta["setup_risk_direction_pairs"] == pairs and meta["screening"]["pairs_screened"] == pairs
    retention = meta["screening"]["retention"]
    assert retention["screened"] == pairs and retention["kept"] == meta["full_discovery"]["survivors"]
    assert retention["not_dominated"] + retention["dropped_dominated"] == pairs
    assert meta["freeze"]["candidates"] == len(result.rows) == meta["full_discovery"]["survivors"] == meta["confirmation"]["candidates"]
    assert meta["screening"]["simulations"] == pairs * meta["screening"]["starts"]
    assert set(meta["stage_seconds"]) >= {"masks", "replay", "setups", "screening", "retention", "discovery", "freeze", "confirmation", "finalize", "total"}


def test_final_discovery_uses_all_eligible_discovery_starts_and_confirmation_all_confirmation_starts(db, run):
    config, result = run
    discovery = build_window_universe(db, matching_setup_ids=np.array([], dtype=object), target_r=2.0, period_start=None,
                                      period_end=config.discovery_end, period_scope="discovery")
    confirmation = build_window_universe(db, matching_setup_ids=np.array([], dtype=object), target_r=2.0,
                                         period_start=config.confirmation_start, period_end=None, period_scope="confirmation")
    assert len(discovery.eligible_starts) > 100 and len(confirmation.eligible_starts) > 50
    for row in result.rows:
        assert row["discovery"]["evaluations"] == len(discovery.eligible_starts)
        assert row["confirmation"]["evaluations"] == len(confirmation.eligible_starts)
        assert row["screening"]["evaluations"] == config.screening_starts == 20
    meta = result.metadata["period"]
    assert meta["discovery"]["eligible_starts"] == len(discovery.eligible_starts)
    assert meta["confirmation"]["eligible_starts"] == len(confirmation.eligible_starts)


def test_period_boundaries_are_exact(db, run):
    config, result = run
    period = result.metadata["period"]
    assert period["discovery"]["end"] == "2018-12-31" and period["confirmation"]["start"] == "2019-01-01"
    from src.research.path_simulator import get_eligible_start_dates
    from datetime import date, timedelta

    starts = get_eligible_start_dates(date.fromisoformat(period["discovery"]["start"]), date(2018, 12, 31))
    assert max(starts) + timedelta(days=29) <= date(2018, 12, 31)                       # a discovery window never reaches confirmation
    confirm = get_eligible_start_dates(date(2019, 1, 1), date.fromisoformat(period["confirmation"]["end"]))
    assert min(confirm) >= date(2019, 1, 1)                                               # a confirmation window never reaches back


def test_the_screening_sample_is_the_deterministic_evenly_spaced_subset_of_discovery_starts(db, run):
    config, result = run
    from src.research.path_simulator import subsample_start_dates

    discovery = build_window_universe(db, matching_setup_ids=np.array([], dtype=object), target_r=2.0, period_start=None,
                                      period_end=config.discovery_end, period_scope="discovery")
    expected = subsample_start_dates(discovery.eligible_starts, 20)
    info = result.metadata["period"]["screening"]
    assert info["starts"] == 20 and info["first"] == str(expected[0]) and info["last"] == str(expected[-1])
    assert info["of_eligible_discovery_starts"] == len(discovery.eligible_starts)


# --- parity with the manual simulator (the same core) -----------------------------------------------------------


def manual(db, row, period, config, **overrides):
    definition = reg.build_setup_definition(row["predicate_ids"])
    window = ({"start": "", "end": config.discovery_end.isoformat()} if period == "discovery"
              else {"start": config.confirmation_start.isoformat(), "end": ""})
    payload = {
        "setup_definition_id": definition.id, "mode": "prop", "rulebook": overrides.get("rulebook", "custom_50k"), "period": window,
        "risk_policy": {"type": row["risk_policy"]["type"], **row["risk_policy"]["parameters"]},
        "execution_policy": {"direction": row["direction"], "penalty_profile": config.penalty_profile, "fee_profile": config.fee_profile},
        "trading_policy": {"one_trade_per_session": config.one_trade_per_session},
    }
    return simulate_setup(db, parse_simulation_request(payload, db), definition=definition)


def assert_metrics_equal_summary(metrics, summary, support, layers):
    assert metrics["evaluations"] == summary["evaluations"]
    assert (metrics["passed"], metrics["failed"], metrics["expired"]) == (
        summary["counts"]["PASSED"], summary["counts"]["FAILED"], summary["counts"]["EXPIRED"])
    assert (metrics["pass_pct"], metrics["fail_pct"], metrics["expire_pct"]) == (
        summary["pct"]["PASSED"], summary["pct"]["FAILED"], summary["pct"]["EXPIRED"])
    assert metrics["median_days_to_pass"] == summary["pass_days"]["median"]
    assert metrics["median_trades_to_pass"] == summary["trades_to_pass_median"]
    assert metrics["median_terminal_pnl"] == summary["terminal_pnl"]["median"]
    assert metrics["median_max_drawdown_usd"] == summary["max_drawdown_usd"]["median"]
    assert metrics["dll_total_lockouts"] == summary["dll"]["total_lockouts"]
    assert metrics["floor_risk_usage_pct"] == summary["risk"]["pct_trades_at_floor"]
    assert metrics["attempts"] == summary["trade_layers"]["attempts"]
    assert metrics["zero_contract_skips"] == summary["trade_layers"]["skipped_zero_contracts"]
    assert metrics["support"] == support == layers["setup_matches"]


@pytest.mark.parametrize("rulebook", ["custom_50k", {"rulebook_id": "custom_50k", "daily_loss_limit_usd": 300}])
def test_engine_metrics_equal_a_manual_simulation_of_the_same_candidate(db, shared_runs, rulebook):
    config, result = shared_runs("canonical") if rulebook == "custom_50k" else shared_runs("dll300", rulebook=rulebook)
    assert config.rulebook.rulebook_id == "custom_50k"
    rows = sorted(result.rows, key=lambda r: (r["direction"], r["risk_policy_id"], r["result_id"]))
    sample = rows[:: max(1, len(rows) // 12)][:12]
    assert len(sample) >= 6
    for row in sample:
        for period, support in (("discovery", row["discovery_support"]), ("confirmation", row["confirmation_support"])):
            simulated = manual(db, row, period, config, rulebook=rulebook)
            assert_metrics_equal_summary(row[period], simulated["summary"], support, simulated["layers"])
            assert simulated["summary"]["failure_reasons"].keys() <= {"MLL"}                     # DLL is never a failure reason


def test_a_daily_loss_limit_is_a_lockout_not_a_failure_inside_the_search(db, shared_runs):
    config, result = shared_runs("dll300", rulebook={"rulebook_id": "custom_50k", "daily_loss_limit_usd": 300})
    assert result.metadata["prop_simulator_version"] == "2" and result.metadata["config"]["prop_simulator_version"] == "2"
    assert any(row["discovery"]["dll_total_lockouts"] > 0 for row in result.rows)
    for row in result.rows[:6]:
        simulated = manual(db, row, "discovery", config, rulebook=config.rulebook.to_dict())
        assert simulated["summary"]["dll"]["enabled"] and "FAIL_DLL" not in str(simulated["summary"])
        assert row["discovery"]["failed"] == simulated["summary"]["counts"]["FAILED"]


def test_mll_failures_and_expiry_still_partition_every_evaluation(run):
    _, result = run
    for row in result.rows:
        for period in ("discovery", "confirmation"):
            m = row[period]
            assert m["passed"] + m["failed"] + m["expired"] == m["evaluations"]
            assert pytest.approx(m["pass_pct"] + m["fail_pct"] + m["expire_pct"], abs=0.05) == 100.0


def test_one_trade_per_session_is_an_independent_trading_policy(db, run):
    _, free = run
    limited = run_research_v2(db, cfg(one_trade_per_session=True))
    assert free.run_id != limited.run_id and limited.metadata["config"]["trading_policy"] == {"one_trade_per_session": True}
    free_trades = {
        (r["setup_definition_id"], r["risk_policy_id"], r["direction"]): r["discovery"]["trades_taken"]
        for r in free.rows
    }
    shared = [row for row in limited.rows if (row["setup_definition_id"], row["risk_policy_id"], row["direction"]) in free_trades]
    assert shared
    # Preventing a second same-session entry can also prevent an earlier pass/fail, allowing later entries.  The
    # authoritative invariant is explicit policy skips, not a false monotonicity assertion on terminal trade counts.
    assert any(row["discovery"]["trading_policy_skips"] > 0 for row in shared)
    row = next(row for row in shared if row["discovery"]["trading_policy_skips"] > 0)
    simulated = manual(db, row, "discovery", cfg(one_trade_per_session=True))
    assert simulated["simulation"]["trading_policy"]["one_trade_per_session"] is True
    assert row["discovery"]["trades_taken"] == simulated["summary"]["trade_layers"]["taken"]
    assert row["discovery"]["trading_policy_skips"] == simulated["summary"]["trade_layers"]["skipped_trading_policy"]


def test_zero_contract_skips_and_floor_usage_are_reported_not_hidden(run):
    _, result = run
    assert all("zero_contract_rate_pct" in row["discovery"] and "floor_risk_usage_pct" in row["discovery"] for row in result.rows)
    assert any(row["risk_policy"]["type"] == "buffer_divisor" and row["discovery"]["floor_risk_usage_pct"] is not None for row in result.rows)


# --- anti-leakage: discovery chooses, confirmation only measures ------------------------------------------------


def _scramble_confirmation_outcomes(con):
    for table in ("fixed_r_results", "reverse_fixed_r_results", "reverse_slipped_fixed_r_results", "slipped_fixed_r_results"):
        con.execute(f"""
            UPDATE {table} SET outcome = CASE outcome WHEN 'WIN' THEN 'LOSS' WHEN 'LOSS' THEN 'WIN' ELSE outcome END,
                   exit_price = CASE WHEN outcome = 'WIN' THEN 95.0 WHEN outcome = 'LOSS' THEN 110.0 ELSE exit_price END
            WHERE setup_id IN (SELECT setup_id FROM setups WHERE session_date >= DATE '2019-01-01')""")


def test_the_search_uses_discovery_only_changing_confirmation_outcomes_changes_nothing_it_chose(db, run):
    _, before = run                                                                 # the same search on the untouched data
    _scramble_confirmation_outcomes(db)
    after = run_research_v2(db, cfg())
    assert before.run_id == after.run_id                                           # identity ignores outcomes: same frozen search space
    assert before.metadata["freeze"]["sha256"] == after.metadata["freeze"]["sha256"]
    assert [r["result_id"] for r in before.rows] == [r["result_id"] for r in after.rows]
    for a, b in zip(before.rows, after.rows):
        assert a["screening"] == b["screening"] and a["discovery"] == b["discovery"] and a["pareto_discovery"] == b["pareto_discovery"]
    assert before.metadata["screening"]["retention"] == after.metadata["screening"]["retention"]
    assert any(a["confirmation"] != b["confirmation"] for a, b in zip(before.rows, after.rows))   # confirmation did respond


def test_changing_discovery_outcomes_can_change_what_is_chosen(db, run):
    _, before = run
    for table in ("fixed_r_results", "reverse_fixed_r_results"):
        db.execute(f"""UPDATE {table} SET outcome = CASE outcome WHEN 'WIN' THEN 'LOSS' WHEN 'LOSS' THEN 'WIN' ELSE outcome END,
                       exit_price = CASE WHEN outcome = 'WIN' THEN 95.0 WHEN outcome = 'LOSS' THEN 110.0 ELSE exit_price END
                       WHERE setup_id IN (SELECT setup_id FROM setups WHERE session_date < DATE '2019-01-01')""")
    after = run_research_v2(db, cfg())
    assert [r["discovery"] for r in before.rows] != [r["discovery"] for r in after.rows]


def test_confirmation_evaluates_only_the_frozen_candidates_with_no_selection_or_tuning(db, monkeypatch):
    calls = []
    original = Evaluator.map

    def spy(self, name, tasks, **kwargs):
        calls.append((name, [tuple(t) if not isinstance(t, tuple) else t for t in tasks]))
        return original(self, name, tasks, **kwargs)

    monkeypatch.setattr(Evaluator, "map", spy)
    result = run_research_v2(db, cfg())
    names = [name for name, _ in calls]
    assert names == ["screen", "full", "full"]                                      # screen once; discovery; confirmation: nothing else
    discovery_tasks, confirmation_tasks = calls[1][1], calls[2][1]
    assert {t[4] for t in discovery_tasks} == {"discovery"} and {t[4] for t in confirmation_tasks} == {"confirmation"}
    frozen = {(tuple(r["predicate_ids"]), r["direction"], r["risk_policy_id"]) for r in result.rows}
    # the confirmation grid is exactly the frozen set: same setups, same directions, same risk policies
    confirmed = set()
    candidates = {t[0]: t for t in confirmation_tasks}
    for setup_index, bits, direction, policy_ids, period, support in confirmation_tasks:
        for policy_id in policy_ids:
            confirmed.add((setup_index, direction, policy_id))
    discovered = set()
    for setup_index, bits, direction, policy_ids, period, support in discovery_tasks:
        for policy_id in policy_ids:
            discovered.add((setup_index, direction, policy_id))
    assert confirmed == discovered and len(confirmed) == len(result.rows) and frozen


def test_the_freeze_hash_is_recorded_before_confirmation_and_reverified_after(db, run):
    config, result = run
    frozen = result.metadata["freeze"]
    assert frozen["frozen_before_confirmation"] is True and frozen["verified_after_confirmation"] is True
    candidates = [Candidate(r["result_id"], 0, r["setup_definition_id"], tuple(r["predicate_ids"]), (), r["risk_policy_id"], r["direction"])
                  for r in result.rows]
    assert freeze_hash(candidates) == frozen["sha256"]
    tampered = list(candidates)
    tampered[0] = Candidate(tampered[0].result_id, 0, tampered[0].setup_definition_id, tampered[0].predicate_ids, (),
                            tampered[0].risk_policy_id, "reverse" if tampered[0].direction == "original" else "original")
    assert freeze_hash(tampered) != frozen["sha256"]                                  # changing any one of the three breaks the hash


def test_a_frozen_candidate_is_immutable():
    candidate = Candidate("RV2R-x", 0, "SD-x", ("candle.2",), (), "RP-x", "original")
    with pytest.raises(Exception):
        candidate.direction = "reverse"                                                  # type: ignore[misc]
    with pytest.raises(Exception):
        candidate.risk_policy_id = "RP-y"                                                # type: ignore[misc]


def test_confirmation_never_influences_the_pareto_flags_or_the_ranking_inputs(run):
    _, result = run
    flags = pareto_flags([r["discovery"]["pass_pct"] for r in result.rows], [r["discovery"]["fail_pct"] for r in result.rows])
    assert flags == [r["pareto_discovery"] for r in result.rows]


# --- directions, reuse, identity --------------------------------------------------------------------------------


@pytest.mark.parametrize("directions", [["original"], ["reverse"], ["original", "reverse"]])
def test_research_can_select_original_only_reverse_only_or_both(shared_runs, directions):
    _, result = shared_runs("canonical") if directions == ["original", "reverse"] else shared_runs("dir:" + directions[0], directions=directions)
    assert {r["direction"] for r in result.rows} <= set(directions)
    assert result.metadata["directions"] == directions
    pairs = result.metadata["search"]["unique_masks"] * result.metadata["risk_policies"] * len(directions)
    assert result.metadata["setup_risk_direction_pairs"] == pairs


def test_original_and_reverse_share_the_setup_masks_opportunity_order_and_start_universe(db, run):
    _, result = run
    by_setup: dict[str, dict[str, dict]] = {}
    for row in result.rows:
        by_setup.setdefault(row["setup_definition_id"], {}).setdefault(row["direction"], row)
    both = [rows for rows in by_setup.values() if len(rows) == 2]
    assert both, "the synthetic search should retain a setup under both directions"
    for rows in both:
        a, b = rows["original"], rows["reverse"]
        assert (a["discovery_support"], a["confirmation_support"], a["total_support"]) == (b["discovery_support"], b["confirmation_support"], b["total_support"])
        assert a["discovery"]["evaluations"] == b["discovery"]["evaluations"]
        assert a["confirmation"]["evaluations"] == b["confirmation"]["evaluations"]
        assert a["predicate_ids"] == b["predicate_ids"] and a["aliases"] == b["aliases"]
        assert result_identity(a["run_id"], a["setup_definition_id"], a["risk_policy_id"], "original") != \
               result_identity(b["run_id"], b["setup_definition_id"], b["risk_policy_id"], "reverse")


def test_masks_are_built_once_and_each_setup_book_is_cut_once_per_direction_for_all_risks(db, monkeypatch):
    built = []
    real_build = engine.build_mask_universe
    monkeypatch.setattr(engine, "build_mask_universe", lambda *a, **k: built.append(1) or real_build(*a, **k))
    cuts = []
    real_book = engine.SharedState.book
    monkeypatch.setattr(engine.SharedState, "book", lambda self, direction, bits: cuts.append((direction, bits)) or real_book(self, direction, bits))
    result = run_research_v2(db, cfg())
    assert len(built) == 1
    setups = result.metadata["search"]["unique_masks"]
    screening_cuts = setups * 2                                                       # directions, NOT directions x risk policies
    assert len(cuts) >= screening_cuts
    assert len([c for c in cuts]) < setups * 2 * result.metadata["risk_policies"] * 3  # far fewer cuts than simulations
    assert len(set(cuts)) <= setups * 2


def test_the_setup_mask_does_not_depend_on_the_risk_policy_or_direction(db):
    config = cfg()
    plan = plan_research_v2(db, config)
    other = plan_research_v2(db, cfg(risk={"fixed": [100]}, directions=["original"]))
    assert [(c.predicate_ids, c.bits) for c in plan.outcome.candidates] == [(c.predicate_ids, c.bits) for c in other.outcome.candidates]


def test_result_identity_is_deterministic_and_ignores_names(db, run):
    first, second = run[1], run_research_v2(db, cfg())                              # shared run vs an independent rerun
    assert first.run_id == second.run_id and [r["result_id"] for r in first.rows] == [r["result_id"] for r in second.rows]
    row = first.rows[0]
    assert row["result_id"] == result_identity(first.run_id, row["setup_definition_id"], row["risk_policy_id"], row["direction"])
    assert row["setup_definition_id"] == reg.build_setup_definition(row["predicate_ids"], name="another name").id
    assert result_identity("RV2-other", row["setup_definition_id"], row["risk_policy_id"], row["direction"]) != row["result_id"]
    assert len({r["result_id"] for r in first.rows}) == len(first.rows)
    assert compute_run_id(db, cfg()) == first.run_id


def test_a_setup_candidate_always_carries_the_fixed_origin_conditions(run):
    _, result = run
    for row in result.rows[:10]:
        setup = reg.full_setup_conditions(row["predicate_ids"])
        assert len(setup["required"]) == 2 and setup["total"] == 2 + len(row["predicate_ids"])
        assert len(reg.build_setup_definition(row["predicate_ids"]).predicates) == setup["total"]


def test_baseline_and_aliases_are_reported(run):
    _, result = run
    assert result.metadata["search"]["by_depth"][0]["frequent"] == 1       # origin-only baseline was searched
    assert all(isinstance(row["aliases"], list) for row in result.rows)
    assert all(row["is_baseline"] == (row["predicate_ids"] == []) for row in result.rows)
    assert result.metadata["search"]["identical_mask_collapses"] >= 0


# --- coverage: explicit, never a fallback ------------------------------------------------------------------------


def test_missing_reverse_replay_stops_the_run_with_an_explicit_error_naming_the_remedy(db):
    db.execute("DROP TABLE reverse_slipped_fixed_r_results")
    db.execute("DELETE FROM reverse_fixed_r_results")
    with pytest.raises(ResearchV2CoverageError) as raised:
        run_research_v2(db, cfg(directions=["reverse"]))
    assert raised.value.coverage["direction"] == "reverse" and raised.value.coverage["status"] == "missing"
    with pytest.raises(ResearchV2CoverageError):
        run_research_v2(db, cfg())                                                       # "both" never silently runs Original only
    with pytest.raises(ResearchV2CoverageError):
        plan_research_v2(db, cfg(directions=["reverse"]))
    assert run_research_v2(db, cfg(directions=["original"])).rows


def test_missing_reverse_penalty_replay_names_the_cli_command(db):
    db.execute("DELETE FROM reverse_slipped_fixed_r_results")
    with pytest.raises(ResearchV2CoverageError) as raised:
        run_research_v2(db, cfg(directions=["reverse"], penalty_profile="moderate"))
    assert "build-reverse-execution" in str(raised.value) and raised.value.coverage["profile"] == "moderate"
    assert run_research_v2(db, cfg(directions=["reverse"], penalty_profile="zero")).rows


def test_the_moderate_penalty_default_runs_for_both_directions_when_stored(db):
    result = run_research_v2(db, cfg(penalty_profile="moderate"))
    assert {r["direction"] for r in result.rows} == {"original", "reverse"}
    assert result.metadata["config"]["penalty_profile"] == "moderate"


def test_partial_coverage_is_counted_not_dropped_silently(db):
    victims = [r[0] for r in db.execute("SELECT setup_id FROM reverse_fixed_r_results ORDER BY setup_id LIMIT 5").fetchall()]
    db.execute("DELETE FROM reverse_fixed_r_results WHERE setup_id IN (SELECT unnest(?))", [victims])
    db.execute("DELETE FROM reverse_slipped_fixed_r_results WHERE setup_id IN (SELECT unnest(?))", [victims])
    plan = plan_research_v2(db, cfg(penalty_profile="moderate"))
    reverse, original = plan.coverage["reverse"], plan.coverage["original"]
    assert reverse["status"] == "partial" and reverse["without_stored_outcome"] >= 5
    assert original["with_stored_outcome"] > reverse["with_stored_outcome"]


# --- planning, cancellation, safety -----------------------------------------------------------------------------


def test_the_plan_sizes_the_search_without_simulating_anything(db, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("planning must not simulate an account")

    monkeypatch.setattr(engine, "simulate_prop_start_paths", forbidden)
    plan = plan_research_v2(db, cfg())
    data = plan.to_dict()
    assert data["setup_risk_direction_pairs"] == len(plan.outcome.candidates) * 3 * 2
    assert data["screening_simulations"] == data["setup_risk_direction_pairs"] * 20
    assert data["search"]["by_depth"][3 - 1]["raw"] == 120
    # The synthetic stream deliberately includes entries without a tradeable stored outcome.  Planning must
    # surface that partial coverage rather than pretending every opportunity has a replay row.
    assert data["replay_coverage"]["original"]["status"] == "partial"
    assert data["replay_coverage"]["original"]["without_stored_outcome"] > 0
    assert data["period"]["screening"]["starts"] == 20 and data["limits"]["max_pairs"] > 0


def test_a_run_can_be_cancelled_and_leaves_no_trace(db):
    from src.research import research_v2_store as store

    state = {"checks": 0}

    def cancel():
        state["checks"] += 1
        return state["checks"] > 6

    with pytest.raises(ResearchV2Cancelled):
        run_research_v2(db, cfg(), cancel_check=cancel)
    assert not db.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'research_v2_runs'").fetchone()[0] or \
        db.execute("SELECT count(*) FROM research_v2_runs").fetchone()[0] == 0


def test_a_run_changes_no_historical_table(db):
    from src.research import research_v2_store as store

    before = {t: db.execute(f"SELECT count(*), sum(hash(setup_id)) FROM {t}").fetchone() for t in HISTORICAL if t.startswith(("setups", "fixed", "reverse", "setup_features"))}
    result = run_research_v2(db, cfg())                                              # a real run: the claim is about running
    store.save_run(db, result, runtime_seconds=1.0)
    after = {t: db.execute(f"SELECT count(*), sum(hash(setup_id)) FROM {t}").fetchone() for t in before}
    assert before == after
    assert db.execute("SELECT count(*) FROM research_v2_results").fetchone()[0] == len(result.rows)


def test_progress_reports_every_stage_in_order(db):
    seen = []
    run_research_v2(db, cfg(), progress=lambda stage, message, fraction, done, total: seen.append(stage))
    order = [stage for i, stage in enumerate(seen) if i == 0 or seen[i - 1] != stage]
    assert order == ["masks", "replay", "setups", "screening", "retention", "discovery", "freeze", "confirmation", "finalize"]


def test_an_unreachable_minimum_support_leaves_only_the_baseline(db):
    result = run_research_v2(db, cfg(min_support=10 ** 9, max_depth=3))
    assert result.metadata["search"]["unique_masks"] == 1 and result.rows
    assert all(row["predicate_ids"] == [] and row["is_baseline"] for row in result.rows)
    assert result.metadata["search"]["by_depth"][1]["frequent"] == 0


def test_parallel_workers_give_identical_results_to_the_serial_run(db, run):
    assert run[0].workers == 1
    serial = run[1]
    parallel = run_research_v2(db, cfg(workers=2))
    assert serial.run_id == parallel.run_id
    assert [(r["result_id"], r["screening"], r["discovery"], r["confirmation"], r["pareto_discovery"]) for r in serial.rows] == \
           [(r["result_id"], r["screening"], r["discovery"], r["confirmation"], r["pareto_discovery"]) for r in parallel.rows]
    assert serial.metadata["freeze"]["sha256"] == parallel.metadata["freeze"]["sha256"]


# --- retention and Pareto (pure) --------------------------------------------------------------------------------


def brute_pareto(points):
    flags = []
    for i, (p, f) in enumerate(points):
        dominated = any((q >= p and g <= f) and (q > p or g < f) for j, (q, g) in enumerate(points) if j != i)
        flags.append(not dominated)
    return flags


def test_pareto_flags_match_brute_force_including_ties():
    rng = np.random.default_rng(5)
    for _ in range(40):
        points = [(float(rng.integers(0, 12)), float(rng.integers(0, 12))) for _ in range(30)]
        assert pareto_flags([p for p, _ in points], [f for _, f in points]) == brute_pareto(points)
    assert pareto_flags([5, 5], [5, 5]) == [True, True]


def test_pareto_layers_order_candidates_by_successive_fronts():
    pass_pct, fail_pct = [10, 20, 20, 5, 30, 1], [50, 60, 40, 10, 70, 2]
    order = pareto_layers(pass_pct, fail_pct, 6)
    assert sorted(order) == list(range(6))
    front = {i for i, f in enumerate(pareto_flags(pass_pct, fail_pct)) if f}
    assert set(order[: len(front)]) == front
    assert len(pareto_layers(pass_pct, fail_pct, 3)) == 3


def test_retention_drops_only_combinations_clearly_dominated_by_more_than_the_sampling_margin():
    # margin for 100 starts at z=2 is 10 percentage points on BOTH objectives
    rows = [(30.0, 40.0), (29.0, 41.0), (18.0, 52.0), (19.0, 25.0), (5.0, 60.0), (30.0, 38.0), (12.0, 70.0)]
    result = retain(rows, 100, z=2.0, cap=100)
    assert result["margin_pct"] == 10.0
    kept = set(result["kept"])
    assert 1 in kept                                   # slightly lower pass rate than another row: NOT dropped on that alone
    assert 0 in kept and 5 in kept and 3 in kept
    assert 6 not in kept and 4 not in kept and 2 not in kept                  # clearly dominated by (30,38)/(19,25) on both objectives
    assert result["not_dominated"] + result["dropped_dominated"] == len(rows) and result["capped"] is False


def test_a_candidate_with_a_slightly_lower_pass_rate_is_never_dropped_for_that_alone():
    rows = [(20.0 - 0.5 * i, 80.0) for i in range(10)]
    assert retain(rows, 100, z=2.0, cap=100)["kept"] == list(range(10))


def test_retention_is_wider_with_fewer_screening_starts_and_capped_by_pareto_layers():
    rows = [(float(p), float(p)) for p in range(0, 100, 2)] + [(float(p), 100.0) for p in range(0, 50, 5)]
    wide = retain(rows, 25, z=2.0, cap=1000)
    narrow = retain(rows, 400, z=2.0, cap=1000)
    assert wide["margin_pct"] > narrow["margin_pct"] and len(wide["kept"]) >= len(narrow["kept"])
    capped = retain(rows, 400, z=2.0, cap=10)
    assert capped["capped"] is True and len(capped["kept"]) == 10
    front = {i for i, f in enumerate(pareto_flags([r[0] for r in rows], [r[1] for r in rows])) if f}
    assert set(capped["kept"]) <= set(range(len(rows))) and len(front & set(capped["kept"])) == min(len(front), 10)
    assert retain([], 100, z=2.0, cap=10)["kept"] == []


def test_retention_is_deterministic_and_does_not_use_confirmation():
    rng = np.random.default_rng(9)
    rows = [(float(rng.random() * 40), float(40 + rng.random() * 60)) for _ in range(300)]
    assert retain(rows, 100, z=2.0, cap=50) == retain(list(rows), 100, z=2.0, cap=50)
