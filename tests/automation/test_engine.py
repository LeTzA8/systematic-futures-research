"""Automation engine on the synthetic world (real one-minute bars, stored fixed-R tables, saved setups).

The highest-priority invariant: an Automation result is the normal Prop simulator result for the same frozen candidate,
deployment and period.  These tests run the real engine, the real coverage preflight, the real runner and the real generic
simulation service (``simulate_setup``) against one database and compare them exactly -- for the stored fixed target AND for
every managed exit strategy (generated from the bars), in both directions.
"""

from __future__ import annotations

import json
import time
from datetime import date

import pytest

from src.automation import runner, store
from src.automation.config import parse_automation_config
from src.automation.coverage import AutomationCoverageError
from src.automation.engine import (
    AutomationCancelled, frozen_deployment, plan_automation, reconstruct_result_detail, run_automation,
)
from src.automation.grid import candidate_groups, iter_deployments
from src.research.setup_matches import PeriodBounds, load_definition_or_raise, resolve_setup_matches
from src.research.setup_simulation import simulate_setup
from src.research.simulation_request import parse_simulation_request
from tests.automation.conftest import (
    BUFFER_3, CONFIRMATION_START, DISCOVERY_END, FIXED_300, FIXED_500, candidate, payload,
)

STRATEGIES = {
    "fixed_target": {},
    "break_even": {"be_arm_rs": [1.0]},
    "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]},
    "prev_bar_trail": {"trail_arm_rs": [1.0]},
    "be_then_trail": {"be_arm_rs": [0.5], "trail_arm_rs": [1.0], "trail_modes": ["prev_bar"]},
    "profit_lock": {"lock_arm_rs": [1.0], "lock_rs": [0.5]},
}


def _canon(value) -> str:
    """Order-independent, NaN-safe canonical form for exact comparison."""
    return json.dumps(value, sort_keys=True, default=str)


def _standard_simulation(world, config, row, period: str) -> dict:
    """The same frozen deployment, run through the normal Prop Simulate service."""
    periods = config.periods.to_dict()
    window = (
        {"start": periods["discovery_start"], "end": periods["discovery_end"]} if period == "discovery"
        else {"start": periods["confirmation_start"], "end": periods["confirmation_end"]}
    )
    base = config.base_rulebook
    execution = {"direction": row["direction"], "fee_profile": config.execution.fee_profile,
                 "penalty_profile": config.execution.penalty_profile}
    if row["exit"]["strategy"] != "fixed_target":
        execution["exit_management"] = {k: v for k, v in row["exit"].items() if k not in ("policy_id", "strategy_label", "label")}
    request = {
        "setup_definition_id": row["setup_definition_id"], "mode": "prop", "period": window, "starts_mode": "all",
        "trading_policy": {"one_trade_per_session": row["one_trade_per_session"]},
        "execution_policy": execution,
        "replay_policy": {"target_r": row["target_r"], "execution_model_version": "v1", "resolution": "1m"},
        "risk_policy": {"type": row["risk_policy"]["type"], **row["risk_policy"]["parameters"]},
        "rulebook": {
            "starting_balance_usd": base.starting_balance_usd, "profit_target_usd": base.profit_target_usd,
            "max_loss_usd": base.max_loss_usd, "trailing_mode": base.trailing_mode,
            "trailing_lock_threshold_usd": base.trailing_lock_threshold_usd,
            "daily_loss_limit_usd": row["dll_usd"], "minimum_trading_days": row["minimum_trading_days"],
        },
        "include_paths": True,
    }
    return simulate_setup(world["con"], parse_simulation_request(request, world["con"]))


@pytest.fixture(scope="module")
def swept(world):
    """Three fixed candidates x six exit strategies x eight account configurations, evaluated by the engine once."""
    config = parse_automation_config(payload(
        [candidate(world["es"], "original", FIXED_300, setup_label="ES setups"),
         candidate(world["es"], "reverse", BUFFER_3, setup_label="ES setups"),
         candidate(world["nq"], "original", FIXED_500, setup_label="NQ setups")],
        strategies=STRATEGIES))
    result = run_automation(world["con"], config)
    return {**world, "config": config, "result": result}


def test_the_engine_evaluates_every_candidate_times_every_valid_configuration(swept):
    config, result = swept["config"], swept["result"]
    assert len(result.rows) == 3 * 6 * 8 == config.size()["total_configurations"] == 144
    assert len({row["result_id"] for row in result.rows}) == len(result.rows)
    assert [row["config_index"] for row in result.rows] == list(range(144))
    assert result.metadata["total_configurations"] == 144 and result.metadata["candidate_count"] == 3
    assert result.metadata["discovery_starts_count"] > 0 and result.metadata["confirmation_starts_count"] > 0
    assert result.metadata["managed_exit_version"] == "managed-exit-v1" and result.metadata["automation_version"] == 2


def test_rows_carry_the_fixed_candidate_and_it_is_never_altered_by_the_sweep(swept):
    config = swept["config"]
    by_candidate: dict[str, set] = {}
    for row in swept["result"].rows:
        by_candidate.setdefault(row["candidate_key"], set()).add((row["setup_definition_id"], row["direction"], _canon(row["risk_policy"]["parameters"])))
        assert row["risk_policy"]["type"] in ("fixed", "buffer_divisor")
    assert len(by_candidate) == 3 and all(len(v) == 1 for v in by_candidate.values())
    expected = {c.candidate_key(): (c.setup_definition_id, c.direction, _canon(c.risk_policy.semantic()["parameters"])) for c in config.candidates}
    assert {k: next(iter(v)) for k, v in by_candidate.items()} == expected
    # Swept dimensions really vary; candidate dimensions do not.
    assert {row["exit"]["strategy"] for row in swept["result"].rows} == set(STRATEGIES)
    assert {row["dll_usd"] for row in swept["result"].rows} == {None, 600.0}


def test_a_fixed_target_result_equals_the_generic_prop_simulation_for_both_periods(swept):
    """Discovery and Confirmation: the whole summary (counts, pct, P&L distribution, drawdown, DLL) is identical."""
    rows = [r for r in swept["result"].rows if r["exit"]["strategy"] == "fixed_target"]
    assert len(rows) == 3 * 8
    for row in rows:
        for period in ("discovery", "confirmation"):
            standard = _standard_simulation(swept, swept["config"], row, period)
            assert standard["summary"] is not None
            assert _canon(row[f"{period}_metrics"]) == _canon(standard["summary"]), (row["config_index"], period)
            assert row[f"{period}_metrics"]["evaluations"] == len(standard["paths"]) == standard["eligible_start_count"]


@pytest.mark.parametrize("strategy", [s for s in STRATEGIES if s != "fixed_target"])
def test_a_managed_exit_result_equals_the_generic_prop_simulation_with_the_same_exit(swept, strategy):
    """Break-even, trails and profit lock reach the account through the very same shared path Simulate uses."""
    rows = [r for r in swept["result"].rows if r["exit"]["strategy"] == strategy]
    assert len(rows) == 3 * 8
    # Both directions, with and without the swept account rules: first and last of each candidate's rows.
    picked = []
    for key in {r["candidate_key"] for r in rows}:
        mine = [r for r in rows if r["candidate_key"] == key]
        picked += [mine[0], mine[-1]]
    assert {r["direction"] for r in picked} == {"original", "reverse"}
    for row in picked:
        for period in ("discovery", "confirmation"):
            standard = _standard_simulation(swept, swept["config"], row, period)
            assert _canon(row[f"{period}_metrics"]) == _canon(standard["summary"]), (strategy, row["config_index"], period)


def test_managed_and_fixed_targets_genuinely_differ_and_the_account_rules_really_matter(swept):
    rows = swept["result"].rows
    one = {(r["candidate_key"], r["exit"]["policy_id"], r["dll_usd"], r["one_trade_per_session"], r["minimum_trading_days"]): r for r in rows}
    keys = {r["candidate_key"] for r in rows}
    lon = next(k for k in keys if any(r["candidate_key"] == k and r["direction"] == "original" and r["setup_label"] == "ES setups" for r in rows))
    fixed = next(r for r in rows if r["candidate_key"] == lon and r["exit"]["strategy"] == "fixed_target")
    trail = next(r for r in rows if r["candidate_key"] == lon and r["exit"]["strategy"] == "r_trail")
    assert fixed["discovery_metrics"]["counts"] != trail["discovery_metrics"]["counts"] or fixed["discovery_metrics"]["terminal_pnl"] != trail["discovery_metrics"]["terminal_pnl"]
    base = one[(lon, fixed["exit"]["policy_id"], None, False, 0)]
    limited = one[(lon, fixed["exit"]["policy_id"], None, True, 0)]
    assert limited["discovery_metrics"]["trade_layers"]["skipped_trading_policy"] > 0 == base["discovery_metrics"]["trade_layers"]["skipped_trading_policy"]
    assert one[(lon, fixed["exit"]["policy_id"], 600.0, False, 0)]["frozen_rulebook"]["daily_loss_limit_usd"] == 600.0
    assert one[(lon, fixed["exit"]["policy_id"], None, False, 3)]["frozen_rulebook"]["minimum_trading_days"] == 3
    # Reverse is a different replay, not the Original numbers relabelled.
    rev = next(r for r in rows if r["direction"] == "reverse" and r["exit"]["strategy"] == "fixed_target")
    assert rev["discovery_metrics"]["counts"] != fixed["discovery_metrics"]["counts"]


def test_every_result_records_how_its_trades_ended_including_ambiguous_and_open(swept):
    for row in swept["result"].rows:
        mix = row["replay_mix"]
        assert mix["trades"] > 100 and sum(mix["counts"].values()) == mix["trades"]
        assert 0 <= mix["ambiguous_pct"] <= 100 and 0 <= mix["no_exit_pct"] <= 100
    managed = next(r for r in swept["result"].rows if r["exit"]["strategy"] == "r_trail")
    assert "MANAGED_EXIT" in managed["replay_mix"]["counts"]
    fixed = next(r for r in swept["result"].rows if r["exit"]["strategy"] == "fixed_target")
    assert "MANAGED_EXIT" not in fixed["replay_mix"]["counts"]


@pytest.mark.parametrize("strategy", ["fixed_target", "be_then_trail"])
def test_the_reconstruction_equals_the_generic_simulation_including_the_trade_book(swept, strategy):
    """The on-demand detail view is the Simulate result: paths, account paths, representatives and trade count."""
    run_record = {"run_id": swept["result"].run_id, "setup_definition_id": "(multiple setups)", "config": swept["config"].canonical()}
    for row in [r for r in swept["result"].rows if r["exit"]["strategy"] == strategy][:: 11][:3]:
        full = {**row, "run_id": run_record["run_id"]}
        for period in ("discovery", "confirmation"):
            detail = reconstruct_result_detail(swept["con"], run_record, full, period=period)
            standard = _standard_simulation(swept, swept["config"], row, period)
            for key in ("summary", "paths", "account_paths", "representative_paths", "eligible_start_count",
                        "selected_start_count", "trade_count", "target_r", "fee_profile", "penalty_profile"):
                assert _canon(detail[key]) == _canon(standard[key]), (row["config_index"], period, key)
            assert detail["candidate"]["direction"] == row["direction"]
            assert detail["deployment"]["exit"]["strategy"] == strategy
            assert _canon(detail["summary"]) == _canon(row[f"{period}_metrics"])         # and equals the stored summary


def test_all_eligible_account_paths_are_reconstructed_never_a_sample(swept):
    run_record = {"run_id": swept["result"].run_id, "setup_definition_id": "x", "config": swept["config"].canonical()}
    row = swept["result"].rows[5]
    detail = reconstruct_result_detail(swept["con"], run_record, row, period="discovery")
    assert len(detail["paths"]) == detail["eligible_start_count"] == detail["selected_start_count"] == row["discovery_metrics"]["evaluations"]
    assert detail["account_paths"]["path_count"] == len(detail["paths"])
    assert "terminal_balance_distribution" in detail["summary"] and "dll" in detail["summary"]


def test_the_two_period_match_sets_partition_the_whole_stream(swept):
    con = swept["con"]
    setup = load_definition_or_raise(con, swept["es"])
    whole = len(resolve_setup_matches(con, setup))
    in_discovery = len(resolve_setup_matches(con, setup, period=PeriodBounds(None, date.fromisoformat(DISCOVERY_END))))
    in_confirmation = len(resolve_setup_matches(con, setup, period=PeriodBounds(date.fromisoformat(CONFIRMATION_START), None)))
    assert 0 < in_discovery < whole and 0 < in_confirmation < whole and in_discovery + in_confirmation == whole


def test_confirmation_never_influences_discovery_or_the_selection(world):
    """Same frozen configuration with a different Confirmation window: Discovery results are bit-identical."""
    base = payload([candidate(world["es"], "original", FIXED_300)], strategies={"fixed_target": {}, "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]}})
    first = run_automation(world["con"], parse_automation_config(base))
    shorter = {**base, "periods": {"discovery_end": DISCOVERY_END, "confirmation_start": CONFIRMATION_START, "confirmation_end": "2018-12-31"}}
    second = run_automation(world["con"], parse_automation_config(shorter))
    assert [_canon(r["discovery_metrics"]) for r in first.rows] == [_canon(r["discovery_metrics"]) for r in second.rows]
    assert [_canon(r["confirmation_metrics"]) for r in first.rows] != [_canon(r["confirmation_metrics"]) for r in second.rows]
    assert first.run_id != second.run_id


def test_a_batch_equals_the_sum_of_its_candidates_run_alone(world, swept):
    """N candidates x M configurations: every batch row equals the same deployment evaluated in a one-candidate run."""
    batch = {(r["candidate_key"], r["exit"]["policy_id"], r["dll_usd"], r["one_trade_per_session"], r["minimum_trading_days"]): r
             for r in swept["result"].rows}
    for cand in swept["config"].candidates[1:2]:
        alone = parse_automation_config(payload([cand.to_dict()], strategies=STRATEGIES))
        for r in run_automation(world["con"], alone).rows:
            twin = batch[(r["candidate_key"], r["exit"]["policy_id"], r["dll_usd"], r["one_trade_per_session"], r["minimum_trading_days"])]
            assert _canon(r["discovery_metrics"]) == _canon(twin["discovery_metrics"])
            assert _canon(r["confirmation_metrics"]) == _canon(twin["confirmation_metrics"])


def test_candidates_sharing_a_setup_and_direction_share_every_trade_book(world, monkeypatch):
    """Two risk policies on the same (setup, direction): each exit configuration's replay is built ONCE, not once per candidate."""
    import src.automation.engine as engine

    calls = {"stored": 0, "managed": 0}
    real_stored, real_managed = engine.load_prop_trades, engine.load_managed_prop_trades
    monkeypatch.setattr(engine, "load_prop_trades", lambda *a, **k: (calls.__setitem__("stored", calls["stored"] + 1), real_stored(*a, **k))[1])
    monkeypatch.setattr(engine, "load_managed_prop_trades", lambda *a, **k: (calls.__setitem__("managed", calls["managed"] + 1), real_managed(*a, **k))[1])
    config = parse_automation_config(payload(
        [candidate(world["es"], "original", FIXED_300), candidate(world["es"], "original", FIXED_500),
         candidate(world["es"], "reverse", FIXED_300)],
        strategies={"fixed_target": {}, "break_even": {"be_arm_rs": [1.0]}, "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]}}))
    groups = candidate_groups(config)
    assert [len(g.candidates) for g in groups] == [2, 1]
    result = run_automation(world["con"], config)
    assert len(result.rows) == 3 * 3 * 8
    assert calls == {"stored": 2 * 1, "managed": 2 * 2}               # (setup, direction) groups x exit configurations
    # ... and the two risk policies still got their own, different account results.
    fixed = [r for r in result.rows if r["exit"]["strategy"] == "fixed_target" and r["direction"] == "original" and r["dll_usd"] is None
             and not r["one_trade_per_session"] and r["minimum_trading_days"] == 0]
    assert len(fixed) == 2 and _canon(fixed[0]["discovery_metrics"]) != _canon(fixed[1]["discovery_metrics"])


def test_original_and_reverse_of_one_setup_load_the_bars_once_and_change_no_result(world, monkeypatch):
    """Direction only changes the geometry, never the bars: both directions of a setup share one loaded source."""
    import src.automation.engine as engine

    builds: list[str] = []
    real_source = engine.ManagedReplaySource

    class CountingSource(real_source):
        def __init__(self, con, setup_ids, **kwargs):
            builds.append(",".join(sorted(setup_ids))[:40])
            super().__init__(con, setup_ids, **kwargs)

    monkeypatch.setattr(engine, "ManagedReplaySource", CountingSource)
    strategies = {"break_even": {"be_arm_rs": [1.0]}, "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]}}
    both = parse_automation_config(payload(
        [candidate(world["es"], "original", FIXED_300), candidate(world["es"], "reverse", FIXED_300),
         candidate(world["nq"], "original", FIXED_300)], strategies=strategies))
    assert [(g.setup_definition_id, g.direction) for g in candidate_groups(both)] == sorted(
        [(world["es"], "original"), (world["es"], "reverse"), (world["nq"], "original")])
    shared = run_automation(world["con"], both)
    assert len(builds) == 2                                           # ES once for both directions, NQ once
    builds.clear()
    alone = run_automation(world["con"], parse_automation_config(payload(
        [candidate(world["es"], "reverse", FIXED_300)], strategies=strategies)))
    assert len(builds) == 1
    reverse_in_batch = [r for r in shared.rows if r["direction"] == "reverse"]
    assert len(reverse_in_batch) == len(alone.rows) > 0
    key = lambda r: _canon([r["exit"], r["dll_usd"], r["one_trade_per_session"], r["minimum_trading_days"]])  # noqa: E731
    for mine, theirs in zip(sorted(reverse_in_batch, key=key), sorted(alone.rows, key=key)):
        assert _canon(mine["discovery_metrics"]) == _canon(theirs["discovery_metrics"])
        assert _canon(mine["confirmation_metrics"]) == _canon(theirs["confirmation_metrics"])


def test_a_dll_fraction_of_the_mll_is_frozen_as_exact_dollars_in_the_results(world):
    config = parse_automation_config({**payload([candidate(world["es"], "original", FIXED_300)]),
                                      "account_space": {"dlls_usd": [None], "dll_fractions_of_mll": [0.25, 0.5],
                                                        "one_trade_per_session": [False], "min_trading_days": [0]}})
    rows = run_automation(world["con"], config).rows
    assert sorted(r["dll_usd"] for r in rows if r["dll_usd"] is not None) == [500.0, 1000.0]
    assert {r["frozen_rulebook"]["daily_loss_limit_usd"] for r in rows} == {None, 500.0, 1000.0}


# --- planning, coverage, cancellation, streaming ---------------------------------------------------------------------------


def test_planning_reports_the_exact_size_the_matches_the_starts_and_coverage(world):
    config = parse_automation_config(payload(
        [candidate(world["es"], "original", FIXED_300), candidate(world["nq"], "reverse", FIXED_300)],
        strategies={"fixed_target": {}, "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]}}))
    plan = plan_automation(world["con"], config, check_coverage=True)
    assert plan["run_id"] == config.run_id() and plan["automation_version"] == 2
    assert plan["size"]["candidate_count"] == 2 and plan["size"]["exit_configurations_per_candidate"] == 2
    assert plan["total_configurations"] == 2 * 2 * 8
    assert [c["matching_count"] > 100 for c in plan["candidates"]] == [True, True]
    assert plan["discovery"]["eligible_starts"] > 0 and plan["discovery"]["evaluations"] == plan["total_configurations"] * plan["discovery"]["eligible_starts"]
    assert plan["confirmation"]["evaluations"] == plan["total_configurations"] * plan["confirmation"]["eligible_starts"]
    assert plan["coverage"]["all_covered"] is True
    assert plan_automation(world["con"], config, check_coverage=False)["coverage"] is None


def test_missing_replay_coverage_blocks_the_run_naming_the_exact_candidate_and_configuration(world):
    config = parse_automation_config(payload(
        [candidate(world["es"], "original", FIXED_300, setup_label="ES setups"),
         candidate(world["nq"], "reverse", FIXED_300, setup_label="NQ setups")],
        strategies={"fixed_target": {}}, targets=(1.5, 2.0)))
    plan = plan_automation(world["con"], config, check_coverage=True)
    assert plan["coverage"]["all_covered"] is False
    with pytest.raises(AutomationCoverageError, match="1.5R fixed target") as excinfo:
        run_automation(world["con"], config)
    missing = excinfo.value.coverage["missing"]
    assert {(m["candidate_label"].split(" · ")[0], m["target_r"]) for m in missing} == {("ES setups", 1.5), ("NQ setups", 1.5)}
    assert all(m["covered"] == 0 for m in missing)
    # The same candidates at the stored 2R are unaffected: nothing was quietly substituted for 1.5R.
    ok = parse_automation_config(payload([candidate(world["es"], "original", FIXED_300)], strategies={"fixed_target": {}}))
    assert len(run_automation(world["con"], ok).rows) == 8


def test_an_unknown_setup_is_reported_not_silently_empty(world):
    config = parse_automation_config(payload([candidate("SD-0000000000000000")], strategies={"fixed_target": {}}))
    with pytest.raises(KeyError, match="not found"):
        plan_automation(world["con"], config, check_coverage=False)
    with pytest.raises(KeyError, match="not found"):
        run_automation(world["con"], config)


def test_progress_is_reported_and_cancellation_stops_before_anything_is_returned(world):
    config = parse_automation_config(payload([candidate(world["es"], "original", FIXED_300)], strategies={"fixed_target": {}}))
    events = []
    run_automation(world["con"], config, progress_callback=lambda *args: events.append(args))
    stages = [e[0] for e in events]
    assert stages[0] == "planning" and stages[-1] == "finalize" and "coverage" in stages and "loading" in stages and "discovery" in stages
    assert events[-1][3] == events[-1][4] == 8                      # done == total at the end
    with pytest.raises(AutomationCancelled):
        run_automation(world["con"], config, cancel_check=lambda: True)


def test_rows_stream_to_a_sink_in_batches_and_are_not_retained(world):
    config = parse_automation_config(payload(
        [candidate(world["es"], "original", FIXED_300), candidate(world["es"], "original", FIXED_500)],
        strategies={"fixed_target": {}, "break_even": {"be_arm_rs": [1.0]}}))
    batches = []
    streamed = run_automation(world["con"], config, row_sink=lambda rows: batches.append(list(rows)))
    assert streamed.rows == [] and streamed.metadata["rows_streamed"] == 2 * 2 * 8
    assert len(batches) == 2 and {len(b) for b in batches} == {2 * 8}       # one batch per exit configuration of the group
    plain = run_automation(world["con"], config)
    assert [r["result_id"] for b in batches for r in b] == [r["result_id"] for r in plain.rows]


# --- frozen deployments (both automation versions) ----------------------------------------------------------------------------


def test_frozen_deployment_reads_version_2_rows_and_version_1_rows_alike(swept):
    row = next(r for r in swept["result"].rows if r["exit"]["strategy"] == "be_then_trail")
    run_record = {"run_id": "AUT-x", "setup_definition_id": "(multiple setups)", "config": swept["config"].canonical()}
    spec = frozen_deployment(run_record, row)
    assert spec.exit_management.strategy == "be_then_trail" and not spec.legacy and spec.direction == row["direction"]
    assert spec.exit_management.to_dict() == row["exit"]
    # A version-1 row had no exit and no candidate: it is the equivalent fixed candidate with the fixed-target exit.
    old_row = {k: v for k, v in row.items() if k not in ("exit", "candidate_key", "setup_definition_id", "setup_label")}
    old = frozen_deployment({"run_id": "AUT-old", "setup_definition_id": "SD-1", "config": {"periods": {}, "execution": {"resolution": "1m"}}}, old_row)
    assert old.legacy and old.exit_management.strategy == "fixed_target" and old.setup_definition_id == "SD-1"


# --- the runner ----------------------------------------------------------------------------------------------------------------


def _wait(manager, timeout: float = 60.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        status = manager.get_status()
        if status["job_state"] != "running":
            return status
        time.sleep(0.02)
    raise AssertionError("runner did not finish")


def _small(world):
    return parse_automation_config(payload([candidate(world["es"], "original", FIXED_300)], strategies={"fixed_target": {}}))


def test_the_runner_streams_persists_exactly_the_grid_and_reports_progress(world, monkeypatch):
    con = world["con"]
    config = _small(world)
    monkeypatch.setattr(runner, "init_research_db", lambda path: con.cursor())
    manager = runner.AutomationRunManager()
    started = manager.start_run(config, "ignored.duckdb")
    assert started["total_work"] == 8 and started["status"] == "PREPARING"
    status = _wait(manager)
    assert status["job_state"] == "complete" and status["progress_pct"] == 100.0
    assert status["completed_work"] == status["total_work"] == 8
    rows = store.list_results(con, config.run_id(), sort_by="config_index", sort_desc=False)["rows"]
    assert [r["config_index"] for r in rows] == list(range(8))
    assert [r["result_id"] for r in rows] == [d.result_id(config) for _, _, d in iter_deployments(config)]
    again = runner.AutomationRunManager()
    again.start_run(config, "ignored.duckdb")
    assert _wait(again)["result"]["already_existed"] is True


def test_cancelling_a_forced_rerun_after_rows_streamed_keeps_the_existing_saved_run_intact(world, monkeypatch):
    con = world["con"]
    config = _small(world)
    saved = run_automation(con, config)
    store.save_run(con, saved, runtime_seconds=1.0)
    before = store.list_results(con, config.run_id(), sort_by="config_index", sort_desc=False)["rows"]

    def streams_then_cancels(con_, config_, *, row_sink=None, **kwargs):
        row_sink([{**row, "discovery_metrics": {"pct": {"PASSED": 99.9, "FAILED": 0.0, "EXPIRED": 0.1}}} for row in saved.rows])
        raise AutomationCancelled("cancelled")

    monkeypatch.setattr(runner, "init_research_db", lambda path: con.cursor())
    monkeypatch.setattr(runner, "run_automation", streams_then_cancels)
    manager = runner.AutomationRunManager()
    manager.start_run(config, "ignored.duckdb", force=True)
    status = _wait(manager)
    assert status["job_state"] == "cancelled" and status["status"] == "CANCELLED"
    after = store.list_results(con, config.run_id(), sort_by="config_index", sort_desc=False)["rows"]
    assert [r["result_id"] for r in after] == [r["result_id"] for r in before]
    assert all(r["discovery_pass_pct"] != 99.9 for r in after)                  # none of the cancelled attempt's rows leaked in
    assert con.execute("SELECT count(*) FROM automation_results").fetchone()[0] == 8        # and no staging rows remain


def test_a_failed_new_run_leaves_nothing_behind(world, monkeypatch):
    con = world["con"]
    config = _small(world)

    def streams_then_fails(con_, config_, *, row_sink=None, **kwargs):
        row_sink(run_automation(con_, config_).rows[:3])
        raise RuntimeError("boom")

    monkeypatch.setattr(runner, "init_research_db", lambda path: con.cursor())
    monkeypatch.setattr(runner, "run_automation", streams_then_fails)
    manager = runner.AutomationRunManager()
    manager.start_run(config, "ignored.duckdb")
    status = _wait(manager)
    assert status["job_state"] == "failed" and status["error_code"] == "internal_error"
    assert not store.run_exists(con, config.run_id())
    assert con.execute("SELECT count(*) FROM automation_results").fetchone()[0] == 0


def test_a_coverage_failure_is_reported_by_the_runner_with_the_missing_checks(world, monkeypatch):
    con = world["con"]
    config = parse_automation_config(payload([candidate(world["es"], "original", FIXED_300)], strategies={"fixed_target": {}}, targets=(1.5,)))
    monkeypatch.setattr(runner, "init_research_db", lambda path: con.cursor())
    manager = runner.AutomationRunManager()
    manager.start_run(config, "ignored.duckdb")
    status = _wait(manager)
    assert status["job_state"] == "failed" and status["error_code"] == "replay_coverage_missing"
    assert status["coverage"]["missing"][0]["target_r"] == 1.5
    assert not store.run_exists(con, config.run_id())
