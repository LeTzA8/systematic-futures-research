"""Automation persistence: runs and results tables, version-1 compatibility, streaming writes, server-side queries."""

from __future__ import annotations

import json
from types import SimpleNamespace

import duckdb
import pytest

from src.automation import store
from src.automation.config import parse_automation_config

V1_RUNS = """CREATE TABLE automation_runs (run_id VARCHAR PRIMARY KEY, status VARCHAR NOT NULL, created_at TIMESTAMPTZ NOT NULL,
 runtime_seconds DOUBLE, run_type VARCHAR NOT NULL, engine_version VARCHAR NOT NULL, simulator_version VARCHAR NOT NULL,
 replay_version VARCHAR NOT NULL, setup_definition_id VARCHAR NOT NULL, total_configurations INTEGER NOT NULL,
 completed_configurations INTEGER NOT NULL, config_json VARCHAR NOT NULL, search_space_json VARCHAR NOT NULL,
 metadata_json VARCHAR NOT NULL)"""
V1_RESULTS = """CREATE TABLE automation_results (run_id VARCHAR NOT NULL, result_id VARCHAR NOT NULL, config_index INTEGER NOT NULL,
 target_r DOUBLE NOT NULL, direction VARCHAR NOT NULL, risk_policy_id VARCHAR NOT NULL, risk_policy_json VARCHAR NOT NULL,
 risk_policy_label VARCHAR NOT NULL, dll_usd DOUBLE, one_trade_per_session BOOLEAN NOT NULL, minimum_trading_days INTEGER NOT NULL,
 frozen_rulebook_json VARCHAR NOT NULL, discovery_pass_pct DOUBLE, discovery_fail_pct DOUBLE, discovery_expire_pct DOUBLE,
 confirmation_pass_pct DOUBLE, confirmation_fail_pct DOUBLE, confirmation_expire_pct DOUBLE,
 discovery_metrics_json VARCHAR NOT NULL, confirmation_metrics_json VARCHAR NOT NULL, PRIMARY KEY (run_id, result_id))"""

RISK = {"id": "RP-1", "type": "fixed", "parameters": {"risk_usd": 300.0}, "label": "Fixed $300", "name": "Fixed $300"}
BUFFER = {"id": "RP-2", "type": "buffer_divisor", "parameters": {"divisor": 3.0, "floor_usd": 300.0}, "label": "Buffer / 3", "name": "Buffer / 3"}

CAND = {"CAND-A": ("SD-A", "Setup A", "original", RISK, "RR-A"), "CAND-B": ("SD-B", "Setup B", "reverse", BUFFER, "RR-B")}
EXITS = [
    {"strategy": "fixed_target", "policy_id": "XP-fixed", "label": "Fixed target"},
    {"strategy": "break_even", "be_arm_r": 1.0, "policy_id": "XP-be", "label": "Break-even @ 1R"},
    {"strategy": "r_trail", "trail_arm_r": 1.0, "trail_mode": "r_distance", "trail_distance_r": 0.5, "policy_id": "XP-rt", "label": "R trail"},
    {"strategy": "prev_bar_trail", "trail_arm_r": 1.5, "trail_mode": "prev_bar", "policy_id": "XP-pb", "label": "Prev bar"},
]


def rows(n_per=2):
    """Candidate x exit x (DLL, one trade, min days) rows with a deterministic, distinct Discovery pass rate."""
    out, index = [], 0
    for key, (setup, label, direction, risk, rid) in CAND.items():
        for exit_ in EXITS:
            for dll in (None, 1000.0)[:n_per]:
                for one in (False, True):
                    index += 1
                    out.append({
                        "result_id": f"AR-{index:04d}", "config_index": index - 1, "candidate_key": key, "candidate_index": 0,
                        "setup_definition_id": setup, "setup_label": label, "source_research_run_id": "RV-1",
                        "source_research_result_id": rid, "direction": direction, "risk_policy": risk,
                        "target_r": 2.0 if exit_["strategy"] != "prev_bar_trail" else 3.0, "exit": exit_, "dll_usd": dll,
                        "one_trade_per_session": one, "minimum_trading_days": 3 if one else 0,
                        "frozen_rulebook": {"starting_balance_usd": 50000.0},
                        "discovery_metrics": {"pct": {"PASSED": float(index), "FAILED": 30.0, "EXPIRED": 70.0 - index},
                                              "pass_days": {"median": 9.0}, "max_drawdown_usd": {"median": 450.0}},
                        "confirmation_metrics": {"pct": {"PASSED": 100.0 - index, "FAILED": 20.0, "EXPIRED": 10.0}},
                        "replay_mix": {"trades": 100, "counts": {"WIN": 60, "AMBIGUOUS": 10}, "ambiguous_pct": 10.0, "no_exit_pct": 0.0},
                    })
    return out


@pytest.fixture
def config():
    return parse_automation_config({"candidates": [
        {"setup_definition_id": "SD-A", "direction": "original", "risk_policy": {"type": "fixed", "parameters": {"risk_usd": 300}}},
        {"setup_definition_id": "SD-B", "direction": "reverse", "risk_policy": {"type": "buffer_divisor", "parameters": {"divisor": 3, "floor_usd": 300}}}]})


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()


def saved(con, config, run_rows=None, run_id="AUT-run"):
    meta = {"run_type": "deployment_search", "engine_version": "automation-v2", "simulator_version": "2", "replay_version": "v1"}
    result = SimpleNamespace(run_id=run_id, config=config, rows=run_rows or rows(), metadata=meta)
    store.save_run(con, result, runtime_seconds=4.5)
    return result


def test_reads_are_side_effect_free_before_anything_is_written(con):
    assert not store._stored(con)
    assert store.list_runs(con) == [] and store.get_run(con, "AUT-x") is None and not store.run_exists(con, "AUT-x")
    assert store.list_results(con, "AUT-x")["rows"] == [] and store.get_result(con, "AUT-x", "AR-1") is None
    assert store.list_candidate_groups(con, "AUT-x")["rows"] == [] and store.facets(con, "AUT-x") == {}
    assert con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name LIKE 'automation_%'").fetchone()[0] == 0
    store.init_automation_tables(con)
    assert store._stored(con) and store.list_runs(con) == []


def test_a_saved_run_round_trips_with_its_candidates_exit_strategies_and_trade_mix(con, config):
    result = saved(con, config)
    run = store.get_run(con, "AUT-run")
    assert run["automation_version"] == 2 and run["candidate_count"] == 2 and run["total_configurations"] == len(result.rows)
    assert run["setup_definition_id"] == "(multiple setups)" and run["runtime_seconds"] == 4.5
    assert run["config"]["candidates"][0]["setup_definition_id"] == "SD-A"
    assert set(run["search_space"]) == {"exit_space", "account_space", "size"}
    single = store.get_result(con, "AUT-run", "AR-0009")
    assert single["candidate_key"] == "CAND-A" and single["exit"]["strategy"] == "r_trail" == single["exit_strategy"]
    assert single["trail_distance_r"] == 0.5 and single["trail_mode"] == "r_distance" and single["be_arm_r"] is None
    assert single["risk_policy"]["type"] == "fixed" and single["risk_policy_type"] == "fixed"
    assert single["replay_mix"]["ambiguous_pct"] == 10.0 and single["discovery_metrics"]["pct"]["PASSED"] == 9.0
    assert single["source_research_result_id"] == "RR-A" and single["source_research_run_id"] == "RV-1"
    assert [r["run_id"] for r in store.list_runs(con)] == ["AUT-run"]
    store.delete_run(con, "AUT-run")
    assert not store.run_exists(con, "AUT-run") and store.list_runs(con) == []


def test_default_order_is_discovery_pass_rate_never_confirmation(con, config):
    saved(con, config)
    default = store.list_results(con, "AUT-run", summary_only=True)["rows"]
    discovery = [r["discovery_pass_pct"] for r in default]
    assert discovery == sorted(discovery, reverse=True)
    assert default[0]["discovery_pass_pct"] == 32.0 and default[0]["confirmation_pass_pct"] == 68.0       # not the confirmation leader
    by_confirmation = store.list_results(con, "AUT-run", sort_by="confirmation_pass_pct", summary_only=True)["rows"]
    assert by_confirmation[0]["result_id"] != default[0]["result_id"]
    # An unknown sort key is ignored (whitelisted), falling back to the Discovery default.
    assert store.list_results(con, "AUT-run", sort_by="1; DROP TABLE automation_results", summary_only=True)["rows"][0]["result_id"] == default[0]["result_id"]


@pytest.mark.parametrize("filters, expected", [
    ({"candidate_key": "CAND-A"}, 16),
    ({"setup_definition_id": "SD-B"}, 16),
    ({"direction": "reverse"}, 16),
    ({"risk_type": "buffer_divisor"}, 16),
    ({"risk_policy_id": "RP-1"}, 16),
    ({"exit_strategy": "break_even"}, 8),
    ({"target_r": 3.0}, 8),
    ({"be_arm_r": 1.0}, 8),
    ({"trail_arm_r": 1.5}, 8),
    ({"trail_arm_r": 1.0}, 8),
    ({"trail_mode": "prev_bar"}, 8),
    ({"trail_distance_r": 0.5}, 8),
    ({"dll": "off"}, 16),
    ({"dll": "1000"}, 16),
    ({"one_trade_per_session": "on"}, 16),
    ({"one_trade_per_session": "false"}, 16),
    ({"minimum_trading_days": 3}, 16),
    ({"min_discovery_pass": 20}, 13),
    ({"min_confirmation_pass": 90}, 10),
    ({"candidate_key": "CAND-A", "exit_strategy": "r_trail", "one_trade_per_session": "1"}, 2),
    ({"q": "setup a"}, 16),
])
def test_every_filter_runs_on_the_server_and_counts_exactly(con, config, filters, expected):
    saved(con, config)
    result = store.list_results(con, "AUT-run", filters=filters, summary_only=True)
    assert result["filtered_count"] == len(result["rows"]) == expected and result["total_count"] == 32


def test_pagination_is_bounded_and_filters_and_sorting_apply_before_paging(con, config):
    saved(con, config)
    page1 = store.list_results(con, "AUT-run", page=1, page_size=10, summary_only=True)
    page2 = store.list_results(con, "AUT-run", page=2, page_size=10, summary_only=True)
    page4 = store.list_results(con, "AUT-run", page=4, page_size=10, summary_only=True)
    assert [len(p["rows"]) for p in (page1, page2, page4)] == [10, 10, 2]
    assert page1["filtered_count"] == 32 and page1["page_count"] == 4 and page1["page_size"] == 10
    ids = [r["result_id"] for r in page1["rows"] + page2["rows"] + page4["rows"]]
    assert len(ids) == len(set(ids))
    everything = store.list_results(con, "AUT-run", summary_only=True)["rows"]
    assert [r["result_id"] for r in page1["rows"]] == [r["result_id"] for r in everything[:10]]
    # A filter is applied to the whole run first, then paged.
    filtered = store.list_results(con, "AUT-run", filters={"candidate_key": "CAND-B"}, page=2, page_size=10, summary_only=True)
    assert filtered["filtered_count"] == 16 and len(filtered["rows"]) == 6 and all(r["candidate_key"] == "CAND-B" for r in filtered["rows"])
    # The page size is clamped: a browser can never ask for the whole run at once.
    clamped = store.list_results(con, "AUT-run", page=1, page_size=10_000, summary_only=True)
    assert clamped["page_size"] == store.MAX_PAGE_SIZE == 200
    assert store.list_results(con, "AUT-run", page=0, page_size=0, summary_only=True)["page"] == 1


def test_summary_rows_are_lean_and_equal_the_full_rows(con, config):
    saved(con, config)
    full = store.list_results(con, "AUT-run", filters={"exit_strategy": "r_trail"}, limit=5, offset=1)
    lean = store.list_results(con, "AUT-run", filters={"exit_strategy": "r_trail"}, limit=5, offset=1, summary_only=True)
    assert [r["result_id"] for r in lean["rows"]] == [r["result_id"] for r in full["rows"]]
    for a, b in zip(lean["rows"], full["rows"]):
        for forbidden in ("discovery_metrics", "confirmation_metrics", "frozen_rulebook", "risk_policy", "replay_mix"):
            assert forbidden not in a
        assert a["discovery_median_pass_days"] == b["discovery_metrics"]["pass_days"]["median"] == 9.0
        assert a["discovery_median_drawdown_usd"] == 450.0 and a["ambiguous_pct"] == 10.0
        for key in ("target_r", "direction", "exit_strategy", "dll_usd", "discovery_pass_pct", "confirmation_pass_pct", "risk_policy_label"):
            assert a[key] == b[key], key


def test_group_by_candidate_summarises_each_candidate_with_its_highest_discovery_rank(con, config):
    saved(con, config)
    groups = store.list_candidate_groups(con, "AUT-run")
    assert groups["total_count"] == 2
    top = groups["rows"][0]
    assert top["candidate_key"] == "CAND-B" and top["configurations"] == 16 and top["highest_discovery_pass_pct"] == 32.0
    assert top["highest_result_id"] == "AR-0032" and top["direction"] == "reverse" and top["source_research_result_id"] == "RR-B"
    assert top["highest_confirmation_pass_pct"] == 68.0                       # evaluation shown beside it, not used to rank
    ascending = store.list_candidate_groups(con, "AUT-run", sort_desc=False)
    assert ascending["rows"][0]["candidate_key"] == "CAND-A"
    narrowed = store.list_candidate_groups(con, "AUT-run", filters={"exit_strategy": "break_even"})
    assert [g["configurations"] for g in narrowed["rows"]] == [4, 4]


def test_facets_list_every_filterable_value_of_the_run(con, config):
    saved(con, config)
    f = store.facets(con, "AUT-run")
    assert [c["candidate_key"] for c in f["candidates"]] == ["CAND-A", "CAND-B"] and f["candidates"][0]["configurations"] == 16
    assert f["setups"] == ["SD-A", "SD-B"] and f["directions"] == ["original", "reverse"] and f["risk_types"] == ["buffer_divisor", "fixed"]
    assert f["exit_strategies"] == ["break_even", "fixed_target", "prev_bar_trail", "r_trail"]
    assert f["target_rs"] == [2.0, 3.0] and f["be_arm_rs"] == [1.0] and f["trail_arm_rs"] == [1.0, 1.5]
    assert f["trail_modes"] == ["prev_bar", "r_distance"] and f["trail_distance_rs"] == [0.5]
    assert f["dlls_usd"] == [None, 1000.0] and f["one_trade_per_session"] == [False, True] and f["min_trading_days"] == [0, 3]


# --- streaming writes ------------------------------------------------------------------------------------------------------------


def test_a_streamed_run_is_invisible_until_commit_and_abort_leaves_nothing(con, config):
    meta = {"run_type": "deployment_search"}
    writer = store.RunWriter(con, "AUT-s")
    writer.append(rows()[:20])
    writer.append(rows()[20:])
    assert not store.run_exists(con, "AUT-s") and store.get_run(con, "AUT-s") is None
    writer.commit(SimpleNamespace(config=config, metadata=meta), runtime_seconds=1.0)
    assert store.get_run(con, "AUT-s")["total_configurations"] == 32 and store.list_results(con, "AUT-s")["filtered_count"] == 32
    failed = store.RunWriter(con, "AUT-f")
    failed.append(rows()[:5])
    failed.abort()
    assert con.execute("SELECT count(*) FROM automation_results WHERE run_id = 'AUT-f'").fetchone()[0] == 0
    with pytest.raises(ValueError, match="already exists"):
        store.RunWriter(con, "AUT-s")


def test_a_forced_rerun_never_touches_the_saved_run_until_the_new_one_is_complete(con, config):
    saved(con, config, rows()[:8])
    first = [r["discovery_pass_pct"] for r in store.list_results(con, "AUT-run", sort_by="config_index", sort_desc=False)["rows"]]
    cancelled = store.RunWriter(con, "AUT-run", replace=True)
    cancelled.append([{**r, "discovery_metrics": {"pct": {"PASSED": 77.0, "FAILED": 1.0, "EXPIRED": 1.0}}} for r in rows()[:12]])
    assert [r["discovery_pass_pct"] for r in store.list_results(con, "AUT-run", sort_by="config_index", sort_desc=False)["rows"]] == first
    cancelled.abort()
    assert con.execute("SELECT count(*), count(DISTINCT run_id) FROM automation_results").fetchone() == (8, 1)

    done = store.RunWriter(con, "AUT-run", replace=True)
    done.append([{**r, "discovery_metrics": {"pct": {"PASSED": 77.0, "FAILED": 1.0, "EXPIRED": 1.0}}} for r in rows()[:12]])
    done.commit(SimpleNamespace(config=config, metadata={"run_type": "deployment_search"}), runtime_seconds=2.0)
    assert store.get_run(con, "AUT-run")["total_configurations"] == 12
    assert {r["discovery_pass_pct"] for r in store.list_results(con, "AUT-run")["rows"]} == {77.0}
    # The superseded rows are gone; the new rows live under the staging id the run record now points at.
    assert con.execute("SELECT count(*), count(DISTINCT run_id) FROM automation_results").fetchone() == (12, 1)
    assert con.execute("SELECT data_run_id FROM automation_runs WHERE run_id = 'AUT-run'").fetchone()[0].startswith("AUT-run~staging-")
    assert store.facets(con, "AUT-run") and store.list_candidate_groups(con, "AUT-run")["rows"]
    result_id = store.list_results(con, "AUT-run")["rows"][0]["result_id"]
    assert store.get_result(con, "AUT-run", result_id)["result_id"] == result_id


def test_a_failed_commit_leaves_the_saved_run_exactly_as_it_was(con, config, monkeypatch):
    saved(con, config, rows()[:8])
    before = [r["result_id"] for r in store.list_results(con, "AUT-run", sort_by="config_index", sort_desc=False)["rows"]]
    writer = store.RunWriter(con, "AUT-run", replace=True)
    writer.append(rows()[:12])
    # An unbindable value fails INSIDE the swap transaction, after its deletes have run: they must roll back.
    bad = SimpleNamespace(config=config, metadata={"run_type": object()})
    with pytest.raises(Exception):
        writer.commit(bad, runtime_seconds=1.0)
    writer.abort()
    assert store.get_run(con, "AUT-run")["total_configurations"] == 8
    assert [r["result_id"] for r in store.list_results(con, "AUT-run", sort_by="config_index", sort_desc=False)["rows"]] == before
    assert con.execute("SELECT count(*), count(DISTINCT run_id) FROM automation_results").fetchone() == (8, 1)


def test_repeated_forced_reruns_and_deletes_leave_no_orphan_rows(con, config):
    saved(con, config, rows()[:8])
    for size in (10, 12):
        writer = store.RunWriter(con, "AUT-run", replace=True)
        writer.append(rows()[:size])
        writer.commit(SimpleNamespace(config=config, metadata={"run_type": "deployment_search"}), runtime_seconds=1.0)
        assert con.execute("SELECT count(*), count(DISTINCT run_id) FROM automation_results").fetchone() == (size, 1)
    # A crashed attempt's rows (nothing points at them) are swept by the next writer.
    con.execute("INSERT INTO automation_results SELECT * REPLACE ('AUT-run~staging-dead0000' AS run_id) FROM automation_results LIMIT 3")
    store.RunWriter(con, "AUT-run", replace=True).abort()
    assert con.execute("SELECT count(*) FROM automation_results WHERE run_id = 'AUT-run~staging-dead0000'").fetchone()[0] == 0
    store.delete_run(con, "AUT-run")
    assert con.execute("SELECT count(*) FROM automation_results").fetchone()[0] == 0
    assert con.execute("SELECT count(*) FROM automation_runs").fetchone()[0] == 0


# --- version 1 compatibility ------------------------------------------------------------------------------------------------------


@pytest.fixture
def v1(con):
    """A genuine version-1 database: the original DDL and positional inserts, written before this refactor."""
    con.execute(V1_RUNS)
    con.execute(V1_RESULTS)
    con.execute("INSERT INTO automation_runs VALUES ('AUT-old', 'COMPLETE', now(), 3.0, 'prop_configuration_sweep', 'automation-v1', '2', 'v1', 'SD-1', 3, 3, ?, '{}', ?)",
                [json.dumps({"setup_definition_id": "SD-1", "periods": {}, "execution": {"resolution": "1m"}}), json.dumps({"setup_name": "Old setup"})])
    for i, (direction, risk, pct) in enumerate((("original", RISK, 50.0), ("reverse", BUFFER, 40.0), ("original", BUFFER, 60.0))):
        con.execute("INSERT INTO automation_results VALUES ('AUT-old', ?, ?, 2.0, ?, ?, ?, ?, NULL, false, 0, '{}', ?, 30, 20, 40, 30, 30, '{}', '{}')",
                    [f"AR-{i}", i, direction, risk["id"], json.dumps(risk), risk["label"], pct])
    return con


def test_version_1_runs_stay_readable_without_any_schema_change(v1):
    before = store._columns(v1, "automation_results")
    run = store.get_run(v1, "AUT-old")
    assert run["automation_version"] == 1 and run["candidate_count"] == 1 and run["setup_definition_id"] == "SD-1"
    rows_ = store.list_results(v1, "AUT-old", summary_only=True)["rows"]
    assert [r["discovery_pass_pct"] for r in rows_] == [60.0, 50.0, 40.0]
    assert {r["exit_strategy"] for r in rows_} == {"fixed_target"} and {r["candidate_key"] for r in rows_} == {None}
    assert {r["risk_policy_type"] for r in rows_} == {"fixed", "buffer_divisor"}
    assert store.list_results(v1, "AUT-old", filters={"risk_type": "buffer_divisor"})["filtered_count"] == 2
    assert store.list_results(v1, "AUT-old", filters={"exit_strategy": "fixed_target", "direction": "reverse"})["filtered_count"] == 1
    assert store.list_results(v1, "AUT-old", filters={"exit_strategy": "r_trail"})["filtered_count"] == 0
    one = store.get_result(v1, "AUT-old", "AR-1")
    assert one["exit"] == {"strategy": "fixed_target"} and one["risk_policy"]["type"] == "buffer_divisor" and one["replay_mix"] is None
    groups = store.list_candidate_groups(v1, "AUT-old")
    assert groups["total_count"] == 1 and groups["rows"][0]["configurations"] == 3
    assert store.facets(v1, "AUT-old")["exit_strategies"] == ["fixed_target"]
    assert store._columns(v1, "automation_results") == before                  # reading never migrated anything


def test_the_first_version_2_write_adds_columns_and_leaves_version_1_rows_untouched(v1, config):
    snapshot = v1.execute("SELECT * FROM automation_results ORDER BY result_id").fetchall()
    old_columns = store._columns(v1, "automation_results")
    saved(v1, config, rows()[:6], run_id="AUT-new")
    assert set(store.RESULT_V2_COLUMNS) <= store._columns(v1, "automation_results") > old_columns
    assert set(store.RUN_V2_COLUMNS) <= store._columns(v1, "automation_runs")
    untouched = v1.execute(f"SELECT {', '.join(sorted(old_columns))} FROM automation_results WHERE run_id = 'AUT-old' ORDER BY result_id").fetchall()
    original = v1.execute("SELECT * FROM automation_results WHERE run_id = 'AUT-old' ORDER BY result_id").fetchall()
    assert len(original) == len(snapshot) == 3 and [tuple(r) for r in original][0][:2] == ("AUT-old", "AR-0")
    assert len(untouched) == 3
    # Both generations are listed and queried side by side.
    assert {r["run_id"]: r["automation_version"] for r in store.list_runs(v1)} == {"AUT-old": 1, "AUT-new": 2}
    assert store.list_results(v1, "AUT-old", summary_only=True)["rows"][0]["exit_strategy"] == "fixed_target"
    assert store.list_results(v1, "AUT-new", filters={"exit_strategy": "break_even"})["filtered_count"] == 2
    store.init_automation_tables(v1)                                             # idempotent
