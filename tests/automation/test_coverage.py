"""Coverage preflight: EXACT requested configuration or an explicit missing-coverage report -- never a fallback."""

from __future__ import annotations

import duckdb
import pytest

from src.automation.config import parse_automation_config
from src.automation.coverage import (
    AutomationCoverageError, check_replay_coverage, describe_missing, raise_if_uncovered, stored_fixed_target_coverage,
)
from src.research.setup_matches import load_definition_or_raise, resolve_setup_matches
from tests.automation.conftest import candidate, payload
from tests.combination_fixtures import build_combination_db, synthetic_combination_rows
from tests.managed_fixtures import build_managed_db


def matches(world):
    out = {}
    for sid in (world["es"], world["nq"]):
        out[sid] = resolve_setup_matches(world["con"], load_definition_or_raise(world["con"], sid)).opportunity_ids
    return out


def by_label(coverage, **where):
    return {c["label"]: c["status"] for c in coverage["checks"] if all(c.get(k) == v for k, v in where.items())}


def test_the_stored_targets_that_exist_are_complete_and_every_other_target_is_missing_not_the_nearest(world):
    cfg = parse_automation_config(payload(
        [candidate(world["es"], "original")], strategies={"fixed_target": {}}, targets=(1.0, 1.25, 1.5, 2.0)))
    cov = check_replay_coverage(world["con"], cfg, matches_by_setup=matches(world))
    assert by_label(cov) == {
        "Original 1R fixed target": "missing", "Original 1.25R fixed target": "missing",
        "Original 1.5R fixed target": "missing", "Original 2R fixed target": "complete"}
    assert cov["all_covered"] is False and cov["missing_checks"] == 3
    row = next(c for c in cov["checks"] if c["target_r"] == 1.25)
    assert row["covered"] == 0 and row["matched"] > 100 and "1.25R" in row["reason"]
    with pytest.raises(AutomationCoverageError, match="1.25R fixed target"):
        raise_if_uncovered(cov)


def test_reverse_and_original_are_separate_coverage_and_the_penalty_profile_is_exact(world):
    cfg = parse_automation_config(payload([candidate(world["es"], "original"), candidate(world["es"], "reverse")],
                                          strategies={"fixed_target": {}}, targets=(2.0,)))
    cov = check_replay_coverage(world["con"], cfg, matches_by_setup=matches(world))
    assert cov["all_covered"] is True and cov["penalty_profile"] == "moderate"
    # Heavy was never stored for either direction: missing, not 'moderate' relabelled.
    heavy = parse_automation_config({**payload([candidate(world["es"], "original"), candidate(world["es"], "reverse")],
                                               strategies={"fixed_target": {}}), "execution": {"penalty_profile": "heavy"}})
    cov = check_replay_coverage(world["con"], heavy, matches_by_setup=matches(world))
    assert by_label(cov) == {"Original 2R fixed target": "missing", "Reverse 2R fixed target": "missing"}
    # Zero penalty is the stored gross outcome itself (there are no 'zero' penalty rows): only the gross table is needed.
    zero = parse_automation_config({**payload([candidate(world["es"], "original"), candidate(world["es"], "reverse")],
                                              strategies={"fixed_target": {}}), "execution": {"penalty_profile": "zero"}})
    assert check_replay_coverage(world["con"], zero, matches_by_setup=matches(world))["all_covered"] is True


def test_a_reverse_candidate_never_borrows_original_coverage():
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE fixed_r_results (setup_id VARCHAR, target_r DOUBLE, execution_model_version VARCHAR, resolution VARCHAR)")
    con.execute("CREATE TABLE slipped_fixed_r_results (setup_id VARCHAR, target_r DOUBLE, slippage_profile VARCHAR, execution_model_version VARCHAR, resolution VARCHAR)")
    ids = [f"S{i}" for i in range(10)]
    for sid in ids:
        con.execute("INSERT INTO fixed_r_results VALUES (?, 2.0, 'v1', '1m')", [sid])
        con.execute("INSERT INTO slipped_fixed_r_results VALUES (?, 2.0, 'moderate', 'v1', '1m')", [sid])
    args = dict(penalty_profile="moderate", execution_model_version="v1", resolution="1m")
    assert stored_fixed_target_coverage(con, ids, direction="original", **args) == {2.0: 10}
    assert stored_fixed_target_coverage(con, ids, direction="reverse", **args) == {}           # tables absent -> nothing covered
    # A partially covered setup set reports exact counts.
    con.execute("DELETE FROM slipped_fixed_r_results WHERE setup_id IN ('S1', 'S2')")
    assert stored_fixed_target_coverage(con, ids, direction="original", **args) == {2.0: 8}
    con.close()


def test_managed_strategies_are_covered_by_the_bars_they_are_generated_from_not_by_stored_targets(world):
    # 1.25R has NO stored fixed-target replay, yet a managed exit at 1.25R is executable: its trades come from the bars.
    cfg = parse_automation_config(payload(
        [candidate(world["es"], "reverse")],
        strategies={"fixed_target": {}, "break_even": {"be_arm_rs": [0.5]}, "r_trail": {"trail_arm_rs": [0.5], "trail_distance_rs": [0.25, 0.5]}},
        targets=(1.25, 2.0)))
    cov = check_replay_coverage(world["con"], cfg, matches_by_setup=matches(world))
    stored = by_label(cov, kind="stored_fixed_target")
    managed = by_label(cov, kind="managed_bars")
    assert stored == {"Reverse 1.25R fixed target": "missing", "Reverse 2R fixed target": "complete"}
    assert managed == {"Break Even (2 configurations) · one-minute bars": "complete",
                       "R Trail (4 configurations) · one-minute bars": "complete"}
    only_managed = next(c for c in cov["checks"] if c["strategy"] == "r_trail")
    assert only_managed["configurations"] == 4 and only_managed["covered"] == only_managed["matched"] > 100
    # The fixed-target gap still blocks; the managed rows do not hide it.
    assert cov["all_covered"] is False and [c["target_r"] for c in cov["missing"]] == [1.25]


def test_every_check_names_its_candidate_and_the_exact_counts(world):
    cfg = parse_automation_config(payload(
        [candidate(world["es"], "original", setup_label="ES setups"), candidate(world["nq"], "reverse", setup_label="NQ setups")],
        strategies={"fixed_target": {}, "prev_bar_trail": {"trail_arm_rs": [1.0]}}, targets=(1.5, 2.0)))
    cov = check_replay_coverage(world["con"], cfg, matches_by_setup=matches(world))
    assert len(cov["checks"]) == 2 * (2 + 1)                                      # candidate x (2 targets + 1 managed group)
    for check in cov["checks"]:
        assert check["candidate_label"].startswith(("ES setups", "NQ setups"))
        assert check["matched"] > 100 and 0 <= check["covered"] <= check["matched"]
        assert check["missing"] == check["matched"] - check["covered"]
    assert {c["candidate_key"] for c in cov["candidates"]} == {c.candidate_key() for c in cfg.candidates}
    text = describe_missing(cov)
    assert "1.5R fixed target (0/" in text and "ES setups" in text


def test_a_setup_that_matches_nothing_is_reported_missing_not_dropped():
    con = duckdb.connect(":memory:")
    cfg = parse_automation_config(payload([candidate("SD-EMPTY", "original")], strategies={"fixed_target": {}, "break_even": {"be_arm_rs": [1.0]}}))
    cov = check_replay_coverage(con, cfg, matches_by_setup={"SD-EMPTY": []})
    assert cov["all_covered"] is False
    assert all(c["status"] == "missing" and "matches no opportunities" in c["reason"] for c in cov["checks"])
    con.close()


def test_missing_bars_block_managed_runs_and_partial_bars_are_reported_but_do_not_block():
    rows = synthetic_combination_rows(start="2016-01-04", end="2016-04-29")
    con = build_managed_db(rows, lambda r, target_rs=(2.0,): build_combination_db(r, target_rs))
    try:
        ids = [r[0] for r in con.execute("SELECT setup_id FROM setups ORDER BY setup_id").fetchall()]
        cfg = parse_automation_config(payload([candidate("SD-X", "original")], strategies={"break_even": {"be_arm_rs": [1.0]}}))
        assert check_replay_coverage(con, cfg, matches_by_setup={"SD-X": ids})["all_covered"] is True

        victim = str(rows["session_date"].iloc[len(rows) // 2])
        con.execute("DELETE FROM bars_1m WHERE CAST(ts_event AS DATE) = CAST(? AS DATE)", [victim])
        cov = check_replay_coverage(con, cfg, matches_by_setup={"SD-X": ids})
        [check] = cov["checks"]
        assert check["status"] == "partial" and 0 < check["missing"] < check["matched"] and check["blocking"] is False
        assert "replay as NO_DATA" in check["reason"] and check["without_bars_sample"]
        assert cov["all_covered"] is True and cov["notices"] == [check]            # reported, not hidden, not blocking

        con.execute("DELETE FROM bars_1m")
        cov = check_replay_coverage(con, cfg, matches_by_setup={"SD-X": ids})
        assert cov["all_covered"] is False and cov["checks"][0]["status"] == "missing"

        con.execute("DROP TABLE bars_1m")
        cov = check_replay_coverage(con, cfg, matches_by_setup={"SD-X": ids})
        assert cov["all_covered"] is False and "bars_1m" in cov["checks"][0]["reason"]
    finally:
        con.close()


def test_the_light_bar_preflight_reports_exactly_what_the_replay_source_would(world):
    from src.replay.managed_trades import ManagedReplaySource, managed_bars_coverage

    con = world["con"]
    ids = [r[0] for r in con.execute("SELECT setup_id FROM setups ORDER BY setup_id").fetchall()]
    assert managed_bars_coverage(con, ids) == {**ManagedReplaySource(con, ids, resolution="1m").coverage(), "available": True, "reason": None}
    # Unknown ids, duplicates and a stale id are reported identically.
    odd = ids[:5] + ids[:2] + ["NOT-A-SETUP"]
    assert managed_bars_coverage(con, odd) == {**ManagedReplaySource(con, odd, resolution="1m").coverage(), "available": True, "reason": None}


class _CountingConnection:
    """Delegates to a real connection and counts the statements that read the bars."""

    def __init__(self, con) -> None:
        self._con = con
        self.bar_statements = 0

    def execute(self, sql, *args, **kwargs):
        if "bars_1m" in sql:
            self.bar_statements += 1
        return self._con.execute(sql, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._con, name)


def test_bar_access_is_one_statement_however_many_sessions_there_are(world):
    """A query per trading session cost ~10 ms each on the real bar files (minutes per setup); coverage and loading are set-based."""
    from src.replay.managed_trades import ManagedReplaySource, managed_bars_coverage

    ids = [r[0] for r in world["con"].execute("SELECT setup_id FROM setups ORDER BY setup_id").fetchall()]
    sessions = world["con"].execute("SELECT count(DISTINCT session_date) FROM setups").fetchone()[0]
    assert sessions > 50                                             # enough sessions that a per-session loop would show

    probe = _CountingConnection(world["con"])
    managed_bars_coverage(probe, ids)
    assert probe.bar_statements == 1

    probe = _CountingConnection(world["con"])
    source = ManagedReplaySource(probe, ids)
    assert probe.bar_statements == 1
    assert len(source.setup_ids) == len(ids)
    # The set-based reads leave nothing registered behind on the connection.
    leftovers = world["con"].execute("SELECT count(*) FROM duckdb_views() WHERE view_name LIKE '\\_bar\\_%' ESCAPE '\\'").fetchone()[0]
    assert leftovers == 0


def test_the_light_bar_preflight_agrees_with_the_replay_source_when_bars_are_missing():
    from src.replay.managed_trades import ManagedReplaySource, managed_bars_coverage

    rows = synthetic_combination_rows(start="2016-01-04", end="2016-04-29")
    con = build_managed_db(rows, lambda r, target_rs=(2.0,): build_combination_db(r, target_rs))
    try:
        ids = [r[0] for r in con.execute("SELECT setup_id FROM setups ORDER BY setup_id").fetchall()]
        con.execute("DELETE FROM bars_1m WHERE CAST(ts_event AS DATE) = CAST(? AS DATE)", [str(rows["session_date"].iloc[len(rows) // 2])])
        con.execute("DELETE FROM bars_1m WHERE CAST(ts_event AS DATE) = CAST(? AS DATE)", [str(rows["session_date"].iloc[3])])
        light, full = managed_bars_coverage(con, ids), ManagedReplaySource(con, ids, resolution="1m").coverage()
        assert light["without_bars"] > 0
        assert {k: light[k] for k in full} == full
        assert managed_bars_coverage(con, ids, "1s")["available"] is False
    finally:
        con.close()
