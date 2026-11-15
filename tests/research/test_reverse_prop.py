"""Reverse is a first-class ExecutionPolicy direction for Prop Evaluation.

Reverse changes the stored trade outcome (opposite side, mirrored stop, its own replay) and nothing else: setup
matching, opportunity timestamps, risk policy, DLL, MLL and one-trade-per-session behave exactly as for Original.
A missing Reverse replay is an explicit coverage error: never a fallback to Original, never synthesised,
never a silent drop.
"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.research.prop_simulator import PROP_UNSUPPORTED_LENS_NOTICE, load_prop_trades
from src.research.setup_definitions import current_setup_definition
from src.research.setup_matches import resolve_setup_matches
from src.research.setup_simulation import ReplayCoverageError, simulate_setup
from src.research.simulation_request import parse_simulation_request
from tests.combination_fixtures import add_reverse_results, prepare_simulation_db


@pytest.fixture
def db(combination_rows, combination_db, no_replay):
    con = combination_db(combination_rows)
    prepare_simulation_db(con)
    return con


def run(con, direction="original", penalty="zero", **extra):
    payload = {
        "setup_definition_id": current_setup_definition().id, "mode": "prop", "rulebook": "custom_50k",
        "risk_policy": {"type": "buffer_divisor", "divisor": 3, "floor_usd": 300},
        "execution_policy": {"direction": direction, "penalty_profile": penalty, **extra.pop("execution_policy", {})},
        **extra,
    }
    return simulate_setup(con, parse_simulation_request(payload, con))


def rows_by_start(result):
    return {p["start_date"]: p for p in result["paths"]}


# --- availability ----------------------------------------------------------------------------------------------


def test_reverse_prop_runs_with_the_stored_reverse_outcomes(db):
    add_reverse_results(db, profiles=())
    result = run(db, "reverse")
    assert result["prop_supported"] is True and result["summary"]["evaluations"] == len(result["paths"]) > 0
    assert result["direction_mode"] == "reverse" and result["simulation"]["execution_policy"]["lens_label"] == "Reverse · unmanaged"
    assert result["replay_coverage"]["layers"][0]["table"] == "reverse_fixed_r_results"
    assert result["replay_coverage"]["status"] == "complete"


def test_reverse_trades_are_the_stored_reversed_geometry_not_the_original(db):
    add_reverse_results(db, profiles=())
    ids = resolve_setup_matches(db, current_setup_definition()).opportunity_ids
    original = {t.setup_id: t for t in load_prop_trades(db, setup_ids=ids, target_r=2.0, penalty_profile="zero").trades}
    reverse = {t.setup_id: t for t in load_prop_trades(db, setup_ids=ids, target_r=2.0, penalty_profile="zero", direction_mode="reverse").trades}
    assert set(reverse) <= set(original) | set(reverse) and reverse
    for setup_id, trade in reverse.items():
        if setup_id in original:
            assert trade.side != original[setup_id].side
            # the mirror reflects the stop through the entry: above it for a reversed short, below it for a reversed long
            assert trade.structural_stop_price == (105.0 if trade.side == "sell" else 95.0)
            assert abs(trade.structural_stop_price - trade.signal_entry_reference) == abs(
                original[setup_id].structural_stop_price - original[setup_id].signal_entry_reference)
            assert trade.signal_entry_reference == original[setup_id].signal_entry_reference == 100.0
            assert trade.order_ts == original[setup_id].order_ts and trade.session_date == original[setup_id].session_date


def test_a_reverse_account_trades_the_same_opportunities_as_the_original_one(db):
    add_reverse_results(db, profiles=())
    original, reverse = run(db, "original"), run(db, "reverse")
    assert original["eligible_start_count"] == reverse["eligible_start_count"]
    assert [p["start_date"] for p in original["paths"]] == [p["start_date"] for p in reverse["paths"]]
    assert original["layers"]["setup_matches"] == reverse["layers"]["setup_matches"]


def test_prop_break_even_stays_unavailable_for_both_directions_with_an_explicit_notice(db):
    add_reverse_results(db, profiles=())
    for direction in ("original", "reverse"):
        result = run(db, direction, execution_policy={"break_even_trigger_r": 1.0})
        assert result["prop_supported"] is False and result["prop_notice"] == PROP_UNSUPPORTED_LENS_NOTICE
        assert result["summary"] is None and result["replay_coverage"]["status"] == "not_applicable"
    assert "Reverse" in PROP_UNSUPPORTED_LENS_NOTICE and "break-even" in PROP_UNSUPPORTED_LENS_NOTICE


# --- Reverse differs from Original only through the execution outcome ------------------------------------------


def test_an_economic_twin_reverse_account_is_identical_to_the_original_account(db):
    add_reverse_results(db, profiles=(), mirror="twin")
    original, reverse = run(db, "original"), run(db, "reverse")
    assert original["summary"] == reverse["summary"]
    assert original["paths"] == reverse["paths"]


def test_reverse_differs_only_in_windows_that_contain_a_changed_outcome(db):
    twin_ids = [r[0] for r in db.execute("SELECT setup_id FROM fixed_r_results WHERE outcome IN ('WIN','LOSS') ORDER BY order_creation_ts").fetchall()]
    flipped = twin_ids[len(twin_ids) // 2]
    session = db.execute("SELECT session_date FROM setups WHERE setup_id = ?", [flipped]).fetchone()[0]
    add_reverse_results(db, profiles=(), mirror="twin", flip_setups=(flipped,))
    original, reverse = rows_by_start(run(db, "original")), rows_by_start(run(db, "reverse"))
    assert original.keys() == reverse.keys()
    differing = {start for start in original if original[start] != reverse[start]}
    containing = {start for start in original if date.fromisoformat(start) <= session <= date.fromisoformat(start) + timedelta(days=29)}
    assert differing and differing <= containing
    assert all(original[start] == reverse[start] for start in original.keys() - containing)


def test_reverse_position_sizing_uses_the_same_authoritative_sizer(db):
    add_reverse_results(db, profiles=(), mirror="twin")
    start = next(p["start_date"] for p in run(db, "original")["paths"] if p["trades_taken"] >= 3)
    detail = {d: run(db, d, detail_start_date=start)["detail"] for d in ("original", "reverse")}
    original_rows = {t["setup_id"]: t for t in detail["original"]["trades"]}
    reverse_rows = {t["setup_id"]: t for t in detail["reverse"]["trades"]}
    assert original_rows and original_rows.keys() == reverse_rows.keys()
    for setup_id, row in original_rows.items():
        assert (row["contracts"], row["risk_budget_usd"], row["stop_ticks"]) == (
            reverse_rows[setup_id]["contracts"], reverse_rows[setup_id]["risk_budget_usd"], reverse_rows[setup_id]["stop_ticks"])


def test_dynamic_risk_stays_chronological_for_reverse(db):
    add_reverse_results(db, profiles=(), mirror="invert")
    start = next(p["start_date"] for p in run(db, "reverse")["paths"] if p["trades_taken"] >= 3)
    trades = run(db, "reverse", detail_start_date=start)["detail"]["trades"]
    taken = [t for t in trades if t["status"] in ("SETTLED", "OPEN_AT_END")]
    assert taken
    assert [t["order_ts"] for t in trades] == sorted(t["order_ts"] for t in trades)
    for before, after in zip(taken, taken[1:]):
        if before["status"] == "SETTLED" and before["exit_ts"] <= after["order_ts"]:
            assert after["balance_before"] == before["balance_after"]


# --- explicit coverage: no fallback, no synthesis, no silent drop -----------------------------------------------


def test_missing_reverse_replay_is_an_explicit_coverage_error_not_a_fallback_to_original(db):
    # Original has stored results for every direction-agnostic layer; Reverse has none at all.
    with pytest.raises(ReplayCoverageError) as raised:
        run(db, "reverse")
    coverage = raised.value.coverage
    assert coverage["status"] == "missing" and coverage["layers"][0]["table"] == "reverse_fixed_r_results"
    assert coverage["layers"][0]["covered"] == 0 and coverage["layers"][0]["missing"] == coverage["layers"][0]["matched"] > 0
    # ... while the same account under Original runs.
    assert run(db, "original")["summary"]["evaluations"] > 0


def test_a_stored_original_penalty_never_stands_in_for_the_missing_reverse_penalty(db):
    add_reverse_results(db, profiles=())                                     # Reverse zero exists, Reverse moderate does not
    db.execute("""
        CREATE TABLE IF NOT EXISTS slipped_fixed_r_results AS SELECT * FROM (SELECT
            setup_id, policy_name, target_r, 'moderate' AS slippage_profile, execution_model_version, resolution, side,
            instrument, signal_entry_reference, order_creation_ts, fill_time, fill_price, fill_price AS raw_fill_price,
            structural_stop_price, structural_stop_price AS stop_trigger_price, target_price AS target_trigger_price,
            risk_points, risk_ticks, target_distance_ticks, effective_target_r, target_price, outcome, exit_time,
            exit_price, exit_reason, bars_examined, 0 AS entry_slippage_ticks, 0 AS stop_slippage_ticks,
            0 AS target_slippage_ticks, evaluated_at FROM fixed_r_results) LIMIT 0""")
    db.execute("""
        INSERT INTO slipped_fixed_r_results SELECT
            setup_id, policy_name, target_r, 'moderate', execution_model_version, resolution, side, instrument,
            signal_entry_reference, order_creation_ts, fill_time, fill_price, fill_price, structural_stop_price,
            structural_stop_price, target_price, risk_points, risk_ticks, target_distance_ticks, effective_target_r,
            target_price, outcome, exit_time, exit_price, exit_reason, bars_examined, 0, 0, 0, evaluated_at
        FROM fixed_r_results""")
    assert run(db, "original", penalty="moderate")["prop_supported"] is True
    with pytest.raises(ReplayCoverageError) as raised:
        run(db, "reverse", penalty="moderate")
    coverage = raised.value.coverage
    penalty = next(layer for layer in coverage["layers"] if layer["key"] == "execution_penalty")
    assert penalty["table"] == "reverse_slipped_fixed_r_results" and penalty["covered"] == 0 and penalty["blocking"] is True
    assert "build-reverse-execution" in str(raised.value) and "--target-r 2" in str(raised.value)


def test_reverse_with_a_stored_execution_penalty_runs_and_reports_both_layers(db):
    add_reverse_results(db, profiles=("moderate",))
    result = run(db, "reverse", penalty="moderate")
    assert result["prop_supported"] is True and result["penalty_profile"] == "moderate"
    keys = {layer["key"]: layer for layer in result["replay_coverage"]["layers"]}
    assert keys["outcomes"]["status"] == keys["execution_penalty"]["status"] == "complete"
    assert keys["execution_penalty"]["table"] == "reverse_slipped_fixed_r_results"


def test_partial_reverse_coverage_is_reported_and_never_silently_dropped(db):
    add_reverse_results(db, profiles=())
    victims = [r[0] for r in db.execute("SELECT setup_id FROM reverse_fixed_r_results ORDER BY setup_id LIMIT 3").fetchall()]
    db.execute("DELETE FROM reverse_fixed_r_results WHERE setup_id IN (SELECT unnest(?))", [victims])
    result = run(db, "reverse")
    layer = result["replay_coverage"]["layers"][0]
    assert result["replay_coverage"]["status"] == "partial" and layer["missing"] == 3
    assert set(layer["missing_sample"]) == set(victims) and result["layers"]["replay_covered"] == layer["matched"] - 3


def test_the_reverse_penalty_table_is_additive_and_untouched_by_reading(db):
    add_reverse_results(db, profiles=("moderate",))
    tables = ("fixed_r_results", "reverse_fixed_r_results", "reverse_slipped_fixed_r_results", "setups")
    before = {t: db.execute(f"SELECT count(*), sum(hash(setup_id)) FROM {t}").fetchone() for t in tables}
    run(db, "reverse", penalty="moderate")
    run(db, "original")
    assert before == {t: db.execute(f"SELECT count(*), sum(hash(setup_id)) FROM {t}").fetchone() for t in tables}
