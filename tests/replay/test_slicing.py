"""Tests for the generic results-slicing layer (src.replay.slicing).

Builds a small synthetic dataset directly in an in-memory DuckDB connection so
these tests never depend on the real canonical setups/bars parquet files and
never touch the replay engine.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import pandas as pd
import pytest

from src.research_db import create_setups_sequenced_view
from src.replay.fixed_r import FixedROutcome
from src.replay.results import init_results_table, save_results
from src.replay.slicing import (
    FILTER_DEFINITIONS,
    build_filter_description,
    build_filter_id,
    list_filter_definitions,
    slice_population,
    validate_filters,
)


@dataclass
class _Row:
    setup_id: str
    session_date: str
    order_creation_ts: str  # UTC, "YYYY-MM-DD HH:MM:SS"
    instrument: str
    side: str
    outcome: str
    effective_target_r: float | None = None


# Session weekdays: 2024-01-02 is a Tuesday, 2024-01-03 a Wednesday, 2024-01-04 a Thursday.
ROWS = [
    # session 2024-01-02: sequence 1, 2, 3
    _Row("SETS-001", "2024-01-02", "2024-01-02 14:35:00", "NQ", "buy", "WIN", 2.05),
    _Row("SETS-002", "2024-01-02", "2024-01-02 14:50:00", "ES", "sell", "LOSS"),
    _Row("SETS-003", "2024-01-02", "2024-01-02 15:05:00", "NQ", "buy", "WIN", 1.95),
    # session 2024-01-03: sequence 1, 2
    _Row("SETS-004", "2024-01-03", "2024-01-03 14:36:00", "NQ", "buy", "LOSS"),
    _Row("SETS-005", "2024-01-03", "2024-01-03 14:52:00", "NQ", "sell", "AMBIGUOUS"),
    # session 2024-01-04: identical order_creation_ts -> deterministic setup_id tie-break
    _Row("TIE-A", "2024-01-04", "2024-01-04 14:40:00", "ES", "buy", "NO_EXIT"),
    _Row("TIE-B", "2024-01-04", "2024-01-04 14:40:00", "ES", "buy", "WIN", 2.10),
]

TARGET_R = 2.0
VERSION = "v1"
RESOLUTION = "1m"


@pytest.fixture
def con() -> duckdb.DuckDBPyConnection:
    connection = duckdb.connect(":memory:")

    setups_df = pd.DataFrame(
        [
            {
                "setup_id": r.setup_id,
                "session_date": pd.Timestamp(r.session_date).date(),
                "order_creation_ts": pd.Timestamp(r.order_creation_ts, tz="UTC"),
                "instrument": r.instrument,
                "side": r.side,
            }
            for r in ROWS
        ]
    )
    connection.register("_setups_src", setups_df)
    connection.execute("CREATE TABLE setups AS SELECT * FROM _setups_src")
    connection.unregister("_setups_src")
    create_setups_sequenced_view(connection)

    init_results_table(connection)
    outcomes = []
    for r in ROWS:
        order_ts = pd.Timestamp(r.order_creation_ts, tz="UTC")
        is_decided_or_more = r.outcome in ("WIN", "LOSS", "AMBIGUOUS")
        outcomes.append(
            FixedROutcome(
                setup_id=r.setup_id,
                policy_name="FixedR",
                target_r=TARGET_R,
                execution_model_version=VERSION,
                resolution=RESOLUTION,
                side=r.side,
                instrument=r.instrument,
                signal_entry_reference=100.0,
                order_creation_ts=order_ts,
                fill_time=order_ts,
                fill_price=100.0,
                structural_stop_price=95.0,
                risk_points=5.0,
                risk_ticks=20,
                target_distance_ticks=int(20 * TARGET_R),
                effective_target_r=r.effective_target_r,
                target_price=100.0 + 5.0 * TARGET_R,
                outcome=r.outcome,
                exit_time=order_ts + pd.Timedelta(minutes=5) if is_decided_or_more else None,
                exit_price=110.0 if r.outcome == "WIN" else (95.0 if r.outcome == "LOSS" else None),
                exit_reason="TARGET" if r.outcome == "WIN" else ("STOP" if r.outcome == "LOSS" else r.outcome),
                bars_examined=5,
            )
        )
    save_results(connection, outcomes)
    return connection


# ---------------------------------------------------------------------------
# Setup sequence derivation
# ---------------------------------------------------------------------------


def test_setup_sequence_first_setup_gets_one(con):
    df = con.execute(
        "SELECT setup_id, setup_sequence FROM setups_sequenced WHERE setup_id = 'SETS-001'"
    ).df()
    assert df.iloc[0]["setup_sequence"] == 1


def test_setup_sequence_orders_by_order_creation_ts(con):
    df = con.execute(
        "SELECT setup_id, setup_sequence FROM setups_sequenced "
        "WHERE session_date = DATE '2024-01-02' ORDER BY setup_sequence"
    ).df()
    assert df["setup_id"].tolist() == ["SETS-001", "SETS-002", "SETS-003"]
    assert df["setup_sequence"].tolist() == [1, 2, 3]


def test_setup_sequence_ties_break_on_setup_id_ascending(con):
    df = con.execute(
        "SELECT setup_id, setup_sequence FROM setups_sequenced "
        "WHERE session_date = DATE '2024-01-04' ORDER BY setup_sequence"
    ).df()
    # TIE-A and TIE-B share order_creation_ts; 'TIE-A' < 'TIE-B' lexicographically.
    assert df["setup_id"].tolist() == ["TIE-A", "TIE-B"]
    assert df["setup_sequence"].tolist() == [1, 2]


def test_setup_sequence_resets_per_session(con):
    df = con.execute(
        "SELECT setup_id, setup_sequence FROM setups_sequenced "
        "WHERE session_date = DATE '2024-01-03' ORDER BY setup_sequence"
    ).df()
    assert df["setup_id"].tolist() == ["SETS-004", "SETS-005"]
    assert df["setup_sequence"].tolist() == [1, 2]


# ---------------------------------------------------------------------------
# Single filters
# ---------------------------------------------------------------------------


def test_filter_setup_sequence_le_1(con):
    result = slice_population(con, TARGET_R, [{"field": "setup_sequence", "operator": "<=", "value": 1}])
    assert result["filtered"]["total"] == 3  # SETS-001, SETS-004, TIE-A
    assert result["filtered"]["wins"] == 1
    assert result["filtered"]["losses"] == 1
    assert result["filtered"]["no_exit"] == 1


def test_filter_weekday_tuesday(con):
    result = slice_population(con, TARGET_R, [{"field": "session_weekday", "operator": "=", "value": 2}])
    assert result["filtered"]["total"] == 3  # SETS-001, SETS-002, SETS-003
    assert result["filtered"]["wins"] == 2
    assert result["filtered"]["losses"] == 1


def test_filter_weekday_thursday(con):
    result = slice_population(con, TARGET_R, [{"field": "session_weekday", "operator": "=", "value": 4}])
    assert result["filtered"]["total"] == 2  # TIE-A, TIE-B
    assert result["filtered"]["no_exit"] == 1


def test_filter_instrument_nq(con):
    result = slice_population(con, TARGET_R, [{"field": "instrument", "operator": "=", "value": "NQ"}])
    assert result["filtered"]["total"] == 4  # SETS-001, SETS-003, SETS-004, SETS-005


def test_filter_side_sell(con):
    result = slice_population(con, TARGET_R, [{"field": "side", "operator": "=", "value": "sell"}])
    assert result["filtered"]["total"] == 2  # SETS-002, SETS-005


def test_filter_weekday_accepts_display_label(con):
    """Coercion accepts the human label 'Tuesday' as an alias for session_weekday=2."""
    result = slice_population(con, TARGET_R, [{"field": "session_weekday", "operator": "=", "value": "Tuesday"}])
    assert result["filtered"]["total"] == 3


def test_filter_instrument_es(con):
    result = slice_population(con, TARGET_R, [{"field": "instrument", "operator": "=", "value": "ES"}])
    assert result["filtered"]["total"] == 3  # SETS-002, TIE-A, TIE-B


# ---------------------------------------------------------------------------
# Conjunction
# ---------------------------------------------------------------------------


def test_conjunction_sequence_instrument_weekday(con):
    filters = [
        {"field": "setup_sequence", "operator": "<=", "value": 1},
        {"field": "instrument", "operator": "=", "value": "NQ"},
        {"field": "session_weekday", "operator": "=", "value": 2},
    ]
    result = slice_population(con, TARGET_R, filters)
    assert result["filtered"]["total"] == 1  # only SETS-001 satisfies all three
    assert result["filtered"]["wins"] == 1
    assert result["filtered"]["win_rate"] == pytest.approx(1.0)
    assert result["filter_description"] == (
        "Setup sequence ≤ 1 AND Instrument = NQ AND Weekday = Tuesday"
    )


# ---------------------------------------------------------------------------
# No hidden state
# ---------------------------------------------------------------------------


def test_no_filters_returns_baseline(con):
    result = slice_population(con, TARGET_R, [])
    assert result["filtered"]["total"] == result["baseline"]["total"] == 7
    assert result["filters"] == []
    assert result["filter_description"] == "All setups (no filters)"


# ---------------------------------------------------------------------------
# Duplicate dimensions
# ---------------------------------------------------------------------------


def test_duplicate_dimension_replaces_not_stacks(con):
    filters = [
        {"field": "session_weekday", "operator": "=", "value": 2},
        {"field": "session_weekday", "operator": "=", "value": 3},
    ]
    validated = validate_filters(filters)
    assert len(validated) == 1
    assert validated[0].value == 3

    result = slice_population(con, TARGET_R, filters)
    # If both conditions had been AND-ed together no row could satisfy both
    # weekday = Tuesday and weekday = Wednesday simultaneously (0 rows).
    # The engine instead keeps only the later condition.
    assert result["filtered"]["total"] == 2  # SETS-004, SETS-005
    assert result["filtered"]["wins"] == 0
    assert result["filtered"]["losses"] == 1
    assert result["filtered"]["ambiguous"] == 1


def test_unknown_field_rejected(con):
    with pytest.raises(ValueError):
        validate_filters([{"field": "not_a_real_field", "operator": "=", "value": "x"}])


def test_disallowed_operator_rejected(con):
    with pytest.raises(ValueError):
        validate_filters([{"field": "session_weekday", "operator": "<=", "value": 1}])


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_win_rate_denominator_excludes_ambiguous_and_no_exit(con):
    result = slice_population(con, TARGET_R, [])
    f = result["filtered"]
    assert f["wins"] == 3
    assert f["losses"] == 2
    assert f["ambiguous"] == 1
    assert f["no_exit"] == 1
    assert f["decided_trades"] == 5
    assert f["win_rate"] == pytest.approx(3 / 5)


def test_expectancy_uses_actual_effective_target_r_over_decided_only(con):
    result = slice_population(con, TARGET_R, [])
    f = result["filtered"]
    win_rate = 3 / 5
    loss_rate = 2 / 5
    avg_win_effective_r = (2.05 + 1.95 + 2.10) / 3
    expected = win_rate * avg_win_effective_r - loss_rate * 1.0
    assert f["expectancy_r"] == pytest.approx(expected)


def test_data_retained_pct(con):
    result = slice_population(con, TARGET_R, [{"field": "setup_sequence", "operator": "<=", "value": 1}])
    assert result["filtered"]["retained_pct"] == pytest.approx(3 / 7 * 100)


# ---------------------------------------------------------------------------
# Baseline
# ---------------------------------------------------------------------------


def test_baseline_matches_target_version_resolution(con):
    result = slice_population(
        con, TARGET_R, [], execution_model_version=VERSION, resolution=RESOLUTION
    )
    assert result["target_r"] == TARGET_R
    assert result["execution_model_version"] == VERSION
    assert result["resolution"] == RESOLUTION
    assert result["baseline"]["total"] == 7


def test_baseline_unaffected_by_filters(con):
    unfiltered = slice_population(con, TARGET_R, [])
    filtered = slice_population(
        con, TARGET_R, [{"field": "instrument", "operator": "=", "value": "NQ"}]
    )
    a, b = unfiltered["baseline"], filtered["baseline"]
    assert a.keys() == b.keys()
    for key in a:
        assert a[key] == pytest.approx(b[key]) if isinstance(a[key], float) else a[key] == b[key]


# ---------------------------------------------------------------------------
# Stored results only (never triggers replay)
# ---------------------------------------------------------------------------


def test_missing_target_r_reports_unavailable_without_replay(con):
    # target_r=2.25 has no stored rows in this synthetic DB, and this DB has no
    # bars_1m/bars_1s views at all -- if slice_population ever attempted a
    # replay it would raise, not return a clean "unavailable" response.
    result = slice_population(con, 2.25, [])
    assert result["available"] is False
    assert result["filtered"] is None
    assert "Evaluate all setups first" in result["message"]


# ---------------------------------------------------------------------------
# Filter description / id / registry
# ---------------------------------------------------------------------------


def test_filter_id_is_deterministic_and_order_independent():
    a = validate_filters(
        [
            {"field": "session_weekday", "operator": "=", "value": 2},
            {"field": "instrument", "operator": "=", "value": "NQ"},
        ]
    )
    b = validate_filters(
        [
            {"field": "instrument", "operator": "=", "value": "NQ"},
            {"field": "session_weekday", "operator": "=", "value": 2},
        ]
    )
    assert build_filter_id(a) == build_filter_id(b)


def test_filter_id_changes_with_different_filters():
    a = validate_filters([{"field": "session_weekday", "operator": "=", "value": 1}])
    b = validate_filters([{"field": "session_weekday", "operator": "=", "value": 2}])
    assert build_filter_id(a) != build_filter_id(b)


def test_list_filter_definitions_covers_all_registered_fields():
    dims = list_filter_definitions()
    assert {d["field"] for d in dims} == set(FILTER_DEFINITIONS)
    assert "initial_risk" not in FILTER_DEFINITIONS  # postponed per spec, not invented


# ---------------------------------------------------------------------------
# Statistical Layer Tests
# ---------------------------------------------------------------------------


def test_statistical_layer_decided_and_coverage_context(con):
    """Verify that decided_trades, decided_pct, Wilson CI, net_r, and expectancy_r are populated."""
    result = slice_population(con, TARGET_R, [])
    f = result["filtered"]
    assert f["total"] == 7
    assert f["wins"] == 3
    assert f["losses"] == 2
    assert f["ambiguous"] == 1
    assert f["no_exit"] == 1
    assert f["decided"] == 5
    assert f["decided_trades"] == 5
    assert f["decided_pct"] == pytest.approx(5 / 7 * 100.0)

    # 3 wins @ (2.05, 1.95, 2.10), 2 losses @ -1.0R -> net_r = 6.10 - 2.0 = 4.10R
    assert f["net_r"] == pytest.approx(4.10)
    assert f["expectancy_r"] == pytest.approx(4.10 / 5)

    # Wilson CI for 3W / 2L
    assert f["win_rate_ci_95"] is not None
    assert f["win_rate_ci_95"]["low"] < 60.0 < f["win_rate_ci_95"]["high"]


def test_statistical_layer_zero_decided_trades(con):
    """When a filter yields setups with zero wins and zero losses, metrics must be None, not 0.0."""
    # Filter only to SETS-005 (AMBIGUOUS)
    result = slice_population(
        con,
        TARGET_R,
        [
            {"field": "session_weekday", "operator": "=", "value": 3},
            {"field": "side", "operator": "=", "value": "sell"},
        ],
    )
    f = result["filtered"]
    assert f["total"] == 1
    assert f["ambiguous"] == 1
    assert f["wins"] == 0
    assert f["losses"] == 0
    assert f["decided"] == 0
    assert f["decided_trades"] == 0
    assert f["decided_pct"] == pytest.approx(0.0)
    assert f["win_rate"] is None
    assert f["win_rate_ci_95"] is None
    assert f["net_r"] is None
    assert f["expectancy_r"] is None


def test_statistical_layer_effective_target_r_exactness():
    """Verify expectancy strictly uses stored effective_target_r (e.g. 29/19) not requested target_r (1.5)."""
    mem_con = duckdb.connect(":memory:")
    init_results_table(mem_con)
    effective_r = 29.0 / 19.0  # tick-rounded target

    df_setups = pd.DataFrame(
        [
            {
                "setup_id": "TICK-001",
                "session_date": "2024-01-05",
                "order_creation_ts": "2024-01-05 14:35:00",
                "instrument": "NQ",
                "side": "buy",
            },
            {
                "setup_id": "TICK-002",
                "session_date": "2024-01-05",
                "order_creation_ts": "2024-01-05 14:36:00",
                "instrument": "NQ",
                "side": "buy",
            },
        ]
    )
    mem_con.register("_df_setups_tick", df_setups)
    create_setups_sequenced_view(mem_con, source="_df_setups_tick")

    mem_con.execute(
        """
        INSERT INTO fixed_r_results (
            setup_id, policy_name, target_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            fill_time, fill_price, structural_stop_price, risk_points, risk_ticks,
            target_distance_ticks, effective_target_r, target_price,
            outcome, exit_time, exit_price, exit_reason, bars_examined
        ) VALUES 
        ('TICK-001', 'FixedR', 1.5, 'v1', '1m', 'buy', 'NQ', 100.0, '2024-01-05 14:35:00', '2024-01-05 14:35:00', 100.0, 95.0, 5.0, 19, 29, ?, 107.25, 'WIN', '2024-01-05 14:40:00', 107.25, 'TARGET', 5),
        ('TICK-002', 'FixedR', 1.5, 'v1', '1m', 'buy', 'NQ', 100.0, '2024-01-05 14:36:00', '2024-01-05 14:36:00', 100.0, 95.0, 5.0, 19, 29, ?, 107.25, 'LOSS', '2024-01-05 14:40:00', 95.0, 'STOP', 5)
        """,
        [effective_r, effective_r],
    )

    result = slice_population(mem_con, 1.5, [])
    f = result["filtered"]
    assert f["decided"] == 2
    # net_r must be (29/19) - 1.0 = 10/19 ≈ 0.526315789R, NOT (1.5 - 1.0) = 0.5R
    expected_net_r = effective_r - 1.0
    expected_expectancy = expected_net_r / 2.0
    assert f["net_r"] == pytest.approx(expected_net_r)
    assert f["expectancy_r"] == pytest.approx(expected_expectancy)
    assert f["expectancy_r"] != pytest.approx((1.5 - 1.0) / 2.0)


def test_statistical_layer_baseline_vs_filtered_deltas(con):
    """Verify win_rate_delta_pp (percentage points) and expectancy_delta_r (R/trade)."""
    # Filter to sequence <= 1:
    # Baseline: 7 total, 5 decided (3W, 2L -> win_rate = 3/5 = 0.60), net_r = 4.10, exp = 0.82
    # Filtered (sequence <= 1): SETS-001 (WIN, 2.05R), SETS-004 (LOSS, -1.0R), TIE-A (NO_EXIT)
    # Filtered decided: 2 (1W, 1L -> win_rate = 1/2 = 0.50), net_r = 1.05, exp = 0.525
    result = slice_population(con, TARGET_R, [{"field": "setup_sequence", "operator": "<=", "value": 1}])
    f = result["filtered"]
    b = result["baseline"]

    assert b["win_rate"] == pytest.approx(0.60)
    assert f["win_rate"] == pytest.approx(0.50)

    # Delta in percentage points: (0.50 - 0.60) * 100 = -10.0 pp
    assert f["win_rate_delta_pp"] == pytest.approx(-10.0)

    # Expectancy delta: 0.525 - 0.82 = -0.295 R/trade
    assert f["expectancy_delta_r"] == pytest.approx(0.525 - 0.82)


def test_statistical_layer_all_outcomes_excluded_correctly():
    """Verify that AMBIGUOUS, NO_EXIT, INVALID_AT_ENTRY, and NO_DATA do not pollute stats."""
    mem_con = duckdb.connect(":memory:")
    init_results_table(mem_con)

    outcomes_spec = [
        ("S1", "WIN", 2.0),
        ("S2", "LOSS", 2.0),
        ("S3", "AMBIGUOUS", None),
        ("S4", "NO_EXIT", None),
        ("S5", "INVALID_AT_ENTRY", None),
        ("S6", "NO_DATA", None),
    ]

    df_setups = pd.DataFrame(
        [
            {
                "setup_id": s_id,
                "session_date": "2024-01-05",
                "order_creation_ts": f"2024-01-05 14:3{i}:00",
                "instrument": "NQ",
                "side": "buy",
            }
            for i, (s_id, _, _) in enumerate(outcomes_spec)
        ]
    )
    mem_con.register("_df_all_outcomes", df_setups)
    create_setups_sequenced_view(mem_con, source="_df_all_outcomes")

    for s_id, out, eff_r in outcomes_spec:
        mem_con.execute(
            """
            INSERT INTO fixed_r_results (
                setup_id, policy_name, target_r, execution_model_version, resolution,
                side, instrument, signal_entry_reference, order_creation_ts,
                fill_time, fill_price, structural_stop_price, risk_points, risk_ticks,
                target_distance_ticks, effective_target_r, target_price,
                outcome, exit_time, exit_price, exit_reason, bars_examined
            ) VALUES 
            (?, 'FixedR', 2.0, 'v1', '1m', 'buy', 'NQ', 100.0, '2024-01-05 14:35:00', '2024-01-05 14:35:00', 100.0, 95.0, 5.0, 20, 40, ?, 110.0, ?, '2024-01-05 14:40:00', 110.0, 'TARGET', 5)
            """,
            [s_id, eff_r, out],
        )

    res = slice_population(mem_con, 2.0, [])
    b = res["baseline"]
    assert b["total"] == 6
    assert b["wins"] == 1
    assert b["losses"] == 1
    assert b["ambiguous"] == 1
    assert b["no_exit"] == 1
    assert b["invalid_at_entry"] == 1
    assert b["no_data"] == 1

    # Decided trades = WIN + LOSS = 2
    assert b["decided"] == 2
    assert b["decided_trades"] == 2
    assert b["decided_pct"] == pytest.approx(2 / 6 * 100.0)

    # Win rate = 1 / 2 = 0.50
    assert b["win_rate"] == pytest.approx(0.50)

    # Net R = +2.0 - 1.0 = +1.0R
    assert b["net_r"] == pytest.approx(1.0)
    # Expectancy = 1.0 / 2 = +0.50R
    assert b["expectancy_r"] == pytest.approx(0.50)

    # Wilson CI for 1W / 1L: ~[9.45%, 90.55%]
    assert b["win_rate_ci_95"]["low"] == pytest.approx(9.45, abs=1e-2)
    assert b["win_rate_ci_95"]["high"] == pytest.approx(90.55, abs=1e-2)
