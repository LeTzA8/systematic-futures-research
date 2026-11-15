"""Integration tests: setup_features inside the Results Explorer slicer.

    setups_sequenced  LEFT JOIN  setup_features  JOIN  fixed_r_results

Synthetic rows are built directly in an in-memory DuckDB, so these tests are
independent of the real data. Bar views exist only as tripwires that raise if
anything reads them, and the replay entry points are patched to raise.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time

import duckdb
import pandas as pd
import pytest

from src.research.feature_schema import (
    FEATURE_VERSION,
    TABLE_COLUMNS,
    init_setup_features_table,
)
from src.research_db import create_setups_sequenced_view
from src.replay.fixed_r import FixedROutcome
from src.replay.results import init_results_table, save_results
from src.replay.slicing import (
    FILTER_DEFINITIONS,
    build_filter_description,
    list_filter_definitions,
    slice_population,
    validate_filters,
)


@dataclass
class _Row:
    setup_id: str
    session_date: str
    order_utc: str
    risk_ticks: int
    outcome: str
    features: dict | None  # None -> no setup_features row at all
    feature_version: str = FEATURE_VERSION


def _f(range60, ret, minutes):
    return {"minutes_since_open": minutes, "return_30m": ret, "range_60m_ticks": range60}


ROWS = [
    _Row("S1", "2024-01-02", "2024-01-02 14:35", 10, "WIN", _f(150, -0.001, 5)),
    _Row("S2", "2024-01-02", "2024-01-02 14:50", 25, "LOSS", _f(300, 0.004, 20)),
    _Row("S3", "2024-01-03", "2024-01-03 14:36", 15, "LOSS", _f(200, 0.001, 6)),
    _Row("S4", "2024-01-03", "2024-01-03 14:52", 8, "WIN", _f(100, -0.002, 22)),
    _Row("S5", "2024-01-04", "2024-01-04 14:40", 20, "WIN", _f(None, None, 10)),
    _Row("S6", "2024-01-05", "2024-01-05 14:41", 30, "LOSS", None),
    _Row("S7", "2024-01-08", "2024-01-08 14:42", 5, "WIN", _f(50, 0.0, 12), feature_version="v0-stale"),
    _Row("S8", "2024-01-09", "2024-01-09 14:43", 12, "AMBIGUOUS", _f(120, 0.0021, 13)),
]
TARGET_R = 2.0


def _outcome(r: _Row) -> FixedROutcome:
    order_ts = pd.Timestamp(r.order_utc, tz="UTC")
    return FixedROutcome(
        setup_id=r.setup_id, policy_name="FixedR", target_r=TARGET_R, execution_model_version="v1",
        resolution="1m", side="buy", instrument="NQ", signal_entry_reference=100.0,
        order_creation_ts=order_ts, fill_time=order_ts, fill_price=100.0, structural_stop_price=95.0,
        risk_points=r.risk_ticks * 0.25, risk_ticks=r.risk_ticks, target_distance_ticks=2 * r.risk_ticks,
        effective_target_r=2.0 if r.outcome == "WIN" else None, target_price=110.0, outcome=r.outcome,
        exit_time=order_ts + pd.Timedelta(minutes=5), exit_price=None, exit_reason=r.outcome, bars_examined=5,
    )


@pytest.fixture
def con(monkeypatch) -> duckdb.DuckDBPyConnection:
    import src.replay.fixed_r as fixed_r
    import src.replay.results as results

    def _no_replay(*args, **kwargs):
        raise AssertionError("slicing must never invoke the replay engine")

    for module, name in ((results, "run_fixed_r_all_setups"), (results, "replay_fixed_r_setup"),
                         (results, "replay_setup"), (fixed_r, "replay_setup")):
        monkeypatch.setattr(module, name, _no_replay)

    connection = duckdb.connect(":memory:")
    setups = pd.DataFrame(
        [
            {
                "setup_id": r.setup_id,
                "session_date": pd.Timestamp(r.session_date).date(),
                "order_creation_ts": pd.Timestamp(r.order_utc, tz="UTC"),
                "instrument": "NQ", "side": "buy", "risk_ticks": r.risk_ticks,
            }
            for r in ROWS
        ]
    )
    connection.register("_src", setups)
    connection.execute("CREATE TABLE setups AS SELECT * FROM _src")
    connection.unregister("_src")
    create_setups_sequenced_view(connection)
    # Tripwires: any bar access during slicing raises instead of silently working.
    connection.execute("CREATE VIEW bars_1m AS SELECT error('bars_1m read during slicing') AS x")
    connection.execute("CREATE VIEW bars_1s AS SELECT error('bars_1s read during slicing') AS x")

    init_results_table(connection)
    save_results(connection, [_outcome(r) for r in ROWS])

    init_setup_features_table(connection)
    features = pd.DataFrame(
        [
            {"setup_id": r.setup_id, "feature_version": r.feature_version, **r.features}
            for r in ROWS
            if r.features is not None
        ],
        columns=list(TABLE_COLUMNS),
    )
    connection.register("_features", features)
    connection.execute("INSERT INTO setup_features SELECT * FROM _features")
    connection.unregister("_features")
    return connection


def ids(con, filters) -> set[str]:
    """Setup ids the slicer's own WHERE clause selects (for exact-population checks)."""
    from src.replay.slicing import _BASE_JOIN_SQL, _build_where_clause

    where, params = _build_where_clause(validate_filters(filters))
    rows = con.execute(
        f"SELECT s.setup_id {_BASE_JOIN_SQL} {where}",
        [FEATURE_VERSION, TARGET_R, "v1", "1m", *params],
    ).fetchall()
    return {r[0] for r in rows}


def f(field, operator, value):
    return {"field": field, "operator": operator, "value": value}


# ---------------------------------------------------------------------------
# Join + baseline integrity
# ---------------------------------------------------------------------------


def test_no_filters_keeps_setups_without_or_with_stale_features(con):
    result = slice_population(con, TARGET_R, [])
    assert result["baseline"]["total"] == len(ROWS)
    assert result["filtered"]["total"] == len(ROWS)
    assert ids(con, []) == {r.setup_id for r in ROWS}  # S6 (no row) and S7 (stale) included


def test_baseline_identical_with_and_without_feature_rows(con):
    with_features = slice_population(con, TARGET_R, [])["baseline"]
    con.execute("DELETE FROM setup_features")
    without_features = slice_population(con, TARGET_R, [])["baseline"]
    assert with_features == without_features
    stored = con.execute("SELECT count(*) FROM fixed_r_results").fetchone()[0]
    assert with_features["total"] == stored


def test_join_does_not_duplicate_rows(con):
    joined = con.execute(
        "SELECT count(*), count(DISTINCT s.setup_id) FROM setups_sequenced s "
        "LEFT JOIN setup_features f ON f.setup_id = s.setup_id AND f.feature_version = ?",
        [FEATURE_VERSION],
    ).fetchone()
    assert joined == (len(ROWS), len(ROWS))


def test_slicer_works_on_connection_without_features_table():
    connection = duckdb.connect(":memory:")
    connection.execute("CREATE TABLE setups AS SELECT 'X1' setup_id, DATE '2024-01-02' session_date, "
                       "TIMESTAMPTZ '2024-01-02 14:35:00+00' order_creation_ts")
    create_setups_sequenced_view(connection)
    init_results_table(connection)
    result = slice_population(connection, TARGET_R, [])
    assert result["available"] is False  # no stored results, but no crash on the join


# ---------------------------------------------------------------------------
# NULL / version semantics
# ---------------------------------------------------------------------------


def test_numeric_filter_excludes_null_missing_and_stale_features(con):
    assert ids(con, [f("range_60m_ticks", "<=", 100000)]) == {"S1", "S2", "S3", "S4", "S8"}
    assert ids(con, [f("return_30m", ">=", -1.0)]) == {"S1", "S2", "S3", "S4", "S8"}


def test_stale_feature_version_rows_are_never_used(con):
    assert ids(con, [f("range_60m_ticks", "<=", 60)]) == set()  # only S7 (stale) has 50


def test_features_warning_only_when_feature_filter_hits_unbuilt_table(con):
    assert slice_population(con, TARGET_R, [f("range_60m_ticks", ">=", 1)])["features_warning"] is None
    con.execute("DELETE FROM setup_features")
    assert slice_population(con, TARGET_R, [f("setup_sequence", "=", 1)])["features_warning"] is None
    warned = slice_population(con, TARGET_R, [f("range_60m_ticks", ">=", 1)])
    assert "not been built" in warned["features_warning"]
    assert warned["filtered"]["total"] == 0


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


def test_between_is_inclusive(con):
    assert ids(con, [f("range_60m_ticks", "between", [100, 150])]) == {"S1", "S4", "S8"}


def test_greater_equal_and_less_equal_boundaries(con):
    assert ids(con, [f("range_60m_ticks", ">=", 150)]) == {"S1", "S2", "S3"}
    assert ids(con, [f("range_60m_ticks", "<=", 150)]) == {"S1", "S4", "S8"}


def test_equality_on_integer_feature(con):
    assert ids(con, [f("minutes_since_open", "=", 5)]) == {"S1"}


def test_signed_return_between(con):
    assert ids(con, [f("return_30m", "between", [-0.002, 0.001])]) == {"S1", "S3", "S4"}


def test_risk_ticks_filter_reads_canonical_column(con):
    # S7's feature row is stale, yet its canonical risk is still filterable.
    assert FILTER_DEFINITIONS["risk_ticks"].sql_column == "s.risk_ticks"
    assert ids(con, [f("risk_ticks", "<=", 12)]) == {"S1", "S4", "S7", "S8"}
    assert ids(con, [f("risk_ticks", "between", [10, 20])]) == {"S1", "S3", "S5", "S8"}


# ---------------------------------------------------------------------------
# Manual AND conjunction with statistics
# ---------------------------------------------------------------------------


def test_conjunction_first_setup_and_feature_thresholds(con):
    filters = [
        f("setup_sequence", "=", 1),
        f("range_60m_ticks", ">=", 150),
        f("return_30m", "<=", 0.002),
        f("minutes_since_open", "<=", 10),
    ]
    # S1 (150, -0.001, 5) and S3 (200, 0.001, 6) qualify; S5 has NULL range_60m, S6 no row,
    # S7 stale, S8 range 120, S2/S4 are second setups of their session.
    assert ids(con, filters) == {"S1", "S3"}
    result = slice_population(con, TARGET_R, filters)
    filtered = result["filtered"]
    assert (filtered["total"], filtered["wins"], filtered["losses"]) == (2, 1, 1)
    assert filtered["net_r"] == pytest.approx(2.0 - 1.0)
    assert filtered["expectancy_r"] == pytest.approx(0.5)
    assert filtered["win_rate_ci_95"] is not None
    assert filtered["retained_pct"] == pytest.approx(2 / len(ROWS) * 100.0)
    assert result["baseline"]["total"] == len(ROWS)


def test_changing_feature_filter_only_rereads_stored_rows(con):
    before = con.execute("SELECT count(*), max(evaluated_at) FROM fixed_r_results").fetchone()
    for threshold in (50, 100, 150):
        slice_population(con, TARGET_R, [f("range_60m_ticks", ">=", threshold)])
    assert con.execute("SELECT count(*), max(evaluated_at) FROM fixed_r_results").fetchone() == before


def test_slice_latency_is_interactive(con):
    filters = [f("setup_sequence", "=", 1), f("range_60m_ticks", ">=", 100), f("return_30m", "between", [-0.01, 0.01])]
    slice_population(con, TARGET_R, filters)  # warm
    started = time.perf_counter()
    slice_population(con, TARGET_R, filters)
    assert time.perf_counter() - started < 0.5


# ---------------------------------------------------------------------------
# Validation + display
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [
        f("range_60m_ticks", "between", [8, 4]),  # reversed
        f("range_60m_ticks", "between", 4),  # not a pair
        f("range_60m_ticks", ">=", "abc"),
        f("range_60m_ticks", ">=", 4.5),  # integer-only dimension
        f("range_60m_ticks", ">=", True),
        f("return_30m", ">=", math.nan),
        f("return_30m", ">=", math.inf),
        f("return_30m", "=", 0.001),  # '=' not offered for continuous values
        f("range_60m_ticks", "<", 4),  # operator not allowlisted
        f("range_60m_ticks", ">=", None),
        f("range_60m_ticks; DROP TABLE setups", ">=", 1),
    ],
)
def test_invalid_numeric_filters_rejected(bad):
    with pytest.raises(ValueError):
        validate_filters([bad])


def test_numeric_values_are_normalized():
    validated = validate_filters([
        f("range_60m_ticks", ">=", "4"),
        f("return_30m", "between", ["-0.004", 0.006]),
    ])
    assert validated[0].value == 4 and isinstance(validated[0].value, int)
    assert validated[1].value == [-0.004, 0.006]


@pytest.mark.parametrize(
    "flt, text",
    [
        (f("range_60m_ticks", ">=", 100), "60m Range ≥ 100 ticks"),
        (f("return_30m", "between", [-0.002, 0.001]), "30m Return -0.20% to +0.10%"),
        (f("risk_ticks", "<=", 20), "Risk ≤ 20 ticks"),
        (f("minutes_since_open", "<=", 30), "Minutes Since Open ≤ 30"),
        (f("range_60m_ticks", "between", [100, 200]), "60m Range 100 to 200 ticks"),
    ],
)
def test_filter_descriptions_are_human_readable(flt, text):
    assert build_filter_description(validate_filters([flt])) == text


def test_filter_definitions_expose_numeric_metadata_and_observed_ranges(con):
    dims = {d["field"]: d for d in list_filter_definitions(con)}
    range60 = dims["range_60m_ticks"]
    assert range60["value_type"] == "number" and range60["category"] == "Market Context"
    assert range60["operators"] == [">=", "<=", "between", "="]
    assert range60["source"] == "setup_features" and range60["unit"] == "ticks"
    assert range60["observed"]["non_null"] == 5  # S1-S4, S8 (not S5 NULL / S6 missing / S7 stale)
    assert (range60["observed"]["min"], range60["observed"]["max"]) == (100.0, 300.0)
    assert dims["risk_ticks"]["source"] == "canonical"
    assert dims["risk_ticks"]["observed"]["non_null"] == len(ROWS)
    categories = {d["category"] for d in dims.values() if d["value_type"] == "number"}
    assert categories == {"Setup Geometry", "Market Context"}
    assert len([d for d in dims.values() if d["value_type"] == "number"]) == 4
