"""End-to-end materialization test for the setup_features build.

synthetic 1m market -> example signal -> canonical Parquet (setups + bars)
-> rebuild_setup_features -> DuckDB setup_features -> Results Explorer slice.
"""

from __future__ import annotations

from datetime import date
import hashlib
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.market_data.bars import export_canonical_bars
from src.research.feature_schema import FEATURE_VERSION, TABLE_COLUMNS
from src.research.setup_features import rebuild_setup_features
from src.research_db import init_research_db
from src.signals import export_canonical_setups, generate_example_setups
import src.signals.example as example_signal


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def dataset(tmp_path_factory, market):
    root = tmp_path_factory.mktemp("feature_build")
    roll_sessions = pd.DataFrame(columns=["session_date", "root", "symbol", "is_roll_date", "is_roll_adjacent"])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(example_signal, "MIN_RANGE_TICKS", 6)      # the synthetic walk has narrow bars
        setups, _ = generate_example_setups(market, roll_sessions)
    setups_path = export_canonical_setups(setups, root / "setups" / "canonical_setups.parquet")
    export_canonical_bars(market, "1m", root / "bars")
    return {
        "root": root,
        "setups_path": setups_path,
        "bars_pattern": root / "bars" / "1m" / "**" / "*.parquet",
        "setups": pd.read_parquet(setups_path),
    }


def _rebuild(dataset, db_path, **kwargs):
    return rebuild_setup_features(
        db_path=db_path,
        setups_path=dataset["setups_path"],
        bars_pattern=dataset["bars_pattern"],
        log=lambda *args: None,
        **kwargs,
    )


def _table(db_path) -> pd.DataFrame:
    con = duckdb.connect(str(db_path))
    try:
        return con.execute("SELECT * FROM setup_features ORDER BY setup_id").df()
    finally:
        con.close()


def test_full_build_one_row_per_setup_and_clean_validation(dataset, tmp_path):
    db_path = tmp_path / "research.duckdb"
    setups_hash = _sha(dataset["setups_path"])
    result = _rebuild(dataset, db_path)
    report = result.report
    canonical_ids = set(dataset["setups"]["setup_id"])

    assert len(canonical_ids) >= 20
    assert report["validation"]["failures_by_check"] == {}
    assert report["missing_setup_ids"] == report["extra_setup_ids"] == []
    assert report["validation"]["lookahead_checked_setups"] == len(canonical_ids)
    for name, coverage in report["coverage"].items():
        assert "unexplained" not in coverage["null_reasons"], name

    table = _table(db_path)
    assert list(table.columns) == list(TABLE_COLUMNS)
    assert set(table["setup_id"]) == canonical_ids
    assert table["setup_id"].is_unique
    assert (table["feature_version"] == FEATURE_VERSION).all()
    assert table["minutes_since_open"].notna().all()

    # Canonical data is read, never written.
    assert _sha(dataset["setups_path"]) == setups_hash
    assert list(pd.read_parquet(dataset["setups_path"]).columns) == list(dataset["setups"].columns)


def test_features_match_an_independent_pandas_calculation(dataset, market, tmp_path):
    db_path = tmp_path / "research.duckdb"
    _rebuild(dataset, db_path)
    merged = dataset["setups"].merge(_table(db_path), on="setup_id")
    checked = 0
    for row in merged.itertuples(index=False):
        bars = market[row.instrument]
        window = bars.loc[row.order_creation_ts - pd.Timedelta(minutes=60): row.order_creation_ts - pd.Timedelta(minutes=1)]
        if len(window) == 60:
            assert row.range_60m_ticks == round((window["high"].max() - window["low"].min()) / 0.25)
            checked += 1
        last_30 = window.iloc[-30:]
        if len(window) == 60 and len(last_30) == 30:
            assert row.return_30m == pytest.approx(last_30["close"].iloc[-1] / last_30["open"].iloc[0] - 1.0)
    assert checked > 0


def test_rebuild_is_idempotent_and_replaces_atomically(dataset, tmp_path):
    db_path = tmp_path / "research.duckdb"
    _rebuild(dataset, db_path)
    first = _table(db_path)
    _rebuild(dataset, db_path)
    second = _table(db_path)
    pd.testing.assert_frame_equal(first, second)
    con = duckdb.connect(str(db_path))
    try:
        assert con.execute("SELECT count(*) FROM setup_features_build").fetchone()[0] == 1
    finally:
        con.close()


def test_partial_date_range_cannot_be_written(dataset, tmp_path):
    with pytest.raises(ValueError):
        _rebuild(dataset, tmp_path / "db.duckdb", start_date=date(2024, 1, 10))
    check = _rebuild(dataset, tmp_path / "db.duckdb", write=False, start_date=date(2024, 1, 10))
    assert 0 < check.report["canonical_setups"] < len(dataset["setups"])
    assert not (tmp_path / "db.duckdb").exists()


def test_validation_failure_blocks_write_and_keeps_previous_table(dataset, tmp_path):
    db_path = tmp_path / "research.duckdb"
    _rebuild(dataset, db_path)
    before = _table(db_path)

    corrupt = dataset["setups"].copy()
    corrupt.loc[0, "order_creation_ts"] += pd.Timedelta(minutes=1)
    corrupt_path = tmp_path / "corrupt_setups.parquet"
    corrupt.to_parquet(corrupt_path, index=False)

    with pytest.raises(RuntimeError, match="NOT written"):
        rebuild_setup_features(
            db_path=db_path, setups_path=corrupt_path, bars_pattern=dataset["bars_pattern"], log=lambda *a: None
        )
    pd.testing.assert_frame_equal(_table(db_path), before)


def test_results_explorer_slices_built_features_with_stored_outcomes(dataset, tmp_path):
    from src.replay.results import run_fixed_r_all_setups
    from src.replay.slicing import slice_population

    db_path = tmp_path / "research.duckdb"
    _rebuild(dataset, db_path)
    con = init_research_db(
        db_path,
        setups_path=dataset["setups_path"],
        bars_1m_pattern=dataset["bars_pattern"],
        bars_1s_pattern=tmp_path / "no_1s" / "**" / "*.parquet",
    )
    try:
        con.execute("SET TimeZone='UTC'")
        run_fixed_r_all_setups(target_r=2.0, con=con, persist=True)

        baseline = slice_population(con, 2.0, [])
        assert baseline["baseline"]["total"] == len(dataset["setups"])
        for key in ("total", "wins", "losses", "decided", "net_r", "expectancy_r"):
            assert baseline["filtered"][key] == baseline["baseline"][key], key
        assert baseline["filtered"]["retained_pct"] == 100.0

        median_risk = float(dataset["setups"]["risk_ticks"].median())
        sliced = slice_population(con, 2.0, [
            {"field": "setup_sequence", "operator": "=", "value": 1},
            {"field": "risk_ticks", "operator": ">=", "value": int(median_risk)},
        ])
        expected = con.execute(
            """
            SELECT count(*) FROM fixed_r_results r
            JOIN setups_sequenced s USING (setup_id)
            JOIN setup_features f USING (setup_id)
            WHERE s.setup_sequence = 1 AND s.risk_ticks >= ? AND r.target_r = 2.0
            """,
            [int(median_risk)],
        ).fetchone()[0]
        assert sliced["filtered"]["total"] == expected
        assert 0 < expected < len(dataset["setups"])
    finally:
        con.close()
