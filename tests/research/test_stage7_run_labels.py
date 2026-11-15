"""Tests for Stage 7 Human-Readable Research Run Labels."""

from __future__ import annotations

import duckdb
import pytest

from src.research.combination_store import format_date_range, format_run_label, get_run, init_combination_tables, list_runs


def test_format_date_range():
    assert format_date_range("2018-01-01", "2019-12-31") == "2018–19"
    assert format_date_range("2020-01-01", "2021-06-30") == "2020–21"
    assert format_date_range("2020-05-10", "2020-11-15") == "2020"
    assert format_date_range("2015-01-01", "2025-12-31") == "2015–25"
    assert format_date_range(None, None) == ""


def test_format_run_label_with_dataset():
    config = {
        "target_r": 2.0,
        "dataset_id": "canonical_setups",
        "max_depth": 3,
        "split": {
            "discovery_start": "2018-01-01",
            "discovery_end": "2019-12-31",
            "confirmation_start": "2020-01-01",
            "confirmation_end": "2021-06-30",
        },
    }
    label = format_run_label(config)
    assert label == "2R · Setup · D3 · 2018–19 → 2020–21"


def test_format_run_label_with_other_target_and_depth():
    config = {
        "target_r": 5.0,
        "dataset_id": "canonical_setups",
        "max_depth": 2,
        "split": {
            "discovery_start": "2018-01-01",
            "discovery_end": "2019-12-31",
            "confirmation_start": "2020-01-01",
            "confirmation_end": "2021-06-30",
        },
    }
    label = format_run_label(config)
    assert label == "5R · Setup · D2 · 2018–19 → 2020–21"


def test_format_run_label_missing_optional_fields():
    # If split or dataset is omitted, it degrades gracefully without guessing or crashing
    config = {
        "target_r": 3.0,
        "max_depth": 4,
    }
    label = format_run_label(config)
    assert label == "3R · D4"


def test_format_run_label_preserves_immutable_run_id(tmp_path):
    db_file = str(tmp_path / "test_labels.duckdb")
    con = duckdb.connect(db_file)
    init_combination_tables(con)
    run_id = "CR-stage7-label"
    con.execute(
        """
        INSERT INTO combination_runs (
            run_id, created_at, engine_version, feature_version, target_r,
            execution_model_version, resolution, discovery_start, discovery_end,
            confirmation_start, confirmation_end, max_depth, min_total, min_decided,
            min_retained_pct, top_k
        ) VALUES (?, now(), 'test-engine', 'test-features', 2.0, 'v1', '1m',
                  '2018-01-01', '2019-12-31', '2020-01-01', '2021-06-30',
                  3, 50, 30, 5.0, 20)
        """,
        [run_id],
    )

    stored_run = get_run(con, run_id)
    assert stored_run is not None
    assert stored_run["run_id"] == run_id
    assert stored_run["run_label"] == "2R · D3 · 2018–19 → 2020–21"

    runs = list_runs(con)
    assert len(runs) >= 1
    found = next(r for r in runs if r["run_id"] == run_id)
    assert found["run_label"] == "2R · D3 · 2018–19 → 2020–21"
    assert found["run_id"] == run_id
    con.close()
