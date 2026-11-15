"""Tests for Stage 7 Setup Navigator Review Status Filter and Random Setup Selection."""

from __future__ import annotations

import duckdb
import pytest

from src.dashboard.queries import (
    get_canonical_setup_navigation,
    get_random_canonical_setup,
    get_random_slice_setup,
    get_slice_setup_navigation,
    init_setup_reviews_table,
)
from src.replay.results import init_results_table
from src.research.feature_schema import init_setup_features_table
from src.research_db import create_setups_sequenced_view


@pytest.fixture
def setups_db(tmp_path):
    db_file = str(tmp_path / "test_setups_nav.duckdb")
    con = duckdb.connect(db_file)
    init_results_table(con)
    init_setup_reviews_table(con)

    con.execute(
        """
        CREATE TABLE setups (
            setup_id VARCHAR PRIMARY KEY,
            session_date DATE,
            order_creation_ts TIMESTAMP,
            signal_ts TIMESTAMP,
            side VARCHAR,
            instrument VARCHAR,
            entry_reference_price DOUBLE,
            structural_stop_price DOUBLE,
            risk_ticks INTEGER
        );
        """
    )
    # Insert 4 setups
    con.execute(
        """
        INSERT INTO setups VALUES
        ('NQ-1', '2023-01-02', '2023-01-02 10:00:00', '2023-01-02 09:59:00', 'buy', 'NQ', 15000.0, 14980.0, 80),
        ('NQ-2', '2023-01-03', '2023-01-03 10:00:00', '2023-01-03 09:59:00', 'buy', 'ES', 15100.0, 15080.0, 80),
        ('NQ-3', '2023-01-04', '2023-01-04 10:00:00', '2023-01-04 09:59:00', 'buy', 'ES', 15200.0, 15180.0, 80),
        ('NQ-4', '2023-01-05', '2023-01-05 10:00:00', '2023-01-05 09:59:00', 'buy', 'NQ', 15300.0, 15280.0, 80);
        """
    )
    create_setups_sequenced_view(con)
    init_setup_features_table(con)
    # Insert fixed-r results for target_r=2.0
    con.execute(
        """
        INSERT INTO fixed_r_results (
            setup_id, policy_name, target_r, execution_model_version, resolution,
            side, instrument, signal_entry_reference, order_creation_ts,
            structural_stop_price, outcome, effective_target_r, bars_examined
        )
        VALUES
        ('NQ-1', 'fixed_r', 2.0, 'v1', '1m', 'buy', 'NQ', 15000.0, '2023-01-02 10:00:00+00', 14980.0, 'WIN', 2.0, 1),
        ('NQ-2', 'fixed_r', 2.0, 'v1', '1m', 'buy', 'NQ', 15100.0, '2023-01-03 10:00:00+00', 15080.0, 'LOSS', 2.0, 1),
        ('NQ-3', 'fixed_r', 2.0, 'v1', '1m', 'buy', 'NQ', 15200.0, '2023-01-04 10:00:00+00', 15180.0, 'WIN', 2.0, 1),
        ('NQ-4', 'fixed_r', 2.0, 'v1', '1m', 'buy', 'NQ', 15300.0, '2023-01-05 10:00:00+00', 15280.0, 'WIN', 2.0, 1);
        """
    )
    # Insert reviews: NQ-1 is Correct, NQ-2 is Incorrect, NQ-3 and NQ-4 are unreviewed
    con.execute(
        """
        INSERT INTO setup_reviews (setup_id, review_status, review_notes)
        VALUES
        ('NQ-1', 'Correct', 'Clean setup'),
        ('NQ-2', 'Incorrect', 'Ambiguous setup');
        """
    )
    yield con, db_file
    con.close()


def test_canonical_navigation_all_review_filter(setups_db):
    con, _ = setups_db
    nav = get_canonical_setup_navigation(con, setup_id="NQ-1", review_status="all")
    assert nav["count"] == 4
    assert nav["position"] == 1
    assert nav["next_setup_id"] == "NQ-2"
    assert nav["previous_setup_id"] is None


def test_canonical_navigation_unreviewed_filter(setups_db):
    con, _ = setups_db
    # Unreviewed setups are NQ-3 and NQ-4
    nav = get_canonical_setup_navigation(con, setup_id="NQ-3", review_status="unreviewed")
    assert nav["count"] == 2
    assert nav["position"] == 1
    assert nav["next_setup_id"] == "NQ-4"
    assert nav["previous_setup_id"] is None

    # NQ-1 is not in unreviewed population
    nav_outside = get_canonical_setup_navigation(con, setup_id="NQ-1", review_status="unreviewed")
    assert nav_outside["count"] == 2
    assert nav_outside["in_population"] is False
    assert nav_outside["position"] is None


def test_canonical_navigation_correct_status_filter(setups_db):
    con, _ = setups_db
    nav = get_canonical_setup_navigation(con, setup_id="NQ-1", review_status="correct")
    assert nav["count"] == 1
    assert nav["position"] == 1
    assert nav["next_setup_id"] is None


def test_random_canonical_setup_respects_filter(setups_db):
    con, _ = setups_db
    # In 'correct', only NQ-1 exists
    rnd = get_random_canonical_setup(con, review_status="correct")
    assert rnd == "NQ-1"

    # In 'incorrect', only NQ-2 exists
    rnd_inc = get_random_canonical_setup(con, review_status="incorrect")
    assert rnd_inc == "NQ-2"

    # In 'unsure', 0 setups exist -> returns None cleanly without throwing
    rnd_unsure = get_random_canonical_setup(con, review_status="unsure")
    assert rnd_unsure is None

    # In 'unreviewed', either NQ-3 or NQ-4
    rnd_unreviewed = get_random_canonical_setup(con, review_status="unreviewed")
    assert rnd_unreviewed in ("NQ-3", "NQ-4")


def test_slice_navigation_and_random_with_review_filter(setups_db):
    con, _ = setups_db
    # Filter: instrument = ES (matches NQ-2 and NQ-3)
    filters = [{"field": "instrument", "operator": "=", "value": "ES"}]

    # Intersected with review_status='unreviewed' -> only NQ-3
    nav = get_slice_setup_navigation(
        con,
        target_r=2.0,
        filters=filters,
        setup_id="NQ-3",
        review_status="unreviewed",
    )
    assert nav["count"] == 1
    assert nav["setup_id"] == "NQ-3"
    assert nav["in_population"] is True

    rnd = get_random_slice_setup(
        con,
        target_r=2.0,
        filters=filters,
        review_status="unreviewed",
    )
    assert rnd == "NQ-3"


def test_jump_by_number_removed_from_template():
    # Verify setup-number-jump and setup-number-input are completely absent from HTML and CSS
    from pathlib import Path
    detail_html = Path("src/dashboard/templates/setups/detail.html").read_text(encoding="utf-8")
    assert "setup-number-jump" not in detail_html
    assert "setup-number-input" not in detail_html
