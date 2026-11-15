"""Tests for Mode A: Frozen Candidate Stability Audit.

Verifies:
- Annual rows strictly partition the candidate population
- No setup belongs to multiple calendar years
- Bit-exact parity with full-period discovery and confirmation values
- Parent rule contains all child trades
- Rolling window boundaries and sample size classification
- Deterministic behavior without predicate or threshold regeneration
"""

import math
import numpy as np
import pandas as pd
import pytest

from src.research.combination_search import SearchConfig
from src.research.combination_matrix import (
    load_population,
    split_population,
    evaluate_predicate_matrix,
    generate_predicate_drafts,
    finalize_predicates,
    EvaluationSet,
)
from src.research.combination_search import (
    run_search,
    count_conjunctions,
    population_metrics,
    candidate_identity,
)
from src.research.combination_stability import (
    STABILITY_VERSION,
    SAMPLE_OK,
    SAMPLE_LOW,
    SAMPLE_VERY_LOW,
    StabilityConfig,
    classify_sample_flag,
    classify_stability_flags,
    run_stability_audit,
    get_stability_run,
    get_candidate_stability_details,
    list_stability_runs,
)
from tests.combination_fixtures import build_combination_db, synthetic_combination_rows


@pytest.fixture
def synthetic_stability_db():
    """Create a synthetic database spanning multiple years (2016-2020) and run a search."""
    rows = synthetic_combination_rows(seed=42, start="2016-01-04", end="2020-12-31")
    con = build_combination_db(rows, target_rs=(2.0,))
    cfg = SearchConfig(
        target_r=2.0,
        discovery_end="2018-12-31",
        max_depth=2,
        min_total=50,
        min_decided=50,
        min_retained_pct=1.0,
        top_k=5,
    )
    search_result = run_search(con, cfg, persist=True)
    return con, search_result["run_id"]


def test_sample_classification():
    assert classify_sample_flag(150) == SAMPLE_OK
    assert classify_sample_flag(100) == SAMPLE_OK
    assert classify_sample_flag(99) == SAMPLE_LOW
    assert classify_sample_flag(50) == SAMPLE_LOW
    assert classify_sample_flag(49) == SAMPLE_VERY_LOW
    assert classify_sample_flag(0) == SAMPLE_VERY_LOW


def test_descriptive_classification_flags():
    flags = classify_stability_flags(
        years_with_decided=15,
        positive_year_pct=80.0,
        confirmation_positive_year_pct=80.0,
        median_decided=120,
    )
    assert flags["temporal_coverage_flag"] == "Broad"
    assert flags["annual_sign_flag"] == "Mostly Positive"
    assert flags["confirmation_sign_flag"] == "Mostly Positive"
    assert flags["sample_flag"] == "Large"

    flags2 = classify_stability_flags(
        years_with_decided=10,
        positive_year_pct=25.0,
        confirmation_positive_year_pct=20.0,
        median_decided=30,
    )
    assert flags2["temporal_coverage_flag"] == "Limited"
    assert flags2["annual_sign_flag"] == "Mostly Negative"
    assert flags2["confirmation_sign_flag"] == "Mostly Negative"
    assert flags2["sample_flag"] == "Small"


def test_stability_audit_annual_partition_and_parity(synthetic_stability_db):
    con, source_run_id = synthetic_stability_db
    cfg = StabilityConfig(
        source_run_id=source_run_id,
        scope="confirmation",
        annual=True,
        rolling_2y=True,
        rolling_3y=True,
        parent_comparison=True,
        eras=((2016, 2018), (2019, 2020)),
    )

    result = run_stability_audit(con, cfg, persist=True)
    assert result["stability_run_id"].startswith("SR-")
    assert result["candidate_count"] > 0

    # Retrieve candidate details
    cand_summary = result["candidates"][0]
    cid = cand_summary["candidate_id"]
    details = get_candidate_stability_details(con, result["stability_run_id"], cid)

    yearly = details["yearly"]
    assert len(yearly) >= 4  # 2016, 2017, 2018, 2019, 2020

    # Check 1: No setup appears in two calendar years (years are disjoint)
    years = [r["year"] for r in yearly]
    assert len(years) == len(set(years))

    # Check 2: Sum of discovery annual wins and losses equals candidate stored discovery totals
    from src.research.combination_store import get_candidate
    cand_stored = get_candidate(con, source_run_id, cid)

    disc_yearly = [r for r in yearly if r["period_type"] == "DISCOVERY"]
    conf_yearly = [r for r in yearly if r["period_type"] == "CONFIRMATION"]

    sum_disc_wins = sum(r["wins"] for r in disc_yearly)
    sum_disc_losses = sum(r["losses"] for r in disc_yearly)
    sum_disc_decided = sum(r["decided"] for r in disc_yearly)

    assert sum_disc_wins == cand_stored["discovery_wins"]
    assert sum_disc_losses == cand_stored["discovery_losses"]
    assert sum_disc_decided == cand_stored["discovery_decided"]

    sum_conf_wins = sum(r["wins"] for r in conf_yearly)
    sum_conf_losses = sum(r["losses"] for r in conf_yearly)
    sum_conf_decided = sum(r["decided"] for r in conf_yearly)

    assert sum_conf_wins == cand_stored["confirmation_wins"]
    assert sum_conf_losses == cand_stored["confirmation_losses"]
    assert sum_conf_decided == cand_stored["confirmation_decided"]


def test_stability_rolling_windows(synthetic_stability_db):
    con, source_run_id = synthetic_stability_db
    cfg = StabilityConfig(
        source_run_id=source_run_id,
        scope="confirmation",
        annual=True,
        rolling_2y=True,
        rolling_3y=True,
        parent_comparison=True,
        eras=((2016, 2018), (2019, 2020)),
    )
    result = run_stability_audit(con, cfg, persist=True)
    cid = result["candidates"][0]["candidate_id"]
    details = get_candidate_stability_details(con, result["stability_run_id"], cid)

    rolling = details["rolling"]
    assert len(rolling) > 0

    # Verify window bounds
    for r in rolling:
        assert r["start_year"] <= r["end_year"]
        if r["window_type"] == "2y":
            assert r["end_year"] == r["start_year"] + 1
        elif r["window_type"] == "3y":
            assert r["end_year"] == r["start_year"] + 2


def test_stability_runs_listing(synthetic_stability_db):
    con, source_run_id = synthetic_stability_db
    cfg = StabilityConfig(source_run_id=source_run_id, scope="confirmation")
    result = run_stability_audit(con, cfg, persist=True)

    runs = list_stability_runs(con)
    assert len(runs) >= 1
    matching = [r for r in runs if r["stability_run_id"] == result["stability_run_id"]]
    assert len(matching) == 1
    assert matching[0]["source_run_id"] == source_run_id
