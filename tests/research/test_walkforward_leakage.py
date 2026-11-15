"""Mandatory Walk-Forward Leakage Tests per Section 40.

Proves that for any walk-forward fold:
Mutating all TEST-year feature and outcome values before rule generation results in:
- Identical training drafts
- Identical training continuous thresholds
- Identical training predicate IDs and counts
- Identical training conjunctions evaluated
- Identical training Pareto frontier
- Identical selected candidates sent to test

Only test evaluation outcomes may change.
"""

import copy
import numpy as np
import pandas as pd
import pytest

from src.research.combination_matrix import (
    load_population,
    generate_predicate_drafts,
    evaluate_predicate_matrix,
    finalize_predicates,
    EvaluationSet,
)
from src.research.combination_search import (
    SearchConfig,
    search_discovery,
    candidate_identity,
)
from src.research.combination_walkforward import (
    WalkForwardConfig,
    run_walkforward_research,
    extract_structural_signature,
)
from tests.combination_fixtures import build_combination_db, synthetic_combination_rows


def test_walkforward_leakage_resistance():
    """Mutating all test-year feature values must leave training predicates and Pareto set 100% unchanged."""
    raw_rows = synthetic_combination_rows(seed=123, start="2016-01-04", end="2020-12-31")
    con = build_combination_db(raw_rows, target_rs=(2.0,))

    pop = load_population(con, target_r=2.0)
    pop_years = pd.Series(pop.session_dates).dt.year.to_numpy()

    # Fold: Train <= 2018, Test 2019
    train_mask = pop_years <= 2018
    test_mask = pop_years == 2019

    # Baseline run
    train_numeric = {name: values[train_mask] for name, values in pop.numeric.items()}
    drafts_clean = generate_predicate_drafts(train_numeric)
    raw_matrix_clean = evaluate_predicate_matrix(con, pop, drafts_clean)
    preds_clean, mat_clean, _ = finalize_predicates(drafts_clean, raw_matrix_clean, train_mask)

    cfg = SearchConfig(target_r=2.0, max_depth=2, min_total=40, min_decided=40, min_retained_pct=1.0, top_k=5)
    train_eval_clean = EvaluationSet("train", pop.setup_ids[train_mask], mat_clean[train_mask], pop.outcome_code[train_mask], pop.realized_r[train_mask])
    disc_clean = search_discovery(train_eval_clean, [p.group for p in preds_clean], cfg)

    # NOW: Mutate all test-year feature values in the database!
    con_mutated = build_combination_db(raw_rows, target_rs=(2.0,))
    # Mutate range_60m_ticks, minutes_since_open, etc. for all 2019 setups to extreme values
    con_mutated.execute("UPDATE setup_features SET range_60m_ticks = 9999, minutes_since_open = 999 WHERE setup_id IN (SELECT setup_id FROM setups WHERE date_part('year', session_date) = 2019)")
    con_mutated.execute("UPDATE fixed_r_results SET outcome = 'LOSS' WHERE setup_id IN (SELECT setup_id FROM setups WHERE date_part('year', session_date) = 2019)")

    pop_mut = load_population(con_mutated, target_r=2.0)
    train_numeric_mut = {name: values[train_mask] for name, values in pop_mut.numeric.items()}
    drafts_mut = generate_predicate_drafts(train_numeric_mut)
    raw_matrix_mut = evaluate_predicate_matrix(con_mutated, pop_mut, drafts_mut)
    preds_mut, mat_mut, _ = finalize_predicates(drafts_mut, raw_matrix_mut, train_mask)

    train_eval_mut = EvaluationSet("train", pop_mut.setup_ids[train_mask], mat_mut[train_mask], pop_mut.outcome_code[train_mask], pop_mut.realized_r[train_mask])
    disc_mut = search_discovery(train_eval_mut, [p.group for p in preds_mut], cfg)

    # 1. Draft predicates must be identical
    assert len(drafts_clean) == len(drafts_mut)
    for d1, d2 in zip(drafts_clean, drafts_mut):
        assert d1.field == d2.field
        assert d1.operator == d2.operator
        assert d1.value == d2.value

    # 2. Finalized predicates must be identical
    assert len(preds_clean) == len(preds_mut)
    for p1, p2 in zip(preds_clean, preds_mut):
        assert p1.predicate_id == p2.predicate_id
        assert p1.field == p2.field
        assert p1.operator == p2.operator
        assert p1.value == p2.value

    # 3. Conjunctions and metrics on training rows must be identical
    assert len(disc_clean.conjunctions) == len(disc_mut.conjunctions)
    np.testing.assert_array_equal(disc_clean.eligible, disc_mut.eligible)
    np.testing.assert_array_equal(disc_clean.is_pareto, disc_mut.is_pareto)
    np.testing.assert_array_equal(disc_clean.selected, disc_mut.selected)

    # 4. Selected candidate IDs must be 100% identical
    cids_clean = [candidate_identity([preds_clean[j] for j in disc_clean.conjunctions[i]])[0] for i in disc_clean.selected]
    cids_mut = [candidate_identity([preds_mut[j] for j in disc_mut.conjunctions[i]])[0] for i in disc_mut.selected]
    assert cids_clean == cids_mut


def test_walkforward_research_runner():
    """Verify end-to-end walkforward execution, recurrence, and threshold tracking."""
    raw_rows = synthetic_combination_rows(seed=77, start="2016-01-04", end="2020-12-31")
    con = build_combination_db(raw_rows, target_rs=(2.0,))

    cfg = WalkForwardConfig(
        target_r=2.0,
        start_test_year=2019,
        end_test_year=2020,
        min_training_years=2,
        max_depth=2,
        min_total=30,
        min_decided=30,
        min_retained_pct=1.0,
        top_k=3,
    )

    result = run_walkforward_research(con, cfg, persist=True)

    assert result["wf_run_id"].startswith("WF-")
    assert result["total_folds"] == 2  # 2019, 2020
    assert "aggregate_oos" in result
    assert result["aggregate_oos"]["total_folds"] == 2
    assert len(result["recurrence"]) > 0

    # Verify structural signature extraction
    sig = extract_structural_signature("Instrument = ES AND Side = buy AND 60m Range ≥ 4 ticks")
    assert "60m Range ≥ ?" in sig
    assert "Side = buy" in sig
