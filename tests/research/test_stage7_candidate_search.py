"""Tests for Stage 7 Candidate Search within a Research Run."""

from __future__ import annotations

import duckdb
import json
import pandas as pd
import pytest

from src.research.combination_store import RESULT_COLUMNS, get_candidates, init_combination_tables


class _StoreAdapter:
    """Small test adapter over the production functional store API."""

    def __init__(self, db_path):
        self.con = duckdb.connect(db_path)
        init_combination_tables(self.con)

    def connect(self):
        return self.con

    def create_run(self, config, total_candidates):
        return "CR-stage7-search"

    def save_candidates(self, run_id, candidates):
        rows = []
        for candidate in candidates:
            row = {name: None for name, _ in RESULT_COLUMNS}
            row.update({
                "run_id": run_id,
                "candidate_id": candidate["candidate_id"],
                "filter_id": candidate["filter_id"],
                "depth": candidate["depth"],
                "predicate_ids": ",".join(candidate["predicates"]),
                "predicate_spec_json": json.dumps([]),
                "filter_description": candidate["filter_description"],
                "eligible": candidate["selection"]["eligible"],
                "is_pareto": candidate["selection"]["is_pareto"],
                "confirmation_evaluated": candidate["selection"]["confirmation_evaluated"],
            })
            for period in ("discovery", "confirmation"):
                stats = candidate.get(period)
                if not stats:
                    continue
                for key, value in stats.items():
                    if f"{period}_{key}" in row:
                        row[f"{period}_{key}"] = value
                row[f"{period}_decided"] = stats.get("wins", 0) + stats.get("losses", 0)
            rows.append(row)
        frame = pd.DataFrame(rows, columns=[name for name, _ in RESULT_COLUMNS])
        self.con.register("_stage7_candidates", frame)
        try:
            self.con.execute("INSERT INTO combination_results BY NAME SELECT * FROM _stage7_candidates")
        finally:
            self.con.unregister("_stage7_candidates")

    def get_candidates(self, run_id, **kwargs):
        result = get_candidates(self.con, run_id, view="all", **kwargs)
        return {
            "total": result["matching"],
            "candidates": result["rows"],
            "limit": result["limit"],
            "offset": result["offset"],
        }


@pytest.fixture
def run_with_candidates(tmp_path):
    db_file = str(tmp_path / "test_search.duckdb")
    store = _StoreAdapter(db_file)
    con = store.connect()

    run_config = {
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
    run_id = store.create_run(run_config, total_candidates=5)

    candidates = [
        {
            "candidate_id": "Calpha0000001",
            "filter_id": "f_6dd1",
            "predicates": ["p_mon", "p_es", "p_buy"],
            "filter_description": "Monday AND ES market AND Buy side",
            "depth": 3,
            "discovery": {"total": 100, "wins": 60, "losses": 40, "win_rate": 0.60, "expectancy_r": 0.8},
            "confirmation": {"total": 50, "wins": 30, "losses": 20, "win_rate": 0.60, "expectancy_r": 0.8},
            "all_history": {"total": 150, "wins": 90, "losses": 60, "win_rate": 0.60, "expectancy_r": 0.8},
            "selection": {"is_pareto": True, "confirmation_evaluated": True, "eligible": True},
        },
        {
            "candidate_id": "Cbravo0000002",
            "filter_id": "f_a588",
            "predicates": ["p_tue", "p_nq"],
            "filter_description": "Tuesday AND NQ market",
            "depth": 2,
            "discovery": {"total": 120, "wins": 70, "losses": 50, "win_rate": 0.58, "expectancy_r": 0.7},
            "confirmation": {"total": 60, "wins": 32, "losses": 28, "win_rate": 0.53, "expectancy_r": 0.6},
            "all_history": {"total": 180, "wins": 102, "losses": 78, "win_rate": 0.56, "expectancy_r": 0.68},
            "selection": {"is_pareto": True, "confirmation_evaluated": True, "eligible": True},
        },
        {
            "candidate_id": "C777123456789",
            "filter_id": "f_7771",
            "predicates": ["p_mon", "p_wide_range"],
            "filter_description": "Monday AND Wide range",
            "depth": 2,
            "discovery": {"total": 80, "wins": 45, "losses": 35, "win_rate": 0.56, "expectancy_r": 0.5},
            "confirmation": None,
            "all_history": None,
            "selection": {"is_pareto": False, "confirmation_evaluated": False, "eligible": False},
        },
        {
            "candidate_id": "C888abcdef123",
            "filter_id": "f_888a",
            "predicates": ["p_wed", "p_es"],
            "filter_description": "Wednesday AND ES market",
            "depth": 2,
            "discovery": {"total": 90, "wins": 50, "losses": 40, "win_rate": 0.55, "expectancy_r": 0.5},
            "confirmation": None,
            "all_history": None,
            "selection": {"is_pareto": False, "confirmation_evaluated": False, "eligible": True},
        },
    ]

    store.save_candidates(run_id, candidates)
    return store, run_id


def test_exact_candidate_id_match(run_with_candidates):
    store, run_id = run_with_candidates
    res = store.get_candidates(run_id, search_query="Calpha0000001")
    assert res["total"] == 1
    assert res["candidates"][0]["candidate_id"] == "Calpha0000001"


def test_partial_candidate_id_match(run_with_candidates):
    store, run_id = run_with_candidates
    res = store.get_candidates(run_id, search_query="Calpha")
    assert res["total"] == 1
    assert res["candidates"][0]["candidate_id"] == "Calpha0000001"


def test_filter_id_match(run_with_candidates):
    store, run_id = run_with_candidates
    res = store.get_candidates(run_id, search_query="f_a588")
    assert res["total"] == 1
    assert res["candidates"][0]["candidate_id"] == "Cbravo0000002"


def test_single_rule_token_match(run_with_candidates):
    store, run_id = run_with_candidates
    res = store.get_candidates(run_id, search_query="Monday")
    assert res["total"] == 2
    ids = {c["candidate_id"] for c in res["candidates"]}
    assert ids == {"Calpha0000001", "C777123456789"}


def test_multiple_token_and_semantics(run_with_candidates):
    store, run_id = run_with_candidates
    # Both 'Monday' AND 'ES market' must match
    res = store.get_candidates(run_id, search_query="Monday ES market")
    assert res["total"] == 1
    assert res["candidates"][0]["candidate_id"] == "Calpha0000001"


def test_rule_text_search_on_predicate_labels(run_with_candidates):
    store, run_id = run_with_candidates
    res = store.get_candidates(run_id, search_query="Buy side")
    assert res["total"] == 1
    assert res["candidates"][0]["candidate_id"] == "Calpha0000001"

    res_1h = store.get_candidates(run_id, search_query="Wide range")
    assert res_1h["total"] == 1
    assert res_1h["candidates"][0]["candidate_id"] == "C777123456789"


def test_case_insensitive_matching(run_with_candidates):
    store, run_id = run_with_candidates
    res1 = store.get_candidates(run_id, search_query="mOnDaY")
    res2 = store.get_candidates(run_id, search_query="monday")
    assert res1["total"] == res2["total"] == 2


def test_no_candidate_matches(run_with_candidates):
    store, run_id = run_with_candidates
    res = store.get_candidates(run_id, search_query="NonexistentToken12345")
    assert res["total"] == 0
    assert len(res["candidates"]) == 0


def test_bounded_pagination_with_search(run_with_candidates):
    store, run_id = run_with_candidates
    # Search 'day' matches 4 candidates
    res = store.get_candidates(run_id, search_query="day", limit=2, offset=0)
    assert res["total"] == 4
    assert len(res["candidates"]) == 2
    assert res["limit"] == 2
    assert res["offset"] == 0

    page2 = store.get_candidates(run_id, search_query="day", limit=2, offset=2)
    assert page2["total"] == 4
    assert len(page2["candidates"]) == 2
    assert page2["offset"] == 2


def test_exact_candidate_id_priority(run_with_candidates):
    store, run_id = run_with_candidates
    # Even if other candidates contain partial letters, exact match appears first
    res = store.get_candidates(run_id, search_query="Cbravo0000002")
    assert res["total"] == 1
    assert res["candidates"][0]["candidate_id"] == "Cbravo0000002"
