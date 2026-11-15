"""Combination enumeration, vectorized statistics, eligibility, ranking and the Pareto frontier."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from src.research.combination_matrix import (
    AMBIGUOUS,
    INVALID_AT_ENTRY,
    LOSS,
    NO_DATA,
    NO_EXIT,
    WIN,
    EvaluationSet,
    Predicate,
)
from src.research.combination_search import (
    SearchConfig,
    assess_eligibility,
    candidate_identity,
    conjunctions_of_depth,
    count_conjunctions,
    dominates,
    pareto_front,
    plan_search,
    population_metrics,
    rank_descending,
    run_search,
    search_discovery,
    search_space_report,
    select_for_confirmation,
)
from src.research.combination_matrix import CombinationSearchError
from src.replay.slicing import build_filter_id, validate_filters
from src.replay.statistics import wilson_interval, wilson_interval_arrays

GROUPS = ["seq", "seq", "seq", "inst", "inst", "side", "side", "depth", "depth", "depth", "depth", "level"]


# ---------------------------------------------------------------------------
# Enumeration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [1, 2, 3])
def test_conjunctions_are_unique_canonical_and_one_per_group(depth):
    combos = conjunctions_of_depth(GROUPS, depth)
    assert len(combos) == len(set(combos))
    assert all(list(c) == sorted(c) and len(set(c)) == depth for c in combos)  # canonical: increasing ids
    assert all(len({GROUPS[i] for i in c}) == depth for c in combos)  # one predicate per group
    # No permutation of an evaluated conjunction appears as a separate candidate.
    assert len({frozenset(c) for c in combos}) == len(combos)
    brute = {
        tuple(sorted(p)) for p in itertools.permutations(range(len(GROUPS)), depth)
        if len({GROUPS[i] for i in p}) == depth
    }
    assert set(combos) == brute


def test_search_space_report_matches_enumeration_without_enumerating():
    report = search_space_report(GROUPS, 3)
    for row in report:
        assert row["theoretical"] == math.comb(len(GROUPS), row["depth"])
        assert row["after_pruning"] == len(conjunctions_of_depth(GROUPS, row["depth"]))
        assert row["pruned_same_dimension"] == row["theoretical"] - row["after_pruning"]


def test_contradictions_never_generated():
    # instrument = NQ AND instrument = ES / side = buy AND side = sell share a group.
    combos = conjunctions_of_depth(GROUPS, 2)
    assert (3, 4) not in combos and (5, 6) not in combos
    assert (0, 1) not in combos  # sequence <= 1 AND sequence <= 3 (redundant) is not generated either


# ---------------------------------------------------------------------------
# Statistics on known synthetic data
# ---------------------------------------------------------------------------


def _set(x_rows, outcomes, realized=None) -> EvaluationSet:
    outcomes = np.asarray(outcomes, dtype=np.int64)
    if realized is None:
        realized = np.where(outcomes == WIN, 2.0, np.where(outcomes == LOSS, -1.0, 0.0))
    return EvaluationSet(
        period="discovery",
        setup_ids=np.array([f"S{i}" for i in range(len(outcomes))], dtype=object),
        X=np.asfortranarray(np.asarray(x_rows, dtype=bool)),
        outcome_code=outcomes,
        realized_r=np.asarray(realized, dtype=np.float64),
    )


#                 A      B      C
KNOWN_X = [
    [True, True, False],   # WIN
    [True, True, True],    # WIN
    [True, False, True],   # LOSS
    [True, True, True],    # LOSS
    [True, True, False],   # LOSS
    [False, True, True],   # WIN
    [True, True, True],    # AMBIGUOUS
    [True, False, False],  # NO_EXIT
    [False, True, False],  # INVALID_AT_ENTRY
    [True, True, True],    # NO_DATA
]
KNOWN_OUTCOMES = [WIN, WIN, LOSS, LOSS, LOSS, WIN, AMBIGUOUS, NO_EXIT, INVALID_AT_ENTRY, NO_DATA]


def test_counts_and_metrics_match_hand_calculation():
    data = _set(KNOWN_X, KNOWN_OUTCOMES)
    counts = count_conjunctions(data, [(), (0,), (0, 1), (0, 1, 2)])
    m = population_metrics(counts, baseline_total=len(data))
    # Baseline: 3 wins, 3 losses of 10.
    assert (m["total"][0], m["wins"][0], m["losses"][0], m["decided"][0]) == (10, 3, 3, 6)
    # A: rows 0,1,2,3,4,6,7,9 -> 2 wins, 3 losses, ambiguous 1, no-exit 1, no-data 1.
    assert [m[k][1] for k in ("total", "wins", "losses", "ambiguous", "no_exit", "invalid_at_entry", "no_data")] == \
        [8, 2, 3, 1, 1, 0, 1]
    assert m["win_rate"][1] == pytest.approx(2 / 5)
    assert m["net_r"][1] == pytest.approx(2 * 2.0 - 3)
    assert m["expectancy_r"][1] == pytest.approx(1 / 5)
    assert m["decided_pct"][1] == pytest.approx(5 / 8 * 100)
    assert m["retained_pct"][1] == pytest.approx(80.0)
    # A AND B: rows 0,1,3,4,6,9 -> 2 wins, 2 losses.
    assert (m["total"][2], m["wins"][2], m["losses"][2]) == (6, 2, 2)
    assert m["expectancy_r"][2] == pytest.approx((4 - 2) / 4)
    # A AND B AND C: rows 1,3,6,9 -> 1 win, 1 loss, 1 ambiguous, 1 no-data.
    assert (m["total"][3], m["wins"][3], m["losses"][3], m["ambiguous"][3], m["no_data"][3]) == (4, 1, 1, 1, 1)
    low, high = wilson_interval(1, 1)
    assert m["wilson_low"][3] * 100 == low and m["wilson_high"][3] * 100 == high


def test_net_r_uses_effective_target_r_of_each_win():
    outcomes = [WIN, WIN, LOSS, AMBIGUOUS]
    data = _set([[True]] * 4, outcomes, realized=[1.5, 1.75, -1.0, 0.0])
    m = population_metrics(count_conjunctions(data, [(0,)]), 4)
    assert m["net_r"][0] == pytest.approx(1.5 + 1.75 - 1.0)
    assert m["expectancy_r"][0] == pytest.approx((1.5 + 1.75 - 1.0) / 3)


def test_metrics_undefined_without_decided_trades():
    data = _set([[True], [True]], [AMBIGUOUS, NO_EXIT])
    m = population_metrics(count_conjunctions(data, [(0,)]), 2)
    assert m["decided"][0] == 0
    for key in ("win_rate", "wilson_low", "wilson_high", "net_r", "expectancy_r"):
        assert math.isnan(m[key][0])


def test_empty_population_is_all_zero_and_nan():
    data = _set([[False], [False]], [WIN, LOSS])
    m = population_metrics(count_conjunctions(data, [(0,)]), 2)
    assert m["total"][0] == 0 and m["retained_pct"][0] == 0.0 and math.isnan(m["decided_pct"][0])


def test_vectorized_wilson_equals_scalar_wilson_exactly():
    wins = np.array([0, 1, 5, 17, 50, 333, 999, 0, 7])
    losses = np.array([1, 0, 5, 83, 50, 667, 1, 0, 0])
    low, high = wilson_interval_arrays(wins, losses)
    for w, l, lo, hi in zip(wins, losses, low, high):
        s_lo, s_hi = wilson_interval(int(w), int(l))
        if s_lo is None:
            assert math.isnan(lo) and math.isnan(hi)
        else:
            assert lo * 100 == s_lo and hi * 100 == s_hi


def test_alignment_assertions_reject_misaligned_sets():
    with pytest.raises(AssertionError):
        EvaluationSet("discovery", np.array(["a", "b"], dtype=object), np.zeros((3, 2), dtype=bool, order="F"),
                      np.zeros(2, dtype=np.int64), np.zeros(2))
    with pytest.raises(AssertionError):
        EvaluationSet("discovery", np.array(["a", "b"], dtype=object), np.zeros((2, 2), dtype=bool, order="F"),
                      np.zeros(3, dtype=np.int64), np.zeros(2))
    with pytest.raises(AssertionError):
        EvaluationSet("discovery", np.array(["a", "a"], dtype=object), np.zeros((2, 2), dtype=bool, order="F"),
                      np.zeros(2, dtype=np.int64), np.zeros(2))


# ---------------------------------------------------------------------------
# Eligibility + redundancy
# ---------------------------------------------------------------------------


def test_minimum_constraints_and_redundancy():
    # Nested columns: 2 ⊂ 1 ⊂ 0, so every pair has the population of its smaller member.
    x = np.zeros((100, 3), dtype=bool)
    x[:80, 0] = True
    x[:50, 1] = True
    x[10:30, 2] = True
    outcomes = np.where(np.arange(100) % 3 == 0, WIN, LOSS)
    data = _set(x, outcomes)
    conj = [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]
    m = population_metrics(count_conjunctions(data, conj), len(data))
    assert list(m["total"]) == [80, 50, 20, 50, 20, 20]

    # Sample minimums are reported before redundancy.
    eligible, reason, redundant_with = assess_eligibility(conj, m, SearchConfig(min_total=21, min_decided=1,
                                                                                min_retained_pct=0.0))
    assert list(reason) == [None, None, "min_total", "redundant", "min_total", "min_total"]
    assert conj[redundant_with[3]] == (1,)
    assert list(eligible) == [True, True, False, False, False, False]

    eligible, reason, redundant_with = assess_eligibility(conj, m, SearchConfig(min_total=0, min_decided=1,
                                                                                min_retained_pct=0.0))
    assert list(reason) == [None, None, None, "redundant", "redundant", "redundant"]
    assert [conj[k] for k in redundant_with[3:]] == [(1,), (2,), (2,)]


def test_redundancy_is_exact_subset_equality():
    x = np.zeros((40, 2), dtype=bool)
    x[:30, 0] = True
    x[:20, 1] = True  # column 1 is a subset of column 0
    data = _set(x, [WIN, LOSS] * 20)
    conj = [(0,), (1,), (0, 1)]
    m = population_metrics(count_conjunctions(data, conj), len(data))
    eligible, reason, redundant_with = assess_eligibility(conj, m, SearchConfig(min_total=0, min_decided=1,
                                                                              min_retained_pct=0.0))
    assert list(reason) == [None, None, "redundant"] and conj[redundant_with[2]] == (1,)
    assert list(eligible) == [True, True, False]


def test_min_decided_and_retained_reasons():
    x = np.ones((100, 1), dtype=bool)
    outcomes = [AMBIGUOUS] * 95 + [WIN] * 5
    data = _set(x, outcomes)
    m = population_metrics(count_conjunctions(data, [(0,)]), 1000)  # retained 10%
    _, reason, _ = assess_eligibility([(0,)], m, SearchConfig(min_total=10, min_decided=10))
    assert reason[0] == "min_decided"
    _, reason, _ = assess_eligibility([(0,)], m, SearchConfig(min_total=10, min_decided=1, min_retained_pct=20))
    assert reason[0] == "min_retained_pct"


# ---------------------------------------------------------------------------
# Ranking, Pareto, selection
# ---------------------------------------------------------------------------


def test_rank_descending_breaks_ties_by_canonical_order_and_skips_ineligible():
    values = np.array([0.5, 0.9, 0.5, 0.1, 0.9])
    eligible = np.array([True, True, True, True, False])
    assert list(rank_descending(values, eligible)) == [2, 1, 3, 4, 0]


def test_dominance_definition():
    assert dominates(np.array([2, 2, 2]), np.array([1, 2, 2]))
    assert not dominates(np.array([2, 2, 2]), np.array([2, 2, 2]))  # equal: no domination
    assert not dominates(np.array([3, 1, 2]), np.array([1, 3, 2]))  # trade-off


def test_pareto_known_frontier():
    # (expectancy, wilson_low, decided)
    objectives = np.array([
        [0.06, 0.34, 8000],   # A: broad
        [0.11, 0.35, 3000],   # B
        [0.18, 0.36, 900],    # C: narrow but strong
        [0.05, 0.33, 7000],   # dominated by A
        [0.11, 0.35, 3000],   # identical to B: kept (no strict improvement)
        [0.10, 0.36, 2500],   # trade-off vs B (higher wilson_low)
        [0.18, 0.36, 800],    # dominated by C
    ])
    assert list(pareto_front(objectives)) == [True, True, True, False, True, True, False]


@pytest.mark.parametrize("seed", range(10))
def test_pareto_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    objectives = np.round(rng.random((200, 3)), 1)  # coarse grid -> many ties
    brute = np.array([
        not any(dominates(objectives[j], objectives[i]) for j in range(len(objectives)) if j != i)
        for i in range(len(objectives))
    ])
    assert np.array_equal(pareto_front(objectives), brute)


def test_selection_unions_pareto_and_top_k():
    metrics = {
        "expectancy_r": np.array([0.3, 0.2, 0.1, -0.1, 0.25]),
        "wilson_low": np.array([0.1, 0.4, 0.3, 0.2, 0.0]),
        "win_rate": np.array([0.5, 0.45, 0.6, 0.3, 0.2]),
        "decided": np.array([100, 200, 300, 900, 50]),
    }
    eligible = np.array([True, True, True, True, False])
    ranks = {k: rank_descending(v.astype(float), eligible) for k, v in metrics.items()}
    is_pareto = np.array([True, False, False, False, False])
    reasons = select_for_confirmation(metrics, eligible, is_pareto, ranks, top_k=1)
    assert reasons[0] == "pareto,top_expectancy"
    assert reasons[1] == "top_wilson_low"
    assert reasons[2] == "top_win_rate,top_decided_positive"  # 900 has negative expectancy
    assert reasons[3] == "" and reasons[4] == ""


# ---------------------------------------------------------------------------
# Identifiers + full discovery search
# ---------------------------------------------------------------------------


def _pred(i, field, op, value):
    return Predicate(f"P{i:04d}", i, field, op, value, field, f"{field} {op} {value}", "category", (), (), 1)


def test_candidate_ids_are_deterministic_and_order_independent():
    a = _pred(1, "setup_sequence", "=", 1)
    b = _pred(2, "risk_ticks", ">=", 8)
    c = _pred(3, "return_30m", ">=", 0.0054)
    ids = {candidate_identity(p) for p in itertools.permutations([a, b, c])}
    assert len(ids) == 1
    candidate_id, filter_id = ids.pop()
    assert candidate_id.startswith("C") and len(candidate_id) == 13
    specs = [{"field": p.field, "operator": p.operator, "value": p.value} for p in (c, a, b)]
    assert filter_id == build_filter_id(validate_filters(specs)) == candidate_id[1:7]
    assert candidate_identity([a, b])[0] != candidate_id


def test_discovery_search_is_deterministic(combination_rows, combination_db):
    con = combination_db(combination_rows)
    config = SearchConfig(discovery_end="2018-12-31", min_total=30, min_decided=30, min_retained_pct=1.0)
    first = run_search(con, config, persist=False)
    second = run_search(con, config, persist=False)
    assert first["run_id"] == second["run_id"]
    a, b = first["results"], second["results"]
    assert list(a["candidate_id"]) == list(b["candidate_id"])
    assert a.equals(b.assign(run_id=a["run_id"]))
    assert a["candidate_id"].is_unique
    assert len(a) == sum(r["after_pruning"] for r in plan_search(con, config).search_space)


def test_eligible_candidates_respect_every_constraint(combination_rows, combination_db):
    con = combination_db(combination_rows)
    config = SearchConfig(discovery_end="2018-12-31", min_total=40, min_decided=35, min_retained_pct=4.0)
    df = run_search(con, config, persist=False)["results"]
    ok = df[df.eligible]
    assert (ok.discovery_total >= 40).all() and (ok.discovery_decided >= 35).all()
    assert (ok.discovery_retained_pct >= 4.0).all() and ok.exclusion_reason.isna().all()
    assert set(df[~df.eligible].exclusion_reason) <= {"min_total", "min_decided", "min_retained_pct", "redundant"}
    assert not df[~df.eligible].is_pareto.any()
    assert (df[df.eligible].rank_expectancy >= 1).all() and (df[~df.eligible].rank_expectancy == 0).all()
    # Redundant rows point to a same-population sub-rule.
    red = df[df.exclusion_reason == "redundant"]
    by_id = df.set_index("candidate_id")
    for _, row in red.head(20).iterrows():
        parent = by_id.loc[row.redundant_with]
        assert parent.discovery_total == row.discovery_total and parent.depth == row.depth - 1


def test_pareto_flags_match_recomputation(combination_rows, combination_db):
    con = combination_db(combination_rows)
    config = SearchConfig(discovery_end="2018-12-31", min_total=30, min_decided=30, min_retained_pct=1.0)
    df = run_search(con, config, persist=False)["results"]
    ok = df[df.eligible]
    objectives = ok[["discovery_expectancy_r", "discovery_wilson_low", "discovery_decided"]].to_numpy(float)
    assert np.array_equal(pareto_front(objectives), ok.is_pareto.to_numpy())
    confirmed = df[df.confirmation_evaluated]
    assert set(df[df.is_pareto].candidate_id) <= set(confirmed.candidate_id)
    assert confirmed.selection_reasons.notna().all() and df[~df.confirmation_evaluated].selection_reasons.isna().all()
    assert df[~df.confirmation_evaluated].confirmation_total.isna().all()


def test_invalid_configurations_rejected():
    for bad in (dict(max_depth=4), dict(max_depth=0), dict(min_decided=0), dict(min_retained_pct=101),
                dict(top_k=0), dict(discovery_end="2020-13-01"), dict(target_r=-1), dict(min_total=2.5)):
        with pytest.raises(CombinationSearchError):
            SearchConfig(**bad).validated()


def test_search_discovery_takes_only_the_discovery_set():
    import inspect

    params = list(inspect.signature(search_discovery).parameters)
    assert params == ["discovery", "groups", "config", "progress"]
