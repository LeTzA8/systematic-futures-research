"""The frozen ranking rule against an independent implementation, and each tie-break level on its own.

``audit_reference`` ranks with ``functools.cmp_to_key`` comparators written from the documented rule ("more passes, fewer failures,
higher mean ending P&L in whole cents, more supporting opportunities, then the candidate key"; the deployment stage appends the
candidate's training rank and the fixed exit order).  The production module ranks with key tuples.  Two implementations of one
sentence must agree on thousands of random tables that are deliberately full of ties.
"""

from __future__ import annotations

import random
from itertools import permutations

import pytest

from src.nested_walkforward.manifest import EXIT_ORDER
from src.nested_walkforward.selection import ArmMetrics, dedupe_aliases, select_deployment, shortlist
from tests.nested_walkforward import audit_reference as ref


def arm(key, *, passed=0, failed=0, expired=0, mean=0.0, support=100, evaluations=100, exit="fixed_2r", rank=0, risk="R", direction="original",
        membership=None):
    return ArmMetrics(key, f"D-{key}", risk, direction, support, evaluations, passed, failed, expired, mean, exit,
                      membership if membership is not None else f"M-{key}", rank)


def as_row(m: ArmMetrics) -> dict:
    return {"key": m.candidate_key, "passed": m.passed, "failed": m.failed, "mean_pnl": m.mean_pnl, "support": m.support,
            "evaluations": m.evaluations, "exit": m.exit_policy, "training_rank": m.training_rank}


# --- each tie-break level, in isolation ---------------------------------------------------------------------------------------------------

def test_the_five_training_components_each_decide_when_everything_before_them_ties():
    base = dict(passed=10, failed=3, mean=100.0, support=120)
    rows = [arm("k5", **base),                                        # equal on all four numbers: the key decides (k4 < k5)
            arm("k4", **base),
            arm("k3", **{**base, "support": 121}),                    # more support beats the key
            arm("k2", **{**base, "support": 121, "mean": 100.01}),     # one more cent beats support
            arm("k1", **{**base, "support": 121, "mean": 100.01, "failed": 2}),   # one failure fewer beats cents
            arm("k0", **{**base, "support": 121, "mean": 100.01, "failed": 2, "passed": 11})]   # one more pass beats everything
    out = shortlist(rows, size=6, min_support=1, min_starts=1)
    assert out["ranked"] == ["k0", "k1", "k2", "k3", "k4", "k5"]
    assert [t["separated_by"] for t in out["tie_trace"]] == [
        "passed (more)", "failed (fewer)", "mean ending P&L cents (higher)", "support (more)", "candidate key (lexicographic)"]


def test_a_difference_below_one_cent_is_a_tie_and_the_support_decides():
    rows = [arm("a", mean=100.004, support=100), arm("b", mean=100.0, support=101)]
    assert shortlist(rows, size=2, min_support=1, min_starts=1)["ranked"] == ["b", "a"]        # 100.004 and 100.00 are both 10000 cents
    rows = [arm("a", mean=100.006, support=100), arm("b", mean=100.0, support=101)]
    assert shortlist(rows, size=2, min_support=1, min_starts=1)["ranked"] == ["a", "b"]        # 100.006 rounds to 10001 cents


def test_pass_count_not_pass_rate_orders_arms_and_equal_evaluations_make_them_the_same_thing():
    assert shortlist([arm("x", passed=9, evaluations=100), arm("y", passed=10, evaluations=100)], size=2, min_support=1, min_starts=1)["ranked"] == ["y", "x"]


def test_the_deployment_stage_appends_training_rank_then_exit_order_then_key():
    tie = dict(passed=5, failed=1, mean=50.0, support=60)
    rows = [arm("kB", exit="managed_3r", rank=2, **tie), arm("kB", exit="fixed_3r", rank=2, **tie), arm("kB", exit="fixed_2r", rank=2, **tie),
            arm("kA", exit="managed_3r", rank=1, **tie), arm("kA", exit="fixed_3r", rank=1, **tie), arm("kA", exit="fixed_2r", rank=1, **tie)]
    out = select_deployment(rows, min_support=1, min_starts=1)
    assert [(r["candidate_key"], r["exit_policy"]) for r in out["deployments"]] == [
        ("kA", "fixed_2r"), ("kA", "fixed_3r"), ("kA", "managed_3r"), ("kB", "fixed_2r"), ("kB", "fixed_3r"), ("kB", "managed_3r")]
    assert out["selected"] == {"candidate_key": "kA", "exit_policy": "fixed_2r"}
    # the training rank outranks the candidate key even when the key says otherwise
    swapped = [arm("kZ", exit="fixed_3r", rank=1, **tie), arm("kA", exit="fixed_3r", rank=2, **tie)]
    assert select_deployment(swapped, min_support=1, min_starts=1)["selected"]["candidate_key"] == "kZ"
    # a real difference in the numbers still beats the training rank
    better = [arm("kZ", exit="fixed_3r", rank=1, **tie), arm("kA", exit="fixed_3r", rank=2, **{**tie, "passed": 6})]
    assert select_deployment(better, min_support=1, min_starts=1)["selected"]["candidate_key"] == "kA"


def test_support_and_start_floors_remove_arms_and_an_empty_stage_selects_nothing():
    rows = [arm("thin", passed=99, support=9), arm("short", passed=98, evaluations=19), arm("ok", passed=1)]
    out = shortlist(rows, size=2, min_support=10, min_starts=20)
    assert out["ranked"] == ["ok"] and out["shortlist"] == ["ok"]
    reasons = {r["candidate_key"]: r["ineligible_reason"] for r in out["arms"]}
    assert "matched opportunities" in reasons["thin"] and "account starts" in reasons["short"] and reasons["ok"] is None
    assert shortlist([arm("t", support=1)], size=2, min_support=10, min_starts=1)["shortlist"] == []
    assert select_deployment([arm("t", support=1)], min_support=10, min_starts=1)["selected"] is None
    assert select_deployment([], min_support=1, min_starts=1)["selected"] is None


def test_aliases_keep_the_smallest_key_whatever_order_they_arrive_in():
    same = dict(passed=7, support=80, membership="SAME-EVENTS")
    group = [arm("c3", **same), arm("c1", **same), arm("c2", **same)]
    other = arm("z", passed=1, support=80)
    for order in permutations(group + [other]):
        out = shortlist(list(order), size=3, min_support=1, min_starts=1)
        assert out["ranked"] == ["c1", "z"]
        assert {r["candidate_key"]: r["alias_of"] for r in out["arms"] if r["alias_of"]} == {"c2": "c1", "c3": "c1"}
    # the same events but another risk policy or direction are different hypotheses
    assert dedupe_aliases([arm("a", membership="M"), arm("b", membership="M", risk="R2"), arm("c", membership="M", direction="reverse")]) == {}


# --- two implementations, thousands of random tables ----------------------------------------------------------------------------------------

def random_table(rng: random.Random, n: int, stage: str) -> list[ArmMetrics]:
    rows = []
    for i in range(n):
        key = f"K{rng.randrange(10**6):06d}"
        rows.append(arm(key + (f"-{EXIT_ORDER[i % 3]}" if stage == "deploy" else ""),
                        passed=rng.choice([0, 1, 1, 2, 5]), failed=rng.choice([0, 1, 2]), mean=rng.choice([-5.0, 0.0, 0.004, 0.005, 0.006, 12.34, 12.335]),
                        support=rng.choice([50, 100, 100, 150]), exit=EXIT_ORDER[rng.randrange(3)] if stage == "deploy" else "fixed_2r",
                        rank=rng.choice([1, 2]) if stage == "deploy" else 0))
    return rows


def test_the_training_ranking_agrees_with_the_independent_comparator_on_random_tables_full_of_ties():
    rng = random.Random(20261014)
    for _ in range(1500):
        rows = random_table(rng, rng.randrange(1, 25), "train")
        # unique candidate keys: a duplicate key would be a corrupt table, not a tie
        keys = [m.candidate_key for m in rows]
        rows = [m for i, m in enumerate(rows) if m.candidate_key not in keys[:i]]
        production = shortlist(rows, size=2, min_support=60, min_starts=20)["ranked"]
        eligible = [as_row(m) for m in rows if m.support >= 60 and m.evaluations >= 20]
        assert production == [r["key"] for r in ref.rank_arms(eligible)]


def test_the_deployment_ranking_agrees_with_the_independent_comparator_on_random_tables_full_of_ties():
    rng = random.Random(20261015)
    for _ in range(1500):
        rows = random_table(rng, rng.randrange(1, 13), "deploy")
        rows = [m for i, m in enumerate(rows) if (m.candidate_key, m.exit_policy) not in [(o.candidate_key, o.exit_policy) for o in rows[:i]]]
        out = select_deployment(rows, min_support=60, min_starts=20)
        ranked = ref.rank_deployments([as_row(m) for m in rows if m.support >= 60 and m.evaluations >= 20])
        assert [(r["candidate_key"], r["exit_policy"]) for r in out["deployments"] if r["eligible"]] == [(r["key"], r["exit"]) for r in ranked]
        assert out["selected"] == (None if not ranked else {"candidate_key": ranked[0]["key"], "exit_policy": ranked[0]["exit"]})


def test_the_ranking_never_depends_on_the_order_the_arms_are_presented_in():
    rng = random.Random(7)
    rows = random_table(rng, 12, "train")
    rows = [m for i, m in enumerate(rows) if m.candidate_key not in [o.candidate_key for o in rows[:i]]]
    expected = shortlist(rows, size=2, min_support=1, min_starts=1)
    for _ in range(50):
        shuffled = rows[:]
        rng.shuffle(shuffled)
        assert shortlist(shuffled, size=2, min_support=1, min_starts=1)["ranked"] == expected["ranked"]
        assert shortlist(shuffled, size=2, min_support=1, min_starts=1)["shortlist"] == expected["shortlist"]
