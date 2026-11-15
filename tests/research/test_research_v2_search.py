"""Research V2 setup search: Boolean masks, family rules, Apriori support pruning and mask deduplication.

The pure tests build a small crafted opportunity universe with known supports and compare the Apriori search with
brute-force enumeration.  The DB test proves a search mask is exactly the saved-setup match.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from src.research import research_v2_predicates as reg
from src.research.research_v2_config import parse_config
from src.research.research_v2_search import (
    MaskUniverse,
    bits_from_bool,
    bool_from_bits,
    build_mask_universe,
    popcount,
    search_setups,
    setup_label,
)
from src.research.setup_matches import resolve_setup_matches

N = 240
DISCOVERY_N = 180                      # the first 180 opportunities are discovery, the rest confirmation


def crafted_universe(seed: int = 3, only: tuple[str, ...] | None = None, overrides: dict[str, np.ndarray] | None = None) -> MaskUniverse:
    """Independent random masks per predicate (so supports are known), optionally overridden."""
    rng = np.random.default_rng(seed)
    bits: dict[str, int] = {}
    for definition in reg.predicates():
        if only is not None and definition.id not in only:
            continue
        # exclusive families: each opportunity takes one value, so the single-family partition is consistent
        bits[definition.id] = rng.random(N) < {"sequence": 0.34, "market": 0.5, "direction": 0.5, "weekday": 0.2,
                                               "risk": 0.45}[definition.id.split(".")[0]]
    for key, array in (overrides or {}).items():
        bits[key] = array
    packed = {key: bits_from_bool(np.asarray(array, dtype=bool)) for key, array in bits.items()}
    discovery = np.zeros(N, dtype=bool)
    discovery[:DISCOVERY_N] = True
    return MaskUniverse(
        opportunity_ids=tuple(f"OPP-{i:04d}" for i in range(N)), session_dates=tuple(), predicate_bits=packed,
        discovery_bits=bits_from_bool(discovery), confirmation_bits=bits_from_bool(~discovery),
        index_by_id={f"OPP-{i:04d}": i for i in range(N)},
    )


def brute_force(universe: MaskUniverse, max_depth: int, min_support: int) -> dict[tuple[str, ...], int]:
    offered = [d.id for d in reg.predicates() if d.id in universe.predicate_bits]
    found: dict[tuple[str, ...], int] = {}
    for k in range(1, max_depth + 1):
        for combo in itertools.combinations(offered, k):
            if not reg.is_valid_conjunction(combo):
                continue
            mask = universe.all_bits
            for pid in combo:
                mask &= universe.predicate_bits[pid]
            if popcount(mask & universe.discovery_bits) >= min_support:
                found[tuple(combo)] = mask
    return found


FAMILIES = [f.id for f in reg.FAMILIES]


# --- bitsets ----------------------------------------------------------------------------------------------------


def test_bitset_round_trip_and_popcount():
    rng = np.random.default_rng(1)
    for n in (1, 7, 8, 9, 64, 65, 1000):
        array = rng.random(n) < 0.4
        bits = bits_from_bool(array)
        assert np.array_equal(bool_from_bits(bits, n), array) and popcount(bits) == int(array.sum())


def test_conjunction_is_the_bitwise_and_of_the_masks():
    rng = np.random.default_rng(2)
    a, b = rng.random(N) < 0.5, rng.random(N) < 0.5
    assert popcount(bits_from_bool(a) & bits_from_bool(b)) == int((a & b).sum())


# --- Apriori search == brute force ------------------------------------------------------------------------------


@pytest.mark.parametrize("min_support", [5, 12, 25])
def test_apriori_finds_exactly_the_conjunctions_brute_force_finds(min_support):
    universe = crafted_universe()
    outcome = search_setups(universe, families=FAMILIES, max_depth=3, min_support=min_support)
    expected = brute_force(universe, 3, min_support)
    found: dict[tuple[str, ...], int] = {}
    for candidate in outcome.candidates:
        if candidate.is_baseline:
            continue
        found[candidate.predicate_ids] = candidate.bits
        for alias in candidate.aliases:
            found[alias] = candidate.bits
    assert found == expected
    assert outcome.frequent_rules == len(expected) + 1                              # + the depth-0 baseline


def test_support_never_increases_when_a_predicate_is_added():
    universe = crafted_universe()
    outcome = search_setups(universe, families=FAMILIES, max_depth=3, min_support=1)
    support = {}
    for candidate in outcome.candidates:
        for rule in (candidate.predicate_ids, *candidate.aliases):
            support[rule] = popcount(candidate.bits & universe.discovery_bits)
    for rule, value in support.items():
        if len(rule) >= 2:
            for dropped in range(len(rule)):
                parent = rule[:dropped] + rule[dropped + 1:]
                assert parent in support and value <= support[parent], (rule, parent)


def test_an_under_support_pair_prunes_every_triple_containing_it():
    universe = crafted_universe()
    # Make the pair "weekday.mon + market.es" impossible: no opportunity is both.
    monday = bool_from_bits(universe.predicate_bits["weekday.mon"], N)
    universe.predicate_bits["market.es"] = bits_from_bool(~monday & bool_from_bits(universe.predicate_bits["market.es"], N))
    outcome = search_setups(universe, families=FAMILIES, max_depth=3, min_support=8)
    rules = {rule for c in outcome.candidates for rule in (c.predicate_ids, *c.aliases)}
    assert ("weekday.mon", "market.es") not in rules
    assert not any({"weekday.mon", "market.es"} <= set(rule) for rule in rules)
    depth3 = outcome.depth_stats[3]
    # valid triples containing the dead pair were never evaluated
    dead = [combo for combo in itertools.combinations([d.id for d in reg.predicates()], 3)
            if reg.is_valid_conjunction(combo) and {"weekday.mon", "market.es"} <= set(combo)]
    assert dead and depth3.skipped_by_monotonicity >= len(dead)
    assert depth3.evaluated + depth3.skipped_by_monotonicity == depth3.valid


def test_depth_stats_account_for_every_valid_conjunction_and_match_the_registry_counts():
    universe = crafted_universe()
    outcome = search_setups(universe, families=FAMILIES, max_depth=3, min_support=20)
    registry = {row["depth"]: row for row in reg.combination_counts()}
    for row in outcome.depth_stats:
        assert (row.raw, row.valid) == (registry[row.depth]["raw"], registry[row.depth]["valid"])
        assert row.evaluated + row.skipped_by_monotonicity == row.valid
        assert row.under_support + row.frequent == row.evaluated
        assert row.removed_by_family_rules == row.raw - row.valid
    stats = outcome.stats()
    assert stats["raw_total"] == 1 + 16 + 120 + 560 and stats["valid_total"] == 1 + 16 + 99 + 296
    assert stats["support_pruned"] == sum(r["skipped_by_monotonicity"] + r["under_support"] for r in stats["by_depth"])


def test_a_search_never_generates_a_contradiction_or_a_redundant_depth_pair():
    outcome = search_setups(crafted_universe(), families=FAMILIES, max_depth=3, min_support=1)
    for candidate in outcome.candidates:
        for rule in (candidate.predicate_ids, *candidate.aliases):
            assert reg.canonicalize(rule, redundant="reject") == rule
            assert len(rule) == len({reg.get_predicate(p).family for p in rule})


def test_min_support_counts_discovery_only_never_confirmation():
    universe = crafted_universe()
    rare = np.zeros(N, dtype=bool)
    rare[DISCOVERY_N:] = True                              # lots of confirmation opportunities, none in discovery
    universe.predicate_bits["weekday.fri"] = bits_from_bool(rare)
    outcome = search_setups(universe, families=FAMILIES, max_depth=2, min_support=5)
    assert not any("weekday.fri" in rule for c in outcome.candidates for rule in (c.predicate_ids, *c.aliases))
    only_confirmation = np.zeros(N, dtype=bool)
    only_confirmation[:6] = True
    universe.predicate_bits["weekday.thu"] = bits_from_bool(only_confirmation)
    kept = search_setups(universe, families=FAMILIES, max_depth=1, min_support=5)
    assert any(c.predicate_ids == ("weekday.thu",) for c in kept.candidates)


def test_the_depth_zero_baseline_is_always_a_candidate_and_depth_one_is_the_predicates():
    outcome = search_setups(crafted_universe(), families=FAMILIES, max_depth=1, min_support=1)
    baseline = outcome.candidates[0]
    assert baseline.is_baseline and baseline.discovery_support == DISCOVERY_N and baseline.label() == "Origin conditions only"
    assert {c.predicate_ids for c in outcome.candidates[1:]} == {(d.id,) for d in reg.predicates()} - {
        (d.id,) for d in reg.predicates() if popcount(crafted_universe().predicate_bits[d.id] & crafted_universe().discovery_bits) < 1}
    assert search_setups(crafted_universe(), families=FAMILIES, max_depth=0, min_support=1).candidates[0].is_baseline


def test_a_family_can_be_left_out_of_the_search():
    outcome = search_setups(crafted_universe(), families=["market", "weekday"], max_depth=3, min_support=1)
    families = {reg.get_predicate(p).family for c in outcome.candidates for rule in (c.predicate_ids, *c.aliases) for p in rule}
    assert families == {"market", "weekday"}
    assert max(len(rule) for c in outcome.candidates for rule in (c.predicate_ids, *c.aliases)) == 2     # only two families


# --- deduplication ----------------------------------------------------------------------------------------------


def test_identical_masks_are_one_candidate_with_the_simplest_rule_and_all_aliases_kept():
    base = crafted_universe()
    wednesday = bool_from_bits(base.predicate_bits["weekday.wed"], N)
    universe = crafted_universe(overrides={"risk.ge32": wednesday})        # "risk >= 32" == "Wednesday" in this universe
    outcome = search_setups(universe, families=FAMILIES, max_depth=2, min_support=5)
    group = [c for c in outcome.candidates if c.bits == universe.predicate_bits["weekday.wed"]]
    assert len(group) == 1                                                       # simulated once
    representative = group[0]
    assert representative.predicate_ids == ("weekday.wed",)                          # fewest predicates, then registry order
    assert set(representative.aliases) == {("risk.ge32",), ("weekday.wed", "risk.ge32")}
    assert outcome.identical_mask_collapses >= 2
    assert outcome.unique_masks == len(outcome.candidates) == outcome.frequent_rules - outcome.identical_mask_collapses
    assert outcome.unique_discovery_masks <= outcome.unique_masks


def test_candidates_are_in_a_deterministic_order_and_stable_across_runs():
    first = search_setups(crafted_universe(), families=FAMILIES, max_depth=3, min_support=10)
    second = search_setups(crafted_universe(), families=FAMILIES, max_depth=3, min_support=10)
    assert [(c.predicate_ids, c.bits, c.aliases) for c in first.candidates] == [(c.predicate_ids, c.bits, c.aliases) for c in second.candidates]
    order = {d.id: i for i, d in enumerate(reg.predicates())}
    keys = [(c.depth, tuple(order[p] for p in c.predicate_ids)) for c in first.candidates]
    assert keys == sorted(keys)


def test_search_can_be_cancelled():
    with pytest.raises(InterruptedError):
        search_setups(crafted_universe(), families=FAMILIES, max_depth=3, min_support=1, cancel_check=lambda: True)


def test_labels_name_the_conditions_and_the_baseline():
    assert setup_label(()) == "Origin conditions only"
    assert setup_label(("market.es", "weekday.tue")) == "ES market + Tuesday"


# --- masks come from the saved-setup match ----------------------------------------------------------------------


@pytest.fixture
def db(combination_rows, combination_db):
    con = combination_db(combination_rows)
    con.execute("ALTER TABLE setups ADD COLUMN structural_stop_ticks INTEGER")
    con.execute("UPDATE setups SET structural_stop_ticks = risk_ticks")
    return con


def test_a_search_mask_is_exactly_the_saved_setup_match_for_every_predicate_and_period(db):
    config = parse_config({"discovery_end": "2018-12-31", "min_support": 20})
    universe = build_mask_universe(db, config)
    assert universe.n == db.execute("SELECT count(*) FROM setups_sequenced").fetchone()[0]
    assert set(universe.predicate_bits) == {d.id for d in reg.predicates()}
    for definition in reg.predicates():
        setup = reg.build_setup_definition([definition.id])
        assert universe.ids_of(universe.predicate_bits[definition.id]) == resolve_setup_matches(db, setup).opportunity_ids, definition.id
        for bits, period in ((universe.discovery_bits, (None, "2018-12-31")), (universe.confirmation_bits, ("2019-01-01", None))):
            expected = resolve_setup_matches(db, setup, period=period).opportunity_ids
            assert universe.ids_of(universe.predicate_bits[definition.id] & bits) == expected, (definition.id, period)


def test_a_conjunction_mask_equals_the_full_setup_resolver_match(db):
    config = parse_config({"discovery_end": "2018-12-31"})
    universe = build_mask_universe(db, config)
    for combo in (("weekday.tue", "market.nq"), ("weekday.tue", "direction.bullish", "market.nq"), ("sequence.first", "risk.ge8")):
        mask = universe.all_bits
        for pid in combo:
            mask &= universe.predicate_bits[pid]
        assert universe.ids_of(mask) == resolve_setup_matches(db, reg.build_setup_definition(combo)).opportunity_ids


def test_the_discovery_and_confirmation_periods_partition_the_stream_without_overlap(db):
    universe = build_mask_universe(db, parse_config({"discovery_end": "2018-12-31"}))
    assert universe.discovery_bits & universe.confirmation_bits == 0
    assert universe.discovery_bits | universe.confirmation_bits == universe.all_bits
    assert max(d for d, in [(universe.session_dates[i],) for i in np.flatnonzero(bool_from_bits(universe.discovery_bits, universe.n))]).isoformat() <= "2018-12-31"
    assert min(universe.session_dates[i] for i in np.flatnonzero(bool_from_bits(universe.confirmation_bits, universe.n))).isoformat() >= "2019-01-01"
