"""Boolean-mask setup search for Research V2: contradiction rules, Apriori pruning and mask deduplication.

The opportunity universe is bounded and the vocabulary is small (a few dozen registry
predicates), so the search is plain discrete maths on bitsets rather than SQL over a million combinations:

* one Boolean mask per predicate, evaluated ONCE from the stored opportunity rows through the authoritative
  match compilation (``build_match_query``): the search never re-detects, rebuilds a feature, or replays;
* a conjunction is the bitwise AND of its predicates' masks (a Python ``int`` per mask; benchmarked at about
  0.6 us per AND + popcount against about 1.5 us for NumPy booleans, and hashable for deduplication);
* contradictions cannot be generated: a conjunction takes at most one predicate per family
  (``market.es AND market.nq``, ``risk >= 8 AND risk >= 16`` do not exist);
* support is monotone: ``support(A and B and C) <= support(A and B)``, so once ``A and B`` is under the minimum
  support none of its extensions is generated (Apriori: a candidate is only evaluated when ALL of its
  sub-conjunctions are frequent);
* different rules that match exactly the same opportunities are one population: it is simulated once and the
  other spellings are kept as aliases.

Minimum support is measured on DISCOVERY opportunities only: the confirmation period never influences which
setups exist.  Nothing here simulates an account.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from itertools import combinations
from math import comb
from typing import Any, Callable, Iterable, Mapping, Sequence

import duckdb
import numpy as np

from src.research import research_v2_predicates as registry
from src.research.research_v2_config import ResearchV2Config
from src.research.setup_definitions import MATCH_ORDER_SQL, build_match_query

Progress = Callable[[str], None]


# ---------------------------------------------------------------------------
# Bitsets
# ---------------------------------------------------------------------------


def bits_from_bool(array: np.ndarray) -> int:
    """Pack a Boolean array into one ``int`` (bit ``i`` is element ``i``)."""
    return int.from_bytes(np.packbits(np.asarray(array, dtype=bool), bitorder="little").tobytes(), "little")


def bool_from_bits(bits: int, n: int) -> np.ndarray:
    """Inverse of :func:`bits_from_bool` for ``n`` elements."""
    raw = np.frombuffer(bits.to_bytes((n + 7) // 8, "little"), dtype=np.uint8)
    return np.unpackbits(raw, bitorder="little")[:n].astype(bool)


def popcount(bits: int) -> int:
    return bits.bit_count()


def indices_of(bits: int, n: int) -> np.ndarray:
    return np.flatnonzero(bool_from_bits(bits, n))


# ---------------------------------------------------------------------------
# Mask universe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MaskUniverse:
    """The opportunity stream (master order) with one bitset per research predicate and per period."""

    opportunity_ids: tuple[str, ...]
    session_dates: tuple[date, ...]
    predicate_bits: Mapping[str, int]
    discovery_bits: int
    confirmation_bits: int
    index_by_id: Mapping[str, int] = field(repr=False, default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.opportunity_ids)

    @property
    def all_bits(self) -> int:
        return (1 << self.n) - 1

    def ids_of(self, bits: int) -> list[str]:
        return [self.opportunity_ids[i] for i in indices_of(bits, self.n)]


def build_mask_universe(con: duckdb.DuckDBPyConnection, config: ResearchV2Config) -> MaskUniverse:
    """Evaluate every registry predicate of the configured families once, over the whole stored opportunity stream.

    Each predicate's membership is the authoritative saved-setup match (``build_match_query``) of the full
    SetupDefinition that predicate would produce, so a search mask and a saved setup can never disagree.
    """
    rows = con.execute(f"SELECT s.setup_id, s.session_date FROM setups_sequenced s ORDER BY {MATCH_ORDER_SQL}").fetchall()
    ids = tuple(str(row[0]) for row in rows)
    dates = tuple(row[1] if isinstance(row[1], date) else date.fromisoformat(str(row[1])[:10]) for row in rows)
    index = {setup_id: i for i, setup_id in enumerate(ids)}
    bits: dict[str, int] = {}
    for definition in registry.predicates():
        if definition.family not in config.families:
            continue
        setup = registry.build_setup_definition([definition.id])
        base, params = build_match_query(con, setup)
        matched = con.execute(f"SELECT s.setup_id {base}", params).fetchall()
        mask = np.zeros(len(ids), dtype=bool)
        for (setup_id,) in matched:
            mask[index[str(setup_id)]] = True
        bits[definition.id] = bits_from_bool(mask)

    date_array = np.array(dates, dtype="datetime64[D]")
    discovery = date_array <= np.datetime64(config.discovery_end)
    if config.discovery_start is not None:
        discovery &= date_array >= np.datetime64(config.discovery_start)
    confirmation = date_array >= np.datetime64(config.confirmation_start)
    if config.confirmation_end is not None:
        confirmation &= date_array <= np.datetime64(config.confirmation_end)
    return MaskUniverse(ids, dates, bits, bits_from_bool(discovery), bits_from_bool(confirmation), index)


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SetupCandidate:
    """One unique opportunity population and its canonical (simplest) rule; other spellings are aliases."""

    predicate_ids: tuple[str, ...]
    bits: int
    discovery_support: int
    confirmation_support: int
    total_support: int
    aliases: tuple[tuple[str, ...], ...] = ()

    @property
    def depth(self) -> int:
        return len(self.predicate_ids)

    @property
    def is_baseline(self) -> bool:
        return not self.predicate_ids

    def label(self) -> str:
        return setup_label(self.predicate_ids)


def setup_label(predicate_ids: Sequence[str]) -> str:
    if not predicate_ids:
        return "Origin conditions only"
    return " + ".join(registry.get_predicate(pid).label for pid in predicate_ids)


@dataclass(frozen=True)
class DepthStats:
    depth: int
    raw: int                              # every unordered choice of `depth` predicates out of all offered
    valid: int                            # ... with at most one predicate per family (contradictions removed)
    evaluated: int                        # valid conjunctions whose sub-conjunctions were all frequent (AND computed)
    skipped_by_monotonicity: int          # valid conjunctions never evaluated because a sub-conjunction was under support
    under_support: int                    # evaluated, but fewer than min_support discovery opportunities
    frequent: int                         # evaluated and kept

    @property
    def removed_by_family_rules(self) -> int:
        return self.raw - self.valid

    def to_dict(self) -> dict[str, int]:
        return {
            "depth": self.depth, "raw": self.raw, "valid": self.valid, "removed_by_family_rules": self.removed_by_family_rules,
            "evaluated": self.evaluated, "skipped_by_monotonicity": self.skipped_by_monotonicity,
            "under_support": self.under_support, "support_pruned": self.skipped_by_monotonicity + self.under_support,
            "frequent": self.frequent,
        }


@dataclass(frozen=True)
class SearchOutcome:
    candidates: tuple[SetupCandidate, ...]                  # unique masks, canonical rule first, deterministic order
    depth_stats: tuple[DepthStats, ...]
    predicate_count: int
    frequent_rules: int                                     # rules meeting min support, before deduplication
    identical_mask_collapses: int                           # frequent rules - unique masks
    unique_masks: int
    unique_discovery_masks: int
    min_support: int
    max_depth: int

    def stats(self) -> dict[str, Any]:
        return {
            "predicate_count": self.predicate_count, "max_depth": self.max_depth, "min_support": self.min_support,
            "by_depth": [row.to_dict() for row in self.depth_stats],
            "raw_total": sum(row.raw for row in self.depth_stats),
            "valid_total": sum(row.valid for row in self.depth_stats),
            "removed_by_family_rules": sum(row.removed_by_family_rules for row in self.depth_stats),
            "support_pruned": sum(row.skipped_by_monotonicity + row.under_support for row in self.depth_stats),
            "frequent_rules": self.frequent_rules,
            "identical_mask_collapses": self.identical_mask_collapses,
            "unique_masks": self.unique_masks,
            "unique_discovery_masks": self.unique_discovery_masks,
        }


def _valid_counts(sizes: Sequence[int], max_depth: int) -> list[int]:
    """Number of family-consistent conjunctions of each size: elementary symmetric polynomials of the family sizes."""
    elementary = [1] + [0] * max_depth
    for size in sizes:
        for k in range(max_depth, 0, -1):
            elementary[k] += elementary[k - 1] * size
    return elementary


def search_setups(
    universe: MaskUniverse, *, families: Sequence[str], max_depth: int, min_support: int,
    progress: Progress | None = None, cancel_check: Callable[[], bool] | None = None,
) -> SearchOutcome:
    """Apriori search of family-consistent conjunctions, then deduplication by identical mask.

    Depth 0 (the required origin conditions alone) is always a candidate: it is the baseline every searched
    rule is read against.  ``min_support`` counts DISCOVERY opportunities.
    """
    if max_depth < 0 or max_depth > registry.MAX_SEARCH_DEPTH:
        raise ValueError(f"max_depth must be between 0 and {registry.MAX_SEARCH_DEPTH}")
    chosen = [f.id for f in registry.FAMILIES if f.id in set(families)]
    family_index = {family_id: i for i, family_id in enumerate(chosen)}
    offered = [d for d in registry.predicates() if d.family in family_index and d.id in universe.predicate_bits]
    order = {d.id: i for i, d in enumerate(registry.predicates())}
    by_family_index = {d.id: family_index[d.family] for d in offered}
    discovery_bits = universe.discovery_bits
    confirmation_bits = universe.confirmation_bits
    offered_per_family = [sum(1 for d in offered if d.family == family_id) for family_id in chosen]
    valid_counts = _valid_counts(offered_per_family, max_depth)
    total_predicates = len(offered)

    def cancelled() -> bool:
        return cancel_check is not None and cancel_check()

    frequent_by_depth: dict[int, dict[tuple[str, ...], int]] = {0: {(): universe.all_bits}}
    stats: list[DepthStats] = [DepthStats(0, 1, 1, 1, 0, 0, 1)]
    for depth in range(1, max_depth + 1):
        previous = frequent_by_depth[depth - 1]
        current: dict[tuple[str, ...], int] = {}
        evaluated = under = 0
        if depth == 1:
            joins = [((), d) for d in offered]
        else:
            joins = [(prefix, d) for prefix in previous for d in offered
                     if by_family_index[d.id] > by_family_index[prefix[-1]]]
        for prefix, predicate in joins:
            if cancelled():
                raise InterruptedError("search cancelled")
            candidate = prefix + (predicate.id,)
            # Apriori: every sub-conjunction obtained by dropping one predicate must be frequent.
            if depth > 1 and any(candidate[:i] + candidate[i + 1:] not in previous for i in range(depth - 1)):
                continue
            mask = previous[prefix] & universe.predicate_bits[predicate.id]
            evaluated += 1
            if popcount(mask & discovery_bits) >= min_support:
                current[candidate] = mask
            else:
                under += 1
        frequent_by_depth[depth] = current
        valid = valid_counts[depth]
        stats.append(DepthStats(
            depth=depth, raw=comb(total_predicates, depth), valid=valid, evaluated=evaluated,
            skipped_by_monotonicity=valid - evaluated, under_support=under, frequent=len(current),
        ))
        if progress is not None:
            progress(f"depth {depth}: {len(current):,} frequent of {valid:,} valid conjunctions")

    # Deduplicate by the full-period mask: identical opportunity populations are one simulation.
    groups: dict[int, list[tuple[str, ...]]] = {}
    for depth in range(0, max_depth + 1):
        for rule, mask in frequent_by_depth[depth].items():
            groups.setdefault(mask, []).append(rule)
    candidates = []
    for mask, rules in groups.items():
        rules.sort(key=lambda rule: (len(rule), tuple(order[pid] for pid in rule)))
        candidates.append(SetupCandidate(
            predicate_ids=rules[0], bits=mask, discovery_support=popcount(mask & discovery_bits),
            confirmation_support=popcount(mask & confirmation_bits), total_support=popcount(mask),
            aliases=tuple(rules[1:]),
        ))
    candidates.sort(key=lambda c: (c.depth, tuple(order[pid] for pid in c.predicate_ids)))
    frequent_rules = sum(len(rules) for rules in groups.values())
    return SearchOutcome(
        candidates=tuple(candidates), depth_stats=tuple(stats), predicate_count=total_predicates,
        frequent_rules=frequent_rules, identical_mask_collapses=frequent_rules - len(groups), unique_masks=len(groups),
        unique_discovery_masks=len({c.bits & discovery_bits for c in candidates}),
        min_support=min_support, max_depth=max_depth,
    )
