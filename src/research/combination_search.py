"""Combination search: conjunctions of entry-time predicates vs stored fixed-R outcomes.

    DuckDB research population              (combination_matrix.load_population)
        -> NumPy predicate matrix X          (thresholds from DISCOVERY rows only)
        -> conjunction masks                 X[:, a] & X[:, b] & X[:, c]
        -> vectorized statistics             counts, win rate, Wilson CI, net R, expectancy, coverage
        -> eligibility, ranks, Pareto        DISCOVERY only (search_discovery never sees confirmation)
        -> frozen rules on CONFIRMATION      (confirm_candidates, selected rules only)
        -> combination_runs / _predicates / _results   (combination_store)

This is a discovery tool. It reads stored rows only: it never runs the replay
engine, never reads market bars and never writes canonical data or features.
Nothing it produces is labelled predictive; confirmation metrics are reported
next to discovery metrics, including when they deteriorate.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

import duckdb
import numpy as np
import pandas as pd

from src.research.combination_config import (
    DEFAULT_DISCOVERY_END,
    DEFAULT_MAX_DEPTH,
    DEFAULT_MIN_DECIDED,
    DEFAULT_MIN_RETAINED_PCT,
    DEFAULT_MIN_TOTAL,
    DEFAULT_TOP_K,
    ENGINE_VERSION,
    MAX_SUPPORTED_DEPTH,
    PARETO_OBJECTIVES,
    RANKING_METRICS,
    SEARCH_SPACE_LIMIT,
    SEARCH_SPACE_WARNING,
    threshold_config,
)
from src.research.combination_matrix import (
    AMBIGUOUS,
    BREAK_EVEN,
    INVALID_AT_ENTRY,
    LOSS,
    NO_DATA,
    NO_EXIT,
    OUTCOMES,
    WIN,
    CombinationSearchError,
    EvaluationSet,
    PeriodSplit,
    Predicate,
    ResearchPopulation,
    evaluate_predicate_matrix,
    evaluation_set,
    finalize_predicates,
    generate_predicate_drafts,
    load_population,
    parse_date,
    require_current_features,
    split_population,
)
from src.research.feature_schema import FEATURE_VERSION
from src.replay.slicing import ValidatedFilter, build_filter_id, normalized_filter_payload
from src.replay.statistics import wilson_interval_arrays

Conjunction = tuple[int, ...]  # strictly increasing predicate indices (canonical order)
Progress = Callable[[str], None]

# Per-period metrics, stored with a "discovery_" / "confirmation_" prefix.
COUNT_METRICS = ("total", "wins", "losses", "ambiguous", "no_exit", "invalid_at_entry", "no_data", "decided")
RATE_METRICS = ("decided_pct", "win_rate", "wilson_low", "wilson_high", "net_r", "expectancy_r", "retained_pct")
DELTA_METRICS = ("win_rate_delta_pp", "expectancy_delta_r", "wilson_low_delta_pp")
PERIOD_METRICS = COUNT_METRICS + RATE_METRICS + DELTA_METRICS

SELECTION_RULES = ("pareto", "top_expectancy", "top_wilson_low", "top_win_rate", "top_decided_positive")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

VALID_BACKENDS: frozenset[str] = frozenset({"auto", "cpu", "gpu"})


@dataclass(frozen=True)
class SearchConfig:
    """Everything a caller can choose for one run (recorded verbatim with the run)."""

    target_r: float = 2.0
    execution_model_version: str = "v1"
    resolution: str = "1m"
    discovery_end: str = DEFAULT_DISCOVERY_END
    max_depth: int = DEFAULT_MAX_DEPTH
    min_total: int = DEFAULT_MIN_TOTAL
    min_decided: int = DEFAULT_MIN_DECIDED
    min_retained_pct: float = DEFAULT_MIN_RETAINED_PCT
    top_k: int = DEFAULT_TOP_K
    backend: str = "auto"

    def validated(self) -> SearchConfig:
        def number(name: str, cast: type) -> Any:
            raw = getattr(self, name)
            try:
                value = float(raw)
            except (TypeError, ValueError):
                raise CombinationSearchError(f"{name} must be a number, got {raw!r}")
            if not math.isfinite(value):
                raise CombinationSearchError(f"{name} must be finite, got {raw!r}")
            if cast is int:
                if value != int(value):
                    raise CombinationSearchError(f"{name} must be a whole number, got {raw!r}")
                return int(value)
            return value

        backend = str(self.backend).lower()
        if backend not in VALID_BACKENDS:
            raise CombinationSearchError(f"backend must be one of {sorted(VALID_BACKENDS)}, got {self.backend!r}")

        cfg = replace(
            self,
            target_r=number("target_r", float),
            max_depth=number("max_depth", int),
            min_total=number("min_total", int),
            min_decided=number("min_decided", int),
            min_retained_pct=number("min_retained_pct", float),
            top_k=number("top_k", int),
            discovery_end=parse_date(self.discovery_end, "discovery_end").isoformat(),
            execution_model_version=str(self.execution_model_version),
            resolution=str(self.resolution).lower(),
            backend=backend,
        )
        if cfg.target_r <= 0:
            raise CombinationSearchError("target_r must be positive")
        if not 1 <= cfg.max_depth <= MAX_SUPPORTED_DEPTH:
            raise CombinationSearchError(
                f"max_depth must be between 1 and {MAX_SUPPORTED_DEPTH} (deeper searches are not offered in v1)"
            )
        if cfg.min_total < 0:
            raise CombinationSearchError("min_total must be >= 0")
        if cfg.min_decided < 1:
            raise CombinationSearchError("min_decided must be >= 1")
        if not 0.0 <= cfg.min_retained_pct <= 100.0:
            raise CombinationSearchError("min_retained_pct must be between 0 and 100")
        if not 1 <= cfg.top_k <= 1000:
            raise CombinationSearchError("top_k must be between 1 and 1000")
        return cfg

    def to_record(self) -> dict[str, Any]:
        """Normalized configuration that (with the input data) determines the run."""
        return {
            **asdict(self),
            "engine_version": ENGINE_VERSION,
            "feature_version": FEATURE_VERSION,
            "pareto_objectives": list(PARETO_OBJECTIVES),
            "ranking_metrics": list(RANKING_METRICS),
            "selection_rules": list(SELECTION_RULES),
            "thresholds": threshold_config(),
        }


# ---------------------------------------------------------------------------
# Search space
# ---------------------------------------------------------------------------


def conjunctions_of_depth(groups: Sequence[str], depth: int) -> list[Conjunction]:
    """Unique conjunctions of ``depth`` predicates using at most one predicate per group.

    Tuples are strictly increasing predicate indices, so A∧B∧C is produced once
    and never as one of its permutations. Same-group combinations are excluded
    before evaluation: they are contradictory (NQ ∧ ES), redundant
    (sequence ≤ 1 ∧ sequence ≤ 3) or bounded ranges, which v1 does not search.
    """
    return [
        combo
        for combo in itertools.combinations(range(len(groups)), depth)
        if len({groups[i] for i in combo}) == depth
    ]


def search_space_report(groups: Sequence[str], max_depth: int) -> list[dict[str, int]]:
    """Candidate counts per depth, computed without enumerating anything.

    The count with one predicate per group is the elementary symmetric
    polynomial of the group sizes.
    """
    sizes = pd.Series(list(groups)).value_counts().to_numpy() if len(groups) else np.array([])
    e = [1] + [0] * max_depth
    for size in sizes:
        for k in range(max_depth, 0, -1):
            e[k] += e[k - 1] * int(size)
    m = len(groups)
    return [
        {
            "depth": depth,
            "theoretical": math.comb(m, depth),
            "after_pruning": e[depth],
            "pruned_same_dimension": math.comb(m, depth) - e[depth],
        }
        for depth in range(1, max_depth + 1)
    ]


# ---------------------------------------------------------------------------
# Vectorized population statistics
# ---------------------------------------------------------------------------


@dataclass
class ConjunctionCounts:
    outcomes: np.ndarray  # (K, len(OUTCOMES)) int64
    net_r: np.ndarray  # (K,) sum of realized R (WIN +target, LOSS -1, other 0)


def count_conjunctions(
    data: EvaluationSet,
    conjunctions: Sequence[Conjunction],
    *,
    cancel_check: Callable[[], bool] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ConjunctionCounts:
    """Outcome counts and net R of every conjunction's population.

    Uses Level 2 bitpacked Boolean masks for L1/L2-cache-efficient evaluation.
    An empty tuple is the unfiltered baseline.
    """
    n_rows = len(data)
    n_conj = len(conjunctions)
    outcomes = np.zeros((n_conj, len(OUTCOMES)), dtype=np.int64)
    net_r = np.zeros(n_conj, dtype=np.float64)
    if n_conj == 0:
        return ConjunctionCounts(outcomes, net_r)

    packed_X = np.packbits(data.X, axis=0)
    outcome_code = data.outcome_code
    realized_r = data.realized_r

    for i, conjunction in enumerate(conjunctions):
        if cancel_check and (i % 5000 == 0) and cancel_check():
            raise CombinationSearchError("Search cancelled by user")

        n_p = len(conjunction)
        if n_p == 0:
            outcomes[i] = np.bincount(outcome_code, minlength=len(OUTCOMES))
            net_r[i] = realized_r.sum()
            continue
        elif n_p == 1:
            m = packed_X[:, conjunction[0]]
        elif n_p == 2:
            m = packed_X[:, conjunction[0]] & packed_X[:, conjunction[1]]
        elif n_p == 3:
            m = packed_X[:, conjunction[0]] & packed_X[:, conjunction[1]] & packed_X[:, conjunction[2]]
        else:
            m = packed_X[:, conjunction[0]].copy()
            for j in conjunction[1:]:
                m &= packed_X[:, j]

        mask = np.unpackbits(m)[:n_rows].view(bool)
        outcomes[i] = np.bincount(outcome_code[mask], minlength=len(OUTCOMES))
        net_r[i] = realized_r[mask].sum()
        completed = i + 1
        if progress_callback and (completed % 5000 == 0 or completed == n_conj):
            progress_callback(completed, n_conj)

    return ConjunctionCounts(outcomes, net_r)


def population_metrics(counts: ConjunctionCounts, baseline_total: int) -> dict[str, np.ndarray]:
    """Descriptive statistics per population, mirroring the Results Explorer formulas.

    decided = wins + losses + break_even; win rate, Wilson CI and expectancy use decided trades
    only (ambiguous / no-exit / invalid / no-data are reported, never counted as
    losses). Undefined values (no decided trades) are NaN.
    """
    o = counts.outcomes
    wins, losses = o[:, WIN], o[:, LOSS]
    be_exits = o[:, BREAK_EVEN] if BREAK_EVEN < o.shape[1] else np.zeros_like(wins)
    total = o.sum(axis=1)
    decided = wins + losses + be_exits
    has_decided = decided > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        win_rate = np.where(has_decided, wins / decided, np.nan)
        expectancy_r = np.where(has_decided, counts.net_r / decided, np.nan)
        decided_pct = np.where(total > 0, decided / total * 100.0, np.nan)
    wilson_low, wilson_high = wilson_interval_arrays(wins, losses + be_exits)
    return {
        "total": total,
        "wins": wins,
        "losses": losses,
        "break_even": be_exits,
        "ambiguous": o[:, AMBIGUOUS],
        "no_exit": o[:, NO_EXIT],
        "invalid_at_entry": o[:, INVALID_AT_ENTRY],
        "no_data": o[:, NO_DATA],
        "decided": decided,
        "decided_pct": decided_pct,
        "win_rate": win_rate,
        "wilson_low": wilson_low,
        "wilson_high": wilson_high,
        "net_r": np.where(has_decided, counts.net_r, np.nan),
        "expectancy_r": expectancy_r,
        "retained_pct": total / baseline_total * 100.0,
    }


def add_baseline_deltas(metrics: dict[str, np.ndarray], baseline: dict[str, Any]) -> None:
    """Deltas against the SAME period's unfiltered baseline (never across periods)."""
    metrics["win_rate_delta_pp"] = (metrics["win_rate"] - baseline["win_rate"]) * 100.0
    metrics["expectancy_delta_r"] = metrics["expectancy_r"] - baseline["expectancy_r"]
    metrics["wilson_low_delta_pp"] = (metrics["wilson_low"] - baseline["wilson_low"]) * 100.0


def baseline_stats(data: EvaluationSet) -> dict[str, Any]:
    """Statistics of a period's whole population (the empty conjunction)."""
    metrics = population_metrics(count_conjunctions(data, [()]), len(data))
    return {name: _scalar(values[0]) for name, values in metrics.items()}


def _scalar(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if math.isnan(value) else float(value)
    return value


# ---------------------------------------------------------------------------
# Eligibility, ranking, Pareto frontier, selection (DISCOVERY only)
# ---------------------------------------------------------------------------


def assess_eligibility(
    conjunctions: Sequence[Conjunction],
    metrics: dict[str, np.ndarray],
    config: SearchConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (eligible, exclusion_reason, redundant_with_index).

    Reasons, first failing wins: min_total, min_decided, min_retained_pct, redundant.
    A conjunction is redundant when dropping one of its predicates leaves exactly
    the same discovery population (the sub-rule is a superset, so equal totals
    mean equal sets); the simpler rule already represents that population.
    """
    total, decided, retained = metrics["total"], metrics["decided"], metrics["retained_pct"]
    reason = np.full(len(conjunctions), None, dtype=object)
    checks = (
        ("min_total", total < config.min_total),
        ("min_decided", decided < config.min_decided),
        ("min_retained_pct", retained < config.min_retained_pct),
    )
    for name, failed in checks:
        reason[failed & (reason == None)] = name  # noqa: E711 - elementwise on object array

    index = {conjunction: i for i, conjunction in enumerate(conjunctions)}
    redundant_with = np.full(len(conjunctions), -1, dtype=np.int64)
    for i, conjunction in enumerate(conjunctions):
        if len(conjunction) < 2:
            continue
        for sub in itertools.combinations(conjunction, len(conjunction) - 1):
            k = index[sub]
            if total[k] == total[i]:
                redundant_with[i] = k
                break
    reason[(redundant_with >= 0) & (reason == None)] = "redundant"  # noqa: E711
    eligible = reason == None  # noqa: E711
    return eligible.astype(bool), reason, redundant_with


def rank_descending(values: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """1 = highest value among eligible candidates, ties broken by canonical order; 0 = not ranked."""
    idx = np.flatnonzero(eligible)
    order = idx[np.lexsort((idx, -values[idx]))]
    ranks = np.zeros(len(values), dtype=np.int64)
    ranks[order] = np.arange(1, len(order) + 1)
    return ranks


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """a dominates b: at least as good on every objective and strictly better on one (maximize)."""
    return bool(np.all(a >= b) and np.any(a > b))


def pareto_front(objectives: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows of an (n, k) objective matrix (all maximized).

    Rows are visited in descending lexicographic order, so any row that
    dominates another is visited first. A dominated row is always dominated by
    some frontier row (dominance is transitive), so each row only needs to be
    compared with the frontier found so far. Identical rows do not dominate each
    other and are all kept.
    """
    n, k = objectives.shape
    on_front = np.zeros(n, dtype=bool)
    if n == 0:
        return on_front
    order = np.lexsort(tuple(-objectives[:, c] for c in reversed(range(k))))
    front = np.empty((0, k), dtype=np.float64)
    for i in order:
        row = objectives[i]
        if len(front) and np.any(np.all(front >= row, axis=1) & np.any(front > row, axis=1)):
            continue
        on_front[i] = True
        front = np.vstack([front, row])
    return on_front


def select_for_confirmation(
    metrics: dict[str, np.ndarray],
    eligible: np.ndarray,
    is_pareto: np.ndarray,
    ranks: dict[str, np.ndarray],
    top_k: int,
) -> np.ndarray:
    """Comma-joined selection reasons per candidate ('' = not selected), from discovery only."""
    reasons: list[list[str]] = [[] for _ in range(len(eligible))]
    for i in np.flatnonzero(is_pareto):
        reasons[i].append("pareto")
    for metric, rule in (("expectancy_r", "top_expectancy"), ("wilson_low", "top_wilson_low"),
                         ("win_rate", "top_win_rate")):
        for i in np.flatnonzero((ranks[metric] >= 1) & (ranks[metric] <= top_k)):
            reasons[i].append(rule)
    # Largest populations among rules whose discovery expectancy is positive.
    positive = eligible & (metrics["expectancy_r"] > 0)
    size_rank = rank_descending(metrics["decided"].astype(np.float64), positive)
    for i in np.flatnonzero((size_rank >= 1) & (size_rank <= top_k)):
        reasons[i].append("top_decided_positive")
    return np.array([",".join(r) for r in reasons], dtype=object)


@dataclass
class DiscoveryResult:
    conjunctions: list[Conjunction]
    metrics: dict[str, np.ndarray]
    baseline: dict[str, Any]
    eligible: np.ndarray
    exclusion_reason: np.ndarray
    redundant_with: np.ndarray
    ranks: dict[str, np.ndarray]
    is_pareto: np.ndarray
    selection: np.ndarray  # comma-joined reasons, '' when not selected
    timings: dict[str, float] = field(default_factory=dict)
    counts_by_depth: dict[int, int] = field(default_factory=dict)

    @property
    def selected(self) -> np.ndarray:
        return np.flatnonzero(self.selection != "")


def search_discovery(
    discovery: EvaluationSet,
    groups: Sequence[str],
    config: SearchConfig,
    progress: Progress | None = None,
) -> DiscoveryResult:
    """Evaluate every conjunction on DISCOVERY and choose what confirmation will test.

    Receives the discovery rows and nothing else, so no confirmation value can
    influence metrics, eligibility, ranking, the Pareto frontier or selection.
    """
    say = progress or (lambda _msg: None)
    cancel_check = getattr(progress, "cancel_check", None)
    work_callback = getattr(progress, "work_callback", None)
    conjunctions: list[Conjunction] = []
    outcome_blocks: list[np.ndarray] = []
    net_blocks: list[np.ndarray] = []
    timings: dict[str, float] = {}
    counts_by_depth: dict[int, int] = {}
    for depth in range(1, config.max_depth + 1):
        if cancel_check and cancel_check():
            raise CombinationSearchError("Search cancelled by user")
        started = time.perf_counter()
        batch = conjunctions_of_depth(groups, depth)
        counts = count_conjunctions(
            discovery,
            batch,
            cancel_check=cancel_check,
            progress_callback=(
                (lambda completed, total, active_depth=depth: work_callback(active_depth, completed, total))
                if work_callback
                else None
            ),
        )
        timings[f"depth_{depth}_seconds"] = time.perf_counter() - started
        counts_by_depth[depth] = len(batch)
        say(f"  depth {depth}: {len(batch):,} candidates evaluated in {timings[f'depth_{depth}_seconds']:.2f}s")
        conjunctions.extend(batch)
        outcome_blocks.append(counts.outcomes)
        net_blocks.append(counts.net_r)

    if cancel_check and cancel_check():
        raise CombinationSearchError("Search cancelled by user")

    say("Ranking eligible candidates and constructing Pareto frontier...")
    started = time.perf_counter()
    counts = ConjunctionCounts(np.vstack(outcome_blocks), np.concatenate(net_blocks))
    baseline = baseline_stats(discovery)
    metrics = population_metrics(counts, len(discovery))
    add_baseline_deltas(metrics, baseline)
    eligible, reason, redundant_with = assess_eligibility(conjunctions, metrics, config)
    ranks = {metric: rank_descending(metrics[metric].astype(np.float64), eligible) for metric in RANKING_METRICS}
    eligible_idx = np.flatnonzero(eligible)
    objectives = np.column_stack([metrics[name][eligible_idx].astype(np.float64) for name in PARETO_OBJECTIVES])
    is_pareto = np.zeros(len(conjunctions), dtype=bool)
    is_pareto[eligible_idx[pareto_front(objectives)]] = True
    selection = select_for_confirmation(metrics, eligible, is_pareto, ranks, config.top_k)
    timings["ranking_seconds"] = time.perf_counter() - started
    return DiscoveryResult(
        conjunctions=conjunctions,
        metrics=metrics,
        baseline=baseline,
        eligible=eligible,
        exclusion_reason=reason,
        redundant_with=redundant_with,
        ranks=ranks,
        is_pareto=is_pareto,
        selection=selection,
        timings=timings,
        counts_by_depth=counts_by_depth,
    )


def confirm_candidates(
    confirmation: EvaluationSet, conjunctions: Sequence[Conjunction]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Evaluate already-frozen rules on the CONFIRMATION period (and its own baseline)."""
    baseline = baseline_stats(confirmation)
    metrics = population_metrics(count_conjunctions(confirmation, conjunctions), len(confirmation))
    add_baseline_deltas(metrics, baseline)
    return metrics, baseline


# ---------------------------------------------------------------------------
# Planning (shared by --check, the API estimate and a real run)
# ---------------------------------------------------------------------------


@dataclass
class SearchPlan:
    config: SearchConfig
    population: ResearchPopulation
    split: PeriodSplit
    predicates: list[Predicate]
    matrix: np.ndarray  # (N, M) bool over all population rows
    generated_predicates: int
    dropped_predicates: list[dict[str, Any]]
    search_space: list[dict[str, int]]
    timings: dict[str, float]

    @property
    def groups(self) -> list[str]:
        return [p.group for p in self.predicates]

    @property
    def total_candidates(self) -> int:
        return sum(row["after_pruning"] for row in self.search_space)

    @property
    def warnings(self) -> list[str]:
        out = []
        if self.total_candidates > SEARCH_SPACE_LIMIT:
            out.append(
                f"{self.total_candidates:,} candidates exceed the hard limit of {SEARCH_SPACE_LIMIT:,}; "
                "the run is refused. Check the threshold configuration."
            )
        elif self.total_candidates > SEARCH_SPACE_WARNING:
            out.append(f"Large search space: {self.total_candidates:,} candidates (warning above {SEARCH_SPACE_WARNING:,}).")
        if self.population.rows_without_features:
            out.append(
                f"{self.population.rows_without_features:,} setups have no {FEATURE_VERSION} feature row; "
                "numeric predicates are FALSE for them."
            )
        return out

    def discovery_set(self) -> EvaluationSet:
        return evaluation_set(self.population, self.matrix, self.split.discovery, "discovery")

    def confirmation_set(self) -> EvaluationSet:
        return evaluation_set(self.population, self.matrix, self.split.confirmation, "confirmation")

    def report(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "config": asdict(cfg),
            "engine_version": ENGINE_VERSION,
            "feature_version": FEATURE_VERSION,
            "loaded_setups": len(self.population),
            "split": self.split.describe(),
            "predicate_count": len(self.predicates),
            "generated_predicates": self.generated_predicates,
            "dropped_predicates": self.dropped_predicates,
            "dimension_groups": len(set(self.groups)),
            "search_space": self.search_space,
            "total_candidates": self.total_candidates,
            "constraints": {
                "min_total": cfg.min_total,
                "min_decided": cfg.min_decided,
                "min_retained_pct": cfg.min_retained_pct,
            },
            "matrix": {
                "rows": int(self.matrix.shape[0]),
                "columns": int(self.matrix.shape[1]),
                "bytes": int(self.matrix.nbytes),
            },
            "timings": self.timings,
            "warnings": self.warnings,
        }


def plan_search(con: duckdb.DuckDBPyConnection, config: SearchConfig) -> SearchPlan:
    """Load the population, split it, freeze predicates from discovery and size the search."""
    cfg = config.validated()
    started = time.perf_counter()
    population = load_population(
        con,
        cfg.target_r,
        cfg.execution_model_version,
        cfg.resolution,
    )
    require_current_features(con)
    load_seconds = time.perf_counter() - started

    split = split_population(population, cfg.discovery_end)
    started = time.perf_counter()
    discovery_numeric = {name: values[split.discovery] for name, values in population.numeric.items()}
    drafts = generate_predicate_drafts(discovery_numeric)
    raw_matrix = evaluate_predicate_matrix(con, population, drafts)
    predicates, matrix, dropped = finalize_predicates(drafts, raw_matrix, split.discovery)
    matrix_seconds = time.perf_counter() - started
    return SearchPlan(
        config=cfg,
        population=population,
        split=split,
        predicates=predicates,
        matrix=matrix,
        generated_predicates=len(drafts),
        dropped_predicates=dropped,
        search_space=search_space_report([p.group for p in predicates], cfg.max_depth),
        timings={"load_seconds": load_seconds, "matrix_seconds": matrix_seconds},
    )


# ---------------------------------------------------------------------------
# Identifiers
# ---------------------------------------------------------------------------


def _sha256(payload: Any) -> str:
    text = payload if isinstance(payload, str) else json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def predicate_config_hash(predicates: Sequence[Predicate]) -> str:
    return _sha256([[p.predicate_id, p.field, p.operator, p.value, p.group, p.source] for p in predicates])[:16]


def data_fingerprint(plan: SearchPlan) -> str:
    """Hash of every input array the search reads (ids, dates, outcomes, R, matrix)."""
    digest = hashlib.sha256()
    pop = plan.population
    digest.update("\x1f".join(pop.setup_ids.tolist()).encode("utf-8"))
    for array in (pop.session_dates.astype("int64"), pop.outcome_code, pop.realized_r, np.packbits(plan.matrix, axis=0)):
        digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()[:16]


def compute_run_id(plan: SearchPlan) -> str:
    """Stable id: identical configuration + identical inputs -> identical run_id."""
    payload = {
        "config": plan.config.to_record(),
        "predicates": predicate_config_hash(plan.predicates),
        "data": data_fingerprint(plan),
    }
    return "CR-" + _sha256(payload)[:12]


def period_filters(discovery_end: str | Any, confirmation_start: str | Any) -> dict[str, list[dict[str, Any]]]:
    """Results Explorer filters that reproduce each period of a run exactly.

    Appending one of these to a candidate's filters gives the Explorer the
    candidate's discovery or confirmation population (the split rule itself).
    """
    end = parse_date(discovery_end, "discovery_end").isoformat()
    start = parse_date(confirmation_start, "confirmation_start").isoformat()
    return {
        "all": [],
        "discovery": [{"field": "session_date", "operator": "<=", "value": end}],
        "confirmation": [{"field": "session_date", "operator": ">=", "value": start}],
    }


def candidate_identity(predicates: Sequence[Predicate]) -> tuple[str, str]:
    """(candidate_id, filter_id). Both hash the Results Explorer's normalized filter spec,
    so filter_id equals the Filter ID the Explorer shows when the rule is loaded."""
    filters = [ValidatedFilter(p.field, p.operator, p.value) for p in predicates]
    return "C" + _sha256(normalized_filter_payload(filters))[:12], build_filter_id(filters)


# ---------------------------------------------------------------------------
# Full run
# ---------------------------------------------------------------------------


def build_results_frame(
    run_id: str,
    predicates: Sequence[Predicate],
    discovery: DiscoveryResult,
    confirmation_metrics: dict[str, np.ndarray],
    confirmation_baseline: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """One row per evaluated candidate (eligible or not) for combination_results."""
    k = len(discovery.conjunctions)
    ids, filter_ids, specs, descriptions, predicate_ids = [], [], [], [], []
    for conjunction in discovery.conjunctions:
        preds = [predicates[j] for j in conjunction]
        candidate_id, filter_id = candidate_identity(preds)
        ids.append(candidate_id)
        filter_ids.append(filter_id)
        specs.append(json.dumps([p.spec() for p in preds], separators=(",", ":")))
        descriptions.append(" AND ".join(p.label for p in preds))
        predicate_ids.append(",".join(p.predicate_id for p in preds))

    selected = discovery.selected
    evaluated = np.zeros(k, dtype=bool)
    evaluated[selected] = True

    # Parent-rule comparison is not computed in this edition: every candidate is stored without a parent.
    parent_ids: list[str | None] = [None] * k
    parent_descs: list[str | None] = [None] * k

    frame: dict[str, Any] = {
        "run_id": run_id,
        "candidate_id": ids,
        "filter_id": filter_ids,
        "depth": [len(c) for c in discovery.conjunctions],
        "predicate_ids": predicate_ids,
        "predicate_spec_json": specs,
        "filter_description": descriptions,
        "eligible": discovery.eligible,
        "exclusion_reason": discovery.exclusion_reason,
        "redundant_with": [ids[j] if j >= 0 else None for j in discovery.redundant_with],
        "is_pareto": discovery.is_pareto,
        "rank_expectancy": discovery.ranks["expectancy_r"],
        "rank_wilson_low": discovery.ranks["wilson_low"],
        "rank_win_rate": discovery.ranks["win_rate"],
        "rank_decided": discovery.ranks["decided"],
        "selection_reasons": [s or None for s in discovery.selection],
        "confirmation_evaluated": evaluated,
    }
    for name in PERIOD_METRICS:
        frame[f"discovery_{name}"] = discovery.metrics[name].astype(np.float64)
        column = np.full(k, np.nan)
        column[selected] = confirmation_metrics[name]
        frame[f"confirmation_{name}"] = column
    frame["confirmation_minus_discovery_win_rate_pp"] = (
        frame["confirmation_win_rate"] - frame["discovery_win_rate"]
    ) * 100.0
    frame["confirmation_minus_discovery_expectancy_r"] = (
        frame["confirmation_expectancy_r"] - frame["discovery_expectancy_r"]
    )
    frame["parent_candidate_id"] = parent_ids
    frame["parent_filter_description"] = parent_descs
    return pd.DataFrame(frame)


def run_search(
    con: duckdb.DuckDBPyConnection,
    config: SearchConfig,
    *,
    persist: bool = True,
    force: bool = False,
    progress: Progress | None = None,
    plan: SearchPlan | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Plan, search discovery, confirm the selected rules and (optionally) store the run."""
    from src.research import combination_store as store

    say = progress or (lambda _msg: None)
    if cancel_check is not None:
        try:
            setattr(say, "cancel_check", cancel_check)
        except Exception:
            pass
    run_started = time.perf_counter()
    if cancel_check and cancel_check():
        raise CombinationSearchError("Search cancelled by user")
    plan = plan or plan_search(con, config)
    cfg = plan.config
    if plan.total_candidates > SEARCH_SPACE_LIMIT:
        raise CombinationSearchError(plan.warnings[0])

    run_id = compute_run_id(plan)
    if persist:
        store.init_combination_tables(con)
        if store.run_exists(con, run_id) and not force:
            say(f"Identical run already stored: {run_id} (use --force to recompute and replace it).")
            return {**store.get_run(con, run_id), "already_existed": True}

    say("Searching discovery...")
    discovery = search_discovery(plan.discovery_set(), plan.groups, cfg, say)
    say(f"Eligible candidates: {int(discovery.eligible.sum()):,}")
    say(f"Pareto candidates: {int(discovery.is_pareto.sum()):,}")

    if cancel_check and cancel_check():
        raise CombinationSearchError("Search cancelled by user")

    started = time.perf_counter()
    selected = discovery.selected
    say(f"Evaluating confirmation candidates: {len(selected):,}")
    confirmation_metrics, confirmation_baseline = confirm_candidates(
        plan.confirmation_set(), [discovery.conjunctions[i] for i in selected]
    )
    confirmation_seconds = time.perf_counter() - started
    say(f"Confirmation candidates: {len(selected):,} evaluated in {confirmation_seconds:.2f}s")

    if cancel_check and cancel_check():
        raise CombinationSearchError("Search cancelled by user")

    say("Preparing persisted research results...")
    started = time.perf_counter()
    results = build_results_frame(run_id, plan.predicates, discovery, confirmation_metrics, confirmation_baseline)
    frame_seconds = time.perf_counter() - started

    reasons = pd.Series(discovery.exclusion_reason).value_counts().to_dict()
    timings = {
        **plan.timings,
        **discovery.timings,
        "confirmation_seconds": confirmation_seconds,
        "results_frame_seconds": frame_seconds,
    }
    run = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc),
        "engine_version": ENGINE_VERSION,
        "feature_version": FEATURE_VERSION,
        "target_r": cfg.target_r,
        "execution_model_version": cfg.execution_model_version,
        "resolution": cfg.resolution,
        **{k: v for k, v in plan.split.describe().items() if not k.endswith("_pct")},
        "max_depth": cfg.max_depth,
        "min_total": cfg.min_total,
        "min_decided": cfg.min_decided,
        "min_retained_pct": cfg.min_retained_pct,
        "top_k": cfg.top_k,
        "pareto_objectives": ",".join(PARETO_OBJECTIVES),
        "ranking_metrics": ",".join(RANKING_METRICS),
        "predicate_count": len(plan.predicates),
        "predicate_config_hash": predicate_config_hash(plan.predicates),
        "data_fingerprint": data_fingerprint(plan),
        "candidates_evaluated": len(discovery.conjunctions),
        "eligible_candidates": int(discovery.eligible.sum()),
        "pareto_candidates": int(discovery.is_pareto.sum()),
        "confirmation_candidates": int(len(selected)),
        "discovery_baseline_json": json.dumps(discovery.baseline),
        "confirmation_baseline_json": json.dumps(confirmation_baseline),
        "search_space_json": json.dumps({
            "by_depth": plan.search_space,
            "evaluated_by_depth": discovery.counts_by_depth,
            "exclusions": {str(k): int(v) for k, v in reasons.items()},
            "generated_predicates": plan.generated_predicates,
            "dimension_groups": len(set(plan.groups)),
            "matrix": plan.report()["matrix"],
        }),
        "config_json": json.dumps(cfg.to_record(), default=str),
        "dropped_predicates_json": json.dumps(plan.dropped_predicates, default=str),
        "backend": cfg.backend,
    }
    if persist:
        say("Persisting research run...")
        run["runtime_seconds"] = time.perf_counter() - run_started
        run["timings_json"] = json.dumps(timings)
        started = time.perf_counter()
        store.save_run(con, run, store.predicates_frame(run_id, plan.predicates, plan.split.discovery_count),
                       results, replace=force)
        timings["store_seconds"] = time.perf_counter() - started
    run["runtime_seconds"] = time.perf_counter() - run_started
    run["timings_json"] = json.dumps(timings)
    say(f"Runtime: {run['runtime_seconds']:.2f}s")
    return {
        **run,
        "created_at": run["created_at"].isoformat(),
        "discovery_baseline": discovery.baseline,
        "confirmation_baseline": confirmation_baseline,
        "timings": timings,
        "exclusions": {str(k): int(v) for k, v in reasons.items()},
        "results": results,
        "discovery": discovery,
        "already_existed": False,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


_ASCII_FALLBACK = str.maketrans({"≥": ">=", "≤": "<=", "→": "->", "–": "-", "∧": "AND"})


def console(message: str) -> None:
    """print() that degrades registry labels to ASCII on consoles that cannot encode them."""
    try:
        print(message)
    except UnicodeEncodeError:
        print(message.translate(_ASCII_FALLBACK).encode("ascii", "replace").decode("ascii"))


def _print_plan(plan: SearchPlan, say: Progress) -> None:
    report = plan.report()
    cfg, split = plan.config, report["split"]
    say(f"=== Combination Search ({ENGINE_VERSION}, features {FEATURE_VERSION}) ===")
    say(f"Target: +{cfg.target_r:g}R | execution model {cfg.execution_model_version} | resolution {cfg.resolution}")
    say(f"Loaded setups: {report['loaded_setups']:,}")
    say(f"Discovery:    {split['discovery_setups']:>6,} ({split['discovery_pct']:.1f}%)  "
        f"{split['discovery_start']} .. {split['discovery_end']}")
    say(f"Confirmation: {split['confirmation_setups']:>6,} ({split['confirmation_pct']:.1f}%)  "
        f"{split['confirmation_start']} .. {split['confirmation_end']}")
    say(f"Candidate predicates: {report['predicate_count']} "
        f"(generated {report['generated_predicates']}, dropped {len(report['dropped_predicates'])}; "
        f"{report['dimension_groups']} dimension groups)")
    for d in report["dropped_predicates"]:
        say(f"  dropped {d['label']}: {d['reason']}")
    say(f"Predicate matrix: {report['matrix']['rows']:,} x {report['matrix']['columns']} "
        f"({report['matrix']['bytes'] / 1024:.0f} KiB)")
    say("Search space (at most one predicate per dimension group):")
    for row in report["search_space"]:
        say(f"  depth {row['depth']}: theoretical {row['theoretical']:,} -> {row['after_pruning']:,} "
            f"after pruning ({row['pruned_same_dimension']:,} same-dimension combinations removed)")
    say(f"  total candidates: {report['total_candidates']:,}")
    c = report["constraints"]
    say(f"Minimum sample constraints (discovery): total >= {c['min_total']}, decided >= {c['min_decided']}, "
        f"retained >= {c['min_retained_pct']:g}%")
    for warning in report["warnings"]:
        say(f"WARNING: {warning}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Search combinations of setup predicates against stored fixed-R results")
    add_cli_arguments(parser)
    return run_cli(parser.parse_args(argv))


def add_cli_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--target-r", type=float, default=2.0)
    parser.add_argument("--execution-model-version", default="v1")
    parser.add_argument("--resolution", choices=["1m", "1s"], default="1m")
    parser.add_argument("--discovery-end", default=DEFAULT_DISCOVERY_END, help="YYYY-MM-DD (inclusive)")
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--min-total", type=int, default=DEFAULT_MIN_TOTAL)
    parser.add_argument("--min-decided", type=int, default=DEFAULT_MIN_DECIDED)
    parser.add_argument("--min-retained-pct", type=float, default=DEFAULT_MIN_RETAINED_PCT)
    parser.add_argument("--top-k-confirmation", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--backend", choices=["auto", "cpu", "gpu"], default="auto")
    parser.add_argument("--check", action="store_true", help="Report the planned search; evaluate and write nothing")
    parser.add_argument("--force", action="store_true", help="Recompute and replace an identical stored run")
    parser.add_argument("--db-path", default=None)


def run_cli(args: argparse.Namespace) -> int:
    from src.research_db import DEFAULT_DB_PATH, init_research_db

    config = SearchConfig(
        target_r=args.target_r,
        execution_model_version=args.execution_model_version,
        resolution=args.resolution,
        discovery_end=args.discovery_end,
        max_depth=args.max_depth,
        min_total=args.min_total,
        min_decided=args.min_decided,
        min_retained_pct=args.min_retained_pct,
        top_k=args.top_k_confirmation,
        backend=args.backend,
    )
    con = init_research_db(Path(args.db_path) if args.db_path else DEFAULT_DB_PATH)
    try:
        plan = plan_search(con, config)
        _print_plan(plan, console)
        if args.check:
            console("--check: nothing was evaluated or written.")
            return 0
        result = run_search(con, config, force=args.force, progress=console, plan=plan)
        if not result.get("already_existed"):
            console(f"Stored run {result['run_id']} "
                  f"({result['candidates_evaluated']:,} evaluated, {result['eligible_candidates']:,} eligible, "
                  f"{result['pareto_candidates']:,} Pareto, {result['confirmation_candidates']:,} confirmed)")
        return 0
    except CombinationSearchError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        con.close()


if __name__ == "__main__":
    sys.exit(main())
