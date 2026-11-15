"""Research V2 engine: joint search over SetupDefinition x RiskPolicy x Direction, staged, frozen, confirmed.

::

    A  predicate masks (once) -> Apriori setup search -> unique masks            (research_v2_search)
    B  coarse Prop screening of every unique setup x risk policy x direction on a small, evenly spaced sample of
       DISCOVERY starts                                                          (compute filter, not a verdict)
    C  broad retention: drop only COMBINATIONS CLEARLY dominated on Pass% / Fail%  (not a raw pass-rate cut)
    D  survivors re-run on ALL eligible DISCOVERY starts
    E  FREEZE: (setup, risk policy, direction) triples are fixed and hashed BEFORE confirmation exists
    F  frozen candidates evaluated ONCE on ALL eligible CONFIRMATION starts

Nothing re-runs signal generation, feature builds, or replay: opportunities come from the stored stream, outcomes
from the stored replay tables of the chosen direction (``load_prop_trades``), and every account simulation is the
existing Prop simulator (``simulate_prop_start_paths``: size_position, slipped_trade_dollars, PropAccountState,
daily-loss lockout) -- there is no second simulator and no research-specific sizing.

What is computed ONCE and reused: the 22 predicate masks; each setup's matched opportunity set; the trade book of
each direction; each setup's trade subset per direction (shared by every risk policy); the start universe of each
period.  Risk changes sizing and account state but never which setups match; Original and Reverse share the setup
masks, the opportunity order and the start windows -- only the stored execution outcome differs.

Exploratory historical research: many combinations are tried, so top-ranked rows partly reflect selection, and the
confirmation period has been inspected within this project (it is not a pristine untouched test set).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import duckdb
import numpy as np

from src.perf import modes
from src.perf.accounts import PATH_ID_INDEX, AccountEvaluator
from src.replay.fees import FeeProfile, get_fee_profile
from src.replay.results import ReplayCoverageMissingError
from src.research import research_v2_predicates as registry
from src.research.path_simulator import (
    EVALUATION_WINDOW_DAYS,
    build_window_universe,
    market_data_session_coverage,
    subsample_start_dates,
)
from src.research.prop_simulator import (
    PROP_SIMULATOR_VERSION,
    PropPathResult,
    PropRuleBook,
    PropTrade,
    PropTradeBook,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PASSED,
    aggregate_prop_results,
    load_prop_trades,
    simulate_prop_start_paths,
)
from src.research.research_v2_config import (
    DIRECTION_LABELS,
    ENGINE_VERSION,
    MAX_SETUP_RISK_DIRECTION_PAIRS,
    NOT_PROOF_NOTICE,
    RUN_TYPE,
    ResearchV2Config,
    ResearchV2ConfigError,
)
from src.research.research_v2_search import (
    MaskUniverse,
    SearchOutcome,
    SetupCandidate,
    bool_from_bits,
    build_mask_universe,
    search_setups,
    setup_label,
)
from src.research.risk_policies import RiskPolicyDefinition

Progress = Callable[[str, str, float, int, int], None]      # (stage, message, stage_fraction, done, total)

STAGES = (
    ("masks", "Building predicate masks"),
    ("replay", "Loading stored replay outcomes"),
    ("setups", "Generating setup combinations"),
    ("screening", "Screening setup + risk + direction"),
    ("retention", "Selecting screening survivors"),
    ("discovery", "Full discovery evaluation"),
    ("freeze", "Freezing candidates"),
    ("confirmation", "Confirmation evaluation"),
    ("finalize", "Finalizing results"),
)
STAGE_LABELS = dict(STAGES)
# Share of the progress bar each stage owns (screening and the two full evaluations dominate the compute).
STAGE_WEIGHTS = {"masks": 0.02, "replay": 0.03, "setups": 0.01, "screening": 0.50, "retention": 0.01,
                 "discovery": 0.28, "freeze": 0.0, "confirmation": 0.13, "finalize": 0.02}


class ResearchV2Cancelled(RuntimeError):
    """The run was cancelled; nothing is persisted."""


class ResearchV2CoverageError(ValueError):
    """A requested direction has no stored replay results: explicit, never a fallback, never synthesised."""

    def __init__(self, message: str, coverage: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.coverage = dict(coverage)


class ResearchV2RunExists(ValueError):
    def __init__(self, run_id: str) -> None:
        super().__init__(f"Research V2 run {run_id} already exists (same configuration over the same data)")
        self.run_id = run_id


# ---------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def result_identity(run_id: str, setup_definition_id: str, risk_policy_id: str, direction: str) -> str:
    """Deterministic result id from the run, the canonical setup, the canonical risk policy and the direction.

    Display names never enter it.
    """
    digest = hashlib.sha256(_stable_json([run_id, setup_definition_id, risk_policy_id, direction]).encode("utf-8")).hexdigest()
    return "RV2R-" + digest[:16]


@dataclass(frozen=True)
class Candidate:
    """A frozen research candidate: setup + risk policy + direction.  Immutable once created."""

    result_id: str
    setup_index: int
    setup_definition_id: str
    predicate_ids: tuple[str, ...]
    aliases: tuple[tuple[str, ...], ...]
    risk_policy_id: str
    direction: str

    def key(self) -> tuple[str, str, str]:
        return (self.setup_definition_id, self.risk_policy_id, self.direction)


def freeze_hash(candidates: Sequence[Candidate]) -> str:
    """SHA-256 of the ordered (setup, risk policy, direction) triples: the frozen object, before confirmation exists."""
    payload = [[c.result_id, c.setup_definition_id, list(c.predicate_ids), c.risk_policy_id, c.direction] for c in candidates]
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Shared evaluation state (also what pool workers load)
# ---------------------------------------------------------------------------


@dataclass
class SharedState:
    """Everything an evaluation task needs; picklable so pool workers can load it once."""

    n: int
    trades: dict[str, list[PropTrade]]                 # direction -> master trades, sorted (order_ts, setup_id)
    trade_opportunity_index: dict[str, np.ndarray]     # direction -> position of each trade in the opportunity stream
    rulebook: PropRuleBook
    policies: dict[str, dict[str, Any]]                # risk policy id -> RiskPolicyDefinition.to_dict()-like spec
    fee_profile: str
    one_trade_per_session: bool
    starts: dict[str, list[date]]                      # screening / discovery / confirmation
    _cache: dict[str, Any] = field(default_factory=dict, repr=False)
    fast_accounts: bool = False                        # BACKTEST_PERF_MODE=fast|parallel when the run started; pool workers inherit it

    def runtime_policy(self, risk_policy_id: str):
        cached = self._cache.get(("policy", risk_policy_id))
        if cached is None:
            spec = self.policies[risk_policy_id]
            definition = RiskPolicyDefinition.build(
                name=spec["name"], type=spec["type"], parameters=spec["parameters"], provenance={"kind": "research_v2_grid"})
            cached = definition.runtime()
            self._cache[("policy", risk_policy_id)] = cached
        return cached

    def fees(self) -> FeeProfile:
        return get_fee_profile(self.fee_profile)

    def evaluator(self) -> AccountEvaluator | None:
        """The exact-parity account evaluator of this run, or ``None`` for the reference path (the default)."""
        if not self.fast_accounts:
            return None
        cached = self._cache.get(("evaluator",))
        if cached is None:
            cached = self._cache[("evaluator",)] = AccountEvaluator(self.fees(), settings=modes.PerfSettings(mode=modes.MODE_FAST))
        return cached

    def book(self, direction: str, bits: int) -> PropTradeBook:
        """This setup's trades under ``direction`` (its opportunities that have a stored outcome), chronologically."""
        key = ("book", direction, bits)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        mask = bool_from_bits(bits, self.n)
        keep = mask[self.trade_opportunity_index[direction]]
        master = self.trades[direction]
        book = PropTradeBook.from_sorted([master[i] for i in np.flatnonzero(keep)])
        self._cache[key] = book
        return book

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_cache"] = {}
        return state


def _simulate(shared: SharedState, book: PropTradeBook, starts: Sequence[date], risk_policy_id: str) -> list[PropPathResult]:
    fast = shared.evaluator()
    if fast is not None:
        return fast.simulate_starts(
            book, starts, shared.rulebook, shared.runtime_policy(risk_policy_id),
            one_trade_per_session=shared.one_trade_per_session, path_ids=PATH_ID_INDEX)
    return simulate_prop_start_paths(
        book, starts, shared.rulebook, shared.runtime_policy(risk_policy_id), shared.fees(),
        one_trade_per_session=shared.one_trade_per_session,
        record_curves=False,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def screening_counts(results: Sequence[PropPathResult]) -> tuple[int, int, int, int]:
    """(evaluations, passed, failed, expired) -- all a screening stage needs."""
    passed = failed = expired = 0
    for result in results:
        if result.outcome == STATUS_PASSED:
            passed += 1
        elif result.outcome == STATUS_FAILED:
            failed += 1
        else:
            expired += 1
    return len(results), passed, failed, expired


def _round(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    number = float(value)
    return round(number, digits) if math.isfinite(number) else None


def prop_metrics(results: Sequence[PropPathResult], shared: SharedState, risk_policy_id: str, support: int) -> dict[str, Any]:
    """The multi-objective result fields of one (setup, risk, direction) over one period, from the Prop summary.

    Descriptive frequencies over overlapping historical windows: not probabilities, and no single "best" objective.
    """
    summary = aggregate_prop_results(results, shared.rulebook, shared.runtime_policy(risk_policy_id))
    n = int(summary.get("evaluations", 0))
    if n == 0:
        return {"evaluations": 0, "support": support}
    counts, pct = summary["counts"], summary["pct"]
    attempts = int(summary["trade_layers"]["attempts"])
    zero_contracts = int(summary["trade_layers"]["skipped_zero_contracts"])
    balance = summary["terminal_balance_distribution"]["stats"]
    passed, failed = counts[STATUS_PASSED], counts[STATUS_FAILED]
    return {
        "evaluations": n, "support": support,
        "passed": passed, "failed": failed, "expired": counts[STATUS_EXPIRED],
        "pass_pct": pct[STATUS_PASSED], "fail_pct": pct[STATUS_FAILED], "expire_pct": pct[STATUS_EXPIRED],
        "pass_fail_ratio": _round(passed / failed, 3) if failed else None,
        "median_days_to_pass": summary["pass_days"]["median"], "passes": summary["pass_days"]["n"],
        "median_trades_to_pass": summary["trades_to_pass_median"],
        "median_terminal_pnl": summary["terminal_pnl"]["median"], "mean_terminal_pnl": summary["terminal_pnl"]["mean"],
        "median_max_drawdown_usd": summary["max_drawdown_usd"]["median"],
        "p90_max_drawdown_usd": summary["max_drawdown_usd"]["p90"],
        "dll_lockout_pct": summary["dll"]["pct_paths_with_lockout"], "dll_total_lockouts": summary["dll"]["total_lockouts"],
        "zero_contract_skips": zero_contracts, "attempts": attempts,
        "zero_contract_rate_pct": round(zero_contracts / (attempts + zero_contracts) * 100.0, 2) if attempts + zero_contracts else None,
        "mean_ending_balance": _round(balance.get("mean"), 2), "ending_balance_skew": _round(balance.get("skewness"), 3),
        "floor_risk_usage_pct": summary["risk"]["pct_trades_at_floor"], "median_risk_usd": summary["risk"]["median"],
        "trades_taken": int(summary["trade_layers"]["taken"]),
        "trading_policy_skips": int(summary["trade_layers"]["skipped_trading_policy"]),
        "zero_trade_windows": summary["zero_trade_windows"],
    }


# ---------------------------------------------------------------------------
# Evaluation tasks (module level: picklable, identical serial or in a pool)
# ---------------------------------------------------------------------------

_SHARED: SharedState | None = None


def _init_worker(path: str) -> None:
    global _SHARED
    with open(path, "rb") as handle:
        _SHARED = pickle.load(handle)


def _task_screen(shared: SharedState, task: tuple[int, int, Sequence[str], Sequence[str]]) -> list[tuple[int, str, str, int, int, int, int]]:
    """Screen one setup under every (direction, risk policy): the setup's trade subset is cut once per direction."""
    setup_index, bits, directions, policy_ids = task
    rows = []
    starts = shared.starts["screening"]
    for direction in directions:
        book = shared.book(direction, bits)
        for policy_id in policy_ids:
            n, passed, failed, expired = screening_counts(_simulate(shared, book, starts, policy_id))
            rows.append((setup_index, direction, policy_id, n, passed, failed, expired))
    return rows


def _task_full(shared: SharedState, task: tuple[int, int, str, Sequence[str], str, int]) -> list[tuple[str, str, dict[str, Any]]]:
    """Full metrics of one setup under one direction for several risk policies over one whole period."""
    setup_index, bits, direction, policy_ids, period, support = task
    book = shared.book(direction, bits)
    starts = shared.starts[period]
    return [(direction, policy_id, prop_metrics(_simulate(shared, book, starts, policy_id), shared, policy_id, support))
            for policy_id in policy_ids]


_TASKS = {"screen": _task_screen, "full": _task_full}


def _run_task(name: str, task: Any) -> Any:
    assert _SHARED is not None
    return _TASKS[name](_SHARED, task)


class Evaluator:
    """Runs tasks serially or on a process pool; results are returned in task order, so both are identical."""

    def __init__(self, shared: SharedState, workers: int = 1) -> None:
        self.shared = shared
        self.workers = max(1, int(workers))
        self._pool = None
        self._tmp: str | None = None

    def __enter__(self) -> "Evaluator":
        global _SHARED
        _SHARED = self.shared
        if self.workers > 1 and modes.current().parallel:
            # Explicit opt-in to resource-governed parallelism: the requested workers are capped by the resource profile and
            # taken from the budget shared with every other heavy study (the pool itself stays a fixed size; no live throttling).
            from src.perf.resources import ResourceController, PsutilSampler, capacity, get_profile
            controller = ResourceController(get_profile(modes.current().profile), PsutilSampler(), requested_workers=self.workers)
            self._lease = capacity().acquire("research-v2", "Research V2", controller.max_workers,
                                             profile=controller.profile, budget=controller.max_workers)
            self.workers = max(1, min(self.workers, self._lease.workers))
        if self.workers > 1:
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            handle, self._tmp = tempfile.mkstemp(prefix="research_v2_", suffix=".pkl")
            with os.fdopen(handle, "wb") as out:
                pickle.dump(self.shared, out, protocol=pickle.HIGHEST_PROTOCOL)
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers, mp_context=multiprocessing.get_context("spawn"),
                initializer=_init_worker, initargs=(self._tmp,),
            )
        return self

    def __exit__(self, *exc: object) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
        lease = getattr(self, "_lease", None)
        if lease is not None:
            lease.release()
        if self._tmp:
            try:
                Path(self._tmp).unlink()
            except OSError:
                pass

    def map(
        self, name: str, tasks: Sequence[Any], *, on_done: Callable[[int, int], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> list[Any]:
        total = len(tasks)
        results: list[Any] = [None] * total
        if self._pool is None:
            for i, task in enumerate(tasks):
                if cancel_check is not None and cancel_check():
                    raise ResearchV2Cancelled("Research V2 run cancelled")
                results[i] = _TASKS[name](self.shared, task)
                if on_done is not None:
                    on_done(i + 1, total)
            return results
        from concurrent.futures import FIRST_COMPLETED, wait

        pending = {}
        done_count = 0
        iterator = iter(enumerate(tasks))
        window = self.workers * 3                      # bounded in-flight work keeps cancellation responsive
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < window:
                try:
                    i, task = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                pending[self._pool.submit(_run_task, name, task)] = i
            if not pending:
                break
            if cancel_check is not None and cancel_check():
                for future in pending:
                    future.cancel()
                raise ResearchV2Cancelled("Research V2 run cancelled")
            finished, _ = wait(set(pending), timeout=0.25, return_when=FIRST_COMPLETED)
            for future in finished:
                results[pending.pop(future)] = future.result()
                done_count += 1
                if on_done is not None:
                    on_done(done_count, total)
        return results


# ---------------------------------------------------------------------------
# Retention and Pareto (pure)
# ---------------------------------------------------------------------------


def pareto_flags(pass_pct: Sequence[float], fail_pct: Sequence[float]) -> list[bool]:
    """Exact 2-D non-dominated set: maximise Pass %, minimise Fail %.

    ``j`` dominates ``i`` when it is at least as good on both and strictly better on one, so two identical points
    do not dominate each other and are both on the front.
    """
    order = sorted(range(len(pass_pct)), key=lambda i: (-pass_pct[i], fail_pct[i], i))
    flags = [False] * len(pass_pct)
    best_fail = math.inf          # lowest Fail % among the points seen so far (highest Pass % first)
    best_pass: float | None = None  # the Pass % of the first point that reached best_fail (its highest)
    for i in order:
        p, f = pass_pct[i], fail_pct[i]
        if f < best_fail:
            flags[i] = True
            best_fail, best_pass = f, p
        elif f == best_fail and p == best_pass:
            flags[i] = True       # identical to a front point: not dominated by it
    return flags


def pareto_layers(pass_pct: Sequence[float], fail_pct: Sequence[float], limit: int) -> list[int]:
    """Indices ordered by successive Pareto layers (best layer first), at most ``limit`` of them."""
    remaining = list(range(len(pass_pct)))
    chosen: list[int] = []
    while remaining and len(chosen) < limit:
        flags = pareto_flags([pass_pct[i] for i in remaining], [fail_pct[i] for i in remaining])
        front = sorted((i for i, flag in zip(remaining, flags) if flag), key=lambda i: (-pass_pct[i], fail_pct[i], i))
        chosen.extend(front[: limit - len(chosen)])
        keep = {i for i, flag in zip(remaining, flags) if not flag}
        remaining = [i for i in remaining if i in keep]
    return chosen


def retain(rows: Sequence[tuple[float, float]], n_starts: int, *, z: float, cap: int) -> dict[str, Any]:
    """Broad retention of screened combinations.

    ``rows`` are (Pass %, Fail %) from a sample of ``n_starts`` windows.  A combination is dropped only when some
    other combination is CLEARLY better on both objectives: higher Pass % by at least ``margin`` percentage points AND
    lower Fail % by at least ``margin``, where ``margin = z / (2 * sqrt(n_starts))`` (z standard errors of a
    proportion at the worst case p = 0.5).  Differences smaller than the sampling noise never remove anything, so
    this is a compute filter and not an early confirmation.  If more than ``cap`` combinations remain, the best
    ``cap`` by successive Pareto layers are kept; the cap is reported.

    Returns ``{"kept": [indices], "margin_pct", "not_dominated", "dropped_dominated", "capped"}``.
    """
    n = len(rows)
    margin = z / (2.0 * math.sqrt(max(1, n_starts))) * 100.0
    if n == 0:
        return {"kept": [], "margin_pct": margin, "not_dominated": 0, "dropped_dominated": 0, "capped": False}
    pass_pct = np.array([r[0] for r in rows], dtype=float)
    fail_pct = np.array([r[1] for r in rows], dtype=float)
    order = np.argsort(-pass_pct, kind="stable")                       # descending Pass %
    prefix_min_fail = np.minimum.accumulate(fail_pct[order])
    # For each row i: how many rows have Pass % >= pass_i + margin (they are the first `counts` of the descending
    # order), and the lowest Fail % among them.
    counts = np.searchsorted(-pass_pct[order], -(pass_pct + margin), side="right")
    has_better = counts > 0
    best_fail = np.where(has_better, prefix_min_fail[np.maximum(counts - 1, 0)], np.inf)
    dominated = has_better & (best_fail <= fail_pct - margin)
    kept = [int(i) for i in np.flatnonzero(~dominated)]
    capped = len(kept) > cap
    if capped:
        picked = pareto_layers([pass_pct[i] for i in kept], [fail_pct[i] for i in kept], cap)
        kept = sorted(kept[j] for j in picked)
    return {"kept": kept, "margin_pct": round(margin, 3), "not_dominated": int((~dominated).sum()),
            "dropped_dominated": int(dominated.sum()), "capped": capped}


# ---------------------------------------------------------------------------
# Plan / preflight
# ---------------------------------------------------------------------------


@dataclass
class Plan:
    config: ResearchV2Config
    universe: MaskUniverse
    outcome: SearchOutcome
    policies: tuple[RiskPolicyDefinition, ...]
    coverage: dict[str, Any]
    period: dict[str, Any]
    pairs: int
    screening_simulations: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.display(),
            "opportunities": self.universe.n,
            "search": self.outcome.stats(),
            "risk_policies": len(self.policies),
            "directions": list(self.config.directions),
            "setup_risk_direction_pairs": self.pairs,
            "screening_simulations": self.screening_simulations,
            "period": self.period,
            "replay_coverage": self.coverage,
            "limits": {"max_pairs": MAX_SETUP_RISK_DIRECTION_PAIRS},
        }


def _period_universe(con: duckdb.DuckDBPyConnection, config: ResearchV2Config, which: str):
    if which == "discovery":
        start, end = config.discovery_start, config.discovery_end
    else:
        start, end = config.confirmation_start, config.confirmation_end
    return build_window_universe(
        con, matching_setup_ids=np.array([], dtype=object), target_r=config.target_r, period_start=start, period_end=end,
        period_scope=which, execution_model_version=config.execution_model_version, resolution=config.resolution,
    )


def _period_info(con: duckdb.DuckDBPyConnection, config: ResearchV2Config) -> tuple[dict[str, Any], dict[str, list[date]]]:
    discovery = _period_universe(con, config, "discovery")
    confirmation = _period_universe(con, config, "confirmation")
    if not discovery.eligible_starts:
        raise ResearchV2ConfigError(
            f"No eligible {EVALUATION_WINDOW_DAYS}-day discovery start dates fit {discovery.period_start} → {discovery.period_end} "
            f"within market data {discovery.coverage_start} → {discovery.coverage_end}.")
    if not confirmation.eligible_starts:
        raise ResearchV2ConfigError(
            f"No eligible {EVALUATION_WINDOW_DAYS}-day confirmation start dates fit {confirmation.period_start} → "
            f"{confirmation.period_end} within market data {confirmation.coverage_start} → {confirmation.coverage_end}.")
    screening = subsample_start_dates(discovery.eligible_starts, min(config.screening_starts, len(discovery.eligible_starts)))
    starts = {"screening": screening, "discovery": list(discovery.eligible_starts), "confirmation": list(confirmation.eligible_starts)}
    info = {
        "coverage": {"start": str(discovery.coverage_start), "end": str(discovery.coverage_end)},
        "window_days": EVALUATION_WINDOW_DAYS,
        "discovery": {"start": str(discovery.period_start), "end": str(discovery.period_end),
                      "eligible_starts": len(discovery.eligible_starts)},
        "confirmation": {"start": str(confirmation.period_start), "end": str(confirmation.period_end),
                         "eligible_starts": len(confirmation.eligible_starts)},
        "screening": {"requested": config.screening_starts, "starts": len(screening),
                      "first": str(screening[0]), "last": str(screening[-1]),
                      "of_eligible_discovery_starts": len(discovery.eligible_starts)},
    }
    return info, starts


def _load_books(
    con: duckdb.DuckDBPyConnection, config: ResearchV2Config, universe: MaskUniverse,
) -> tuple[dict[str, list[PropTrade]], dict[str, np.ndarray], dict[str, Any]]:
    """Master trade list per requested direction + explicit coverage (never a fallback to the other direction)."""
    trades: dict[str, list[PropTrade]] = {}
    index: dict[str, np.ndarray] = {}
    coverage: dict[str, Any] = {}
    for direction in config.directions:
        try:
            book = load_prop_trades(
                con, setup_ids=universe.opportunity_ids, target_r=config.target_r, penalty_profile=config.penalty_profile,
                execution_model_version=config.execution_model_version, resolution=config.resolution, direction_mode=direction,
            )
        except ReplayCoverageMissingError as exc:
            message = f"{exc} {exc.remedy}" if exc.remedy else str(exc)
            raise ResearchV2CoverageError(message, {**exc.to_dict(), "direction": direction, "status": "missing"}) from exc
        loaded = [t for t in book.trades if t.setup_id in universe.index_by_id]
        trades[direction] = loaded
        index[direction] = np.array([universe.index_by_id[t.setup_id] for t in loaded], dtype=np.int64)
        coverage[direction] = {
            "direction": direction, "label": DIRECTION_LABELS[direction], "opportunities": universe.n, "with_stored_outcome": len(loaded),
            "without_stored_outcome": universe.n - len(loaded),
            "status": "complete" if len(loaded) == universe.n else "partial",
            "note": ("Opportunities without a tradeable stored outcome (invalid at entry, no data, break-even, or no stored result) "
                     "are not traded in this direction; they are counted here, not dropped silently."),
        }
    return trades, index, coverage


def plan_research_v2(
    con: duckdb.DuckDBPyConnection, config: ResearchV2Config, *, check_coverage: bool = True,
    cancel_check: Callable[[], bool] | None = None,
) -> Plan:
    """Everything a run needs to know before it starts, without simulating a single account.

    Builds the predicate masks and the setup search (milliseconds), validates replay coverage for every requested
    direction (so a missing Reverse replay stops the run BEFORE any compute) and sizes the search.
    """
    universe = build_mask_universe(con, config)
    try:
        outcome = search_setups(universe, families=config.families, max_depth=config.max_depth,
                                min_support=config.min_support, cancel_check=cancel_check)
    except InterruptedError as exc:
        # The search module deliberately has no dependency on this orchestration layer.  Normalize its
        # cooperative interruption to the public cancellation contract exposed by the engine and runner.
        raise ResearchV2Cancelled("Research V2 run cancelled") from exc
    policies = config.policies()
    pairs = len(outcome.candidates) * len(policies) * len(config.directions)
    if pairs > MAX_SETUP_RISK_DIRECTION_PAIRS:
        raise ResearchV2ConfigError(
            f"The search would simulate {pairs:,} setup + risk + direction combinations; the limit is "
            f"{MAX_SETUP_RISK_DIRECTION_PAIRS:,}. Narrow the families, depth or risk grid.")
    period, starts = _period_info(con, config)
    coverage: dict[str, Any] = {}
    if check_coverage:
        _, _, coverage = _load_books(con, config, universe)
    return Plan(config=config, universe=universe, outcome=outcome, policies=policies, coverage=coverage, period=period,
                pairs=pairs, screening_simulations=pairs * len(starts["screening"]))


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


@dataclass
class RunResult:
    run_id: str
    config: ResearchV2Config
    metadata: dict[str, Any]
    rows: list[dict[str, Any]]


def data_fingerprint(con: duckdb.DuckDBPyConnection, config: ResearchV2Config) -> dict[str, Any]:
    """What the run's data looked like: opportunity stream, bar coverage and the stored replay rows it reads.

    Part of the run id, so the same configuration over extended or regenerated data is a different run.  Row
    counts only (instant); no replay and no simulation.
    """
    count, first, last = con.execute("SELECT count(*), min(session_date), max(session_date) FROM setups_sequenced").fetchone()
    coverage = market_data_session_coverage(con, resolution=config.resolution)

    def rows(table: str, extra: str = "", params: Sequence[Any] = ()) -> int | None:
        exists = con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchone()[0]
        if not exists:
            return None
        return int(con.execute(
            f"SELECT count(*) FROM {table} WHERE abs(target_r - ?) < 0.0001 AND execution_model_version = ? AND resolution = ?{extra}",
            [config.target_r, config.execution_model_version, config.resolution, *params]).fetchone()[0])

    replay: dict[str, int | None] = {}
    for direction in config.directions:
        replay[f"{direction}_gross"] = rows("reverse_fixed_r_results" if direction == "reverse" else "fixed_r_results")
        if config.penalty_profile != "zero":
            replay[f"{direction}_penalty"] = rows(
                "reverse_slipped_fixed_r_results" if direction == "reverse" else "slipped_fixed_r_results",
                " AND slippage_profile = ?", [config.penalty_profile])
    return {
        "opportunities": int(count), "first_session": str(first), "last_session": str(last),
        "coverage": {"start": str(coverage[0]), "end": str(coverage[1])}, "replay_rows": replay,
    }


def compute_run_id(con: duckdb.DuckDBPyConnection, config: ResearchV2Config) -> str:
    """The id the run would get, without building masks or books (the runner uses it to find an existing run)."""
    return config.run_id(data_fingerprint(con, config))


def run_research_v2(
    con: duckdb.DuckDBPyConnection, config: ResearchV2Config, *, progress: Progress | None = None,
    cancel_check: Callable[[], bool] | None = None, run_id: str | None = None,
) -> RunResult:
    """Execute the staged search and return the frozen, confirmed rows (the caller persists them).

    Raises :class:`ResearchV2CoverageError` (a requested direction has no stored replay),
    :class:`ResearchV2ConfigError` (nothing to search / too large) and :class:`ResearchV2Cancelled`.
    """
    timings: dict[str, float] = {}
    started = time.perf_counter()
    stage_state = {"name": "masks"}

    def emit(stage: str, message: str, fraction: float = 0.0, done: int = 0, total: int = 0) -> None:
        stage_state["name"] = stage
        if progress is not None:
            progress(stage, message, fraction, done, total)

    def check() -> None:
        if cancel_check is not None and cancel_check():
            raise ResearchV2Cancelled("Research V2 run cancelled")

    def timed(stage: str, t0: float) -> None:
        timings[stage] = round(time.perf_counter() - t0, 3)

    # ---- A. masks + replay + setup search --------------------------------------------------------------------------
    t0 = time.perf_counter()
    emit("masks", "Evaluating predicate masks over the stored opportunity stream…")
    universe = build_mask_universe(con, config)
    timed("masks", t0)
    check()

    t0 = time.perf_counter()
    emit("replay", "Loading stored replay outcomes for the requested directions…")
    trades, trade_index, coverage = _load_books(con, config, universe)
    period, starts = _period_info(con, config)
    timed("replay", t0)
    check()

    t0 = time.perf_counter()
    emit("setups", "Generating setup combinations (family rules, Apriori support pruning, mask deduplication)…")
    try:
        outcome = search_setups(universe, families=config.families, max_depth=config.max_depth, min_support=config.min_support,
                                cancel_check=cancel_check)
    except InterruptedError as exc:
        raise ResearchV2Cancelled("Research V2 run cancelled") from exc
    timed("setups", t0)
    policies = config.policies()
    candidates = list(outcome.candidates)
    pairs = len(candidates) * len(policies) * len(config.directions)
    if pairs > MAX_SETUP_RISK_DIRECTION_PAIRS:
        raise ResearchV2ConfigError(
            f"The search would simulate {pairs:,} setup + risk + direction combinations; the limit is {MAX_SETUP_RISK_DIRECTION_PAIRS:,}.")
    if not candidates:
        raise ResearchV2ConfigError("No setup meets the minimum support in discovery. Lower the minimum support.")
    plan = Plan(config, universe, outcome, policies, coverage, period, pairs, pairs * len(starts["screening"]))
    run_id = run_id or compute_run_id(con, config)
    emit("setups", f"{len(candidates):,} unique setup masks ({outcome.identical_mask_collapses:,} identical-mask collapses); "
                   f"{pairs:,} setup + risk + direction combinations", 1.0)
    check()

    setup_definitions = {i: registry.build_setup_definition(c.predicate_ids) for i, c in enumerate(candidates)}
    policy_specs = {p.id: {"name": p.name, "type": p.type, "parameters": dict(p.parameters)} for p in policies}
    shared = SharedState(
        n=universe.n, trades=trades, trade_opportunity_index=trade_index, rulebook=config.rulebook, policies=policy_specs,
        fee_profile=config.fee_profile, one_trade_per_session=config.one_trade_per_session, starts=starts,
        fast_accounts=modes.current().fast,
    )
    policy_ids = [p.id for p in policies]
    stats: dict[str, Any] = {"screened_pairs": 0}

    with Evaluator(shared, config.workers) as evaluator:
        # ---- B. screening --------------------------------------------------------------------------------------------
        t0 = time.perf_counter()
        screen_tasks = [(i, c.bits, tuple(config.directions), tuple(policy_ids)) for i, c in enumerate(candidates)]
        emit("screening", f"Screening {pairs:,} setup + risk + direction combinations on {len(starts['screening'])} discovery starts…", 0.0, 0, len(screen_tasks))
        screened = evaluator.map(
            "screen", screen_tasks, cancel_check=cancel_check,
            on_done=lambda done, total: emit("screening", f"Screened {done:,} of {total:,} setups", done / total, done, total),
        )
        timed("screening", t0)
        flat = [row for chunk in screened for row in chunk]
        stats["screened_pairs"] = len(flat)

        # ---- C. retention ---------------------------------------------------------------------------------------------
        t0 = time.perf_counter()
        emit("retention", "Keeping every combination that is not clearly dominated…")
        n_screen = len(starts["screening"])
        scored = [(100.0 * row[4] / row[3], 100.0 * row[5] / row[3]) for row in flat]
        retention = retain(scored, n_screen, z=config.retention_z, cap=config.max_survivors)
        survivors_flat = [flat[i] for i in retention["kept"]]
        timed("retention", t0)
        emit("retention", f"{len(survivors_flat):,} of {len(flat):,} combinations retained", 1.0)
        check()

        # ---- D. full discovery ----------------------------------------------------------------------------------------
        t0 = time.perf_counter()
        by_setup_direction: dict[tuple[int, str], list[str]] = {}
        for setup_index, direction, policy_id, *_ in survivors_flat:
            by_setup_direction.setdefault((setup_index, direction), []).append(policy_id)
        discovery_tasks = [
            (setup_index, candidates[setup_index].bits, direction, tuple(pids), "discovery", candidates[setup_index].discovery_support)
            for (setup_index, direction), pids in sorted(by_setup_direction.items())
        ]
        emit("discovery", f"Evaluating {len(survivors_flat):,} survivors on all {len(starts['discovery']):,} eligible discovery starts…", 0.0, 0, len(discovery_tasks))
        discovery_chunks = evaluator.map(
            "full", discovery_tasks, cancel_check=cancel_check,
            on_done=lambda done, total: emit("discovery", f"Discovery evaluation {done:,} of {total:,}", done / total, done, total),
        )
        timed("discovery", t0)
        discovery_metrics: dict[tuple[int, str, str], dict[str, Any]] = {}
        for task, chunk in zip(discovery_tasks, discovery_chunks):
            for direction, policy_id, metrics in chunk:
                discovery_metrics[(task[0], direction, policy_id)] = metrics

        # ---- E. freeze ------------------------------------------------------------------------------------------------
        t0 = time.perf_counter()
        frozen: list[Candidate] = []
        for (setup_index, direction, policy_id) in sorted(discovery_metrics, key=lambda k: (k[0], k[1], policy_ids.index(k[2]))):
            candidate = candidates[setup_index]
            definition = setup_definitions[setup_index]
            frozen.append(Candidate(
                result_id=result_identity(run_id, definition.id, policy_id, direction), setup_index=setup_index,
                setup_definition_id=definition.id, predicate_ids=candidate.predicate_ids, aliases=candidate.aliases,
                risk_policy_id=policy_id, direction=direction,
            ))
        frozen_tuple = tuple(frozen)
        frozen_sha = freeze_hash(frozen_tuple)
        timed("freeze", t0)
        emit("freeze", f"Froze {len(frozen_tuple):,} candidates (setup + risk policy + direction) before confirmation", 1.0)
        check()

        # ---- F. confirmation (frozen candidates only; no selection, no tuning) ----------------------------------------
        t0 = time.perf_counter()
        confirm_groups: dict[tuple[int, str], list[str]] = {}
        for candidate in frozen_tuple:
            confirm_groups.setdefault((candidate.setup_index, candidate.direction), []).append(candidate.risk_policy_id)
        confirm_tasks = [
            (setup_index, candidates[setup_index].bits, direction, tuple(pids), "confirmation", candidates[setup_index].confirmation_support)
            for (setup_index, direction), pids in sorted(confirm_groups.items())
        ]
        emit("confirmation", f"Evaluating the {len(frozen_tuple):,} frozen candidates on all {len(starts['confirmation']):,} eligible confirmation starts…", 0.0, 0, len(confirm_tasks))
        confirmation_chunks = evaluator.map(
            "full", confirm_tasks, cancel_check=cancel_check,
            on_done=lambda done, total: emit("confirmation", f"Confirmation evaluation {done:,} of {total:,}", done / total, done, total),
        )
        timed("confirmation", t0)
        confirmation_metrics: dict[tuple[int, str, str], dict[str, Any]] = {}
        for task, chunk in zip(confirm_tasks, confirmation_chunks):
            for direction, policy_id, metrics in chunk:
                confirmation_metrics[(task[0], direction, policy_id)] = metrics

    # ---- G. finalize ------------------------------------------------------------------------------------------------
    t0 = time.perf_counter()
    emit("finalize", "Finalizing results…", 0.0)
    if freeze_hash(frozen_tuple) != frozen_sha:                      # the frozen object cannot have changed
        raise RuntimeError("Frozen candidates changed between freeze and confirmation")
    discovery_pass = [discovery_metrics[(c.setup_index, c.direction, c.risk_policy_id)].get("pass_pct", 0.0) for c in frozen_tuple]
    discovery_fail = [discovery_metrics[(c.setup_index, c.direction, c.risk_policy_id)].get("fail_pct", 0.0) for c in frozen_tuple]
    pareto = pareto_flags(discovery_pass, discovery_fail)
    screened_lookup = {(row[0], row[1], row[2]): row for row in flat}
    policy_by_id = {p.id: p for p in policies}
    rows: list[dict[str, Any]] = []
    for candidate, is_pareto in zip(frozen_tuple, pareto):
        key = (candidate.setup_index, candidate.direction, candidate.risk_policy_id)
        setup = candidates[candidate.setup_index]
        policy = policy_by_id[candidate.risk_policy_id]
        screen = screened_lookup[key]
        rows.append({
            "run_id": run_id,
            "result_id": candidate.result_id,
            "setup_definition_id": candidate.setup_definition_id,
            "predicate_ids": list(candidate.predicate_ids),
            "setup_label": setup_label(candidate.predicate_ids),
            "aliases": [list(alias) for alias in candidate.aliases],
            "depth": len(candidate.predicate_ids),
            "is_baseline": not candidate.predicate_ids,
            "risk_policy_id": candidate.risk_policy_id,
            "risk_policy": {"id": policy.id, "type": policy.type, "parameters": dict(policy.parameters), "label": policy.describe()},
            "direction": candidate.direction,
            "discovery_support": setup.discovery_support,
            "confirmation_support": setup.confirmation_support,
            "total_support": setup.total_support,
            "screening": {"evaluations": screen[3], "passed": screen[4], "failed": screen[5], "expired": screen[6],
                          "pass_pct": round(100.0 * screen[4] / screen[3], 2), "fail_pct": round(100.0 * screen[5] / screen[3], 2),
                          "expire_pct": round(100.0 * screen[6] / screen[3], 2)},
            "discovery": discovery_metrics[key],
            "confirmation": confirmation_metrics[key],
            "pareto_discovery": bool(is_pareto),
            "frozen_sha256": frozen_sha,
        })
    timed("finalize", t0)
    timings["total"] = round(time.perf_counter() - started, 3)

    metadata = {
        "run_id": run_id, "run_type": RUN_TYPE, "engine_version": ENGINE_VERSION,
        "registry_version": registry.REGISTRY_VERSION, "prop_simulator_version": PROP_SIMULATOR_VERSION,
        "config": config.display(),
        "period": period,
        "replay_coverage": coverage,
        "search": outcome.stats(),
        "risk_policies": len(policies), "directions": list(config.directions),
        "setup_risk_direction_pairs": pairs,
        "screening": {
            "starts": n_screen, "simulations": pairs * n_screen, "pairs_screened": stats["screened_pairs"],
            "retention": {"rule": "epsilon_pareto_pass_fail", "z": config.retention_z, "max_survivors": config.max_survivors, **retention,
                          "kept": len(retention["kept"]), "screened": len(flat)},
        },
        "full_discovery": {"survivors": len(survivors_flat), "starts": len(starts["discovery"])},
        "freeze": {"candidates": len(frozen_tuple), "sha256": frozen_sha, "verified_after_confirmation": True,
                   "frozen_before_confirmation": True},
        "confirmation": {"candidates": len(frozen_tuple), "starts": len(starts["confirmation"])},
        "stage_seconds": timings,
        "workers": config.workers,
        "notice": NOT_PROOF_NOTICE,
    }
    emit("finalize", f"{len(rows):,} frozen candidates with discovery and confirmation results", 1.0)
    return RunResult(run_id=run_id, config=config, metadata=metadata, rows=rows)
