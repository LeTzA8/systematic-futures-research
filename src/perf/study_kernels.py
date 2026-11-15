"""Per-trial kernels for the Baseline family and the Sensitivity family, runnable in a worker process.

Each kernel is the body of the engine's paired-random-trial loop (``for trial in range(request.trials)``) lifted into a
function of ``(immutable context, trial index)`` that *returns* what the loop appended instead of appending it.  The engine
applies the returned records in trial order, so the assembled study is the one the serial loop builds.  The loops in the
engines are kept as the serial reference; the differential tests run both on the same inputs and require equal studies.

A trial's randomness is ``random_side(seed, trial, opportunity_id)`` -- a function of the study's seed, the trial index and the
opportunity -- so no worker-local random state exists and the result cannot depend on scheduling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from src.baseline.config import random_side
from src.perf import modes
from src.perf.accounts import AccountEvaluator
from src.replay.fees import FeeProfile
from src.research.path_simulator import EVALUATION_WINDOW_DAYS
from src.research.prop_simulator import (
    PropRuleBook,
    RiskPolicy,
    aggregate_prop_results,
    trade_book_mix,
)

_FAST = modes.PerfSettings(mode=modes.MODE_FAST)


@dataclass
class StudyTrialContext:
    """Everything one trial needs.  Immutable by convention; pickled once per worker."""

    seed: int
    ids: list[str]
    canonical_sides: dict[str, str]
    books: dict[str, Any]                       # Baseline: name -> {direction: book};  Sensitivity: scenario -> name -> {direction: book}
    starts: dict[str, list[date]]
    rulebook: PropRuleBook
    policy: RiskPolicy
    fee: FeeProfile
    one_trade_per_session: bool
    names: list[str] = field(default_factory=list)          # Sensitivity: exit policy names
    scenario_ids: list[str] = field(default_factory=list)   # Sensitivity: scenario ids, S0 first
    base_id: str = "S0"
    next_bar_be: bool = False
    _evaluator: Any = field(default=None, repr=False, compare=False)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_evaluator"] = None                           # compile caches are per process
        return state

    def evaluator(self) -> AccountEvaluator:
        if self._evaluator is None:
            self._evaluator = AccountEvaluator(self.fee, settings=_FAST)
        return self._evaluator


def _batch(ctx: StudyTrialContext, book: Any, dates: list[date]) -> tuple[dict[str, Any], list[Any], int]:
    from src.baseline.engine import compact_account_summary
    results = ctx.evaluator().simulate_starts(
        book, dates, ctx.rulebook, ctx.policy, window_days=EVALUATION_WINDOW_DAYS,
        one_trade_per_session=ctx.one_trade_per_session)
    summary = aggregate_prop_results(results, ctx.rulebook, ctx.policy)
    return compact_account_summary(results, summary), results, len(dates)


def _mix(book: Any, eligible: int) -> dict[str, Any]:
    return {**trade_book_mix(book), "eligible": eligible, "unavailable_or_invalid": eligible - len(book),
            "ambiguous_fraction_of_eligible": sum(t.outcome_gross == "AMBIGUOUS" for t in book.trades) / eligible}


def baseline_trial(ctx: StudyTrialContext, trial: int) -> dict[str, Any]:
    """One Baseline / Exit-Diagnostic random trial: ``{"cells": [(period, name, compact), ...], "evaluations": n}``."""
    from src.baseline.engine import selected_book
    ids = ctx.ids
    assigned = {sid: random_side(ctx.seed, trial, sid) for sid in ids}
    cells: list[tuple[str, str, dict[str, Any]]] = []
    evaluations = 0
    for name, direction_books in ctx.books.items():
        book = selected_book(ids, assigned, ctx.canonical_sides, direction_books)
        mix = _mix(book, len(ids))
        for period, dates in ctx.starts.items():
            compact, _, n = _batch(ctx, book, dates)
            compact.update(trial=trial, execution_mix=mix)
            cells.append((period, name, compact))
            evaluations += n
    return {"cells": cells, "evaluations": evaluations}


def sensitivity_trial(ctx: StudyTrialContext, trial: int) -> dict[str, Any]:
    """One Sensitivity / S3 random trial.

    ``records`` are ``(period, scenario_id, name, compact, difference_pp, accounts)`` in the serial loop's order;
    ``difference_pp`` / ``accounts`` are ``None`` for the base scenario.
    """
    from src.baseline.engine import selected_book
    from src.sensitivity.engine import compare_accounts
    from src.sensitivity.next_bar_be import ImmutableOutcomeBook
    ids, base, next_bar_be = ctx.ids, ctx.base_id, ctx.next_bar_be
    assigned = {sid: random_side(ctx.seed, trial, sid) for sid in ids}
    per_trial_base: dict[tuple, Any] = {}
    per_trial_books: dict[str, Any] = {}
    records: list[tuple] = []
    evaluations = 0
    for scenario_id in ctx.scenario_ids:
        for name in ctx.names:
            reuse = next_bar_be and scenario_id != base and name != "managed_3r"
            if reuse:
                book, mix = per_trial_books[name]
            else:
                book = selected_book(ids, assigned, ctx.canonical_sides, ctx.books[scenario_id][name])
                if next_bar_be:
                    book = ImmutableOutcomeBook.freeze(book)
                mix = _mix(book, len(ids))
                if next_bar_be and scenario_id == base:
                    per_trial_books[name] = (book, mix)
            for period, dates in ctx.starts.items():
                if reuse:
                    compact, results = per_trial_base[(period, name)]
                else:
                    compact, results, n = _batch(ctx, book, dates)
                    evaluations += n
                    compact.update(trial=trial, execution_mix=mix)
                if scenario_id == base:
                    per_trial_base[(period, name)] = (compact, results)
                    records.append((period, scenario_id, name, compact, None, None))
                else:
                    base_compact, base_results = per_trial_base[(period, name)]
                    records.append((period, scenario_id, name, compact,
                                    compact["pass_pct"] - base_compact["pass_pct"], compare_accounts(base_results, results)))
    return {"records": records, "evaluations": evaluations}
