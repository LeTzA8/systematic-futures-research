"""The serial reference random-trial loop of the Baseline family, on any study that carries its inputs in memory.

This is the body of ``src.baseline.engine._run_comparison``'s random-trial phase (``for trial in range(request.trials)``)
with the progress / cancellation plumbing removed and nothing else changed: it calls the very same shared functions
(``random_side``, ``selected_book``, ``trade_book_mix``, ``simulate_prop_evaluation``, ``aggregate_prop_results``,
``compact_account_summary``) in the very same order.  It exists so profiling, the benchmark harness and the parity tests
can run the real per-trial work on a synthetic study without a database.  It is a *reference*: accelerated paths are judged
by whether they reproduce its output exactly.
"""

from __future__ import annotations

from typing import Any

from src.baseline.config import random_side
from src.baseline.engine import compact_account_summary, selected_book
from src.research.path_simulator import EVALUATION_WINDOW_DAYS
from src.research.prop_simulator import aggregate_prop_results, simulate_prop_evaluation, trade_book_mix


def evaluate_batch(book: Any, dates: list, study: Any, evaluator: Any = None) -> dict[str, Any]:
    """One book over one period's starts: exactly the Baseline engine's ``evaluate`` (minus progress / cancel).

    With an ``AccountEvaluator`` in fast mode the account loop is the exact-parity kernel; without one (the reference) it is
    the authoritative simulator called the way the engine calls it.
    """
    if evaluator is not None:
        results = evaluator.simulate_starts(
            book, dates, study.rulebook, study.risk_policy, window_days=EVALUATION_WINDOW_DAYS,
            one_trade_per_session=study.one_trade_per_session)
        return compact_account_summary(results, aggregate_prop_results(results, study.rulebook, study.risk_policy))
    results = []
    sizing_cache: dict = {}
    for start in dates:
        results.append(simulate_prop_evaluation(
            book, start, study.rulebook, study.risk_policy, study.fee_profile, window_days=EVALUATION_WINDOW_DAYS,
            one_trade_per_session=study.one_trade_per_session, record_curves=False, _sizing_cache=sizing_cache))
    summary = aggregate_prop_results(results, study.rulebook, study.risk_policy)
    return compact_account_summary(results, summary)


def reference_trial(study: Any, trial: int, *, seed: int | None = None, evaluator: Any = None) -> dict[tuple[str, str], dict[str, Any]]:
    """One random trial: ``{(period, policy): compact}`` with the compact summary of every (period, policy) cell."""
    seed = study.seed if seed is None else seed
    ids = study.ids
    assigned = {sid: random_side(seed, trial, sid) for sid in ids}
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    for name, direction_books in study.books.items():
        book = selected_book(ids, assigned, study.canonical_sides, direction_books)
        mix = {**trade_book_mix(book), "eligible": len(ids), "unavailable_or_invalid": len(ids) - len(book),
               "ambiguous_fraction_of_eligible": sum(t.outcome_gross == "AMBIGUOUS" for t in book.trades) / len(ids)}
        for period, dates in study.starts.items():
            compact = evaluate_batch(book, dates, study, evaluator)
            compact.update(trial=trial, execution_mix=mix)
            cells[(period, name)] = compact
    return cells


def reference_trials(study: Any, trials: range | list[int], *, seed: int | None = None, evaluator: Any = None) -> list[dict[tuple[str, str], dict[str, Any]]]:
    return [reference_trial(study, t, seed=seed, evaluator=evaluator) for t in trials]


def reference_trial_kernel(study: Any, trial: int) -> dict[tuple[str, str], dict[str, Any]]:
    """Pool kernel: the serial reference trial (authoritative simulator)."""
    return reference_trial(study, trial)


def fast_trial_kernel(study: Any, trial: int) -> dict[tuple[str, str], dict[str, Any]]:
    """Pool kernel: the same trial with the exact-parity account kernel (the evaluator is built once per process)."""
    return reference_trial(study, trial, evaluator=study.fast_evaluator())
