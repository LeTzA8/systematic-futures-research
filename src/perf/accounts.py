"""The single door through which a study evaluates a batch of account start dates.

``reference`` mode runs the authoritative ``simulate_prop_evaluation`` / ``simulate_prop_start_paths`` exactly as the
engines always did.  ``fast`` / ``parallel`` modes use the exact-parity kernel when it applies (aggregate case: no audit
rows, no curves, a compilable book) and quietly use the authoritative function for everything else, so enabling a fast mode
can never change which inputs are accepted or what any result contains -- only how quickly it is produced.
"""

from __future__ import annotations

from datetime import date
from typing import Any, Callable, Sequence

from src.perf import modes
from src.perf.account_fast import CompiledBook, FastAccountSimulator, TradeCompiler
from src.replay.fees import FeeProfile
from src.research.prop_simulator import (
    EVALUATION_WINDOW_DAYS,
    PropPathResult,
    PropRuleBook,
    PropTrade,
    PropTradeBook,
    RiskPolicy,
    simulate_prop_evaluation,
)

PATH_ID_ONE = "one"          # every result has path_id 1, as the Baseline / Sensitivity batches produce
PATH_ID_INDEX = "index"      # path_id = position + 1, as ``simulate_prop_start_paths`` produces


class AccountEvaluator:
    """Evaluates start dates for one study.  Create one per study run: it owns the per-trade compile cache."""

    def __init__(self, fee_profile: FeeProfile, *, settings: modes.PerfSettings | None = None) -> None:
        self.fee_profile = fee_profile
        self.settings = settings if settings is not None else modes.current()
        self._compiler = TradeCompiler(fee_profile) if self.settings.fast else None
        self._books: dict[int, tuple[Any, CompiledBook | None]] = {}
        self._simulators: dict[tuple, FastAccountSimulator] = {}
        self.fast_calls = 0
        self.reference_calls = 0

    @property
    def fast(self) -> bool:
        return self._compiler is not None

    def _compiled(self, book: PropTradeBook | Sequence[PropTrade]) -> CompiledBook | None:
        key = id(book)
        hit = self._books.get(key)
        if hit is not None and hit[0] is book:
            return hit[1]
        compiled = self._compiler.compile_book(book)       # type: ignore[union-attr]
        if len(self._books) >= 16:                           # books are per trial / per policy: keep only recent ones
            self._books.pop(next(iter(self._books)))
        self._books[key] = (book, compiled)
        return compiled

    def _simulator(self, rulebook: PropRuleBook, risk_policy: RiskPolicy, one_trade_per_session: bool,
                   window_days: int) -> FastAccountSimulator:
        key = (id(rulebook), id(risk_policy), bool(one_trade_per_session), window_days)
        hit = self._simulators.get(key)
        if hit is None or hit.rulebook is not rulebook or hit.risk_policy is not risk_policy:
            if len(self._simulators) >= 64:
                self._simulators.pop(next(iter(self._simulators)))
            hit = self._simulators[key] = FastAccountSimulator(
                rulebook, risk_policy, self.fee_profile, one_trade_per_session=one_trade_per_session,
                window_days=window_days, compiler=self._compiler)
        return hit

    def simulate_starts(
        self,
        book: PropTradeBook | Sequence[PropTrade],
        start_dates: Sequence[date],
        rulebook: PropRuleBook,
        risk_policy: RiskPolicy,
        *,
        window_days: int = EVALUATION_WINDOW_DAYS,
        one_trade_per_session: bool = False,
        record_trades: bool = False,
        record_curves: bool = False,
        sizing_cache: dict | None = None,
        path_ids: str = PATH_ID_ONE,
        before_each: Callable[[], None] | None = None,
        after_each: Callable[[], None] | None = None,
    ) -> list[PropPathResult]:
        """One result per start date, in order.

        ``before_each`` / ``after_each`` run around every start, in the order the engines' own loops always had
        (cancellation check, simulate, progress counter), in every mode.
        """
        if self.fast and not record_trades and not record_curves:
            compiled = self._compiled(book)
            if compiled is not None:
                sim = self._simulator(rulebook, risk_policy, one_trade_per_session, window_days)
                results = []
                for index, start in enumerate(start_dates):
                    if before_each is not None:
                        before_each()
                    results.append(sim.simulate(compiled, start, path_id=index + 1 if path_ids == PATH_ID_INDEX else 1))
                    if after_each is not None:
                        after_each()
                self.fast_calls += len(results)
                return results
        return self._reference(book, start_dates, rulebook, risk_policy, window_days, one_trade_per_session, record_trades,
                               record_curves, sizing_cache, path_ids, before_each, after_each)

    def _reference(self, book, start_dates, rulebook, risk_policy, window_days, one_trade_per_session, record_trades,
                   record_curves, sizing_cache, path_ids, before_each, after_each) -> list[PropPathResult]:
        if sizing_cache is None:
            sizing_cache = {}
        if not isinstance(book, PropTradeBook):
            book = PropTradeBook(book)
        results = []
        for index, start in enumerate(start_dates):
            if before_each is not None:
                before_each()
            results.append(simulate_prop_evaluation(
                book, start, rulebook, risk_policy, self.fee_profile, window_days=window_days,
                path_id=index + 1 if path_ids == PATH_ID_INDEX else 1, record_trades=record_trades,
                record_curves=record_curves, one_trade_per_session=one_trade_per_session, _sizing_cache=sizing_cache))
            if after_each is not None:
                after_each()
        self.reference_calls += len(results)
        return results
