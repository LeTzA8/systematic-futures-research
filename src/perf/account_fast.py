"""An accelerated, exact replica of ``simulate_prop_evaluation`` for the aggregate (no audit rows, no curve) case.

``src.research.prop_simulator.simulate_prop_evaluation`` stays the authoritative S0 account simulator and is not modified.
Research studies run it millions of times over the *same* immutable trades, and most of its time goes to work that does
not depend on the account at all: re-validating and re-sizing identical geometry, re-resolving instrument and fee
schedules, and comparing ``pandas.Timestamp`` objects.  This module does that static work once per trade and then runs
the same chronological state machine over plain numbers:

* anything that depends on the account (balance, buffer, risk budget, contracts, trailing threshold, DLL lockout,
  minimum days, which later trades are taken, settlement order) is computed inside the loop, in the original order, with
  the original arithmetic expressions -- nothing is precomputed from an earlier outcome;
* the static part is derived by calling the authoritative functions themselves (``size_position`` for the risk per
  contract, ``FeeProfile.get_schedule`` for fees), once per trade, so a rule change there changes this path too;
* timestamps are compared as integer nanoseconds, which orders UTC-aware (or uniformly naive) instants exactly as the
  ``Timestamp`` comparison does; a book whose timestamps mix awareness, or hold anything that is not a timestamp, is not
  compiled and the caller uses the authoritative function.

Only the aggregate case is covered (``record_trades=False``, ``record_curves=False``); anything else is the authoritative
function's job.  Equality with the authoritative result -- every field of every ``PropPathResult`` -- is enforced by the
differential tests in ``tests/perf``.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from itertools import chain
from datetime import date, timedelta
import heapq
import math
from typing import Any, Sequence

import pandas as pd

from src.replay.execution_analysis import PRICED_OUTCOMES, _round2
from src.replay.fees import FeeProfile
from src.replay.position_sizing import size_position
from src.research.prop_simulator import (
    EVALUATION_WINDOW_DAYS,
    FAIL_MLL,
    STATUS_ACTIVE,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PASSED,
    TRAILING_EOD,
    TRAILING_REALIZED,
    PropPathResult,
    PropRuleBook,
    PropTrade,
    PropTradeBook,
    RemainingBufferRiskPolicy,
    FixedDollarRiskPolicy,
    RiskPolicy,
)

_INF = float("inf")
_INT_MAX = 1 << 63                  # above every int64 instant
_END = (None,)


class CompiledTrade:
    """The account-independent facts of one trade, computed once."""

    __slots__ = (
        "session_date", "order_ns", "key_ns", "exit_session", "settled_ts", "geometry_ok", "risk_per_contract",
        "fee_per_side", "fee_sides", "priced", "pnl_points", "point_value", "setup_id", "awareness",
    )

    def __init__(self, trade: PropTrade, fee_profile: FeeProfile) -> None:
        self.setup_id = trade.setup_id
        self.session_date = trade.session_date
        self.exit_session = trade.exit_session
        self.order_ns = _ns(trade.order_ts)
        has_exit = trade.exit_ts is not None and not pd.isna(trade.exit_ts)
        self.key_ns = _ns(trade.exit_ts) if has_exit else self.order_ns
        # Integer nanoseconds order instants exactly as Timestamps do only while every timestamp is aware (or none is).
        self.awareness = frozenset({trade.order_ts.tzinfo is not None} | ({trade.exit_ts.tzinfo is not None} if has_exit else set()))
        # ``state.settle`` receives ``exit_ts`` unless it is None (a NaT is passed through), exactly as the original.
        self.settled_ts = trade.exit_ts if trade.exit_ts is not None else trade.order_ts

        # Sizing geometry: the authoritative sizer on a unit budget yields the (budget-independent) risk per contract and
        # raises exactly when the geometry is unusable (zero-tick or non-finite stop distance, unknown instrument).
        try:
            unit = size_position(trade.instrument, 1.0, trade.signal_entry_reference, trade.structural_stop_price)
        except ValueError:
            self.geometry_ok, self.risk_per_contract = False, 0.0
        else:
            self.geometry_ok, self.risk_per_contract = True, unit.sizing_risk_per_contract_usd

        # Dollar P&L inputs, mirroring ``slipped_trade_dollar``'s scalar branches.
        instrument = trade.instrument
        self.fee_per_side = fee_profile.get_schedule("ES" if instrument == "ES" else "NQ").total_per_contract_side_usd
        self.fee_sides = 1 if trade.outcome_slipped == "NO_EXIT" else 2
        self.priced = trade.outcome_slipped in PRICED_OUTCOMES
        is_buy = trade.side.lower() == "buy"
        self.pnl_points = (trade.exit_price - trade.fill_price) if is_buy else (trade.fill_price - trade.exit_price)
        self.point_value = 50.0 if instrument == "ES" else 20.0


def _ns(ts: Any) -> int:
    """Integer nanoseconds of a timestamp.  Raises ``TypeError`` for anything that is not an unambiguous instant."""
    if not isinstance(ts, pd.Timestamp):
        raise TypeError("timestamps must be pandas Timestamps to be compiled")
    return int(ts.value)


class CompiledBook:
    """A trade book with its trades compiled, in the book's own order."""

    __slots__ = ("book", "trades", "dates", "setup_ids")

    def __init__(self, book: PropTradeBook, trades: list[CompiledTrade]) -> None:
        self.book = book
        self.trades = trades
        self.dates = [t.session_date for t in trades]
        self.setup_ids = [t.setup_id for t in trades]


class TradeCompiler:
    """Compiles trades for one fee profile and remembers them by identity.

    The same immutable ``PropTrade`` objects are re-selected into every trial's book, and many account variants (risk
    policies, rulebooks) evaluate the same books, so a compiler outlives any one simulator.  Scope it to one study: it keeps
    its trades alive, so dropping it releases them.
    """

    def __init__(self, fee_profile: FeeProfile) -> None:
        self.fee_profile = fee_profile
        self._cache: dict[int, tuple[PropTrade, CompiledTrade]] = {}

    def __len__(self) -> int:
        return len(self._cache)

    def compile_book(self, book: PropTradeBook | Sequence[PropTrade]) -> CompiledBook | None:
        """Compile ``book``; ``None`` when it cannot be compiled exactly (the caller must use the authoritative path)."""
        if not isinstance(book, PropTradeBook):
            book = PropTradeBook(book)
        compiled: list[CompiledTrade] = []
        cache = self._cache
        try:
            for trade in book.trades:
                hit = cache.get(id(trade))
                if hit is None or hit[0] is not trade:
                    hit = (trade, CompiledTrade(trade, self.fee_profile))
                    cache[id(trade)] = hit
                compiled.append(hit[1])
        except (TypeError, ValueError, AttributeError):
            return None
        flags: set[bool] = set()
        for item in compiled:
            flags |= item.awareness
        if len(flags) > 1:
            return None                                     # naive and aware instants mixed: not comparable as integers
        return CompiledBook(book, compiled)


class FastAccountSimulator:
    """Aggregate-case account simulator for one ``(rulebook, risk policy, fee profile, trading policy)``."""

    def __init__(self, rulebook: PropRuleBook, risk_policy: RiskPolicy, fee_profile: FeeProfile, *,
                 one_trade_per_session: bool = False, window_days: int = EVALUATION_WINDOW_DAYS,
                 compiler: TradeCompiler | None = None) -> None:
        self.rulebook = rulebook
        self.risk_policy = risk_policy
        self.fee_profile = fee_profile
        self.one_trade_per_session = bool(one_trade_per_session)
        self.window_days = window_days
        if compiler is not None and compiler.fee_profile is not fee_profile:
            raise ValueError("a TradeCompiler is bound to one fee profile")
        self.compiler = compiler or TradeCompiler(fee_profile)

    def compile_book(self, book: PropTradeBook | Sequence[PropTrade]) -> CompiledBook | None:
        return self.compiler.compile_book(book)

    # -- the account loop ----------------------------------------------------------------------------------------
    def simulate(self, cbook: CompiledBook, start_date: date, *, path_id: int = 1) -> PropPathResult:
        rulebook, policy = self.rulebook, self.risk_policy
        window_days = self.window_days
        last_day = start_date + timedelta(days=window_days - 1)
        lo = bisect_left(cbook.dates, start_date)
        hi = bisect_right(cbook.dates, last_day)
        window = cbook.trades[lo:hi]

        starting_balance = rulebook.starting_balance_usd
        max_loss = rulebook.max_loss_usd
        lock = rulebook.trailing_lock_threshold_usd
        trailing_eod = rulebook.trailing_mode == TRAILING_EOD
        trailing_realized = rulebook.trailing_mode == TRAILING_REALIZED
        target_balance = rulebook.target_balance_usd
        min_days = rulebook.minimum_trading_days
        dll = rulebook.daily_loss_limit_usd
        one_per_session = self.one_trade_per_session
        risk_budget = policy.risk_budget_usd
        floor_binding = policy.is_floor_binding

        # -- PropAccountState, as locals ---------------------------------------------------------------------------
        active = True
        status = STATUS_ACTIVE
        balance = starting_balance
        peak_balance = starting_balance
        threshold = rulebook.initial_threshold_usd
        session: date | None = None
        session_pnl = 0.0
        dll_locked = False
        dll_lockout_sessions: list[date] = []
        trading_days: set[date] = set()
        trades_settled = 0
        failure_reason: str | None = None
        ended_session: date | None = None
        ended_ts: Any = None
        ended_trades_settled: int | None = None
        balance_high = starting_balance
        balance_low = starting_balance
        max_drawdown = 0.0
        max_runup = 0.0
        min_buffer = balance - threshold

        pending: list[tuple[int, int, date, Any, float]] = []
        risk_values: list[float] = []
        contract_values: list[int] = []
        floor_attempts = 0
        buffer_at_first_floor: float | None = None
        skipped_zero = 0
        skipped_invalid = 0
        skipped_policy = 0
        skipped_dll = 0
        dll_skip_sessions: set[date] = set()
        taken = 0
        traded_sessions: set[date] = set()
        seq = 0
        push, pop = heapq.heappush, heapq.heappop

        # The two bundled risk policies are evaluated inline with their own expressions; any other policy (or a subclass)
        # is called through its methods exactly as the authoritative loop does.
        policy_type = type(policy)
        buffer_divisor = policy.divisor if policy_type is RemainingBufferRiskPolicy else None
        buffer_floor = policy.floor_usd if policy_type is RemainingBufferRiskPolicy else None
        fixed_budget = policy.risk_usd if policy_type is FixedDollarRiskPolicy else None

        # One loop serves both "settle what has closed before the next order" and the final drain: after the last trade a
        # sentinel with an unbounded limit settles every remaining closed trade that books inside the window.
        for trade in chain(window, _END):
            if not active:
                break
            limit = _INT_MAX if trade is None else trade.order_ns
            while pending and active and pending[0][0] <= limit:
                if pending[0][2] > last_day:
                    break
                _, _, exit_session, ts, pnl_usd = pop(pending)
                # -- PropAccountState.settle(exit_session, pnl_usd, ts) --------------------------------------------------
                if session is None:
                    session = exit_session
                elif exit_session > session:
                    if trailing_eod:
                        peak_balance = max(peak_balance, balance)
                        candidate = peak_balance - max_loss
                        if lock is not None:
                            candidate = min(candidate, lock)
                        threshold = max(threshold, candidate)
                    session = exit_session
                    session_pnl = 0.0
                    dll_locked = False
                balance = round(balance + float(pnl_usd), 2)
                session_pnl = round(session_pnl + float(pnl_usd), 2)
                trades_settled += 1
                trading_days.add(exit_session)
                balance_high = max(balance_high, balance)
                balance_low = min(balance_low, balance)
                max_drawdown = max(max_drawdown, balance_high - balance)
                max_runup = max(max_runup, balance - balance_low)
                if trailing_realized:
                    peak_balance = max(peak_balance, balance)
                    candidate = peak_balance - max_loss
                    if lock is not None:
                        candidate = min(candidate, lock)
                    threshold = max(threshold, candidate)
                min_buffer = min(min_buffer, balance - threshold)
                if balance <= threshold:
                    active, status, failure_reason = False, STATUS_FAILED, FAIL_MLL
                    ended_session, ended_ts, ended_trades_settled = exit_session, ts, trades_settled
                elif balance >= target_balance and len(trading_days) >= min_days:
                    active, status, failure_reason = False, STATUS_PASSED, None
                    ended_session, ended_ts, ended_trades_settled = exit_session, ts, trades_settled
                elif dll is not None and not dll_locked and session_pnl <= -dll:
                    dll_locked = True
                    dll_lockout_sessions.append(session)
            if trade is None or not active:
                break
            # state.advance_to(trade.session_date)
            trade_session = trade.session_date
            if session is None:
                session = trade_session
            elif trade_session > session:
                if trailing_eod:
                    peak_balance = max(peak_balance, balance)
                    candidate = peak_balance - max_loss
                    if lock is not None:
                        candidate = min(candidate, lock)
                    threshold = max(threshold, candidate)
                session = trade_session
                session_pnl = 0.0
                dll_locked = False

            if one_per_session and trade_session in traded_sessions:
                skipped_policy += 1
                continue
            if dll_locked:
                skipped_dll += 1
                dll_skip_sessions.add(session)
                continue

            buffer = balance - threshold
            if buffer_divisor is not None:
                quotient = buffer / buffer_divisor
                budget = max(quotient, buffer_floor)
                at_floor = quotient < buffer_floor
            elif fixed_budget is not None:
                budget = fixed_budget
                at_floor = False
            else:
                budget = risk_budget(remaining_buffer_usd=buffer, balance_usd=balance)
                at_floor = floor_binding(buffer)
            risk_values.append(budget)
            if at_floor:
                floor_attempts += 1
                if buffer_at_first_floor is None:
                    buffer_at_first_floor = buffer

            contracts = 0
            if budget > 0:
                if (not trade.geometry_ok or budget == _INF or isinstance(budget, bool)
                        or not isinstance(budget, (int, float))):
                    skipped_invalid += 1                  # size_position raised ValueError
                    continue
                contracts = math.floor(budget / trade.risk_per_contract)
            if contracts <= 0:
                skipped_zero += 1
                continue

            fee_usd = contracts * trade.fee_per_side * trade.fee_sides
            if trade.priced:
                pnl_usd = _round2(contracts * trade.pnl_points * trade.point_value)
            else:
                pnl_usd = 0.0
            net_pnl = _round2(pnl_usd - fee_usd)
            fee_usd = float(fee_usd)
            if not (math.isfinite(net_pnl) and math.isfinite(fee_usd)):
                skipped_invalid += 1
                continue
            taken += 1
            traded_sessions.add(trade_session)
            contract_values.append(int(contracts))
            seq += 1
            push(pending, (trade.key_ns, seq, trade.exit_session, trade.settled_ts, net_pnl))

        open_at_end = len(pending)
        if active:
            status = STATUS_EXPIRED

        if not active and status != STATUS_EXPIRED:
            outcome_session = ended_session
            outcome_day = (outcome_session - start_date).days + 1 if outcome_session else None
            outcome_trades = ended_trades_settled
            outcome_ts = ended_ts
        else:
            outcome_session, outcome_day, outcome_trades, outcome_ts = None, None, None, None

        return PropPathResult(
            path_id=path_id,
            start_date=start_date,
            end_date=last_day,
            outcome=status,
            failure_reason=failure_reason,
            outcome_ts=outcome_ts,
            outcome_session=outcome_session,
            outcome_day=outcome_day,
            outcome_trades=outcome_trades,
            trades_taken=taken,
            trades_settled=trades_settled,
            trades_open_at_end=open_at_end,
            skipped_zero_contracts=skipped_zero,
            skipped_invalid=skipped_invalid,
            terminal_balance=balance,
            terminal_pnl=round(balance - starting_balance, 2),
            max_drawdown_usd=max_drawdown,
            max_runup_usd=max_runup,
            min_remaining_buffer_usd=min_buffer,
            first_setup_id=window[0].setup_id if window else None,
            last_setup_id=window[-1].setup_id if window else None,
            risk_values=risk_values,
            contract_values=contract_values,
            floor_attempts=floor_attempts,
            buffer_at_first_floor=buffer_at_first_floor,
            records=[],
            skipped_trading_policy=skipped_policy,
            dll_lockouts=len(dll_lockout_sessions),
            dll_lockout_dates=list(dll_lockout_sessions),
            skipped_dll_lockout=skipped_dll,
            dll_lockouts_with_skips=len(dll_skip_sessions),
            curve_points=[],
        )

    def simulate_many(self, book: PropTradeBook | Sequence[PropTrade], start_dates: Sequence[date]) -> list[PropPathResult] | None:
        """``simulate_prop_evaluation`` for every start (``path_id`` is 1 for each, as the engines' loops call it).

        ``None`` when the book cannot be compiled exactly; the caller then runs the authoritative function.
        """
        cbook = self.compile_book(book)
        if cbook is None:
            return None
        return [self.simulate(cbook, start) for start in start_dates]
