"""Prop-evaluation simulation over the fixed 30-calendar-day historical start windows.

This is a descriptive, post-selection analysis layered on top of a frozen candidate's stored
trades. It never feeds back into candidate selection. For every historical start date ``D`` it runs
a stateful prop-style account through ``[D, D + 30 calendar days)`` one trade at a time and stops
at the first PASS or FAIL, otherwise at expiry:

    initialise account -> advance session -> remaining buffer -> RiskPolicy budget
        -> authoritative position sizer (``size_position``) -> authoritative execution dollars
        (``slipped_trade_dollars``: fees + deterministic execution penalty) -> settle realised P&L
        -> trailing state -> FAIL (MLL) -> PASS -> daily-loss lockout (only if still ACTIVE)

Design points
-------------
* The daily loss limit (DLL) is a **session lockout, not an account failure**.  When a settled trade
  takes the session's realised P&L to ``-daily_loss_limit_usd`` the account stays ACTIVE with
  ``dll_locked`` set: opportunities that match later in the same session are recorded as
  ``SKIPPED_DLL_LOCKOUT`` and not traded.  The next session clears the lock and the session P&L.  The
  terminal states remain ACTIVE / PASSED / FAILED / EXPIRED; a genuine MLL failure or a PASS on the same
  trade always wins over the lockout.
* ``PropRuleBook`` describes only rules that are actually simulated; ``RiskPolicy`` is separate.
  Rulebooks are generic and user-configurable. The bundled "Custom 50K/100K/150K" presets are
  editable research placeholders, **not** official provider rules.
* Trades are processed event-by-event on the stored timeline. A trade is sized from the *settled*
  (realised) balance at its order time; its P&L settles at its stored exit time. A trade opened
  while an earlier one is still open therefore never sees that trade's unrealised result, which
  keeps sizing point-in-time safe. Equity is realised-trade-based: intratrade unrealised equity
  cannot be reconstructed from the stored results, so intraday trailing drawdown is rejected rather
  than approximated.
* Trades still open when an evaluation ends (pass, fail or window end) are not settled and are
  reported as ``trades_open_at_end``.
* Sizing and dollars reuse the repository's authoritative code (``size_position``,
  ``slipped_trade_dollars``); no sizing, fee or penalty formula is reimplemented here.
"""

from __future__ import annotations

from collections import Counter

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from functools import lru_cache
import heapq
import math
from typing import Any, Iterable, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

from src.replay.execution_analysis import slipped_trade_dollar
from src.replay.exit_management import ExitManagement
from src.replay.fees import FeeProfile, get_fee_profile
from src.replay.managed_trades import ManagedReplaySource, require_managed_resolution
from src.replay.position_sizing import size_position
from src.replay.results import REVERSE_EXECUTION_REMEDY, ReplayCoverageMissingError, load_direction_slipped_results
from src.replay.slippage import get_slippage_profile
from src.research import distribution_stats as dstats
from src.research.mode_stats import categorical_mode
from src.research.path_simulator import (
    EVALUATION_WINDOW_DAYS,
    WindowUniverse,
    normalize_lens,
    resolve_window_universe,
)

# "2": the daily loss limit became a session lockout instead of a terminal FAIL (results with a DLL changed).
PROP_SIMULATOR_VERSION = "2"

STATUS_ACTIVE = "ACTIVE"
STATUS_PASSED = "PASSED"
STATUS_FAILED = "FAILED"
STATUS_EXPIRED = "EXPIRED"
OUTCOME_ORDER = (STATUS_PASSED, STATUS_FAILED, STATUS_EXPIRED)

# The only terminal failure reason.  The daily loss limit is NOT one: it locks trading for the rest of a session.
FAIL_MLL = "MLL"

# Audit-row statuses of opportunities that were matched but not traded.
SKIP_DLL_LOCKOUT = "SKIPPED_DLL_LOCKOUT"
SKIP_TRADING_POLICY = "SKIPPED_TRADING_POLICY"

TRAILING_STATIC = "static"
TRAILING_EOD = "eod"
TRAILING_REALIZED = "realized"
TRAILING_MODES: Mapping[str, str] = {
    TRAILING_STATIC: "Static max loss (threshold never moves)",
    TRAILING_EOD: "Trailing on end-of-session realised balance",
    TRAILING_REALIZED: "Trailing on realised balance after every closed trade",
}
UNSUPPORTED_TRAILING_MODES: Mapping[str, str] = {
    "intraday": "Intraday trailing needs unrealised intratrade equity, which cannot be reconstructed from stored trade results.",
    "intraday_trailing": "Intraday trailing needs unrealised intratrade equity, which cannot be reconstructed from stored trade results.",
    "unrealized": "Unrealised-equity trailing cannot be reconstructed from stored trade results.",
}

PROP_UNSUPPORTED_LENS_NOTICE = (
    "Prop-account simulation is available for Original and Reverse with break-even Off. Break-even is "
    "unavailable because exact managed execution-adjusted dollar outcomes (fees and execution penalty) are "
    "not stored for it."
)


class PropConfigError(ValueError):
    """Invalid or unsupported prop rulebook / risk policy configuration."""


# ---------------------------------------------------------------------------
# Session calendar
# ---------------------------------------------------------------------------


def cme_session_date(ts: Any) -> date:
    """CME equity session date of a timestamp.

    Same convention as ``market_data_session_coverage``: convert to America/New_York; instants at or
    after 18:00 belong to the following session date.
    """
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    local = stamp.tz_convert("America/New_York")
    session = local.date()
    return session + timedelta(days=1) if local.hour >= 18 else session


_DAY_NS = 86_400 * 10 ** 9


@lru_cache(maxsize=None)
def _session_open_ns(session: date) -> int:
    """UTC nanoseconds at which a CME equity session opens: 18:00 New York on the previous calendar day."""
    opened = pd.Timestamp(datetime.combine(session - timedelta(days=1), time(18, 0))).tz_localize("America/New_York")
    return int(opened.value)


def session_day_position(ts: Any, session: date, start_date: date) -> float:
    """Where an instant falls on the evaluation's calendar-day axis.

    ``(session - start_date).days`` plus the fraction of that session elapsed at ``ts`` (``[0, 1)`` from the
    18:00 New York open).  Several settlements on one session therefore sit at different positions instead of
    stacking on the same whole day, which is what a time-axis chart of the account needs.  The axis is the
    evaluation window's own 30 calendar days: a weekend is two empty days, exactly as the window is defined.
    """
    fraction = (int(pd.Timestamp(ts).value) - _session_open_ns(session)) / _DAY_NS
    return (session - start_date).days + min(max(fraction, 0.0), 0.9999)


# ---------------------------------------------------------------------------
# Rulebook
# ---------------------------------------------------------------------------


def _finite(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PropConfigError(f"{name} must be a number, got {value!r}") from exc
    if math.isnan(number) or math.isinf(number):
        raise PropConfigError(f"{name} must be finite, got {value!r}")
    return number


@dataclass(frozen=True)
class PropRuleBook:
    """Rules of one prop-style evaluation account (only rules that are actually simulated).

    * PASS: realised balance >= starting_balance + profit_target (and, if configured, at least
      ``minimum_trading_days`` distinct sessions with a settled trade).
    * FAIL (MLL): realised balance <= the active failure threshold, which starts at
      ``starting_balance - max_loss_usd`` and moves according to ``trailing_mode``.
    * DLL (optional): when the session's realised P&L <= ``-daily_loss_limit_usd`` the account stays ACTIVE
      but takes no further trades for the rest of that session; the next session clears the lockout.  It is
      never a terminal state and never overrides an MLL failure or a PASS.
    * ``trailing_lock_threshold_usd``: a trailing threshold stops rising once it reaches this level.
    """

    rulebook_id: str
    display_name: str
    starting_balance_usd: float
    profit_target_usd: float
    max_loss_usd: float
    trailing_mode: str = TRAILING_STATIC
    trailing_lock_threshold_usd: float | None = None
    daily_loss_limit_usd: float | None = None
    minimum_trading_days: int = 0
    notes: str = ""
    is_official: bool = False

    def __post_init__(self) -> None:
        if not str(self.rulebook_id).strip():
            raise PropConfigError("rulebook_id is required")
        start = _finite(self.starting_balance_usd, "starting_balance_usd")
        target = _finite(self.profit_target_usd, "profit_target_usd")
        max_loss = _finite(self.max_loss_usd, "max_loss_usd")
        if start <= 0:
            raise PropConfigError("starting_balance_usd must be positive")
        if target <= 0:
            raise PropConfigError("profit_target_usd must be positive")
        if max_loss <= 0:
            raise PropConfigError("max_loss_usd must be positive")
        if max_loss >= start:
            raise PropConfigError("max_loss_usd must be smaller than starting_balance_usd")
        mode = str(self.trailing_mode).strip().lower()
        if mode in UNSUPPORTED_TRAILING_MODES:
            raise PropConfigError(f"Unsupported trailing mode '{mode}': {UNSUPPORTED_TRAILING_MODES[mode]}")
        if mode not in TRAILING_MODES:
            raise PropConfigError(
                f"Unknown trailing mode '{self.trailing_mode}'. Supported: {', '.join(TRAILING_MODES)}"
            )
        object.__setattr__(self, "trailing_mode", mode)
        for name, value in (
            ("starting_balance_usd", start),
            ("profit_target_usd", target),
            ("max_loss_usd", max_loss),
        ):
            object.__setattr__(self, name, value)
        if self.trailing_lock_threshold_usd is not None:
            lock = _finite(self.trailing_lock_threshold_usd, "trailing_lock_threshold_usd")
            if mode == TRAILING_STATIC:
                raise PropConfigError("trailing_lock_threshold_usd only applies to a trailing drawdown mode")
            if lock < start - max_loss:
                raise PropConfigError("trailing_lock_threshold_usd cannot be below the initial failure threshold")
            object.__setattr__(self, "trailing_lock_threshold_usd", lock)
        if self.daily_loss_limit_usd is not None:
            dll = _finite(self.daily_loss_limit_usd, "daily_loss_limit_usd")
            if dll <= 0:
                raise PropConfigError("daily_loss_limit_usd must be positive when enabled")
            object.__setattr__(self, "daily_loss_limit_usd", dll)
        days = int(self.minimum_trading_days)
        if days < 0:
            raise PropConfigError("minimum_trading_days cannot be negative")
        object.__setattr__(self, "minimum_trading_days", days)

    @property
    def initial_threshold_usd(self) -> float:
        return self.starting_balance_usd - self.max_loss_usd

    @property
    def target_balance_usd(self) -> float:
        return self.starting_balance_usd + self.profit_target_usd

    def to_dict(self) -> dict[str, Any]:
        return {
            "rulebook_id": self.rulebook_id,
            "display_name": self.display_name,
            "starting_balance_usd": self.starting_balance_usd,
            "profit_target_usd": self.profit_target_usd,
            "max_loss_usd": self.max_loss_usd,
            "trailing_mode": self.trailing_mode,
            "trailing_lock_threshold_usd": self.trailing_lock_threshold_usd,
            "daily_loss_limit_usd": self.daily_loss_limit_usd,
            "minimum_trading_days": self.minimum_trading_days,
            "notes": self.notes,
            "is_official": self.is_official,
        }

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "PropRuleBook":
        preset = data.get("rulebook_id")
        base: dict[str, Any] = {}
        if preset in PROP_RULEBOOK_PRESETS and "starting_balance_usd" not in data:
            base = PROP_RULEBOOK_PRESETS[str(preset)].to_dict()
        merged = {**base, **{k: v for k, v in data.items() if v is not None or k in (
            "trailing_lock_threshold_usd", "daily_loss_limit_usd")}}
        required = ("starting_balance_usd", "profit_target_usd", "max_loss_usd")
        missing = [key for key in required if merged.get(key) in (None, "")]
        if missing:
            raise PropConfigError(f"Missing rulebook field(s): {', '.join(missing)}")
        return cls(
            rulebook_id=str(merged.get("rulebook_id") or "custom"),
            display_name=str(merged.get("display_name") or merged.get("rulebook_id") or "Custom rulebook"),
            starting_balance_usd=merged["starting_balance_usd"],
            profit_target_usd=merged["profit_target_usd"],
            max_loss_usd=merged["max_loss_usd"],
            trailing_mode=merged.get("trailing_mode") or TRAILING_STATIC,
            trailing_lock_threshold_usd=_blank_to_none(merged.get("trailing_lock_threshold_usd")),
            daily_loss_limit_usd=_blank_to_none(merged.get("daily_loss_limit_usd")),
            minimum_trading_days=int(merged.get("minimum_trading_days") or 0),
            notes=str(merged.get("notes") or ""),
            is_official=False,
        )


def _blank_to_none(value: Any) -> Any:
    return None if value in (None, "", "off", "none") else value


_PRESET_NOTE = (
    "Editable local research preset. These values are placeholders, not an official provider "
    "rulebook; edit them to match the account you want to study."
)

PROP_RULEBOOK_PRESETS: Mapping[str, PropRuleBook] = {
    "custom_50k": PropRuleBook(
        "custom_50k", "Custom 50K", 50_000.0, 3_000.0, 2_000.0,
        TRAILING_EOD, 50_000.0, None, 0, _PRESET_NOTE,
    ),
    "custom_100k": PropRuleBook(
        "custom_100k", "Custom 100K", 100_000.0, 6_000.0, 3_000.0,
        TRAILING_EOD, 100_000.0, None, 0, _PRESET_NOTE,
    ),
    "custom_150k": PropRuleBook(
        "custom_150k", "Custom 150K", 150_000.0, 9_000.0, 4_500.0,
        TRAILING_EOD, 150_000.0, None, 0, _PRESET_NOTE,
    ),
}


# ---------------------------------------------------------------------------
# Risk policies
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FixedDollarRiskPolicy:
    """The same dollar risk budget for every trade."""

    risk_usd: float
    policy_id: str = "fixed"

    def __post_init__(self) -> None:
        value = _finite(self.risk_usd, "risk_usd")
        if value <= 0:
            raise PropConfigError("risk_usd must be positive")
        object.__setattr__(self, "risk_usd", value)

    def risk_budget_usd(self, *, remaining_buffer_usd: float, balance_usd: float) -> float:
        return self.risk_usd

    def is_floor_binding(self, remaining_buffer_usd: float) -> bool:
        return False

    def describe(self) -> str:
        return f"Fixed ${self.risk_usd:,.0f} per trade"

    def to_dict(self) -> dict[str, Any]:
        return {"policy": self.policy_id, "risk_usd": self.risk_usd}


@dataclass(frozen=True)
class RemainingBufferRiskPolicy:
    """``max(remaining_mll_buffer / divisor, floor_usd)``.

    The floor is intentionally not clamped to the remaining buffer: near the failure threshold the
    floor can exceed the buffer-derived amount (and even a large share of the buffer itself).
    """

    divisor: float
    floor_usd: float
    policy_id: str = "buffer_divisor"

    def __post_init__(self) -> None:
        divisor = _finite(self.divisor, "divisor")
        floor = _finite(self.floor_usd, "floor_usd")
        if divisor <= 0:
            raise PropConfigError("divisor must be positive")
        if floor < 0:
            raise PropConfigError("floor_usd cannot be negative")
        object.__setattr__(self, "divisor", divisor)
        object.__setattr__(self, "floor_usd", floor)

    def risk_budget_usd(self, *, remaining_buffer_usd: float, balance_usd: float) -> float:
        return max(remaining_buffer_usd / self.divisor, self.floor_usd)

    def is_floor_binding(self, remaining_buffer_usd: float) -> bool:
        """True when the floor, not buffer / divisor, sets the budget (strictly larger)."""
        return remaining_buffer_usd / self.divisor < self.floor_usd

    def describe(self) -> str:
        return f"Remaining buffer / {self.divisor:g}, ${self.floor_usd:,.0f} floor"

    def to_dict(self) -> dict[str, Any]:
        return {"policy": self.policy_id, "divisor": self.divisor, "floor_usd": self.floor_usd}


RiskPolicy = FixedDollarRiskPolicy | RemainingBufferRiskPolicy

CURRENT_RISK_PRESET_ID = "buffer_div4_floor200"
RISK_POLICY_PRESETS: Mapping[str, tuple[str, RiskPolicy]] = {
    CURRENT_RISK_PRESET_ID: ("Example · Buffer / 4 · $200 floor", RemainingBufferRiskPolicy(4.0, 200.0)),
    "fixed_200": ("Fixed $200", FixedDollarRiskPolicy(200.0)),
}


def risk_policy_from_mapping(data: Mapping[str, Any]) -> RiskPolicy:
    kind = str(data.get("policy") or "").strip().lower()
    if kind in ("fixed", "fixed_dollar"):
        return FixedDollarRiskPolicy(data.get("risk_usd", 200.0))
    if kind in ("buffer_divisor", "remaining_buffer"):
        return RemainingBufferRiskPolicy(data.get("divisor", 4.0), data.get("floor_usd", 200.0))
    raise PropConfigError(f"Unknown risk policy '{kind}'. Supported: fixed, buffer_divisor")


# ---------------------------------------------------------------------------
# Account state
# ---------------------------------------------------------------------------


class PropAccountState:
    """Realised-balance state machine of one evaluation.

    All rule transitions (trailing threshold, daily-loss lockout, pass / fail) live here so they are
    unit-testable without the trade loop.

    ``dll_locked`` is state *attached to an ACTIVE account*, not a status: it is set when the session's
    realised P&L reaches the daily loss limit and cleared by the next session boundary
    (``advance_to``), which also resets ``session_pnl``.
    """

    def __init__(self, rulebook: PropRuleBook) -> None:
        self.rulebook = rulebook
        self.status = STATUS_ACTIVE
        self.balance = rulebook.starting_balance_usd
        self.peak_balance = rulebook.starting_balance_usd
        self.threshold = rulebook.initial_threshold_usd
        self.session: date | None = None
        self.session_pnl = 0.0
        self.dll_locked = False
        self.dll_lockout_sessions: list[date] = []
        self.trading_days: set[date] = set()
        self.trades_settled = 0
        self.failure_reason: str | None = None
        self.ended_session: date | None = None
        self.ended_ts: Any = None
        self.ended_trades_settled: int | None = None
        self._balance_high = rulebook.starting_balance_usd
        self._balance_low = rulebook.starting_balance_usd
        self.max_drawdown_usd = 0.0
        self.max_runup_usd = 0.0
        self.min_remaining_buffer_usd = self.remaining_buffer_usd

    @property
    def active(self) -> bool:
        return self.status == STATUS_ACTIVE

    @property
    def remaining_buffer_usd(self) -> float:
        return self.balance - self.threshold

    def _trail(self) -> None:
        candidate = self.peak_balance - self.rulebook.max_loss_usd
        lock = self.rulebook.trailing_lock_threshold_usd
        if lock is not None:
            candidate = min(candidate, lock)
        self.threshold = max(self.threshold, candidate)

    @property
    def dll_lockouts(self) -> int:
        """Sessions in which the daily loss limit was reached (each session can lock at most once)."""
        return len(self.dll_lockout_sessions)

    def advance_to(self, session: date) -> None:
        """Move to ``session``; a session boundary applies end-of-day trailing and resets the daily state.

        The daily state is the realised session P&L and the daily-loss lockout: a new session starts at 0
        and unlocked, and the evaluation continues from the existing balance and trailing threshold.
        """
        if self.session is None:
            self.session = session
            return
        if session <= self.session:
            return
        if self.rulebook.trailing_mode == TRAILING_EOD:
            self.peak_balance = max(self.peak_balance, self.balance)
            self._trail()
        self.session = session
        self.session_pnl = 0.0
        self.dll_locked = False

    def settle(self, session: date, pnl_usd: float, ts: Any = None) -> None:
        """Apply one closed trade's realised net P&L, then run the rule checks in a fixed order.

        1. apply realised P&L (balance and session P&L);  2. update trailing / MLL state;
        3. FAIL on MLL;  4. PASS;  5. only if the account is still ACTIVE, lock out the rest of the
        session when the daily loss limit is reached.  The lockout is therefore never reached on a trade
        that already failed (MLL) or passed the evaluation.
        """
        if not self.active:
            return
        self.advance_to(session)
        self.balance = round(self.balance + float(pnl_usd), 2)
        self.session_pnl = round(self.session_pnl + float(pnl_usd), 2)
        self.trades_settled += 1
        self.trading_days.add(session)
        self._balance_high = max(self._balance_high, self.balance)
        self._balance_low = min(self._balance_low, self.balance)
        self.max_drawdown_usd = max(self.max_drawdown_usd, self._balance_high - self.balance)
        self.max_runup_usd = max(self.max_runup_usd, self.balance - self._balance_low)
        if self.rulebook.trailing_mode == TRAILING_REALIZED:
            self.peak_balance = max(self.peak_balance, self.balance)
            self._trail()
        self.min_remaining_buffer_usd = min(self.min_remaining_buffer_usd, self.remaining_buffer_usd)

        if self.balance <= self.threshold:
            self._end(STATUS_FAILED, session, ts, FAIL_MLL)
        elif (
            self.balance >= self.rulebook.target_balance_usd
            and len(self.trading_days) >= self.rulebook.minimum_trading_days
        ):
            self._end(STATUS_PASSED, session, ts, None)
        elif (
            self.rulebook.daily_loss_limit_usd is not None
            and not self.dll_locked
            and self.session_pnl <= -self.rulebook.daily_loss_limit_usd
        ):
            self.dll_locked = True
            self.dll_lockout_sessions.append(self.session)
    def expire(self) -> None:
        if self.active:
            self.status = STATUS_EXPIRED

    def _end(self, status: str, session: date, ts: Any, reason: str | None) -> None:
        self.status = status
        self.failure_reason = reason
        self.ended_session = session
        self.ended_ts = ts
        self.ended_trades_settled = self.trades_settled


# ---------------------------------------------------------------------------
# Trades
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PropTrade:
    """One stored candidate trade with the inputs the execution engine needs."""

    setup_id: str
    session_date: date
    order_ts: Any
    exit_ts: Any
    exit_session: date
    instrument: str
    side: str
    signal_entry_reference: float
    structural_stop_price: float
    outcome_gross: str
    gross_r: float
    outcome_slipped: str
    fill_price: float
    exit_price: float


class PropTradeBook:
    """Chronologically sorted trades with a session-date index for O(log n) window slicing."""

    def __init__(self, trades: Iterable[PropTrade]) -> None:
        self.trades: list[PropTrade] = sorted(trades, key=lambda t: (t.order_ts, t.setup_id))
        self._dates = [t.session_date for t in self.trades]

    @classmethod
    def from_sorted(cls, trades: Iterable[PropTrade]) -> "PropTradeBook":
        """A book over trades the caller guarantees are already in ``(order_ts, setup_id)`` order (no re-sort).

        Used when many books are cut from one chronologically sorted master list (a subset of a sorted list is sorted).
        """
        book = cls.__new__(cls)
        book.trades = list(trades)
        book._dates = [t.session_date for t in book.trades]
        return book

    def window(self, start: date, last_day: date) -> list[PropTrade]:
        return self.trades[bisect_left(self._dates, start): bisect_right(self._dates, last_day)]

    def __len__(self) -> int:
        return len(self.trades)


@dataclass
class PropTradeRecord:
    """Audit row for one trade of one evaluation (the path-inspection view)."""

    trade_number: int | None
    setup_id: str
    instrument: str
    order_ts: Any
    exit_ts: Any
    # SETTLED | OPEN_AT_END | SKIPPED_ZERO_CONTRACTS | SKIPPED_INVALID | SKIPPED_TRADING_POLICY | SKIPPED_DLL_LOCKOUT
    status: str
    balance_before: float
    threshold_before: float
    buffer_before: float
    risk_budget_usd: float
    at_floor: bool
    stop_ticks: int | None = None
    contracts: int = 0
    fee_usd: float | None = None
    gross_r: float | None = None
    net_pnl_usd: float | None = None
    balance_after: float | None = None
    buffer_after: float | None = None
    state_after: str = STATUS_ACTIVE
    # The account was inside a daily-loss lockout after this event (an ACTIVE account, not a status).
    dll_locked: bool = False

    def to_dict(self) -> dict[str, Any]:
        def ts(value: Any) -> str | None:
            return None if value is None or pd.isna(value) else pd.Timestamp(value).isoformat()
        return {
            "trade_number": self.trade_number,
            "setup_id": self.setup_id,
            "instrument": self.instrument,
            "order_ts": ts(self.order_ts),
            "exit_ts": ts(self.exit_ts),
            "status": self.status,
            "balance_before": round(self.balance_before, 2),
            "threshold_before": round(self.threshold_before, 2),
            "buffer_before": round(self.buffer_before, 2),
            "risk_budget_usd": round(self.risk_budget_usd, 2),
            "at_floor": self.at_floor,
            "stop_ticks": self.stop_ticks,
            "contracts": self.contracts,
            "fee_usd": None if self.fee_usd is None else round(self.fee_usd, 2),
            "gross_r": self.gross_r,
            "net_pnl_usd": None if self.net_pnl_usd is None else round(self.net_pnl_usd, 2),
            "balance_after": None if self.balance_after is None else round(self.balance_after, 2),
            "buffer_after": None if self.buffer_after is None else round(self.buffer_after, 2),
            "state_after": self.state_after,
            "dll_locked": self.dll_locked,
        }


@dataclass
class PropPathResult:
    """Outcome of one historical evaluation window."""

    path_id: int
    start_date: date
    end_date: date
    outcome: str
    failure_reason: str | None
    outcome_ts: Any
    outcome_session: date | None
    outcome_day: int | None
    outcome_trades: int | None
    trades_taken: int
    trades_settled: int
    trades_open_at_end: int
    skipped_zero_contracts: int
    skipped_invalid: int
    terminal_balance: float
    terminal_pnl: float
    max_drawdown_usd: float
    max_runup_usd: float
    min_remaining_buffer_usd: float
    first_setup_id: str | None
    last_setup_id: str | None
    risk_values: list[float] = field(default_factory=list)
    contract_values: list[int] = field(default_factory=list)
    floor_attempts: int = 0
    buffer_at_first_floor: float | None = None
    records: list[PropTradeRecord] = field(default_factory=list)
    # Opportunities the TradingPolicy refused (e.g. a second trade in a one-trade-per-session account).
    skipped_trading_policy: int = 0
    # Daily-loss lockouts: sessions in which the limit was reached, and opportunities refused because of one.
    dll_lockouts: int = 0
    dll_lockout_dates: list[date] = field(default_factory=list)
    skipped_dll_lockout: int = 0
    # Distinct locked sessions that cost at least one opportunity (a lockout late in the day may cost none).
    dll_lockouts_with_skips: int = 0
    # Authoritative account curve: (position on the calendar-day axis, balance) at the start and after every
    # settled trade, in settlement order (see ``session_day_position``).  Recorded by the simulator, never
    # rebuilt by a client.
    curve_points: list[tuple[float, float]] = field(default_factory=list)

    def row_dict(self) -> dict[str, Any]:
        risks = np.asarray(self.risk_values, dtype=float)
        return {
            "path_id": self.path_id,
            "start_date": str(self.start_date),
            "end_date": str(self.end_date),
            "outcome": self.outcome,
            "failure_reason": self.failure_reason,
            "outcome_date": None if self.outcome_session is None else str(self.outcome_session),
            "outcome_day": self.outcome_day,
            "outcome_trades": self.outcome_trades,
            "trades_taken": self.trades_taken,
            "trades_settled": self.trades_settled,
            "trades_open_at_end": self.trades_open_at_end,
            "trades_skipped": self.skipped_zero_contracts + self.skipped_invalid,
            "skipped_zero_contracts": self.skipped_zero_contracts,
            "skipped_trading_policy": self.skipped_trading_policy,
            "dll_lockouts": self.dll_lockouts,
            "skipped_dll_lockout": self.skipped_dll_lockout,
            "terminal_balance": round(self.terminal_balance, 2),
            "terminal_pnl": round(self.terminal_pnl, 2),
            "max_drawdown_usd": round(self.max_drawdown_usd, 2),
            "max_runup_usd": round(self.max_runup_usd, 2),
            "min_remaining_buffer_usd": round(self.min_remaining_buffer_usd, 2),
            "mean_risk_usd": _r2(np.mean(risks)) if risks.size else None,
            "median_risk_usd": _r2(np.median(risks)) if risks.size else None,
            "max_risk_usd": _r2(np.max(risks)) if risks.size else None,
            "pct_trades_at_floor": (
                round(self.floor_attempts / risks.size * 100.0, 1) if risks.size else None
            ),
            "first_setup_id": self.first_setup_id,
            "last_setup_id": self.last_setup_id,
        }

    @property
    def end_x(self) -> float:
        """Axis position where the evaluation ended: the settlement that passed / failed it, else the window's end."""
        if self.outcome in (STATUS_PASSED, STATUS_FAILED) and self.curve_points:
            return self.curve_points[-1][0]
        return float((self.end_date - self.start_date).days + 1)

    def curve(self, starting_balance: float) -> list[list[float]]:
        """Balance on the calendar-day axis: the start, each settled trade, and the final point.

        Step points: the balance holds until the next point.  An evaluation that ended by pass or fail has no
        later point (its balance simply holds); an expired one gets a final point at the window's end.  Built
        from the points the simulator recorded at each settlement.
        """
        points: list[list[float]] = [[x, round(y, 2)] for x, y in self.curve_points] or [[0.0, round(starting_balance, 2)]]
        if points[-1][0] < self.end_x:
            points.append([self.end_x, round(self.terminal_balance, 2)])
        return points

    def detail_dict(self, starting_balance: float) -> dict[str, Any]:
        out = self.row_dict()
        out["trades"] = [rec.to_dict() for rec in self.records]
        out["curve"] = self.curve(starting_balance)
        out["dll_lockout_dates"] = [str(d) for d in self.dll_lockout_dates]
        out["dll_lockouts_with_skips"] = self.dll_lockouts_with_skips
        return out


def _r2(value: float) -> float:
    return round(float(value), 2)


# ---------------------------------------------------------------------------
# Single-window simulation
# ---------------------------------------------------------------------------


def simulate_prop_evaluation(
    book: PropTradeBook | Sequence[PropTrade],
    start_date: date,
    rulebook: PropRuleBook,
    risk_policy: RiskPolicy,
    fee_profile: FeeProfile,
    *,
    window_days: int = EVALUATION_WINDOW_DAYS,
    path_id: int = 1,
    record_trades: bool = False,
    record_curves: bool = True,
    one_trade_per_session: bool = False,
    _sizing_cache: dict[tuple[Any, ...], Any] | None = None,
) -> PropPathResult:
    """Simulate one prop evaluation over ``[start_date, start_date + window_days)``.

    ``one_trade_per_session`` is a TradingPolicy: once a trade has been *taken* in a session (sized to at
    least one contract), later matched opportunities of that session are skipped.  A trade skipped for
    sizing does not use the slot.  Skipped opportunities never reach sizing, so they are not risk attempts.

    A daily-loss lockout (``PropAccountState.dll_locked``) is an account rule, separate from the trading
    policy: while it holds, matched opportunities of the same session are recorded as
    ``SKIPPED_DLL_LOCKOUT`` and never reach sizing.  When both apply the trading policy is reported, so the
    DLL skip count is exactly the number of opportunities the lockout itself denied.  A zero-contract
    skip realises no P&L and so can neither trigger nor extend a lockout.
    """
    if not isinstance(book, PropTradeBook):
        book = PropTradeBook(book)
    last_day = start_date + timedelta(days=window_days - 1)
    state = PropAccountState(rulebook)
    window_trades = book.window(start_date, last_day)

    # Research and aggregate views do not need per-trade audit rows.  Keeping those
    # objects out of the hot path matters because an account search evaluates many
    # overlapping windows.  ``None`` is an intentional lightweight placeholder for
    # a pending trade when the caller did not request a path inspection.
    pending: list[tuple[Any, int, PropTradeRecord | None, PropTrade, float]] = []
    records: list[PropTradeRecord] = []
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
    # Aggregate account summaries do not consume a point-by-point curve.  Keep
    # the legacy default for callers that return paths, while letting a large
    # search omit this audit-only allocation explicitly.
    curve_points: list[tuple[float, float]] = [(0.0, state.balance)] if record_curves else []

    def settle(entry: tuple[Any, int, PropTradeRecord | None, PropTrade, float]) -> None:
        _, _, rec, trade, pnl = entry
        settled_at = trade.exit_ts if trade.exit_ts is not None else trade.order_ts
        state.settle(trade.exit_session, pnl, settled_at)
        if rec is not None:
            rec.status = "SETTLED"
            rec.balance_after = state.balance
            rec.buffer_after = state.remaining_buffer_usd
            rec.state_after = state.status
            rec.dll_locked = state.dll_locked
        if record_curves:
            position = round(session_day_position(settled_at, trade.exit_session, start_date), 4)
            curve_points.append((max(curve_points[-1][0], position), state.balance))   # never moves left

    def skipped_record(trade: PropTrade, status: str) -> PropTradeRecord:
        """Audit row of an opportunity that matched but was not traded, before it reaches sizing."""
        return PropTradeRecord(
            trade_number=None, setup_id=trade.setup_id, instrument=trade.instrument,
            order_ts=trade.order_ts, exit_ts=trade.exit_ts, status=status,
            balance_before=state.balance, threshold_before=state.threshold,
            buffer_before=state.remaining_buffer_usd, risk_budget_usd=0.0, at_floor=False,
            gross_r=trade.gross_r, balance_after=state.balance, buffer_after=state.remaining_buffer_usd,
            state_after=state.status, dll_locked=state.dll_locked,
        )

    def settle_until(limit_ts: Any) -> None:
        while pending and state.active and pending[0][0] <= limit_ts:
            if pending[0][3].exit_session > last_day:
                break
            settle(heapq.heappop(pending))

    seq = 0
    for trade in window_trades:
        if not state.active:
            break
        settle_until(trade.order_ts)
        if not state.active:
            break
        state.advance_to(trade.session_date)

        if one_trade_per_session and trade.session_date in traded_sessions:
            skipped_policy += 1
            if record_trades:
                records.append(skipped_record(trade, SKIP_TRADING_POLICY))
            continue
        if state.dll_locked:
            skipped_dll += 1
            dll_skip_sessions.add(state.session)
            if record_trades:
                records.append(skipped_record(trade, SKIP_DLL_LOCKOUT))
            continue

        buffer = state.remaining_buffer_usd
        budget = risk_policy.risk_budget_usd(remaining_buffer_usd=buffer, balance_usd=state.balance)
        at_floor = risk_policy.is_floor_binding(buffer)
        risk_values.append(budget)
        if at_floor:
            floor_attempts += 1
            if buffer_at_first_floor is None:
                buffer_at_first_floor = buffer

        rec = (
            PropTradeRecord(
                trade_number=None, setup_id=trade.setup_id, instrument=trade.instrument,
                order_ts=trade.order_ts, exit_ts=trade.exit_ts, status="SKIPPED_INVALID",
                balance_before=state.balance, threshold_before=state.threshold, buffer_before=buffer,
                risk_budget_usd=budget, at_floor=at_floor, gross_r=trade.gross_r,
                balance_after=state.balance, buffer_after=buffer, state_after=state.status,
            )
            if record_trades else None
        )

        sizing = None
        if budget > 0:
            # A batch of overlapping paths sees the same fixed-risk geometry many
            # times.  Cache the *authoritative* sizer result (including an invalid
            # result) by its complete inputs; dynamic policies naturally miss when
            # their account-derived budget changes.
            sizing_key = (trade.instrument, budget, trade.signal_entry_reference, trade.structural_stop_price)
            if _sizing_cache is not None and sizing_key in _sizing_cache:
                sizing = _sizing_cache[sizing_key]
            else:
                try:
                    sizing = size_position(
                        trade.instrument, budget, trade.signal_entry_reference, trade.structural_stop_price
                    )
                except ValueError:
                    sizing = None
                if _sizing_cache is not None:
                    _sizing_cache[sizing_key] = sizing
        if sizing is None and budget > 0:
            skipped_invalid += 1
            if rec is not None:
                records.append(rec)
            continue
        if sizing is None or sizing.contracts <= 0:
            if rec is not None:
                rec.status = "SKIPPED_ZERO_CONTRACTS"
                rec.stop_ticks = None if sizing is None else sizing.sizing_risk_ticks
            skipped_zero += 1
            if rec is not None:
                records.append(rec)
            continue

        net_pnl, fee_usd = slipped_trade_dollar(
            contracts=sizing.contracts,
            instrument=trade.instrument,
            is_buy=trade.side.lower() == "buy",
            outcome_slipped=trade.outcome_slipped,
            fill_price=trade.fill_price,
            exit_price=trade.exit_price,
            fee_profile=fee_profile,
        )
        if not (math.isfinite(net_pnl) and math.isfinite(fee_usd)):
            # Stored outcome lacks usable fill / exit prices: never let a NaN reach the account balance.
            skipped_invalid += 1
            if rec is not None:
                records.append(rec)
            continue
        taken += 1
        traded_sessions.add(trade.session_date)
        contract_values.append(int(sizing.contracts))
        if rec is not None:
            rec.trade_number = taken
            rec.status = "OPEN_AT_END"
            rec.stop_ticks = int(sizing.sizing_risk_ticks)
            rec.contracts = int(sizing.contracts)
            rec.fee_usd = fee_usd
            rec.net_pnl_usd = net_pnl
            records.append(rec)
        key = trade.exit_ts if trade.exit_ts is not None and not pd.isna(trade.exit_ts) else trade.order_ts
        seq += 1
        heapq.heappush(pending, (key, seq, rec, trade, net_pnl))

    # Settle remaining closed trades that fall inside the window (heap order = exit time order).
    while pending and state.active and pending[0][3].exit_session <= last_day:
        settle(heapq.heappop(pending))
    open_at_end = len(pending)
    state.expire()

    if not state.active and state.status != STATUS_EXPIRED:
        outcome_session = state.ended_session
        outcome_day = (outcome_session - start_date).days + 1 if outcome_session else None
        outcome_trades = state.ended_trades_settled
        outcome_ts = state.ended_ts
    else:
        outcome_session, outcome_day, outcome_trades, outcome_ts = None, None, None, None

    result = PropPathResult(
        path_id=path_id,
        start_date=start_date,
        end_date=last_day,
        outcome=state.status,
        failure_reason=state.failure_reason,
        outcome_ts=outcome_ts,
        outcome_session=outcome_session,
        outcome_day=outcome_day,
        outcome_trades=outcome_trades,
        trades_taken=taken,
        trades_settled=state.trades_settled,
        trades_open_at_end=open_at_end,
        skipped_zero_contracts=skipped_zero,
        skipped_invalid=skipped_invalid,
        terminal_balance=state.balance,
        terminal_pnl=round(state.balance - rulebook.starting_balance_usd, 2),
        max_drawdown_usd=state.max_drawdown_usd,
        max_runup_usd=state.max_runup_usd,
        min_remaining_buffer_usd=state.min_remaining_buffer_usd,
        first_setup_id=window_trades[0].setup_id if window_trades else None,
        last_setup_id=window_trades[-1].setup_id if window_trades else None,
        risk_values=risk_values,
        contract_values=contract_values,
        floor_attempts=floor_attempts,
        buffer_at_first_floor=buffer_at_first_floor,
        records=records if record_trades else [],
        skipped_trading_policy=skipped_policy,
        dll_lockouts=state.dll_lockouts,
        dll_lockout_dates=list(state.dll_lockout_sessions),
        skipped_dll_lockout=skipped_dll,
        dll_lockouts_with_skips=len(dll_skip_sessions),
        curve_points=curve_points,
    )
    return result


# ---------------------------------------------------------------------------
# Batch + aggregation
# ---------------------------------------------------------------------------


def simulate_prop_start_paths(
    book: PropTradeBook | Sequence[PropTrade],
    start_dates: Sequence[date],
    rulebook: PropRuleBook,
    risk_policy: RiskPolicy,
    fee_profile: FeeProfile,
    *,
    window_days: int = EVALUATION_WINDOW_DAYS,
    one_trade_per_session: bool = False,
    record_curves: bool = True,
    sizing_cache: dict[tuple[Any, ...], Any] | None = None,
) -> list[PropPathResult]:
    """Evaluate every supplied historical start date (selection/sampling is the caller's job).

    ``sizing_cache`` lets a caller that evaluates many account variants of the same trades share the authoritative sizer's
    results: its key is the sizer's complete inputs, so sharing it can never change a result.
    """
    if not isinstance(book, PropTradeBook):
        book = PropTradeBook(book)
    if sizing_cache is None:
        sizing_cache = {}
    return [
        simulate_prop_evaluation(
            book, start, rulebook, risk_policy, fee_profile, window_days=window_days, path_id=index + 1,
            one_trade_per_session=one_trade_per_session, record_curves=record_curves, _sizing_cache=sizing_cache,
        )
        for index, start in enumerate(start_dates)
    ]


def _quantiles(values: Sequence[float], qs: Sequence[float]) -> list[float | None]:
    if len(values) == 0:
        return [None for _ in qs]
    arr = np.asarray(values, dtype=float)
    return [_r2(np.percentile(arr, q)) for q in qs]


def _dist(values: Sequence[float]) -> dict[str, float | None]:
    p10, p50, p90 = _quantiles(values, (10, 50, 90))
    return {"p10": p10, "median": p50, "p90": p90}


def _nice_width(span: float, target_bins: int = 12) -> float:
    if span <= 0:
        return 1.0
    raw = span / target_bins
    magnitude = 10 ** math.floor(math.log10(raw))
    for factor in (1, 2, 2.5, 5, 10):
        if raw <= factor * magnitude:
            return factor * magnitude
    return 10 * magnitude


def histogram(values: Sequence[float]) -> dict[str, Any]:
    """Fixed-width histogram with the bin width reported (never arbitrary hidden bins)."""
    if len(values) == 0:
        return {"bin_width": None, "bins": []}
    arr = np.asarray(values, dtype=float)
    lo, hi = float(arr.min()), float(arr.max())
    width = _nice_width(hi - lo)
    first = math.floor(lo / width) * width
    count = int(math.floor((hi - first) / width)) + 1
    edges = [first + i * width for i in range(count + 1)]
    idx = np.minimum(((arr - first) // width).astype(int), count - 1)
    counts = np.bincount(idx, minlength=count)
    total = len(arr)
    return {
        "bin_width": width,
        "bins": [
            {"lo": round(edges[i], 2), "hi": round(edges[i + 1], 2),
             "count": int(counts[i]), "pct": round(counts[i] / total * 100.0, 2)}
            for i in range(count)
        ],
    }


DLL_NOTE = (
    "A daily loss limit locks the rest of a session; it does not fail the evaluation. The account stays ACTIVE "
    "and trading resumes the next session."
)


def dll_summary(results: Sequence[PropPathResult], rulebook: PropRuleBook) -> dict[str, Any]:
    """Daily-loss-lockout diagnostics over every evaluation (all zeros when no limit is configured)."""
    n = len(results)
    per_path = np.asarray([r.dll_lockouts for r in results], dtype=int)
    with_lockout = int(np.count_nonzero(per_path))
    sessions_losing = sum(r.dll_lockouts_with_skips for r in results)
    return {
        "enabled": rulebook.daily_loss_limit_usd is not None,
        "limit_usd": rulebook.daily_loss_limit_usd,
        "paths_with_lockout": with_lockout,
        "pct_paths_with_lockout": round(with_lockout / n * 100.0, 2) if n else 0.0,
        "total_lockouts": int(per_path.sum()),
        "mean_lockouts_per_path": round(float(per_path.mean()), 4) if n else 0.0,
        "median_lockouts_per_path": float(np.median(per_path)) if n else 0.0,
        "max_lockouts_per_path": int(per_path.max()) if n else 0,
        "opportunities_skipped": sum(r.skipped_dll_lockout for r in results),
        # A lockout late in a session may leave no further opportunity to skip: these are the ones that cost trades.
        "sessions_losing_opportunities": sessions_losing,
        "mean_sessions_losing_opportunities_per_path": round(sessions_losing / n, 4) if n else 0.0,
        "note": DLL_NOTE,
    }


def terminal_balance_distribution(results: Sequence[PropPathResult], rulebook: PropRuleBook) -> dict[str, Any]:
    """Distribution of the ending account balance over the FULL start-path population.

    Every evaluation contributes exactly one value (passed, failed, expired, zero-trade and zero-contract
    paths included), so the histogram total always equals the number of evaluations.  Descriptive only: the
    fitted-normal entry is a reference curve built from the observed mean and standard deviation.
    """
    balances = [r.terminal_balance for r in results]
    by_outcome = {name: [r.terminal_balance for r in results if r.outcome == name] for name in OUTCOME_ORDER}
    return {
        "starting_balance_usd": rulebook.starting_balance_usd,
        "stats": dstats.describe(balances),
        "histogram": dstats.histogram(balances, groups=by_outcome),
        "definitions": (
            "Population moments (ddof = 0). Skewness = m3 / m2^1.5; excess kurtosis = m4 / m2^2 - 3. "
            "Bins: Freedman-Diaconis width, falling back to Scott's when the IQR is zero; equal widths from min to max."
        ),
    }


PERCENTILE_LEVELS = (10, 25, 50, 75, 90)


def build_account_paths(
    results: Sequence[PropPathResult], rulebook: PropRuleBook, *, window_days: int = EVALUATION_WINDOW_DAYS,
) -> dict[str, Any]:
    """Every evaluation's account curve in one compact payload (no path is dropped or sampled).

    ``x`` / ``y`` hold the step points of all paths back to back; path ``i`` owns
    ``[row_offsets[i], row_offsets[i + 1])``.  A point is ``(position on the calendar-day axis, balance)``:
    the start at ``0``, then the balance after each settled trade (``session_day_position``: the session's
    day offset from the start date plus the fraction of that session elapsed), then, for an expired
    evaluation, a final point at ``window_days``.  The balance holds between points and an ended evaluation
    holds its terminal balance to the right edge; ``end_x`` is where each one ended.  The simulator is the
    only author of these points.

    ``percentile_bands`` are cross-sectional percentiles over all evaluations of the balance at each day
    boundary ``x = 0 .. window_days`` (an ended evaluation holds its terminal balance), so they describe the
    same population as the paths.  Day ``0`` is the starting balance for everyone.
    """
    n = len(results)
    xs: list[float] = []
    ys: list[float] = []
    row_offsets = [0]
    end_x: list[float] = []
    boundaries = list(range(window_days + 1))
    grid = np.empty((n, len(boundaries)), dtype=float)
    for i, result in enumerate(results):
        points = result.curve(rulebook.starting_balance_usd)
        xs.extend(p[0] for p in points)
        ys.extend(p[1] for p in points)
        row_offsets.append(len(xs))
        end_x.append(result.end_x)
        cursor, balance = 0, points[0][1]
        for boundary in boundaries:
            while cursor < len(points) and points[cursor][0] <= boundary:
                balance = points[cursor][1]
                cursor += 1
            grid[i, boundary] = balance
    bands: dict[str, Any] = {"x": boundaries, "quantiles": list(PERCENTILE_LEVELS), "values": {}}
    if n:
        for level, row in zip(PERCENTILE_LEVELS, np.percentile(grid, PERCENTILE_LEVELS, axis=0)):
            bands["values"][f"p{level}"] = [round(float(v), 2) for v in row]
    return {
        "format": "step_points_csr_v2",
        "window_days": window_days,
        "path_count": n,
        "starting_balance_usd": rulebook.starting_balance_usd,
        "path_ids": [r.path_id for r in results],
        "end_x": end_x,
        "row_offsets": row_offsets,
        "x": xs,
        "y": ys,
        "percentile_bands": bands,
        "reference_lines": {
            "starting_balance_usd": rulebook.starting_balance_usd,
            "profit_target_balance_usd": rulebook.target_balance_usd,
            "initial_failure_threshold_usd": rulebook.initial_threshold_usd,
            "trailing_lock_threshold_usd": rulebook.trailing_lock_threshold_usd,
        },
    }


def aggregate_prop_results(
    results: Sequence[PropPathResult],
    rulebook: PropRuleBook,
    risk_policy: RiskPolicy,
) -> dict[str, Any]:
    """Summary statistics over a batch of evaluation windows (descriptive; not a probability)."""
    n = len(results)
    if n == 0:
        return {"evaluations": 0}
    outcomes = [r.outcome for r in results]
    counts = {name: outcomes.count(name) for name in OUTCOME_ORDER}
    pct = {name: round(counts[name] / n * 100.0, 2) for name in OUTCOME_ORDER}
    mode = categorical_mode(outcomes, order=OUTCOME_ORDER)

    passed = [r for r in results if r.outcome == STATUS_PASSED]
    failed = [r for r in results if r.outcome == STATUS_FAILED]
    terminal = [r.terminal_pnl for r in results]
    drawdowns = [r.max_drawdown_usd for r in results]
    runups = [r.max_runup_usd for r in results]
    settled = [r.trades_settled for r in results]

    all_risks = [v for r in results for v in r.risk_values]
    all_contracts = [v for r in results for v in r.contract_values]
    attempts = len(all_risks)
    floor_attempts = sum(r.floor_attempts for r in results)
    windows_with_trades = [r for r in results if r.risk_values]
    floor_windows = [r for r in windows_with_trades if r.floor_attempts > 0]

    # MLL is the only terminal failure rule; a daily loss limit locks a session but never fails an account.
    failure_reasons: dict[str, Any] = {}
    if failed:
        count = sum(1 for r in failed if r.failure_reason == FAIL_MLL)
        failure_reasons[FAIL_MLL] = {"count": count, "pct": round(count / len(failed) * 100.0, 1)}

    starting_budget = risk_policy.risk_budget_usd(
        remaining_buffer_usd=rulebook.max_loss_usd, balance_usd=rulebook.starting_balance_usd
    )
    risk_p10, risk_med, risk_p90 = _quantiles(all_risks, (10, 50, 90))
    con_p10, con_med, con_p90 = _quantiles(all_contracts, (10, 50, 90))
    t_p10, t_med, t_p90 = _quantiles(settled, (10, 50, 90))
    mean_pnl = _r2(np.mean(terminal))

    return {
        "evaluations": n,
        "counts": counts,
        "pct": pct,
        "pct_note": "Descriptive frequencies over overlapping historical windows, not a probability of passing.",
        "mode": mode,
        "pass_days": {**_dist([r.outcome_day for r in passed]), "n": len(passed)},
        "fail_days": {**_dist([r.outcome_day for r in failed]), "n": len(failed)},
        "trades_per_evaluation": {"p10": t_p10, "median": t_med, "p90": t_p90},
        "trades_to_pass_median": _quantiles([r.outcome_trades for r in passed], (50,))[0],
        "trades_to_fail_median": _quantiles([r.outcome_trades for r in failed], (50,))[0],
        "terminal_pnl": {"mean": mean_pnl, **_dist(terminal)},
        "max_drawdown_usd": {
            "median": _quantiles(drawdowns, (50,))[0],
            "p90": _quantiles(drawdowns, (90,))[0],
            "worst": _r2(max(drawdowns)),
        },
        "max_runup_usd": {
            "median": _quantiles(runups, (50,))[0],
            "p90": _quantiles(runups, (90,))[0],
        },
        "risk": {
            "starting_budget_usd": _r2(starting_budget),
            "attempts": attempts,
            "mean": _r2(np.mean(all_risks)) if attempts else None,
            "median": risk_med, "p10": risk_p10, "p90": risk_p90,
            "min": _r2(min(all_risks)) if attempts else None,
            "max": _r2(max(all_risks)) if attempts else None,
            "pct_trades_at_floor": round(floor_attempts / attempts * 100.0, 1) if attempts else None,
            "pct_evaluations_hitting_floor": (
                round(len(floor_windows) / len(windows_with_trades) * 100.0, 1) if windows_with_trades else None
            ),
            "median_buffer_at_first_floor_usd": _quantiles(
                [r.buffer_at_first_floor for r in floor_windows], (50,)
            )[0],
        },
        "contracts": {
            "median": con_med, "p10": con_p10, "p90": con_p90,
            "skipped_zero_contracts": sum(r.skipped_zero_contracts for r in results),
            "skipped_invalid": sum(r.skipped_invalid for r in results),
            "trades_open_at_end": sum(r.trades_open_at_end for r in results),
        },
        "failure_reasons": failure_reasons,
        # Layer counts summed over every evaluation (overlapping windows count a trade once per window):
        # opportunities that reached sizing, trades taken, and why others were skipped.
        "trade_layers": {
            "attempts": attempts,
            "taken": sum(r.trades_taken for r in results),
            "settled": sum(r.trades_settled for r in results),
            "skipped_zero_contracts": sum(r.skipped_zero_contracts for r in results),
            "skipped_invalid": sum(r.skipped_invalid for r in results),
            "skipped_trading_policy": sum(r.skipped_trading_policy for r in results),
            "skipped_dll_lockout": sum(r.skipped_dll_lockout for r in results),
        },
        "dll": dll_summary(results, rulebook),
        "zero_trade_windows": sum(1 for r in results if not r.risk_values),
        "terminal_balance_distribution": terminal_balance_distribution(results, rulebook),
        "terminal_pnl_distribution": histogram(terminal),
        "max_drawdown_distribution": histogram(drawdowns),
        "outcome_distribution": [
            {"outcome": name, "count": counts[name], "pct": pct[name]} for name in OUTCOME_ORDER
        ],
    }


def representative_prop_paths(
    results: Sequence[PropPathResult],
    book: PropTradeBook,
    rulebook: PropRuleBook,
    risk_policy: RiskPolicy,
    fee_profile: FeeProfile,
    *,
    one_trade_per_session: bool = False,
) -> list[dict[str, Any]]:
    """Labelled account curves chosen by explicit, deterministic rules (not cherry-picked)."""
    if not results:
        return []
    chosen: list[tuple[str, str, PropPathResult]] = []

    def pick(label: str, rule: str, candidates: Sequence[PropPathResult], key) -> None:
        if candidates:
            chosen.append((label, rule, min(candidates, key=key)))

    passed = [r for r in results if r.outcome == STATUS_PASSED]
    failed = [r for r in results if r.outcome == STATUS_FAILED]
    pick("Fastest pass", "Passed evaluation with the fewest calendar days (earliest start breaks ties)",
         passed, lambda r: (r.outcome_day, r.start_date))
    pick("Fastest fail", "Failed evaluation with the fewest calendar days (earliest start breaks ties)",
         failed, lambda r: (r.outcome_day, r.start_date))
    pnl = np.asarray([r.terminal_pnl for r in results], dtype=float)
    for label, q in (("Weak (10th pct P&L)", 10), ("Median P&L", 50), ("Strong (90th pct P&L)", 90)):
        target = float(np.percentile(pnl, q))
        pick(label, f"Window whose terminal P&L is closest to the {q}th percentile (earliest start breaks ties)",
             results, lambda r, t=target: (abs(r.terminal_pnl - t), r.start_date))

    out: list[dict[str, Any]] = []
    for label, rule, res in chosen:
        detailed = simulate_prop_evaluation(
            book, res.start_date, rulebook, risk_policy, fee_profile, path_id=res.path_id, record_trades=True,
            one_trade_per_session=one_trade_per_session,
        )
        out.append({
            "label": label, "selection_rule": rule, "start_date": str(res.start_date),
            "outcome": res.outcome, "terminal_pnl": round(res.terminal_pnl, 2),
            "curve": detailed.curve(rulebook.starting_balance_usd),
        })
    return out


# ---------------------------------------------------------------------------
# Candidate-level orchestration
# ---------------------------------------------------------------------------


def load_prop_trades(
    con: duckdb.DuckDBPyConnection,
    *,
    setup_ids: Iterable[str],
    target_r: float,
    penalty_profile: str,
    execution_model_version: str = "v1",
    resolution: str = "1m",
    direction_mode: str = "original",
) -> PropTradeBook:
    """Candidate trades from the same stored results the Candidate Execution engine reads.

    ``direction_mode`` selects which stored replay the account trades: ``original`` reads
    ``fixed_r_results`` / ``slipped_fixed_r_results``; ``reverse`` reads ``reverse_fixed_r_results`` /
    ``reverse_slipped_fixed_r_results`` -- the reversed trade geometry (mirrored stop, opposite side) replayed
    by the existing engine.  The two directions never stand in for each other: a missing direction is a
    :class:`ReplayCoverageMissingError`, never a fallback and never synthesised.
    """
    norm_dir = str(direction_mode).strip().lower()
    if norm_dir not in ("original", "reverse"):
        raise ValueError(f"direction_mode must be 'original' or 'reverse', got '{direction_mode}'")
    reverse = norm_dir == "reverse"
    ids = {str(s) for s in setup_ids}
    profile = get_slippage_profile(penalty_profile)
    gross = load_direction_slipped_results(
        con, direction_mode=norm_dir, target_r=target_r, slippage_profile="zero",
        execution_model_version=execution_model_version, resolution=resolution)
    slipped = load_direction_slipped_results(
        con, direction_mode=norm_dir, target_r=target_r, slippage_profile=profile.name,
        execution_model_version=execution_model_version, resolution=resolution)
    gross_table = "reverse_fixed_r_results" if reverse else "fixed_r_results"
    slipped_table = "reverse_slipped_fixed_r_results" if reverse else "slipped_fixed_r_results"
    label = "Reverse" if reverse else "Original"
    if gross.empty:
        raise ReplayCoverageMissingError(
            f"No {label} gross outcomes found in {gross_table} for target_r={target_r}, version={execution_model_version}.",
            table=gross_table, direction_mode=norm_dir, target_r=float(target_r),
            remedy=("Generate the stored Reverse replay (batch_run_reverse_fixed_r) for this target." if reverse else None),
        )
    if slipped.empty:
        raise ReplayCoverageMissingError(
            f"No {label} slipped outcomes found in {slipped_table} for target_r={target_r}, profile='{profile.name}'. "
            + ("" if reverse else "Please run batch population first."),
            table=slipped_table, direction_mode=norm_dir, target_r=float(target_r), profile=profile.name,
            remedy=REVERSE_EXECUTION_REMEDY.format(target=f"{float(target_r):g}") if reverse else None,
        )
    gross = gross[gross["setup_id"].isin(ids)][["setup_id", "outcome", "effective_target_r"]].rename(
        columns={"outcome": "outcome_gross", "effective_target_r": "gross_effective_target_r"}
    )
    slipped = slipped[slipped["setup_id"].isin(ids)]
    merged = slipped.merge(gross, on="setup_id", how="inner")
    merged = merged[merged["outcome_gross"].isin(["WIN", "LOSS", "AMBIGUOUS", "NO_EXIT"])]
    if merged.empty:
        return PropTradeBook([])

    sessions = con.execute(
        "SELECT setup_id, session_date FROM setups_sequenced WHERE setup_id IN (SELECT unnest(?))",
        [list(merged["setup_id"])],
    ).df()
    session_by_id = {str(r.setup_id): pd.to_datetime(r.session_date).date() for r in sessions.itertuples()}

    order_ts = pd.to_datetime(merged["order_creation_ts"], utc=True)
    exit_ts = pd.to_datetime(merged["exit_time"], utc=True)
    trades: list[PropTrade] = []
    for idx, row in enumerate(merged.itertuples(index=False)):
        sid = str(row.setup_id)
        if sid not in session_by_id:
            continue
        o_ts = order_ts.iloc[idx]
        e_ts = exit_ts.iloc[idx]
        has_exit = not pd.isna(e_ts)
        eff_r = float(row.gross_effective_target_r) if pd.notna(row.gross_effective_target_r) else float(target_r)
        gross_r = eff_r if row.outcome_gross == "WIN" else (-1.0 if row.outcome_gross == "LOSS" else 0.0)
        trades.append(PropTrade(
            setup_id=sid,
            session_date=session_by_id[sid],
            order_ts=o_ts,
            exit_ts=e_ts if has_exit else None,
            exit_session=cme_session_date(e_ts) if has_exit else session_by_id[sid],
            instrument=str(row.instrument).upper(),
            side=str(row.side),
            signal_entry_reference=float(row.signal_entry_reference),
            structural_stop_price=float(row.structural_stop_price),
            outcome_gross=str(row.outcome_gross),
            gross_r=gross_r,
            outcome_slipped=str(row.outcome),
            fill_price=float(row.fill_price) if pd.notna(row.fill_price) else float("nan"),
            exit_price=float(row.exit_price) if pd.notna(row.exit_price) else float("nan"),
        ))
    return PropTradeBook(trades)


# Outcomes that become account trades under a managed exit: the decided ones, the ambiguous / unresolved ones (booked as
# fee-only trades exactly as in the stored replay), never INVALID_AT_ENTRY / NO_DATA.
MANAGED_TRADE_OUTCOMES = ("WIN", "LOSS", "BREAK_EVEN", "MANAGED_EXIT", "AMBIGUOUS", "NO_EXIT")


def trade_book_mix(book: "PropTradeBook") -> dict[str, Any]:
    """How a trade book's trades ended (by the outcome the account books), so ambiguity is never hidden.

    ``AMBIGUOUS`` trades are those where the one-minute bars cannot say which of two events came first (stop and target in
    one bar; break-even's established arming-bar rules); the account books them flat, minus fees.  ``NO_EXIT`` trades were
    still open at the replay boundary.  A large share of either is worth knowing before trusting a deployment.
    """
    counts: dict[str, int] = {}
    for trade in book.trades:
        counts[trade.outcome_slipped] = counts.get(trade.outcome_slipped, 0) + 1
    total = len(book.trades)

    def pct(name: str) -> float | None:
        return round(counts.get(name, 0) / total * 100.0, 2) if total else None

    return {"trades": total, "counts": dict(sorted(counts.items())), "ambiguous_pct": pct("AMBIGUOUS"), "no_exit_pct": pct("NO_EXIT")}


def _gross_r(outcome: Any, target_r: float) -> float:
    """Informational gross R of a zero-penalty managed outcome (the account books dollars from the slipped prices)."""
    name = str(outcome.outcome)
    if name == "WIN":
        value = outcome.effective_target_r
        return float(value) if value is not None and not pd.isna(value) else float(target_r)
    if name == "LOSS":
        return -1.0
    if name == "MANAGED_EXIT" and outcome.exit_price is not None and outcome.fill_price is not None and outcome.risk_points:
        move = (outcome.exit_price - outcome.fill_price) if str(outcome.side).lower() == "buy" else (outcome.fill_price - outcome.exit_price)
        return round(float(move) / float(outcome.risk_points), 4)
    return 0.0


def load_replayed_prop_trades(
    con: duckdb.DuckDBPyConnection,
    *,
    setup_ids: Iterable[str],
    target_r: float,
    exit_management: ExitManagement,
    penalty_profile: str,
    direction_mode: str = "original",
    execution_model_version: str = "v1",
    resolution: str = "1m",
    source: ManagedReplaySource | None = None,
) -> PropTradeBook:
    """Account trades for fixed or managed exits from canonical one-minute bars (nothing persisted).

    Mirrors :func:`load_prop_trades`: the zero-penalty replay decides which opportunities are trades (and their gross R),
    the replay under ``penalty_profile`` supplies the fill / exit prices the account books dollars from.  Both come from the
    one shared replay state machine, so entry slippage, stop / target slippage and the managed stop rules are exactly those
    used everywhere else.  ``source`` lets a caller reuse one set of loaded bars across many exit configurations.
    The returned book carries ``managed_coverage`` (setups without bars replay as NO_DATA and are never traded; they are
    counted, not hidden).
    """
    norm_dir = str(direction_mode).strip().lower()
    if norm_dir not in ("original", "reverse"):
        raise ValueError(f"direction_mode must be 'original' or 'reverse', got '{direction_mode}'")
    require_managed_resolution(resolution, execution_model_version)
    exit_management.validate_against_target(target_r)
    penalty = get_slippage_profile(penalty_profile)
    ids = [str(s) for s in setup_ids]
    replay = source or ManagedReplaySource(con, ids, resolution=resolution)
    gross = replay.outcomes(direction_mode=norm_dir, target_r=target_r, exit_management=exit_management, slippage="zero")
    slipped = gross if penalty.name == "zero" else replay.outcomes(
        direction_mode=norm_dir, target_r=target_r, exit_management=exit_management, slippage=penalty,
    )
    wanted = set(ids) if source is not None else None      # a shared source may hold more setups than this caller's set
    trades: list[PropTrade] = []
    for g, s in zip(gross, slipped):
        if g.outcome not in MANAGED_TRADE_OUTCOMES or (wanted is not None and str(g.setup_id) not in wanted):
            continue
        sid = str(g.setup_id)
        session = pd.to_datetime(replay.session_date_of(sid)).date()
        order_ts = pd.to_datetime(s.order_creation_ts, utc=True)
        has_exit = s.exit_time is not None and not pd.isna(s.exit_time)
        exit_ts = pd.to_datetime(s.exit_time, utc=True) if has_exit else None
        trades.append(PropTrade(
            setup_id=sid,
            session_date=session,
            order_ts=order_ts,
            exit_ts=exit_ts,
            exit_session=cme_session_date(exit_ts) if has_exit else session,
            instrument=str(s.instrument).upper(),
            side=str(s.side),
            signal_entry_reference=float(s.signal_entry_reference),
            structural_stop_price=float(s.structural_stop_price),
            outcome_gross=str(g.outcome),
            gross_r=_gross_r(g, target_r),
            outcome_slipped=str(s.outcome),
            fill_price=float(s.fill_price) if s.fill_price is not None and not pd.isna(s.fill_price) else float("nan"),
            exit_price=float(s.exit_price) if s.exit_price is not None and not pd.isna(s.exit_price) else float("nan"),
        ))
    book = PropTradeBook(trades)
    book.managed_coverage = replay.coverage()
    book.replay_quality = {
        "eligible": len(gross),
        "gross_counts": dict(Counter(g.outcome for g in gross)),
        "slipped_counts": dict(Counter(s.outcome for s in slipped)),
    }
    return book


def load_managed_prop_trades(con, *, setup_ids, target_r, exit_management, penalty_profile,
                            direction_mode="original", execution_model_version="v1", resolution="1m", source=None):
    """Existing managed-only API; conversion delegates to the shared on-demand replay adapter."""
    if not exit_management.is_managed:
        raise ValueError("load_managed_prop_trades needs a managed exit; the fixed target uses the stored results")
    return load_replayed_prop_trades(
        con, setup_ids=setup_ids, target_r=target_r, exit_management=exit_management,
        penalty_profile=penalty_profile, direction_mode=direction_mode,
        execution_model_version=execution_model_version, resolution=resolution, source=source,
    )


def resolve_prop_config(
    rulebook: PropRuleBook | Mapping[str, Any] | None,
    risk_policy: RiskPolicy | Mapping[str, Any] | None,
) -> tuple[PropRuleBook, RiskPolicy]:
    if rulebook is None:
        rulebook = PROP_RULEBOOK_PRESETS["custom_50k"]
    elif isinstance(rulebook, Mapping):
        rulebook = PropRuleBook.from_mapping(rulebook)
    if risk_policy is None:
        risk_policy = RISK_POLICY_PRESETS[CURRENT_RISK_PRESET_ID][1]
    elif isinstance(risk_policy, Mapping):
        risk_policy = risk_policy_from_mapping(risk_policy)
    return rulebook, risk_policy


def simulate_universe_prop_paths(
    con: duckdb.DuckDBPyConnection,
    universe: WindowUniverse,
    *,
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
    rulebook: PropRuleBook | Mapping[str, Any] | None = None,
    risk_policy: RiskPolicy | Mapping[str, Any] | None = None,
    fee_profile: str = "prop_firm_standard",
    penalty_profile: str = "moderate",
    compare_rulebooks: Sequence[PropRuleBook | Mapping[str, Any]] | None = None,
    detail_start_date: date | str | None = None,
    include_paths: bool = True,
    one_trade_per_session: bool = False,
    exit_management: ExitManagement | None = None,
    managed_source: ManagedReplaySource | None = None,
) -> dict[str, Any]:
    """Prop-evaluation analysis over already-resolved matches and the Stage 7 historical window universe.

    The one Prop simulation path: frozen candidates and saved SetupDefinitions both reach it through a
    :class:`WindowUniverse`; it knows nothing about where the matches came from.  The universe must be
    resolved under the Original lens (the window universe is lens-independent: the same opportunities and
    start dates serve Original and Reverse; only the stored execution outcomes differ).

    ``exit_management`` selects a managed exit (break-even, trailing stops, profit lock): its trades are generated from the
    canonical one-minute bars by the shared replay state machine instead of read from the stored fixed-R tables.  The plain
    fixed target (``None`` / ``fixed_target``) keeps reading the stored results.  It is exclusive with the legacy
    ``break_even_trigger_r`` lens, which stays unsupported here.
    """
    book_cfg, policy = resolve_prop_config(rulebook, risk_policy)
    fees = get_fee_profile(fee_profile)
    penalty = get_slippage_profile(penalty_profile)

    norm_dir, be_r = normalize_lens(direction_mode, break_even_trigger_r)
    managed = exit_management if exit_management is not None and exit_management.is_managed else None
    if managed is not None and be_r is not None:
        raise ValueError("Give either break_even_trigger_r or exit_management, not both")
    # Original and Reverse are both account-simulated; break-even has no stored fee/penalty-adjusted dollars.
    lens_supported = be_r is None
    base: dict[str, Any] = {
        "simulator_version": PROP_SIMULATOR_VERSION,
        "rule_description": universe.rule_description,
        "target_r": universe.target_r,
        "period_scope": universe.period_scope,
        "direction_mode": norm_dir,
        "break_even_trigger_r": be_r,
        "window_days": EVALUATION_WINDOW_DAYS,
        "eligible_start_count": len(universe.eligible_starts),
        "selected_start_count": len(universe.selected_starts),
        "available_data_start": str(universe.coverage_start),
        "available_data_end": str(universe.coverage_end),
        "rulebook": book_cfg.to_dict(),
        "risk_policy": policy.to_dict(),
        "risk_policy_label": policy.describe(),
        "fee_profile": fees.name,
        "penalty_profile": penalty.name,
        "equity_model": "Realised balance after each closed trade; intratrade unrealised equity is not modelled.",
    }
    if managed is not None:
        base["exit_management"] = managed.to_dict()

    if not lens_supported:
        return {**base, "prop_supported": False, "prop_notice": PROP_UNSUPPORTED_LENS_NOTICE,
                "summary": None, "paths": []}
    if not universe.eligible_starts:
        return {**base, "prop_supported": True, "prop_notice": None, "summary": None, "paths": [],
                "status_message": f"No eligible {EVALUATION_WINDOW_DAYS}-day start dates in "
                                  f"'{universe.period_scope}' period."}

    if managed is not None:
        book = load_managed_prop_trades(
            con, setup_ids=universe.matching_setup_ids, target_r=universe.target_r, exit_management=managed,
            penalty_profile=penalty.name, direction_mode=norm_dir,
            execution_model_version=universe.execution_model_version, resolution=universe.resolution,
            source=managed_source,
        )
        base["managed_replay"] = {**(getattr(book, "managed_coverage", None) or {}), "outcome_mix": trade_book_mix(book)}
    else:
        book = load_prop_trades(
            con, setup_ids=universe.matching_setup_ids, target_r=universe.target_r,
            penalty_profile=penalty.name, execution_model_version=universe.execution_model_version,
            resolution=universe.resolution, direction_mode=norm_dir,
        )

    if detail_start_date is not None:
        start = pd.to_datetime(str(detail_start_date)).date()
        if start not in set(universe.eligible_starts):
            raise ValueError(f"{start} is not an eligible {EVALUATION_WINDOW_DAYS}-day start date.")
        detail = simulate_prop_evaluation(
            book, start, book_cfg, policy, fees, record_trades=True, one_trade_per_session=one_trade_per_session
        )
        return {**base, "prop_supported": True, "prop_notice": None,
                "detail": detail.detail_dict(book_cfg.starting_balance_usd)}

    results = simulate_prop_start_paths(
        book, universe.selected_starts, book_cfg, policy, fees, one_trade_per_session=one_trade_per_session
    )
    summary = aggregate_prop_results(results, book_cfg, policy)
    out = {
        **base,
        "prop_supported": True,
        "prop_notice": None,
        "trade_count": len(book),
        "summary": summary,
        "representative_paths": representative_prop_paths(
            results, book, book_cfg, policy, fees, one_trade_per_session=one_trade_per_session
        ),
        "paths": [r.row_dict() for r in results] if include_paths else [],
        "account_paths": build_account_paths(results, book_cfg) if include_paths else None,
        "status_message": (
            f"Evaluated {len(results)} historical {EVALUATION_WINDOW_DAYS}-day start windows "
            f"({len(universe.eligible_starts)} eligible)."
        ),
    }
    if compare_rulebooks:
        comparison = []
        for item in compare_rulebooks:
            cfg, _ = resolve_prop_config(item, policy)
            res = simulate_prop_start_paths(
                book, universe.selected_starts, cfg, policy, fees, one_trade_per_session=one_trade_per_session
            )
            agg = aggregate_prop_results(res, cfg, policy)
            comparison.append({"rulebook": cfg.to_dict(), "summary": agg})
        out["comparison"] = comparison
    return out


def simulate_candidate_prop_paths(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    candidate_id: str,
    *,
    target_r: float | None = None,
    period_scope: str = "confirmation",
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
    requested_paths: int | str | None = None,
    rulebook: PropRuleBook | Mapping[str, Any] | None = None,
    risk_policy: RiskPolicy | Mapping[str, Any] | None = None,
    fee_profile: str = "prop_firm_standard",
    penalty_profile: str = "moderate",
    compare_rulebooks: Sequence[PropRuleBook | Mapping[str, Any]] | None = None,
    detail_start_date: date | str | None = None,
    include_paths: bool = True,
) -> dict[str, Any]:
    """Compatibility adapter: Prop Evaluation for a frozen candidate.

    Resolves the candidate's matches and period into a :class:`WindowUniverse` and runs the shared
    :func:`simulate_universe_prop_paths`; it contains no simulation logic of its own.
    """
    norm_dir, be_r = normalize_lens(direction_mode, break_even_trigger_r)
    # The window universe is lens-independent (same matches, same start dates for Original and Reverse) and
    # break-even is never account-simulated, so it is resolved under the Original lens either way.
    universe: WindowUniverse = resolve_window_universe(
        con, run_id, candidate_id,
        target_r=target_r, period_scope=period_scope, direction_mode="original",
        break_even_trigger_r=None, requested_paths=requested_paths,
    )
    out = simulate_universe_prop_paths(
        con, universe,
        direction_mode=norm_dir, break_even_trigger_r=be_r,
        rulebook=rulebook, risk_policy=risk_policy,
        fee_profile=fee_profile, penalty_profile=penalty_profile,
        compare_rulebooks=compare_rulebooks, detail_start_date=detail_start_date, include_paths=include_paths,
    )
    return {"run_id": run_id, "candidate_id": candidate_id, **out}
