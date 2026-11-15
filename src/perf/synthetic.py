"""Synthetic study generator shaped like the real Baseline / Sensitivity workloads.

Used by the profiling and benchmark harness and by the serial/parallel parity tests.  Nothing here reads a database or
any market data: every number is drawn from a seeded generator, so a given ``(preset, seed)`` is the same study on every
machine.

The study mirrors what the real random-trial loop holds in memory: chronologically ordered opportunities, an immutable
``PropTradeBook`` per ``(exit policy, direction)`` built from them, frozen evaluation start lists for a Discovery and a
Confirmation period, and one account rulebook / risk policy / fee profile.  Trade geometry, instrument mix, outcome mix,
ambiguous and open trades, overlapping settlements and multi-session holds are all represented so account paths have
realistic, variable lengths and every branch of the account loop (DLL lockout, zero-contract skips, MLL fails, passes) is
exercised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
import random
from typing import Any

import pandas as pd

from src.replay.fees import FeeProfile, get_fee_profile
from src.research.prop_simulator import (
    PropRuleBook,
    PropTrade,
    PropTradeBook,
    RemainingBufferRiskPolicy,
    RiskPolicy,
    TRAILING_EOD,
    cme_session_date,
)

TICK = 0.25
TICK_VALUE = {"ES": 12.5, "NQ": 5.0}
POINT_VALUE = {"ES": 50.0, "NQ": 20.0}


@dataclass(frozen=True)
class Preset:
    opportunities: int
    sessions: int
    discovery_starts: int
    confirmation_starts: int
    policies: tuple[str, ...] = ("selected", "fixed_2r")


PRESETS: dict[str, Preset] = {
    # unit tests: finishes in milliseconds
    "tiny": Preset(opportunities=120, sessions=90, discovery_starts=14, confirmation_starts=10),
    # quick profile on a laptop
    "small": Preset(opportunities=900, sessions=600, discovery_starts=220, confirmation_starts=160),
    # the shape of the real Baseline study: ~2,300 eligible opportunities, ~1,100 Discovery and 898 Confirmation starts
    "baseline": Preset(opportunities=2300, sessions=2200, discovery_starts=1100, confirmation_starts=898),
    # the shape of S3 / Sensitivity: three exit policies over the same universe
    "sensitivity": Preset(opportunities=2300, sessions=2200, discovery_starts=1100, confirmation_starts=898,
                          policies=("fixed_2r", "fixed_3r", "managed_3r")),
}

# Outcome mixes (probabilities of WIN, LOSS, AMBIGUOUS, NO_EXIT, MANAGED_EXIT).  Fixed 2R wins more often than fixed 3R;
# the managed policy converts some losses and wins into managed exits.  Reverse is slightly worse than Original, as a
# real mirrored book is for a selected edge.
_MIX = {
    ("selected", "original"): (0.25, 0.60, 0.05, 0.01, 0.09),
    ("selected", "reverse"): (0.22, 0.64, 0.05, 0.01, 0.08),
    ("fixed_2r", "original"): (0.32, 0.62, 0.05, 0.01, 0.0),
    ("fixed_2r", "reverse"): (0.30, 0.64, 0.05, 0.01, 0.0),
    ("fixed_3r", "original"): (0.24, 0.70, 0.05, 0.01, 0.0),
    ("fixed_3r", "reverse"): (0.22, 0.72, 0.05, 0.01, 0.0),
    ("managed_3r", "original"): (0.20, 0.55, 0.05, 0.01, 0.19),
    ("managed_3r", "reverse"): (0.18, 0.58, 0.05, 0.01, 0.18),
}
_TARGET_R = {"selected": 3.0, "fixed_2r": 2.0, "fixed_3r": 3.0, "managed_3r": 3.0}


@dataclass
class SyntheticStudy:
    """Everything the random-trial loop needs, with no database behind it."""

    seed: int
    preset: str
    ids: list[str]
    canonical_sides: dict[str, str]
    books: dict[str, dict[str, PropTradeBook]]            # policy -> {"original": book, "reverse": book}
    starts: dict[str, list[date]]                         # period -> frozen evaluation starts
    rulebook: PropRuleBook
    risk_policy: RiskPolicy
    fee_profile: FeeProfile
    one_trade_per_session: bool = False
    meta: dict[str, Any] = field(default_factory=dict)
    _evaluator: Any = field(default=None, repr=False, compare=False)

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state["_evaluator"] = None                           # per-process compile cache: rebuilt in each worker
        return state

    def fast_evaluator(self) -> Any:
        from src.perf import modes
        from src.perf.accounts import AccountEvaluator
        if self._evaluator is None:
            self._evaluator = AccountEvaluator(self.fee_profile, settings=modes.PerfSettings(mode=modes.MODE_FAST))
        return self._evaluator

    @property
    def evaluations_per_trial(self) -> int:
        return sum(len(v) for v in self.starts.values()) * len(self.books)


def _weekdays(first: date, count: int) -> list[date]:
    out, day = [], first
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += timedelta(days=1)
    return out


def _round_tick(price: float) -> float:
    return round(round(price / TICK) * TICK, 2)


def _make_book(rng: random.Random, opps: list[dict], policy: str, direction: str) -> PropTradeBook:
    probs = _MIX[(policy, direction)]
    target = _TARGET_R[policy]
    trades: list[PropTrade] = []
    for opp in opps:
        if rng.random() < 0.03:                              # unavailable / invalid in this direction
            continue
        buy_canonical = opp["side"] == "buy"
        side = ("buy" if buy_canonical else "sell") if direction == "original" else ("sell" if buy_canonical else "buy")
        instrument, entry, risk_ticks = opp["instrument"], opp["entry"], opp["risk_ticks"]
        risk_points = risk_ticks * TICK
        stop = entry - risk_points if side == "buy" else entry + risk_points
        slip = 2 * TICK                                      # two adverse entry ticks, as the "moderate" profile
        fill = entry + slip if side == "buy" else entry - slip
        u = rng.random()
        cumulative, outcome = 0.0, "LOSS"
        for name, p in zip(("WIN", "LOSS", "AMBIGUOUS", "NO_EXIT", "MANAGED_EXIT"), probs):
            cumulative += p
            if u < cumulative:
                outcome = name
                break
        sign = 1.0 if side == "buy" else -1.0
        if outcome == "WIN":
            exit_price = fill + sign * (target * risk_points)
            gross_r, hold = target, rng.randint(5, 240)
        elif outcome == "LOSS":
            exit_price = stop - sign * slip                  # stop fills worse
            gross_r, hold = -1.0, rng.randint(3, 120)
        elif outcome == "MANAGED_EXIT":
            r_multiple = rng.choice((-0.4, 0.0, 0.3, 0.9, 1.6))
            exit_price = fill + sign * (r_multiple * risk_points)
            gross_r, hold = r_multiple, rng.randint(10, 600)
        elif outcome == "AMBIGUOUS":
            exit_price, gross_r, hold = float("nan"), 0.0, rng.randint(1, 3)
        else:                                                # NO_EXIT: still open at the replay boundary
            exit_price, gross_r, hold = float("nan"), 0.0, None
        order_ts = opp["order_ts"]
        exit_ts = None if hold is None else order_ts + pd.Timedelta(minutes=hold)
        exit_session = opp["session"] if exit_ts is None else cme_session_date(exit_ts)
        trades.append(PropTrade(
            setup_id=opp["id"], session_date=opp["session"], order_ts=order_ts, exit_ts=exit_ts, exit_session=exit_session,
            instrument=instrument, side=side, signal_entry_reference=entry, structural_stop_price=stop,
            outcome_gross=outcome, gross_r=gross_r, outcome_slipped=outcome, fill_price=fill,
            exit_price=exit_price if exit_price == exit_price else float("nan")))
    return PropTradeBook(trades)


def build_synthetic_study(preset: str = "small", seed: int = 20260101, *, trailing_mode: str = TRAILING_EOD,
                          daily_loss_limit: float | None = 1_000.0, minimum_days: int = 3,
                          one_trade_per_session: bool = False) -> SyntheticStudy:
    """A reproducible study: ``(preset, seed)`` fully determines every trade, start date and rulebook."""
    spec = PRESETS[preset]
    rng = random.Random(f"{preset}:{seed}")
    sessions = _weekdays(date(2018, 1, 2), spec.sessions)
    chosen = sorted(rng.sample(range(len(sessions)), min(spec.opportunities, len(sessions))))
    # opportunities beyond one-per-session land on a random later minute of an already chosen session
    chosen += [rng.choice(chosen) for _ in range(spec.opportunities - len(chosen))]
    chosen.sort()
    opps: list[dict] = []
    per_session: dict[date, int] = {}
    for index in chosen:
        session = sessions[index]
        n = per_session[session] = per_session.get(session, 0) + 1
        minute = 1 + (n - 1) * rng.randint(8, 40) + rng.randint(0, 6)
        order_ts = (pd.Timestamp(session).tz_localize("America/New_York") + pd.Timedelta(hours=9, minutes=30 + minute)).tz_convert("UTC")
        instrument = "NQ" if rng.random() < 0.64 else "ES"
        base = 15_000.0 if instrument == "NQ" else 4_500.0
        entry = _round_tick(base + rng.uniform(-900, 900))
        risk_ticks = rng.randint(24, 160) if instrument == "NQ" else rng.randint(10, 56)
        opps.append({"session": session, "order_ts": order_ts, "instrument": instrument, "entry": entry,
                     "risk_ticks": risk_ticks, "side": rng.choice(("buy", "sell"))})
    opps.sort(key=lambda o: o["order_ts"])
    for i, opp in enumerate(opps):
        opp["id"] = f"SYN-{opp['session']:%Y%m%d}-{i:05d}"
    ids = [o["id"] for o in opps]
    canonical = {o["id"]: o["side"] for o in opps}

    books: dict[str, dict[str, PropTradeBook]] = {}
    for policy in spec.policies:
        key = "selected" if policy == "selected" else policy
        books[policy] = {d: _make_book(random.Random(f"{preset}:{seed}:{policy}:{d}"), opps, key, d)
                         for d in ("original", "reverse")}

    last_session = sessions[-1] - timedelta(days=30)
    discovery = [s for s in sessions if s < sessions[len(sessions) // 2]][:spec.discovery_starts]
    confirmation = [s for s in sessions if sessions[len(sessions) // 2] <= s <= last_session][:spec.confirmation_starts]
    rulebook = PropRuleBook(
        rulebook_id="synthetic_50k", display_name="Synthetic 50K", starting_balance_usd=50_000.0, profit_target_usd=3_000.0,
        max_loss_usd=2_000.0, trailing_mode=trailing_mode, trailing_lock_threshold_usd=50_000.0 if trailing_mode != "static" else None,
        daily_loss_limit_usd=daily_loss_limit, minimum_trading_days=minimum_days)
    return SyntheticStudy(
        seed=seed, preset=preset, ids=ids, canonical_sides=canonical, books=books,
        starts={"discovery": discovery, "confirmation": confirmation}, rulebook=rulebook,
        risk_policy=RemainingBufferRiskPolicy(3.0, 300.0), fee_profile=get_fee_profile("prop_firm_standard"),
        one_trade_per_session=one_trade_per_session,
        meta={"opportunities": len(ids), "trades_per_book": {p: {d: len(b) for d, b in v.items()} for p, v in books.items()}})
