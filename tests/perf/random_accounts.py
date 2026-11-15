"""Seeded random account worlds for differential tests: books, rulebooks, risk policies and start dates.

The worlds deliberately include the awkward cases an optimised simulator could get wrong: equal timestamps, trades that
settle sessions later or after the window, open (NO_EXIT) trades, NaN prices, zero-tick and unknown-instrument geometry,
NaT/None exit times, every trailing mode with and without a lock, DLL on/off, minimum trading days, passes, MLL fails,
zero-contract skips and the one-trade-per-session policy.
"""

from __future__ import annotations

from dataclasses import fields
from datetime import date, timedelta
import math
import random
from typing import Any

import pandas as pd

from src.research.prop_simulator import (
    FixedDollarRiskPolicy,
    PropRuleBook,
    PropTrade,
    RemainingBufferRiskPolicy,
    cme_session_date,
)
from src.replay.fees import FeeProfile, FeeSchedule, get_fee_profile

OUTCOMES = ("WIN", "LOSS", "AMBIGUOUS", "NO_EXIT", "BREAK_EVEN", "MANAGED_EXIT")


def random_trades(rng: random.Random, *, count: int, first: date = date(2020, 1, 6), span_days: int = 70,
                  tz: str | None = "UTC", awkward: bool = True) -> list[PropTrade]:
    trades: list[PropTrade] = []
    for i in range(count):
        day = first + timedelta(days=rng.randrange(span_days))
        minute = rng.choice((0, 0, 1, 15, 30, 31, 90, 400, 505, 508, 512, 700, 1000))   # ties, the 18:00 session roll, late orders
        order = pd.Timestamp(day).tz_localize("America/New_York") + pd.Timedelta(minutes=9 * 60 + 30 + minute)
        order = order.tz_convert("UTC") if tz == "UTC" else order.tz_localize(None) if tz is None else order
        session = cme_session_date(order if order.tzinfo is not None else order.tz_localize("UTC"))
        instrument = rng.choices(("NQ", "ES", "MES"), weights=(60, 38, 2 if awkward else 0))[0]
        side = rng.choice(("buy", "sell", "Buy"))
        entry = 15_000.0 + rng.uniform(-500, 500) if instrument != "ES" else 4_500.0 + rng.uniform(-200, 200)
        entry = round(entry * 4) / 4
        ticks = rng.choice((0, 1, 4, 12, 24, 60, 150)) if awkward else rng.choice((4, 12, 24, 60, 150))
        stop = entry - ticks * 0.25 if side.lower() == "buy" else entry + ticks * 0.25
        outcome = rng.choices(OUTCOMES, weights=(26, 44, 6, 4, 6, 14))[0]
        fill = entry + (0.5 if side.lower() == "buy" else -0.5)
        sign = 1.0 if side.lower() == "buy" else -1.0
        exit_price = fill + sign * rng.choice((-3.0, -1.0, 0.0, 0.5, 2.0, 6.0, 12.0)) * max(ticks, 1) * 0.25
        hold = rng.choice((1, 3, 20, 120, 480, 1500, 3000, 7000))
        exit_ts: Any = order + pd.Timedelta(minutes=hold)
        if awkward:
            roll = rng.random()
            if roll < 0.05:
                exit_ts = None
            elif roll < 0.08:
                exit_ts = pd.NaT
            elif roll < 0.10:
                exit_ts = order                                                  # exits the instant it enters
            elif roll < 0.12:
                exit_ts = order - pd.Timedelta(minutes=5)                        # exit before entry (bad data)
            if rng.random() < 0.03:
                exit_price = float("nan")
            if rng.random() < 0.02:
                entry = float("nan")
        if outcome == "NO_EXIT" and rng.random() < 0.7:
            exit_ts = None
        if exit_ts is None or exit_ts is pd.NaT:
            exit_session = session
        else:
            exit_session = cme_session_date(exit_ts if exit_ts.tzinfo is not None else exit_ts.tz_localize("UTC"))
        if awkward and rng.random() < 0.04:
            session = session + timedelta(days=rng.choice((-1, 1)))             # a session date that disagrees with the clock
        if awkward and rng.random() < 0.04 and exit_ts is not None and exit_ts is not pd.NaT:
            exit_session = exit_session + timedelta(days=rng.choice((-1, 1)))
        trades.append(PropTrade(
            setup_id=f"R{i:04d}", session_date=session, order_ts=order, exit_ts=exit_ts, exit_session=exit_session,
            instrument=instrument, side=side, signal_entry_reference=entry, structural_stop_price=stop,
            outcome_gross=outcome, gross_r=0.0, outcome_slipped=outcome, fill_price=fill, exit_price=exit_price))
    return trades


def random_rulebook(rng: random.Random) -> PropRuleBook:
    start = rng.choice((25_000.0, 50_000.0, 150_000.0))
    mode = rng.choice(("static", "eod", "realized"))
    max_loss = rng.choice((500.0, 1_000.0, 2_000.0, 4_500.0))
    lock = None if mode == "static" or rng.random() < 0.4 else start - max_loss + rng.choice((0.0, 500.0, 1_000.0, max_loss))
    return PropRuleBook(
        rulebook_id="rnd", display_name="Random", starting_balance_usd=start, profit_target_usd=rng.choice((600.0, 1_500.0, 3_000.0)),
        max_loss_usd=max_loss, trailing_mode=mode, trailing_lock_threshold_usd=lock,
        daily_loss_limit_usd=rng.choice((None, 250.0, 600.0, 1_500.0, 0.8, 1.1, 3.3, 9.9, 25.5)),
        minimum_trading_days=rng.choice((0, 0, 1, 3, 5)))


def random_fee_profile(rng: random.Random) -> FeeProfile:
    """Mostly the bundled profiles; sometimes two-decimal fees whose sums are not exact in binary (``0.1 + 0.7`` style)."""
    if rng.random() < 0.7:
        return get_fee_profile(rng.choice(("prop_firm_standard", "zero_fee", "retail_standard")))
    def schedule() -> FeeSchedule:
        return FeeSchedule(exchange_fee_usd_per_contract_side=rng.choice((0.05, 0.1, 0.35, 0.7, 1.15, 2.01)),
                           broker_commission_usd_per_contract_side=rng.choice((0.0, 0.05, 0.1, 0.7)))
    return FeeProfile(name="rnd_fee", default_schedule=schedule(), instrument_schedules={"ES": schedule(), "NQ": schedule()})


def random_policy(rng: random.Random):
    if rng.random() < 0.35:
        return FixedDollarRiskPolicy(rng.choice((5.0, 60.0, 150.0, 300.0, 900.0)))
    return RemainingBufferRiskPolicy(rng.choice((1.0, 2.0, 3.0, 5.0)), rng.choice((0.0, 50.0, 300.0, 600.0)))


def random_world(seed: int, *, awkward: bool = True, tz: str | None = "UTC"):
    rng = random.Random(seed)
    trades = random_trades(rng, count=rng.choice((0, 1, 5, 30, 90, 220)), tz=tz, awkward=awkward)
    rng.shuffle(trades)                                                             # PropTradeBook must sort them
    first = date(2020, 1, 6)
    starts = [first + timedelta(days=d) for d in range(-3, 75, rng.choice((1, 2, 3)))]
    return {
        "trades": trades, "starts": starts, "rulebook": random_rulebook(rng), "policy": random_policy(rng),
        "fee": random_fee_profile(rng),
        "one_trade_per_session": rng.random() < 0.3,
    }


def same_value(a: Any, b: Any) -> bool:
    """Equality that treats NaN == NaN and NaT == NaT (a dataclass ``==`` does not)."""
    if a is pd.NaT or b is pd.NaT:
        return a is pd.NaT and b is pd.NaT
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same_value(x, y) for x, y in zip(a, b))
    return a == b and type(a) is type(b) if isinstance(a, (int, float, bool)) else a == b


def differences(a: Any, b: Any) -> list[tuple[str, Any, Any]]:
    """Every field in which two ``PropPathResult`` objects differ (empty means identical)."""
    return [(f.name, getattr(a, f.name), getattr(b, f.name)) for f in fields(a)
            if not same_value(getattr(a, f.name), getattr(b, f.name))]
