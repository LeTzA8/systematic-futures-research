"""Next-bar break-even on four synthetic one-minute bars (no market data needed).

Run from the repository root:

    python -m examples.next_bar_break_even

The trade is a synthetic long: entry 5000.00, structural stop 4990.00, so 1R = 10 points = 40 ticks.
Break-even arms at +1R (5010.00) and the hard target is +2R (5020.00).  The numbers are round on purpose;
they are not a strategy.

The rule being shown (see ``src/replay/managed_exit.py``): a stop adjustment is calculated from a completed
bar and becomes live on the NEXT bar.  The bar that reaches the trigger is never stopped out by the new stop.
"""

from __future__ import annotations

import pandas as pd

from src.replay.exit_management import ExitManagement
from src.replay.fixed_r import FixedRPolicy, replay_setup
from src.replay.managed_exit import arm_threshold_ticks, walk_managed_exit
from src.replay.path import BarRecord
from src.replay.ticks import TICK_SIZE, to_ticks
from src.sensitivity.next_bar_be import S3

SETUP = {
    "setup_id": "SYNTHETIC-1", "side": "buy", "instrument": "ES",
    "entry_price": 5000.0, "structural_stop_price": 4990.0,
    "order_creation_ts": "2024-01-15 10:00:00+00:00",
}
TARGET_R = 2.0
BREAK_EVEN = ExitManagement.break_even(1.0)

# (open, high, low, close)
OHLC = [
    (5000.00, 5004.00, 4998.00, 5003.00),   # 0 fill bar: nothing reached
    (5003.00, 5012.00, 4999.00, 5010.00),   # 1 high reaches +1R; low dips back through the entry price
    (5010.00, 5013.00, 5006.00, 5012.00),   # 2 break-even stop (5000) is live; the low stays above it
    (5012.00, 5013.00, 4999.00, 5001.00),   # 3 low trades through 5000: stopped at break-even
]


def make_bars(rows=OHLC):
    start = pd.Timestamp("2024-01-15 10:00:00", tz="UTC")
    return [
        BarRecord(ts_event=start + pd.Timedelta(minutes=i), open=o, high=h, low=l, close=c, volume=1.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]


def replay(bars=None, *, next_bar_be: bool = True):
    """Replay the synthetic trade.  ``next_bar_be=False`` is the default conservative replay (no ambiguity resolver)."""
    policy = FixedRPolicy(target_r=TARGET_R, exit_management=BREAK_EVEN)
    resolver = S3.resolver() if next_bar_be else None
    return replay_setup(SETUP, bars or make_bars(), policy, ambiguity=resolver)


def stop_after_each_bar(bars=None):
    """The stop that will be live on the next bar, after each completed bar, as reported by the walker itself."""
    bars = bars or make_bars()
    fill_ticks = to_ticks(SETUP["entry_price"], TICK_SIZE)
    stop_ticks = to_ticks(SETUP["structural_stop_price"], TICK_SIZE)
    risk_ticks = fill_ticks - stop_ticks
    target_ticks = fill_ticks + arm_threshold_ticks(TARGET_R, risk_ticks)
    walks = [
        walk_managed_exit(
            is_long=True, fill_ticks=fill_ticks, stop_ticks=stop_ticks, target_ticks=target_ticks,
            risk_ticks=risk_ticks, exit_management=BREAK_EVEN, bars=bars[: i + 1],
            resolve_ambiguity=S3.resolver(),
        )
        for i in range(len(bars))
    ]
    return walks


def main() -> None:
    bars = make_bars()
    walks = stop_after_each_bar(bars)
    trigger_price = SETUP["entry_price"] + arm_threshold_ticks(BREAK_EVEN.be_arm_r, 40) * TICK_SIZE

    print("Synthetic long: entry 5000.00, stop 4990.00 (1R = 10.00), break-even at +1R, target +2R (5020.00)\n")
    print(f"{'bar':>3}  {'time':>5}  {'open':>8} {'high':>8} {'low':>8} {'close':>8}  {'stop live in bar':>16}  event")
    live_stop = SETUP["structural_stop_price"]
    previously_armed = False
    for i, (bar, walk) in enumerate(zip(bars, walks)):
        o, h, l, c = bar.open, bar.high, bar.low, bar.close
        if walk.kind != "NO_EXIT":
            event = f"low {l:.2f} <= live stop {live_stop:.2f}: stopped out at break-even, exit {walk.exit_ticks * TICK_SIZE:.2f}"
        elif walk.be_armed and not previously_armed:
            event = (f"high {h:.2f} >= {trigger_price:.2f}: trigger observed after this bar completes; "
                     f"new stop {walk.stop_ticks * TICK_SIZE:.2f} is live from bar {i + 1}")
        else:
            event = ""
        print(f"{i:>3}  {bar.ts_event:%H:%M}  {o:8.2f} {h:8.2f} {l:8.2f} {c:8.2f}  {live_stop:16.2f}  {event}".rstrip())
        if walk.kind != "NO_EXIT":
            break
        previously_armed = walk.be_armed
        live_stop = walk.stop_ticks * TICK_SIZE

    out = replay(bars)
    print(f"\nReplay result (next-bar break-even): {out.outcome} at {out.exit_price:.2f}, "
          f"exit time {out.exit_time:%H:%M}, bars examined {out.bars_examined}, be_active={out.be_active}")

    default = replay(bars, next_bar_be=False)
    print(f"Same bars, default replay (no resolver): {default.outcome} after {default.bars_examined} bar(s). "
          f"Bar 1 reaches the trigger and the entry price, so the order inside the bar is unknown and the "
          f"default books it as ambiguous instead of guessing.")


if __name__ == "__main__":
    main()
