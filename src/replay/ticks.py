"""Tick arithmetic shared by the replay state machines.

Prices are converted to integer ticks before any comparison, so every touch / stop / target decision is exact
integer arithmetic.  ``fixed_r`` re-exports these names, so existing imports keep working.
"""

from __future__ import annotations

TICK_SIZE = 0.25


def to_ticks(price: float, tick_size: float = TICK_SIZE) -> int:
    """Convert floating-point price to integer ticks."""
    return int(round(price / tick_size))


def to_price(ticks: int, tick_size: float = TICK_SIZE) -> float:
    """Convert integer ticks to price."""
    return round(ticks * tick_size, 2)
