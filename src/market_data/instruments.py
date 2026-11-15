"""Authoritative instrument specifications and canonical tick arithmetic.

Provides the single source of truth for instrument definitions (ES, NQ),
tick sizes, tick values, point values, and canonical tick conversion helpers.
Consumed by market data, replay, position sizing, and future fee/slippage layers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping


@dataclass(frozen=True, slots=True)
class InstrumentSpec:
    """Authoritative contract specifications for an instrument."""

    symbol: str
    tick_size: float
    tick_value_usd: float
    description: str = ""

    @property
    def point_value_usd(self) -> float:
        """Dollar value per full index point (tick_value_usd / tick_size)."""
        return self.tick_value_usd / self.tick_size

    def to_ticks(self, price: float) -> int:
        """Convert floating-point price to canonical integer ticks."""
        return int(round(price / self.tick_size))

    def to_price(self, ticks: int) -> float:
        """Convert canonical integer ticks to floating-point price."""
        return round(ticks * self.tick_size, 2)

    def price_diff_ticks(self, price1: float, price2: float) -> int:
        """Calculate absolute difference in ticks between two prices."""
        return abs(self.to_ticks(price1) - self.to_ticks(price2))


# Authoritative pre-configured instruments
ES_SPEC = InstrumentSpec(
    symbol="ES",
    tick_size=0.25,
    tick_value_usd=12.50,
    description="E-mini S&P 500 Futures",
)

NQ_SPEC = InstrumentSpec(
    symbol="NQ",
    tick_size=0.25,
    tick_value_usd=5.00,
    description="E-mini Nasdaq-100 Futures",
)

SUPPORTED_INSTRUMENTS: Mapping[str, InstrumentSpec] = {
    "ES": ES_SPEC,
    "NQ": NQ_SPEC,
}


def get_instrument_spec(symbol: str) -> InstrumentSpec:
    """Retrieve authoritative InstrumentSpec by symbol name.

    Args:
        symbol: Instrument symbol (e.g. 'ES', 'NQ', case-insensitive).

    Returns:
        InstrumentSpec instance.

    Raises:
        ValueError: If the instrument is unrecognized.
    """
    if not symbol or not isinstance(symbol, str):
        raise ValueError(f"Instrument symbol must be a non-empty string, got {symbol!r}")

    normalized = symbol.strip().upper()
    spec = SUPPORTED_INSTRUMENTS.get(normalized)
    if spec is None:
        valid = ", ".join(sorted(SUPPORTED_INSTRUMENTS.keys()))
        raise ValueError(f"Unknown instrument '{symbol}'. Supported instruments: {valid}")
    return spec


def to_ticks(price: float, tick_size: float = 0.25) -> int:
    """Canonical price to integer ticks helper."""
    return int(round(price / tick_size))


def to_price(ticks: int, tick_size: float = 0.25) -> float:
    """Canonical integer ticks to price helper."""
    return round(ticks * tick_size, 2)
