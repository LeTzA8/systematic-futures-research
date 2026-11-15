"""Point-in-time USD risk budget and futures position-sizing layer.

Translates a generic USD risk budget into discrete futures contracts using
known entry-time geometry, strictly preserving point-in-time safety.

Core Architecture:
    Risk Policy (future)
            ↓
    risk_budget_usd (manual or derived)
            ↓
    size_position()  <-- THIS MODULE
            ↓
    PositionSizingResult (contracts, planned risk, unused budget, actual risk)
            ↓
    Fees & Slippage (future)
            ↓
    Net P&L / Net R (future)

Key Invariants:
1. Sizing reference is the setup's known reference price (`entry_price`),
   NEVER the future actual replay fill.
2. Contract quantity is an integer, rounded DOWN (floor). Zero contracts
   is explicitly represented as untradeable; we never round up to 1.
3. Actual fill is evaluated post-replay to measure realized exposure and
   budget variance, but NEVER alters the planned contract quantity.
4. Nominal account size is decoupled from this layer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Mapping

from src.market_data.instruments import InstrumentSpec, get_instrument_spec


@dataclass(frozen=True, slots=True)
class PositionSizingResult:
    """Typed representation of a point-in-time futures position sizing calculation."""

    instrument: str
    risk_budget_usd: float
    sizing_reference_price: float
    stop_price: float
    tick_size: float
    tick_value_usd: float
    point_value_usd: float

    # Planned sizing (known at order creation time)
    sizing_risk_ticks: int
    sizing_risk_per_contract_usd: float
    contracts: int
    planned_position_risk_usd: float
    unused_risk_budget_usd: float
    is_tradeable: bool

    # Actual replay fill metrics (populated once fill occurs)
    actual_fill_price: float | None = None
    actual_risk_ticks: int | None = None
    actual_risk_per_contract_usd: float | None = None
    actual_position_risk_usd: float | None = None
    actual_risk_minus_budget_usd: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert sizing result to a JSON-serializable dictionary."""
        return asdict(self)


def _validate_finite_number(value: Any, name: str) -> float:
    """Validate that a value is a finite float or int."""
    if value is None or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a valid numeric type, got {type(value).__name__}: {value!r}")
    val_float = float(value)
    if math.isnan(val_float) or math.isinf(val_float):
        raise ValueError(f"{name} must be a finite number, got {val_float}")
    return val_float


def size_position(
    instrument: str | InstrumentSpec,
    risk_budget_usd: float,
    sizing_reference_price: float,
    stop_price: float,
    actual_fill_price: float | None = None,
) -> PositionSizingResult:
    """Size a futures position given a USD risk budget and trade geometry.

    Point-in-time safe:
    Contract quantity is sized exclusively using `sizing_reference_price` and
    `stop_price` (known at signal/order creation). If `actual_fill_price` is
    supplied, actual risk metrics are calculated using that fill, but the
    contract quantity is NEVER altered.

    Args:
        instrument: Instrument symbol (e.g. 'ES', 'NQ') or InstrumentSpec.
        risk_budget_usd: Maximum dollar risk allocated to this trade (> 0).
        sizing_reference_price: Known entry reference price at order creation.
        stop_price: Structural stop price.
        actual_fill_price: Optional real fill price from replay/execution.

    Returns:
        PositionSizingResult with complete planned and actual metrics.

    Raises:
        ValueError: If risk_budget_usd <= 0, prices are non-finite,
                    instrument is unknown, or reference == stop.
    """
    # 1. Validate risk budget
    budget = _validate_finite_number(risk_budget_usd, "risk_budget_usd")
    if budget <= 0:
        raise ValueError(f"risk_budget_usd must be positive, got {budget}")

    # 2. Validate prices
    ref_price = _validate_finite_number(sizing_reference_price, "sizing_reference_price")
    st_price = _validate_finite_number(stop_price, "stop_price")

    # 3. Resolve instrument specification
    if isinstance(instrument, InstrumentSpec):
        spec = instrument
    else:
        spec = get_instrument_spec(instrument)

    # 4. Sizing risk distance in canonical ticks (tick-exact integer arithmetic)
    ref_ticks = spec.to_ticks(ref_price)
    stop_ticks = spec.to_ticks(st_price)
    sizing_risk_ticks = abs(ref_ticks - stop_ticks)

    if sizing_risk_ticks == 0:
        raise ValueError(
            f"Stop price ({st_price}) cannot equal sizing reference price ({ref_price}); "
            f"risk distance must be at least 1 tick ({spec.tick_size})"
        )

    # 5. Sizing risk per contract
    sizing_risk_per_contract_usd = round(sizing_risk_ticks * spec.tick_value_usd, 4)

    # 6. Discrete contract quantity (integer floor rounding)
    contracts = math.floor(budget / sizing_risk_per_contract_usd)
    is_tradeable = contracts > 0

    # 7. Planned position risk and unused budget
    planned_position_risk_usd = round(contracts * sizing_risk_per_contract_usd, 4)
    unused_risk_budget_usd = round(budget - planned_position_risk_usd, 4)

    # 8. Actual execution metrics (if real fill is known)
    act_fill_price: float | None = None
    actual_risk_ticks: int | None = None
    actual_risk_per_contract_usd: float | None = None
    actual_position_risk_usd: float | None = None
    actual_risk_minus_budget_usd: float | None = None

    if actual_fill_price is not None:
        act_fill_price = _validate_finite_number(actual_fill_price, "actual_fill_price")
        fill_ticks = spec.to_ticks(act_fill_price)
        actual_risk_ticks = abs(fill_ticks - stop_ticks)
        actual_risk_per_contract_usd = round(actual_risk_ticks * spec.tick_value_usd, 4)
        actual_position_risk_usd = round(contracts * actual_risk_per_contract_usd, 4)
        actual_risk_minus_budget_usd = round(actual_position_risk_usd - budget, 4)

    return PositionSizingResult(
        instrument=spec.symbol,
        risk_budget_usd=budget,
        sizing_reference_price=ref_price,
        stop_price=st_price,
        tick_size=spec.tick_size,
        tick_value_usd=spec.tick_value_usd,
        point_value_usd=spec.point_value_usd,
        sizing_risk_ticks=sizing_risk_ticks,
        sizing_risk_per_contract_usd=sizing_risk_per_contract_usd,
        contracts=contracts,
        planned_position_risk_usd=planned_position_risk_usd,
        unused_risk_budget_usd=unused_risk_budget_usd,
        is_tradeable=is_tradeable,
        actual_fill_price=act_fill_price,
        actual_risk_ticks=actual_risk_ticks,
        actual_risk_per_contract_usd=actual_risk_per_contract_usd,
        actual_position_risk_usd=actual_position_risk_usd,
        actual_risk_minus_budget_usd=actual_risk_minus_budget_usd,
    )


def size_position_from_setup(
    setup: Mapping[str, Any] | Any,
    risk_budget_usd: float,
    actual_fill_price: float | None = None,
) -> PositionSizingResult:
    """Helper to size a position directly from a setup dictionary or object.

    Extracts `instrument`, `entry_price` (as sizing reference), and
    `structural_stop_price` from the setup record.

    Args:
        setup: Setup dict, Series, or CanonicalSetup instance.
        risk_budget_usd: Maximum dollar risk allocated to this trade.
        actual_fill_price: Optional real fill price from replay/execution.

    Returns:
        PositionSizingResult instance.
    """
    if isinstance(setup, Mapping):
        instrument = str(setup["instrument"])
        entry_price = float(setup["entry_price"])
        stop_price = float(setup["structural_stop_price"])
    else:
        instrument = str(getattr(setup, "instrument"))
        entry_price = float(getattr(setup, "entry_price"))
        stop_price = float(getattr(setup, "structural_stop_price"))

    return size_position(
        instrument=instrument,
        risk_budget_usd=risk_budget_usd,
        sizing_reference_price=entry_price,
        stop_price=stop_price,
        actual_fill_price=actual_fill_price,
    )
