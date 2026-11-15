"""Execution fee simulation layer for futures backtesting.

Models execution costs per contract, per side (entry and exit separately),
with granular fee components (broker commission, exchange fee, clearing fee,
regulatory fee, and other fees).

Provides instrument-aware fee profiles and evaluates gross vs net dollar P&L
and R multiples, strictly anchoring Net R to planned position risk.

Core Invariants:
1. Fees are modeled per side, per contract. Entry and exit are separate executions.
2. Fee components are kept separate internally and summed to total_fee_usd.
3. Net R is defined strictly relative to planned position risk:
       r_denominator_usd = planned_position_risk_usd
       gross_r = gross_pnl_usd / planned_position_risk_usd
       fee_cost_r = total_fee_usd / planned_position_risk_usd
       net_r = net_pnl_usd / planned_position_risk_usd = gross_r - fee_cost_r
4. Zero-contract setups are SKIPPED/UNTRADEABLE and generate $0 fees.
5. Fees attach to actual executions:
       - No fill -> $0 fees
       - Entry filled, exit filled (target/stop) -> both sides charged
       - Entry filled, unresolved (NO_EXIT) -> entry side charged only ($0 exit fee)
         NOTE: While internally consistent with the present fixed-R replay engine (where
         no synthetic liquidation price is created at session cutoff), an account simulator
         or equity curve model cannot leave an open trade economically unresolved. Before
         prop-account simulation, an explicit end-of-session policy (e.g. mark-to-market at cutoff
         or forced liquidation at cutoff) will be required.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping

from src.market_data.instruments import InstrumentSpec, get_instrument_spec
from src.replay.position_sizing import PositionSizingResult


@dataclass(frozen=True, slots=True)
class FeeSchedule:
    """Per-contract, per-side fee schedule with granular components."""

    broker_commission_usd_per_contract_side: float = 0.0
    exchange_fee_usd_per_contract_side: float = 0.0
    clearing_fee_usd_per_contract_side: float = 0.0
    regulatory_fee_usd_per_contract_side: float = 0.0
    other_fee_usd_per_contract_side: float = 0.0

    def __post_init__(self) -> None:
        """Validate that all fee components are non-negative and finite."""
        for field_name in (
            "broker_commission_usd_per_contract_side",
            "exchange_fee_usd_per_contract_side",
            "clearing_fee_usd_per_contract_side",
            "regulatory_fee_usd_per_contract_side",
            "other_fee_usd_per_contract_side",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val) or val < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative finite number, got {val!r}"
                )

    @property
    def total_per_contract_side_usd(self) -> float:
        """Total all-in fee per contract, per side."""
        return round(
            self.broker_commission_usd_per_contract_side
            + self.exchange_fee_usd_per_contract_side
            + self.clearing_fee_usd_per_contract_side
            + self.regulatory_fee_usd_per_contract_side
            + self.other_fee_usd_per_contract_side,
            4,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert fee schedule to dictionary."""
        d = asdict(self)
        d["total_per_contract_side_usd"] = self.total_per_contract_side_usd
        return d


@dataclass(frozen=True)
class FeeProfile:
    """Named fee profile supporting default and instrument-specific schedules.

    Attributes:
        name: Unique profile identifier.
        description: Human-readable description of the fee schedule.
        default_schedule: Default FeeSchedule applied if no instrument-specific schedule matches.
        instrument_schedules: Mapping of instrument symbol (e.g. 'ES', 'NQ') to FeeSchedule.
        is_provisional: Flag indicating this profile represents a provisional configuration example
            or research assumption rather than a verified real-world schedule.
    """

    name: str
    description: str = ""
    default_schedule: FeeSchedule = field(default_factory=FeeSchedule)
    instrument_schedules: Mapping[str, FeeSchedule] = field(default_factory=dict)
    is_provisional: bool = False

    def get_schedule(self, instrument: str) -> FeeSchedule:
        """Resolve the FeeSchedule for a given instrument (case-insensitive)."""
        sym = instrument.strip().upper()
        if sym in self.instrument_schedules:
            return self.instrument_schedules[sym]
        return self.default_schedule

    def to_dict(self) -> dict[str, Any]:
        """Convert fee profile to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "is_provisional": self.is_provisional,
            "default_schedule": self.default_schedule.to_dict(),
            "instrument_schedules": {
                k: v.to_dict() for k, v in self.instrument_schedules.items()
            },
        }


# Baseline parity profile (zero fees)
ZERO_FEE_PROFILE = FeeProfile(
    name="zero_fee",
    description="Zero fees (pure gross P&L parity baseline)",
    default_schedule=FeeSchedule(),
    is_provisional=False,
)

# Provisional retail configuration example (assumed $0.50 broker + CME exchange/clearing/NFA fees)
RETAIL_STANDARD_PROFILE = FeeProfile(
    name="retail_standard",
    description="Provisional retail assumption ($0.50 commission + CME exchange/clearing/NFA; unverified example)",
    default_schedule=FeeSchedule(
        broker_commission_usd_per_contract_side=0.50,
        exchange_fee_usd_per_contract_side=1.38,
        clearing_fee_usd_per_contract_side=0.20,
        regulatory_fee_usd_per_contract_side=0.02,
        other_fee_usd_per_contract_side=0.00,
    ),
    instrument_schedules={
        "ES": FeeSchedule(
            broker_commission_usd_per_contract_side=0.50,
            exchange_fee_usd_per_contract_side=1.38,
            clearing_fee_usd_per_contract_side=0.20,
            regulatory_fee_usd_per_contract_side=0.02,
        ),
        "NQ": FeeSchedule(
            broker_commission_usd_per_contract_side=0.50,
            exchange_fee_usd_per_contract_side=1.38,
            clearing_fee_usd_per_contract_side=0.20,
            regulatory_fee_usd_per_contract_side=0.02,
        ),
    },
    is_provisional=True,
)

# Provisional prop-firm configuration example (assumed $2.25/contract/side all-in)
PROP_FIRM_STANDARD_PROFILE = FeeProfile(
    name="prop_firm_standard",
    description="Provisional prop-firm assumption ($2.25/side all-in, $4.50 round-turn; unverified example)",
    default_schedule=FeeSchedule(
        broker_commission_usd_per_contract_side=0.65,
        exchange_fee_usd_per_contract_side=1.38,
        clearing_fee_usd_per_contract_side=0.20,
        regulatory_fee_usd_per_contract_side=0.02,
        other_fee_usd_per_contract_side=0.00,
    ),
    is_provisional=True,
)

SUPPORTED_FEE_PROFILES: Mapping[str, FeeProfile] = {
    "zero_fee": ZERO_FEE_PROFILE,
    "retail_standard": RETAIL_STANDARD_PROFILE,
    "prop_firm_standard": PROP_FIRM_STANDARD_PROFILE,
}


def get_fee_profile(name_or_profile: str | FeeProfile) -> FeeProfile:
    """Resolve a FeeProfile by name or return the FeeProfile instance."""
    if isinstance(name_or_profile, FeeProfile):
        return name_or_profile
    if not isinstance(name_or_profile, str) or not name_or_profile.strip():
        raise ValueError(f"Fee profile name must be a non-empty string, got {name_or_profile!r}")
    normalized = name_or_profile.strip().lower()
    profile = SUPPORTED_FEE_PROFILES.get(normalized)
    if profile is None:
        valid = ", ".join(sorted(SUPPORTED_FEE_PROFILES.keys()))
        raise ValueError(f"Unknown fee profile '{name_or_profile}'. Supported profiles: {valid}")
    return profile


@dataclass(frozen=True, slots=True)
class FeeCalculationResult:
    """Detailed fee breakdown and net performance result for a single trade."""

    profile_name: str
    instrument: str
    contracts: int

    # Per-contract, per-side fee components applied
    broker_commission_per_contract_side: float
    exchange_fee_per_contract_side: float
    clearing_fee_per_contract_side: float
    regulatory_fee_per_contract_side: float
    other_fee_per_contract_side: float
    total_per_contract_side_usd: float

    # Total dollar amounts
    entry_fee_usd: float
    exit_fee_usd: float
    total_fee_usd: float

    # Dollar P&L
    gross_pnl_usd: float | None
    net_pnl_usd: float | None

    # R multiples anchored strictly to planned_position_risk_usd
    r_denominator_usd: float | None
    gross_r: float | None
    fee_cost_r: float | None
    net_r: float | None

    # Execution status flags
    entry_executed: bool
    exit_executed: bool
    is_tradeable: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert fee calculation result to dictionary."""
        return asdict(self)


def calculate_trade_fees(
    instrument: str | InstrumentSpec,
    contracts: int,
    planned_position_risk_usd: float,
    fee_profile: str | FeeProfile = ZERO_FEE_PROFILE,
    side: str = "buy",
    fill_price: float | None = None,
    exit_price: float | None = None,
    outcome: str | None = None,
) -> FeeCalculationResult:
    """Calculate execution fees and net P&L/R for a trade.

    Args:
        instrument: Instrument symbol (e.g. 'ES', 'NQ') or InstrumentSpec.
        contracts: Integer number of contracts sized (> 0 for traded, 0 for skipped).
        planned_position_risk_usd: Planned position risk acting as the R denominator.
        fee_profile: FeeProfile instance or name ('zero_fee', 'retail_standard', 'prop_firm_standard').
        side: Trade direction ('buy' or 'sell').
        fill_price: Simulated or real entry fill price (if executed).
        exit_price: Simulated or real exit price (if executed).
        outcome: Outcome label ('WIN', 'LOSS', 'AMBIGUOUS', 'NO_EXIT', 'NO_DATA', 'INVALID_AT_ENTRY').

    Returns:
        FeeCalculationResult with complete fee breakdown and net figures.
    """
    spec = instrument if isinstance(instrument, InstrumentSpec) else get_instrument_spec(instrument)
    profile = get_fee_profile(fee_profile)
    schedule = profile.get_schedule(spec.symbol)

    per_side_fee = schedule.total_per_contract_side_usd
    norm_side = str(side).strip().lower()
    norm_outcome = str(outcome).strip().upper() if outcome is not None else None

    # 1. Zero contracts (Untradeable / Skipped setup)
    if contracts <= 0:
        return FeeCalculationResult(
            profile_name=profile.name,
            instrument=spec.symbol,
            contracts=0,
            broker_commission_per_contract_side=schedule.broker_commission_usd_per_contract_side,
            exchange_fee_per_contract_side=schedule.exchange_fee_usd_per_contract_side,
            clearing_fee_per_contract_side=schedule.clearing_fee_usd_per_contract_side,
            regulatory_fee_per_contract_side=schedule.regulatory_fee_usd_per_contract_side,
            other_fee_per_contract_side=schedule.other_fee_usd_per_contract_side,
            total_per_contract_side_usd=per_side_fee,
            entry_fee_usd=0.0,
            exit_fee_usd=0.0,
            total_fee_usd=0.0,
            gross_pnl_usd=None,
            net_pnl_usd=None,
            r_denominator_usd=0.0,
            gross_r=None,
            fee_cost_r=None,
            net_r=None,
            entry_executed=False,
            exit_executed=False,
            is_tradeable=False,
        )

    # 2. Determine execution state
    entry_executed = fill_price is not None and norm_outcome not in ("NO_DATA", "INVALID_AT_ENTRY")
    exit_executed = entry_executed and exit_price is not None and norm_outcome in ("WIN", "LOSS", "BREAK_EVEN", "MANAGED_EXIT")

    # If NO_DATA or INVALID_AT_ENTRY: no executable fill occurred
    if not entry_executed:
        return FeeCalculationResult(
            profile_name=profile.name,
            instrument=spec.symbol,
            contracts=contracts,
            broker_commission_per_contract_side=schedule.broker_commission_usd_per_contract_side,
            exchange_fee_per_contract_side=schedule.exchange_fee_usd_per_contract_side,
            clearing_fee_per_contract_side=schedule.clearing_fee_usd_per_contract_side,
            regulatory_fee_per_contract_side=schedule.regulatory_fee_usd_per_contract_side,
            other_fee_per_contract_side=schedule.other_fee_usd_per_contract_side,
            total_per_contract_side_usd=per_side_fee,
            entry_fee_usd=0.0,
            exit_fee_usd=0.0,
            total_fee_usd=0.0,
            gross_pnl_usd=None,
            net_pnl_usd=None,
            r_denominator_usd=planned_position_risk_usd,
            gross_r=None,
            fee_cost_r=None,
            net_r=None,
            entry_executed=False,
            exit_executed=False,
            is_tradeable=True,
        )

    # 3. Calculate fees for executed sides
    entry_fee_usd = round(contracts * per_side_fee, 4)
    exit_fee_usd = round(contracts * per_side_fee, 4) if exit_executed else 0.0
    total_fee_usd = round(entry_fee_usd + exit_fee_usd, 4)

    # 4. Gross and Net P&L
    gross_pnl_usd: float | None = None
    net_pnl_usd: float | None = None
    gross_r: float | None = None
    fee_cost_r: float | None = None
    net_r: float | None = None

    r_denom = planned_position_risk_usd if planned_position_risk_usd > 0 else None

    if exit_executed and fill_price is not None and exit_price is not None:
        fill_ticks = spec.to_ticks(fill_price)
        exit_ticks = spec.to_ticks(exit_price)

        if norm_side == "buy":
            pnl_ticks = exit_ticks - fill_ticks
        else:
            pnl_ticks = fill_ticks - exit_ticks

        gross_pnl_usd = round(contracts * pnl_ticks * spec.tick_value_usd, 4)
        net_pnl_usd = round(gross_pnl_usd - total_fee_usd, 4)

        if r_denom is not None:
            gross_r = round(gross_pnl_usd / r_denom, 4)
            fee_cost_r = round(total_fee_usd / r_denom, 4)
            net_r = round(net_pnl_usd / r_denom, 4)

    elif entry_executed and not exit_executed:
        # Trade was entered but remained unresolved at session cutoff (NO_EXIT)
        # Entry fee has been incurred; exit price is unrecorded in fixed-R replay
        net_pnl_usd = round(-total_fee_usd, 4)
        if r_denom is not None:
            fee_cost_r = round(total_fee_usd / r_denom, 4)
            net_r = round(-fee_cost_r, 4)

    return FeeCalculationResult(
        profile_name=profile.name,
        instrument=spec.symbol,
        contracts=contracts,
        broker_commission_per_contract_side=schedule.broker_commission_usd_per_contract_side,
        exchange_fee_per_contract_side=schedule.exchange_fee_usd_per_contract_side,
        clearing_fee_per_contract_side=schedule.clearing_fee_usd_per_contract_side,
        regulatory_fee_per_contract_side=schedule.regulatory_fee_usd_per_contract_side,
        other_fee_per_contract_side=schedule.other_fee_usd_per_contract_side,
        total_per_contract_side_usd=per_side_fee,
        entry_fee_usd=entry_fee_usd,
        exit_fee_usd=exit_fee_usd,
        total_fee_usd=total_fee_usd,
        gross_pnl_usd=gross_pnl_usd,
        net_pnl_usd=net_pnl_usd,
        r_denominator_usd=r_denom,
        gross_r=gross_r,
        fee_cost_r=fee_cost_r,
        net_r=net_r,
        entry_executed=entry_executed,
        exit_executed=exit_executed,
        is_tradeable=True,
    )


def calculate_trade_fees_from_outcome(
    sizing_result: PositionSizingResult,
    outcome: Mapping[str, Any] | Any,
    fee_profile: str | FeeProfile = ZERO_FEE_PROFILE,
) -> FeeCalculationResult:
    """Helper to calculate fees given a PositionSizingResult and replay outcome."""
    if isinstance(outcome, Mapping):
        side = outcome.get("side", "buy")
        fill_price = outcome.get("fill_price")
        exit_price = outcome.get("exit_price")
        outcome_status = outcome.get("outcome")
    else:
        side = getattr(outcome, "side", "buy")
        fill_price = getattr(outcome, "fill_price", None)
        exit_price = getattr(outcome, "exit_price", None)
        outcome_status = getattr(outcome, "outcome", None)

    return calculate_trade_fees(
        instrument=sizing_result.instrument,
        contracts=sizing_result.contracts,
        planned_position_risk_usd=sizing_result.planned_position_risk_usd,
        fee_profile=fee_profile,
        side=side,
        fill_price=fill_price,
        exit_price=exit_price,
        outcome=outcome_status,
    )


@dataclass(frozen=True, slots=True)
class TradeabilitySummary:
    """Population tradeability breakdown accounting for zero-contract filters."""

    eligible_setups: int
    tradeable_setups: int
    untradeable_setups: int
    tradeability_rate: float

    def to_dict(self) -> dict[str, Any]:
        """Convert tradeability summary to dictionary."""
        return asdict(self)


def summarize_tradeability(sizing_results: list[PositionSizingResult]) -> TradeabilitySummary:
    """Calculate tradeability statistics across a population of sized setups."""
    eligible = len(sizing_results)
    tradeable = sum(1 for s in sizing_results if s.is_tradeable)
    untradeable = eligible - tradeable
    rate = round(tradeable / eligible, 4) if eligible > 0 else 0.0
    return TradeabilitySummary(
        eligible_setups=eligible,
        tradeable_setups=tradeable,
        untradeable_setups=untradeable,
        tradeability_rate=rate,
    )
