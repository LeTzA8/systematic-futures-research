"""Deterministic adverse execution penalty simulation layer for futures backtesting.

Models discrete execution penalties in integer ticks relative to OHLCV reference prices:
- entry_slippage_ticks: Adverse execution penalty applied to market/marketable entry orders.
- stop_slippage_ticks: Adverse execution penalty applied to stop market exit orders.
- target_slippage_ticks: Adverse execution penalty applied to profit-target limit orders (default 0).
- forced_exit_slippage_ticks: Adverse execution penalty applied to session cutoff liquidations.

Conceptual Definition & Data Constraints:
- Execution Penalty = All-in adverse price difference relative to the OHLCV replay reference.
- Because canonical market data consists exclusively of historical OHLCV bars without
  bid/ask quotes or order book depth, execution friction cannot be historically decomposed into
  spread crossing vs slippage beyond spread.
- The penalty conceptually incorporates spread crossing, latency, market movement, and execution
  drag into a single all-in tick assumption. A separate spread penalty is NOT modeled to avoid
  double-counting transaction friction.
- Non-zero scenarios (1, 2, 4, 8 ticks) are research sensitivity assumptions, NOT empirical estimates
  of actual historical broker or prop-firm fills.

Core Invariants & Locked Design Decisions:
1. Trigger prices and execution prices are strictly separated:
   - Structural stop remains the canonical stop trigger. Execution penalty only modifies
     the execution fill obtained AFTER that stop triggers.
   - Target trigger geometry and target execution are conceptually separate.
2. Entry execution penalty recalculates target geometry:
   - Risk is defined from executed entry fill -> structural stop.
   - Target distance is recomputed as ceil(target_r * new_risk_ticks).
   - Target trigger price moves accordingly, preserving the requested target_r multiple.
3. Contract quantity remains strictly frozen from the pre-execution sizing reference:
   - Sizing is point-in-time safe and does not retroactively resize upon execution fill.
4. Net R is strictly anchored to planned_position_risk_usd:
   - r_denominator_usd = planned_position_risk_usd for all quadrants.
5. Preserves 4-quadrant side-by-side evaluation:
   - Ideal Gross (0 penalty, 0 fees)
   - Fee-Adjusted (0 penalty, with fees)
   - Penalty-Adjusted (adverse penalty, 0 fees)
   - Net Fee + Penalty (adverse penalty, with fees)
"""


from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Iterable, Mapping

import pandas as pd

from src.market_data.instruments import InstrumentSpec, get_instrument_spec
from src.replay.fees import (
    FeeProfile,
    ZERO_FEE_PROFILE,
    calculate_trade_fees,
    get_fee_profile,
)
from src.replay.path import BarRecord, ReplayConfig


@dataclass(frozen=True, slots=True)
class SlippageProfile:
    """Named deterministic slippage scenario in integer ticks per execution type.

    Attributes:
        name: Unique scenario identifier (e.g. 'zero', 'light', 'moderate', 'stress').
        description: Human-readable scenario description.
        entry_slippage_ticks: Adverse integer ticks applied to market/marketable entry.
        stop_slippage_ticks: Adverse integer ticks applied to stop-loss market exit.
        target_slippage_ticks: Adverse integer ticks applied to profit target limit exit (default 0).
        forced_exit_slippage_ticks: Adverse integer ticks applied to cutoff/forced exit.
        is_sensitivity_scenario: True if this profile represents a hypothetical research
            scenario rather than empirical market data.
    """

    name: str
    description: str = ""
    entry_slippage_ticks: int = 0
    stop_slippage_ticks: int = 0
    target_slippage_ticks: int = 0
    forced_exit_slippage_ticks: int = 0
    is_sensitivity_scenario: bool = False

    def __post_init__(self) -> None:
        """Validate that all tick penalties are non-negative integers."""
        for field_name in (
            "entry_slippage_ticks",
            "stop_slippage_ticks",
            "target_slippage_ticks",
            "forced_exit_slippage_ticks",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, int) or val < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative integer, got {val!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        """Convert slippage profile to dictionary."""
        return asdict(self)


# Pre-configured deterministic execution penalty scenarios (research sensitivity assumptions)
ZERO_SLIPPAGE_PROFILE = SlippageProfile(
    name="zero",
    description="Ideal reference execution (0 ticks execution penalty across all legs)",
    entry_slippage_ticks=0,
    stop_slippage_ticks=0,
    target_slippage_ticks=0,
    forced_exit_slippage_ticks=0,
    is_sensitivity_scenario=False,
)

IDEAL_SLIPPAGE_PROFILE = ZERO_SLIPPAGE_PROFILE

LIGHT_SLIPPAGE_PROFILE = SlippageProfile(
    name="light",
    description="Light execution penalty (1 tick entry, 1 tick stop; research sensitivity assumption)",
    entry_slippage_ticks=1,
    stop_slippage_ticks=1,
    target_slippage_ticks=0,
    forced_exit_slippage_ticks=1,
    is_sensitivity_scenario=True,
)

MODERATE_SLIPPAGE_PROFILE = SlippageProfile(
    name="moderate",
    description="Moderate execution penalty (2 ticks entry, 2 ticks stop; research sensitivity assumption)",
    entry_slippage_ticks=2,
    stop_slippage_ticks=2,
    target_slippage_ticks=0,
    forced_exit_slippage_ticks=2,
    is_sensitivity_scenario=True,
)

HEAVY_SLIPPAGE_PROFILE = SlippageProfile(
    name="heavy",
    description="Heavy execution penalty (4 ticks entry, 4 ticks stop; 4-tick research sensitivity assumption)",
    entry_slippage_ticks=4,
    stop_slippage_ticks=4,
    target_slippage_ticks=0,
    forced_exit_slippage_ticks=4,
    is_sensitivity_scenario=True,
)

STRESS_SLIPPAGE_PROFILE = SlippageProfile(
    name="stress",
    description="Stress sensitivity (8 ticks entry, 8 ticks stop; 8-tick research sensitivity assumption)",
    entry_slippage_ticks=8,
    stop_slippage_ticks=8,
    target_slippage_ticks=0,
    forced_exit_slippage_ticks=8,
    is_sensitivity_scenario=True,
)

CANONICAL_SLIPPAGE_PROFILES: Mapping[str, SlippageProfile] = {
    "zero": ZERO_SLIPPAGE_PROFILE,
    "light": LIGHT_SLIPPAGE_PROFILE,
    "moderate": MODERATE_SLIPPAGE_PROFILE,
    "heavy": HEAVY_SLIPPAGE_PROFILE,
    "stress": STRESS_SLIPPAGE_PROFILE,
}

SLIPPAGE_PROFILE_ALIASES: Mapping[str, str] = {
    "ideal": "zero",
    "stress_4t": "heavy",
    "stress_8t": "stress",
}

SLIPPAGE_PROFILE_LABELS: Mapping[str, str] = {
    "zero": "Reference / Zero",
    "light": "Light 1t",
    "moderate": "Moderate 2t",
    "heavy": "Heavy 4t",
    "stress": "Stress 8t",
}

# The resolver retains historical ids; user-facing catalogues use the canonical map.
SUPPORTED_SLIPPAGE_PROFILES: Mapping[str, SlippageProfile] = {
    **CANONICAL_SLIPPAGE_PROFILES,
    **{
        alias: CANONICAL_SLIPPAGE_PROFILES[canonical]
        for alias, canonical in SLIPPAGE_PROFILE_ALIASES.items()
    },
}



def get_slippage_profile(name_or_profile: str | SlippageProfile | None) -> SlippageProfile:
    """Resolve a SlippageProfile by name or return the SlippageProfile instance."""
    if name_or_profile is None:
        return ZERO_SLIPPAGE_PROFILE
    if isinstance(name_or_profile, SlippageProfile):
        return name_or_profile
    if not isinstance(name_or_profile, str) or not name_or_profile.strip():
        raise ValueError(
            f"Slippage profile name must be a non-empty string, got {name_or_profile!r}"
        )
    normalized = name_or_profile.strip().lower()
    profile = SUPPORTED_SLIPPAGE_PROFILES.get(normalized)
    if profile is None:
        valid = ", ".join(sorted(SUPPORTED_SLIPPAGE_PROFILES.keys()))
        raise ValueError(
            f"Unknown slippage profile '{name_or_profile}'. Supported profiles: {valid}"
        )
    return profile


@dataclass(frozen=True, slots=True)
class ExecutionQuadrant:
    """Performance evaluation for one execution condition quadrant.

    Attributes:
        quadrant_name: Identifier ('ideal_gross', 'fee_adjusted', 'slippage_adjusted', 'net_fee_slippage').
        outcome: Outcome label ('WIN', 'LOSS', 'AMBIGUOUS', 'NO_EXIT', 'INVALID_AT_ENTRY', 'NO_DATA').
        fill_price: Executed entry fill price.
        exit_price: Executed exit fill price.
        target_trigger_price: Recomputed target trigger price.
        stop_trigger_price: Canonical structural stop trigger price.
        contracts: Frozen contract quantity.
        planned_position_risk_usd: Constant R denominator.
        realized_initial_risk_usd: Realized initial dollar risk using executed fill price.
        gross_pnl_usd: Gross dollar P&L.
        total_fee_usd: Total execution fees.
        net_pnl_usd: Net dollar P&L (gross_pnl_usd - total_fee_usd).
        gross_r: Gross R multiple relative to planned_position_risk_usd.
        fee_cost_r: Fee drag in R multiples.
        net_r: Net R multiple relative to planned_position_risk_usd.
        is_tradeable: False if contracts <= 0.
    """

    quadrant_name: str
    outcome: str | None
    fill_price: float | None
    exit_price: float | None
    target_trigger_price: float | None
    stop_trigger_price: float | None
    contracts: int
    planned_position_risk_usd: float
    realized_initial_risk_usd: float | None
    gross_pnl_usd: float | None
    total_fee_usd: float
    net_pnl_usd: float | None
    gross_r: float | None
    fee_cost_r: float | None
    net_r: float | None
    is_tradeable: bool

    def to_dict(self) -> dict[str, Any]:
        """Convert quadrant result to dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ExecutionSideBySide:
    """Side-by-side comparison across all 4 execution modes for a single setup.

    Modes:
    1. Ideal Gross: 0 slippage, 0 fees.
    2. Fee-Adjusted: 0 slippage, with execution fees.
    3. Slippage-Adjusted: Slipped entry/exit, 0 fees.
    4. Net Fee + Slippage: Slipped entry/exit, with execution fees.
    """

    setup_id: str
    instrument: str
    side: str
    contracts: int
    planned_position_risk_usd: float
    fee_profile_name: str
    slippage_profile_name: str

    ideal_gross: ExecutionQuadrant
    fee_adjusted: ExecutionQuadrant
    slippage_adjusted: ExecutionQuadrant
    net_fee_slippage: ExecutionQuadrant

    # Differential impact metrics
    outcome_changed_by_slippage: bool
    target_ticks_expanded: int
    slippage_drag_usd: float | None
    slippage_drag_r: float | None
    fee_drag_r: float | None
    total_drag_r: float | None

    def to_dict(self) -> dict[str, Any]:
        """Convert side-by-side result to dictionary."""
        return {
            "setup_id": self.setup_id,
            "instrument": self.instrument,
            "side": self.side,
            "contracts": self.contracts,
            "planned_position_risk_usd": self.planned_position_risk_usd,
            "fee_profile_name": self.fee_profile_name,
            "slippage_profile_name": self.slippage_profile_name,
            "ideal_gross": self.ideal_gross.to_dict(),
            "fee_adjusted": self.fee_adjusted.to_dict(),
            "slippage_adjusted": self.slippage_adjusted.to_dict(),
            "net_fee_slippage": self.net_fee_slippage.to_dict(),
            "outcome_changed_by_slippage": self.outcome_changed_by_slippage,
            "target_ticks_expanded": self.target_ticks_expanded,
            "slippage_drag_usd": self.slippage_drag_usd,
            "slippage_drag_r": self.slippage_drag_r,
            "fee_drag_r": self.fee_drag_r,
            "total_drag_r": self.total_drag_r,
        }


def evaluate_trade_side_by_side(
    setup: Mapping[str, Any] | pd.Series,
    bars: Iterable[BarRecord] | Sequence[BarRecord],
    contracts: int,
    planned_position_risk_usd: float,
    fee_profile: str | FeeProfile = ZERO_FEE_PROFILE,
    slippage_profile: str | SlippageProfile = ZERO_SLIPPAGE_PROFILE,
    target_r: float = 2.0,
    config: ReplayConfig | None = None,
) -> ExecutionSideBySide:
    """Evaluate a trade setup across all 4 execution quadrants side-by-side.

    Args:
        setup: Setup metadata dictionary or pd.Series.
        bars: Chronological market bars starting at or after order creation.
        contracts: Integer contract quantity (frozen from sizing).
        planned_position_risk_usd: Planned initial dollar risk (R denominator).
        fee_profile: Configured fee profile.
        slippage_profile: Configured deterministic slippage scenario.
        target_r: Target R multiple.
        config: Replay configuration.

    Returns:
        ExecutionSideBySide containing full evaluations for all 4 quadrants.
    """
    from src.replay.fixed_r import FixedROutcome, FixedRPolicy, replay_setup

    setup_id = str(setup["setup_id"])
    instrument = str(setup["instrument"]).upper()
    side = str(setup["side"]).lower()
    spec = get_instrument_spec(instrument)
    policy = FixedRPolicy(target_r=target_r, tick_size=spec.tick_size)

    f_profile = get_fee_profile(fee_profile)
    s_profile = get_slippage_profile(slippage_profile)

    # Materialize bars to sequence to allow multiple replay passes if necessary
    bar_seq = list(bars)

    # 1. Run Ideal Replay (0 slippage)
    ideal_outcome: FixedROutcome = replay_setup(
        setup, bar_seq, policy=policy, config=config, slippage=ZERO_SLIPPAGE_PROFILE
    )

    # 2. Run Slipped Replay (if non-zero slippage requested, else re-use ideal)
    if s_profile.name in ("zero", "ideal") or (
        s_profile.entry_slippage_ticks == 0
        and s_profile.stop_slippage_ticks == 0
        and s_profile.target_slippage_ticks == 0
    ):
        slipped_outcome = ideal_outcome
    else:
        slipped_outcome = replay_setup(
            setup, bar_seq, policy=policy, config=config, slippage=s_profile
        )

    # Helper function to construct a quadrant
    def _make_quadrant(
        name: str,
        outcome_rec: FixedROutcome,
        active_fee_profile: FeeProfile,
    ) -> ExecutionQuadrant:
        if contracts <= 0 or outcome_rec.outcome in ("NO_DATA", "INVALID_AT_ENTRY"):
            return ExecutionQuadrant(
                quadrant_name=name,
                outcome=outcome_rec.outcome,
                fill_price=outcome_rec.fill_price,
                exit_price=outcome_rec.exit_price,
                target_trigger_price=outcome_rec.target_price,
                stop_trigger_price=outcome_rec.structural_stop_price,
                contracts=contracts,
                planned_position_risk_usd=planned_position_risk_usd,
                realized_initial_risk_usd=None,
                gross_pnl_usd=None,
                total_fee_usd=0.0,
                net_pnl_usd=None,
                gross_r=None,
                fee_cost_r=None,
                net_r=None,
                is_tradeable=contracts > 0 and outcome_rec.outcome not in ("NO_DATA", "INVALID_AT_ENTRY"),
            )

        fee_res = calculate_trade_fees(
            instrument=spec,
            contracts=contracts,
            planned_position_risk_usd=planned_position_risk_usd,
            fee_profile=active_fee_profile,
            side=side,
            fill_price=outcome_rec.fill_price,
            exit_price=outcome_rec.exit_price,
            outcome=outcome_rec.outcome,
        )

        realized_risk = None
        if outcome_rec.fill_price is not None:
            fill_ticks = spec.to_ticks(outcome_rec.fill_price)
            stop_ticks = spec.to_ticks(outcome_rec.structural_stop_price)
            realized_risk = round(
                contracts * abs(fill_ticks - stop_ticks) * spec.tick_value_usd, 4
            )

        return ExecutionQuadrant(
            quadrant_name=name,
            outcome=outcome_rec.outcome,
            fill_price=outcome_rec.fill_price,
            exit_price=outcome_rec.exit_price,
            target_trigger_price=outcome_rec.target_price,
            stop_trigger_price=outcome_rec.structural_stop_price,
            contracts=contracts,
            planned_position_risk_usd=planned_position_risk_usd,
            realized_initial_risk_usd=realized_risk,
            gross_pnl_usd=fee_res.gross_pnl_usd,
            total_fee_usd=fee_res.total_fee_usd,
            net_pnl_usd=fee_res.net_pnl_usd,
            gross_r=fee_res.gross_r,
            fee_cost_r=fee_res.fee_cost_r,
            net_r=fee_res.net_r,
            is_tradeable=True,
        )

    quad_ideal_gross = _make_quadrant("ideal_gross", ideal_outcome, ZERO_FEE_PROFILE)
    quad_fee_adjusted = _make_quadrant("fee_adjusted", ideal_outcome, f_profile)
    quad_slippage_adjusted = _make_quadrant("slippage_adjusted", slipped_outcome, ZERO_FEE_PROFILE)
    quad_net = _make_quadrant("net_fee_slippage", slipped_outcome, f_profile)

    outcome_changed = (ideal_outcome.outcome != slipped_outcome.outcome)
    target_ticks_exp = 0
    if ideal_outcome.target_distance_ticks is not None and slipped_outcome.target_distance_ticks is not None:
        target_ticks_exp = slipped_outcome.target_distance_ticks - ideal_outcome.target_distance_ticks

    # Compute drags
    slippage_drag_usd = None
    if quad_ideal_gross.gross_pnl_usd is not None and quad_slippage_adjusted.gross_pnl_usd is not None:
        slippage_drag_usd = round(
            quad_ideal_gross.gross_pnl_usd - quad_slippage_adjusted.gross_pnl_usd, 4
        )

    slippage_drag_r = None
    if quad_ideal_gross.gross_r is not None and quad_slippage_adjusted.gross_r is not None:
        slippage_drag_r = round(quad_ideal_gross.gross_r - quad_slippage_adjusted.gross_r, 4)

    fee_drag_r = quad_fee_adjusted.fee_cost_r

    total_drag_r = None
    if quad_ideal_gross.gross_r is not None and quad_net.net_r is not None:
        total_drag_r = round(quad_ideal_gross.gross_r - quad_net.net_r, 4)

    return ExecutionSideBySide(
        setup_id=setup_id,
        instrument=instrument,
        side=side,
        contracts=contracts,
        planned_position_risk_usd=planned_position_risk_usd,
        fee_profile_name=f_profile.name,
        slippage_profile_name=s_profile.name,
        ideal_gross=quad_ideal_gross,
        fee_adjusted=quad_fee_adjusted,
        slippage_adjusted=quad_slippage_adjusted,
        net_fee_slippage=quad_net,
        outcome_changed_by_slippage=outcome_changed,
        target_ticks_expanded=target_ticks_exp,
        slippage_drag_usd=slippage_drag_usd,
        slippage_drag_r=slippage_drag_r,
        fee_drag_r=fee_drag_r,
        total_drag_r=total_drag_r,
    )
