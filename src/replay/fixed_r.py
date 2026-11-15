"""Fixed-R execution policy and state machine.

Interprets canonical market observations according to a fixed-R rule:
- Initial stop = structural stop (-1R)
- Target = +target_r * R (using ceil tradable-tick rounding)
- Tick-exact integer arithmetic
- Explicit intrabar ambiguity handling

Stop MANAGEMENT (break-even, trailing stops, profit lock) is one shared state machine, :func:`src.replay.managed_exit.
walk_managed_exit`, selected by ``FixedRPolicy.exit_management`` (or the legacy ``break_even_trigger_r``).  Entry fill,
risk geometry, target geometry, slippage and the outcome record are this module's, for every strategy.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import itertools
import math
from typing import Any, Iterable, Mapping, Optional

import pandas as pd

from src.replay.exit_management import ExitManagement, STRATEGY_BREAK_EVEN
from src.replay.managed_exit import (
    KIND_AMBIGUOUS,
    KIND_STOP,
    KIND_TARGET,
    SOURCE_BREAK_EVEN,
    SOURCE_INITIAL,
    SOURCE_LOCK,
    SOURCE_TRAIL,
    arm_threshold_ticks,
    walk_managed_exit,
)
from src.replay.path import BarRecord, ReplayConfig, get_replay_session_boundary
from src.replay.ticks import TICK_SIZE, to_price, to_ticks


def build_reversed_trade_geometry(
    setup: Mapping[str, Any] | pd.Series,
    tick_size: float = TICK_SIZE,
) -> dict[str, Any]:
    """Mirror canonical setup geometry around canonical entry price for reverse replay.

    ORIGINAL:
        direction = original setup direction
        entry reference = canonical entry_price
        original structural stop = canonical stop price
        structural_distance = abs(entry_reference - original_structural_stop)

    REVERSED TRADE:
    If original is LONG (side == 'buy'):
        reverse direction = SHORT ('sell')
        reverse entry reference = SAME entry reference
        reverse stop = entry_reference + structural_distance
    If original is SHORT (side == 'sell'):
        reverse direction = LONG ('buy')
        reverse entry reference = SAME entry reference
        reverse stop = entry_reference - structural_distance

    Preserves:
        setup_id, instrument, order_creation_ts, signal_entry_reference (entry_price),
        absolute structural risk distance
    """
    entry_ref = float(setup["entry_price"])
    orig_stop = float(setup["structural_stop_price"])
    structural_distance = abs(entry_ref - orig_stop)
    structural_distance_ticks = to_ticks(structural_distance, tick_size)

    orig_side = str(setup["side"]).lower()
    if orig_side == "buy":
        reverse_side = "sell"
        reverse_stop = entry_ref + structural_distance
    elif orig_side == "sell":
        reverse_side = "buy"
        reverse_stop = entry_ref - structural_distance
    else:
        raise ValueError(f"Unknown setup side: {orig_side!r}")

    rev_setup = dict(setup)
    rev_setup["side"] = reverse_side
    rev_setup["structural_stop_price"] = round(reverse_stop, 4)
    rev_setup["entry_price"] = entry_ref
    rev_setup["reverse_side"] = reverse_side
    rev_setup["reverse_entry_reference"] = entry_ref
    rev_setup["reverse_stop"] = round(reverse_stop, 4)
    rev_setup["structural_distance_ticks"] = structural_distance_ticks
    return rev_setup


@dataclass(frozen=True)
class FixedRPolicy:
    """Fixed-R target policy with tradable-tick ceil rounding and optional stop management.

    ``break_even_trigger_r`` is the established break-even lens (and what ``managed_fixed_r_results`` stores).
    ``exit_management`` is the general description (break-even, trailing stops, profit lock) shared by Simulate and
    Automation; the two are mutually exclusive, and a break-even ``exit_management`` is exactly the lens.
    """
    target_r: float = 2.0
    tick_size: float = TICK_SIZE
    execution_model_version: str = "v1"
    policy_name: str = "FixedR"
    direction_mode: str = "original"  # "original" | "reverse"
    break_even_trigger_r: float | None = None  # None = disabled, or e.g. 0.5, 1.0
    exit_management: Optional[ExitManagement] = None  # None = the plain fixed target

    def __post_init__(self) -> None:
        if self.break_even_trigger_r is not None:
            be = float(self.break_even_trigger_r)
            if be <= 0:
                raise ValueError(f"break_even_trigger_r must be positive (> 0), got {be}")
            if be >= self.target_r:
                raise ValueError(
                    f"break_even_trigger_r ({be}) must be strictly less than target_r ({self.target_r})"
                )
        if self.exit_management is not None:
            if self.break_even_trigger_r is not None and self.exit_management.is_managed:
                raise ValueError("Give either break_even_trigger_r or exit_management, not both")
            self.exit_management.validate_against_target(self.target_r)

    @property
    def managed_exit(self) -> Optional[ExitManagement]:
        """The stop management this policy replays, or ``None`` for the plain fixed target."""
        if self.exit_management is not None and self.exit_management.is_managed:
            return self.exit_management
        if self.break_even_trigger_r is not None:
            return ExitManagement(strategy=STRATEGY_BREAK_EVEN, be_arm_r=float(self.break_even_trigger_r))
        return None


@dataclass
class FixedROutcome:
    """Raw per-setup replay outcome."""
    setup_id: str
    policy_name: str
    target_r: float
    execution_model_version: str
    resolution: str

    side: str
    instrument: str

    signal_entry_reference: float
    order_creation_ts: pd.Timestamp

    fill_time: pd.Timestamp | None
    fill_price: float | None

    structural_stop_price: float
    risk_points: float | None
    risk_ticks: int | None
    target_distance_ticks: int | None
    effective_target_r: float | None
    target_price: float | None

    outcome: str  # WIN | LOSS | BREAK_EVEN | AMBIGUOUS | NO_EXIT | INVALID_AT_ENTRY | NO_DATA
    exit_time: pd.Timestamp | None
    exit_price: float | None
    exit_reason: str | None  # TARGET | STOP | BREAK_EVEN | AMBIGUOUS | SESSION_CLOSE | INVALID_RISK | NO_DATA

    bars_examined: int

    # Slippage execution metadata (optional, default to baseline)
    raw_fill_price: float | None = None
    stop_trigger_price: float | None = None
    target_trigger_price: float | None = None
    slippage_profile_name: str | None = None
    entry_slippage_ticks: int = 0
    stop_slippage_ticks: int = 0
    target_slippage_ticks: int = 0

    # Break-Even management metadata
    break_even_trigger_r: float | None = None
    be_activation_price: float | None = None
    be_active: bool = False

    # Managed-exit metadata (strategy that managed the stop; None for the plain fixed target / legacy BE rows)
    exit_strategy: str | None = None
    exit_policy_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert outcome record to dictionary."""
        return asdict(self)


def replay_setup(
    setup: Mapping[str, Any] | pd.Series,
    bars: Iterable[BarRecord],
    policy: FixedRPolicy,
    config: ReplayConfig | None = None,
    slippage: Any = None,
    ambiguity: Any = None,
) -> FixedROutcome:
    """Replay a single setup forward through chronological canonical market bars.
    
    Args:
        setup: Dictionary or Series with setup metadata.
        bars: Iterable of chronological canonical BarRecords at or after order_creation_ts.
        policy: FixedRPolicy defining target_r and tick conventions.
        config: ReplayConfig defining boundary and resolution.
        slippage: Optional SlippageProfile or profile name (default: None / zero slippage).
        ambiguity: OPT-IN resolver of ambiguous bars for explicitly versioned sensitivity studies (see
            :func:`src.replay.managed_exit.walk_managed_exit`).  ``None`` -- every production caller -- is the authoritative
            replay, byte for byte.  A resolver is the only reason the plain fixed target is walked by the shared
            managed-exit walker instead of the inline loop below.
    
    Returns:
        FixedROutcome record.
    """
    from src.replay.slippage import get_slippage_profile

    cfg = config or ReplayConfig()
    slip_profile = get_slippage_profile(slippage)
    tick_size = policy.tick_size

    if policy.direction_mode == "reverse" and "reverse_side" not in setup:
        setup = build_reversed_trade_geometry(setup, tick_size=tick_size)

    setup_id = str(setup["setup_id"])
    side = str(setup["side"]).lower()
    instrument = str(setup["instrument"]).upper()
    signal_entry_ref = float(setup["entry_price"])
    structural_stop_price = float(setup["structural_stop_price"])
    
    order_creation_ts = pd.Timestamp(setup["order_creation_ts"])
    if order_creation_ts.tzinfo is None:
        order_creation_ts = order_creation_ts.tz_localize("UTC")
    else:
        order_creation_ts = order_creation_ts.tz_convert("UTC")

    target_r = policy.target_r
    tick_size = policy.tick_size
    version = policy.execution_model_version
    policy_name = policy.policy_name
    resolution = cfg.resolution

    # Consume bars into an iterator
    bar_iter = iter(bars)
    
    # 1. Determine simulated fill at the first executable price at/after order_creation_ts
    try:
        first_bar = next(bar_iter)
    except StopIteration:
        return FixedROutcome(
            setup_id=setup_id,
            policy_name=policy_name,
            target_r=target_r,
            execution_model_version=version,
            resolution=resolution,
            side=side,
            instrument=instrument,
            signal_entry_reference=signal_entry_ref,
            order_creation_ts=order_creation_ts,
            fill_time=None,
            fill_price=None,
            structural_stop_price=structural_stop_price,
            risk_points=None,
            risk_ticks=None,
            target_distance_ticks=None,
            effective_target_r=None,
            target_price=None,
            outcome="NO_DATA",
            exit_time=None,
            exit_price=None,
            exit_reason="NO_DATA",
            bars_examined=0,
            raw_fill_price=None,
            stop_trigger_price=structural_stop_price,
            target_trigger_price=None,
            slippage_profile_name=slip_profile.name,
            entry_slippage_ticks=slip_profile.entry_slippage_ticks,
            stop_slippage_ticks=slip_profile.stop_slippage_ticks,
            target_slippage_ticks=slip_profile.target_slippage_ticks,
        )

    fill_time = first_bar.ts_event
    raw_fill_price = first_bar.open

    # Apply entry slippage adversely to market/marketable entry fill
    if slip_profile.entry_slippage_ticks > 0:
        if side == "buy":
            fill_price = round(raw_fill_price + (slip_profile.entry_slippage_ticks * tick_size), 4)
        else:
            fill_price = round(raw_fill_price - (slip_profile.entry_slippage_ticks * tick_size), 4)
    else:
        fill_price = raw_fill_price

    # 2. Recalculate actual risk from executed fill to canonical structural stop
    if side == "buy":
        risk_points = fill_price - structural_stop_price
    else:
        risk_points = structural_stop_price - fill_price

    fill_ticks = to_ticks(fill_price, tick_size)
    stop_ticks = to_ticks(structural_stop_price, tick_size)
    risk_ticks = abs(fill_ticks - stop_ticks)

    if risk_points <= 0 or risk_ticks <= 0:
        return FixedROutcome(
            setup_id=setup_id,
            policy_name=policy_name,
            target_r=target_r,
            execution_model_version=version,
            resolution=resolution,
            side=side,
            instrument=instrument,
            signal_entry_reference=signal_entry_ref,
            order_creation_ts=order_creation_ts,
            fill_time=fill_time,
            fill_price=fill_price,
            structural_stop_price=structural_stop_price,
            risk_points=risk_points,
            risk_ticks=risk_ticks,
            target_distance_ticks=None,
            effective_target_r=None,
            target_price=None,
            outcome="INVALID_AT_ENTRY",
            exit_time=fill_time,
            exit_price=None,
            exit_reason="INVALID_RISK",
            bars_examined=1,
            raw_fill_price=raw_fill_price,
            stop_trigger_price=structural_stop_price,
            target_trigger_price=None,
            slippage_profile_name=slip_profile.name,
            entry_slippage_ticks=slip_profile.entry_slippage_ticks,
            stop_slippage_ticks=slip_profile.stop_slippage_ticks,
            target_slippage_ticks=slip_profile.target_slippage_ticks,
        )

    # 3. Recalculate target geometry using explicit tradable-tick ceil rounding
    # Target is recalculated from the executed fill, preserving requested target_r
    target_distance_ticks = math.ceil(target_r * risk_ticks)
    effective_target_r = target_distance_ticks / risk_ticks

    if side == "buy":
        target_ticks = fill_ticks + target_distance_ticks
    else:
        target_ticks = fill_ticks - target_distance_ticks

    target_price = to_price(target_ticks, tick_size)
    resolved_stop_price = to_price(stop_ticks, tick_size)

    # 3b. Managed-exit geometry (the break-even activation level, for the outcome record)
    managed = policy.managed_exit
    be_trigger_r: float | None = None
    be_activation_price: float | None = None
    if managed is not None and managed.has_break_even:
        be_trigger_r = float(managed.be_arm_r)
        activation_distance_ticks = arm_threshold_ticks(be_trigger_r, risk_ticks)
        if side == "buy":
            be_activation_ticks = fill_ticks + activation_distance_ticks
        else:
            be_activation_ticks = fill_ticks - activation_distance_ticks
        be_activation_price = to_price(be_activation_ticks, tick_size)

    # 4. Walk chronological bars starting from the fill bar
    bars_examined = 0
    outcome = "NO_EXIT"
    exit_time = None
    exit_price = None
    exit_reason = "SESSION_CLOSE"
    be_active = False
    stop_trigger = resolved_stop_price

    if managed is None and ambiguity is None:
        # Canonical Fixed-R Replay
        current_bar: BarRecord | None = first_bar

        while current_bar is not None:
            bars_examined += 1
            b_high_ticks = to_ticks(current_bar.high, tick_size)
            b_low_ticks = to_ticks(current_bar.low, tick_size)

            if side == "buy":
                hit_target = b_high_ticks >= target_ticks
                hit_stop = b_low_ticks <= stop_ticks
            else:
                hit_target = b_low_ticks <= target_ticks
                hit_stop = b_high_ticks >= stop_ticks

            if hit_target and hit_stop:
                # Intrabar ambiguity: both touched within the same unresolved bar
                outcome = "AMBIGUOUS"
                exit_time = current_bar.ts_event
                exit_price = None
                exit_reason = "AMBIGUOUS"
                break
            elif hit_target:
                outcome = "WIN"
                exit_time = current_bar.ts_event
                exit_price = _slipped_target_price(target_price, side, slip_profile, tick_size)
                exit_reason = "TARGET"
                break
            elif hit_stop:
                outcome = "LOSS"
                exit_time = current_bar.ts_event
                exit_price = _slipped_stop_price(resolved_stop_price, side, slip_profile, tick_size)
                exit_reason = "STOP"
                break

            try:
                current_bar = next(bar_iter)
            except StopIteration:
                current_bar = None
    else:
        # Managed replay: one shared completed-bar state machine (see src.replay.managed_exit).  The walker decides what
        # happened and at which level; entry/exit slippage and the outcome record stay here, for every strategy.
        last_bar_ts: list[Any] = [None]

        def tracked_bars() -> Iterable[BarRecord]:
            for bar in itertools.chain((first_bar,), bar_iter):
                last_bar_ts[0] = bar.ts_event
                yield bar

        walk = walk_managed_exit(
            is_long=side == "buy", fill_ticks=fill_ticks, stop_ticks=stop_ticks, target_ticks=target_ticks,
            risk_ticks=risk_ticks, exit_management=managed if managed is not None else ExitManagement(),
            bars=tracked_bars(), tick_size=tick_size, resolve_ambiguity=ambiguity,
        )
        bars_examined = walk.bars_examined
        be_active = walk.be_armed
        stop_trigger = to_price(walk.stop_ticks, tick_size)
        if walk.kind == KIND_TARGET:
            outcome, exit_reason = "WIN", "TARGET"
            exit_time = last_bar_ts[0]
            exit_price = _slipped_target_price(target_price, side, slip_profile, tick_size)
        elif walk.kind == KIND_STOP:
            outcome, exit_reason = _STOP_OUTCOMES[walk.stop_source]
            exit_time = last_bar_ts[0]
            exit_price = _slipped_stop_price(to_price(walk.exit_ticks, tick_size), side, slip_profile, tick_size)
        elif walk.kind == KIND_AMBIGUOUS:
            outcome, exit_reason = "AMBIGUOUS", "AMBIGUOUS"
            exit_time = last_bar_ts[0]

    return FixedROutcome(
        setup_id=setup_id,
        policy_name=policy_name,
        target_r=target_r,
        execution_model_version=version,
        resolution=resolution,
        side=side,
        instrument=instrument,
        signal_entry_reference=signal_entry_ref,
        order_creation_ts=order_creation_ts,
        fill_time=fill_time,
        fill_price=fill_price,
        structural_stop_price=structural_stop_price,
        risk_points=round(risk_points, 4),
        risk_ticks=risk_ticks,
        target_distance_ticks=target_distance_ticks,
        effective_target_r=round(effective_target_r, 4),
        target_price=target_price,
        outcome=outcome,
        exit_time=exit_time,
        exit_price=exit_price,
        exit_reason=exit_reason,
        bars_examined=bars_examined,
        raw_fill_price=raw_fill_price,
        stop_trigger_price=stop_trigger,
        target_trigger_price=target_price,
        slippage_profile_name=slip_profile.name,
        entry_slippage_ticks=slip_profile.entry_slippage_ticks,
        stop_slippage_ticks=slip_profile.stop_slippage_ticks,
        target_slippage_ticks=slip_profile.target_slippage_ticks,
        break_even_trigger_r=be_trigger_r,
        be_activation_price=be_activation_price,
        be_active=be_active,
        exit_strategy=None if managed is None else managed.strategy,
        exit_policy_id=None if managed is None else managed.policy_id(),
    )


# Which outcome / reason a stop exit carries, by the rule that installed the stop that was live.
_STOP_OUTCOMES = {
    SOURCE_INITIAL: ("LOSS", "STOP"),
    SOURCE_BREAK_EVEN: ("BREAK_EVEN", "BREAK_EVEN"),
    SOURCE_TRAIL: ("MANAGED_EXIT", "TRAIL_STOP"),
    SOURCE_LOCK: ("MANAGED_EXIT", "LOCK_STOP"),
}


def _slipped_target_price(target_price: float, side: str, slip_profile: Any, tick_size: float) -> float:
    """A target fill: the stored target level, worsened by the profile's target slippage (none for the zero profile)."""
    ticks = slip_profile.target_slippage_ticks
    if ticks > 0:
        return round(target_price - ticks * tick_size, 4) if side == "buy" else round(target_price + ticks * tick_size, 4)
    return target_price


def _slipped_stop_price(stop_price: float, side: str, slip_profile: Any, tick_size: float) -> float:
    """A stop fill (initial, break-even, trail or lock): the exit level, worsened by the stop slippage."""
    ticks = slip_profile.stop_slippage_ticks
    if ticks > 0:
        return round(stop_price - ticks * tick_size, 4) if side == "buy" else round(stop_price + ticks * tick_size, 4)
    return stop_price
