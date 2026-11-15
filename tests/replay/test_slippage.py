"""Unit tests for deterministic slippage simulation and target geometry recalculation."""

from __future__ import annotations

import math
import pandas as pd
import pytest

from src.market_data.instruments import ES_SPEC, NQ_SPEC
from src.replay.fees import (
    PROP_FIRM_STANDARD_PROFILE,
    RETAIL_STANDARD_PROFILE,
    ZERO_FEE_PROFILE,
)
from src.replay.fixed_r import FixedROutcome, FixedRPolicy, replay_setup, to_price, to_ticks
from src.replay.path import BarRecord
from src.replay.position_sizing import size_position
from src.replay.slippage import (
    HEAVY_SLIPPAGE_PROFILE,
    IDEAL_SLIPPAGE_PROFILE,
    LIGHT_SLIPPAGE_PROFILE,
    MODERATE_SLIPPAGE_PROFILE,
    STRESS_SLIPPAGE_PROFILE,
    SUPPORTED_SLIPPAGE_PROFILES,
    ZERO_SLIPPAGE_PROFILE,
    ExecutionSideBySide,
    SlippageProfile,
    evaluate_trade_side_by_side,
    get_slippage_profile,
)


def _make_bar(ts_str: str, o: float, h: float, l: float, c: float) -> BarRecord:
    return BarRecord(
        ts_event=pd.Timestamp(ts_str, tz="UTC"),
        open=o,
        high=h,
        low=l,
        close=c,
        volume=100,
    )


# ---------------------------------------------------------------------------
# Profile & Schema Validation
# ---------------------------------------------------------------------------

def test_slippage_profile_defaults_and_validation():
    """Verify SlippageProfile initializes correctly and enforces non-negative integer ticks."""
    p = SlippageProfile(
        name="custom",
        entry_slippage_ticks=1,
        stop_slippage_ticks=2,
        target_slippage_ticks=0,
        forced_exit_slippage_ticks=3,
    )
    assert p.name == "custom"
    assert p.entry_slippage_ticks == 1
    assert p.stop_slippage_ticks == 2
    assert p.target_slippage_ticks == 0
    assert p.forced_exit_slippage_ticks == 3

    # Negative integer rejected
    with pytest.raises(ValueError, match="must be a non-negative integer"):
        SlippageProfile(name="bad", entry_slippage_ticks=-1)

    # Float rejected
    with pytest.raises(ValueError, match="must be a non-negative integer"):
        SlippageProfile(name="bad", stop_slippage_ticks=1.5)  # type: ignore


def test_get_slippage_profile_registry():
    """Verify registry lookups for standard v1 scenarios."""
    assert get_slippage_profile("zero") == ZERO_SLIPPAGE_PROFILE
    assert get_slippage_profile("ideal") == IDEAL_SLIPPAGE_PROFILE
    assert get_slippage_profile("light") == LIGHT_SLIPPAGE_PROFILE
    assert get_slippage_profile("moderate") == MODERATE_SLIPPAGE_PROFILE
    assert get_slippage_profile("heavy") == HEAVY_SLIPPAGE_PROFILE
    assert get_slippage_profile("stress") == STRESS_SLIPPAGE_PROFILE
    assert get_slippage_profile("stress_4t") == HEAVY_SLIPPAGE_PROFILE
    assert get_slippage_profile("stress_8t") == STRESS_SLIPPAGE_PROFILE
    assert get_slippage_profile(None) == ZERO_SLIPPAGE_PROFILE

    assert HEAVY_SLIPPAGE_PROFILE.entry_slippage_ticks == 4
    assert STRESS_SLIPPAGE_PROFILE.entry_slippage_ticks == 8

    with pytest.raises(ValueError, match="Unknown slippage profile 'insane'"):
        get_slippage_profile("insane")


@pytest.mark.parametrize(("alias", "canonical"), [
    ("ideal", "zero"),
    ("stress_4t", "heavy"),
    ("stress_8t", "stress"),
])
def test_profile_alias_and_canonical_replay_outcomes_are_identical(alias, canonical):
    setup = {
        "setup_id": "alias-parity",
        "instrument": "NQ",
        "side": "buy",
        "entry_price": 20010.0,
        "structural_stop_price": 20000.0,
        "order_creation_ts": "2026-03-01T14:30:00Z",
    }
    bars = [
        _make_bar("2026-03-01T14:30:00Z", 20010.0, 20015.0, 20005.0, 20012.0),
        _make_bar("2026-03-01T14:31:00Z", 20012.0, 20035.0, 20008.0, 20030.0),
    ]
    policy = FixedRPolicy(target_r=2.0)
    assert replay_setup(setup, bars, policy=policy, slippage=alias) == replay_setup(
        setup, bars, policy=policy, slippage=canonical
    )


def test_standard_profiles_target_limit_zero_slippage():
    """Verify target limit default is 0 ticks across all standard scenarios."""
    for prof in (
        ZERO_SLIPPAGE_PROFILE,
        LIGHT_SLIPPAGE_PROFILE,
        MODERATE_SLIPPAGE_PROFILE,
        HEAVY_SLIPPAGE_PROFILE,
        STRESS_SLIPPAGE_PROFILE,
    ):
        assert prof.target_slippage_ticks == 0


# ---------------------------------------------------------------------------
# Core Invariant 1: Trigger vs Execution Price Separation
# ---------------------------------------------------------------------------

def test_stop_trigger_remains_structural_stop_while_execution_gets_slippage_long():
    """Structural stop remains the canonical trigger; stop slippage only modifies execution fill."""
    # Long setup: entry ref 20010.00, structural stop trigger = 20000.00
    # Stop slippage = 2 ticks (0.50 pt)
    # Price path:
    # Bar 1: opens at 20010.00, low 20001.00 (stop trigger 20000.00 NOT touched)
    # Bar 2: low touches 20000.00 (stop triggered!)
    setup = {
        "setup_id": "test_sep_long",
        "instrument": "NQ",
        "side": "buy",
        "entry_price": 20010.00,
        "structural_stop_price": 20000.00,
        "order_creation_ts": "2026-03-01T14:30:00Z",
    }
    bars = [
        _make_bar("2026-03-01T14:30:00Z", 20010.00, 20012.00, 20001.00, 20005.00),
        _make_bar("2026-03-01T14:31:00Z", 20005.00, 20006.00, 20000.00, 20000.50),
    ]
    pol = FixedRPolicy(target_r=2.0)
    slip = SlippageProfile(name="test_stop", entry_slippage_ticks=0, stop_slippage_ticks=2)

    outcome = replay_setup(setup, bars, policy=pol, slippage=slip)
    assert outcome.outcome == "LOSS"
    assert outcome.structural_stop_price == 20000.00
    assert outcome.stop_trigger_price == 20000.00
    # Executed stop fill for long is 20000.00 - 0.50 = 19999.50
    assert outcome.exit_price == 19999.50


def test_stop_trigger_remains_structural_stop_while_execution_gets_slippage_short():
    """For short setup, stop trigger remains structural stop; execution fill is higher (adverse)."""
    # Short setup: entry ref 20000.00, structural stop trigger = 20010.00
    # Stop slippage = 2 ticks (0.50 pt)
    setup = {
        "setup_id": "test_sep_short",
        "instrument": "NQ",
        "side": "sell",
        "entry_price": 20000.00,
        "structural_stop_price": 20010.00,
        "order_creation_ts": "2026-03-01T14:30:00Z",
    }
    bars = [
        _make_bar("2026-03-01T14:30:00Z", 20000.00, 20005.00, 19995.00, 20002.00),
        _make_bar("2026-03-01T14:31:00Z", 20002.00, 20010.00, 20001.00, 20008.00),
    ]
    pol = FixedRPolicy(target_r=2.0)
    slip = SlippageProfile(name="test_stop_short", entry_slippage_ticks=0, stop_slippage_ticks=2)

    outcome = replay_setup(setup, bars, policy=pol, slippage=slip)
    assert outcome.outcome == "LOSS"
    assert outcome.structural_stop_price == 20010.00
    assert outcome.stop_trigger_price == 20010.00
    # Executed stop fill for short is 20010.00 + 0.50 = 20010.50
    assert outcome.exit_price == 20010.50


def test_stop_trigger_does_not_pre_trigger_at_slipped_price():
    """Verify price touching the slipped price (19999.50) without touching 20000.00 does NOT stop out.
    
    Wait, for Long, slipped exit is 19999.50, but structural stop trigger is 20000.00.
    If price reaches 20000.25 (never touches 20000.00), it must NOT trigger a stop out!
    """
    setup = {
        "setup_id": "test_no_pretrigger",
        "instrument": "NQ",
        "side": "buy",
        "entry_price": 20010.00,
        "structural_stop_price": 20000.00,
        "order_creation_ts": "2026-03-01T14:30:00Z",
    }
    bars = [
        _make_bar("2026-03-01T14:30:00Z", 20010.00, 20015.00, 20000.25, 20012.00),
    ]
    pol = FixedRPolicy(target_r=2.0)
    slip = SlippageProfile(name="test", entry_slippage_ticks=0, stop_slippage_ticks=2)

    outcome = replay_setup(setup, bars, policy=pol, slippage=slip)
    assert outcome.outcome == "NO_EXIT"
    assert outcome.exit_reason == "SESSION_CLOSE"


# ---------------------------------------------------------------------------
# Core Invariant 2: Recalculate Target Geometry after Entry Slippage
# ---------------------------------------------------------------------------

def test_target_geometry_recalculated_after_entry_slippage_user_spec():
    """Verify exact user example:
    old entry = 100, stop = 90 -> risk = 10 -> +2R target = 120
    slipped entry = 102 (+8 ticks on 0.25 tick size) -> risk = 12 -> +2R target = 126
    """
    setup = {
        "setup_id": "test_spec_geometry",
        "instrument": "NQ",
        "side": "buy",
        "entry_price": 100.00,
        "structural_stop_price": 90.00,
        "order_creation_ts": "2026-03-01T14:30:00Z",
    }
    # Bar 1 opens at 100.00. Entry slippage = 8 ticks (8 * 0.25 = 2.00 pt) -> fill_price = 102.00
    # Stop = 90.00. Risk ticks = (102.00 - 90.00)/0.25 = 48 ticks (12.00 pt).
    # Target distance = 2.0 * 48 = 96 ticks (24.00 pt).
    # Target price = 102.00 + 24.00 = 126.00.
    bars = [
        _make_bar("2026-03-01T14:30:00Z", 100.00, 105.00, 95.00, 102.00),
        _make_bar("2026-03-01T14:31:00Z", 102.00, 126.50, 101.00, 126.00),
    ]
    pol = FixedRPolicy(target_r=2.0)
    slip = SlippageProfile(name="test_8t", entry_slippage_ticks=8, stop_slippage_ticks=0)

    outcome = replay_setup(setup, bars, policy=pol, slippage=slip)
    assert outcome.raw_fill_price == 100.00
    assert outcome.fill_price == 102.00
    assert outcome.risk_ticks == 48
    assert outcome.risk_points == 12.00
    assert outcome.target_distance_ticks == 96
    assert outcome.target_price == 126.00
    assert outcome.outcome == "WIN"
    assert outcome.exit_price == 126.00


def test_entry_slippage_causes_outcome_shift_win_to_loss():
    """Verify that expanding the target geometry can cause a trade to miss target and hit stop instead."""
    # Long setup: entry 20010.00, stop 20000.00 (risk = 10.00 pts, 40 ticks).
    # Under 0 slippage:
    #   Target = 20010.00 + 2 * 10.00 = 20030.00.
    #   Bar 2 high reaches 20030.50 -> HIT TARGET (WIN)!
    # Under 2 ticks entry slippage:
    #   Executed fill = 20010.50. Risk = 10.50 pts (42 ticks).
    #   Target = 20010.50 + 2 * 10.50 = 20031.50.
    #   Bar 2 high 20030.50 < 20031.50 (MISSED TARGET!).
    #   Bar 3 drops to 19999.00 -> HIT STOP (LOSS)!
    setup = {
        "setup_id": "test_outcome_shift",
        "instrument": "NQ",
        "side": "buy",
        "entry_price": 20010.00,
        "structural_stop_price": 20000.00,
        "order_creation_ts": "2026-03-01T14:30:00Z",
    }
    bars = [
        _make_bar("2026-03-01T14:30:00Z", 20010.00, 20015.00, 20005.00, 20012.00),
        _make_bar("2026-03-01T14:31:00Z", 20012.00, 20030.50, 20008.00, 20025.00),
        _make_bar("2026-03-01T14:32:00Z", 20025.00, 20026.00, 19999.00, 19999.50),
    ]
    pol = FixedRPolicy(target_r=2.0)

    # 1. Ideal replay: 0 slippage -> WIN at bar 2
    ideal = replay_setup(setup, bars, policy=pol, slippage=ZERO_SLIPPAGE_PROFILE)
    assert ideal.outcome == "WIN"
    assert ideal.target_price == 20030.00
    assert ideal.exit_time == pd.Timestamp("2026-03-01T14:31:00Z", tz="UTC")

    # 2. Slipped replay: 2 ticks entry slippage -> target is 20031.50 -> misses bar 2 -> LOSS at bar 3
    slipped = replay_setup(setup, bars, policy=pol, slippage=MODERATE_SLIPPAGE_PROFILE)
    assert slipped.outcome == "LOSS"
    assert slipped.target_price == 20031.50
    assert slipped.exit_time == pd.Timestamp("2026-03-01T14:32:00Z", tz="UTC")
    # Stop execution with 2 ticks stop slippage on NQ (0.50 pt)
    assert slipped.exit_price == 19999.50


def test_entry_slippage_causes_outcome_shift_win_to_ambiguous():
    """Verify that entry slippage can expand target into a bar where stop is also touched."""
    setup = {
        "setup_id": "test_win_to_ambig",
        "instrument": "NQ",
        "side": "buy",
        "entry_price": 20010.00,
        "structural_stop_price": 20000.00,
        "order_creation_ts": "2026-03-01T14:30:00Z",
    }
    # Bar 1: opens 20010.00
    # Bar 2: high 20030.50, low 20005.00 (ideal target 20030.00 hit cleanly, stop 20000.00 untouched)
    # Bar 3: high 20035.00, low 19998.00 (both 20031.50 and 20000.00 touched in same bar!)
    bars = [
        _make_bar("2026-03-01T14:30:00Z", 20010.00, 20015.00, 20005.00, 20012.00),
        _make_bar("2026-03-01T14:31:00Z", 20012.00, 20030.50, 20005.00, 20020.00),
        _make_bar("2026-03-01T14:32:00Z", 20020.00, 20035.00, 19998.00, 20010.00),
    ]
    pol = FixedRPolicy(target_r=2.0)

    ideal = replay_setup(setup, bars, policy=pol, slippage=ZERO_SLIPPAGE_PROFILE)
    assert ideal.outcome == "WIN"
    assert ideal.exit_time == pd.Timestamp("2026-03-01T14:31:00Z", tz="UTC")

    slipped = replay_setup(setup, bars, policy=pol, slippage=MODERATE_SLIPPAGE_PROFILE)
    assert slipped.outcome == "AMBIGUOUS"
    assert slipped.exit_time == pd.Timestamp("2026-03-01T14:32:00Z", tz="UTC")


# ---------------------------------------------------------------------------
# Core Invariants 3 & 4: Position Sizing & Net R Mechanics
# ---------------------------------------------------------------------------

def test_side_by_side_evaluation_4_quadrants():
    """Verify evaluate_trade_side_by_side computes all 4 quadrants with frozen contracts and constant planned risk."""
    setup = {
        "setup_id": "test_sbs_complete",
        "instrument": "NQ",
        "side": "buy",
        "entry_price": 20010.00,
        "structural_stop_price": 20000.00,
        "order_creation_ts": "2026-03-01T14:30:00Z",
    }
    # Risk budget $600. Reference entry 20010.00 -> stop 20000.00: 40 ticks = $200/contract.
    # Contracts = floor(600 / 200) = 3 contracts. Planned risk = $600.00.
    sz = size_position("NQ", risk_budget_usd=600.0, sizing_reference_price=20010.00, stop_price=20000.00)
    assert sz.contracts == 3
    assert sz.planned_position_risk_usd == 600.00

    # Bar 1 opens 20010.00.
    # Bar 2 high 20035.00 hits both ideal target (20030.00) and slipped target (20031.50)
    bars = [
        _make_bar("2026-03-01T14:30:00Z", 20010.00, 20015.00, 20005.00, 20012.00),
        _make_bar("2026-03-01T14:31:00Z", 20012.00, 20035.00, 20010.00, 20032.00),
    ]

    sbs = evaluate_trade_side_by_side(
        setup=setup,
        bars=bars,
        contracts=sz.contracts,
        planned_position_risk_usd=sz.planned_position_risk_usd,
        fee_profile=RETAIL_STANDARD_PROFILE,
        slippage_profile=MODERATE_SLIPPAGE_PROFILE,  # 2 ticks entry, 2 ticks stop
        target_r=2.0,
    )

    # Invariants check
    assert sbs.contracts == 3
    assert sbs.planned_position_risk_usd == 600.00
    assert not sbs.outcome_changed_by_slippage  # Both won

    # 1. Ideal Gross: 3 contracts * (20030.00 - 20010.00 = 20.00 pts = 80 ticks) * $5/tick = $1200.00
    assert sbs.ideal_gross.fill_price == 20010.00
    assert sbs.ideal_gross.exit_price == 20030.00
    assert sbs.ideal_gross.gross_pnl_usd == 1200.00
    assert sbs.ideal_gross.total_fee_usd == 0.00
    assert sbs.ideal_gross.net_pnl_usd == 1200.00
    assert sbs.ideal_gross.gross_r == 2.000
    assert sbs.ideal_gross.net_r == 2.000

    # 2. Fee-Adjusted: Gross $1200.00 - fees (3 contracts * 2 sides * $2.10 = $12.60) = $1187.40
    assert sbs.fee_adjusted.gross_pnl_usd == 1200.00
    assert sbs.fee_adjusted.total_fee_usd == 12.60
    assert sbs.fee_adjusted.net_pnl_usd == 1187.40
    assert sbs.fee_adjusted.gross_r == 2.000
    assert sbs.fee_adjusted.fee_cost_r == round(12.60 / 600.0, 4)  # 0.021R
    assert sbs.fee_adjusted.net_r == round(1187.40 / 600.0, 4)     # 1.979R

    # 3. Slippage-Adjusted:
    # Executed entry = 20010.50 (+2 ticks = 0.50 pt)
    # Executed exit = 20031.50 (recomputed target)
    # PnL = 3 contracts * (20031.50 - 20010.50 = 21.00 pts = 84 ticks) * $5 = $1260.00
    assert sbs.slippage_adjusted.fill_price == 20010.50
    assert sbs.slippage_adjusted.exit_price == 20031.50
    assert sbs.slippage_adjusted.gross_pnl_usd == 1260.00
    assert sbs.slippage_adjusted.total_fee_usd == 0.00
    assert sbs.slippage_adjusted.gross_r == round(1260.00 / 600.0, 4)  # 2.100R
    assert sbs.slippage_adjusted.net_r == 2.100

    # 4. Net Fee + Slippage:
    # Gross $1260.00 - fees $12.60 = $1247.40
    # Net R = 1247.40 / 600.00 = 2.079R
    assert sbs.net_fee_slippage.gross_pnl_usd == 1260.00
    assert sbs.net_fee_slippage.total_fee_usd == 12.60
    assert sbs.net_fee_slippage.net_pnl_usd == 1247.40
    assert sbs.net_fee_slippage.net_r == round(1247.40 / 600.0, 4)


def test_zero_contract_untradeable_side_by_side():
    """Zero-contract setups remain untradeable with $0 fees across all quadrants."""
    setup = {
        "setup_id": "test_sbs_zero_ctr",
        "instrument": "NQ",
        "side": "buy",
        "entry_price": 20010.00,
        "structural_stop_price": 20000.00,
        "order_creation_ts": "2026-03-01T14:30:00Z",
    }
    bars = [
        _make_bar("2026-03-01T14:30:00Z", 20010.00, 20035.00, 20008.00, 20030.00),
    ]

    sbs = evaluate_trade_side_by_side(
        setup=setup,
        bars=bars,
        contracts=0,
        planned_position_risk_usd=0.0,
        fee_profile=RETAIL_STANDARD_PROFILE,
        slippage_profile=MODERATE_SLIPPAGE_PROFILE,
    )
    assert not sbs.ideal_gross.is_tradeable
    assert not sbs.net_fee_slippage.is_tradeable
    assert sbs.net_fee_slippage.total_fee_usd == 0.0
    assert sbs.net_fee_slippage.net_pnl_usd is None
    assert sbs.net_fee_slippage.net_r is None


def test_zero_slippage_exact_canonical_parity():
    """Replay with ZERO_SLIPPAGE_PROFILE matches default replay_setup with no slippage argument."""
    setup = {
        "setup_id": "test_parity",
        "instrument": "ES",
        "side": "buy",
        "entry_price": 5000.00,
        "structural_stop_price": 4995.00,
        "order_creation_ts": "2026-03-01T14:30:00Z",
    }
    bars = [
        _make_bar("2026-03-01T14:30:00Z", 5000.00, 5005.00, 4996.00, 5002.00),
        _make_bar("2026-03-01T14:31:00Z", 5002.00, 5012.00, 5001.00, 5011.00),
    ]
    pol = FixedRPolicy(target_r=2.0)

    res_default = replay_setup(setup, bars, policy=pol)
    res_zero = replay_setup(setup, bars, policy=pol, slippage=ZERO_SLIPPAGE_PROFILE)

    assert res_default.outcome == res_zero.outcome
    assert res_default.fill_price == res_zero.fill_price
    assert res_default.target_price == res_zero.target_price
    assert res_default.exit_price == res_zero.exit_price
    assert res_default.risk_ticks == res_zero.risk_ticks
    assert res_default.bars_examined == res_zero.bars_examined
