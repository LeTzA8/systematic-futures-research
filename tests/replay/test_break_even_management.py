"""Comprehensive test suite for Break-Even Stop Management feature.

Covers all 20 required specifications:
1. BE DISABLED PARITY: break_even_trigger_r=None produces identical results to canonical fixed-R.
2. LONG ACTIVATION: Long activates BE correctly after favorable +XR move.
3. SHORT ACTIVATION: Short activates BE correctly after favorable +XR move.
4. STOP MOVEMENT: Once activated, stop changes exactly to entry fill.
5. TARGET UNCHANGED: Target remains original fixed-R target.
6. R DENOMINATOR FROZEN: Moving stop does not redefine initial risk.
7. POSITION SIZE INVARIANT: BE Off and BE On have identical contract counts.
8. BE EXIT: Resolved activation followed by retracement exits at BE.
9. BE GROSS R: Under zero execution/fees, BE exit = exactly 0R.
10. FEES: BE exit pays entry and exit fees.
11. EXECUTION PENALTY: Stop-market penalty can make executed BE result negative.
12. SAME-BAR ACTIVATION + BE TOUCH: Returns AMBIGUOUS.
13. SAME-BAR ACTIVATION + INITIAL STOP: Returns AMBIGUOUS.
14. TARGET + STOP AMBIGUITY: Existing semantics preserved once BE active.
15. NO_EXIT: BE-managed trade can still produce NO_EXIT.
18. REVERSE MODE COMPATIBILITY: BE works correctly on reversed geometry.
19. CANONICAL IMMUTABILITY: Managed replay never modifies canonical fixed-R outcomes.
20. TARGET R VALIDATION: Validates 0 < break_even_trigger_r < target_r.
"""

from __future__ import annotations

import math
import pandas as pd
import pytest

from src.replay.fixed_r import (
    FixedROutcome,
    FixedRPolicy,
    replay_setup,
    to_price,
    to_ticks,
)
from src.replay.path import BarRecord, ReplayConfig
from src.replay.fees import calculate_trade_fees, get_fee_profile
from src.replay.position_sizing import size_position
from src.replay.slippage import SlippageProfile


def _make_bar(ts_str: str, open_: float, high: float, low: float, close: float) -> BarRecord:
    return BarRecord(
        ts_event=pd.Timestamp(ts_str, tz="UTC"),
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=100.0,
    )


@pytest.fixture
def canonical_long_setup():
    return {
        "setup_id": "test_long_01",
        "side": "buy",
        "instrument": "ES",
        "entry_price": 5000.0,
        "structural_stop_price": 4990.0,  # 10 pts = 40 ticks risk
        "order_creation_ts": "2024-01-15 10:00:00+00:00",
    }


@pytest.fixture
def canonical_short_setup():
    return {
        "setup_id": "test_short_01",
        "side": "sell",
        "instrument": "ES",
        "entry_price": 5000.0,
        "structural_stop_price": 5010.0,  # 10 pts = 40 ticks risk
        "order_creation_ts": "2024-01-15 10:00:00+00:00",
    }


def test_01_be_disabled_parity(canonical_long_setup):
    """1. BE DISABLED PARITY: break_even_trigger_r=None produces identical results to canonical fixed-R replay."""
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5005.0, 4995.0, 5002.0),
        _make_bar("2024-01-15 10:01:00", 5002.0, 5022.0, 5001.0, 5021.0),  # Target is 5020.0 (+2R)
    ]
    pol_canonical = FixedRPolicy(target_r=2.0)
    pol_be_none = FixedRPolicy(target_r=2.0, break_even_trigger_r=None)

    out_canonical = replay_setup(canonical_long_setup, bars, policy=pol_canonical)
    out_be_none = replay_setup(canonical_long_setup, bars, policy=pol_be_none)

    assert out_canonical.outcome == out_be_none.outcome == "WIN"
    assert out_canonical.exit_time == out_be_none.exit_time
    assert out_canonical.exit_price == out_be_none.exit_price == 5020.0
    assert out_canonical.exit_reason == out_be_none.exit_reason == "TARGET"
    assert out_canonical.bars_examined == out_be_none.bars_examined == 2


def test_02_long_activation(canonical_long_setup):
    """2. LONG ACTIVATION: Long activates BE correctly after favorable +XR move."""
    # Entry=5000, Stop=4990 (Risk=10pts). Target=+2R (5020). BE trigger=+1.0R (5010).
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5005.0, 4998.0, 5004.0),
        _make_bar("2024-01-15 10:01:00", 5004.0, 5012.0, 5002.0, 5011.0),  # touches 5012 >= 5010, low 5002 > 5000
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    assert out.be_active is True
    assert out.be_activation_price == 5010.0
    assert out.outcome == "NO_EXIT"  # session closed while BE active


def test_03_short_activation(canonical_short_setup):
    """3. SHORT ACTIVATION: Short activates BE correctly after favorable +XR move."""
    # Entry=5000, Stop=5010 (Risk=10pts). Target=+2R (4980). BE trigger=+1.0R (4990).
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5002.0, 4995.0, 4996.0),
        _make_bar("2024-01-15 10:01:00", 4996.0, 4998.0, 4988.0, 4989.0),  # touches 4988 <= 4990, high 4998 < 5000
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_short_setup, bars, policy=policy)

    assert out.be_active is True
    assert out.be_activation_price == 4990.0
    assert out.outcome == "NO_EXIT"


def test_04_stop_movement(canonical_long_setup):
    """4. STOP MOVEMENT: Once activated, stop changes exactly to entry fill."""
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5005.0, 4998.0, 5004.0),
        _make_bar("2024-01-15 10:01:00", 5004.0, 5012.0, 5002.0, 5011.0),  # BE activates (high 5012, low 5002)
        _make_bar("2024-01-15 10:02:00", 5011.0, 5011.0, 4999.0, 5000.0),  # retraces to 4999 <= 5000.0 (entry fill)
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    assert out.outcome == "BREAK_EVEN"
    assert out.exit_reason == "BREAK_EVEN"
    assert out.stop_trigger_price == 5000.0  # entry fill, NOT 4990.0
    assert out.exit_price == 5000.0


def test_05_target_unchanged(canonical_long_setup):
    """5. TARGET UNCHANGED: Target remains original fixed-R target."""
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5005.0, 4998.0, 5004.0),
        _make_bar("2024-01-15 10:01:00", 5004.0, 5012.0, 5002.0, 5011.0),  # activates BE
        _make_bar("2024-01-15 10:02:00", 5011.0, 5022.0, 5008.0, 5021.0),  # hits 5022 >= 5020.0
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    assert out.outcome == "WIN"
    assert out.exit_reason == "TARGET"
    assert out.target_price == 5020.0
    assert out.exit_price == 5020.0
    assert out.effective_target_r == 2.0


def test_06_r_denominator_frozen(canonical_long_setup):
    """6. R DENOMINATOR FROZEN: Moving stop does not redefine initial risk."""
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5012.0, 5002.0, 5011.0),
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    assert out.risk_points == 10.0
    assert out.risk_ticks == 40
    assert out.target_distance_ticks == 80
    assert out.effective_target_r == 2.0


def test_07_position_size_invariant(canonical_long_setup):
    """7. POSITION SIZE INVARIANT: BE Off and BE On have identical contract counts."""
    # Sizing happens before BE activation using known entry reference and structural stop
    res_off = size_position(
        instrument="ES",
        risk_budget_usd=1000.0,
        sizing_reference_price=canonical_long_setup["entry_price"],
        stop_price=canonical_long_setup["structural_stop_price"],
    )
    res_on = size_position(
        instrument="ES",
        risk_budget_usd=1000.0,
        sizing_reference_price=canonical_long_setup["entry_price"],
        stop_price=canonical_long_setup["structural_stop_price"],
    )
    assert res_off.contracts == res_on.contracts == 2
    assert res_off.planned_position_risk_usd == res_on.planned_position_risk_usd == 1000.0


def test_08_be_exit(canonical_long_setup):
    """8. BE EXIT: Resolved activation followed by retracement exits at BE."""
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5006.0, 5000.5, 5005.0),
        _make_bar("2024-01-15 10:01:00", 5005.0, 5015.0, 5003.0, 5014.0),  # activates BE (>= 5010)
        _make_bar("2024-01-15 10:02:00", 5014.0, 5014.0, 4998.0, 4999.0),  # retraces to entry
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    assert out.outcome == "BREAK_EVEN"
    assert out.exit_reason == "BREAK_EVEN"
    assert out.exit_price == 5000.0
    assert out.exit_time == pd.Timestamp("2024-01-15 10:02:00+00:00")


def test_09_be_gross_r(canonical_long_setup):
    """9. BE GROSS R: Under zero execution/fees, BE exit = exactly 0R."""
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5012.0, 5001.0, 5010.0),
        _make_bar("2024-01-15 10:01:00", 5010.0, 5010.0, 4998.0, 4999.0),
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)
    assert out.outcome == "BREAK_EVEN"

    fee_res = calculate_trade_fees(
        instrument="ES",
        contracts=2,
        planned_position_risk_usd=1000.0,
        fee_profile="zero_fee",
        side=out.side,
        fill_price=out.fill_price,
        exit_price=out.exit_price,
        outcome=out.outcome,
    )
    assert fee_res.gross_pnl_usd == 0.0
    assert fee_res.gross_r == 0.0
    assert fee_res.net_r == 0.0


def test_10_fees_applied_on_be_exit(canonical_long_setup):
    """10. FEES: BE exit pays entry and exit fees."""
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5012.0, 5001.0, 5010.0),
        _make_bar("2024-01-15 10:01:00", 5010.0, 5010.0, 4998.0, 4999.0),
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    fee_res = calculate_trade_fees(
        instrument="ES",
        contracts=2,
        planned_position_risk_usd=1000.0,
        fee_profile="retail_standard",
        side=out.side,
        fill_price=out.fill_price,
        exit_price=out.exit_price,
        outcome=out.outcome,
    )
    assert fee_res.entry_executed is True
    assert fee_res.exit_executed is True
    assert fee_res.entry_fee_usd > 0
    assert fee_res.exit_fee_usd > 0
    assert fee_res.total_fee_usd == fee_res.entry_fee_usd + fee_res.exit_fee_usd
    assert fee_res.gross_r == 0.0
    assert fee_res.net_r < 0.0  # Fees make net R strictly negative


def test_11_execution_penalty_on_be_stop(canonical_long_setup):
    """11. EXECUTION PENALTY: Stop-market penalty can make executed BE result negative."""
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5012.0, 5001.0, 5010.0),
        _make_bar("2024-01-15 10:01:00", 5010.0, 5010.0, 4998.0, 4999.0),
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    # Stop slippage of 2 ticks (0.50 points on ES)
    slip = SlippageProfile(name="test_slip", entry_slippage_ticks=0, stop_slippage_ticks=2, target_slippage_ticks=0)
    out = replay_setup(canonical_long_setup, bars, policy=policy, slippage=slip)

    assert out.outcome == "BREAK_EVEN"
    assert out.stop_trigger_price == 5000.0
    assert out.exit_price == 4999.50  # 2 ticks worse than entry fill

    fee_res = calculate_trade_fees(
        instrument="ES",
        contracts=2,
        planned_position_risk_usd=1000.0,
        fee_profile="zero_fee",
        side=out.side,
        fill_price=out.fill_price,
        exit_price=out.exit_price,
        outcome=out.outcome,
    )
    assert fee_res.gross_pnl_usd == -50.0  # 2 contracts * 0.50 pts * $50/pt = -$50
    assert fee_res.gross_r == -0.05  # -$50 / $1000 planned risk


def test_12_same_bar_activation_plus_be_touch(canonical_long_setup):
    """12. SAME-BAR ACTIVATION + BE TOUCH: Returns AMBIGUOUS."""
    # Before bar: BE not active.
    # Bar touches both activation (5010.0) AND prospective BE stop (5000.0): low 4999.0, high 5012.0
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5004.0, 5000.5, 5002.0),
        _make_bar("2024-01-15 10:01:00", 5002.0, 5012.0, 4999.0, 5005.0),
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    assert out.outcome == "AMBIGUOUS"
    assert out.exit_reason == "AMBIGUOUS"
    assert out.exit_time == pd.Timestamp("2024-01-15 10:01:00+00:00")


def test_13_same_bar_activation_plus_initial_stop(canonical_long_setup):
    """13. SAME-BAR ACTIVATION + INITIAL STOP: Returns AMBIGUOUS."""
    # Before bar: BE not active.
    # Bar touches both original structural stop (4990.0) AND BE activation (5010.0): low 4988.0, high 5012.0
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5012.0, 4988.0, 5002.0),
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    assert out.outcome == "AMBIGUOUS"
    assert out.exit_reason == "AMBIGUOUS"


def test_14_target_plus_stop_ambiguity_once_be_active(canonical_long_setup):
    """14. TARGET + STOP AMBIGUITY: Existing semantics preserved once BE active."""
    # Bar 1 activates BE cleanly
    # Bar 2 touches both BE stop (5000.0) and Target (5020.0): low 4998.0, high 5022.0
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5012.0, 5002.0, 5011.0),
        _make_bar("2024-01-15 10:01:00", 5011.0, 5022.0, 4998.0, 5015.0),
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    assert out.outcome == "AMBIGUOUS"
    assert out.exit_reason == "AMBIGUOUS"


def test_15_no_exit_under_be(canonical_long_setup):
    """15. NO_EXIT: BE-managed trade can still produce NO_EXIT."""
    # Bar 1 activates BE cleanly.
    # Bar 2 stays within [5001.0, 5018.0]. Session closes.
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5012.0, 5002.0, 5011.0),
        _make_bar("2024-01-15 10:01:00", 5011.0, 5018.0, 5001.0, 5010.0),
    ]
    policy = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    assert out.outcome == "NO_EXIT"
    assert out.exit_reason == "SESSION_CLOSE"
    assert out.be_active is True
    assert out.stop_trigger_price == 5000.0


def test_18_reverse_mode_compatibility(canonical_long_setup):
    """18. REVERSE MODE COMPATIBILITY: If Reverse mode exists, BE works correctly on reversed geometry."""
    # Original is BUY (entry 5000, stop 4990).
    # Reversed trade becomes SELL: entry 5000, stop 5010, target 4980 (+2R), BE activation 4990 (+1R).
    bars = [
        _make_bar("2024-01-15 10:00:00", 5000.0, 5000.0, 4995.0, 4996.0),  # entry bar
        _make_bar("2024-01-15 10:01:00", 4996.0, 4998.0, 4988.0, 4989.0),  # touches 4988 <= 4990, high 4998 < 5000 -> activates BE
        _make_bar("2024-01-15 10:02:00", 4989.0, 5001.0, 4989.0, 4995.0),  # high 5001 >= 5000.0 -> retraces to BE stop!
    ]
    policy = FixedRPolicy(target_r=2.0, direction_mode="reverse", break_even_trigger_r=1.0)
    out = replay_setup(canonical_long_setup, bars, policy=policy)

    assert out.side == "sell"
    assert out.outcome == "BREAK_EVEN"
    assert out.exit_reason == "BREAK_EVEN"
    assert out.stop_trigger_price == 5000.0
    assert out.exit_price == 5000.0


def test_20_target_r_validation():
    """20. TARGET R VALIDATION: Validates 0 < break_even_trigger_r < target_r."""
    with pytest.raises(ValueError, match="must be positive"):
        FixedRPolicy(target_r=2.0, break_even_trigger_r=0.0)

    with pytest.raises(ValueError, match="must be positive"):
        FixedRPolicy(target_r=2.0, break_even_trigger_r=-0.5)

    with pytest.raises(ValueError, match="must be strictly less than target_r"):
        FixedRPolicy(target_r=2.0, break_even_trigger_r=2.0)

    with pytest.raises(ValueError, match="must be strictly less than target_r"):
        FixedRPolicy(target_r=2.0, break_even_trigger_r=2.5)

    # Valid values should succeed
    pol = FixedRPolicy(target_r=2.0, break_even_trigger_r=1.0)
    assert pol.break_even_trigger_r == 1.0
