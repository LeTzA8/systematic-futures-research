"""Unit tests for execution fee simulation and net R calculations."""

from __future__ import annotations

import math
import pytest

from src.market_data.instruments import ES_SPEC, NQ_SPEC
from src.replay.fees import (
    PROP_FIRM_STANDARD_PROFILE,
    RETAIL_STANDARD_PROFILE,
    ZERO_FEE_PROFILE,
    FeeCalculationResult,
    FeeProfile,
    FeeSchedule,
    TradeabilitySummary,
    calculate_trade_fees,
    calculate_trade_fees_from_outcome,
    get_fee_profile,
    summarize_tradeability,
)
from src.replay.position_sizing import size_position


# ---------------------------------------------------------------------------
# Fee Schedule & Profile Tests
# ---------------------------------------------------------------------------

def test_fee_schedule_components_and_total():
    """Verify fee schedule computes correct total across all 5 components."""
    sched = FeeSchedule(
        broker_commission_usd_per_contract_side=0.50,
        exchange_fee_usd_per_contract_side=1.38,
        clearing_fee_usd_per_contract_side=0.20,
        regulatory_fee_usd_per_contract_side=0.02,
        other_fee_usd_per_contract_side=0.05,
    )
    assert sched.total_per_contract_side_usd == 2.15


@pytest.mark.parametrize(
    "bad_val",
    [-0.50, float("nan"), float("inf"), -float("inf"), "invalid"],
)
def test_fee_schedule_rejects_negative_or_non_finite_inputs(bad_val):
    """Verify FeeSchedule rejects negative, NaN, or non-finite values."""
    with pytest.raises(ValueError):
        FeeSchedule(broker_commission_usd_per_contract_side=bad_val)

    with pytest.raises(ValueError):
        FeeSchedule(exchange_fee_usd_per_contract_side=bad_val)


def test_fee_profile_instrument_specific_lookup():
    """Verify FeeProfile returns instrument-specific schedule or default."""
    custom_profile = FeeProfile(
        name="custom_broker",
        default_schedule=FeeSchedule(broker_commission_usd_per_contract_side=0.75),
        instrument_schedules={
            "ES": FeeSchedule(
                broker_commission_usd_per_contract_side=0.50,
                exchange_fee_usd_per_contract_side=1.38,
            ),
            "NQ": FeeSchedule(
                broker_commission_usd_per_contract_side=0.40,
                exchange_fee_usd_per_contract_side=1.38,
            ),
        },
    )

    es_sched = custom_profile.get_schedule("es")
    assert es_sched.broker_commission_usd_per_contract_side == 0.50

    nq_sched = custom_profile.get_schedule("NQ")
    assert nq_sched.broker_commission_usd_per_contract_side == 0.40

    other_sched = custom_profile.get_schedule("YM")
    assert other_sched.broker_commission_usd_per_contract_side == 0.75


def test_get_fee_profile_registry():
    """Verify lookup from global registry."""
    assert get_fee_profile("zero_fee") == ZERO_FEE_PROFILE
    assert get_fee_profile("retail_standard") == RETAIL_STANDARD_PROFILE
    assert get_fee_profile("prop_firm_standard") == PROP_FIRM_STANDARD_PROFILE
    assert get_fee_profile(ZERO_FEE_PROFILE) == ZERO_FEE_PROFILE

    with pytest.raises(ValueError, match="Unknown fee profile 'unknown_broker'"):
        get_fee_profile("unknown_broker")


# ---------------------------------------------------------------------------
# Required Trade Fee Calculations
# ---------------------------------------------------------------------------

def test_single_contract_completed_trade_nq_win():
    """Test 1 contract completed trade on NQ hitting target."""
    # NQ: 20 ticks stop ($100 risk), budget $100 -> 1 contract, planned risk $100
    sz = size_position("NQ", risk_budget_usd=100.0, sizing_reference_price=21000.00, stop_price=20995.00)
    assert sz.contracts == 1
    assert sz.planned_position_risk_usd == 100.0

    # Fill at 21000.00, target at 21010.00 (+40 ticks = +$200 gross)
    # Retail fee: $2.10 per side per contract -> $2.10 entry + $2.10 exit = $4.20 total
    res = calculate_trade_fees(
        instrument="NQ",
        contracts=sz.contracts,
        planned_position_risk_usd=sz.planned_position_risk_usd,
        fee_profile=RETAIL_STANDARD_PROFILE,
        side="buy",
        fill_price=21000.00,
        exit_price=21010.00,
        outcome="WIN",
    )

    assert res.contracts == 1
    assert res.entry_executed is True
    assert res.exit_executed is True
    assert res.entry_fee_usd == 2.10
    assert res.exit_fee_usd == 2.10
    assert res.total_fee_usd == 4.20
    assert res.gross_pnl_usd == 200.00
    assert res.net_pnl_usd == 195.80
    assert res.r_denominator_usd == 100.00
    assert res.gross_r == 2.0000
    assert res.fee_cost_r == 0.0420
    assert res.net_r == 1.9580
    assert round(res.gross_r - res.fee_cost_r, 4) == res.net_r


def test_multiple_contracts_completed_trade_es_loss():
    """Test 3 contracts completed trade on ES hitting stop."""
    # ES: 20 ticks stop ($250 risk/c), budget $800 -> 3 contracts, planned risk $750
    sz = size_position("ES", risk_budget_usd=800.0, sizing_reference_price=5005.00, stop_price=5000.00)
    assert sz.contracts == 3
    assert sz.planned_position_risk_usd == 750.0

    # Fill at 5005.00, stop at 5000.00 (-20 ticks * $12.50 = -$250/c * 3 = -$750 gross)
    # Prop firm profile: $2.25/side/contract -> 3 * $2.25 = $6.75 entry, $6.75 exit -> $13.50 total
    res = calculate_trade_fees(
        instrument="ES",
        contracts=sz.contracts,
        planned_position_risk_usd=sz.planned_position_risk_usd,
        fee_profile=PROP_FIRM_STANDARD_PROFILE,
        side="buy",
        fill_price=5005.00,
        exit_price=5000.00,
        outcome="LOSS",
    )

    assert res.contracts == 3
    assert res.entry_fee_usd == 6.75
    assert res.exit_fee_usd == 6.75
    assert res.total_fee_usd == 13.50
    assert res.gross_pnl_usd == -750.00
    assert res.net_pnl_usd == -763.50
    assert res.r_denominator_usd == 750.00
    assert res.gross_r == -1.0000
    assert res.fee_cost_r == 0.0180
    assert res.net_r == -1.0180
    assert round(res.gross_r - res.fee_cost_r, 4) == res.net_r


def test_zero_fee_profile_parity():
    """Verify ZERO_FEE_PROFILE maintains exact parity between gross and net."""
    res = calculate_trade_fees(
        instrument="NQ",
        contracts=2,
        planned_position_risk_usd=200.0,
        fee_profile=ZERO_FEE_PROFILE,
        side="buy",
        fill_price=21000.00,
        exit_price=21010.00,
        outcome="WIN",
    )
    assert res.entry_fee_usd == 0.0
    assert res.exit_fee_usd == 0.0
    assert res.total_fee_usd == 0.0
    assert res.gross_pnl_usd == 400.00
    assert res.net_pnl_usd == 400.00
    assert res.gross_r == 2.0000
    assert res.fee_cost_r == 0.0000
    assert res.net_r == 2.0000


def test_zero_contract_untradeable_setup_generates_zero_fees():
    """Verify zero-contract setups are SKIPPED/UNTRADEABLE and generate $0 fees."""
    sz = size_position("NQ", risk_budget_usd=50.0, sizing_reference_price=21000.00, stop_price=20995.00)
    assert sz.contracts == 0
    assert sz.is_tradeable is False

    res = calculate_trade_fees(
        instrument="NQ",
        contracts=sz.contracts,
        planned_position_risk_usd=sz.planned_position_risk_usd,
        fee_profile=RETAIL_STANDARD_PROFILE,
        side="buy",
        fill_price=21000.00,
        exit_price=21010.00,
        outcome="WIN",
    )

    assert res.contracts == 0
    assert res.is_tradeable is False
    assert res.entry_fee_usd == 0.0
    assert res.exit_fee_usd == 0.0
    assert res.total_fee_usd == 0.0
    assert res.gross_pnl_usd is None
    assert res.net_pnl_usd is None
    assert res.gross_r is None
    assert res.net_r is None
    assert res.fee_cost_r is None


def test_no_fill_setup_generates_zero_fees():
    """Verify setups that never obtain an execution fill (NO_DATA) generate $0 fees."""
    res = calculate_trade_fees(
        instrument="NQ",
        contracts=2,
        planned_position_risk_usd=200.0,
        fee_profile=RETAIL_STANDARD_PROFILE,
        side="buy",
        fill_price=None,
        exit_price=None,
        outcome="NO_DATA",
    )
    assert res.entry_executed is False
    assert res.exit_executed is False
    assert res.entry_fee_usd == 0.0
    assert res.exit_fee_usd == 0.0
    assert res.total_fee_usd == 0.0
    assert res.gross_pnl_usd is None
    assert res.net_pnl_usd is None


def test_no_exit_trade_charges_entry_side_only():
    """Verify NO_EXIT (entered but unresolved at session cutoff) charges entry fee only."""
    res = calculate_trade_fees(
        instrument="NQ",
        contracts=3,
        planned_position_risk_usd=300.0,
        fee_profile=RETAIL_STANDARD_PROFILE,  # $2.10/side
        side="buy",
        fill_price=21000.00,
        exit_price=None,
        outcome="NO_EXIT",
    )
    assert res.entry_executed is True
    assert res.exit_executed is False
    assert res.entry_fee_usd == 6.30  # 3 * $2.10
    assert res.exit_fee_usd == 0.0
    assert res.total_fee_usd == 6.30
    assert res.gross_pnl_usd is None
    assert res.net_pnl_usd == -6.30
    assert res.fee_cost_r == 0.0210
    assert res.net_r == -0.0210


def test_short_trade_direction_parity():
    """Verify Short trade gross/net calculation works identically."""
    # Sell NQ at 21000.00, exit at 20990.00 (+40 ticks = +$200/c)
    res = calculate_trade_fees(
        instrument="NQ",
        contracts=1,
        planned_position_risk_usd=100.0,
        fee_profile=RETAIL_STANDARD_PROFILE,  # $2.10/side
        side="sell",
        fill_price=21000.00,
        exit_price=20990.00,
        outcome="WIN",
    )
    assert res.gross_pnl_usd == 200.00
    assert res.total_fee_usd == 4.20
    assert res.net_pnl_usd == 195.80
    assert res.gross_r == 2.0000
    assert res.net_r == 1.9580


def test_planned_risk_denominator_with_slippage_fill():
    """Verify Net R is defined strictly relative to PLANNED position risk even with fill slippage."""
    # Sizing: reference entry 21000.00, stop 20995.00 (20 ticks = $100/c).
    # Budget $300 -> 3 contracts. Planned risk = $300.
    # Actual fill: 21002.50 (30 ticks away from stop = $150/c).
    # Actual initial risk = $450.
    # If stopped out at 20995.00:
    # Gross P&L = 3 * (-30 * $5) = -$450.
    # Fees = 3 * 2 * $2.10 = $12.60.
    # Net P&L = -$462.60.
    # Net R MUST be -$462.60 / $300 (planned risk) = -1.542R, NOT relative to $450!
    sz = size_position(
        "NQ",
        risk_budget_usd=300.0,
        sizing_reference_price=21000.00,
        stop_price=20995.00,
        actual_fill_price=21002.50,
    )
    assert sz.contracts == 3
    assert sz.planned_position_risk_usd == 300.0
    assert sz.actual_position_risk_usd == 450.0

    res = calculate_trade_fees(
        instrument="NQ",
        contracts=sz.contracts,
        planned_position_risk_usd=sz.planned_position_risk_usd,
        fee_profile=RETAIL_STANDARD_PROFILE,
        side="buy",
        fill_price=21002.50,
        exit_price=20995.00,
        outcome="LOSS",
    )

    assert res.gross_pnl_usd == -450.00
    assert res.total_fee_usd == 12.60
    assert res.net_pnl_usd == -462.60
    assert res.r_denominator_usd == 300.00
    assert res.gross_r == -1.5000
    assert res.fee_cost_r == 0.0420
    assert res.net_r == -1.5420
    assert round(res.gross_r - res.fee_cost_r, 4) == res.net_r


# ---------------------------------------------------------------------------
# Tradeability Summary Accounting
# ---------------------------------------------------------------------------

def test_tradeability_summary_accounting():
    """Verify zero-contract setups are tracked as untradeable without polluting trade metrics."""
    # 3 setups: 2 tradeable, 1 cannot afford
    sz1 = size_position("NQ", risk_budget_usd=300.0, sizing_reference_price=21000.00, stop_price=20995.00)
    sz2 = size_position("NQ", risk_budget_usd=300.0, sizing_reference_price=21000.00, stop_price=20990.00)
    sz3 = size_position("NQ", risk_budget_usd=50.0, sizing_reference_price=21000.00, stop_price=20995.00)  # untradeable

    summary = summarize_tradeability([sz1, sz2, sz3])
    assert summary.eligible_setups == 3
    assert summary.tradeable_setups == 2
    assert summary.untradeable_setups == 1
    assert summary.tradeability_rate == round(2 / 3, 4)
