"""Unit tests for point-in-time USD risk budget and futures position sizing."""

from __future__ import annotations

import math
import pytest

from src.market_data.instruments import (
    ES_SPEC,
    NQ_SPEC,
    InstrumentSpec,
    get_instrument_spec,
)
from src.replay.position_sizing import (
    PositionSizingResult,
    size_position,
    size_position_from_setup,
)


# ---------------------------------------------------------------------------
# Instrument Specification & Metadata Tests
# ---------------------------------------------------------------------------

def test_instrument_specs_authoritative_values():
    """Verify ES and NQ tick specs match official CME definitions."""
    assert ES_SPEC.symbol == "ES"
    assert ES_SPEC.tick_size == 0.25
    assert ES_SPEC.tick_value_usd == 12.50
    assert ES_SPEC.point_value_usd == 50.00

    assert NQ_SPEC.symbol == "NQ"
    assert NQ_SPEC.tick_size == 0.25
    assert NQ_SPEC.tick_value_usd == 5.00
    assert NQ_SPEC.point_value_usd == 20.00


def test_get_instrument_spec_lookup():
    """Verify instrument lookup is case-insensitive and rejects unknowns."""
    assert get_instrument_spec("es") == ES_SPEC
    assert get_instrument_spec("ES") == ES_SPEC
    assert get_instrument_spec(" NQ ") == NQ_SPEC
    assert get_instrument_spec("nq") == NQ_SPEC

    with pytest.raises(ValueError, match="Unknown instrument 'YM'"):
        get_instrument_spec("YM")

    with pytest.raises(ValueError, match="non-empty string"):
        get_instrument_spec("")


def test_instrument_tick_conversions():
    """Verify tick arithmetic conversions on InstrumentSpec."""
    spec = ES_SPEC
    assert spec.to_ticks(5000.00) == 20000
    assert spec.to_ticks(5000.25) == 20001
    assert spec.to_price(20001) == 5000.25
    assert spec.price_diff_ticks(5000.00, 5005.00) == 20


# ---------------------------------------------------------------------------
# Required Edge Cases from Specification
# ---------------------------------------------------------------------------

def test_spec_example_1_es():
    """Example 1: ES, 20 tick stop, $12.50/tick, risk budget = $300.
    
    risk/contract = $250
    contracts = 1
    planned risk = $250
    unused = $50
    """
    res = size_position(
        instrument="ES",
        risk_budget_usd=300.0,
        sizing_reference_price=5005.00,
        stop_price=5000.00,  # 5.00 points = 20 ticks
    )
    assert res.instrument == "ES"
    assert res.tick_size == 0.25
    assert res.tick_value_usd == 12.50
    assert res.point_value_usd == 50.00
    assert res.sizing_risk_ticks == 20
    assert res.sizing_risk_per_contract_usd == 250.0
    assert res.contracts == 1
    assert res.planned_position_risk_usd == 250.0
    assert res.unused_risk_budget_usd == 50.0
    assert res.is_tradeable is True
    assert res.actual_fill_price is None


def test_spec_example_2_nq():
    """Example 2: NQ, 20 tick stop, $5/tick, risk budget = $300.
    
    risk/contract = $100
    contracts = 3
    planned risk = $300
    unused = $0
    """
    res = size_position(
        instrument="NQ",
        risk_budget_usd=300.0,
        sizing_reference_price=21005.00,
        stop_price=21000.00,  # 5.00 points = 20 ticks
    )
    assert res.instrument == "NQ"
    assert res.sizing_risk_ticks == 20
    assert res.sizing_risk_per_contract_usd == 100.0
    assert res.contracts == 3
    assert res.planned_position_risk_usd == 300.0
    assert res.unused_risk_budget_usd == 0.0
    assert res.is_tradeable is True


def test_spec_example_3_discrete_sizing():
    """Example 3: Discrete sizing.
    
    NQ: 37 tick stop, $5/tick, risk budget = $300.
    risk/contract = $185
    contracts = 1
    planned risk = $185
    unused = $115
    """
    # 37 ticks * 0.25 = 9.25 points
    res = size_position(
        instrument="NQ",
        risk_budget_usd=300.0,
        sizing_reference_price=21009.25,
        stop_price=21000.00,
    )
    assert res.sizing_risk_ticks == 37
    assert res.sizing_risk_per_contract_usd == 185.0
    assert res.contracts == 1
    assert res.planned_position_risk_usd == 185.0
    assert res.unused_risk_budget_usd == 115.0
    assert res.is_tradeable is True


def test_spec_example_4_cannot_afford_one_contract():
    """Example 4: Cannot afford one contract.
    
    risk budget = $100, risk/contract = $185.
    contracts = 0
    planned risk = $0
    unused = $100
    is_tradeable = False
    """
    res = size_position(
        instrument="NQ",
        risk_budget_usd=100.0,
        sizing_reference_price=21009.25,
        stop_price=21000.00,
    )
    assert res.sizing_risk_ticks == 37
    assert res.sizing_risk_per_contract_usd == 185.0
    assert res.contracts == 0
    assert res.planned_position_risk_usd == 0.0
    assert res.unused_risk_budget_usd == 100.0
    assert res.is_tradeable is False


def test_spec_example_5_exact_boundary():
    """Example 5: Exact boundary (risk budget == risk/contract).
    
    contracts = 1, unused = 0.
    """
    res = size_position(
        instrument="NQ",
        risk_budget_usd=185.0,
        sizing_reference_price=21009.25,
        stop_price=21000.00,  # 37 ticks * $5 = $185
    )
    assert res.contracts == 1
    assert res.planned_position_risk_usd == 185.0
    assert res.unused_risk_budget_usd == 0.0
    assert res.is_tradeable is True


def test_spec_example_6_actual_fill_differs_from_reference():
    """Example 6: Actual fill differs from sizing reference.
    
    Known reference entry: 21000.00, stop: 20995.00 (20 ticks, $100/contract).
    risk_budget_usd = $300 -> contracts = 3.
    
    Actual execution fills worse at 21002.50 (30 ticks away from stop):
    actual_risk_ticks = 30
    actual_risk_per_contract_usd = $150
    actual_position_risk_usd = 3 * $150 = $450
    actual_risk_minus_budget_usd = $450 - $300 = +$150
    
    Quantity MUST remain 3 (point-in-time safe).
    Actual risk is NOT clamped to budget.
    """
    res = size_position(
        instrument="NQ",
        risk_budget_usd=300.0,
        sizing_reference_price=21000.00,
        stop_price=20995.00,
        actual_fill_price=21002.50,
    )
    # Planned metrics stay intact
    assert res.contracts == 3
    assert res.sizing_risk_ticks == 20
    assert res.sizing_risk_per_contract_usd == 100.0
    assert res.planned_position_risk_usd == 300.0
    assert res.unused_risk_budget_usd == 0.0

    # Actual fill metrics computed post-replay
    assert res.actual_fill_price == 21002.50
    assert res.actual_risk_ticks == 30
    assert res.actual_risk_per_contract_usd == 150.0
    assert res.actual_position_risk_usd == 450.0
    assert res.actual_risk_minus_budget_usd == 150.0


def test_spec_example_6_actual_fill_better():
    """Example 6b: Actual fill fills better (less risk than planned)."""
    res = size_position(
        instrument="NQ",
        risk_budget_usd=300.0,
        sizing_reference_price=21000.00,
        stop_price=20995.00,
        actual_fill_price=20997.50,  # 10 ticks away from stop
    )
    assert res.contracts == 3
    assert res.actual_risk_ticks == 10
    assert res.actual_risk_per_contract_usd == 50.0
    assert res.actual_position_risk_usd == 150.0
    assert res.actual_risk_minus_budget_usd == -150.0


def test_spec_example_7_long_and_short_trades():
    """Example 7: Absolute stop distance works identically for Long and Short."""
    # Long trade: entry > stop
    long_res = size_position(
        instrument="ES",
        risk_budget_usd=500.0,
        sizing_reference_price=5010.00,
        stop_price=5000.00,  # 10 points = 40 ticks
    )
    # Short trade: entry < stop
    short_res = size_position(
        instrument="ES",
        risk_budget_usd=500.0,
        sizing_reference_price=5000.00,
        stop_price=5010.00,  # 10 points = 40 ticks
    )

    assert long_res.sizing_risk_ticks == 40
    assert short_res.sizing_risk_ticks == 40
    assert long_res.sizing_risk_per_contract_usd == 500.0
    assert short_res.sizing_risk_per_contract_usd == 500.0
    assert long_res.contracts == 1
    assert short_res.contracts == 1


# ---------------------------------------------------------------------------
# Validation & Error Handling
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_budget", [0.0, -100.0, float("nan"), float("inf"), -float("inf"), "300", None])
def test_spec_example_8_invalid_risk_budget(bad_budget):
    """Example 8a: Reject non-positive or non-finite risk budget."""
    with pytest.raises(ValueError):
        size_position(
            instrument="NQ",
            risk_budget_usd=bad_budget,
            sizing_reference_price=21000.00,
            stop_price=20995.00,
        )


def test_spec_example_8_zero_risk_distance():
    """Example 8b: Reject zero risk distance (entry == stop)."""
    with pytest.raises(ValueError, match="risk distance must be at least 1 tick"):
        size_position(
            instrument="ES",
            risk_budget_usd=300.0,
            sizing_reference_price=5000.00,
            stop_price=5000.00,
        )


@pytest.mark.parametrize("bad_price", [float("nan"), float("inf"), -float("inf"), "invalid", None])
def test_spec_example_8_malformed_prices(bad_price):
    """Example 8c: Reject NaN, inf, or malformed prices."""
    with pytest.raises(ValueError):
        size_position(
            instrument="ES",
            risk_budget_usd=300.0,
            sizing_reference_price=bad_price,
            stop_price=5000.00,
        )

    with pytest.raises(ValueError):
        size_position(
            instrument="ES",
            risk_budget_usd=300.0,
            sizing_reference_price=5000.00,
            stop_price=bad_price,
        )

    if bad_price is not None:
        with pytest.raises(ValueError):
            size_position(
                instrument="ES",
                risk_budget_usd=300.0,
                sizing_reference_price=5005.00,
                stop_price=5000.00,
                actual_fill_price=bad_price,
            )



def test_spec_example_8_unknown_instrument():
    """Example 8d: Reject unknown instrument."""
    with pytest.raises(ValueError, match="Unknown instrument 'CL'"):
        size_position(
            instrument="CL",
            risk_budget_usd=300.0,
            sizing_reference_price=75.00,
            stop_price=74.00,
        )


# ---------------------------------------------------------------------------
# Floating-Point Precision & Rounding
# ---------------------------------------------------------------------------

def test_spec_example_9_floating_point_precision():
    """Example 9: Floating-point precision noise does not affect tick calculation."""
    # 21000.250000000004 vs 20995.000000000004 = exactly 21 ticks
    res = size_position(
        instrument="NQ",
        risk_budget_usd=300.0,
        sizing_reference_price=21000.250000000004,
        stop_price=20995.000000000004,
    )
    assert res.sizing_risk_ticks == 21
    assert res.sizing_risk_per_contract_usd == 105.0
    assert res.contracts == 2
    assert res.planned_position_risk_usd == 210.0
    assert res.unused_risk_budget_usd == 90.0


# ---------------------------------------------------------------------------
# Setup Object Integration
# ---------------------------------------------------------------------------

def test_size_position_from_setup_dict():
    """Verify size_position_from_setup works seamlessly with setup dictionary."""
    setup = {
        "instrument": "NQ",
        "entry_price": 21000.00,
        "structural_stop_price": 20995.00,
    }
    res = size_position_from_setup(setup, risk_budget_usd=300.0, actual_fill_price=21001.00)
    assert res.instrument == "NQ"
    assert res.contracts == 3
    assert res.actual_fill_price == 21001.00
    assert res.actual_risk_ticks == 24
    assert res.actual_risk_per_contract_usd == 120.0
    assert res.actual_position_risk_usd == 360.0


def test_position_sizing_result_to_dict():
    """Verify to_dict returns clean, serializable dictionary."""
    res = size_position(
        instrument="ES",
        risk_budget_usd=300.0,
        sizing_reference_price=5005.00,
        stop_price=5000.00,
        actual_fill_price=5005.25,
    )
    d = res.to_dict()
    assert isinstance(d, dict)
    assert d["instrument"] == "ES"
    assert d["contracts"] == 1
    assert d["actual_fill_price"] == 5005.25
    assert d["actual_risk_ticks"] == 21
    assert d["actual_risk_per_contract_usd"] == 262.5
    assert d["actual_position_risk_usd"] == 262.5
    assert d["actual_risk_minus_budget_usd"] == -37.5
