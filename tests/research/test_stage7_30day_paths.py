"""Tests for Stage 7 30-Day Historical Path Simulation and Execution Integration."""

from __future__ import annotations

from datetime import date, datetime, timedelta
import pandas as pd
import pytest

from src.research.path_simulator import (
    EVALUATION_WINDOW_DAYS,
    compute_non_overlapping_start_dates,
    get_eligible_start_dates,
    simulate_calendar_start_paths as _simulate_calendar_start_paths,
    subsample_start_dates,
)


def simulate_calendar_start_paths(
    trades,
    eligible_start_dates,
    window_days=EVALUATION_WINDOW_DAYS,
    *,
    direction_mode="original",
    break_even_trigger_r=None,
    **_execution,
):
    """Exercise the production calendar aggregator with explicit per-trade gross/net R."""
    net_supported = direction_mode == "original" and break_even_trigger_r is None
    rows = [
        {
            "setup_id": trade["setup_id"],
            "session_date": pd.to_datetime(trade["session_date"]).date(),
            "gross_r": float(trade["effective_r"]),
            "net_r": float(trade["effective_r"]) - 0.1,
        }
        for trade in trades
    ]
    frame = pd.DataFrame(rows, columns=["setup_id", "session_date", "gross_r", "net_r"])
    summary, _, _, paths = _simulate_calendar_start_paths(
        frame,
        eligible_start_dates,
        window_days,
        net_supported=net_supported,
        net_notice=None if net_supported else "Net execution is unavailable for this lens.",
    )
    summary_dict = summary.to_dict() if summary else None
    if summary_dict is not None:
        summary_dict["zero_trade_windows"] = summary_dict["zero_trade_window_count"]
    return {
        "paths": [path.to_dict() for path in paths],
        "summary": summary_dict,
    }


def test_window_days_is_fixed_30():
    assert EVALUATION_WINDOW_DAYS == 30


def test_subsample_start_dates_all():
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(100)]
    sampled = subsample_start_dates(dates, requested_count=None)
    assert sampled == dates

    with pytest.raises(ValueError, match="cannot exceed"):
        subsample_start_dates(dates, requested_count=200)


def test_subsample_start_dates_deterministic_midpoint_n1():
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(101)]
    sampled = subsample_start_dates(dates, requested_count=1)
    assert len(sampled) == 1
    assert sampled[0] == dates[50]  # Midpoint of 0..100


def test_subsample_start_dates_formula_no_duplicates():
    # Test M=898, N=250, 100, 50
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(898)]
    for n in (250, 100, 50, 10):
        sampled = subsample_start_dates(dates, requested_count=n)
        assert len(sampled) == n
        # Check uniqueness
        assert len(set(sampled)) == n
        # Check monotonically increasing
        assert sampled == sorted(sampled)
        # Check boundary endpoints
        assert sampled[0] == dates[0]
        assert sampled[-1] == dates[-1]


def test_subsample_start_dates_invalid_n():
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(10)]
    with pytest.raises(ValueError):
        subsample_start_dates(dates, requested_count=0)
    with pytest.raises(ValueError):
        subsample_start_dates(dates, requested_count=-5)
    with pytest.raises(ValueError):
        subsample_start_dates(dates, requested_count=11)


def test_compute_non_overlapping_start_dates():
    # Daily dates from 2023-01-01 to 2023-04-15
    dates = [date(2023, 1, 1) + timedelta(days=i) for i in range(105)]
    non_overlap = compute_non_overlapping_start_dates(dates, window_days=30)
    # First is 2023-01-01
    assert non_overlap[0] == date(2023, 1, 1)
    # Next must be >= 2023-01-01 + 30 days = 2023-01-31
    assert non_overlap[1] == date(2023, 1, 31)
    # Next must be >= 2023-01-31 + 30 days = 2023-03-02
    assert non_overlap[2] == date(2023, 3, 2)
    # Next must be >= 2023-03-02 + 30 days = 2023-04-01
    assert non_overlap[3] == date(2023, 4, 1)
    assert len(non_overlap) == 4


def test_simulate_calendar_start_paths_half_open_and_zero_trade_windows():
    start_dates = [
        date(2023, 1, 1),
        date(2023, 1, 2),
        date(2023, 1, 3),
    ]
    # Trade on 2023-01-01 at 10:00 (inside all 3 windows)
    # Trade on 2023-01-31 at 00:00 (inside window starting 2023-01-02, but NOT 2023-01-01 due to [D, D+30d) half-open)
    trades = [
        {
            "setup_id": "S1",
            "session_date": "2023-01-01",
            "order_creation_ts": datetime(2023, 1, 1, 10, 0),
            "effective_outcome": "WIN",
            "effective_r": 2.0,
            "instrument": "NQ",
            "entry_reference_price": 15000.0,
            "structural_stop_price": 14980.0,
        },
        {
            "setup_id": "S2",
            "session_date": "2023-01-31",
            "order_creation_ts": datetime(2023, 1, 31, 0, 0),
            "effective_outcome": "LOSS",
            "effective_r": -1.0,
            "instrument": "NQ",
            "entry_reference_price": 15100.0,
            "structural_stop_price": 15080.0,
        },
    ]

    result = simulate_calendar_start_paths(
        trades=trades,
        eligible_start_dates=start_dates,
        window_days=30,
        requested_paths=None,
    )

    paths = result["paths"]
    assert len(paths) == 3

    # Path 0: 2023-01-01 to 2023-01-31. Trade S2 is at 2023-01-31 00:00 -> excluded by half-open!
    p0 = paths[0]
    assert p0["start_date"] == "2023-01-01"
    assert p0["end_date"] == "2023-01-31"
    assert p0["trade_count"] == 1
    assert p0["gross_terminal_r"] == 2.0
    assert p0["first_setup_id"] == "S1"
    assert p0["last_setup_id"] == "S1"

    # Path 1: 2023-01-02 to 2023-02-01. Trade S1 is before 2023-01-02 -> S1 excluded. Trade S2 is included.
    p1 = paths[1]
    assert p1["trade_count"] == 1
    assert p1["gross_terminal_r"] == -1.0
    assert p1["first_setup_id"] == "S2"

    # Path with 0 trades
    empty_starts = [date(2024, 1, 1)]
    empty_res = simulate_calendar_start_paths(trades, empty_starts, window_days=30)
    ep = empty_res["paths"][0]
    assert ep["trade_count"] == 0
    assert ep["gross_terminal_r"] == 0.0
    assert ep["gross_max_drawdown_r"] == 0.0
    assert ep["gross_max_runup_r"] == 0.0
    assert ep["first_setup_id"] is None
    assert ep["last_setup_id"] is None
    assert empty_res["summary"]["zero_trade_windows"] == 1


def test_execution_adjusted_gross_vs_net():
    start_dates = [date(2023, 1, 1)]
    trades = [
        {
            "setup_id": "S1",
            "session_date": "2023-01-05",
            "order_creation_ts": datetime(2023, 1, 5, 10, 0),
            "effective_outcome": "WIN",
            "effective_r": 2.0,
            "instrument": "NQ",
            "entry_reference_price": 15000.0,
            "structural_stop_price": 14980.0,  # 20 pts = 80 ticks risk = $1600/contract
        },
    ]

    res = simulate_calendar_start_paths(
        trades=trades,
        eligible_start_dates=start_dates,
        window_days=30,
        risk_budget_usd=300.0,
        fee_profile="prop_firm_standard",
        slippage_profile="light",
    )

    path = res["paths"][0]
    assert path["gross_terminal_r"] == 2.0
    # Net must incorporate fees + slippage penalty and be lower than gross
    assert path["net_terminal_r"] is not None
    assert path["net_terminal_r"] < 2.0
    assert res["summary"]["net_supported"] is True


def test_unsupported_lens_disables_net_cleanly():
    start_dates = [date(2023, 1, 1)]
    trades = [
        {
            "setup_id": "S1",
            "session_date": "2023-01-05",
            "order_creation_ts": datetime(2023, 1, 5, 10, 0),
            "effective_outcome": "WIN",
            "effective_r": 2.0,
            "instrument": "NQ",
            "entry_reference_price": 15000.0,
            "structural_stop_price": 14980.0,
        },
    ]

    # Reverse direction lens
    res_reverse = simulate_calendar_start_paths(
        trades=trades,
        eligible_start_dates=start_dates,
        window_days=30,
        direction_mode="reverse",
    )
    assert res_reverse["summary"]["net_supported"] is False
    assert res_reverse["summary"]["net_notice"] is not None
    assert res_reverse["paths"][0]["gross_terminal_r"] == 2.0
    assert res_reverse["paths"][0]["net_terminal_r"] is None

    # Break-even active lens
    res_be = simulate_calendar_start_paths(
        trades=trades,
        eligible_start_dates=start_dates,
        window_days=30,
        break_even_trigger_r=1.0,
    )
    assert res_be["summary"]["net_supported"] is False
    assert res_be["summary"]["net_notice"] is not None
    assert res_be["paths"][0]["net_terminal_r"] is None
