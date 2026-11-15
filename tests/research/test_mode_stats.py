"""Mode statistics: categorical modes, ties, and exact-value modes that must not mislead."""

from __future__ import annotations

import numpy as np
import pytest

from src.research.mode_stats import categorical_mode, quantized_value_mode
from src.research.path_simulator import PATH_OUTCOME_ORDER, simulate_calendar_start_paths
import pandas as pd
from datetime import date


def test_categorical_unique_mode_count_and_percentage():
    mode = categorical_mode(["FAILED", "PASSED", "FAILED", "EXPIRED", "FAILED"])
    assert mode == {"values": ["FAILED"], "count": 3, "pct": 60.0, "tied": False, "total": 5}


def test_categorical_tied_mode_reports_every_winner_in_declared_order():
    mode = categorical_mode(["EXPIRED", "PASSED", "EXPIRED", "PASSED", "FAILED"], order=["PASSED", "FAILED", "EXPIRED"])
    assert mode["tied"] is True
    assert mode["values"] == ["PASSED", "EXPIRED"]
    assert mode["count"] == 2 and mode["pct"] == 40.0


def test_categorical_empty_input_has_no_mode():
    assert categorical_mode([]) is None


def test_prop_outcome_mode_is_categorical_pass_fail_expire():
    outcomes = ["EXPIRED"] * 7 + ["PASSED"] * 2 + ["FAILED"]
    mode = categorical_mode(outcomes, order=("PASSED", "FAILED", "EXPIRED"))
    assert mode["values"] == ["EXPIRED"] and mode["pct"] == 70.0 and not mode["tied"]


def test_quantized_mode_collapses_float_representation_noise():
    # 0.1 + 0.2 and 0.3 are the same trade-sum; a raw float comparison would call them distinct.
    mode = quantized_value_mode([0.1 + 0.2, 0.3, 0.3000000000001, 1.5], decimals=3)
    assert mode["values"] == [0.3] and mode["count"] == 3 and mode["decimals"] == 3


def test_quantized_mode_is_withheld_when_nothing_repeats():
    # Effectively continuous values: reporting a "most common" one would be misleading.
    rng = np.random.default_rng(3)
    assert quantized_value_mode(rng.normal(size=200), decimals=6) is None


def test_quantized_mode_reports_ties_and_normalises_negative_zero():
    mode = quantized_value_mode([0.0, -0.0, 2.0, 2.0, 5.0], decimals=2)
    assert mode["values"] == [0.0, 2.0] and mode["tied"] is True


def _paths(r_by_day: dict[int, float], net: dict[int, float] | None = None):
    rows = []
    for day, r in r_by_day.items():
        rows.append({"setup_id": f"S{day}", "session_date": date(2024, 1, day), "gross_r": r,
                     "net_r": (net or r_by_day)[day]})
    return pd.DataFrame(rows)


def test_strategy_summary_reports_categorical_and_exact_modes():
    trades = _paths({3: 2.0, 4: -1.0}, net={3: 1.8, 4: -1.1})
    starts = [date(2024, 1, d) for d in (1, 2, 3, 4, 5, 6, 7, 8)]
    summary, *_ = simulate_calendar_start_paths(trades, starts, window_days=2, net_supported=True)
    # Windows: [1,2] none, [2,3] +2R, [3,4] +1R, [4,5] -1R, then four windows with no trade.
    assert summary.zero_trade_window_count == 5
    assert summary.modal_outcome["values"] == ["breakeven"]
    assert summary.modal_outcome["pct"] == pytest.approx(62.5)
    assert set(PATH_OUTCOME_ORDER) == {"profitable", "breakeven", "losing"}
    # Zero-trade windows make 0R the repeating exact value; the Net mode is reported only for zero.
    assert summary.modal_gross_terminal_r["values"] == [0.0]
    assert summary.modal_net_terminal_r["values"] == [0.0]


def test_strategy_net_mode_is_not_reported_for_a_continuous_nonzero_value():
    trades = _paths({1: 1.234, 2: 1.234, 3: 1.234, 4: 1.234}, net={1: 0.9, 2: 0.9, 3: 0.9, 4: 0.9})
    starts = [date(2024, 1, d) for d in (1, 2, 3, 4)]
    summary, *_ = simulate_calendar_start_paths(trades, starts, window_days=1, net_supported=True)
    assert summary.modal_gross_terminal_r["values"] == [1.234]
    assert summary.modal_net_terminal_r is None
    assert summary.modal_outcome["values"] == ["profitable"] and summary.net_modal_outcome["pct"] == 100.0
