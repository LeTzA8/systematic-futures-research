"""Tests for the descriptive statistical layer (src.replay.statistics)."""

from __future__ import annotations

import math
from statistics import NormalDist
import pytest

from src.replay.statistics import (
    calculate_deltas,
    calculate_expectancy,
    wilson_interval,
)


# ---------------------------------------------------------------------------
# Wilson Interval Tests
# ---------------------------------------------------------------------------


def test_wilson_interval_known_values():
    """Verify Wilson interval against exact, independently verified binomial values.

    Formula reference (at 95% two-sided, z ≈ 1.959963984540054):
      center = (p_hat + z^2 / 2n) / (1 + z^2 / n)
      halfwidth = (z / (1 + z^2 / n)) * sqrt(p_hat * (1 - p_hat) / n + z^2 / 4n^2)
    """
    # 50 wins / 50 losses (p_hat = 0.5, symmetric)
    low, high = wilson_interval(50, 50, confidence=0.95)
    assert low is not None and high is not None
    assert low == pytest.approx(40.3832, abs=1e-3)
    assert high == pytest.approx(59.6168, abs=1e-3)
    assert (low + high) / 2.0 == pytest.approx(50.0, abs=1e-6)

    # 40 wins / 60 losses (p_hat = 0.4)
    low, high = wilson_interval(40, 60, confidence=0.95)
    assert low is not None and high is not None
    assert low == pytest.approx(30.9401, abs=1e-3)
    assert high == pytest.approx(49.7997, abs=1e-3)

    # 0 wins / 100 losses (p_hat = 0.0, bounded at 0%)
    low, high = wilson_interval(0, 100, confidence=0.95)
    assert low is not None and high is not None
    assert low == pytest.approx(0.0000, abs=1e-6)
    assert high == pytest.approx(3.6993, abs=1e-3)

    # 100 wins / 0 losses (p_hat = 1.0, bounded at 100%)
    low, high = wilson_interval(100, 0, confidence=0.95)
    assert low is not None and high is not None
    assert low == pytest.approx(96.3007, abs=1e-3)
    assert high == pytest.approx(100.0000, abs=1e-6)

    # 1 win / 1 loss (small sample n = 2)
    low, high = wilson_interval(1, 1, confidence=0.95)
    assert low is not None and high is not None
    assert low == pytest.approx(9.4531, abs=1e-3)
    assert high == pytest.approx(90.5469, abs=1e-3)


def test_wilson_interval_zero_decided_trades_returns_none():
    """Verify wins + losses == 0 returns (None, None) without divide by zero."""
    low, high = wilson_interval(0, 0)
    assert low is None
    assert high is None


def test_wilson_interval_confidence_parameter_uses_normal_dist():
    """Verify confidence parameter dynamically computes z via NormalDist."""
    # 90% confidence: z ≈ 1.6448536
    low_90, high_90 = wilson_interval(50, 50, confidence=0.90)
    # 99% confidence: z ≈ 2.5758293
    low_99, high_99 = wilson_interval(50, 50, confidence=0.99)

    assert low_90 is not None and high_90 is not None
    assert low_99 is not None and high_99 is not None
    # 90% interval must be narrower than 99% interval
    width_90 = high_90 - low_90
    width_99 = high_99 - low_99
    assert width_90 < width_99

    z_90 = NormalDist().inv_cdf(1.0 - (1.0 - 0.90) / 2.0)
    expected_low_90 = ((0.5 + z_90**2 / 200) / (1 + z_90**2 / 100) - (z_90 / (1 + z_90**2 / 100)) * math.sqrt(0.25 / 100 + z_90**2 / 40000)) * 100.0
    assert low_90 == pytest.approx(expected_low_90, abs=1e-5)


def test_wilson_interval_invalid_confidence_raises():
    with pytest.raises(ValueError):
        wilson_interval(10, 10, confidence=1.5)
    with pytest.raises(ValueError):
        wilson_interval(10, 10, confidence=0.0)


# ---------------------------------------------------------------------------
# Expectancy & Net R Tests
# ---------------------------------------------------------------------------


def test_calculate_expectancy_normal_case():
    """40 wins @ +2R, 60 losses @ -1R -> net R = +20R, expectancy = +0.20R/trade."""
    net_r = 40 * 2.0 - 60 * 1.0  # +20.0
    expectancy = calculate_expectancy(net_r, decided_trades=100)
    assert expectancy == pytest.approx(0.20)


def test_calculate_expectancy_zero_decided_or_none():
    """Zero decided trades must return None, never 0.0 or divide-by-zero."""
    assert calculate_expectancy(0.0, decided_trades=0) is None
    assert calculate_expectancy(None, decided_trades=0) is None
    assert calculate_expectancy(None, decided_trades=50) is None


# ---------------------------------------------------------------------------
# Baseline vs Filtered Deltas
# ---------------------------------------------------------------------------


def test_calculate_deltas_percentage_points_and_r():
    """Baseline win rate 33.91%, filtered 35.06% -> +1.15 percentage points.

    Baseline expectancy 0.0172 R, filtered 0.0516 R -> +0.0344 R/trade.
    """
    delta_pp, delta_r = calculate_deltas(
        baseline_win_rate=0.33906979,
        filtered_win_rate=0.35056180,
        baseline_expectancy_r=0.01720938,
        filtered_expectancy_r=0.05168539,
    )
    assert delta_pp == pytest.approx(1.1492, abs=1e-4)
    assert delta_r == pytest.approx(0.034476, abs=1e-5)


def test_calculate_deltas_none_safety():
    delta_pp, delta_r = calculate_deltas(None, 0.35, 0.01, 0.05)
    assert delta_pp is None
    assert delta_r == pytest.approx(0.04)

    delta_pp, delta_r = calculate_deltas(0.35, None, 0.01, None)
    assert delta_pp is None
    assert delta_r is None
