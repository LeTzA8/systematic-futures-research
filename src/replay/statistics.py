"""Focused, interpretable statistical layer for Fixed-R backtest results.

Provides:
- 95% Wilson score interval for binomial win rate proportion (standard library only).
- Net R and expectancy per decided trade.
- Delta comparisons between filtered and baseline populations.

Design Principles:
- Strictly descriptive statistics: no p-values, hypothesis tests, or automated ranking.
- Primary evaluation population is strictly decided trades (WIN + LOSS).
- AMBIGUOUS, NO_EXIT, INVALID_AT_ENTRY, and NO_DATA are excluded from win-rate
  and expectancy calculations and tracked as separate diagnostic categories.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

import numpy as np


def wilson_interval(
    wins: int,
    losses: int,
    confidence: float = 0.95,
) -> tuple[float, float] | tuple[None, None]:
    """Calculate the Wilson score confidence interval for a binomial proportion.

    Parameters:
      wins: Number of winning trades.
      losses: Number of losing trades.
      confidence: Confidence level (default: 0.95).

    Returns:
      (ci_low_pct, ci_high_pct) as percentages in [0.0, 100.0], or (None, None)
      if there are no decided trades (wins + losses == 0).

    Notes:
      - Uses standard normal quantile via statistics.NormalDist:
          z = NormalDist().inv_cdf(1 - (1 - confidence) / 2)
        For confidence=0.95, z ≈ 1.959963984540054.
      - Never degenerates to zero-width on extreme outcomes (all wins / all losses).
      - Clamped to [0.0, 100.0]% to guard against floating-point inaccuracies.
    """
    n = wins + losses
    if n <= 0:
        return None, None

    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")

    p_hat = wins / n
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    z2 = z * z
    denom = 1.0 + (z2 / n)
    center = (p_hat + (z2 / (2.0 * n))) / denom
    radicand = (p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n))
    halfwidth = (z / denom) * math.sqrt(max(0.0, radicand))

    ci_low = max(0.0, center - halfwidth) * 100.0
    ci_high = min(1.0, center + halfwidth) * 100.0

    return ci_low, ci_high


def wilson_interval_arrays(
    wins: np.ndarray,
    losses: np.ndarray,
    confidence: float = 0.95,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized `wilson_interval` over many populations at once.

    Returns (low, high) as FRACTIONS in [0, 1] (not percentages), NaN where
    wins + losses == 0. The arithmetic mirrors `wilson_interval` operation for
    operation, so `low * 100` equals the scalar `ci_low` exactly.
    """
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be between 0 and 1, got {confidence}")
    wins = np.asarray(wins, dtype=np.float64)
    n = wins + np.asarray(losses, dtype=np.float64)
    z = NormalDist().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    z2 = z * z
    with np.errstate(divide="ignore", invalid="ignore"):
        p_hat = wins / n
        denom = 1.0 + (z2 / n)
        center = (p_hat + (z2 / (2.0 * n))) / denom
        radicand = (p_hat * (1.0 - p_hat) / n) + (z2 / (4.0 * n * n))
        halfwidth = (z / denom) * np.sqrt(np.maximum(0.0, radicand))
    low = np.maximum(0.0, center - halfwidth)
    high = np.minimum(1.0, center + halfwidth)
    empty = n <= 0
    low[empty] = np.nan
    high[empty] = np.nan
    return low, high


def calculate_expectancy(net_r: float | None, decided_trades: int) -> float | None:
    """Calculate realized expectancy in R per decided trade.

    Returns:
      net_r / decided_trades if decided_trades > 0 and net_r is not None, else None.
    """
    if decided_trades <= 0 or net_r is None:
        return None
    return net_r / decided_trades


def calculate_deltas(
    baseline_win_rate: float | None,
    filtered_win_rate: float | None,
    baseline_expectancy_r: float | None,
    filtered_expectancy_r: float | None,
) -> tuple[float | None, float | None]:
    """Calculate descriptive difference vs baseline for filtered populations.

    Parameters:
      baseline_win_rate: Proportion in [0.0, 1.0] or None.
      filtered_win_rate: Proportion in [0.0, 1.0] or None.
      baseline_expectancy_r: Expectancy in R/trade or None.
      filtered_expectancy_r: Expectancy in R/trade or None.

    Returns:
      (win_rate_delta_pp, expectancy_delta_r)
      - win_rate_delta_pp: Difference in percentage points (e.g. +1.15 pp).
      - expectancy_delta_r: Difference in R/trade (e.g. +0.034 R/trade).
      Either delta is None if baseline or filtered value is None.
    """
    win_rate_delta_pp: float | None = None
    if baseline_win_rate is not None and filtered_win_rate is not None:
        win_rate_delta_pp = (filtered_win_rate - baseline_win_rate) * 100.0

    expectancy_delta_r: float | None = None
    if baseline_expectancy_r is not None and filtered_expectancy_r is not None:
        expectancy_delta_r = filtered_expectancy_r - baseline_expectancy_r

    return win_rate_delta_pp, expectancy_delta_r
