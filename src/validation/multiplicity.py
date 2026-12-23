"""Bootstrap multiple-testing corrections for correlated strategy returns.

Implements one-sided tests (candidate > 0 or candidate > benchmark):
    - White (2000) Reality Check
    - Hansen (2005) Superior Predictive Ability (lower, consistent, upper)
    - Romano-Wolf (2005) stepwise studentized max-statistic FWER adjustment
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bootstrap import stationary_bootstrap_indices


@dataclass(frozen=True)
class MultiplicityResult:
    """Family-wise multiple-testing summary across ``K`` candidates."""

    means: np.ndarray
    t_stats: np.ndarray
    single_p: np.ndarray
    romano_wolf_p: np.ndarray
    white_rc_p: float
    spa_p: dict[str, float]
    avg_block_len: float
    n_boot: int
    n_obs: int
    n_candidates: int


def multiple_testing_test(
    excess_matrix: np.ndarray,
    avg_block_len: float = 20.0,
    n_boot: int = 2000,
    seed: int = 0,
) -> MultiplicityResult:
    """Run White RC, Hansen SPA, and Romano-Wolf stepwise adjustment on ``(n_obs, K)`` data."""
    d_mat = np.asarray(excess_matrix, dtype=float)
    if d_mat.ndim != 2 or d_mat.shape[0] < 3 or d_mat.shape[1] < 1:
        raise ValueError("excess_matrix must be 2D with at least 3 rows and 1 column.")
    n, k = d_mat.shape
    idx = stationary_bootstrap_indices(n, avg_block_len, n_boot, seed=seed)

    # Weight matrix of bootstrap draw counts per observation: (n_boot, n)
    counts = np.zeros((n_boot, n), dtype=np.float64)
    for b in range(n_boot):
        counts[b] = np.bincount(idx[b], minlength=n)

    means = d_mat.mean(axis=0)
    centered_boot = (counts @ (d_mat - means)) / float(n)
    se = np.sqrt((centered_boot ** 2).mean(axis=0))
    se_safe = np.where(se > 1e-12, se, np.inf)
    t_stats = means / se_safe

    # White's Reality Check (unstudentized max mean).
    white_rc_p = float((1 + np.sum(centered_boot.max(axis=1) >= means.max())) / (n_boot + 1))

    # Hansen's SPA test (studentized, three recentering variants).
    threshold = -np.sqrt(2.0 * np.log(max(np.log(max(n, 3)), 1e-9)))
    spa_obs = max(float(t_stats.max()), 0.0)
    spa_p: dict[str, float] = {}
    for label, g_vec in (
        ("lower", np.maximum(means, 0.0)),
        ("consistent", np.where(t_stats >= threshold, means, 0.0)),
        ("upper", means),
    ):
        if label == "upper":
            stat_b = np.maximum((centered_boot / se_safe).max(axis=1), 0.0)
        else:
            stat_b = np.maximum(((centered_boot + (means - g_vec)) / se_safe).max(axis=1), 0.0)
        spa_p[label] = float((1 + np.sum(stat_b >= spa_obs)) / (n_boot + 1))

    # Romano-Wolf stepwise studentized max-statistic adjustment.
    t_boot = centered_boot / se_safe
    single_p = (1.0 + np.sum(t_boot >= t_stats, axis=0)) / (n_boot + 1.0)
    order = np.argsort(-t_stats, kind="stable")
    running_max = np.full(n_boot, -np.inf, dtype=np.float64)
    ordered_p = np.empty(k, dtype=np.float64)
    for j in range(k - 1, -1, -1):
        running_max = np.maximum(running_max, t_boot[:, order[j]])
        ordered_p[j] = (1.0 + np.sum(running_max >= t_stats[order[j]])) / (n_boot + 1.0)
    romano_wolf_p = np.empty(k, dtype=np.float64)
    romano_wolf_p[order] = np.maximum.accumulate(ordered_p)

    return MultiplicityResult(
        means=means,
        t_stats=t_stats,
        single_p=single_p,
        romano_wolf_p=romano_wolf_p,
        white_rc_p=white_rc_p,
        spa_p=spa_p,
        avg_block_len=float(avg_block_len),
        n_boot=int(n_boot),
        n_obs=n,
        n_candidates=k,
    )
