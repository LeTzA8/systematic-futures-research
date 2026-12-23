"""Stationary block bootstrap, effective sample size, and spectral trial redundancy."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BlockBootstrapCI:
    """Summary of a stationary block-bootstrap confidence interval for a mean."""

    mean: float
    se: float
    ci_low: float
    ci_high: float
    p_two_sided: float
    avg_block_len: float
    n_boot: int


def stationary_bootstrap_indices(
    n: int,
    avg_block_len: float,
    n_boot: int,
    seed: int = 0,
) -> np.ndarray:
    """Return ``(n_boot, n)`` index matrix using Politis-Romano (1994) stationary blocks.

    Block lengths follow a geometric distribution with mean ``avg_block_len`` and
    circular wrap-around across ``[0, n)``.
    """
    if n <= 0 or n_boot <= 0:
        raise ValueError("n and n_boot must be positive integers.")
    rng = np.random.default_rng(seed)
    if avg_block_len <= 1.0:
        return rng.integers(0, n, size=(n_boot, n), dtype=np.int64)

    p_new = min(1.0, 1.0 / float(avg_block_len))
    starts = rng.integers(0, n, size=(n_boot, n), dtype=np.int64)
    reset = rng.random(size=(n_boot, n)) < p_new
    reset[:, 0] = True
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(reset[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def block_bootstrap_mean_ci(
    x: np.ndarray,
    avg_block_len: float = 20.0,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> BlockBootstrapCI:
    """Compute a stationary block-bootstrap percentile CI and centered two-sided p-value."""
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1 or len(arr) < 2:
        raise ValueError("x must be a 1D array with at least 2 observations.")
    n = len(arr)
    mean = float(arr.mean())
    idx = stationary_bootstrap_indices(n, avg_block_len, n_boot, seed=seed)
    boot_means = arr[idx].mean(axis=1)
    se = float(boot_means.std(ddof=1))
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    centered = boot_means - mean
    p_val = float((1 + np.sum(np.abs(centered) >= abs(mean))) / (n_boot + 1))
    return BlockBootstrapCI(
        mean=mean,
        se=se,
        ci_low=lo,
        ci_high=hi,
        p_two_sided=p_val,
        avg_block_len=float(avg_block_len),
        n_boot=int(n_boot),
    )


def effective_sample_size(x: np.ndarray, max_lag: int | None = None) -> float:
    """Estimate effective independent sample size via Bartlett-weighted autocovariance.

    Returns ``n / (1 + 2 * sum_{k=1}^{L} (1 - k/(L+1)) * rho_k)``, bounded in ``[1, n]``.
    """
    arr = np.asarray(x, dtype=float)
    n = len(arr)
    if n < 3:
        return float(max(n, 1))
    centered = arr - arr.mean()
    var = float(np.dot(centered, centered)) / n
    if var <= 1e-18:
        return float(n)
    if max_lag is None:
        max_lag = max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    max_lag = min(max_lag, n - 1)
    lr_ratio = 1.0
    for k in range(1, max_lag + 1):
        cov_k = float(np.dot(centered[:-k], centered[k:])) / n
        rho_k = cov_k / var
        weight = 1.0 - k / (max_lag + 1.0)
        lr_ratio += 2.0 * weight * rho_k
    lr_ratio = max(lr_ratio, 1.0)
    return float(min(n, max(1.0, n / lr_ratio)))


def spectral_effective_trials(returns_matrix: np.ndarray) -> float:
    """Participation ratio ``(sum lambda_i)^2 / sum lambda_i^2`` of the correlation matrix.

    Measures effective dimensionality among ``K`` correlated candidate return series:
    equals ``K`` for orthogonal series and ``1.0`` for perfectly collinear copies.
    """
    mat = np.asarray(returns_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[1] < 1:
        raise ValueError("returns_matrix must be 2D (n_obs, n_candidates).")
    std = mat.std(axis=0)
    keep = std > 1e-15
    if not np.any(keep):
        return 0.0
    if int(keep.sum()) == 1:
        return 1.0
    corr = np.corrcoef(mat[:, keep], rowvar=False)
    eigvals = np.linalg.eigvalsh(corr)
    eigvals = np.maximum(eigvals, 0.0)
    denom = float(np.sum(eigvals ** 2))
    if denom <= 0.0:
        return 0.0
    return float((np.sum(eigvals) ** 2) / denom)
