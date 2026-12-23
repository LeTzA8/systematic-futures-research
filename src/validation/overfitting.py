"""Overfitting diagnostics: CSCV Probability of Backtest Overfitting and Deflated Sharpe Ratio."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class CSCVResult:
    """Result of Combinatorially Symmetric Cross-Validation PBO analysis."""

    pbo: float
    logits: np.ndarray
    n_combinations: int
    n_blocks: int
    n_candidates: int


@dataclass(frozen=True)
class DSRResult:
    """Result of Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio calculation."""

    observed_sr: float
    annualized_sr: float
    expected_max_sr: float
    dsr_probability: float
    n_obs: int
    n_trials: int
    skewness: float
    excess_kurtosis: float


def _sharpe_columns(mat: np.ndarray) -> np.ndarray:
    sd = mat.std(axis=0, ddof=1)
    mean = mat.mean(axis=0)
    return np.where(sd > 1e-15, mean / sd, -np.inf)


def cscv_pbo(returns_matrix: np.ndarray, n_blocks: int = 8) -> CSCVResult:
    """Estimate Probability of Backtest Overfitting via CSCV (Bailey et al. 2017).

    Splits ``(n_obs, K)`` returns into ``n_blocks`` contiguous equal blocks (must be even
    and <= 16), evaluates every ``choose(n_blocks, n_blocks // 2)`` in-sample / out-of-sample
    partition, picks the in-sample Sharpe winner, and measures how often it ranks below the
    out-of-sample median.
    """
    mat = np.asarray(returns_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("returns_matrix must be 2D with at least 2 candidate columns.")
    if n_blocks < 4 or n_blocks % 2 != 0 or n_blocks > 16:
        raise ValueError("n_blocks must be an even integer in [4, 16].")
    n_obs, k = mat.shape
    block_len = n_obs // n_blocks
    if block_len < 2:
        raise ValueError("Too few observations for the requested n_blocks.")
    trimmed = mat[: block_len * n_blocks]
    blocks = trimmed.reshape(n_blocks, block_len, k)
    half = n_blocks // 2
    all_idx = set(range(n_blocks))

    logits: list[float] = []
    for is_idx in itertools.combinations(range(n_blocks), half):
        oos_idx = tuple(sorted(all_idx.difference(is_idx)))
        is_sr = _sharpe_columns(blocks[list(is_idx)].reshape(-1, k))
        oos_sr = _sharpe_columns(blocks[list(oos_idx)].reshape(-1, k))
        winner = int(np.argmax(is_sr))
        # Relative rank of IS winner inside OOS (1 = worst, K = best), mapped to (0, 1).
        rank = float(np.sum(oos_sr < oos_sr[winner]) + 0.5 * np.sum(oos_sr == oos_sr[winner]))
        omega = np.clip(rank / float(k), 1.0 / (k + 1.0), k / (k + 1.0))
        logits.append(float(math.log(omega / (1.0 - omega))))

    logits_arr = np.asarray(logits, dtype=float)
    pbo = float(np.mean(logits_arr <= 0.0))
    return CSCVResult(
        pbo=pbo,
        logits=logits_arr,
        n_combinations=len(logits_arr),
        n_blocks=n_blocks,
        n_candidates=k,
    )


def deflated_sharpe_ratio(
    returns: np.ndarray,
    n_trials: int,
    trial_sr_std: float | None = None,
    annualization: float = 252.0,
) -> DSRResult:
    """Compute the Deflated Sharpe Ratio probability (Bailey & Lopez de Prado 2014).

    Adjusts the observed per-period Sharpe ratio for non-normality (skewness and excess
    kurtosis) and selection across ``n_trials`` independent trials. Note: in practice the
    true effective trial count is rarely known exactly; treat DSR as sensitivity across
    plausible ``n_trials`` values rather than a single definitive verdict.
    """
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1 or len(arr) < 10:
        raise ValueError("returns must be a 1D array with at least 10 observations.")
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1.")

    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    if sd <= 1e-15:
        return DSRResult(0.0, 0.0, 0.0, 0.0, n, n_trials, 0.0, 0.0)

    sr = mean / sd
    z = (arr - mean) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # non-excess kurtosis
    excess_kurt = kurt - 3.0

    sr_var = (1.0 - skew * sr + ((kurt - 1.0) / 4.0) * (sr ** 2)) / float(n - 1)
    sr_se = math.sqrt(max(sr_var, 1e-18))

    if n_trials == 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649015329
        if trial_sr_std is None:
            # Default null dispersion under zero-edge independent trials: 1 / sqrt(n - 1).
            trial_sr_std = 1.0 / math.sqrt(float(n - 1))
        z1 = float(norm.ppf(1.0 - 1.0 / float(n_trials)))
        z2 = float(norm.ppf(1.0 - 1.0 / (float(n_trials) * math.e)))
        sr_star = float(trial_sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2))

    prob = float(norm.cdf((sr - sr_star) / sr_se))
    return DSRResult(
        observed_sr=sr,
        annualized_sr=sr * math.sqrt(annualization),
        expected_max_sr=sr_star,
        dsr_probability=prob,
        n_obs=n,
        n_trials=int(n_trials),
        skewness=skew,
        excess_kurtosis=excess_kurt,
    )
