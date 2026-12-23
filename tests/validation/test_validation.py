"""Verification tests for dependence-aware statistical validation and leakage controls."""

from __future__ import annotations

import numpy as np
import pytest

from src.validation import (
    block_bootstrap_mean_ci,
    cscv_pbo,
    deflated_sharpe_ratio,
    effective_sample_size,
    future_mutation_check,
    multiple_testing_test,
    spectral_effective_trials,
)


def test_effective_sample_size_and_spectral_trials() -> None:
    rng = np.random.default_rng(10)
    iid = rng.normal(size=1000)
    overlapping = np.convolve(iid, np.ones(20), mode="valid")
    assert effective_sample_size(iid) > 600.0
    assert effective_sample_size(overlapping) < 200.0
    assert effective_sample_size(overlapping, max_lag=30) < 90.0

    # Mean-centered orthogonal columns -> effective trials == K; duplicated columns -> 1.0
    raw = rng.normal(size=(500, 6))
    raw -= raw.mean(axis=0, keepdims=True)
    orth = np.linalg.qr(raw)[0]
    assert spectral_effective_trials(orth) == pytest.approx(6.0, abs=1e-6)
    base = rng.normal(size=(500, 1))
    dups = np.hstack([base] * 5)
    assert spectral_effective_trials(dups) == pytest.approx(1.0, abs=1e-12)


def test_block_bootstrap_ci_widens_on_dependent_series() -> None:
    rng = np.random.default_rng(11)
    iid = rng.normal(0.0, 1.0, size=600)
    dep = np.convolve(iid, np.ones(10) / np.sqrt(10.0), mode="valid")
    ci_iid = block_bootstrap_mean_ci(dep, avg_block_len=1.0, n_boot=1000, seed=1)
    ci_blk = block_bootstrap_mean_ci(dep, avg_block_len=15.0, n_boot=1000, seed=1)
    assert (ci_blk.ci_high - ci_blk.ci_low) > 1.8 * (ci_iid.ci_high - ci_iid.ci_low)


def test_multiple_testing_controls_noise_and_detects_planted_signal() -> None:
    # Check empirical FWER across 20 independent pure-noise panels stays well controlled.
    spa_rejections = 0
    rw_rejections = 0
    for s in range(20):
        noise = np.random.default_rng(100 + s).normal(0.0, 1.0, size=(300, 20))
        res_noise = multiple_testing_test(noise, avg_block_len=5.0, n_boot=400, seed=s)
        spa_rejections += int(res_noise.spa_p["consistent"] < 0.05)
        rw_rejections += int(np.any(res_noise.romano_wolf_p < 0.05))
    assert spa_rejections <= 3
    assert rw_rejections <= 3

    rng = np.random.default_rng(12)
    planted = rng.normal(0.0, 1.0, size=(400, 30))
    planted[:, 0] += 0.35
    res_sig = multiple_testing_test(planted, avg_block_len=10.0, n_boot=1000, seed=2)
    assert res_sig.romano_wolf_p[0] < 0.01
    assert res_sig.spa_p["consistent"] < 0.01


def test_cscv_pbo_and_dsr_behave_as_expected() -> None:
    rng = np.random.default_rng(13)
    noise = rng.normal(0.0, 1.0, size=(800, 12))
    pbo_noise = cscv_pbo(noise, n_blocks=8)
    assert pbo_noise.n_combinations == 70
    assert 0.25 <= pbo_noise.pbo <= 0.80

    with_alpha = noise.copy()
    with_alpha[:, 0] += 0.35
    pbo_alpha = cscv_pbo(with_alpha, n_blocks=8)
    assert pbo_alpha.pbo < 0.15

    r = rng.normal(0.08, 1.0, size=500)
    d1 = deflated_sharpe_ratio(r, n_trials=1)
    d10 = deflated_sharpe_ratio(r, n_trials=10)
    d1000 = deflated_sharpe_ratio(r, n_trials=1000)
    assert d1.dsr_probability > d10.dsr_probability > d1000.dsr_probability


def test_future_mutation_check_catches_lookahead_and_inert_fn() -> None:
    rng = np.random.default_rng(14)
    x = rng.normal(size=100)

    def causal_ma(arr: np.ndarray) -> np.ndarray:
        out = np.full_like(arr, np.nan)
        for i in range(4, len(arr)):
            out[i] = arr[i - 4 : i + 1].mean()
        return out

    def leaky_centered_ma(arr: np.ndarray) -> np.ndarray:
        out = np.full_like(arr, np.nan)
        for i in range(2, len(arr) - 2):
            out[i] = arr[i - 2 : i + 3].mean()
        return out

    def inert_const(arr: np.ndarray) -> np.ndarray:
        return np.zeros_like(arr)

    res_ok = future_mutation_check(x, causal_ma, cutoff_idx=50, seed=0)
    assert res_ok.passed and res_ok.causal_negative_control_ok and res_ok.positive_control_ok

    res_leak = future_mutation_check(x, leaky_centered_ma, cutoff_idx=50, seed=0)
    assert not res_leak.passed and not res_leak.causal_negative_control_ok

    res_inert = future_mutation_check(x, inert_const, cutoff_idx=50, seed=0)
    assert not res_inert.passed and not res_inert.positive_control_ok
