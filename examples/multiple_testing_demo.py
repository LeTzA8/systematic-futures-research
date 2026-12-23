"""Demonstrate overlapping-sample ESS collapse, multiple-testing corrections, and leakage detection.

Run from the repository root:

    python -m examples.multiple_testing_demo

Uses purely synthetic data (zero market data or private results).
"""

from __future__ import annotations

import numpy as np

from src.validation import (
    block_bootstrap_mean_ci,
    cscv_pbo,
    deflated_sharpe_ratio,
    effective_sample_size,
    future_mutation_check,
    multiple_testing_test,
    spectral_effective_trials,
)


def main() -> None:
    rng = np.random.default_rng(2026)

    print("=== 1. Overlapping Observations Collapse Effective Sample Size ===")
    shocks = rng.normal(0.0, 1.0, size=600)
    overlapping = np.convolve(shocks, np.ones(20) / np.sqrt(20.0), mode="valid")
    ess = effective_sample_size(overlapping)
    ci_naive = block_bootstrap_mean_ci(overlapping, avg_block_len=1.0, n_boot=1500, seed=1)
    ci_block = block_bootstrap_mean_ci(overlapping, avg_block_len=25.0, n_boot=1500, seed=1)
    print(f"Nominal rows: {len(overlapping)} | Bartlett ESS: {ess:.1f} independent observations")
    print(f"Naive IID 95% CI width          : {ci_naive.ci_high - ci_naive.ci_low:.3f}  [{ci_naive.ci_low:+.3f}, {ci_naive.ci_high:+.3f}]")
    print(f"Stationary block-25 95% CI width: {ci_block.ci_high - ci_block.ci_low:.3f}  [{ci_block.ci_low:+.3f}, {ci_block.ci_high:+.3f}]\n")

    print("=== 2. Data Snooping Across 50 Pure-Noise Strategies ===")
    noise = rng.normal(0.0, 1.0, size=(500, 50))
    mt = multiple_testing_test(noise, avg_block_len=10.0, n_boot=1500, seed=2)
    best = int(np.argmax(mt.t_stats))
    dsr1 = deflated_sharpe_ratio(noise[:, best], n_trials=1)
    dsr50 = deflated_sharpe_ratio(noise[:, best], n_trials=50)
    pbo = cscv_pbo(noise[:, :12], n_blocks=8)
    print(f"Best of 50 noise columns: #{best} (annualized SR={dsr1.annualized_sr:+.2f}, single p={mt.single_p[best]:.4f})")
    print(f"Adjusted: Romano-Wolf p={mt.romano_wolf_p[best]:.4f} | White RC p={mt.white_rc_p:.4f} | SPA(consistent) p={mt.spa_p['consistent']:.4f}")
    print(f"Deflated Sharpe Prob: N=1 -> {dsr1.dsr_probability:.3f} | N=50 -> {dsr50.dsr_probability:.3f}")
    print(f"CSCV PBO (12-col subset, 8 blocks / {pbo.n_combinations} splits): {pbo.pbo:.2f}")
    print(f"Spectral effective trials (50 orthogonal noise cols): {spectral_effective_trials(noise):.1f}\n")

    print("=== 3. Future-Data Mutation Leakage Check (with Positive Control) ===")
    series = rng.normal(size=120)

    def causal_rolling(arr: np.ndarray) -> np.ndarray:
        out = np.full_like(arr, np.nan)
        for i in range(4, len(arr)):
            out[i] = arr[i - 4 : i + 1].mean()
        return out

    def centered_rolling_bug(arr: np.ndarray) -> np.ndarray:
        out = np.full_like(arr, np.nan)
        for i in range(2, len(arr) - 2):
            out[i] = arr[i - 2 : i + 3].mean()
        return out

    r_ok = future_mutation_check(series, causal_rolling, cutoff_idx=60)
    r_bad = future_mutation_check(series, centered_rolling_bug, cutoff_idx=60)
    print(f"Causal 5-bar mean   : passed={r_ok.passed} (future_leak={r_ok.max_future_leak_diff:.2e}, past_delta={r_ok.max_past_change_diff:.2f})")
    print(f"Centered 5-bar mean : passed={r_bad.passed} (future_leak={r_bad.max_future_leak_diff:.2e}, past_delta={r_bad.max_past_change_diff:.2f})")


if __name__ == "__main__":
    main()
