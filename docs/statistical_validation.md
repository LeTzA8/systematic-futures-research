# Dependence-Aware Statistical Validation

`src/validation/` provides concise, strategy-agnostic implementations of standard
published statistical validation methods designed to prevent overlapping-sample overconfidence,
selection bias, and look-ahead bugs.

## Modules

- **`bootstrap.py`**:
  - `stationary_bootstrap_indices`: Politis-Romano (1994) circular geometric-length blocks.
  - `block_bootstrap_mean_ci`: Percentile CI and centered two-sided p-value under serial dependence.
  - `effective_sample_size`: Bartlett-weighted autocovariance ESS diagnostic (capped at `n`).
  - `spectral_effective_trials`: Correlation-matrix eigenvalue participation ratio measuring
    effective dimensionality across correlated candidate series.
- **`multiplicity.py`**:
  - `multiple_testing_test`: One-sided White (2000) Reality Check, Hansen (2005) SPA
    (`lower`, `consistent`, `upper`), and Romano-Wolf (2005) stepwise studentized
    max-statistic family-wise adjusted p-values.
- **`overfitting.py`**:
  - `cscv_pbo`: Combinatorially Symmetric Cross-Validation Probability of Backtest
    Overfitting (Bailey et al., 2017) across contiguous equal-length blocks.
  - `deflated_sharpe_ratio`: Bailey & Lopez de Prado (2014) DSR adjusting for skewness,
    excess kurtosis, sample length, and `n_trials`. Always treat `n_trials` as a sensitivity
    parameter because informal or correlated trials are rarely exactly countable.
- **`leakage.py`**:
  - `future_mutation_check`: Dual-control causality test pairing a **negative control**
    (scrambling strictly future observations must leave pre-cutoff outputs unchanged) with a
    **positive control** (perturbing pre-cutoff observations must move outputs, proving the
    check cannot silently pass on an inert function).

## Limitations

No retrospective test can substitute for untouched prospective data. All methods in this
package quantify internal consistency, multiplicity risk, or mechanical causality on the
supplied array; they do not establish live trading profitability.
