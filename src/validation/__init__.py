"""Dependence-aware statistical validation, multiple testing, and leakage checks.

Implements standard published methods without strategy-specific assumptions:
    - Politis-Romano (1994) stationary block bootstrap, ESS, spectral effective trials
    - White (2000) Reality Check, Hansen (2005) SPA, Romano-Wolf (2005) stepwise FWER
    - Bailey et al. (2014/2017) CSCV PBO and Deflated Sharpe Ratio
    - Future-data mutation leakage check with positive control
"""

from .bootstrap import (
    BlockBootstrapCI,
    block_bootstrap_mean_ci,
    effective_sample_size,
    spectral_effective_trials,
    stationary_bootstrap_indices,
)
from .leakage import MutationCheckResult, future_mutation_check
from .multiplicity import MultiplicityResult, multiple_testing_test
from .overfitting import CSCVResult, DSRResult, cscv_pbo, deflated_sharpe_ratio

__all__ = [
    "BlockBootstrapCI",
    "CSCVResult",
    "DSRResult",
    "MultiplicityResult",
    "MutationCheckResult",
    "block_bootstrap_mean_ci",
    "cscv_pbo",
    "deflated_sharpe_ratio",
    "effective_sample_size",
    "future_mutation_check",
    "multiple_testing_test",
    "spectral_effective_trials",
    "stationary_bootstrap_indices",
]
