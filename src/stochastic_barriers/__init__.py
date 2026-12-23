"""Generic stochastic barrier modelling, exact dynamic programming, and CRN Monte Carlo.

All functions operate on abstract barrier-constrained processes (static or trailing loss
floors, profit targets, finite deadlines, optional per-step gain concentration limits)
with zero strategy-specific or vendor-specific assumptions.
"""

from .analytical import (
    effective_n_markov,
    expected_exit_time_static,
    lundberg_root,
    p_exit_by_horizon_static,
    p_pass_trailing_locked,
    p_pass_trailing_unlocked,
    p_pass_trailing_upper_bound,
    p_up_static,
    peak_survival_hazard,
    theta_of,
    var_winrate_markov,
    wald_bounds_static,
)
from .dp import BarrierDP, BarrierSpec, DPResult, static_chain
from .monte_carlo import (
    ABANDONED,
    EXPIRED,
    FAILED,
    PASSED,
    BarrierOutcome,
    BarrierState,
    BrownianWorld,
    DiscreteWorld,
    FrictionWorld,
    PathWorld,
    buffer_fraction_policy,
    fixed_stake_policy,
    simulate_barrier_paths,
    wald_payout_identity_check,
)

__all__ = [
    "ABANDONED",
    "BarrierDP",
    "BarrierOutcome",
    "BarrierSpec",
    "BarrierState",
    "BrownianWorld",
    "DPResult",
    "DiscreteWorld",
    "EXPIRED",
    "FAILED",
    "FrictionWorld",
    "PASSED",
    "PathWorld",
    "buffer_fraction_policy",
    "effective_n_markov",
    "expected_exit_time_static",
    "fixed_stake_policy",
    "lundberg_root",
    "p_exit_by_horizon_static",
    "p_pass_trailing_locked",
    "p_pass_trailing_unlocked",
    "p_pass_trailing_upper_bound",
    "p_up_static",
    "peak_survival_hazard",
    "simulate_barrier_paths",
    "static_chain",
    "theta_of",
    "var_winrate_markov",
    "wald_bounds_static",
    "wald_payout_identity_check",
]
