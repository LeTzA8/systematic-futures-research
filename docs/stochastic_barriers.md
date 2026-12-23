# Stochastic Barrier Modelling

`src/stochastic_barriers/` isolates the mathematics of path-dependent barrier-constrained
accounts (loss floor, profit target, finite deadline, optional trailing floor) from any
market data or trading strategy.

## Modules

- **`analytical.py`**: Closed-form Brownian first-passage probabilities (`p_up_static`,
  `p_pass_trailing_locked`, `p_pass_trailing_unlocked`), eigenfunction/Girsanov finite-horizon
  exit probabilities (`p_exit_by_horizon_static`), Taylor (1975) peak-survival hazard,
  exponential-martingale (Lundberg) overshoot bounds (`wald_bounds_static`), and Markov
  effective sample size.
- **`dp.py`**: Exact finite-horizon backward-induction solver (`BarrierDP`) over discrete
  state `(balance, floor, steps_taken)` plus an infinite-horizon linear
  absorbing Markov-chain oracle (`static_chain`).
- **`monte_carlo.py`**: Vectorised common-random-numbers (CRN) simulator
  (`simulate_barrier_paths`) supporting fixed-expectancy, drifted-Brownian, and arbitrary
  discrete step laws, plus a residual check for the stopped-martingale payout identity
  (`E[payouts] = m * E[turnover] - E[B_T]`).

## Key Structural Result

For zero-drift Brownian motion with loss limit `L = 2000` and target `U = 3000`:

- Static floor (`-L`): `P(pass) = L / (L + U) = 0.4000`, independent of volatility.
- Trailing floor locked at `0`: `P(pass) = exp(-1) * L / U = 0.2453`.
- Unlocked pure trailing floor: `P(pass) = exp(-U / L) = 0.2231`.

Because the trailing floor is the dominant structural cost, comparing a strategy directly
against static-barrier intuition systematically overstates attainable pass probabilities.

## Verification

`tests/stochastic_barriers/test_stochastic_barriers.py` cross-checks:

- Closed-form static formulas against exact `(I - Q) h = r` linear solves.
- Trailing-floor formula against SciPy numerical quadrature.
- Finite-horizon eigenfunction series against a sparse Kolmogorov matrix exponential.
- Discrete `BarrierDP.evaluate` against 50,000-path CRN Monte Carlo.
- Stopped-martingale payout identity and CRN variance reduction.
