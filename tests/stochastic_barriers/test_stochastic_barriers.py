"""Verification tests for generic stochastic barrier modelling."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.sparse import diags
from scipy.sparse.linalg import expm_multiply

from src.stochastic_barriers import (
    BarrierDP,
    BarrierSpec,
    FrictionWorld,
    buffer_fraction_policy,
    effective_n_markov,
    expected_exit_time_static,
    lundberg_root,
    p_exit_by_horizon_static,
    p_pass_trailing_locked,
    p_pass_trailing_unlocked,
    p_pass_trailing_upper_bound,
    p_up_static,
    peak_survival_hazard,
    simulate_barrier_paths,
    static_chain,
    theta_of,
    wald_bounds_static,
    wald_payout_identity_check,
)


@pytest.mark.parametrize("theta", [-0.0004, 0.0, 0.0003])
def test_static_closed_form_matches_exact_markov_chain(theta: float) -> None:
    a, b = 30, 20
    p = 0.5 if theta == 0.0 else 1.0 / (1.0 + math.exp(-theta))
    exact = static_chain([-1, 1], [1.0 - p, p], upper=a, lower=b)
    closed = p_up_static(a, b, theta)
    assert abs(closed - exact["p_up"]) < 1e-12
    if theta == 0.0:
        assert abs(expected_exit_time_static(a, b, 0.0, 1.0) - exact["e_tau"]) < 1e-10


def test_trailing_locked_closed_form_and_quadrature() -> None:
    # Zero drift, L=2000, U=3000 -> exp(-1) * 2 / 3
    zero_val = p_pass_trailing_locked(2000.0, 3000.0, 0.0)
    assert abs(zero_val - math.exp(-1.0) * (2.0 / 3.0)) < 1e-15
    assert zero_val < p_pass_trailing_upper_bound(2000.0, 3000.0, 0.0)
    assert p_pass_trailing_unlocked(2000.0, 3000.0, 0.0) == pytest.approx(math.exp(-1.5))

    for theta in (-0.0005, 0.0, 0.0004):
        L, U = 2000.0, 3000.0
        h = peak_survival_hazard(L, theta)
        integral, _ = quad(lambda _: h, 0.0, L)
        quad_val = math.exp(-integral) * p_up_static(U - L, L, theta)
        assert abs(p_pass_trailing_locked(L, U, theta) - quad_val) < 1e-12


def test_finite_horizon_series_matches_kolmogorov_expm() -> None:
    a, b, horizon = 3000.0, 2000.0, 21.0
    for mu, sigma in ((0.0, 600.0), (-30.0, 600.0), (30.0, 1000.0)):
        n = 400
        x = np.linspace(-b, a, n + 1)
        h = x[1] - x[0]
        xi = x[1:-1]
        lo = sigma ** 2 / (2 * h * h) - mu / (2 * h)
        up = sigma ** 2 / (2 * h * h) + mu / (2 * h)
        main = -sigma ** 2 / (h * h)
        A = diags([np.full(len(xi) - 1, lo), np.full(len(xi), main), np.full(len(xi) - 1, up)], [-1, 0, 1])
        m = len(xi)
        big = np.zeros((m + 1, m + 1))
        big[:m, :m] = A.toarray()
        big[m - 1, m] = up
        u0 = np.zeros(m + 1)
        u0[m] = 1.0
        u_t = expm_multiply(big * horizon, u0)
        i0 = int(np.argmin(np.abs(xi)))
        series_up, _ = p_exit_by_horizon_static(a, b, mu, sigma, horizon)
        assert abs(float(u_t[i0]) - series_up) < 1e-4


def test_lundberg_and_wald_bounds_bracket_exact_chain() -> None:
    # Step law with overshoot: {-2, +3}
    for probs in ([0.62, 0.38], [0.60, 0.40], [0.55, 0.45]):
        vals = [-2, 3]
        lo, hi = wald_bounds_static(vals, probs, a=10, b=8)
        exact = static_chain(vals, probs, upper=10, lower=8)["p_up"]
        assert lo - 1e-12 <= exact <= hi + 1e-12
    assert lundberg_root([-1, 1], [0.5, 0.5]) is None


def test_dp_evaluate_matches_crn_mc_and_solve_beats_fractional() -> None:
    spec = BarrierSpec(
        loss_limit=2000,
        target=3000,
        step=200,
        horizon=12,
        opportunity_prob=0.95,
        min_steps=2,
        regimes=[(1.0, -0.05)],
    )
    dp = BarrierDP(spec)

    # Evaluate fixed fractional policy in both DP and MC
    def dp_pol(t, d, S, F, m):
        buf = np.maximum(S - F, 0)
        g = ((0.5 * buf) // spec.step) * spec.step
        w = np.full_like(g, 1000)
        return g, w

    dp_res = dp.evaluate(dp_pol)
    dp_p = dp_res.p_pass()

    def mc_pol(st):
        g = np.floor((0.5 * st.buffer) / spec.step) * spec.step
        w = np.full_like(g, 1000.0)
        r = np.where(g > 0, w / np.maximum(g, 1.0), 1.0)
        return g, r

    mc_res = simulate_barrier_paths(spec, FrictionWorld(-0.05), mc_pol, n_paths=50_000, seed=42)
    assert abs(mc_res.p_pass - dp_p) < 3.5 * mc_res.se_pass

    # Optimal DP should weakly dominate the naive fractional heuristic
    opt = dp.solve(keep_policy=True)
    assert opt.p_pass() >= dp_p - 1e-12
    g0, w0 = opt.action(0, 0, 0)
    assert g0 > 0 and w0 > 0


def test_crn_reduces_variance_and_wald_payout_identity_holds() -> None:
    spec = BarrierSpec(loss_limit=2000, target=3000, step=100, horizon=21, opportunity_prob=0.92, min_steps=1)
    world = FrictionWorld(-0.04)
    p1 = buffer_fraction_policy(0.50, 1.0)
    p2 = buffer_fraction_policy(0.60, 1.0)
    # CRN variance vs independent seeds across repeated batches
    crn_diffs, ind_diffs = [], []
    for s in range(30):
        a = simulate_barrier_paths(spec, world, p1, 1000, seed=s)
        b_crn = simulate_barrier_paths(spec, world, p2, 1000, seed=s)
        b_ind = simulate_barrier_paths(spec, world, p2, 1000, seed=10_000 + s)
        crn_diffs.append(b_crn.p_pass - a.p_pass)
        ind_diffs.append(b_ind.p_pass - a.p_pass)
    assert np.var(crn_diffs) < np.var(ind_diffs)

    # Wald payout identity: simulated payouts with zero balance remaining after payout
    rng = np.random.default_rng(7)
    n_paths, horizon = 20_000, 30
    bal = np.zeros(n_paths)
    payouts = np.zeros(n_paths)
    turnover = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    m = -0.05
    p_win = (1.0 + m) / 2.0
    for _ in range(horizon):
        g = np.where(alive, 400.0, 0.0)
        win = rng.random(n_paths) < p_win
        pnl = np.where(win, g, -g)
        bal += pnl
        turnover += g
        take = alive & (bal >= 1000.0)
        payouts += np.where(take, bal, 0.0)
        bal = np.where(take, 0.0, bal)
        alive &= bal > -2000.0
    chk = wald_payout_identity_check(m, turnover, bal, payouts)
    assert abs(chk["z_stat"]) < 3.5


def test_effective_n_markov_decreases_with_positive_autocorrelation() -> None:
    assert effective_n_markov(0.0, 100) == pytest.approx(100.0)
    assert effective_n_markov(0.5, 100) < 40.0
    assert theta_of(1.0, 2.0) == pytest.approx(0.5)
