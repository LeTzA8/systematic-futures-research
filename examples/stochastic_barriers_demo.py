"""Demonstrate static vs trailing-barrier first-passage probabilities, exact DP, and Wald's identity.

Run from the repository root:

    python -m examples.stochastic_barriers_demo

All parameters are generic illustrative numbers (no strategy data or external files).
"""

from __future__ import annotations

import math

import numpy as np

from src.stochastic_barriers import (
    BarrierDP,
    BarrierSpec,
    FrictionWorld,
    p_pass_trailing_locked,
    p_pass_trailing_unlocked,
    p_up_static,
    simulate_barrier_paths,
    wald_payout_identity_check,
)


def main() -> None:
    loss_limit, target = 2000.0, 3000.0
    print("=== 1. Continuous Driftless First-Passage Pass Probabilities ===")
    p_static = p_up_static(target, loss_limit, theta=0.0)
    p_locked = p_pass_trailing_locked(loss_limit, target, theta=0.0)
    p_unlock = p_pass_trailing_unlocked(loss_limit, target, theta=0.0)
    print(f"Static floor (-{loss_limit:.0f}, +{target:.0f})           : {p_static:.4f}  (L / (L + U))")
    print(f"Locked trailing floor (locks at 0)  : {p_locked:.4f}  (exp(-1) * L / U = {math.exp(-1)*loss_limit/target:.4f})")
    print(f"Unlocked pure trailing floor        : {p_unlock:.4f}  (exp(-U / L))\n")

    print("=== 2. Finite-Horizon Dynamic Programming vs Fractional Heuristic ===")
    spec = BarrierSpec(
        loss_limit=2000,
        target=3000,
        step=200,
        horizon=21,
        opportunity_prob=0.92,
        min_steps=2,
        regimes=[(1.0, -0.05)],
    )
    dp = BarrierDP(spec)
    opt = dp.solve(keep_policy=True)
    g0, w0 = opt.action(0, 0, 0)

    def frac_dp_pol(t, d, S, F, m):
        buf = np.maximum(S - F, 0)
        g = ((0.5 * buf) // spec.step) * spec.step
        return g, np.full_like(g, 1000)

    frac_val = dp.evaluate(frac_dp_pol).p_pass()
    def frac_mc_pol(st):
        g = np.floor((0.5 * st.buffer) / spec.step) * spec.step
        w = np.full_like(g, 1000.0)
        r = np.where(g > 0.0, w / np.maximum(g, 1.0), 1.0)
        return g, r

    mc_frac = simulate_barrier_paths(
        spec,
        FrictionWorld(-0.05),
        frac_mc_pol,
        n_paths=40_000,
        seed=42,
    )
    print(f"Negative-expectancy regime m = -0.05 per unit stake, horizon = {spec.horizon} steps")
    print(f"Optimal DP P(pass)                  : {opt.p_pass():.4f}  (initial action: stake={g0}, target={w0})")
    print(f"50%-buffer fixed-target DP P(pass)  : {frac_val:.4f}")
    print(f"50%-buffer matched CRN MC (40k)     : {mc_frac.p_pass:.4f} +/- {mc_frac.se_pass:.4f}\n")

    print("=== 3. Stopped-Martingale (Wald) Payout Identity on Capped-Downside Accounts ===")
    rng = np.random.default_rng(7)
    n_paths, horizon, m = 40_000, 40, -0.05
    bal = np.zeros(n_paths)
    payouts = np.zeros(n_paths)
    turnover = np.zeros(n_paths)
    alive = np.ones(n_paths, dtype=bool)
    p_win = (1.0 + m) / 2.0
    for _ in range(horizon):
        g = np.where(alive, 400.0, 0.0)
        pnl = np.where(rng.random(n_paths) < p_win, g, -g)
        bal += pnl
        turnover += g
        take = alive & (bal >= 1000.0)
        payouts += np.where(take, bal, 0.0)
        bal = np.where(take, 0.0, bal)
        alive &= bal > -2000.0
    chk = wald_payout_identity_check(m, turnover, bal, payouts)
    print(f"E[gross payout] (simulated)         : ${chk['mean_payout']:,.2f}")
    print(f"m * E[turnover] - E[B_T] (theory)   : ${chk['predicted_payout']:,.2f}")
    print(f"Residual z-statistic                : {chk['z_stat']:+.2f}  (|z| < 2 confirms identity)")


if __name__ == "__main__":
    main()
