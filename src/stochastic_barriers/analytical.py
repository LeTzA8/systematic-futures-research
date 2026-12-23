"""Closed-form and exact-series first-passage results for static and trailing barriers.

Conventions:
    Process starts at 0. ``a > 0`` is the distance to the upper (target) barrier and
    ``b > 0`` (or ``L > 0``) is the distance to the lower (loss) barrier.
    ``theta = 2 * mu / sigma**2`` parameterises Brownian motion X_t = mu * t + sigma * W_t.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def theta_of(mu: float, sigma: float) -> float:
    """Return the scale-invariant drift/variance parameter ``2 * mu / sigma**2``."""
    return 2.0 * mu / (sigma * sigma)


def p_up_static(a: float, b: float, theta: float = 0.0) -> float:
    """Probability that Brownian motion hits ``+a`` before ``-b`` (unlimited horizon).

    For ``theta == 0`` this reduces to ``b / (a + b)``, independent of volatility.
    """
    if abs(theta) * (a + b) < 1e-9:
        return b / (a + b)
    if theta > 0.0:
        return math.expm1(-theta * b) / math.expm1(-theta * (a + b))
    t = -theta
    return math.exp(-t * a) * math.expm1(-t * b) / math.expm1(-t * (a + b))


def expected_exit_time_static(a: float, b: float, mu: float, sigma: float) -> float:
    """Expected exit time from ``(-b, a)`` via Wald's identity."""
    if abs(mu) < 1e-14:
        return a * b / (sigma * sigma)
    p = p_up_static(a, b, theta_of(mu, sigma))
    return (a * p - b * (1.0 - p)) / mu


def p_exit_by_horizon_static(
    a: float,
    b: float,
    mu: float,
    sigma: float,
    horizon: float,
    nterms: int | None = None,
) -> tuple[float, float]:
    """Return ``(P(hit +a by T before -b), P(hit -b by T before +a))``.

    Evaluated using the eigenfunction expansion of the heat equation on ``(0, a + b)``
    with a Girsanov drift tilt, subtracting the geometrically decaying tail after ``T``
    from the closed-form infinite-horizon limit.
    """
    width = a + b
    s2 = sigma * sigma
    tau = s2 * horizon / (width * width)
    n_need = int(math.ceil(math.sqrt(2.0 * 60.0 / (math.pi ** 2 * max(tau, 1e-12))))) + 5
    nt = nterms if nterms is not None else min(40_000, max(50, n_need))

    def _one_side(x0: float, drift: float, p_inf: float) -> float:
        n = np.arange(1, nt + 1, dtype=float)
        lam = n * n * math.pi ** 2 * s2 / (2.0 * width * width)
        k = lam + drift * drift / (2.0 * s2)
        coef = (
            (math.pi * s2 / (width * width))
            * ((-1.0) ** (n + 1))
            * n
            * np.sin(n * math.pi * x0 / width)
        )
        tail = coef * np.exp(-k * horizon) / k
        return max(0.0, p_inf - float(math.exp(drift * (width - x0) / s2) * tail.sum()))

    theta = theta_of(mu, sigma)
    p_up_inf = p_up_static(a, b, theta)
    return _one_side(b, mu, p_up_inf), _one_side(a, -mu, 1.0 - p_up_inf)


def peak_survival_hazard(loss_limit: float, theta: float = 0.0) -> float:
    """Instantaneous failure hazard per unit running-maximum increase (Taylor 1975).

    While a barrier trails the running maximum at fixed distance ``loss_limit``, the
    probability of failing before the maximum rises by ``dm`` is ``h * dm + o(dm)``,
    where ``h = theta / (exp(theta * L) - 1)`` and ``h -> 1 / L`` as ``theta -> 0``.
    """
    if abs(theta) * loss_limit < 1e-9:
        return 1.0 / loss_limit
    return theta / math.expm1(theta * loss_limit)


def p_pass_trailing_locked(loss_limit: float, target: float, theta: float = 0.0) -> float:
    """Unlimited-horizon probability of hitting ``+target`` before breaching a locked trailing floor.

    The floor trails the running maximum at distance ``loss_limit`` until the maximum
    reaches ``+loss_limit``, at which point the floor locks at ``0``.
    For zero drift and ``target > loss_limit``, this equals
    ``exp(-1) * loss_limit / target``.
    """
    h = peak_survival_hazard(loss_limit, theta)
    if target <= loss_limit:
        return math.exp(-h * target)
    return math.exp(-h * loss_limit) * p_up_static(target - loss_limit, loss_limit, theta)


def p_pass_trailing_unlocked(loss_limit: float, target: float, theta: float = 0.0) -> float:
    """Unlimited-horizon probability of hitting ``+target`` before breaching a pure trailing floor."""
    return math.exp(-peak_survival_hazard(loss_limit, theta) * target)


def p_pass_trailing_upper_bound(loss_limit: float, target: float, theta: float = 0.0) -> float:
    """Static-floor upper bound on the locked trailing pass probability."""
    return p_up_static(target, loss_limit, theta)


def lundberg_root(values: Sequence[float], probs: Sequence[float]) -> float | None:
    """Solve ``E[exp(lambda * X)] = 1`` for non-zero ``lambda`` on a bounded discrete step law."""
    v = np.asarray(values, dtype=float)
    p = np.asarray(probs, dtype=float)
    mean = float((v * p).sum())
    if abs(mean) < 1e-15 or not (v.max() > 0.0 > v.min()):
        return None

    def g(lam: float) -> float:
        return float((p * np.exp(lam * v)).sum() - 1.0)

    sgn = 1.0 if mean < 0.0 else -1.0
    lo, hi = 1e-12, 1.0 / max(float(np.abs(v).max()), 1e-12)
    while g(sgn * hi) < 0.0:
        hi *= 2.0
        if hi > 1e6:
            return None
    lo = hi / 2.0 if g(sgn * (hi / 2.0)) < 0.0 else 1e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(sgn * mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return sgn * 0.5 * (lo + hi)


def wald_bounds_static(
    values: Sequence[float],
    probs: Sequence[float],
    a: float,
    b: float,
) -> tuple[float, float]:
    """Rigorous ``[lo, hi]`` bounds on ``P(hit >= +a before <= -b)`` accounting for overshoot.

    Applies to i.i.d. bounded steps on static barriers (unlimited horizon) via optional
    stopping on the exponential (Lundberg) martingale when ``E[X] != 0``, or the linear
    martingale when ``E[X] == 0``.
    """
    v = np.asarray(values, dtype=float)
    max_up = float(max(v.max(), 0.0))
    max_dn = float(max(-v.min(), 0.0))
    lam = lundberg_root(values, probs)
    if lam is None:
        return b / (a + b + max_up), (b + max_dn) / (a + b + max_dn)
    candidates = [
        (1.0 - e_dn) / (e_up - e_dn)
        for e_up in (math.exp(lam * a), math.exp(lam * (a + max_up)))
        for e_dn in (math.exp(-lam * b), math.exp(-lam * (b + max_dn)))
    ]
    return min(candidates), max(candidates)


def var_winrate_markov(p: float, phi: float, n: int) -> float:
    """Variance of the empirical win rate over ``n`` steps of a stationary 2-state Markov chain.

    ``phi = P(W | W) - P(W | L)`` is the lag-1 autocorrelation of the binary outcome flag.
    """
    q = 1.0 - p
    factor = (1.0 + phi) / (1.0 - phi) - 2.0 * phi * (1.0 - phi ** n) / (n * (1.0 - phi) ** 2)
    return p * q / n * factor


def effective_n_markov(phi: float, n: int) -> float:
    """Effective independent sample size for a stationary 2-state Markov chain of length ``n``."""
    factor = (1.0 + phi) / (1.0 - phi) - 2.0 * phi * (1.0 - phi ** n) / (n * (1.0 - phi) ** 2)
    return n / factor
