"""Vectorised common-random-numbers (CRN) Monte Carlo engine for barrier-constrained paths."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from .dp import BarrierSpec

EXPIRED, PASSED, FAILED, ABANDONED = 0, 1, 2, 3


class PathWorld:
    """Base interface for step-outcome distributions given payoff ratio ``r = win / stake``."""

    def draw(self, u: np.ndarray, stake: np.ndarray, payoff_ratio: np.ndarray) -> np.ndarray:
        raise NotImplementedError


@dataclass(frozen=True)
class FrictionWorld(PathWorld):
    """Binary step law with constant expectancy ``m`` per unit stake for every payoff ratio ``r``."""

    expectancy_m: float = 0.0

    def p_win(self, payoff_ratio: np.ndarray) -> np.ndarray:
        return np.clip((1.0 + self.expectancy_m) / (1.0 + payoff_ratio), 0.0, 1.0)

    def draw(self, u: np.ndarray, stake: np.ndarray, payoff_ratio: np.ndarray) -> np.ndarray:
        win = u < self.p_win(payoff_ratio)
        return np.where(win, stake * payoff_ratio, -stake)


@dataclass(frozen=True)
class BrownianWorld(PathWorld):
    """First-touch binary law for drifted Brownian motion with per-stop friction ``friction_c``."""

    theta: float = 0.0
    friction_c: float = 0.0

    def p_win(self, payoff_ratio: np.ndarray) -> np.ndarray:
        rho = payoff_ratio * (1.0 + self.friction_c) + self.friction_c
        if self.theta == 0.0:
            return 1.0 / (1.0 + rho)
        th = self.theta
        if th > 0.0:
            return np.expm1(-th) / np.expm1(-th * (1.0 + rho))
        return np.exp(th * rho) * np.expm1(th) / np.expm1(th * (1.0 + rho))

    def draw(self, u: np.ndarray, stake: np.ndarray, payoff_ratio: np.ndarray) -> np.ndarray:
        win = u < self.p_win(payoff_ratio)
        return np.where(win, stake * payoff_ratio, -stake)


@dataclass
class DiscreteWorld(PathWorld):
    """Outcome equals ``stake * Y`` where ``Y`` is drawn from a discrete probability mass function."""

    values: Sequence[float]
    probs: Sequence[float]

    def __post_init__(self) -> None:
        self._values = np.asarray(self.values, dtype=float)
        self._probs = np.asarray(self.probs, dtype=float)
        self._cdf = np.cumsum(self._probs)
        self._cdf[-1] = 1.0

    def draw(self, u: np.ndarray, stake: np.ndarray, payoff_ratio: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self._cdf, u, side="right")
        idx = np.minimum(idx, len(self._values) - 1)
        return stake * self._values[idx]


@dataclass(frozen=True)
class BarrierState:
    """Vectorised state passed to a policy at step ``t``."""

    t: int
    balance: np.ndarray
    floor: np.ndarray
    steps_taken: np.ndarray
    spec: BarrierSpec

    @property
    def buffer(self) -> np.ndarray:
        return self.balance - self.floor


@dataclass(frozen=True)
class BarrierOutcome:
    """Summary arrays across ``n_paths`` simulated trajectories."""

    status: np.ndarray
    end_step: np.ndarray
    n_trades: np.ndarray
    final_balance: np.ndarray
    turnover: np.ndarray
    final_floor: np.ndarray

    @property
    def n_paths(self) -> int:
        return len(self.status)

    @property
    def p_pass(self) -> float:
        return float((self.status == PASSED).mean())

    @property
    def p_fail(self) -> float:
        return float((self.status == FAILED).mean())

    @property
    def p_expire(self) -> float:
        return float((self.status == EXPIRED).mean())

    @property
    def se_pass(self) -> float:
        p = self.p_pass
        return math.sqrt(p * (1.0 - p) / self.n_paths)


def buffer_fraction_policy(
    fraction: float,
    payoff_ratio: float,
    stake_min: float = 1.0,
    stake_cap: float | None = None,
) -> Callable[[BarrierState], tuple[np.ndarray, np.ndarray]]:
    """Risk ``fraction * current_buffer`` per step at a fixed payoff ratio."""

    def _pol(state: BarrierState) -> tuple[np.ndarray, np.ndarray]:
        g = fraction * state.buffer
        if stake_cap is not None:
            g = np.minimum(g, stake_cap)
        g = np.where(g >= stake_min, g, 0.0)
        r = np.full_like(g, payoff_ratio, dtype=float)
        return g, r

    return _pol


def fixed_stake_policy(
    stake: float,
    payoff_ratio: float,
) -> Callable[[BarrierState], tuple[np.ndarray, np.ndarray]]:
    """Risk a constant ``stake`` (clipped to remaining buffer) at a fixed payoff ratio."""

    def _pol(state: BarrierState) -> tuple[np.ndarray, np.ndarray]:
        g = np.minimum(stake, state.buffer)
        r = np.full_like(g, payoff_ratio, dtype=float)
        return g, r

    return _pol


def simulate_barrier_paths(
    spec: BarrierSpec,
    world: PathWorld,
    policy: Callable[[BarrierState], tuple[np.ndarray, np.ndarray]],
    n_paths: int,
    seed: int = 0,
) -> BarrierOutcome:
    """Simulate ``n_paths`` barrier-constrained trajectories with common random numbers.

    Two uniform vectors are drawn per step regardless of active-path count so comparing
    two policies under the same ``seed`` couples their market luck path by path.
    """
    rng = np.random.default_rng(seed)
    balance = np.zeros(n_paths, dtype=float)
    floor = np.full(n_paths, -float(spec.loss_limit), dtype=float)
    steps_taken = np.zeros(n_paths, dtype=np.int32)
    status = np.zeros(n_paths, dtype=np.int8)
    end_step = np.full(n_paths, spec.horizon, dtype=np.int32)
    turnover = np.zeros(n_paths, dtype=float)
    alive = np.ones(n_paths, dtype=bool)

    for t in range(spec.horizon):
        u_opp = rng.random(n_paths)
        u_step = rng.random(n_paths)
        opp = alive & (u_opp < spec.opportunity_prob)
        if not opp.any():
            continue
        state = BarrierState(t, balance, floor, steps_taken, spec)
        stake, ratio = policy(state)
        trade = opp & (stake > 0.0) & (stake <= (balance - floor) * (1.0 + 1e-12))
        stake = np.where(trade, stake, 0.0)
        pnl = np.where(trade, world.draw(u_step, stake, ratio), 0.0)

        balance = balance + pnl
        steps_taken = steps_taken + trade
        turnover = turnover + stake

        failed = trade & (balance <= floor + 1e-9)
        if spec.trailing:
            floor = np.where(
                trade & ~failed,
                np.maximum(floor, np.minimum(balance - spec.loss_limit, spec.lock)),
                floor,
            )

        passed = trade & ~failed & (balance >= spec.target - 1e-9) & (steps_taken >= spec.min_steps)
        status = np.where(failed, FAILED, np.where(passed, PASSED, status)).astype(np.int8)
        resolved = failed | passed
        end_step = np.where(resolved, t, end_step)
        alive &= ~resolved
        if not alive.any():
            break

    return BarrierOutcome(status, end_step, steps_taken, balance, turnover, floor)


def wald_payout_identity_check(
    expectancy_m: float,
    turnover: np.ndarray,
    terminal_balance: np.ndarray,
    payouts: np.ndarray,
) -> dict[str, float]:
    """Check the stopped-martingale identity ``E[payouts] = m * E[turnover] - E[B_T]``.

    Returns sample means, residual ``payouts - (m * turnover - B_T)``, standard error,
    and z-statistic.
    """
    t_arr = np.asarray(turnover, dtype=float)
    b_arr = np.asarray(terminal_balance, dtype=float)
    w_arr = np.asarray(payouts, dtype=float)
    diff = w_arr - (expectancy_m * t_arr - b_arr)
    mean_diff = float(diff.mean())
    se_diff = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else 0.0
    z_stat = mean_diff / se_diff if se_diff > 0.0 else 0.0
    return {
        "mean_payout": float(w_arr.mean()),
        "predicted_payout": float(expectancy_m * t_arr.mean() - b_arr.mean()),
        "mean_residual": mean_diff,
        "se_residual": se_diff,
        "z_stat": z_stat,
    }
