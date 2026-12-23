"""Exact absorbing Markov-chain solver and finite-horizon dynamic programming for barrier control."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


def static_chain(
    step_values: Sequence[int],
    probs: Sequence[float],
    upper: int,
    lower: int,
) -> dict[str, float]:
    """Exact absorbing random walk on integer states ``(-lower, upper)``, starting at ``0``.

    Solves ``(I - Q) h = r`` on the transient states ``-lower + 1 .. upper - 1``.
    Returns ``{"p_up": ..., "p_down": ..., "e_tau": ...}``.
    """
    vals = np.asarray(step_values, dtype=int)
    pr = np.asarray(probs, dtype=float)
    states = np.arange(-lower + 1, upper)
    n = len(states)
    Q = np.zeros((n, n), dtype=float)
    r_up = np.zeros(n, dtype=float)
    for i, s in enumerate(states):
        for v, p in zip(vals, pr):
            nxt = s + v
            if nxt >= upper:
                r_up[i] += p
            elif nxt <= -lower:
                continue
            else:
                Q[i, nxt + lower - 1] += p
    eye = np.eye(n, dtype=float)
    p_up = np.linalg.solve(eye - Q, r_up)
    e_tau = np.linalg.solve(eye - Q, np.ones(n, dtype=float))
    i0 = int(np.where(states == 0)[0][0])
    return {"p_up": float(p_up[i0]), "p_down": float(1.0 - p_up[i0]), "e_tau": float(e_tau[i0])}


@dataclass
class BarrierSpec:
    """Generic discrete-lattice specification for a barrier-constrained control problem.

    State after each step: ``(balance S, floor F, steps taken d)``.
    When ``trailing=True`` the floor updates after each step as ``max(F, min(S - loss_limit, lock))``.
    """

    loss_limit: int = 2000
    target: int = 3000
    lock: int = 0
    trailing: bool = True
    step: int = 100
    horizon: int = 21
    opportunity_prob: float = 1.0
    min_steps: int = 1
    extra_upper: int = 1500
    stake_min: int | None = None
    stake_cap: int | None = None
    max_payoff_ratio: float | None = 5.0
    max_win_prob: float | None = None
    regimes: list[tuple[float, float]] = field(default_factory=lambda: [(1.0, 0.0)])
    stakes: Sequence[int] | None = None
    wins: Sequence[int] | None = None
    reward: float = 1.0


@dataclass
class DPResult:
    """Value function and (optional) optimal discrete action table returned by :class:`BarrierDP`."""

    dp: "BarrierDP"
    values: list[np.ndarray]
    policy: list[np.ndarray] | None

    def _index(self, balance: int, floor: int) -> tuple[int, int]:
        h = self.dp.spec.step
        fi = 0 if not self.dp.spec.trailing else int((floor - (-self.dp.spec.loss_limit)) // h)
        si = int((balance + self.dp.spec.loss_limit) // h)
        return fi, si

    def p_pass(
        self,
        t: int = 0,
        steps_taken: int = 0,
        balance: int = 0,
        floor: int | None = None,
    ) -> float:
        f_val = -self.dp.spec.loss_limit if floor is None else floor
        return float(self.values[t][steps_taken][self._index(balance, f_val)])

    def action(
        self,
        t: int,
        steps_taken: int,
        balance: int,
        floor: int | None = None,
    ) -> tuple[int, int]:
        if self.policy is None:
            raise ValueError("DPResult was computed without storing a policy table.")
        f_val = -self.dp.spec.loss_limit if floor is None else floor
        act = self.policy[t][steps_taken][self._index(balance, f_val)]
        return int(act[0]), int(act[1])


class BarrierDP:
    """Finite-horizon backward-induction solver for barrier-constrained stake/target control.

    At each step with an available opportunity, the controller chooses a stake ``g``
    (planned downside) and target gain ``W`` (payoff ratio ``r = W / g``), or abstains.
    Under regime expectancy ``m`` per unit stake, win probability is
    ``p = (1 + m) / (1 + r)``.
    """

    def __init__(self, spec: BarrierSpec) -> None:
        self.spec = spec
        h = spec.step
        self.s_vals = np.arange(-spec.loss_limit, spec.target + spec.extra_upper + 1, h)
        if spec.trailing:
            self.f_vals = np.arange(-spec.loss_limit, spec.lock + 1, h)
        else:
            self.f_vals = np.array([-spec.loss_limit])

        self.nS, self.nF = len(self.s_vals), len(self.f_vals)
        self.stakes = (
            list(spec.stakes)
            if spec.stakes is not None
            else list(range(h, spec.loss_limit + 1, h))
        )
        self.wins = (
            list(spec.wins)
            if spec.wins is not None
            else list(range(h, spec.target + 1, h))
        )
        self.stake_min = spec.stake_min if spec.stake_min is not None else self.stakes[0]

        shape = (self.nF, self.nS)
        self.S = np.broadcast_to(self.s_vals[None, :], shape).copy()
        self.F = np.broadcast_to(self.f_vals[:, None], shape).copy()
        self.buffer = self.S - self.F

    def _valid(self, steps_taken: int) -> np.ndarray:
        pending = steps_taken < self.spec.min_steps
        return (self.S > self.F) & ((self.S < self.spec.target) | pending)

    def _land(
        self,
        v_next: np.ndarray,
        d_new: int,
        s_new: np.ndarray,
        f_old: np.ndarray,
    ) -> np.ndarray:
        sp = self.spec
        h = sp.step
        if sp.trailing:
            f_new = np.maximum(f_old, np.minimum(s_new - sp.loss_limit, sp.lock))
            fi = np.clip((f_new + sp.loss_limit) // h, 0, self.nF - 1).astype(int)
        else:
            fi = np.zeros_like(s_new, dtype=int)
        passed = (s_new >= sp.target) & (d_new >= sp.min_steps)
        si = np.clip((s_new + sp.loss_limit) // h, 0, self.nS - 1).astype(int)
        val = v_next[d_new][fi, si]
        val = np.where(passed, sp.reward, val)
        return np.where(s_new <= f_old, 0.0, val)

    def _action_value(
        self,
        v_next: np.ndarray,
        steps_taken: int,
        expectancy: float,
        stake: int | np.ndarray,
        win_gain: int | np.ndarray,
    ) -> np.ndarray:
        d_new = min(steps_taken + 1, self.spec.min_steps)
        ratio = np.asarray(win_gain, dtype=float) / np.maximum(np.asarray(stake, dtype=float), 1e-9)
        p_win = np.clip((1.0 + expectancy) / (1.0 + ratio), 0.0, 1.0)
        win_val = self._land(v_next, d_new, self.S + win_gain, self.F)
        loss_val = self._land(v_next, d_new, self.S - stake, self.F)
        return p_win * win_val + (1.0 - p_win) * loss_val

    def solve(self, allow_abstain: bool = True, keep_policy: bool = True) -> DPResult:
        """Compute the optimal value function and action table by backward induction."""
        sp = self.spec
        n_d = sp.min_steps + 1
        shape = (n_d, self.nF, self.nS)
        v_next = np.zeros(shape, dtype=float)
        values: list[np.ndarray] = [np.empty(0)] * (sp.horizon + 1)
        policies: list[np.ndarray] | None = [np.empty(0)] * sp.horizon if keep_policy else None
        values[sp.horizon] = v_next.copy()

        stakes_desc = list(reversed(self.stakes))
        primary_idx = int(np.argmax([w for w, _ in sp.regimes]))

        for t in range(sp.horizon - 1, -1, -1):
            v_cur = np.zeros(shape, dtype=float)
            pol_cur = np.zeros(shape + (2,), dtype=np.int32) if keep_policy else None
            for d in range(n_d):
                valid = self._valid(d)
                cont = v_next[d]
                expected_best = np.zeros_like(cont)
                for r_idx, (weight, m) in enumerate(sp.regimes):
                    best_val = cont.copy() if allow_abstain else np.full_like(cont, -1.0)
                    best_pol = best_val - 2e-9
                    best_g = np.zeros(cont.shape, dtype=np.int32)
                    best_w = np.zeros(cont.shape, dtype=np.int32)
                    for g in stakes_desc:
                        if sp.stake_cap is not None and g > sp.stake_cap:
                            continue
                        ok = valid & (g <= self.buffer) & (g >= self.stake_min)
                        if not ok.any():
                            continue
                        for w_gain in self.wins:
                            ratio = w_gain / g
                            p_win = (1.0 + m) / (1.0 + ratio)
                            if p_win > 1.0 + 1e-12:
                                continue
                            if sp.max_payoff_ratio is not None and ratio > sp.max_payoff_ratio + 1e-12:
                                continue
                            if sp.max_win_prob is not None and p_win > sp.max_win_prob + 1e-12:
                                continue
                            q = self._action_value(v_next, d, m, g, w_gain)
                            best_val = np.where(ok & (q > best_val), q, best_val)
                            # Tie-break toward acting (largest stake, smallest target first).
                            better = ok & (q > best_pol + 1e-12)
                            if better.any():
                                best_pol = np.where(better, q, best_pol)
                                if keep_policy and r_idx == primary_idx:
                                    best_g = np.where(better, g, best_g)
                                    best_w = np.where(better, w_gain, best_w)
                    expected_best += weight * best_val
                    if pol_cur is not None and r_idx == primary_idx:
                        pol_cur[d, ..., 0] = best_g
                        pol_cur[d, ..., 1] = best_w
                v_t = sp.opportunity_prob * expected_best + (1.0 - sp.opportunity_prob) * cont
                v_cur[d] = np.where(valid, v_t, 0.0)
            v_next = v_cur
            values[t] = v_cur.copy()
            if policies is not None and pol_cur is not None:
                policies[t] = pol_cur
        return DPResult(self, values, policies)

    def evaluate(
        self,
        policy: Callable[[int, int, np.ndarray, np.ndarray, float], tuple[np.ndarray, np.ndarray]],
    ) -> DPResult:
        """Evaluate an arbitrary state-dependent policy ``(t, d, S, F, m) -> (stake, win_gain)``."""
        sp = self.spec
        n_d = sp.min_steps + 1
        shape = (n_d, self.nF, self.nS)
        v_next = np.zeros(shape, dtype=float)
        values: list[np.ndarray] = [np.empty(0)] * (sp.horizon + 1)
        values[sp.horizon] = v_next.copy()

        for t in range(sp.horizon - 1, -1, -1):
            v_cur = np.zeros(shape, dtype=float)
            for d in range(n_d):
                valid = self._valid(d)
                cont = v_next[d]
                expected_val = np.zeros_like(cont)
                for weight, m in sp.regimes:
                    g, w_gain = policy(t, d, self.S, self.F, m)
                    g = np.where(valid, g, 0)
                    w_gain = np.where(valid, w_gain, 0)
                    trade = (g > 0) & (g <= self.buffer) & (w_gain > 0)
                    q = self._action_value(v_next, d, m, np.where(trade, g, 1), np.where(trade, w_gain, 1))
                    expected_val += weight * np.where(trade, q, cont)
                v_t = sp.opportunity_prob * expected_val + (1.0 - sp.opportunity_prob) * cont
                v_cur[d] = np.where(valid, v_t, 0.0)
            v_next = v_cur
            values[t] = v_cur.copy()
        return DPResult(self, values, None)
