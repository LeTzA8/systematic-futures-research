"""Future-data mutation leakage testing with positive control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class MutationCheckResult:
    """Result of causal future-mutation and past-sensitivity verification."""

    passed: bool
    causal_negative_control_ok: bool
    positive_control_ok: bool
    max_future_leak_diff: float
    max_past_change_diff: float
    cutoff_idx: int


def future_mutation_check(
    values: np.ndarray,
    compute_fn: Callable[[np.ndarray], np.ndarray],
    cutoff_idx: int,
    seed: int = 0,
    atol: float = 0.0,
) -> MutationCheckResult:
    """Verify that ``compute_fn`` has zero look-ahead past ``cutoff_idx``.

    Runs two paired controls:
        1. **Negative control (future mutation):** scramble and shift all observations
           strictly after ``cutoff_idx``; outputs at indices ``<= cutoff_idx`` must not
           change beyond ``atol``.
        2. **Positive control (past perturbation):** perturb observations at indices
           ``<= cutoff_idx``; outputs at indices ``<= cutoff_idx`` must change, proving
           that the check has power and is not passing on an inert function.
    """
    arr = np.asarray(values, dtype=float)
    if arr.ndim not in (1, 2):
        raise ValueError("values must be 1D or 2D (time along axis 0).")
    n = arr.shape[0]
    if not (1 <= cutoff_idx < n - 1):
        raise ValueError(f"cutoff_idx must satisfy 1 <= cutoff_idx < {n - 1}.")

    base = np.asarray(compute_fn(arr.copy()), dtype=float)
    rng = np.random.default_rng(seed)

    # 1. Negative control: aggressively mutate strictly future rows.
    fut_mut = arr.copy()
    scale = max(float(np.nanstd(arr)), 1.0)
    fut_mut[cutoff_idx + 1 :] = fut_mut[cutoff_idx + 1 :] * -1.7 + 10.0 * scale + rng.normal(
        0.0, 5.0 * scale, size=fut_mut[cutoff_idx + 1 :].shape
    )
    out_fut = np.asarray(compute_fn(fut_mut), dtype=float)

    pre_base = base[: cutoff_idx + 1]
    pre_fut = out_fut[: cutoff_idx + 1]
    finite_diff = np.where(np.isnan(pre_base) & np.isnan(pre_fut), 0.0, np.abs(pre_base - pre_fut))
    max_leak = float(np.nanmax(finite_diff)) if finite_diff.size else 0.0
    neg_ok = bool(np.all(np.isfinite(finite_diff)) and max_leak <= atol)

    # 2. Positive control: perturb strictly past/present rows.
    past_mut = arr.copy()
    past_mut[: cutoff_idx + 1] = past_mut[: cutoff_idx + 1] + rng.normal(
        2.0 * scale, scale, size=past_mut[: cutoff_idx + 1].shape
    )
    out_past = np.asarray(compute_fn(past_mut), dtype=float)
    pre_past = out_past[: cutoff_idx + 1]
    past_diff = np.where(np.isnan(pre_base) & np.isnan(pre_past), 0.0, np.abs(pre_base - pre_past))
    max_past = float(np.nanmax(past_diff)) if past_diff.size else 0.0
    pos_ok = bool(max_past > atol)

    return MutationCheckResult(
        passed=neg_ok and pos_ok,
        causal_negative_control_ok=neg_ok,
        positive_control_ok=pos_ok,
        max_future_leak_diff=max_leak,
        max_past_change_diff=max_past,
        cutoff_idx=cutoff_idx,
    )
