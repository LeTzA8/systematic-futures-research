"""Cluster-resampled uncertainty and conditional directional nulls, with explicit assumptions."""
from __future__ import annotations

from collections import defaultdict
from typing import Callable, Sequence, Any
import numpy as np

from .statistics import distribution


class StudyCancelled(RuntimeError):
    pass


def check_cancel(cancel: Callable[[], bool] | None) -> None:
    if cancel and cancel():
        raise StudyCancelled("Study cancelled; no database writes")


def cluster_indices(labels: Sequence[str]) -> list[np.ndarray]:
    groups = defaultdict(list)
    for i, label in enumerate(labels):
        groups[label].append(i)
    return [np.asarray(groups[label], dtype=int) for label in sorted(groups)]


def sample_cluster_indices(groups: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
    return np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])


def outcomes(x: np.ndarray) -> dict[str, float | None]:
    nonzero = x[x != 0]
    return {"median": float(np.median(x)), "mean": float(x.mean()),
            "positive_proportion": float(np.mean(x > 0)),
            "nonzero_positive_proportion": float(np.mean(nonzero > 0)) if len(nonzero) else None}


def bootstrap(values: Sequence[float], labels: Sequence[str], *, replications: int, seed: int,
              cancel: Callable[[], bool] | None = None) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    if len(x) != len(labels) or not np.all(np.isfinite(x)):
        raise ValueError("Bootstrap values and cluster labels must be matched and finite")
    groups = cluster_indices(labels)
    result = {"cluster_count": len(groups), "replications": replications, "seed": seed,
              "method": "whole_cluster_percentile_95", "weighting": "events",
              "intervals": None, "warning": None}
    if len(groups) < 10:
        result["warning"] = "Too few independent clusters: intervals suppressed below 10"
        return result
    rng = np.random.default_rng(seed)
    draws = {key: [] for key in outcomes(x)}
    for _ in range(replications):
        check_cancel(cancel)
        for key, value in outcomes(x[sample_cluster_indices(groups, rng)]).items():
            if value is not None:
                draws[key].append(value)
    result["intervals"] = {key: [float(v) for v in np.percentile(sample, [2.5,97.5], method="linear")]
                           if len(sample) == replications else None for key,sample in draws.items()}
    result["warning"] = ("Few clusters: uncertainty unstable. " if len(groups) < 30 else "") + (
        "Assumes independent exchangeable clusters; percentile intervals may under-cover skewed or heavy-tailed outcomes")
    return result


def monte_carlo_p(observed: float, null: Sequence[float]) -> float:
    arr = np.asarray(null, dtype=float)
    tolerance = 100*np.finfo(float).eps*max(1, abs(observed))
    return float((1 + np.count_nonzero(arr >= observed-tolerance))/(len(arr)+1))


def directional_null(raw_values: Sequence[float], actual_values: Sequence[float], labels: Sequence[str], *,
                     replications: int, seed: int, cluster_flip: bool = False,
                     cancel: Callable[[], bool] | None = None) -> dict[str, Any]:
    raw, actual = np.asarray(raw_values, dtype=float), np.asarray(actual_values, dtype=float)
    if len(raw) != len(actual) or len(raw) != len(labels) or not np.all(np.isfinite(raw)) or not np.all(np.isfinite(actual)):
        raise ValueError("Directional null requires matched finite paths, outcomes and clusters")
    groups = cluster_indices(labels)
    result = {"replications": replications, "seed": seed, "cluster_count": len(groups),
              "tail": "greater; ties included; (exceedances+1)/(replications+1)",
              "resolution": 1/(replications+1), "statistics": {},
              "assumption": "Joint sign exchangeability of whole day vectors" if cluster_flip else
                            "Independent fair direction signs conditional on fixed setup paths",
              "warning": "Conditional null, not independent market histories or a benchmark with different entry times"}
    if not len(raw) or (cluster_flip and len(groups) < 10):
        result["warning"] += "; insufficient sample/clusters"
        return result
    rng = np.random.default_rng(seed)
    observed = outcomes(actual)
    keys = ("median", "mean", "nonzero_positive_proportion")
    samples = {key: [] for key in keys}
    for _ in range(replications):
        check_cancel(cancel)
        if cluster_flip:
            signs = np.ones(len(raw))
            for group, sign in zip(groups, rng.choice([-1,1], len(groups))):
                signs[group] = sign
            x = actual*signs
        else:
            x = raw*rng.choice([-1,1], len(raw))
        for key,value in outcomes(x).items():
            if key in samples and value is not None:
                samples[key].append(value)
    for key, sample in samples.items():
        if sample:
            result["statistics"][key] = {"observed": observed[key], "p_greater": monte_carlo_p(observed[key], sample),
                                         "null_distribution": distribution(sample)}
    return result
