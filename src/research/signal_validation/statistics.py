"""Unrounded descriptive summaries; robust location and full-range distributions."""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np

from src.research.distribution_stats import bin_edges
from src.research.mode_stats import categorical_mode

PERCENTILES = (5, 10, 25, 50, 75, 90, 95)


def describe(values: Sequence[float], *, ticks: bool = False) -> dict[str, Any]:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not np.all(np.isfinite(x)):
        raise ValueError("Statistics require one finite numeric sample")
    n = len(x)
    empty = {key: None for key in ("mean", "median", "trimmed_mean", "std", "iqr", "mad", "min", "max",
                                  "positive_pct", "zero_pct", "negative_pct", "positive_nonzero_pct",
                                  "median_positive", "mean_positive", "median_abs_negative", "mean_abs_negative",
                                  "skewness", "excess_kurtosis")}
    result = {**empty, "n": n, "percentiles": {str(p): None for p in PERCENTILES},
              "mode": None, "trimmed_each_tail": int(n * .1), "shape_warning": "Insufficient sample"}
    if not n:
        return result
    sorted_x = np.sort(x)
    trim = int(n * .1)
    q = np.percentile(x, PERCENTILES, method="linear")
    pos, neg = x[x > 0], -x[x < 0]
    median = float(np.median(x))
    result.update(mean=float(x.mean()), median=median,
                  trimmed_mean=float(sorted_x[trim:n-trim].mean()),
                  std=float(x.std(ddof=1)) if n > 1 else None,
                  iqr=float(q[4]-q[2]), mad=float(np.median(np.abs(x-median))),
                  min=float(x.min()), max=float(x.max()),
                  percentiles={str(p): float(v) for p, v in zip(PERCENTILES, q)},
                  positive_pct=float(100*len(pos)/n), negative_pct=float(100*len(neg)/n),
                  zero_pct=float(100*np.count_nonzero(x == 0)/n),
                  positive_nonzero_pct=float(100*len(pos)/(len(pos)+len(neg))) if len(pos)+len(neg) else None)
    for label, sample in (("positive", pos), ("abs_negative", neg)):
        if len(sample):
            result[f"mean_{label}"] = float(sample.mean())
            result[f"median_{label}"] = float(np.median(sample))
    dev = x-x.mean()
    m2 = float(np.mean(dev**2))
    if n >= 20 and m2 > 0:
        result.update(skewness=float(np.mean(dev**3)/m2**1.5),
                      excess_kurtosis=float(np.mean(dev**4)/m2**2-3),
                      shape_warning="Shape estimates unstable below 100 observations" if n < 100 else None)
    if ticks and np.allclose(x, np.rint(x), atol=1e-7, rtol=0):
        mode = categorical_mode(np.rint(x).astype(int).tolist())
        mode["values"].sort()
        mode.update(units="ticks", weak_frequency=mode["pct"] < 5 or mode["count"] < 2)
        result["mode"] = mode
    return result


def distribution(values: Sequence[float]) -> dict[str, Any]:
    """Existing deterministic bins, with unrounded edges and no clipped tails."""
    x = np.asarray(values, dtype=float)
    edges, meta = bin_edges(x)
    if not len(x):
        return {**meta, "n": 0, "bins": [], "ecdf": [], "most_populated_intervals": []}
    counts = np.histogram(x, edges)[0]
    bins = [{"lo": float(a), "hi": float(b), "count": int(c)} for a,b,c in zip(edges[:-1], edges[1:], counts)]
    unique, frequencies = np.unique(x, return_counts=True)
    return {**meta, "n": len(x), "bins": bins,
            "ecdf": [[float(v), float(p)] for v,p in zip(unique, np.cumsum(frequencies)/len(x))],
            "most_populated_intervals": [b for b in bins if b["count"] == int(counts.max())],
            "tail_policy": "full range; no clipping", "interval_note": "Highest bin is not exact statistical mode"}
