"""Descriptive statistics and a deterministic histogram for one numeric sample.

Pure functions, no I/O.  Everything here *describes the observed sample*; nothing infers or tests
anything, and nothing here labels a distribution "normal".  The fitted-normal helper only evaluates a
normal density with the sample's own mean and standard deviation so a chart can show how far the
observed shape is from that reference.

Definitions (population moments of the observed values, i.e. ``ddof = 0``)::

    mean      = (1/n) * sum(x)
    median    = middle value (average of the two middle values when n is even)
    std       = sqrt(m2),                    m_k = (1/n) * sum((x - mean)^k)
    skewness  = m3 / m2^(3/2)                (Fisher-Pearson g1; 0 for a symmetric sample)
    ex. kurt. = m4 / m2^2 - 3                (g2; 0 for a normal sample, excess over the normal's 3)

``ddof = 0`` is used throughout so the standard deviation is exactly the one the fitted normal
reference needs (the maximum-likelihood normal for the observed values) and so skewness and kurtosis
are consistent with it.  Skewness and kurtosis are ``None`` when they are undefined or meaningless:
fewer than three values, or no spread.

Histogram binning is deterministic and automatic, never a hand-picked bin count:

1. Freedman-Diaconis width ``2 * IQR * n^(-1/3)`` when the IQR is positive;
2. otherwise Scott's width ``3.49 * std * n^(-1/3)`` (an IQR of zero means at least half the sample
   sits on a single value, so the quartile rule collapses);
3. otherwise (no spread at all) a single bin centred on the value.

The bin count is ``ceil(range / width)`` with equal-width bins from the minimum to the maximum, and is
clamped to ``MAX_BINS`` so a heavily concentrated sample can not request an unrenderable number of
bars.  The clamp is reported (``capped``) and the width actually used is ``range / bin_count``.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

# A rendering bound, not a statistical choice: at the widest chart a bar thinner than a few pixels is
# unreadable.  It only ever applies to samples with extreme concentration, and is reported when it does.
MAX_BINS = 100

METHOD_FREEDMAN_DIACONIS = "freedman_diaconis"
METHOD_SCOTT = "scott"
METHOD_SINGLE_VALUE = "single_value"

_DEGENERATE_SPREAD = 1e-9  # relative to max(1, |mean|): float noise on a constant sample is not spread


def describe(values: Sequence[float]) -> dict[str, Any]:
    """N, mean, median, standard deviation, skewness and excess kurtosis of ``values`` (see module doc)."""
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "std": None, "skewness": None,
                "excess_kurtosis": None, "min": None, "max": None}
    mean = float(arr.mean())
    dev = arr - mean
    m2 = float(np.mean(dev ** 2))
    std = math.sqrt(m2)
    skew: float | None = None
    kurt: float | None = None
    if n >= 3 and std > _DEGENERATE_SPREAD * max(1.0, abs(mean)):
        skew = float(np.mean(dev ** 3) / m2 ** 1.5)
        kurt = float(np.mean(dev ** 4) / m2 ** 2 - 3.0)
    return {
        "n": n,
        "mean": round(mean, 2),
        "median": round(float(np.median(arr)), 2),
        "std": round(std, 2),
        "skewness": None if skew is None else round(skew, 4),
        "excess_kurtosis": None if kurt is None else round(kurt, 4),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
    }


def bin_edges(values: Sequence[float]) -> tuple[np.ndarray, dict[str, Any]]:
    """Equal-width edges over ``[min, max]`` plus the metadata that explains how they were chosen."""
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    if n == 0:
        return np.array([]), {"method": None, "bin_count": 0, "bin_width": None, "capped": False}
    lo, hi = float(arr.min()), float(arr.max())
    span = hi - lo
    std = float(arr.std())
    if span <= _DEGENERATE_SPREAD * max(1.0, abs(lo)):
        return np.array([lo - 0.5, lo + 0.5]), {
            "method": METHOD_SINGLE_VALUE, "bin_count": 1, "bin_width": 1.0, "capped": False,
        }
    q1, q3 = np.percentile(arr, [25, 75])
    iqr = float(q3 - q1)
    scale = n ** (-1.0 / 3.0)
    if iqr > 0:
        method, width = METHOD_FREEDMAN_DIACONIS, 2.0 * iqr * scale
    else:
        method, width = METHOD_SCOTT, 3.49 * std * scale
    requested = max(1, math.ceil(span / width)) if width > 0 else 1
    count = min(requested, MAX_BINS)
    edges = np.linspace(lo, hi, count + 1)
    edges[-1] = hi  # no float drift on the closing edge: the maximum must land in the last bin
    return edges, {
        "method": method, "bin_count": int(count), "bin_width": float((hi - lo) / count),
        "capped": requested > MAX_BINS, "requested_bin_count": int(requested),
    }


def normal_cdf(x: float, mean: float, std: float) -> float:
    return 0.5 * (1.0 + math.erf((x - mean) / (std * math.sqrt(2.0))))


def histogram(values: Sequence[float], groups: Mapping[str, Sequence[float]] | None = None) -> dict[str, Any]:
    """Equal-width histogram of ``values`` with optional per-group counts and a fitted-normal reference.

    ``groups`` maps a label to the subset of ``values`` that belongs to it (for example one outcome);
    every group is binned on the *same* edges, so when the groups partition ``values`` the per-bin group
    counts add up to the bin count exactly and the total is preserved.  ``fitted_normal`` is the normal
    density with the sample's own mean and standard deviation, expressed as the expected count per bin.
    It is a reference curve only.
    """
    arr = np.asarray(values, dtype=float)
    edges, meta = bin_edges(arr)
    n = int(arr.size)
    if n == 0:
        return {**meta, "n": 0, "bins": [], "fitted_normal": None}
    counts, _ = np.histogram(arr, bins=edges)
    grouped = {
        label: np.histogram(np.asarray(members, dtype=float), bins=edges)[0] if len(members) else np.zeros(len(counts), dtype=int)
        for label, members in (groups or {}).items()
    }
    stats = describe(arr)
    mean, std = float(arr.mean()), float(arr.std())
    expected: list[float | None]
    if std > _DEGENERATE_SPREAD * max(1.0, abs(mean)):
        expected = [
            round(n * (normal_cdf(float(edges[i + 1]), mean, std) - normal_cdf(float(edges[i]), mean, std)), 3)
            for i in range(len(counts))
        ]
        fitted: dict[str, Any] | None = {
            "label": "Fitted normal reference",
            "mean": stats["mean"], "std": stats["std"], "n": n,
            "expected_counts": expected,
            "note": "A normal density with the observed mean and standard deviation, shown for comparison only. "
                    "It does not imply the data are normally distributed.",
        }
    else:
        fitted = None
    bins = []
    for i in range(len(counts)):
        row: dict[str, Any] = {"lo": round(float(edges[i]), 2), "hi": round(float(edges[i + 1]), 2), "count": int(counts[i])}
        if grouped:
            row["groups"] = {label: int(arr_counts[i]) for label, arr_counts in grouped.items()}
        bins.append(row)
    return {**meta, "n": n, "bins": bins, "fitted_normal": fitted}
