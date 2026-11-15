"""Descriptive Monte Carlo variability on fixed history; rates in percentage points."""
import numpy as np
from src.research.prop_simulator import histogram


def distribution(values):
    if not values:
        return {"n": 0, "mean": None, "median": None, "sd": None, "percentiles": {}, "histogram": histogram([])}
    a = np.asarray(values, dtype=float)
    return {"n": len(values), "mean": float(a.mean()), "median": float(np.median(a)),
            "sd": float(a.std(ddof=0)), "min": float(a.min()), "max": float(a.max()),
            "percentiles": {f"p{q}": float(np.percentile(a, q)) for q in (5, 25, 50, 75, 95)},
            "histogram": histogram(values)}


def compare(observed, random_rates):
    if observed is None or not random_rates:
        return None
    a = np.asarray(random_rates)
    b = len(a)
    less, equal = int((a < observed).sum()), int((a == observed).sum())
    upper, lower = int((a >= observed).sum()), int((a <= observed).sum())
    return {"observed_pass_pct": observed, "minus_random_median_pp": observed - float(np.median(a)),
            "midrank_percentile": 100 * (less + equal / 2) / b, "ties": equal,
            "fraction_matching_or_exceeding": upper / b,
            "upper_tail_mc": (1 + upper) / (b + 1), "lower_tail_mc": (1 + lower) / (b + 1)}
