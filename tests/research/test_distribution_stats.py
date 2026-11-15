"""Descriptive statistics + deterministic histogram for the ending-balance distribution.

Every expected number below is derived by hand from the definitions in ``src/research/distribution_stats.py``
(population moments, ddof = 0).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.research import distribution_stats as ds


# ---------------------------------------------------------------------------
# describe(): N, mean, median, std, skewness, excess kurtosis
# ---------------------------------------------------------------------------


def test_symmetric_sample_one_to_five():
    # mean 3; m2 = (4+1+0+1+4)/5 = 2; m3 = 0; m4 = (16+1+0+1+16)/5 = 6.8 -> 6.8/4 - 3 = -1.3
    d = ds.describe([1, 2, 3, 4, 5])
    assert (d["n"], d["mean"], d["median"], d["min"], d["max"]) == (5, 3.0, 3.0, 1.0, 5.0)
    assert d["std"] == pytest.approx(math.sqrt(2), abs=0.005)
    assert d["skewness"] == 0.0
    assert d["excess_kurtosis"] == pytest.approx(-1.3, abs=1e-4)


def test_right_skewed_sample():
    # [1,1,1,1,6]: mean 2, deviations [-1,-1,-1,-1,4]; m2 = 20/5 = 4 (std 2); m3 = 60/5 = 12 -> 12/8 = 1.5;
    # m4 = 260/5 = 52 -> 52/16 - 3 = 0.25
    d = ds.describe([1, 1, 1, 1, 6])
    assert (d["mean"], d["median"], d["std"]) == (2.0, 1.0, 2.0)
    assert d["skewness"] == pytest.approx(1.5, abs=1e-4)
    assert d["excess_kurtosis"] == pytest.approx(0.25, abs=1e-4)


def test_left_skew_is_the_mirror_image():
    d = ds.describe([-6, -1, -1, -1, -1])
    assert d["skewness"] == pytest.approx(-1.5, abs=1e-4) and d["excess_kurtosis"] == pytest.approx(0.25, abs=1e-4)


def test_classic_eight_value_sample_has_population_std_two():
    # [2,4,4,4,5,5,7,9]: mean 5, m2 = 32/8 = 4 -> std 2 (the textbook ddof = 0 example); m3 = 42/8 = 5.25 -> 5.25/8;
    # m4 = 356/8 = 44.5 -> 44.5/16 - 3
    d = ds.describe([2, 4, 4, 4, 5, 5, 7, 9])
    assert (d["mean"], d["median"], d["std"]) == (5.0, 4.5, 2.0)          # even n: mean of the two middle values
    assert d["skewness"] == pytest.approx(5.25 / 8, abs=1e-4)
    assert d["excess_kurtosis"] == pytest.approx(44.5 / 16 - 3, abs=1e-4)


def test_two_point_sample_matches_the_closed_form_for_a_fair_coin():
    # Bernoulli(1/2) population: skewness 0, excess kurtosis -2 (the minimum possible)
    d = ds.describe([0, 0, 1, 1])
    assert d["skewness"] == 0.0 and d["excess_kurtosis"] == pytest.approx(-2.0, abs=1e-4)


def test_statistics_are_invariant_to_order_and_location_and_scale_where_they_should_be():
    base = [3.0, -2.0, 7.5, 1.0, 1.0, 12.0, -4.0]
    a = ds.describe(base)
    b = ds.describe(list(reversed(base)))
    assert a == b
    shifted = ds.describe([v + 50_000 for v in base])                      # a balance is just P&L + the starting balance
    assert shifted["std"] == a["std"] and shifted["skewness"] == a["skewness"]
    assert shifted["excess_kurtosis"] == a["excess_kurtosis"]
    assert shifted["mean"] == pytest.approx(a["mean"] + 50_000) and shifted["median"] == pytest.approx(a["median"] + 50_000)
    scaled = ds.describe([v * 3 for v in base])
    assert scaled["skewness"] == a["skewness"] and scaled["excess_kurtosis"] == a["excess_kurtosis"]


def test_undefined_shape_statistics_are_none_not_zero():
    assert ds.describe([]) == {"n": 0, "mean": None, "median": None, "std": None, "skewness": None,
                               "excess_kurtosis": None, "min": None, "max": None}
    one, two = ds.describe([5.0]), ds.describe([5.0, 7.0])
    assert one["std"] == 0.0 and one["skewness"] is None and one["excess_kurtosis"] is None
    assert two["skewness"] is None and two["excess_kurtosis"] is None          # fewer than three values
    flat = ds.describe([50_000.0] * 10)
    assert flat["std"] == 0.0 and flat["skewness"] is None and flat["excess_kurtosis"] is None


def test_a_constant_sample_with_float_noise_is_still_treated_as_having_no_spread():
    noisy = ds.describe([0.1 + 0.2, 0.3, 0.30000000000000004] * 4)
    assert noisy["skewness"] is None and noisy["excess_kurtosis"] is None


def test_a_large_normal_sample_has_near_zero_shape_statistics():
    sample = np.random.default_rng(7).normal(50_000, 1_000, 20_000)
    d = ds.describe(sample)
    assert abs(d["skewness"]) < 0.06 and abs(d["excess_kurtosis"]) < 0.12
    assert d["mean"] == pytest.approx(50_000, abs=30) and d["std"] == pytest.approx(1_000, abs=20)


# ---------------------------------------------------------------------------
# histogram(): deterministic binning, totals, groups, fitted normal
# ---------------------------------------------------------------------------


def test_freedman_diaconis_bins_for_the_integers_0_to_99():
    # n = 100, Q1 = 24.75, Q3 = 74.25 -> IQR 49.5, width = 2 * 49.5 * 100^(-1/3) = 21.33; range 99 -> ceil(4.64) = 5 bins
    h = ds.histogram(list(range(100)))
    assert h["method"] == "freedman_diaconis" and h["bin_count"] == 5 and h["capped"] is False
    assert h["bin_width"] == pytest.approx(19.8)
    assert [b["count"] for b in h["bins"]] == [20, 20, 20, 20, 20]
    assert (h["bins"][0]["lo"], h["bins"][-1]["hi"]) == (0.0, 99.0)
    assert sum(b["count"] for b in h["bins"]) == h["n"] == 100


def test_the_maximum_lands_in_the_last_bin_and_the_minimum_in_the_first():
    h = ds.histogram([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert h["bins"][0]["count"] > 0 and h["bins"][-1]["count"] > 0
    assert sum(b["count"] for b in h["bins"]) == 11


def test_scott_fallback_when_the_iqr_is_zero():
    # ten zeros and one 10: IQR = 0 so Freedman-Diaconis collapses; Scott: std = sqrt(90.9/11) = 2.875,
    # width = 3.49 * 2.875 * 11^(-1/3) = 4.51 -> ceil(10 / 4.51) = 3 bins
    h = ds.histogram([0] * 10 + [10])
    assert h["method"] == "scott" and h["bin_count"] == 3
    assert [b["count"] for b in h["bins"]] == [10, 0, 1]


def test_a_single_value_gets_one_bin_and_no_fitted_normal():
    h = ds.histogram([50_000.0] * 7)
    assert h["method"] == "single_value" and h["bin_count"] == 1 and h["n"] == 7
    assert h["bins"] == [{"lo": 49_999.5, "hi": 50_000.5, "count": 7}]
    assert h["fitted_normal"] is None


def test_bin_count_is_capped_for_extreme_concentration_and_the_cap_is_reported():
    sample = np.concatenate([np.linspace(0, 1, 1000), [1_000_000.0]])
    h = ds.histogram(sample)
    assert h["bin_count"] == ds.MAX_BINS and h["capped"] is True and h["requested_bin_count"] > ds.MAX_BINS
    assert sum(b["count"] for b in h["bins"]) == 1001


def test_empty_input_is_safe():
    assert ds.histogram([]) == {"method": None, "bin_count": 0, "bin_width": None, "capped": False, "n": 0,
                                "bins": [], "fitted_normal": None}


def test_binning_is_deterministic_and_order_independent():
    rng = np.random.default_rng(3)
    sample = rng.normal(0, 1, 500)
    assert ds.histogram(sample) == ds.histogram(sample)
    assert ds.histogram(sample) == ds.histogram(rng.permutation(sample))


def test_groups_use_the_same_edges_and_partition_every_bin_exactly():
    values = [1, 2, 2, 3, 8, 9, 9, 10, 10, 10, 4, 5]
    groups = {"A": [1, 2, 2, 3, 4, 5], "B": [8, 9, 9, 10, 10, 10], "C": []}
    h = ds.histogram(values, groups=groups)
    for b in h["bins"]:
        assert sum(b["groups"].values()) == b["count"]
    assert sum(b["groups"]["A"] for b in h["bins"]) == 6 and sum(b["groups"]["C"] for b in h["bins"]) == 0
    assert sum(b["count"] for b in h["bins"]) == len(values)


def test_fitted_normal_uses_the_observed_mean_and_std_and_scales_to_counts():
    sample = np.random.default_rng(11).normal(50_000, 1_500, 4_000)
    h = ds.histogram(sample)
    stats = ds.describe(sample)
    fit = h["fitted_normal"]
    assert fit["label"] == "Fitted normal reference"
    assert (fit["mean"], fit["std"], fit["n"]) == (stats["mean"], stats["std"], 4_000)
    assert len(fit["expected_counts"]) == h["bin_count"]
    # expected count of a bin is n * (Phi(hi) - Phi(lo)); the bins cover [min, max] so the total is just under n
    first = h["bins"][0]
    z = lambda x: 0.5 * (1 + math.erf((x - stats["mean"]) / (stats["std"] * math.sqrt(2))))
    assert fit["expected_counts"][0] == pytest.approx(4_000 * (z(first["hi"]) - z(first["lo"])), abs=0.2)
    assert 0.98 * 4_000 < sum(fit["expected_counts"]) <= 4_000
    # a genuinely normal sample tracks its reference closely; this is a smoke check on the scaling, not a normality test
    observed = np.array([b["count"] for b in h["bins"]], dtype=float)
    assert abs(observed.sum() - sum(fit["expected_counts"])) < 0.02 * 4_000
    assert np.corrcoef(observed, fit["expected_counts"])[0, 1] > 0.97


def test_the_fitted_normal_is_only_a_reference_and_says_so():
    fit = ds.histogram(list(range(100)))["fitted_normal"]
    assert "comparison only" in fit["note"] and "does not imply" in fit["note"]


def test_a_two_cluster_sample_is_visibly_not_like_its_fitted_normal():
    # Multimodal data: the reference curve predicts most mass in the empty middle.
    sample = [0.0] * 500 + [10.0] * 500
    h = ds.histogram(sample)
    counts = [b["count"] for b in h["bins"]]
    middle = len(counts) // 2
    assert counts[middle] == 0 or counts[middle] < counts[0] / 10
    assert h["fitted_normal"]["expected_counts"][middle] > 10 * max(counts[middle], 1)
    assert ds.describe(sample)["excess_kurtosis"] == pytest.approx(-2.0, abs=1e-4)
