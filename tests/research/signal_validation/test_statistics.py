import numpy as np
import pytest
from src.research.signal_validation.statistics import describe,distribution


def test_explicit_statistics_fixture():
    s = describe(list(range(-5,5)),ticks=True)
    assert s['mean'] == s['median'] == s['trimmed_mean'] == -.5
    assert s['std'] == pytest.approx(np.sqrt(82.5/9))
    assert s['percentiles'] == pytest.approx({'5':-4.55,'10':-4.1,'25':-2.75,'50':-.5,'75':1.75,'90':3.1,'95':3.55})
    assert s['iqr'] == 4.5 and s['mad'] == 2.5
    assert s['positive_pct'] == 40 and s['zero_pct'] == 10 and s['negative_pct'] == 50
    assert s['positive_nonzero_pct'] == pytest.approx(100*4/9)
    assert s['mean_positive'] == s['median_positive'] == 2.5
    assert s['mean_abs_negative'] == s['median_abs_negative'] == 3
    assert s['min'] == -5 and s['max'] == 4
    assert s['trimmed_each_tail'] == 1


def test_trim_and_heavy_tail():
    s = describe([0]*19+[10000])
    assert s['mean'] == 500
    assert s['median'] == s['trimmed_mean'] == s['mad'] == 0
    assert s['max'] == 10000
    d = distribution([0]*19+[10000])
    assert sum(b['count'] for b in d['bins']) == 20
    assert d['ecdf'] == [[0.,.95],[10000.,1.]]
    assert d['bins'][-1]['hi'] == 10000


def test_shape_moments_and_sample_warnings():
    x = [-1]*10+[1]*10
    s = describe(x)
    assert s['skewness'] == 0 and s['excess_kurtosis'] == -2
    assert s['shape_warning']
    assert describe(x*5)['shape_warning'] is None
    assert describe([1,2,3])['skewness'] is None
    assert describe([1]*20)['excess_kurtosis'] is None


def test_empty_and_small():
    s = describe([])
    assert s['n'] == 0 and s['mean'] is None and s['percentiles']['50'] is None
    assert distribution([])['bins'] == []
    s = describe([0])
    assert s['std'] is None and s['median'] == 0 and s['zero_pct'] == 100
    assert s['mean_positive'] is None and s['mean_abs_negative'] is None
    assert s['positive_nonzero_pct'] is None


def test_tied_mode_and_continuous_no_mode():
    mode = describe([1,1,2,2,3],ticks=True)['mode']
    assert mode['values'] == [1,2] and mode['tied']
    assert mode['count'] == 2 and mode['pct'] == 40 and mode['units'] == 'ticks'
    assert describe([.1,.1,.2])['mode'] is None
    assert describe([.1,.1,.2],ticks=True)['mode'] is None
    assert describe(range(100),ticks=True)['mode']['weak_frequency']
    assert describe([1+1e-9,1],ticks=True)['mode']['values'] == [1]


def test_histogram_interval_is_separate_from_mode():
    d = distribution([0,1,1,2])
    assert d['most_populated_intervals'] and 'mode' not in d
    assert sum(b['count'] for b in d['bins']) == 4
    assert d['ecdf'][-1][1] == 1
    assert 'not exact' in d['interval_note']


@pytest.mark.parametrize('bad',[[float('nan')],[float('inf')],[[1,2]]])
def test_reject_invalid_sample(bad):
    with pytest.raises(ValueError): describe(bad)
