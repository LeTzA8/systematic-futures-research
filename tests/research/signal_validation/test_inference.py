import numpy as np
import pytest
from src.research.signal_validation.inference import (bootstrap,cluster_indices,sample_cluster_indices,
    directional_null,monte_carlo_p,StudyCancelled)
from src.research.signal_validation.measurement import week_of


def test_cluster_membership_preserved_with_multiplicity():
    labels = ['a','a','b','b','b']
    groups = cluster_indices(labels)
    rng = np.random.default_rng(6)
    for _ in range(50):
        indices = sample_cluster_indices(groups,rng)
        counts = np.bincount(indices,minlength=5)
        assert counts[0] == counts[1]
        assert counts[2] == counts[3] == counts[4]
        assert counts[0]+counts[2] == 2


def test_cluster_vs_event_bootstrap():
    x = np.repeat([-10,10]*10,20)
    days = np.repeat([str(i) for i in range(20)],20).tolist()
    kwargs = dict(replications=400,seed=2)
    b = bootstrap(x,days,**kwargs)
    event = bootstrap(x,[str(i) for i in range(len(x))],**kwargs)
    width = lambda v: v['intervals']['mean'][1]-v['intervals']['mean'][0]
    assert width(b) > width(event)*2
    assert b == bootstrap(x,days,**kwargs)


def test_week_cluster_sensitivity():
    import pandas as pd
    days = [str(d.date()) for d in pd.bdate_range('2024-01-02',periods=80)]
    weeks = [week_of(d) for d in days]
    x = np.arange(80)
    b = bootstrap(x,weeks,replications=100,seed=3)
    assert b['cluster_count'] == len(set(weeks))
    assert b['intervals']['median'][0] <= np.median(x) <= b['intervals']['median'][1]


def test_known_constant_and_few_clusters():
    b = bootstrap([2]*30,[str(i) for i in range(30)],replications=100,seed=5)
    assert b['intervals']['median'] == [2,2] and b['intervals']['mean'] == [2,2]
    assert b['intervals']['positive_proportion'] == [1,1]
    assert bootstrap([1]*20,['a']*20,replications=100,seed=0)['intervals'] is None


def test_random_null_reproducibility_symmetry_and_zeros():
    raw = [1.,2.,0.,-1.]*10
    actual = [1.,2.,0.,1.]*10
    labels = [str(i//2) for i in range(40)]
    n = directional_null(raw,actual,labels,replications=300,seed=7)
    assert n == directional_null(raw,actual,labels,replications=300,seed=7)
    means = n['statistics']['mean']['null_distribution']['ecdf']
    assert means[0][0] < 0 < means[-1][0]
    assert n['statistics']['nonzero_positive_proportion']['observed'] == 1
    assert n['statistics']['median']['p_greater'] <= .05
    assert n['resolution'] == 1/301
    assert directional_null([0]*10,[0]*10,[str(i) for i in range(10)],replications=100,seed=0)['statistics'].keys() == {'median','mean'}


def test_cluster_sign_flip_shared_shocks():
    raw = [1]*200; labels = [str(i//20) for i in range(200)]
    event = directional_null(raw,raw,labels,replications=500,seed=1)
    cluster = directional_null(raw,raw,labels,replications=500,seed=1,cluster_flip=True)
    assert cluster['assumption'].startswith('Joint sign')
    assert len(cluster['statistics']['mean']['null_distribution']['ecdf']) < len(event['statistics']['mean']['null_distribution']['ecdf'])
    assert directional_null([1],[1],['a'],replications=100,seed=0,cluster_flip=True)['statistics'] == {}


def test_monte_carlo_adjustment_includes_ties():
    assert monte_carlo_p(2,[1,2,3]) == 3/4
    assert monte_carlo_p(5,[1,2,3]) == 1/4
    assert monte_carlo_p(0,[0,0,0]) == 1


def test_cancel():
    with pytest.raises(StudyCancelled):
        bootstrap([1]*10,[str(i) for i in range(10)],replications=100,seed=0,cancel=lambda:True)


def test_all_zero_nonzero_interval_unavailable():
    b = bootstrap([0]*10,[str(i) for i in range(10)],replications=100,seed=1)
    assert b['intervals']['positive_proportion'] == [0,0]
    assert b['intervals']['nonzero_positive_proportion'] is None
