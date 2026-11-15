from __future__ import annotations

import pandas as pd
import pytest
from .conftest import event,path
from src.research.signal_validation.config import StudyRequest
from src.research.signal_validation.measurement import measure_event,utc,period_of,week_of,measure
from src.research.signal_validation.engine import metric_view

CONFIG = StudyRequest()


@pytest.mark.parametrize('side,change,mfe,mae',[('buy',4,16,8),('sell',-4,8,16)])
def test_direction_tick_r(side,change,mfe,mae):
    row,reason = measure_event(event(side=side),path(),15,CONFIG)
    assert reason is None
    assert row['return_ticks'] == change
    assert row['return_r'] == change/8
    assert row['mfe_ticks'] == mfe and row['mae_ticks'] == mae
    assert row['raw_change'] == 1
    assert row['extreme_order'] == 'ambiguous_same_bar'


@pytest.mark.parametrize('side',['buy','sell'])
def test_reverse_identity(side):
    row,_ = measure_event(event(side=side),path(),5,CONFIG)
    orig,rev = metric_view([row],'r'),metric_view([row],'r',True)
    assert orig['statistics']['return']['mean'] == -rev['statistics']['return']['mean']
    assert orig['statistics']['mfe'] == rev['statistics']['mae']
    assert orig['statistics']['mae'] == rev['statistics']['mfe']
    assert orig['n'] == rev['n'] == 1


@pytest.mark.parametrize('stop',[100,101,0.0,float('nan'),None])
def test_invalid_r_preserves_tick_sample(stop):
    # Zero-price stop is not a valid structural price either.
    row,reason = measure_event(event(structural_stop_price=stop),path(),5,CONFIG)
    assert reason is None
    assert row['return_r'] is None
    assert row['return_ticks'] == 4


def test_anchor_and_no_confirm_lookahead():
    bars = path(); previous = path('2024-01-02T14:29:00Z',1)
    previous.loc[:,'high'] = 100000
    bars = pd.concat([previous,bars])
    row,reason = measure_event(event(),bars,15,CONFIG)
    assert reason is None
    assert row['entry_price'] == 100 and row['mfe_ticks'] == 16
    assert row['anchor_ts'] == '2024-01-02T14:30:00+00:00'
    assert row['endpoint_ts'] == '2024-01-02T14:45:00+00:00'


@pytest.mark.parametrize('h',[5,15,30,60])
def test_exact_horizon(h):
    bars = path(); bars['close'] = [100+i*.25 for i in range(60)]; bars['high'] = 120
    row,reason = measure_event(event(),bars,h,CONFIG)
    assert reason is None
    assert row['return_ticks'] == h-1


@pytest.mark.parametrize('kind,reason',[('anchor','missing_anchor'),('middle','missing_future_bars'),
                                       ('last','missing_future_bars'),('duplicate','duplicate_bars'),
                                       ('contract','contract_mismatch'),('ohlc','invalid_ohlc'),('nan','invalid_prices')])
def test_explicit_exclusions(kind,reason):
    bars = path()
    if kind == 'anchor': bars = bars.iloc[1:]
    if kind == 'middle': bars = bars.drop(bars.index[3])
    if kind == 'last': bars = bars.iloc[:14]
    if kind == 'duplicate': bars = pd.concat([bars,bars.iloc[:1]]).sort_index()
    if kind == 'contract': bars.loc[bars.index[3],'contract'] = 'NQM4'
    if kind == 'ohlc': bars.loc[bars.index[3],'high'] = 99
    if kind == 'nan': bars.loc[bars.index[3],'close'] = float('nan')
    assert measure_event(event(),bars,15,CONFIG)[1] == reason


@pytest.mark.parametrize('stamp',['2024-01-02T21:59:00Z','2024-07-02T20:59:00Z'])
def test_session_dst(stamp):
    # 15:59 Chicago in standard and daylight time. One minute allowed; two excluded.
    e = event(stamp); bars = path(stamp,3)
    assert measure_event(e,bars,1,CONFIG)[1] is None
    assert measure_event(e,bars,2,CONFIG)[1] == 'session_boundary'


def test_confirmation_validation():
    e = event(); e['order_creation_ts'] += pd.Timedelta(seconds=30)
    assert measure_event(e,path(),5,CONFIG)[1] == 'invalid_confirmation_anchor'
    e = event(confirm_ts=pd.Timestamp('2024-01-02T14:30Z'))
    assert measure_event(e,path(),5,CONFIG)[1] == 'invalid_confirmation_anchor'


def test_period_boundary_and_anchor_classification():
    # Synthetic midnight split; disable session cutoff via monkeypatch separately below.
    assert period_of(utc('2020-01-01T05:59:00Z'),CONFIG) == 'discovery'
    assert period_of(utc('2020-01-01T06:00:00Z'),CONFIG) == 'confirmation'
    assert week_of('2021-01-01') == '2020-W53'


def test_period_crossing(monkeypatch):
    import src.research.signal_validation.measurement as module
    monkeypatch.setattr(module,'get_replay_session_boundary',lambda a:a+pd.Timedelta(days=1))
    stamp = '2020-01-01T05:59:00Z'; bars = path(stamp,3)
    assert measure_event(event(stamp),bars,1,CONFIG)[1] is None
    assert measure_event(event(stamp),bars,2,CONFIG)[1] == 'period_boundary'


def test_zero_return():
    bars = path(); bars['close'] = 100
    row,_ = measure_event(event(),bars,15,CONFIG)
    assert row['return_r'] == 0
    assert metric_view([row],'r')['statistics']['return']['zero_pct'] == 100


def test_no_mutations_and_balanced_counts(con):
    before = con.execute('SELECT * FROM setups ORDER BY setup_id').fetchall()
    measured = measure(con,CONFIG)
    assert before == con.execute('SELECT * FROM setups ORDER BY setup_id').fetchall()
    for h in CONFIG.horizons:
        assert len(measured['observations'][h])+sum(measured['exclusions'][h].values()) == measured['total_events']


def test_eligibility_independent_of_future(con):
    from src.research.signal_validation.measurement import extract_events
    before = extract_events(con,CONFIG)
    con.execute('DELETE FROM bars_1m')
    assert extract_events(con,CONFIG) == before
    result = measure(con,CONFIG)
    assert result['exclusions'][15] == {'missing_anchor':24}


@pytest.mark.parametrize('instrument,contract',[('NQ','NQH4'),('ES','ESH4')])
def test_instrument_specs(instrument,contract):
    bars = path(); bars['contract'] = contract
    e = event(instrument=instrument,instrument_contract=contract)
    row,reason = measure_event(e,bars,15,CONFIG)
    assert reason is None and row['return_ticks'] == 4


def test_extremes_on_different_bars():
    bars = path(); bars.loc[bars.index[2],'high'] = 110
    bars.loc[bars.index[4],'low'] = 90
    row,_ = measure_event(event(),bars,15,CONFIG)
    assert row['time_to_mfe_bar'] == 3 and row['time_to_mae_bar'] == 5
    assert row['extreme_order'] == 'bar_precision_only'
