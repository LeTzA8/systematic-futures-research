from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.research_db import create_setups_sequenced_view


def event(anchor='2024-01-02T14:30:00Z', side='buy', **extra):
    a = pd.Timestamp(anchor)
    return {'setup_id':'SYN-1','session_date':a.tz_convert('America/Chicago').date(),
            'order_creation_ts':a,'confirm_ts':a-pd.Timedelta(minutes=1),
            'side':side,'instrument':'NQ','instrument_contract':'NQH4',
            'structural_stop_price':98.0 if side == 'buy' else 102.0,
            'entry_price':100.,'entry_ticks':400,'structural_stop_ticks':392 if side == 'buy' else 408,
            **extra}


def path(anchor='2024-01-02T14:30:00Z', length=60):
    return pd.DataFrame({'open':100.,'high':104.,'low':98.,'close':101.,'contract':'NQH4'},
                        index=pd.date_range(anchor,periods=length,freq='min')).rename_axis('ts_event')


def synthetic_db(days=12, *, missing_last=False):
    con = duckdb.connect(':memory:')
    records, bars = [], []
    for i,day in enumerate(pd.bdate_range('2024-01-02',periods=days)):
        anchor = pd.Timestamp(day.date(),tz='America/Chicago')+pd.Timedelta(hours=8,minutes=30)
        anchor = anchor.tz_convert('UTC')
        for j,side in enumerate(('buy','sell')):
            row = event(anchor.isoformat(),side,setup_id=f'SYN-{i}-{j}')
            records.append(row)
        frame = path(anchor.isoformat()).reset_index()
        frame['instrument'] = 'NQ'
        frame['close'] = 100+((i%5)-2)*.25
        if missing_last and i == days-1:
            frame = frame.iloc[:-1]
        bars.append(frame)
    setups = pd.DataFrame(records)
    all_bars = pd.concat(bars,ignore_index=True)
    con.register('synthetic_setups',setups); con.register('synthetic_bars',all_bars)
    con.execute('CREATE TABLE setups AS SELECT * FROM synthetic_setups')
    con.execute('CREATE TABLE bars_1m AS SELECT * FROM synthetic_bars')
    create_setups_sequenced_view(con)
    return con


@pytest.fixture
def con():
    connection = synthetic_db()
    yield connection
    connection.close()
