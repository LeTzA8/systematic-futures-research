"""Documented next-bar policy: hand outcomes plus an independent price-space reference."""
from dataclasses import asdict, replace
import math
import random

import pytest

from src.replay.exit_management import ExitManagement
from src.replay.fixed_r import FixedRPolicy, replay_setup
from src.replay.slippage import get_slippage_profile
from src.sensitivity.next_bar_be import S3
from src.sensitivity.scenarios import S0, S1, S2
from tests.replay.test_managed_exit import LONG, SHORT, bars

BE = ExitManagement(strategy="break_even", be_arm_r=2.5)
TRAIL = ExitManagement(strategy="be_then_trail", be_arm_r=2.5, trail_arm_r=2.5, trail_mode="prev_bar")


def play(rows, *, short=False, management=BE, scenario=S3, slip=None, target=3):
    if short:
        rows = [(10000-o, 10000-l, 10000-h, 10000-c) for o,h,l,c in rows]
    return replay_setup(SHORT if short else LONG, bars(*rows), FixedRPolicy(target, exit_management=management),
                        ambiguity=scenario.resolver(), slippage=slip)


# First row is always the entry bar. Expected prices are hand-derived from 5000 fill, 4990 stop, 5030 target.
CASES = [
    ([(5000,5026,5001,5020)], 'NO_EXIT', None, 1, True),
    ([(5000,5026,4999,5000)], 'NO_EXIT', None, 1, True),
    ([(5000,5026,4990,5020)], 'LOSS', 4990, 1, False),
    ([(5000,5031,4999,5020)], 'WIN', 5030, 1, False),
    ([(5000,5031,4990,5020)], 'AMBIGUOUS', None, 1, False),
    ([(5000,5026,5001,5020),(5020,5021,4999,5001)], 'BREAK_EVEN',5000,2,True),
    ([(5000,5026,4999,5000),(5000,5001,4998,4999)], 'BREAK_EVEN',5000,2,True),
    ([(5000,5001,4999,5000),(4980,4985,4979,4982)], 'LOSS',4990,2,False),
    ([(5000,5026,4999,5000),(4980,5001,4979,4982)], 'BREAK_EVEN',5000,2,True),
    ([(5000,5025,4999,5001),(5001,5030,5001,5029)], 'WIN',5030,2,True),
    ([(5000,5024.75,4999,5000)], 'NO_EXIT',None,1,False),
    ([(5000,5005,4995,5001)], 'NO_EXIT',None,1,False),
    ([(5000,5026,4999,5020),(5020,5031,4999,5020)], 'AMBIGUOUS',None,2,True),
]


@pytest.mark.parametrize('short',[False,True])
@pytest.mark.parametrize('rows,kind,price,n,armed', CASES)
def test_explicit_next_bar_execution(rows,kind,price,n,armed,short):
    out=play(rows,short=short)
    assert (out.outcome,out.bars_examined,out.be_active)==(kind,n,armed)
    assert out.exit_price == (None if price is None else 10000-price if short else price)
    assert out.exit_time == (None if kind=='NO_EXIT' else bars(*rows)[n-1].ts_event)


@pytest.mark.parametrize('short',[False,True])
def test_concurrent_trailing_precedence_gap_and_ratchet(short):
    # Entry-touch arm installs BE; subsequent completed low 5010 beats BE, 5012 ratchets again;
    # lower low 5011 then hits the already-live 5012 stop before any update. Gap fills at 5008.
    rows=[(5000,5026,4999,5020),(5020,5027,5010,5025),(5025,5027,5012,5025),(5008,5027,5007,5020)]
    out=play(rows,short=short,management=TRAIL)
    assert out.outcome=='MANAGED_EXIT' and out.exit_reason=='TRAIL_STOP'
    assert out.stop_trigger_price == (4988 if short else 5012)
    assert out.exit_price == (4992 if short else 5008)
    # A clean arming low above entry has the most protective trail installed next bar.
    out=play([(5000,5005,4999,5002),(5002,5026,5001,5020),(5020,5021,5000,5001)],short=short,management=TRAIL)
    assert out.stop_trigger_price == (4999 if short else 5001)
    assert out.exit_reason=='TRAIL_STOP'


def test_arming_bar_difference_is_specific_not_canonical_ordering():
    armstop=[(5000,5026,4989,5020)]
    assert [play(armstop,scenario=s).outcome for s in (S0,S1,S2,S3)] == ['AMBIGUOUS','LOSS','BREAK_EVEN','LOSS']
    armentry=[(5000,5026,4999,5000),(5000,5001,4999,5000)]
    out=[play(armentry,scenario=s) for s in (S0,S1,S2,S3)]
    assert out[0].outcome=='AMBIGUOUS'
    assert out[1].exit_time==out[2].exit_time==bars(*armentry)[0].ts_event
    assert out[3].exit_time==bars(*armentry)[1].ts_event
    collision=[(5000,5031,4989,5020)]
    assert play(collision).outcome==play(collision,scenario=S0).outcome=='AMBIGUOUS'


@pytest.mark.parametrize('short',[False,True])
def test_fees_and_slippage_remain_shared(short):
    moderate=get_slippage_profile('moderate')
    # Gross arm=5025; slipped fill=5000.5, R=10.5, arm=5026.75.
    rows=[(5000,5026,4999,5020),(5020,5021,4999,5000)]
    gross=play(rows,short=short)
    slipped=play(rows,short=short,slip=moderate)
    assert gross.outcome=='BREAK_EVEN' and slipped.outcome=='NO_EXIT'
    rows=[(5000,5027,4999,5020),(5020,5021,4999,5000)]
    slipped=play(rows,short=short,slip=moderate)
    assert slipped.outcome=='BREAK_EVEN'
    assert slipped.exit_price == 5000  # entry +/- .5 then stop penalty opposite .5
    for rows in ([(5000,5034,5001,5033)],[(5000,5001,4989,4990)],[(5000,5005,4999,5001)]):
        a=play(rows,short=short,slip=moderate)
        b=play(rows,short=short,slip=moderate,scenario=S0)
        assert asdict(a)==asdict(b)  # complete pricing/metadata parity on unchanged outcomes


def reference(rows, *, short=False, trailing=False):
    """Separate price-space algorithm, no production thresholds, resolver, walker or helpers.

    Only this controlled integer-tick geometry: fill=5000, R=10, target=+30, arm=+25.
    """
    stop=-10; source='INITIAL'; armed=False
    for i,(o,h,l,c) in enumerate(rows):
        hi,lo,op=h-5000,l-5000,o-5000
        if lo<=stop and hi>=30:
            return 'AMBIGUOUS',None,i+1,armed
        if lo<=stop:
            px=5000+(op if source=='TRAIL' and op<=stop else stop)
            kind='BREAK_EVEN' if source=='BREAK_EVEN' else 'MANAGED_EXIT' if source=='TRAIL' else 'LOSS'
            return kind,10000-px if short else px,i+1,armed
        if hi>=30:
            return 'WIN',4970 if short else 5030,i+1,armed
        if hi>=25: armed=True
        if armed:
            if stop<0: stop=0; source='BREAK_EVEN'
            if trailing and lo>stop: stop=lo; source='TRAIL'
    return 'NO_EXIT',None,len(rows),armed


def test_independent_reference_and_long_short_property():
    rng=random.Random(20261009)
    for _ in range(1000):
        rows=[];close=5000
        for k in range(12):
            o=5000 if k==0 else close
            close=o+rng.randrange(-30,31)*.25
            rows.append((o,max(o,close)+rng.randrange(50)*.25,min(o,close)-rng.randrange(50)*.25,close))
        for short in (False,True):
            for trail in (False,True):
                out=play(rows,short=short,management=TRAIL if trail else BE)
                assert (out.outcome,out.exit_price,out.bars_examined,out.be_active)==reference(rows,short=short,trailing=trail)


def test_entry_arm_visit_order_cannot_change_next_bar_result():
    # Two independent tick paths visit entry and arm in opposite orders, same completed candle.
    rng=random.Random(9)
    for _ in range(100):
        high=rng.randrange(100,120)*.25;low=-rng.randrange(1,39)*.25
        paths=[(0,low,high,5),(0,high,low,5)]
        # Hand step with initial stop live for the WHOLE bar, then activate BE.
        for path in paths:
            assert all(-10<p<30 for p in path)
            assert any(p>=25 for p in path)
        rows=[(5000,5000+high,5000+low,5005),(5005,5006,4999,5000)]
        for short in (False,True):
            out=play(rows,short=short)
            assert out.outcome=='BREAK_EVEN' and out.bars_examined==2


@pytest.mark.parametrize('target',[2,3])
@pytest.mark.parametrize('short',[False,True])
def test_fixed_controls_exact_field_parity(target,short):
    rng=random.Random(target)
    for _ in range(100):
        rows=[(5000,5000+rng.randrange(160)*.25,5000-rng.randrange(80)*.25,5000)]
        for slip in (None,get_slippage_profile('moderate')):
            assert asdict(play(rows,short=short,management=ExitManagement(),target=target,slip=slip))==asdict(play(rows,short=short,management=ExitManagement(),target=target,slip=slip,scenario=S0))


def test_target_reached_before_arm_update_keeps_target_execution():
    # Gap through the hard target resolves before the completed-bar BE update.
    rows=[(5000,5005,4999,5001),(5031,5033,5030,5032)]
    out=play(rows)
    assert out.outcome=='WIN' and out.exit_price==5030 and not out.be_active
