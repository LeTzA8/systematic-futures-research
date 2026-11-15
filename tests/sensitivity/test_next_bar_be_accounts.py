"""Hand-derived S3 account chronology, using unchanged shared account simulator."""
from dataclasses import replace
import pytest

from src.sensitivity.next_bar_be import S3
from src.sensitivity.scenarios import S0
from tests.sensitivity.test_account_recomputation import (
    book_for, account, rulebook, statuses, FIXED_500, BUFFER_3, rising_bars,
)
from tests.sensitivity.world import Script, build_market, win

ARM_STOP=(5000,5027,4989,5020)  # below 3R even slipped; S0 flat vs S3 -554.50 net per contract
ARM_ENTRY=(5000,5027,4999,5005)
TARGET_ENTRY=(5000,5033,4999,5032) # S0 flat vs S3 +1570.50 net per contract


def run_pair(scripts, rb, risk, **kw):
    con=build_market(scripts)
    try:
        books={s.id: book_for(con,scripts,s)[0] for s in (S0,S3)}
        return {s:account(b,rb,risk,**kw) for s,b in books.items()},books
    finally:
        con.close()


def test_changed_trade_changes_later_size_eligibility_and_pass():
    scripts=[Script('A','2016-01-06',[ARM_STOP]),Script('B','2016-01-07',[win()]),
             Script('C','2016-01-08',[win()]),Script('D','2016-01-11',[win()])]
    out,_=run_pair(scripts,rulebook(),BUFFER_3)
    # S0 -4.50 then +1570.50, then two contracts +3141 => pass on 3 settled days.
    assert (out['S0'].outcome,out['S0'].terminal_pnl)==('PASSED',pytest.approx(4707))
    assert [r.contracts for r in out['S0'].records]==[1,1,2]
    # S3 -554.50 leaves buffer 1445.50 / 3 = 481.83 < $500 sizing risk; later opportunities cannot be taken.
    assert out['S3'].outcome=='EXPIRED' and out['S3'].terminal_pnl==pytest.approx(-554.50)
    assert statuses(out['S3'])==['SETTLED']+['SKIPPED_ZERO_CONTRACTS']*3


def test_mll_failure_and_cutoff_are_recomputed():
    scripts=[Script(str(i),d,[ARM_STOP]) for i,d in enumerate(['2016-01-06','2016-01-07','2016-01-08','2016-01-11','2016-01-12'])]
    out,_=run_pair(scripts,rulebook(),FIXED_500)
    assert (out['S0'].outcome,out['S0'].trades_taken,out['S0'].terminal_pnl)==('EXPIRED',5,pytest.approx(-22.5))
    assert (out['S3'].outcome,out['S3'].failure_reason,out['S3'].trades_taken,out['S3'].terminal_pnl)==('FAILED','MLL',4,pytest.approx(-2218))


def test_minimum_days_and_pass_gained():
    scripts=[Script(str(i),d,[TARGET_ENTRY]) for i,d in enumerate(['2016-01-06','2016-01-07','2016-01-08','2016-01-11'])]
    out,_=run_pair(scripts,rulebook(),FIXED_500)
    assert out['S0'].outcome=='EXPIRED'
    assert (out['S3'].outcome,out['S3'].outcome_day,out['S3'].trades_taken)==('PASSED',3,3)
    assert out['S3'].terminal_pnl==pytest.approx(4711.5)
    out,_=run_pair(scripts,rulebook(days=0),FIXED_500)
    assert out['S3'].outcome_day==2 and out['S3'].trades_taken==2


def test_dll_repeated_opportunities_and_one_trade_policy():
    scripts=[Script('A','2016-01-06',[ARM_STOP]),Script('B','2016-01-06',[win()],minute=10),Script('C','2016-01-07',[win()])]
    out,_=run_pair(scripts,rulebook(dll=500),FIXED_500)
    assert statuses(out['S0'])==['SETTLED']*3
    assert statuses(out['S3'])==['SETTLED','SKIPPED_DLL_LOCKOUT','SETTLED']
    assert out['S3'].dll_lockouts==1 and out['S3'].terminal_pnl==pytest.approx(1016)
    out,_=run_pair(scripts,rulebook(dll=500),FIXED_500,one_trade=True)
    assert statuses(out['S3'])==['SETTLED','SKIPPED_TRADING_POLICY','SETTLED']


def test_pending_overlap_is_sized_before_s3_settlement():
    a=Script('A','2016-01-06',[(5000,5014.5,4999,5010)]+rising_bars(19)+[(5014,5018,5014,5017.5)],risk_ticks=20)
    b=Script('B','2016-01-06',[win(15000,up=40)],instrument='NQ',minute=10)
    out,books=run_pair([a,b],rulebook(),BUFFER_3)
    trades={sid:{t.setup_id:t for t in book.trades} for sid,book in books.items()}
    assert trades['S0']['A'].exit_ts<trades['S3']['B'].order_ts<trades['S3']['A'].exit_ts
    assert [r.contracts for r in out['S3'].records]==[2,3]
    assert out['S3'].terminal_pnl==pytest.approx(1641+1876.5)
    assert out['S0'].terminal_pnl==pytest.approx(-9+1876.5)
    assert out['S3'].records[0].balance_after==pytest.approx(50000+1641+1876.5)


def test_window_boundary_does_not_liquidate_pending_s3_trade():
    a=Script('A','2016-01-06',[ARM_ENTRY,(5005,5033,5004,5030)])
    _,books=run_pair([a],rulebook(),FIXED_500)
    # Move the executed exit beyond the 30-day account boundary, keep unchanged adapter economics.
    from src.research.prop_simulator import PropTradeBook
    import pandas as pd
    from datetime import date
    trade=replace(books['S3'].trades[0],exit_ts=pd.Timestamp('2016-02-05 15:00',tz='UTC'),exit_session=date(2016,2,5))
    result=account(PropTradeBook([trade]),rulebook(),FIXED_500)
    assert result.outcome=='EXPIRED' and result.trades_settled==0 and result.trades_open_at_end==1
    assert result.terminal_pnl==0


def test_buffer_divisor_two_floor_400_uses_new_settled_state():
    from src.research.prop_simulator import RemainingBufferRiskPolicy
    scripts=[Script('A','2016-01-06',[ARM_STOP]),Script('B','2016-01-07',[win()]),Script('C','2016-01-08',[win()])]
    out,_=run_pair(scripts,rulebook(),RemainingBufferRiskPolicy(2,400))
    assert [r.contracts for r in out['S0'].records]==[2,1,3]
    assert out['S0'].outcome=='PASSED' and out['S0'].terminal_pnl==pytest.approx(6273)
    # 2 * -554.50 leaves $891; max(891/2,400)=$445.50 cannot size the next $500 contract.
    assert out['S3'].outcome=='EXPIRED' and out['S3'].terminal_pnl==pytest.approx(-1109)
    assert statuses(out['S3'])==['SETTLED','SKIPPED_ZERO_CONTRACTS','SKIPPED_ZERO_CONTRACTS']
