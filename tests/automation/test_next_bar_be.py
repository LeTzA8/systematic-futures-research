"""Focused versioned experiment, optimized account count and legacy output differential."""
from dataclasses import replace, FrozenInstanceError
import json
import pytest

from src.baseline.config import digest
from src.perf import modes
from src.baseline.engine import BaselineCancelled
from src.sensitivity.engine import run_sensitivity, SensitivityRequest
from src.sensitivity.next_bar_be import NextBarBERequest, run_next_bar_be, planned_evaluations, ImmutableOutcomeBook
from tests.sensitivity.world import Script, build_controlled_world, freeze_source, win
from tests.sensitivity.test_next_bar_be_accounts import ARM_ENTRY, ARM_STOP, TARGET_ENTRY

SCRIPTS=[Script('D1','2016-01-06',[ARM_STOP]),Script('D2','2016-01-07',[win()]),
         Script('D3','2016-01-08',[win()]),Script('D4','2016-01-11',[win()]),
         Script('C1','2016-03-07',[TARGET_ENTRY]),Script('C2','2016-03-08',[win()]),
         Script('C3','2016-03-09',[ARM_ENTRY,(5005,5033,5004,5030)])]


@pytest.fixture(scope='module')
def nbb_world():
    built=build_controlled_world(SCRIPTS)
    yield built
    built['con'].close()


@pytest.fixture(scope='module')
def request_and_result(nbb_world):
    old,_=freeze_source(nbb_world,'original')
    req=NextBarBERequest(old.run_id,old.result_id,old.source_digest,trials=10)
    return req,run_next_bar_be(nbb_world['con'],req)


@pytest.mark.skipif(modes.current().fast, reason='spies on the reference account simulator, which fast mode replaces by design')
def test_optimized_plan_calls_and_immutable_books(nbb_world,request_and_result,monkeypatch):
    from src.sensitivity import engine
    req,result=request_and_result
    calls=[];replays=[];selection=[];real=engine.simulate_prop_evaluation;load=engine.load_replayed_prop_trades;select=engine.selected_book
    def spy(book,*args,**kw):
        assert isinstance(book,ImmutableOutcomeBook) and isinstance(book.trades,tuple)
        with pytest.raises(FrozenInstanceError): book.trades=()
        calls.append((book,args[0]))
        return real(book,*args,**kw)
    def replay(*a,**kw):
        replays.append(kw)
        return load(*a,**kw)
    def choose(ids,sides,canonical,books):
        selection.append(dict(sides))
        return select(ids,sides,canonical,books)
    monkeypatch.setattr(engine,'simulate_prop_evaluation',spy)
    monkeypatch.setattr(engine,'load_replayed_prop_trades',replay)
    monkeypatch.setattr(engine,'selected_book',choose)
    again=run_next_bar_be(nbb_world['con'],req)
    assert len(calls)==96==result['workload']['account_evaluations']
    assert len(replays)==8==result['cache']['books'] # 6 S0 books + 2 S3 managed; never replay per trial
    for trial in range(req.trials):
        group=selection[trial*4:(trial+1)*4]
        assert len(group)==4 and all(v==group[0] for v in group)
    assert all(again[k]==result[k] for k in result if k!='runtime_seconds')
    json.dumps(result,allow_nan=False)


def test_family_controls_exact_starts_and_s0_legacy_parity(nbb_world,request_and_result):
    req,result=request_and_result
    old=run_sensitivity(nbb_world['con'],SensitivityRequest(req.run_id,req.result_id,req.source_digest,trials=10))
    assert result['study_id'].startswith('NBBE-') and result['request_id']!=old['request_id']
    assert result['identity']['sensitivity_version']=='next-bar-be-v1'
    for period,data in result['periods'].items():
        assert data['starts']==old['periods'][period]['starts']
        assert data['starts']==['2016-01-06' if period=='discovery' else '2016-03-07']
        assert data['scenarios']['S0']==old['periods'][period]['scenarios']['S0']
        for name in ('fixed_2r','fixed_3r'):
            assert data['scenarios']['S3']['exits'][name]==data['scenarios']['S0']['exits'][name]
            assert result['quality']['S3'][name]==result['quality']['S0'][name]
            effect=data['scenario_effects']['S3'][name]
            assert effect['original']['accounts']['affected']==effect['reverse']['accounts']['affected']==0
            assert effect['random']['differences_pp']==[0]*10
        e=data['scenario_effects']['S3']['managed_3r']
        assert e['original']['why_affected']['unexplained']==0
        assert e['original']['changed_trades_in_universe']>0
    effect=result['periods']['discovery']['scenario_effects']['S3']['managed_3r']['original']
    assert effect['accounts']['status_changed']==1 and effect['why_affected']['propagated']==1


def test_original_reverse_prefixes_and_seed_id(nbb_world,request_and_result):
    req,result=request_and_result
    large=run_next_bar_be(nbb_world['con'],replace(req,trials=11))
    for period,data in result['periods'].items():
        for scenario in ('S0','S3'):
            for policy,item in data['scenarios'][scenario]['exits'].items():
                other=large['periods'][period]['scenarios'][scenario]['exits'][policy]
                assert item['original']==other['original'] and item['reverse']==other['reverse']
                assert item['random_trials']==other['random_trials'][:10]
    assert replace(req,seed=7).request_id!=req.request_id
    assert large['study_id']!=result['study_id']


def test_opt_in_guard_fingerprint_and_cancel(nbb_world,request_and_result,monkeypatch):
    from src.sensitivity import engine
    req,_=request_and_result
    with pytest.raises(ValueError,match='explicit'):
        run_next_bar_be(nbb_world['con'],SensitivityRequest(req.run_id,req.result_id,req.source_digest))
    with pytest.raises(ValueError,match='separately versioned'):
        run_sensitivity(nbb_world['con'],req)
    with pytest.raises(ValueError,match='changed'):
        run_next_bar_be(nbb_world['con'],replace(req,source_digest='f'*64))
    with pytest.raises(BaselineCancelled):
        run_next_bar_be(nbb_world['con'],req,cancel=lambda:True)
    tick=iter(range(10000))
    with pytest.raises(BaselineCancelled):
        run_next_bar_be(nbb_world['con'],req,cancel=lambda:next(tick)>45)
    monkeypatch.setattr(engine,'MAX_SENSITIVITY_EVALUATIONS',1)
    with pytest.raises(ValueError,match='account evaluations'):
        run_next_bar_be(nbb_world['con'],req)


@pytest.mark.parametrize('trials,expected',[(10,197856),(100,1681776),(1000,16520976)])
def test_recorded_windows_workload_arithmetic_only(trials,expected):
    assert planned_evaluations({'discovery':range(3224),'confirmation':range(898)},trials)==expected


def test_pinned_legacy_sens_v1_export_cells():
    # Regression pin, re-recorded for the public edition (illustrative +2.25R managed arm); the original pin was taken from an earlier engine revision.
    # Excludes only run-specific source identity/runtime; includes every S0/S1/S2 trial, policy and direction.
    from tests.automation.test_sensitivity import DISCOVERY, CONFIRMATION
    built=build_controlled_world(DISCOVERY+CONFIRMATION)
    try:
        req,_=freeze_source(built,'original')
        result=run_sensitivity(built['con'],req)
        assert digest({k:result[k] for k in ('periods','quality','trade_diagnostics','scenarios')})=='7cf5b114ca43ad53eba2bb944e42db8d50e208f8fff297a1612c8f5cf8df5a5c'
    finally:
        built['con'].close()


def test_data_fingerprint_is_recomputed_without_cross_study_book_reuse(nbb_world,request_and_result):
    req,result=request_and_result
    con=nbb_world['con'];ts=SCRIPTS[1].order_ts
    con.execute('UPDATE bars_1m SET volume=101 WHERE instrument=\'ES\' AND ts_event=?',[ts])
    try:
        changed=run_next_bar_be(con,req)
        assert changed['identity']['data_fingerprint']!=result['identity']['data_fingerprint']
        assert changed['study_id']!=result['study_id']
        assert changed['periods']==result['periods'] # input-only mutation, no execution/account change
    finally:
        con.execute('UPDATE bars_1m SET volume=100 WHERE instrument=\'ES\' AND ts_event=?',[ts])
