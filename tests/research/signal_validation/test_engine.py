import json
import pytest
from src.research.signal_validation.config import StudyRequest
from src.research.signal_validation.engine import run_study,SELECTION_WARNING
from src.research.signal_validation.measurement import extract_events,load_bar_batches,measure
from src.research.setup_definitions import current_setup_definition,SetupDefinition,save_setup_definition
from src.research.feature_schema import init_setup_features_table

CONFIG = StudyRequest.parse({'horizons':[5,15,60],'bootstrap_replications':100,'random_replications':100})


def test_full_study_reproducibility_and_identity(con):
    a = run_study(con,CONFIG); b = run_study(con,CONFIG)
    assert a == b
    json.dumps(a,allow_nan=False)
    assert a['total_events'] == 24
    assert a['horizons']['15']['quality']['days'] == 12
    assert a['horizons']['15']['views']['r']['original']['statistics']['return']['median'] == 0
    assert a['primary']['cluster_sensitivity']['week']['intervals'] is None
    con.execute('UPDATE bars_1m SET high=high+0.25')
    c = run_study(con,CONFIG)
    assert a['study_id'] != c['study_id']


def test_saved_definition_reuses_matching_read_only(con):
    init_setup_features_table(con)
    definition = current_setup_definition()
    save_setup_definition(con,definition)
    config = StudyRequest.parse({'setup_definition_id':definition.id,'horizons':[15],
                                'bootstrap_replications':100,'random_replications':100})
    before = con.execute('SHOW TABLES').fetchall()
    study = run_study(con,config)
    assert study['total_events'] == 24 and study['selection_warning'] == SELECTION_WARNING
    assert con.execute('SHOW TABLES').fetchall() == before


def test_saved_missing_features_fails_without_ddl(con):
    before = con.execute('SHOW TABLES').fetchall()
    config = StudyRequest.parse({'setup_definition_id':current_setup_definition().id})
    with pytest.raises(ValueError,match='existing setup_features'): extract_events(con,config)
    assert con.execute('SHOW TABLES').fetchall() == before


def test_period_selection(con):
    assert len(extract_events(con,StudyRequest(period='confirmation'))) == 24
    assert len(extract_events(con,StudyRequest(period='discovery'))) == 0
    assert len(extract_events(con,StudyRequest(start='2024-01-02',end='2024-01-02'))) == 2


def test_batched_queries(con):
    class CountingConnection:
        def __init__(self): self.queries=[]
        def execute(self,sql,params):
            self.queries.append(sql)
            return con.execute(sql,params)
    proxy = CountingConnection()
    events = extract_events(con,CONFIG)
    bars = load_bar_batches(proxy,events,60)
    assert len(proxy.queries) == 1 # 24 events, not 24 bar queries
    assert len(bars['NQ']) == 12*60


def test_horizon_counts_and_contract_failures(con):
    con.execute("DELETE FROM bars_1m WHERE ts_event = (SELECT MAX(ts_event) FROM bars_1m)")
    result = measure(con,CONFIG)
    assert len(result['observations'][5]) == 24 and len(result['observations'][60]) == 22
    assert result['exclusions'][60] == {'missing_future_bars':2}


@pytest.mark.parametrize('payload',[{'horizons':[0,15]},{'horizons':[5]},{'seed':1.2},
    {'cluster_unit':'event'},{'period':'best'},{'horizons':[True,15]},{'start':'2024-01-02','end':'2023-01-02'},
    {'bootstrap_replications':0},{'unknown':1},{'setup_definition_id':3},{'direction_display':'best'},
    {'discovery_end':None}])
def test_request_validation(payload):
    with pytest.raises((ValueError,TypeError)): StudyRequest.parse(payload)


def test_request_semantic_identity():
    assert StudyRequest.parse({'horizons':[60,5,30,15,5]}).request_id == StudyRequest().request_id
    assert StudyRequest(seed=4).request_id != StudyRequest().request_id
    assert StudyRequest(primary_horizon=5).request_id != StudyRequest().request_id


def test_saved_predicate_subset(con):
    from src.research.setup_definitions import Predicate
    init_setup_features_table(con)
    definition = SetupDefinition.build(name='Buys only',predicates=[Predicate('side','=','buy')])
    save_setup_definition(con,definition)
    subset = extract_events(con,StudyRequest(setup_definition_id=definition.id))
    assert len(subset) == 12 and all(e['side'] == 'buy' for e in subset)


def test_matched_random_paths_and_risk_denominators(con):
    from src.research.signal_validation.inference import directional_null
    measured = measure(con,CONFIG)
    rows = measured['observations'][15]
    assert [r['setup_id'] for r in rows] == [e['setup_id'] for e in extract_events(con,CONFIG)]
    for row in rows:
        assert abs(row['raw_r']) == abs(row['return_r'])
        assert row['risk_points'] == 2
    null = directional_null([r['raw_r'] for r in rows],[r['return_r'] for r in rows],
                            [r['day'] for r in rows],replications=100,seed=1)
    assert null['cluster_count'] == 12
