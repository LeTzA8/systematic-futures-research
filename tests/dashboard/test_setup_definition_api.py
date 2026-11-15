from __future__ import annotations

import duckdb
import pytest

import src.dashboard.app as dashboard_app
from src.research_db import create_setups_sequenced_view


@pytest.fixture
def api(monkeypatch):
    con = duckdb.connect(':memory:')
    con.execute("""
        CREATE TABLE setups AS
        SELECT 'S1'::VARCHAR AS setup_id, DATE '2024-01-02' AS session_date,
               'buy'::VARCHAR AS side, 'NQ'::VARCHAR AS instrument,
               TIMESTAMP '2024-01-02 14:30:00' AS signal_ts,
               TIMESTAMP '2024-01-02 14:30:00' AS confirm_ts,
               TIMESTAMP '2024-01-02 14:31:00' AS order_creation_ts,
               100::INTEGER AS stop_ticks, 16::INTEGER AS risk_ticks
    """)
    create_setups_sequenced_view(con)
    monkeypatch.setattr(dashboard_app, '_db_con', con)
    dashboard_app.app.config['TESTING'] = True
    with dashboard_app.app.test_client() as client:
        yield client
    con.close()


def test_current_setup_library_detail_match_and_parity(api):
    library = api.get('/api/strategies/setups')
    assert library.status_code == 200
    current = library.get_json()['definitions'][0]
    detail = api.get(f"/api/strategies/setups/{current['id']}")
    matches = api.get(f"/api/strategies/setups/{current['id']}/matches")
    parity = api.get(f"/api/strategies/setups/{current['id']}/parity")
    assert detail.get_json()['match_summary']['count'] == 1
    assert matches.get_json()['rows'][0]['opportunity_id'] == 'S1'
    assert parity.get_json()['parity'] is True


def test_save_setup_rejects_non_point_in_time_and_canonicalizes(api):
    rejected = api.post('/api/strategies/setups', json={
        'name': 'Invalid',
        'predicates': [{'feature_id': 'outcome.first_stop_touch_ts_1s', 'operator': '=', 'value': 'later'}],
    })
    saved = api.post('/api/strategies/setups', json={
        'name': 'NQ buys',
        'predicates': [
            {'feature_id': 'instrument', 'operator': '=', 'value': 'NQ'},
            {'feature_id': 'side', 'operator': '=', 'value': 'buy'},
        ],
    })
    assert rejected.status_code == 400
    assert saved.status_code == 201
    assert [predicate['feature_id'] for predicate in saved.get_json()['predicates']] == ['instrument', 'side']


def test_candidate_expansion_and_promotion_include_base_conditions(combination_rows, combination_db, no_replay, monkeypatch):
    con = combination_db(combination_rows)
    monkeypatch.setattr(dashboard_app, '_db_con', con)
    dashboard_app.app.config['TESTING'] = True
    with dashboard_app.app.test_client() as client:
        run = client.post('/api/research/combinations/run', json={
            'target_r': 2.0, 'discovery_end': '2018-12-31', 'min_total': 30,
            'min_decided': 30, 'min_retained_pct': 1.0, 'top_k': 10,
        }).get_json()
        candidates = client.get(f"/api/research/combinations/runs/{run['run_id']}/candidates").get_json()['rows']
        candidate_id = candidates[0]['candidate_id']
        expanded = client.get(
            f"/api/research/combinations/runs/{run['run_id']}/candidates/{candidate_id}/setup-definition"
        )
        promoted = client.post(
            f"/api/research/combinations/runs/{run['run_id']}/candidates/{candidate_id}/promote",
            json={'name': 'Promoted candidate'},
        )
    assert expanded.status_code == 200
    full = expanded.get_json()
    ids = {predicate['feature_id'] for predicate in full['predicates']}
    assert 'origin.signal_event' in ids
    assert len(full['predicates']) == full['provenance']['base_predicate_count'] + full['provenance']['candidate_added_predicate_count']
    assert promoted.status_code == 201
    assert promoted.get_json()['setup_definition']['provenance']['source_candidate_id'] == candidate_id
