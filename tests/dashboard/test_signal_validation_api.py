"""Signal Validation routes operate solely on synthetic in-memory relations."""
import threading
import pytest
import src.dashboard.app as dashboard
import src.dashboard.signal_validation_api as routes
from src.research.signal_validation.config import StudyRequest
from src.research.signal_validation.runner import StudyManager
from tests.research.signal_validation.conftest import synthetic_db


@pytest.fixture
def served(monkeypatch):
    con = synthetic_db()
    manager = StudyManager()
    monkeypatch.setattr(dashboard,'_db_con',con)
    monkeypatch.setattr(routes,'study_manager',manager)
    import src.research.signal_validation.runner as runner
    monkeypatch.setattr(runner,'study_manager',manager)
    dashboard.app.config['TESTING'] = True
    yield dashboard.app.test_client(),con,manager
    if manager._thread:
        manager._thread.join(5)
    con.close()


def test_page_and_readonly_gets(served):
    client,con,manager = served
    before = con.execute('SHOW TABLES').fetchall()
    response = client.get('/research/signal-validation')
    assert response.status_code == 200
    assert 'All canonical events' in response.text
    assert 'Signal Validation' in client.get('/research',follow_redirects=True).text
    options = client.get('/api/research/signal-validation/options').json
    assert options['available'] and options['defaults']['primary_horizon'] == 15
    assert client.get('/api/research/signal-validation/status').json['status'] == 'IDLE'
    assert client.get('/api/research/signal-validation/result').status_code == 404
    assert client.get('/api/research/signal-validation/export').status_code == 404
    assert con.execute('SHOW TABLES').fetchall() == before
    assert manager._thread is None


def test_async_study_and_export(served):
    client,con,manager = served
    before = con.execute('SELECT * FROM setups ORDER BY setup_id').fetchall()
    response = client.post('/api/research/signal-validation/run',json={
        'horizons':[5,15], 'bootstrap_replications':100,'random_replications':100})
    assert response.status_code == 202
    manager._thread.join(10)
    state = client.get('/api/research/signal-validation/status').json
    assert state['status'] == 'COMPLETE',state
    result = client.get('/api/research/signal-validation/result').json
    assert result['total_events'] == 24 and 'events' not in result
    export = client.get('/api/research/signal-validation/export')
    assert export.status_code == 200 and 'attachment' in export.headers['Content-Disposition']
    assert 'events' not in export.json
    assert con.execute('SELECT * FROM setups ORDER BY setup_id').fetchall() == before


@pytest.mark.parametrize('payload',[None,{'horizons':[5]}, {'primary_horizon':-1},{'seed':True}])
def test_invalid_requests(served,payload):
    client,_,manager = served
    assert client.post('/api/research/signal-validation/run',json=payload).status_code == 400
    assert manager._thread is None


def test_duplicate_busy_cancel_and_worker_cleanup(served):
    client,con,manager = served
    entered,release = threading.Event(),threading.Event()
    def factory():
        entered.set(); release.wait(5); return con.cursor()
    config = StudyRequest.parse({'horizons':[15],'bootstrap_replications':100,'random_replications':100})
    first = manager.start_run(config,factory)
    entered.wait(2)
    assert manager.start_run(config,factory)['request_id'] == first['request_id']
    assert client.post('/api/research/signal-validation/run',json={'seed':10}).status_code == 409
    assert client.post('/api/research/signal-validation/cancel').json['success']
    release.set(); manager._thread.join(10)
    assert manager.get_status()['status'] == 'CANCELLED'
    assert manager.get_result() is None


def test_missing_data_get_does_not_initialize(monkeypatch):
    import duckdb
    con = duckdb.connect(':memory:')
    monkeypatch.setattr(dashboard,'_db_con',con)
    client = dashboard.app.test_client()
    assert not client.get('/api/research/signal-validation/options').json['available']
    assert con.execute('SHOW TABLES').fetchall() == []
    con.close()
