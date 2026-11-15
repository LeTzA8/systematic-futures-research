"""Real browser + Flask against a wholly synthetic in-memory store, never real Parquet."""
import threading
import pytest
from werkzeug.serving import make_server
import src.dashboard.app as dashboard
import src.dashboard.signal_validation_api as routes
from src.research.signal_validation.runner import StudyManager
from tests.research.signal_validation.conftest import synthetic_db
from src.research.feature_schema import init_setup_features_table
from src.research.setup_definitions import save_setup_definition,current_setup_definition

playwright = pytest.importorskip('playwright.sync_api')


@pytest.fixture
def served(monkeypatch):
    con = synthetic_db(12,missing_last=True)
    init_setup_features_table(con); save_setup_definition(con,current_setup_definition())
    manager = StudyManager()
    monkeypatch.setattr(dashboard,'_db_con',con)
    monkeypatch.setattr(routes,'study_manager',manager)
    import src.research.signal_validation.runner as runner
    monkeypatch.setattr(runner,'study_manager',manager)
    server = make_server('127.0.0.1',0,dashboard.app,threaded=True)
    thread = threading.Thread(target=server.serve_forever,daemon=True); thread.start()
    yield f'http://127.0.0.1:{server.server_port}',con,manager
    if manager._thread: manager._thread.join(10)
    server.shutdown(); thread.join(5); con.close()


@pytest.fixture
def page():
    with playwright.sync_playwright() as p:
        try: browser = p.chromium.launch(channel='chrome',headless=True)
        except Exception as exc: pytest.skip(f'Chrome unavailable: {exc}')
        page = browser.new_page(viewport={'width':1440,'height':1000})
        errors=[]; page.on('pageerror',lambda error:errors.append(str(error)))
        yield page,errors
        browser.close()


def run(page,url):
    page.goto(url+'/research/signal-validation')
    page.wait_for_function("!document.getElementById('sv-run').disabled")
    page.locator('#sv-form details').evaluate('(d) => d.open = true')
    page.locator('#sv-bootstrap-reps').fill('100'); page.locator('#sv-random-reps').fill('100')
    page.locator('#sv-run').click()
    page.locator('#sv-results').wait_for(state='visible',timeout=30000)


def test_full_results_controls_and_charts(served,page):
    url,con,_ = served; page,errors = page
    run(page,url)
    assert page.locator('#sv-setup').input_value() == ''
    assert 'median signed r' in page.locator('#sv-primary').inner_text().lower()
    assert 'median 95% ci' in page.locator('#sv-primary').inner_text().lower()
    assert page.locator('#sv-distributions svg').count() == 6
    assert 'missing_future_bars' in page.locator('#sv-exclusions').inner_text()
    assert 'Random 50/50' in page.locator('#sv-inference').inner_text()
    assert '2024' in page.locator('#sv-annual').inner_text()
    assert 'Too few' in page.locator('#sv-inference').inner_text() or 'week' in page.locator('#sv-inference').inner_text()
    page.select_option('#sv-unit','ticks')
    assert 'NQ ticks' in page.locator('#sv-horizon-table').inner_text()
    assert 'Exact tick mode' in page.locator('#sv-statistics').inner_text()
    page.select_option('#sv-direction','reverse')
    assert 'reverse' in page.locator('#sv-horizon-table').inner_text()
    page.select_option('#sv-year','2024')
    assert page.locator('#sv-distributions svg').count() == 6
    page.select_option('#sv-chart-horizon','60')
    assert 'N=22' in page.locator('#sv-chart-note').inner_text() or 'N=22' in page.locator('#sv-distributions').inner_text()
    assert 'Proven Edge' not in page.locator('body').inner_text()
    assert errors == []


def test_saved_setup_and_empty_period(served,page):
    url,con,_ = served; page,errors = page
    page.goto(url+'/research/signal-validation'); page.wait_for_function("!document.getElementById('sv-run').disabled")
    page.select_option('#sv-setup',current_setup_definition().id)
    assert page.locator('#sv-selection').is_visible()
    page.select_option('#sv-period','discovery')
    page.locator('#sv-form details').evaluate('(d) => d.open = true')
    page.locator('#sv-bootstrap-reps').fill('100'); page.locator('#sv-random-reps').fill('100')
    page.locator('#sv-run').click(); page.locator('#sv-results').wait_for(state='visible')
    assert 'Sample/coverage insufficient' in page.locator('#sv-interpretation').inner_text()
    assert 'No complete observations' in page.locator('#sv-distributions').inner_text()
    assert 'Too few' in page.locator('#sv-inference').inner_text()
    assert errors == []


def test_empty_study_clears_previous_tick_statistics_and_temporal_rows(served, page):
    url, _, _ = served
    page, errors = page
    run(page, url)
    page.select_option('#sv-unit', 'ticks')
    assert page.locator('#sv-statistics table').count() == 1
    assert page.locator('#sv-annual tbody tr').count() == 1
    assert page.locator('#sv-periods tbody tr').count() == 1

    page.select_option('#sv-period', 'discovery')
    page.click('#sv-run')
    page.wait_for_function(
        "document.querySelector('#sv-quality .research-metric strong')?.textContent === '0'"
    )
    assert 'No observations' in page.locator('#sv-statistics').inner_text()
    assert page.locator('#sv-statistics table').count() == 0
    assert page.locator('#sv-annual tbody tr').count() == 0
    assert page.locator('#sv-periods tbody tr').count() == 0
    assert page.locator('#sv-strata tbody tr').count() == 0
    assert errors == []
