"""Synthetic browser lifecycle: actual background worker and canonical replay, no production data."""
import threading
import pytest
from playwright.sync_api import sync_playwright
from urllib.parse import urljoin
from werkzeug.serving import make_server
import src.dashboard.app as dashboard
from src.baseline.runner import baseline_manager
from tests.automation.test_baseline_api import tiny_source


@pytest.fixture
def served_baseline(world,monkeypatch):
    run,result=tiny_source(world)
    monkeypatch.setattr(dashboard,"_db_con",world["con"])
    server=make_server("127.0.0.1",0,dashboard.app,threaded=True)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    with sync_playwright() as p:
        browser=p.chromium.launch(channel="chrome",headless=True)
        page=browser.new_page(viewport={"width":1440,"height":1000})
        try:
            yield page,f"http://127.0.0.1:{server.server_port}/automation/runs/{run}/results/{result}"
        finally:
            if baseline_manager.is_running(): baseline_manager.cancel_run()
            if baseline_manager._thread: baseline_manager._thread.join(10)
            assert not baseline_manager.is_running()
            browser.close();server.shutdown();thread.join(5)
            with baseline_manager._lock:
                baseline_manager._state={"status":"IDLE","message":"Ready","progress_pct":0}
                baseline_manager._result=None


def test_six_cell_browser_run_refresh_period_seed_export_and_mobile(served_baseline):
    page,url=served_baseline
    errors=[];page.on("pageerror",lambda e: errors.append(str(e)))
    page.goto(url,wait_until="domcontentloaded")
    assert page.locator('#baseline-start').is_disabled()
    page.locator('#baseline-panel summary').first.click()
    page.wait_for_function("!document.getElementById('baseline-start').disabled")
    assert "cell C" in page.locator('#baseline-mapping').inner_text()
    assert "historical optimization" in page.locator('#baseline-panel').inner_text()
    assert page.locator('#baseline-trials').input_value() == '1000'
    page.select_option('#baseline-trials','10');page.click('#baseline-start')
    page.locator('#baseline-results').wait_for(state='visible',timeout=30000)
    assert page.locator('#baseline-table tr').count() == 6
    assert page.locator('#baseline-charts svg').count() == 5
    assert "1 starts per arm/trial" in page.locator('#baseline-result-note').inner_text()
    original_id=page.locator('#baseline-result-note').inner_text().split(' · ')[0]
    page.select_option('#baseline-period','confirmation')
    assert "Fixed 2R" in page.locator('#baseline-table').inner_text()
    export=page.locator('#baseline-export').get_attribute('href')
    data=page.request.get(urljoin(url,export)).json()
    assert data['request']['trials'] == 10
    assert data['parity']['reference_cell'] == 'C'
    page.reload(wait_until='domcontentloaded');page.locator('#baseline-panel summary').first.click()
    page.locator('#baseline-results').wait_for(state='visible',timeout=30000)
    assert original_id in page.locator('#baseline-result-note').inner_text()
    page.select_option('#baseline-trials','custom');page.fill('#baseline-custom','10');page.fill('#baseline-seed','123')
    page.click('#baseline-start');page.locator('#baseline-results').wait_for(state='visible',timeout=30000)
    assert original_id not in page.locator('#baseline-result-note').inner_text()
    page.locator('#baseline-comparison').scroll_into_view_if_needed()
    page.screenshot(path='/private/tmp/baseline-desktop.png')
    page.set_viewport_size({'width':390,'height':844})
    assert not page.evaluate('document.documentElement.scrollWidth > window.innerWidth')
    page.locator('#baseline-charts').scroll_into_view_if_needed()
    page.screenshot(path='/private/tmp/baseline-mobile.png')
    assert not errors
    assert page.locator('.shell-nav a').all_text_contents() == ['Setups','Simulate','Research','Automation','Settings']


def test_browser_cancel_duplicate_missing_coverage_and_restart(served_baseline,monkeypatch):
    from src.baseline.engine import BaselineCancelled
    page,url=served_baseline
    entered,release=threading.Event(),threading.Event()
    real=baseline_manager._engine
    def paused(*args,**kwargs):
        entered.set(); assert release.wait(10)
        if kwargs['cancel'](): raise BaselineCancelled()
        return real(*args,**kwargs)
    monkeypatch.setattr(baseline_manager,'_engine',paused)
    page.goto(url);page.locator('#baseline-panel summary').first.click()
    page.wait_for_function("!document.getElementById('baseline-start').disabled")
    page.select_option('#baseline-trials','10');page.click('#baseline-start')
    try:
        assert entered.wait(5)
        base=page.locator('#baseline-export').get_attribute('href')
        # Endpoint path from observed page URL; identical active request deduplicates.
        api=urljoin(url,'/api'+page.url.split(page.url.split('/automation')[0])[-1]+'/baseline')
        info=page.request.get(api+'/options').json()
        body={'source_digest':info['source_digest'],'trials':10,'seed':20261009}
        duplicate=page.request.post(api+'/run',data=body)
        assert duplicate.status == 202
        assert page.request.post(api+'/run',data={**body,'seed':3}).status == 409
        page.click('#baseline-cancel')
    finally: release.set()
    page.wait_for_function("document.getElementById('baseline-status').textContent.includes('CANCELLED')")
    assert page.locator('#baseline-results').is_hidden()
    assert page.request.get(api+'/result').status == 404
    monkeypatch.setattr(baseline_manager,'_engine',real)
    # Explicit unsupported exit diagnostics and missing-data states are rendered.
    page.route('**/baseline/run',lambda route:route.fulfill(status=400,content_type='application/json',body='{"error":"Unsupported exit policy parameters"}'))
    page.click('#baseline-start');page.wait_for_function("document.getElementById('baseline-status').textContent.includes('Unsupported exit')")
    page.unroute('**/baseline/run')
    page.route('**/baseline/options',lambda route:route.fulfill(status=400,content_type='application/json',body='{"error":"Canonical bars missing; Windows coverage prerequisite"}'))
    page.reload();page.locator('#baseline-panel summary').first.click()
    page.wait_for_function("document.getElementById('baseline-status').textContent.includes('Canonical bars missing')")
    assert page.locator('#baseline-start').is_disabled()
    page.unroute('**/baseline/options')
    with baseline_manager._lock:
        baseline_manager._result=None; baseline_manager._state={'status':'IDLE','message':'Ready','progress_pct':0}
    page.reload();page.locator('#baseline-panel summary').first.click()
    page.wait_for_function("!document.getElementById('baseline-start').disabled")
    assert page.locator('#baseline-results').is_hidden()
