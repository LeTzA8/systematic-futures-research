"""Synthetic browser tests for controlled exits and unchanged six-cell panel."""
import threading
from urllib.parse import urljoin
import pytest
from playwright.sync_api import sync_playwright
from werkzeug.serving import make_server
import src.dashboard.app as dashboard
from src.baseline.runner import exit_diagnostic_manager as manager, baseline_manager
from tests.automation.test_exit_diagnostic import diagnostic_source


@pytest.fixture
def served_diagnostic(world,monkeypatch):
    req,_=diagnostic_source(world)
    monkeypatch.setattr(dashboard,"_db_con",world["con"])
    server=make_server("127.0.0.1",0,dashboard.app,threaded=True)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    with sync_playwright() as p:
        browser=p.chromium.launch(channel="chrome",headless=True)
        page=browser.new_page(viewport={"width":1440,"height":1000})
        try:
            yield page,f"http://127.0.0.1:{server.server_port}/automation/runs/{req.run_id}/results/{req.result_id}"
        finally:
            for m in (manager,baseline_manager):
                if m.is_running(): m.cancel_run()
                if m._thread: m._thread.join(10)
                assert not m.is_running()
                with m._lock:
                    m._state={"status":"IDLE","message":"Ready","progress_pct":0}
                    m._result=None
            browser.close();server.shutdown();thread.join(5)


def open_panel(page,url):
    page.goto(url,wait_until="domcontentloaded")
    page.locator('#exit-diagnostic-panel summary').first.click()
    page.wait_for_function("!document.getElementById('exit-diagnostic-start').disabled")


def test_nine_cells_differences_charts_period_export_refresh_mobile_and_baseline(served_diagnostic):
    page,url=served_diagnostic
    errors=[];page.on("pageerror",lambda e:errors.append(str(e)))
    open_panel(page,url)
    assert "B − A isolates target choice" in page.locator('#exit-diagnostic-panel').inner_text()
    assert "Managed 3R / original" in page.locator('#exit-diagnostic-mapping').inner_text()
    page.select_option('#exit-diagnostic-trials','10');page.click('#exit-diagnostic-start')
    page.locator('#exit-diagnostic-results').wait_for(state='visible',timeout=30000)
    assert page.locator('#exit-diagnostic-table tr').count() == 9
    assert page.locator('#exit-diagnostic-charts svg').count() == 9
    assert page.locator('#exit-diagnostic-charts').evaluate('(el) => getComputedStyle(el).display') == 'grid'
    assert 'management effect' in page.locator('#exit-diagnostic-comparisons').inner_text()
    assert 'AMBIGUOUS' in page.locator('#exit-diagnostic-comparisons').inner_text()
    export=page.locator('#exit-diagnostic-export').get_attribute('href')
    report=page.request.get(urljoin(url,export)).json()
    assert report['request']['trials'] == 10 and len(report['periods']['discovery']['exits']) == 3
    page.select_option('#exit-diagnostic-period','confirmation')
    assert 'Fixed 3R' in page.locator('#exit-diagnostic-table').inner_text()
    study=report['study_id']
    open_panel(page,url)
    page.locator('#exit-diagnostic-results').wait_for(state='visible',timeout=30000)
    assert study in page.locator('#exit-diagnostic-result-note').inner_text()
    page.select_option('#exit-diagnostic-trials','10');page.fill('#exit-diagnostic-seed','123');page.click('#exit-diagnostic-start')
    page.wait_for_function("oldStudy => document.getElementById('exit-diagnostic-result-note').textContent.startsWith('EXIT-') && !document.getElementById('exit-diagnostic-results').hidden && !document.getElementById('exit-diagnostic-result-note').textContent.includes(oldStudy)",arg=study)
    page.locator('#exit-diagnostic-comparison').scroll_into_view_if_needed()
    page.screenshot(path='/private/tmp/exit-diagnostic-desktop.png')
    page.set_viewport_size({'width':390,'height':844})
    assert not page.evaluate('document.documentElement.scrollWidth > window.innerWidth')
    page.locator('#exit-diagnostic-form').scroll_into_view_if_needed()
    page.screenshot(path='/private/tmp/exit-diagnostic-mobile.png')
    page.locator('#baseline-panel summary').first.click()
    page.wait_for_function("!document.getElementById('baseline-start').disabled")
    page.select_option('#baseline-trials','10');page.click('#baseline-start')
    page.locator('#baseline-results').wait_for(state='visible',timeout=30000)
    assert page.locator('#baseline-table tr').count() == 6
    assert page.locator('#baseline-charts svg').count() == 5
    assert page.locator('#exit-diagnostic-table tr').count() == 9
    assert page.locator('.shell-nav a').all_text_contents() == ['Setups','Simulate','Research','Automation','Settings']
    assert not errors


def test_cancel_duplicate_failure_and_source_switch(served_diagnostic,monkeypatch,world):
    from src.baseline.engine import BaselineCancelled
    page,url=served_diagnostic
    entered,release=threading.Event(),threading.Event()
    real=manager._engine
    def paused(*args,**kwargs):
        entered.set();assert release.wait(10)
        if kwargs['cancel']():raise BaselineCancelled()
        return real(*args,**kwargs)
    monkeypatch.setattr(manager,'_engine',paused)
    open_panel(page,url)
    # Derive endpoint from the actual observed workspace URL.
    api=urljoin(url,'/api/automation'+url.split('/automation',1)[1]+'/exit-diagnostic')
    info=page.request.get(api+'/options').json()
    body={'source_digest':info['source_digest'],'trials':10,'seed':20261009}
    page.select_option('#exit-diagnostic-trials','10');page.click('#exit-diagnostic-start')
    try:
        assert entered.wait(5)
        assert page.request.post(api+'/run',data=body).status == 202
        assert page.request.post(api+'/run',data={**body,'seed':7}).status == 409
        page.click('#exit-diagnostic-cancel')
    finally:release.set()
    page.wait_for_function("document.getElementById('exit-diagnostic-status').textContent.includes('CANCELLED')")
    assert page.locator('#exit-diagnostic-results').is_hidden()
    assert page.request.get(api+'/result').status == 404
    monkeypatch.setattr(manager,'_engine',real)
    page.route('**/exit-diagnostic/run',lambda route:route.fulfill(status=400,content_type='application/json',body='{"error":"Stored source changed; reload"}'))
    page.click('#exit-diagnostic-start')
    page.wait_for_function("document.getElementById('exit-diagnostic-status').textContent.includes('Stored source changed')")
    page.unroute('**/exit-diagnostic/run')
    page.click('#exit-diagnostic-start');page.locator('#exit-diagnostic-results').wait_for(state='visible',timeout=30000)
    other,_=diagnostic_source(world,'reverse')
    other_url=urljoin(url,f'/automation/runs/{other.run_id}/results/{other.result_id}')
    open_panel(page,other_url)
    assert page.locator('#exit-diagnostic-results').is_hidden()
    assert 'Managed 3R / reverse' in page.locator('#exit-diagnostic-mapping').inner_text()
    assert page.request.get(urljoin(other_url,'/api/automation'+other_url.split('/automation',1)[1]+'/exit-diagnostic/result')).status == 404
