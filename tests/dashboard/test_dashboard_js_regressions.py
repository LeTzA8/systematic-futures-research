'''Focused regressions for dashboard script integrity following classic decommission.'''

from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
STATIC_JS = ROOT / 'src' / 'dashboard' / 'static' / 'js'
DASHBOARD_JS = STATIC_JS / 'dashboard.js'


def test_classic_dashboard_js_is_decommissioned() -> None:
    """dashboard.js must no longer exist."""
    assert not DASHBOARD_JS.exists()


def test_modern_scripts_use_correct_pareto_candidates_field() -> None:
    sources = '\n'.join(
        (STATIC_JS / 'pages' / name).read_text(encoding='utf-8')
        for name in ('overview.js', 'research-index.js', 'research-new.js')
    )
    assert 'pareto_candidates' in sources
    assert 'pareto_count' not in sources


def test_modern_setup_controls_use_declared_setup_state() -> None:
    detail = (STATIC_JS / 'pages' / 'setups' / 'detail.js').read_text(encoding='utf-8')
    assert 'state.setup?.setup_id' in detail or 'state.setup' in detail


def test_fetch_json_labels_string_bodies_as_json() -> None:
    '''A string body sent without a Content-Type is text/plain, and Flask's get_json(silent=True) then ignores it: the
    Research page's settings were silently replaced by the server defaults. fetchJson must label JSON bodies as JSON.'''
    source = (STATIC_JS / 'core' / 'api.js').read_text(encoding='utf-8')
    assert "typeof init.body === 'string'" in source
    assert "headers.set('Content-Type', 'application/json')" in source
    assert "!headers.has('Content-Type')" in source          # an explicit Content-Type is never overridden
