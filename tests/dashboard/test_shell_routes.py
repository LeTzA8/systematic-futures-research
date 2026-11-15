'''Route, template, and static-asset tests for the Stage 1 dashboard shell.'''

from pathlib import Path

import re

import pytest

from src.dashboard.app import app


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as test_client:
        yield test_client


def test_classic_route_preserves_complete_dashboard(client) -> None:
    # Stage 7: `/classic` is retired with 410 Gone.
    classic = client.get('/classic', follow_redirects=False)

    assert classic.status_code == 410
    assert b'Legacy Dashboard Retired' in classic.data
    assert b'/static/js/dashboard.js' not in classic.data


def test_root_goes_to_setups_and_the_overview_is_a_hidden_legacy_page(client) -> None:
    root = client.get('/')
    assert root.status_code == 302 and root.headers['Location'] == '/strategies/setups'      # one hop, no chain

    overview = client.get('/overview')
    assert overview.status_code == 200
    assert b"id='overview-page'" in overview.data
    assert b'/static/js/dashboard.js' not in overview.data
    assert overview.data != client.get('/classic').data


@pytest.mark.parametrize(
    ('path', 'title', 'page_marker', 'stylesheet', 'module'),
    (
        ('/overview', 'Overview', "id='overview-page'", '/static/css/status.css', '/static/js/pages/overview.js'),
        ('/system', 'System', "id='system-page'", '/static/css/status.css', '/static/js/pages/system.js'),
        ('/setups', 'Setups', "id='setups-workspace'", '/static/css/setups.css', '/static/js/pages/setups/detail.js'),
        ('/explorer', 'Explorer', "id='explorer-page'", '/static/css/explorer.css', '/static/js/pages/explorer/index.js'),
    ),
)
def test_migrated_shell_destinations_render_real_pages(
    client, path, title, page_marker, stylesheet, module,
) -> None:
    response = client.get(path)

    assert response.status_code == 200
    assert title.encode() in response.data
    assert page_marker.encode() in response.data
    assert b'Migration in progress' not in response.data
    assert b'/static/css/shell.css' in response.data
    assert b'/static/js/shell.js' in response.data
    assert stylesheet.encode() in response.data
    assert module.encode() in response.data
    assert b'/static/js/pages/placeholder.js' not in response.data
    assert b'/static/js/dashboard.js' not in response.data
    assert b'/classic' not in response.data
    assert b'data-job-indicator' in response.data


def test_primary_navigation_links_are_valid(client) -> None:
    response = client.get('/research/v2')
    for path in ('/strategies/setups', '/simulate', '/research', '/automation', '/settings'):
        assert f"href='{path}'".encode() in response.data
        assert client.get(path, follow_redirects=True).status_code == 200
    # The retired destinations are no longer in the primary navigation (their routes remain, hidden).
    import re

    nav = response.data.split(b"<nav class='shell-nav'", 1)[1].split(b'</nav>', 1)[0]
    assert re.findall(rb"href='([^']+)'", nav) == [b'/strategies/setups', b'/simulate', b'/research', b'/automation', b'/settings']


@pytest.mark.parametrize(
    'asset',
    (
        '/static/css/dashboard.css',
        '/static/css/shell.css',
        '/static/js/shell.js',
        '/static/js/core/api.js',
        '/static/js/core/format.js',
        '/static/js/core/url.js',
        '/static/js/core/context.js',
        '/static/js/core/jobs.js',
        '/static/js/core/population.js',
        '/static/js/core/status-view.js',
        '/static/css/status.css',
        '/static/js/pages/overview.js',
        '/static/js/pages/system.js',
        '/static/js/pages/execution.js',
        '/static/css/execution.css',
        '/static/css/setups.css',
        '/static/js/pages/setups/shared.js',
        '/static/js/pages/setups/navigator.js',
        '/static/js/pages/setups/charts.js',
        '/static/js/pages/setups/review.js',
        '/static/js/pages/setups/detail.js',
        '/static/css/explorer.css',
        '/static/js/pages/explorer/filters.js',
        '/static/js/pages/explorer/results.js',
        '/static/js/pages/explorer/population.js',
        '/static/js/pages/explorer/index.js',
        '/static/css/research.css',
        '/static/js/pages/research-common.js',
        '/static/js/pages/research-index.js',
        '/static/js/pages/research-new.js',
        '/static/js/pages/research-run.js',
        '/static/js/pages/research-walkforward.js',
    ),
)
def test_shell_assets_load(client, asset) -> None:
    assert client.get(asset).status_code == 200


@pytest.mark.parametrize(('module', 'root_attribute'), (
    ('overview.js', 'data-overview-page'),
    ('system.js', 'data-system-page'),
))
def test_page_entry_guards_its_root_element(module, root_attribute) -> None:
    source = (ROOT / 'src/dashboard/static/js/pages' / module).read_text(encoding='utf-8')
    assert root_attribute in source
    assert 'if (root)' in source


def test_execution_route_renders_functional_page(client) -> None:
    response = client.get('/execution')

    assert response.status_code == 200
    assert b'Execution Cost Analysis' in response.data
    assert b'id=\'exec-scope\'' in response.data
    assert b'id=\'exec-candidate-run\'' in response.data
    assert b'id=\'exec-scenarios-table\'' in response.data
    assert b'id=\'exec-batch-table\'' in response.data
    assert b'/static/js/pages/execution.js' in response.data
    assert b'/static/css/execution.css' in response.data
    assert b'/static/js/dashboard.js' not in response.data
    assert b'Migration in progress' not in response.data


def test_execution_module_uses_catalogues_url_state_and_stale_guards() -> None:
    source = (ROOT / 'src/dashboard/static/js/pages/execution.js').read_text(encoding='utf-8')

    assert '/api/replay/fee-profiles' in source
    assert '/api/replay/slippage-profiles' in source
    assert 'parseDashboardContext' in source
    assert 'writeQuery' in source
    assert 'AbortController' in source
    assert 'version !== state.analysisVersion' in source
    assert 'version !== state.batchVersion' in source
    assert 'version !== state.candidateVersion' in source
    assert not re.search(r'CR-[0-9a-f]{12}', source)
    assert "params.set('target_r'" in source
    assert "params.set('target_r', controls.target.value)" in source


def test_legacy_dashboard_files_are_deleted() -> None:
    assert not (ROOT / 'src/dashboard/static/js/dashboard.js').exists()
    assert not (ROOT / 'src/dashboard/templates/index.html').exists()


@pytest.mark.parametrize(
    'endpoint',
    (
        '/api/research/v2/status',
        '/api/research/combinations/status',
        '/api/research/stability/status',
        '/api/research/walkforward/status',
        '/api/replay/managed-results/status',
    ),
)
def test_job_indicator_status_endpoints_are_available(client, endpoint) -> None:
    response = client.get(endpoint)
    assert response.status_code == 200
    payload = response.get_json()
    assert 'status' in payload
    assert payload['job_state'] in {'idle', 'running', 'cancelling', 'failed', 'complete', 'cancelled'}
    assert isinstance(payload['cancelling'], bool)


def test_shell_job_table_matches_the_server_job_definitions() -> None:
    import re

    from src.dashboard.system_status import JOB_DEFINITIONS

    source = (ROOT / 'src/dashboard/static/js/core/jobs.js').read_text(encoding='utf-8')
    block = source.split('STATUS_ENDPOINTS = Object.freeze([', 1)[1].split(']);', 1)[0]
    rows = re.findall(
        r"\{ kind: '(\w+)', label: '([^']+)', title: '([^']+)', href: '([^']+)', endpoint: '([^']+)' \}", block,
    )
    assert [dict(zip(('kind', 'label', 'title', 'href', 'endpoint'), row)) for row in rows] == [
        dict(definition) for definition in JOB_DEFINITIONS
    ]
