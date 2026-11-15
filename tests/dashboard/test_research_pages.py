"""Route and source contracts for the Stage 3 Research workspace."""

from pathlib import Path

import pytest

from src.dashboard.app import app


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as test_client:
        yield test_client


@pytest.mark.parametrize(
    ('path', 'marker', 'module'),
    (
        ('/research/legacy', b'Research Runs', b'research-index.js'),
        ('/research/new', b'Configure Combination Research', b'research-new.js'),
        ('/research/runs/CR-example', b'CR-example', b'research-run.js'),
        ('/research/walkforward', b'Walk-Forward Research', b'research-walkforward.js'),
    ),
)
def test_research_pages_render_in_shared_shell(client, path, marker, module) -> None:
    response = client.get(path)

    assert response.status_code == 200
    assert marker in response.data
    assert module in response.data
    assert b'/static/css/research.css' in response.data
    assert b'data-job-indicator' in response.data
    assert b'/classic#combo-section' not in response.data


def test_research_navigation_is_complete(client) -> None:
    response = client.get('/research/new')
    for path in ('/research/legacy', '/research/new', '/research/walkforward'):
        assert path.encode() in response.data


def test_new_experiment_contains_real_supported_configuration(client) -> None:
    response = client.get('/research/new')
    for control in (
        b'research-dataset', b'research-target', b'research-discovery-end',
        b'research-max-depth', b'research-min-total', b'research-min-decided',
        b'research-min-retained', b'research-top-k', b'research-backend',
        b'research-force', b'research-estimate', b'research-run',
    ):
        assert control in response.data


def test_run_page_contains_candidate_lenses_details_and_stability(client) -> None:
    response = client.get('/research/runs/CR-example')
    for marker in (
        b'research-view-buttons', b'research-direction-buttons', b'research-break-even',
        b'research-candidate-table', b'research-run-details', b'research-stability-run',
    ):
        assert marker in response.data


def test_research_modules_use_shared_context_and_real_apis() -> None:
    pages = ROOT / 'src/dashboard/static/js/pages'
    run_source = (pages / 'research-run.js').read_text(encoding='utf-8')
    new_source = (pages / 'research-new.js').read_text(encoding='utf-8')
    common_source = (pages / 'research-common.js').read_text(encoding='utf-8')

    assert 'parseDashboardContext' in run_source
    assert 'writeQuery' in run_source
    assert '/api/research/combinations/runs/' in run_source
    assert '/api/research/combinations/estimate' in new_source
    assert '/api/research/combinations/run' in new_source
    assert '/api/research/combinations/cancel' in new_source
    assert 'estimated_remaining_seconds' in common_source
    assert 'research-progress-bar' in common_source


def test_classic_route_is_retired_and_research_workspace_active(client) -> None:
    response = client.get('/classic')
    assert response.status_code == 410
    assert b'Legacy Dashboard Retired' in response.data

    research = client.get('/research', follow_redirects=True)
    assert research.status_code == 200
    assert b'research-run' in research.data or b'Research' in research.data
