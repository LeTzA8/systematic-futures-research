"""Route, template and source contracts for the Stage 4 Candidate Workspace."""

from __future__ import annotations

from pathlib import Path

import re

import pytest

from src.dashboard.app import CANDIDATE_TABS, app


ROOT = Path(__file__).resolve().parents[2]
PAGES = ROOT / "src/dashboard/static/js/pages"
RUN_ID = "CR-example"
CANDIDATE_ID = "C-example"
BASE = f"/research/runs/{RUN_ID}/candidates/{CANDIDATE_ID}"
TAB_MARKERS = {
    "summary": (b"summary-metrics-table", b"summary-predicate-table", b"summary-interpretation-warning"),
    "population": (b"population-period", b"population-browse", b"population-explorer", b"population-table"),
    "stability": (b"stability-annual-table", b"stability-rolling-table", b"stability-chart", b"stability-cards"),
    "execution": (b"cand-exec-period", b"cand-exec-budget", b"cand-exec-fee-profile", b"cand-exec-penalty-profile", b"exec-scenarios-table", b"exec-ticks-tbody", b"exec-transitions-tbody"),
    "paths": (b"paths-starts-buttons", b"paths-period", b"paths-chart", b"paths-distribution", b"paths-table", b"paths-dependence"),
}
SUPPORT = {
    "summary": ("supported", "supported"),
    "population": ("supported", "unsupported"),
    "stability": ("unsupported", "unsupported"),
    "execution": ("unsupported", "unsupported"),
    "paths": ("supported", "supported"),
}


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_candidate_base_route_redirects_to_summary_and_keeps_query(client) -> None:
    plain = client.get(BASE)
    assert plain.status_code == 302
    assert plain.headers["Location"].endswith(f"{BASE}/summary")

    with_lens = client.get(f"{BASE}?direction=reverse&be=1.0")
    assert with_lens.status_code == 302
    assert with_lens.headers["Location"].endswith(f"{BASE}/summary?direction=reverse&be=1.0")


@pytest.mark.parametrize("tab", [tab["key"] for tab in CANDIDATE_TABS])
def test_candidate_tabs_render_in_shared_shell(client, tab) -> None:
    response = client.get(f"{BASE}/{tab}")
    assert response.status_code == 200
    html = response.data
    assert f"js/pages/candidate/{tab}.js".encode() in html
    assert b"/static/css/candidate.css" in html and b"/static/css/research.css" in html
    assert b"data-job-indicator" in html
    assert b"/static/js/dashboard.js" not in html
    for marker in TAB_MARKERS[tab]:
        assert marker in html, (tab, marker)
    # Shared context header, lens bar, headline strip and tab navigation.
    for shared in (b"candidate-rule", b"candidate-run-context", b"candidate-provenance", b"candidate-direction",
                   b"candidate-break-even", b"candidate-headline-discovery-exp", b"candidate-headline-confirmation-n",
                   b"candidate-lens-notice", b"original-direction discovery selection"):
        assert shared in html, (tab, shared)


@pytest.mark.parametrize("tab", [tab["key"] for tab in CANDIDATE_TABS])
def test_breadcrumb_identity_and_lens_support_attributes(client, tab) -> None:
    html = client.get(f"{BASE}/{tab}").get_data(as_text=True)
    label = next(item["label"] for item in CANDIDATE_TABS if item["key"] == tab)
    assert f"data-run-id='{RUN_ID}'" in html and f"data-candidate-id='{CANDIDATE_ID}'" in html
    assert "href='/research/legacy'" in html and f"href='/research/runs/{RUN_ID}'" in html
    assert f"Candidate {CANDIDATE_ID}" in html
    assert f"<span aria-current='page'>{label}</span>" in html
    direction, break_even = SUPPORT[tab]
    assert f"data-lens-direction='{direction}'" in html
    assert f"data-lens-break-even='{break_even}'" in html


def test_tab_links_preserve_only_the_lens(client) -> None:
    html = client.get(f"{BASE}/paths?direction=reverse&be=1.0&period=discovery&horizon=50").get_data(as_text=True)
    for tab in SUPPORT:
        assert f"href='{BASE}/{tab}?direction=reverse&amp;be=1.0'" in html, tab
    assert "period=discovery" not in html.split("candidate-tabs")[1].split("</nav>")[0]


def test_tab_links_drop_malformed_lens_values(client) -> None:
    html = client.get(f"{BASE}/summary?direction=sideways&be=abc").get_data(as_text=True)
    assert f"href='{BASE}/paths'" in html


def test_unknown_candidate_tab_is_404(client) -> None:
    assert client.get(f"{BASE}/overview").status_code == 404


@pytest.mark.parametrize(
    "asset",
    [
        "/static/css/candidate.css",
        "/static/js/core/population.js",
        "/static/js/pages/execution-render.js",
        *[f"/static/js/pages/candidate/{name}.js" for name in ("shared", "summary", "population", "stability", "execution", "paths")],
    ],
)
def test_candidate_assets_load(client, asset) -> None:
    assert client.get(asset).status_code == 200


def test_execution_page_and_candidate_tab_share_result_markup(client) -> None:
    stage2 = client.get("/execution").get_data(as_text=True)
    workspace = client.get(f"{BASE}/execution").get_data(as_text=True)
    for element in ("exec-candidate-card", "exec-cand-1t-exp", "exec-cand-8t-exp", "exec-kpi-expectancy",
                    "exec-detail-metrics", "exec-scenarios-tbody", "exec-ticks-tbody", "exec-transitions-tbody"):
        assert f"id='{element}'" in stage2 and f"id='{element}'" in workspace, element
    assert "id='exec-batch-table'" in stage2 and "id='exec-batch-table'" not in workspace
    assert "id='exec-candidate-run'" not in workspace and "id='exec-scope'" not in workspace


def test_candidate_modules_are_self_contained_and_guarded() -> None:
    shared = (PAGES / "candidate/shared.js").read_text(encoding="utf-8")
    assert "document.querySelector('[data-candidate-page]')" in shared
    assert "if (!page) return null;" in shared
    assert "AbortController" in shared and "version !== internal.lensVersion" in shared
    assert "writeQuery" in shared and "readQuery" in shared
    assert "breakEvenOptions" in shared
    for name in ("summary", "population", "stability", "execution", "paths"):
        source = (PAGES / f"candidate/{name}.js").read_text(encoding="utf-8")
        assert "startCandidateWorkspace" in source, name
        assert not re.search(r"CR-[0-9a-f]{12}", source), name
        assert "window.combo" not in source and "dashboard.js" not in source, name
        assert len(source.splitlines()) < 700, name
    for name in ("population", "execution", "paths"):
        source = (PAGES / f"candidate/{name}.js").read_text(encoding="utf-8")
        assert "AbortController" in source and "version !== state.version" in source, name
        assert "'confirmation'" in source, name


def test_candidate_tabs_use_real_backends_and_declared_lenses() -> None:
    read = lambda name: (PAGES / f"candidate/{name}.js").read_text(encoding="utf-8")  # noqa: E731
    assert "/population?" in read("population")
    assert "params.set('break_even_trigger_r'" not in read("population")  # the slice cannot apply BE
    assert "/api/execution-cost-analysis?" in read("execution")
    # No target is sent: the API locks candidate analysis to the run target.
    assert "target_r:" not in read("execution") and "params.set('target_r'" not in read("execution")
    assert "/start-paths?" in read("paths") and "break_even_trigger_r" in read("paths")
    assert "/api/research/stability/runs" in read("stability")
    assert "/api/research/stability/run'" not in read("stability")  # never launches an audit


def test_stage2_execution_module_uses_shared_renderers() -> None:
    source = (PAGES / "execution.js").read_text(encoding="utf-8")
    assert "from './execution-render.js'" in source
    assert "function renderAnalysis" not in source
    render = (PAGES / "execution-render.js").read_text(encoding="utf-8")
    for name in ("renderCandidateCard", "renderSummary", "renderScenarios", "renderDiagnostics", "renderAnalysis"):
        assert f"export function {name}" in render


def test_research_run_rows_open_the_candidate_workspace() -> None:
    source = (PAGES / "research-run.js").read_text(encoding="utf-8")
    assert "'Open Candidate'" in source
    assert "candidateWorkspaceHref" in source
    assert "/classic#combo-section" not in source
    assert "/classic#slice=" not in source
    assert "buildExplorerHref" in source
    assert "source_candidate" in source and "unmanaged_warning" in source
    assert "/execution?scope=candidate" not in source


def test_candidate_population_handoffs_use_stage5_routes() -> None:
    core = (ROOT / "src/dashboard/static/js/core/population.js").read_text(encoding="utf-8")
    for export in (
        "encodeBase64UrlJson", "decodeBase64UrlJson", "canonicalPopulationState",
        "encodePopulationState", "decodePopulationState", "buildExplorerHref",
        "buildSetupsHref", "buildSetupHref",
    ):
        assert f"export function {export}" in core
    assert "/explorer?state=" in core and "/setups?population=" in core

    shared = (PAGES / "candidate/shared.js").read_text(encoding="utf-8")
    assert "buildExplorerHref" in shared and "buildSetupsHref" in shared and "buildSetupHref" in shared
    assert "/classic" not in shared
    population = (PAGES / "candidate/population.js").read_text(encoding="utf-8")
    assert "setupsHref(population)" in population and "explorerHref(population)" in population
    assert "sourceCandidate" in population and "unmanagedWarning" in population


def test_candidate_workspace_features_are_modular_and_classic_decommissioned() -> None:
    assert not (ROOT / "src/dashboard/static/js/dashboard.js").exists()
    for tab in ("summary", "population", "stability", "execution", "paths"):
        tab_js = PAGES / f"candidate/{tab}.js"
        assert tab_js.exists(), f"Candidate tab {tab}.js missing"
