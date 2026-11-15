"""Stage 7: ``/classic`` is retired and only a narrow bookmark response remains.

The audit tests below classify every remaining reference to the classic dashboard. The
allow-list is deliberately small and explicit: the retirement route itself. Anything
else that mentions ``/classic`` is a normal-product dependency and fails the build.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import duckdb

import src.dashboard.app as dashboard_app

ROOT = Path(__file__).resolve().parents[2]
DASHBOARD = ROOT / "src" / "dashboard"
TEMPLATES = DASHBOARD / "templates"
STATIC = DASHBOARD / "static"
JS = STATIC / "js"

# The product is one pipeline plus Automation and Settings. Everything else is a hidden legacy page, reachable by direct URL only.
PRIMARY_NAV = [
    ("/strategies/setups", "Setups"),
    ("/simulate", "Simulate"),
    ("/research", "Research"),
    ("/automation", "Automation"),
    ("/settings", "Settings"),
]
RUN, CANDIDATE = "CR-audit", "C-audit"
CANDIDATE_BASE = f"/research/runs/{RUN}/candidates/{CANDIDATE}"
CANDIDATE_TABS = ("summary", "population", "stability", "execution", "paths")

PAGES = [
    "/overview", "/system", "/setups", "/explorer", "/research/v2", "/research/v2/new", "/research/legacy", "/research/new",
    "/research/walkforward", "/execution", "/strategies/setups", "/simulate", "/automation/runs", "/automation/new", "/settings",
    "/research/features",
    f"/research/runs/{RUN}", *(f"{CANDIDATE_BASE}/{tab}" for tab in CANDIDATE_TABS),
]


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    # Navigation rendering requires only opportunity existence, never production bars.
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE setups (setup_id VARCHAR)")
    con.execute("INSERT INTO setups VALUES ('SIG-20240102-0001')")
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    try:
        with dashboard_app.app.test_client() as test_client:
            yield test_client
    finally:
        con.close()


def _html(client, path: str) -> str:
    response = client.get(path)
    assert response.status_code == 200, path
    return response.get_data(as_text=True)


def _source(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _shell_nav(html: str) -> str:
    return re.search(r"<nav class='shell-nav'.*?</nav>", html, re.S).group(0)


# ---------------------------------------------------------------------------
# Narrow retirement response (brief items 21, 22)
# ---------------------------------------------------------------------------


def test_classic_returns_410_and_redirects_setup_id(client) -> None:
    response = client.get("/classic", follow_redirects=False)
    html = response.get_data(as_text=True)

    assert response.status_code == 410
    assert "Legacy Dashboard Retired" in html
    assert "dashboard.js" not in html
    # Old setup bookmarks arrive with a query string; the route redirects them to /setups/<id>.
    redir = client.get("/classic?setup_id=SIG-20240102-0001", follow_redirects=False)
    assert redir.status_code == 302
    assert "/setups/SIG-20240102-0001" in redir.headers["Location"]


def test_classic_files_are_deleted() -> None:
    assert not (TEMPLATES / "index.html").exists()
    assert not (JS / "dashboard.js").exists()


# ---------------------------------------------------------------------------
# Navigation and workflows contain no Classic (brief items 23-26, 29)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", PAGES)
def test_primary_navigation_lists_the_workflow_tabs_and_no_classic(client, path) -> None:  # 23
    nav = _shell_nav(_html(client, path))
    links = re.findall(r"<a href='([^']+)'[^>]*>([^<]+)</a>", nav)

    assert links == PRIMARY_NAV
    assert "classic" not in nav.lower()


@pytest.mark.parametrize(
    ("path", "current"),
    [("/strategies/setups", ["/strategies/setups"]), ("/setups", ["/strategies/setups"]), ("/simulate", ["/simulate"]),
     ("/research/v2", ["/research"]), ("/research/v2/new", ["/research"]), ("/research/legacy", ["/research"]),
     ("/research/new", ["/research"]), (f"{CANDIDATE_BASE}/paths", ["/research"]),
     ("/automation/runs", ["/automation"]), ("/automation/new", ["/automation"]),
    ("/settings", ["/settings"]), ("/system", ["/settings"]), ("/research/features", ["/strategies/setups"]),
     # Hidden legacy pages are not tabs: nothing is highlighted.
     ("/overview", []), ("/explorer", []), ("/execution", [])],
)
def test_navigation_marks_the_current_workspace(client, path, current) -> None:  # 23
    nav = _shell_nav(_html(client, path))
    marked = re.findall(r"<a href='([^']+)' aria-current='page'", nav)

    assert marked == current


@pytest.mark.parametrize("path", PAGES)
def test_no_rendered_page_links_to_classic(client, path) -> None:  # 24, 25, 26
    html = _html(client, path)

    assert "/classic" not in html
    assert "#slice=" not in html
    assert "dashboard.js" not in html


def test_overview_files_contain_no_classic_workflow_link(client) -> None:  # 24
    for path in ("pages/overview.js", "pages/system.js", "core/status-view.js", "core/jobs.js", "core/format.js", "shell.js"):
        assert "/classic" not in _source(JS / path), path
    for path in ("overview.html", "system.html", "base.html"):
        assert "classic" not in _source(TEMPLATES / path).lower(), path
    assert "classic" not in _source(STATIC / "css" / "status.css").lower()


def test_research_files_contain_no_classic_link(client) -> None:  # 25
    research_js = sorted(JS.glob("pages/research-*.js"))
    research_templates = sorted((TEMPLATES / "research").glob("*.html"))
    assert len(research_js) >= 5 and len(research_templates) >= 8
    for path in (*research_js, *research_templates):
        assert "/classic" not in _source(path), path


def test_candidate_workspace_files_contain_no_classic_link(client) -> None:  # 26
    candidate_js = sorted((JS / "pages" / "candidate").glob("*.js"))
    # summary, population, stability, execution, paths (+ paths-render, prop, prop-render, prop-format, prop-account-chart)
    # and the shared module.
    assert len(candidate_js) == 11
    for path in (*candidate_js, JS / "core" / "managed-results.js", JS / "core" / "population.js"):
        assert "/classic" not in _source(path), path
    for tab in CANDIDATE_TABS:
        html = _html(client, f"{CANDIDATE_BASE}/{tab}")
        assert "/classic" not in html
        assert "/research/runs/CR-audit" in html


def test_execution_setups_and_explorer_have_no_classic_link(client) -> None:  # 29
    for path in ("/execution", "/setups", f"/setups/SIG-20240102-0001", "/explorer"):
        assert "/classic" not in client.get(path).get_data(as_text=True), path
    for path in sorted((JS / "pages" / "setups").glob("*.js")) + sorted((JS / "pages" / "explorer").glob("*.js")):
        assert "/classic" not in _source(path), path
    assert "classic" not in _source(TEMPLATES / "execution.html").lower()
    assert "execution-classic-link" not in _source(STATIC / "css" / "execution.css")


def test_no_product_file_references_the_classic_route() -> None:  # 29
    """Every file that is not the classic implementation itself must be free of ``/classic``."""
    offenders = []
    for base, pattern in ((TEMPLATES, "**/*.html"), (JS, "**/*.js"), (STATIC / "css", "*.css")):
        for path in sorted(base.glob(pattern)):
            if "vendor" in path.parts:
                continue
            if "/classic" in _source(path):
                offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []

    app_source = _source(DASHBOARD / "app.py")
    # The only use of the path as a value is the route itself: nothing links or redirects to it.
    assert re.findall(r"['\"]/classic", app_source) == ["'/classic"]
    assert "@app.route('/classic')" in app_source
    assert "url_for('classic'" not in app_source and 'url_for("classic"' not in app_source
    assert "_render_migration_page" not in app_source and "classic_href" not in app_source


def test_the_migration_placeholder_is_gone() -> None:
    assert not (TEMPLATES / "migration_page.html").exists()
    assert not (JS / "pages" / "placeholder.js").exists()
    assert "migration" not in _source(STATIC / "css" / "shell.css").lower()


def test_documentation_describes_classic_as_retired() -> None:
    shell = _source(ROOT / "docs" / "dashboard_shell.md")
    readme = _source(ROOT / "README.md")

    assert "## Classic retirement" in shell
    assert "410 Gone" in shell
    assert "Hash-only `#slice=...` bookmarks are retired" in shell
    # The page map names the five workflow tabs and every hidden legacy page.
    for route in ("/", "/strategies/setups", "/simulate", "/settings", "/overview", "/explorer", "/execution", "/system", "/research/legacy"):
        assert f"`{route}`" in shell, route
    assert "`/automation/runs`" in shell
    assert "exactly **Setups, Simulate, Research, Automation, Settings**" in shell
    assert "http://127.0.0.1:5000`" in readme and "/system" in readme and "/simulate" in readme


# ---------------------------------------------------------------------------
# Cross-page navigation (brief items 27, 28, 30-37); end-to-end clicks live in the UI suite
# ---------------------------------------------------------------------------


def test_link_builders_target_canonical_setup_and_explorer_routes() -> None:  # 27, 28
    population = _source(JS / "core" / "population.js")
    paths = _source(JS / "pages" / "candidate" / "paths.js")
    paths_render = _source(JS / "pages" / "candidate" / "paths-render.js")
    explorer_rows = _source(JS / "pages" / "explorer" / "population.js")
    candidate_shared = _source(JS / "pages" / "candidate" / "shared.js")

    assert "`/setups/${encodeURIComponent(id)}`" in population  # a single setup
    assert "`/setups?population=${encodePopulationState(state)}`" in population  # browse a population
    assert "`/explorer?state=${encodePopulationState(state)}`" in population  # an editable Explorer copy
    # 27: Paths -> /setups/<id>. The shared table renderer asks its host for the link target, and the Candidate Workspace
    # host builds it with the population-carrying canonical setup link.
    assert "setupHref(setupId, populationFor())" in paths
    assert "setupHrefFor(p.first_setup_id)" in paths_render
    assert "setupHrefFor(p.last_setup_id)" in paths_render
    assert "link.href = buildSetupHref(row.setup_id, state)" in explorer_rows  # 28: Explorer row -> /setups/<id>
    assert "elements.browse.href = buildSetupsHref(state)" in explorer_rows  # Explorer -> Browse Setups
    assert "buildSetupHref(setupId" in candidate_shared


def test_overview_to_research_to_candidate_links_resolve(client) -> None:  # 30, 31, 32, 37
    legacy = _html(client, "/research/legacy")                  # legacy Combination Research keeps its own navigation
    assert "href='/research/new'" in legacy and "href='/research/legacy'" in legacy and "href='/research/v2'" in legacy

    run_page = _html(client, f"/research/runs/{RUN}")
    assert "research-run.js" in run_page
    summary = _html(client, f"{CANDIDATE_BASE}/summary")
    for tab in CANDIDATE_TABS:
        assert f"href='{CANDIDATE_BASE}/{tab}' data-candidate-tab-link='{tab}'" in summary
    assert "href='/research/runs/CR-audit' class='candidate-mono'" not in summary  # breadcrumb uses the run route
    assert f"id='candidate-breadcrumb-run' class='candidate-mono' href='/research/runs/{RUN}'" in summary
    # The bare candidate path lands on Summary, preserving any lens in the query string.
    redirect = client.get(f"{CANDIDATE_BASE}?direction=reverse", follow_redirects=False)
    assert redirect.status_code in (301, 302, 303, 307, 308)
    assert redirect.headers["Location"].endswith(f"{CANDIDATE_BASE}/summary?direction=reverse")


def test_candidate_lens_is_carried_between_tabs_including_execution(client) -> None:  # 37
    html = _html(client, f"{CANDIDATE_BASE}/paths?direction=reverse&be=1.0")
    assert f"href='{CANDIDATE_BASE}/execution?direction=reverse&amp;be=1.0'" in html or \
        f"href='{CANDIDATE_BASE}/execution?direction=reverse&be=1.0'" in html


def test_setup_explorer_and_candidate_population_link_back_to_each_other(client) -> None:  # 33, 34, 35, 36
    setup_page = _html(client, "/setups/SIG-20240102-0001")
    assert "id='setups-return-explorer'" in setup_page
    assert "explorerHref(population)" in _source(JS / "pages" / "setups" / "detail.js")  # 35

    population = _html(client, f"{CANDIDATE_BASE}/population")
    assert "id='population-explorer'" in population and "id='population-browse'" in population  # 36, 4
    assert "setupsHref(population)" in _source(JS / "pages" / "candidate" / "population.js")
    assert "explorerHref(population)" in _source(JS / "pages" / "candidate" / "population.js")


def test_legacy_deep_link_routes_forward_to_the_canonical_setup_page(client) -> None:  # 34, 35
    redirect = client.get("/setups?setup_id=SIG-20240102-0001&population=abc", follow_redirects=False)
    assert redirect.status_code in (301, 302, 303, 307, 308)
    assert redirect.headers["Location"] == "/setups/SIG-20240102-0001?population=abc"


def test_global_job_links_point_at_the_relevant_workspace(client) -> None:  # 38
    source = _source(JS / "shell.js")
    jobs = _source(JS / "core" / "jobs.js")

    assert "indicator.href = details.href" in source  # the indicator follows the running job
    assert "state.workspace_href || job.href" in jobs
    from src.dashboard.system_status import JOB_DEFINITIONS

    targets = {definition["kind"]: definition["href"] for definition in JOB_DEFINITIONS}
    assert targets == {
        "research_v2": "/research", "research": "/research/new", "stability": "/research/legacy",
        "walkforward": "/research/walkforward", "managed_replay": "/research/legacy",
        "fixed_r": "/explorer", "automation": "/automation", "replay_coverage": "/automation/new",
        "pipeline": "/automation/pipelines",
        "signal_validation": "/research/signal-validation",
        "baseline": "/automation",
        "exit_diagnostic": "/automation",
        "sensitivity": "/automation",
        "next_bar_be": "/automation",
        "nested_walkforward": "/research/walkforward-validation",
    }
    for href in set(targets.values()):
        assert client.get(href, follow_redirects=True).status_code == 200
