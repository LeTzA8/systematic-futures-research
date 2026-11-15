"""The product reads as one pipeline: SETUPS -> SIMULATE -> RESEARCH, plus SETTINGS.

HTTP tests cover the information architecture (navigation, redirects, hidden legacy routes, nothing legacy linked from the
normal flow). Browser tests walk the Setup -> Matches -> Opportunity -> back flow and the global Research job indicator on a
throwaway database.
"""

from __future__ import annotations

import re
import threading
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

import pytest
import duckdb

import src.dashboard.app as dashboard_app

PRIMARY = [
    ("/strategies/setups", "Setups"),
    ("/simulate", "Simulate"),
    ("/research", "Research"),
    ("/automation", "Automation"),
    ("/settings", "Settings"),
]
LEGACY_ROUTES = (
    "/overview", "/explorer", "/execution", "/system", "/research/legacy", "/research/new", "/research/walkforward",
    "/research/features", "/research/runs/CR-x", "/research/runs/CR-x/candidates/C-x/summary", "/setups",
)
# Pages of the normal flow: none of them may link a hidden legacy destination.
FLOW_PAGES = (
    "/strategies/setups",
    "/simulate",
    "/research/v2",
    "/research/v2/new",
    "/automation/runs",
    "/automation/new",
    "/settings",
)
HIDDEN_FROM_FLOW = ("/explorer", "/execution", "/overview", "/research/walkforward", "/research/legacy", "/research/new")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    con = duckdb.connect(":memory:")
    from src.replay.results import init_results_table
    init_results_table(con)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    try:
        with dashboard_app.app.test_client() as test_client:
            yield test_client
    finally:
        con.close()


def shell_nav(html: str) -> str:
    return re.search(r"<nav class='shell-nav'.*?</nav>", html, re.S).group(0)


# ---- navigation ------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", FLOW_PAGES + LEGACY_ROUTES[:-1])
def test_only_setups_simulate_research_settings_are_in_the_primary_navigation(client, path) -> None:
    response = client.get(path)
    assert response.status_code == 200, path
    links = re.findall(r"<a href='([^']+)'[^>]*>([^<]+)</a>", shell_nav(response.get_data(as_text=True)))
    assert links == PRIMARY


def test_the_brand_links_to_setups_not_the_overview(client) -> None:
    html = client.get("/simulate").get_data(as_text=True)
    assert re.search(r"<a class='shell-brand' href='/strategies/setups'", html)


def test_root_goes_straight_to_setups_with_one_redirect(client) -> None:
    response = client.get("/")
    assert response.status_code == 302 and response.headers["Location"] == "/strategies/setups"
    assert client.get(response.headers["Location"]).status_code == 200


def test_research_goes_to_the_current_research_landing_with_one_redirect(client) -> None:
    response = client.get("/research")
    assert response.status_code == 302 and response.headers["Location"] == "/research/v2"
    landing = client.get("/research/v2").get_data(as_text=True)
    assert "New Research" in landing and "id='research-v2-runs'" in landing


def test_research_navigation_includes_signal_validation_and_the_nested_walkforward_validation(client) -> None:
    for path, current in (("/research/v2", "Runs"), ("/research/v2/new", "New Research"), ("/research/v2/runs/RV2-x", "Runs"),
                          ("/research/v2/runs/RV2-x/results/r1", "Runs"), ("/research/signal-validation", "Signal Validation"),
                          ("/research/walkforward-validation", "Walk-Forward Validation")):
        html = client.get(path).get_data(as_text=True)
        nav = re.search(r"<nav class='research-nav'.*?</nav>", html, re.S).group(0)
        assert re.findall(r"<a href='([^']+)'[^>]*>([^<]+)</a>", nav) == [
            ("/research/v2", "Runs"), ("/research/v2/new", "New Research"), ("/research/signal-validation", "Signal Validation"),
            ("/research/walkforward-validation", "Walk-Forward Validation")]
        assert re.findall(r"aria-current='page'>([^<]+)<", nav) == [current], path
        # The legacy Combination Walk-Forward stays out of the navigation; the new tab is a different, modern study.
        for word in ("Combination", "Feature Dictionary", "New Experiment", "Prop Setup + Risk", "/research/walkforward\'"):
            assert word not in nav
        assert "/research/walkforward'" not in nav


def test_automation_goes_to_the_current_automation_landing_with_one_redirect(client) -> None:
    response = client.get("/automation")
    assert response.status_code == 302 and response.headers["Location"] == "/automation/runs"
    landing = client.get("/automation/runs").get_data(as_text=True)
    assert "New Automation" in landing and "id='automation-runs-page'" in landing


def test_automation_navigation_is_runs_new_automation_and_the_pipeline_with_no_new_top_level_tab(client) -> None:
    sub_nav = [("/automation/runs", "Runs"), ("/automation/new", "New Automation"), ("/automation/pipelines", "Research → Automation")]
    for path, current in (("/automation/runs", "Runs"), ("/automation/new", "New Automation"),
                          ("/automation/pipelines", "Research → Automation"), ("/automation/pipelines/new", "Research → Automation"),
                          ("/automation/pipelines/PIPE-none", "Research → Automation")):
        html = client.get(path).get_data(as_text=True)
        nav = re.search(r"<nav class='research-nav'.*?</nav>", html, re.S).group(0)
        assert re.findall(r"<a href='([^']+)'[^>]*>([^<]+)</a>", nav) == sub_nav
        assert re.findall(r"aria-current='page'>([^<]+)<", nav) == [current], path
        # The pipeline lives INSIDE Automation: the top-level navigation is still the same five items.
        top = re.search(r"<nav class='shell-nav'.*?</nav>", html, re.S).group(0)
        assert re.findall(r">([^<]+)</a>", top) == ["Setups", "Simulate", "Research", "Automation", "Settings"]


@pytest.mark.parametrize("path", FLOW_PAGES)
def test_the_normal_flow_never_links_a_hidden_legacy_page(client, path) -> None:
    html = client.get(path).get_data(as_text=True)
    hrefs = re.findall(r"href=['\"]([^'\"#?]+)", html)
    for hidden in HIDDEN_FROM_FLOW:
        assert hidden not in hrefs, (path, hidden)


@pytest.mark.parametrize("path", ("/strategies/setups", "/simulate", "/research/v2", "/research/v2/new", "/settings"))
def test_the_normal_flow_does_not_expose_implementation_history(client, path) -> None:
    html = client.get(path).get_data(as_text=True)
    visible = re.sub(r"<script.*?</script>|<style.*?</style>|<[^>]+>", " ", html, flags=re.S)
    for word in ("Combination", "Candidate", "Stage ", "Research V2", "V2 "):
        assert word not in visible, (path, word)


def test_every_hidden_legacy_route_is_still_reachable(client) -> None:
    for path in LEGACY_ROUTES:
        assert client.get(path).status_code == 200, path
    assert client.get("/classic").status_code == 410
    assert client.get("/strategies/setups/SD-0000000000000000/simulate").status_code == 302         # compatibility redirect


def test_the_feature_catalog_is_reachable_from_setups_not_from_navigation(client) -> None:
    setups = client.get("/strategies/setups").get_data(as_text=True)
    assert "href='/research/features'" in setups and "Feature Catalog" in setups
    catalog = client.get("/research/features").get_data(as_text=True)
    assert "Feature Catalog" in catalog and "Breadcrumb" in catalog and "href='/strategies/setups'" in catalog
    assert "Feature Dictionary" not in catalog


def test_hidden_legacy_pages_are_labelled_legacy_and_link_back_to_research(client) -> None:
    html = client.get("/research/legacy").get_data(as_text=True)
    assert "Legacy Combination Research" in html and "href='/research/v2'" in html and "href='/research/new'" in html


# ---- jobs ------------------------------------------------------------------------------------------------------------


def test_research_is_a_job_in_the_global_status_and_leads_the_list() -> None:
    from src.dashboard.system_status import JOB_DEFINITIONS

    assert JOB_DEFINITIONS[0] == {
        "kind": "research_v2", "label": "Research", "title": "Research", "href": "/research", "endpoint": "/api/research/v2/status",
    }
    assert [d["kind"] for d in JOB_DEFINITIONS] == ["research_v2", "research", "stability", "walkforward", "managed_replay", "fixed_r", "automation", "replay_coverage", "pipeline", "signal_validation", "baseline", "exit_diagnostic", "sensitivity", "next_bar_be", "nested_walkforward"]


def test_the_research_status_endpoint_uses_the_normalized_job_shape(client, monkeypatch) -> None:
    from src.research.research_v2_runner import RunState, run_manager

    monkeypatch.setattr(run_manager, "_state", RunState())
    monkeypatch.setattr(run_manager, "_cancel_flag", threading.Event())
    idle = client.get("/api/research/v2/status").get_json()
    assert idle["job_state"] == "idle" and idle["cancelling"] is False and idle["workspace_href"] == "/research"

    started = (datetime.now(timezone.utc) - timedelta(seconds=40)).isoformat()
    monkeypatch.setattr(run_manager, "_state", RunState(status="SCREENING", started_at=started, progress_pct=35.0, stage_label="Screening"))
    running = client.get("/api/research/v2/status").get_json()
    assert running["job_state"] == "running" and running["progress_pct"] == 35.0 and running["elapsed_seconds"] >= 40
    run_manager._cancel_flag.set()
    assert client.get("/api/research/v2/status").get_json()["job_state"] == "cancelling"
    assert client.get("/api/research/v2").get_json()["active_status"]["job_state"] == "cancelling"

    monkeypatch.setattr(run_manager, "_cancel_flag", threading.Event())
    monkeypatch.setattr(run_manager, "_state", RunState(status="COMPLETE", run_id="RV2-abc", runtime_seconds=5.0))
    assert client.get("/api/research/v2/status").get_json()["workspace_href"] == "/research/v2/runs/RV2-abc"


def test_the_system_snapshot_includes_the_research_job(client) -> None:
    data = client.get("/api/system/status?sections=jobs").get_json()
    kinds = [item["kind"] for item in data["jobs"]["managers"]]
    assert kinds[0] == "research_v2" and data["jobs"]["managers"][0]["title"] == "Research"
