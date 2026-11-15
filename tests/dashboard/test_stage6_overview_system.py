"""Stage 6: the Overview (``/``) and System (``/system``) pages and their read-only APIs.

Everything runs against the synthetic research database (tests/combination_fixtures.py),
never data/research.duckdb. Stored runs are produced by the real engines, so the counts
under test are the counts a user would see. A statement-level spy proves the status
endpoints never issue anything but reads.
"""

from __future__ import annotations

import threading
from datetime import datetime, timedelta, timezone

import duckdb
import pytest

import src.dashboard.app as dashboard_app
from src.dashboard import system_status
from src.dashboard.system_status import (
    JOB_DEFINITIONS,
    SYSTEM_SECTIONS,
    ReadOnlyViolation,
    StatusSnapshot,
    build_overview,
    build_system_status,
    job_status,
)
from src.automation.runner import AutomationRunState, automation_manager
from src.replay.managed_runner import ManagedReplayState, managed_replay_manager
from src.replay.fixed_r_runner import FixedRReplayState, fixed_r_replay_manager
from src.automation.coverage_build import CoverageBuildState, coverage_build_manager
from src.workflow.manager import pipeline_manager
from src.research.signal_validation.runner import study_manager
from src.baseline.runner import baseline_manager, exit_diagnostic_manager
from src.sensitivity.runner import sensitivity_manager, next_bar_be_manager
from src.nested_walkforward.runner import walkforward_validation_manager
from src.replay.results import init_managed_results_table
from src.research.combination_config import ENGINE_VERSION
from src.research.combination_runner import RunState, run_manager
from src.research.combination_search import SearchConfig, run_search
from src.research.combination_stability import (
    STABILITY_VERSION,
    StabilityConfig,
    StabilityRunState,
    run_stability_audit,
    stability_run_manager,
)
from src.research.combination_walkforward import (
    WF_VERSION,
    WalkForwardConfig,
    WalkForwardRunState,
    run_walkforward_research,
    walkforward_run_manager,
)
from src.research.research_v2_runner import RunState as ResearchRunState, run_manager as research_manager
from src.research.feature_schema import FEATURE_VERSION
from tests.combination_fixtures import build_combination_db, synthetic_combination_rows

REVIEW_DDL = (
    "CREATE TABLE IF NOT EXISTS setup_reviews (setup_id VARCHAR PRIMARY KEY, review_status VARCHAR NOT NULL, "
    "review_notes VARCHAR, reviewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
)
SMALL_SEARCH = SearchConfig(
    target_r=2.0, discovery_end="2018-12-31", max_depth=2, min_total=30, min_decided=30,
    min_retained_pct=1.0, top_k=5,
)

READ_ONLY_HEADS = ("select", "with", "show", "describe", "pragma database_size", "pragma database_list")


def _json(response):
    text = response.get_data(as_text=True)
    assert "NaN" not in text and "Infinity" not in text  # browsers reject non-standard JSON
    return response.get_json()


def _count(con, table: str) -> int:
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


@pytest.fixture(scope="module")
def seeded():
    """One synthetic database with a stored combination run, stability audit and walk-forward run."""
    rows = synthetic_combination_rows()
    con = build_combination_db(rows)
    con.execute(REVIEW_DDL)
    con.execute(
        "INSERT INTO setup_reviews (setup_id, review_status, review_notes) "
        "SELECT setup_id, 'Correct', 'ok' FROM setups ORDER BY setup_id LIMIT 3"
    )
    search = run_search(con, SMALL_SEARCH, persist=True)
    audit = run_stability_audit(
        con,
        StabilityConfig(source_run_id=search["run_id"], scope="confirmation", annual=True,
                        rolling_2y=True, rolling_3y=True, parent_comparison=True),
        persist=True,
    )
    walk = run_walkforward_research(
        con,
        WalkForwardConfig(target_r=2.0, start_test_year=2018, end_test_year=2019, min_training_years=2,
                          max_depth=2, min_total=30, min_decided=30, min_retained_pct=1.0, top_k=3),
        persist=True,
    )
    yield {
        "con": con, "rows": rows, "run_id": search["run_id"],
        "stability_run_id": audit["stability_run_id"], "wf_run_id": walk["wf_run_id"],
    }
    con.close()


def _client(monkeypatch, con):
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    return dashboard_app.app.test_client()


@pytest.fixture
def research_api(seeded, no_replay, monkeypatch):
    with _client(monkeypatch, seeded["con"]) as client:
        yield client, seeded


@pytest.fixture
def bare_api(combination_rows, combination_db, no_replay, monkeypatch):
    """A fresh synthetic database with no research runs, free to mutate."""
    con = combination_db(combination_rows)
    con.execute(REVIEW_DDL)
    with _client(monkeypatch, con) as client:
        yield client, con


@pytest.fixture(autouse=True)
def idle_job_managers(monkeypatch):
    """Every test starts from idle managers and a fresh cancel flag, restored afterwards."""
    monkeypatch.setattr(baseline_manager, "_state", {"status": "IDLE", "message": "Ready", "progress_pct": 0})
    monkeypatch.setattr(baseline_manager, "_cancel_flag", threading.Event())
    monkeypatch.setattr(exit_diagnostic_manager, "_state", {"status": "IDLE", "message": "Ready", "progress_pct": 0})
    monkeypatch.setattr(exit_diagnostic_manager, "_cancel_flag", threading.Event())
    monkeypatch.setattr(next_bar_be_manager, "_state", {"status": "IDLE", "message": "Ready", "progress_pct": 0})
    monkeypatch.setattr(next_bar_be_manager, "_cancel_flag", threading.Event())
    monkeypatch.setattr(sensitivity_manager, "_state", {"status": "IDLE", "message": "Ready", "progress_pct": 0})
    monkeypatch.setattr(sensitivity_manager, "_cancel_flag", threading.Event())
    monkeypatch.setattr(walkforward_validation_manager, "_state", {"status": "IDLE", "message": "Ready", "progress_pct": 0})
    monkeypatch.setattr(walkforward_validation_manager, "_cancel_flag", threading.Event())
    monkeypatch.setattr(study_manager, "_state", {"status": "IDLE", "message": "Ready", "progress_pct": 0})
    monkeypatch.setattr(study_manager, "_cancel_flag", threading.Event())
    monkeypatch.setattr(research_manager, "_state", ResearchRunState())
    monkeypatch.setattr(run_manager, "_state", RunState())
    monkeypatch.setattr(stability_run_manager, "_state", StabilityRunState())
    monkeypatch.setattr(walkforward_run_manager, "_state", WalkForwardRunState())
    monkeypatch.setattr(managed_replay_manager, "_state", ManagedReplayState())
    monkeypatch.setattr(fixed_r_replay_manager, "_state", FixedRReplayState())
    monkeypatch.setattr(automation_manager, "_state", AutomationRunState())
    monkeypatch.setattr(coverage_build_manager, "_state", CoverageBuildState())
    for manager in (research_manager, run_manager, stability_run_manager, walkforward_run_manager, managed_replay_manager,
                    fixed_r_replay_manager, automation_manager, coverage_build_manager):
        monkeypatch.setattr(manager, "_cancel_flag", threading.Event())


# ---------------------------------------------------------------------------
# Overview (brief items 1-9)
# ---------------------------------------------------------------------------


def test_overview_is_a_hidden_legacy_page_at_its_own_address(research_api) -> None:  # 1
    client, _ = research_api
    response = client.get("/overview")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "id='overview-page'" in html and "data-overview-page" in html
    assert "<title>Overview" in html
    assert "/static/js/pages/overview.js" in html and "/static/css/status.css" in html
    assert "/static/css/shell.css" in html and "data-job-indicator" in html
    for section in ("dataset", "activity", "actions", "recent_runs", "jobs", "health"):
        assert f"data-section='{section}'" in html


def test_root_no_longer_renders_the_classic_dashboard(research_api) -> None:  # 2
    client, _ = research_api
    root = client.get("/overview").get_data(as_text=True)
    classic_res = client.get("/classic")
    classic = classic_res.get_data(as_text=True)

    assert root != classic
    assert classic_res.status_code == 410
    assert "Legacy Dashboard Retired" in classic
    for marker in ("setup-select", "fixed-r-section", "combo-section", "execution-cost-section", "/static/js/dashboard.js"):
        assert marker not in root
        assert marker not in classic


def test_overview_dataset_summary_counts_are_queried_not_hardcoded(research_api) -> None:  # 3
    client, ctx = research_api
    con = ctx["con"]
    data = _json(client.get("/api/overview"))["dataset"]

    assert data["available"] is True
    assert data["setups"] == _count(con, "setups") == len(ctx["rows"])
    assert data["fixed_r_rows"] == _count(con, "fixed_r_results")
    assert data["fixed_r_targets"] == [2.0]
    assert data["managed_rows"] == 0  # the managed table was never created: a genuine zero
    assert data["combination_runs"] == _count(con, "combination_runs") == 1
    assert data["walkforward_runs"] == _count(con, "combination_walkforward_runs") == 1
    assert data["stability_runs"] == _count(con, "combination_stability_runs") == 1
    assert data["setups"] != 1234  # never a baked-in figure


def test_overview_reports_the_setup_date_range(research_api) -> None:  # 4
    client, ctx = research_api
    data = _json(client.get("/api/overview"))["dataset"]
    first, last = ctx["con"].execute("SELECT min(session_date), max(session_date) FROM setups").fetchone()

    assert data["first_session"] == first.isoformat()
    assert data["last_session"] == last.isoformat()


def test_overview_recent_runs_and_activity_link_to_real_workspaces(research_api) -> None:  # 5
    client, ctx = research_api
    data = _json(client.get("/api/overview"))
    runs = data["recent_runs"]["runs"]

    assert [run["run_id"] for run in runs] == [ctx["run_id"]]
    run = runs[0]
    assert run["href"] == f"/research/runs/{ctx['run_id']}"
    assert client.get(run["href"]).status_code == 200
    stored = ctx["con"].execute(
        "SELECT target_r, candidates_evaluated, eligible_candidates, pareto_candidates, discovery_end, confirmation_start "
        "FROM combination_runs WHERE run_id = ?", [ctx["run_id"]],
    ).fetchone()
    assert (run["target_r"], run["candidates_evaluated"], run["eligible_candidates"], run["pareto_candidates"]) == stored[:4]
    assert (run["discovery_end"], run["confirmation_start"]) == (stored[4].isoformat(), stored[5].isoformat())

    activity = data["activity"]
    assert activity["combination"]["latest"]["run_id"] == ctx["run_id"]
    assert activity["combination"]["latest"]["href"] == run["href"]
    assert activity["stability"]["latest"]["stability_run_id"] == ctx["stability_run_id"]
    assert activity["stability"]["latest"]["href"] == f"/research/runs/{ctx['run_id']}"
    assert activity["walkforward"]["latest"]["wf_run_id"] == ctx["wf_run_id"]
    assert activity["walkforward"]["latest"]["href"] == "/research/walkforward"
    assert client.get(activity["walkforward"]["latest"]["href"]).status_code == 200


def test_overview_recent_runs_are_newest_first_bounded_and_never_ranked() -> None:  # 5
    con = duckdb.connect(":memory:")
    from src.research.combination_store import init_combination_tables

    init_combination_tables(con)
    base = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for index in range(system_status.RECENT_RUN_LIMIT + 4):
        con.execute(
            "INSERT INTO combination_runs (run_id, created_at, engine_version, feature_version, target_r, "
            "execution_model_version, resolution, discovery_end, confirmation_start, max_depth, min_total, "
            "min_decided, min_retained_pct, top_k, candidates_evaluated, eligible_candidates, pareto_candidates) "
            "VALUES (?, ?, 'combination-v1', 'v2', 2.0, 'v1', '1m', DATE '2019-12-31', DATE '2020-01-01', 2, 30, 30, 1.0, 5, ?, ?, ?)",
            [f"CR-{index:02d}", base + timedelta(days=index), 1000 - index * 100, index, 100 - index],
        )
    runs = StatusSnapshot(con).section("recent_runs")["runs"]

    assert len(runs) == system_status.RECENT_RUN_LIMIT
    assert [run["run_id"] for run in runs] == [f"CR-{index:02d}" for index in range(11, 3, -1)]
    created = [run["created_at"] for run in runs]
    assert created == sorted(created, reverse=True)
    assert not any("rank" in key or "best" in key for key in runs[0])  # listed by time, never scored
    con.close()


@pytest.mark.parametrize(
    ("kind", "manager", "state"),
    (
        ("research", run_manager, lambda started: RunState(
            status="SEARCHING DEPTH 2", started_at=started, progress_pct=40.0, completed_work=400, total_work=1000,
            estimated_remaining_seconds=30.0, stage_label="Depth-2 combinations")),
        ("stability", stability_run_manager, lambda started: StabilityRunState(
            status="ROLLING", started_at=started, progress_pct=55.0, source_run_id="CR-source")),
        ("walkforward", walkforward_run_manager, lambda started: WalkForwardRunState(
            status="FOLD 1/2", started_at=started, progress_pct=25.0)),
        ("managed_replay", managed_replay_manager, lambda started: ManagedReplayState(
            status="RUNNING", started_at=started, job_id="MR-test", progress_pct=60.0, completed=600, total=1000,
            estimated_remaining_seconds=12.0)),
        ("research_v2", research_manager, lambda started: ResearchRunState(
            status="SCREENING", started_at=started, progress_pct=40.0, completed_work=400, total_work=1000)),
        ("fixed_r", fixed_r_replay_manager, lambda started: FixedRReplayState(
            status="RUNNING", started_at=started, job_id="FR-test", progress_pct=70.0, completed=700, total=1000,
            estimated_remaining_seconds=8.0)),
        ("automation", automation_manager, lambda started: AutomationRunState(
            status="DISCOVERY", started_at=started, run_id="AUT-test", progress_pct=45.0, completed_work=450, total_work=1000)),
        ("replay_coverage", coverage_build_manager, lambda started: CoverageBuildState(
            status="BUILDING", started_at=started, job_id="RC-test", progress_pct=50.0, completed_work=2, total_work=4, stage="building")),
        ("exit_diagnostic", exit_diagnostic_manager, lambda started: {"status": "ANALYZING", "started_at": started, "progress_pct": 37.0,
            "config": {"run_id": "AUT-src", "result_id": "AR-src", "trials": 10}}),
        ("next_bar_be", next_bar_be_manager, lambda started: {"status": "ANALYZING", "started_at": started, "progress_pct": 37.0,
            "config": {"run_id": "AUT-SOURCE", "result_id": "AR-SOURCE"}}),
        ("sensitivity", sensitivity_manager, lambda started: {"status": "ANALYZING", "started_at": started, "progress_pct": 37.0,
            "config": {"run_id": "AUT-src", "result_id": "AR-src", "trials": 10}}),
        ("nested_walkforward", walkforward_validation_manager, lambda started: {"status": "ANALYZING", "started_at": started, "progress_pct": 37.0,
            "message": "Fold 1/1"}),
        ("baseline", baseline_manager, lambda started: {"status": "ANALYZING", "started_at": started, "progress_pct": 37.0,
            "config": {"run_id": "AUT-src", "result_id": "AR-src", "trials": 10}}),
        ("signal_validation", study_manager, lambda started: {
            "status": "ANALYZING", "started_at": started, "progress_pct": 45.0, "message": "Measuring"}),
        ("pipeline", pipeline_manager, lambda started: {
            "status": "RUNNING", "started_at": started, "pipeline_id": "PIPE-test", "pipeline_status": "RESEARCH_RUNNING",
            "stage": "research", "stage_label": "Research", "progress_pct": 42.0, "message": "Screening"}),
    ),
)
def test_active_job_summary_covers_every_manager(research_api, monkeypatch, kind, manager, state) -> None:  # 6, 18
    client, _ = research_api
    started = (datetime.now(timezone.utc) - timedelta(seconds=90)).isoformat()
    monkeypatch.setattr(manager, "_state", state(started))

    jobs = _json(client.get("/api/system/status?sections=jobs"))["jobs"]
    entry = next(item for item in jobs["managers"] if item["kind"] == kind)

    assert jobs["running_count"] == 1
    assert entry["state"]["job_state"] == "running" and entry["state"]["cancelling"] is False
    assert entry["state"]["elapsed_seconds"] >= 90
    assert entry["state"]["progress_pct"] > 0
    assert [item["state"]["job_state"] for item in jobs["managers"] if item["kind"] != kind] == ["idle"] * (len(JOB_DEFINITIONS) - 1)
    # The endpoint the shell indicator and Overview poll carries the same normalized fields.
    polled = _json(client.get(entry["endpoint"]))
    assert polled["job_state"] == "running" and polled["elapsed_seconds"] >= 90

    # Cancellation requested: still running, but reported as cancelling.
    manager._cancel_flag.set()
    cancelling = _json(client.get(entry["endpoint"]))
    assert cancelling["job_state"] == "cancelling" and cancelling["cancelling"] is True
    assert _json(client.get("/api/system/status?sections=jobs"))["jobs"]["running_count"] == 1


@pytest.mark.parametrize(
    ("status", "expected"),
    (("IDLE", "idle"), ("COMPLETE", "complete"), ("FAILED", "failed"), ("CANCELLED", "cancelled")),
)
def test_job_states_are_normalized_for_every_manager(monkeypatch, status, expected) -> None:  # 18
    monkeypatch.setattr(research_manager, "_state", ResearchRunState(status=status, runtime_seconds=11.0, run_id="RV2-done" if status == "COMPLETE" else None))
    monkeypatch.setattr(run_manager, "_state", RunState(status=status, runtime_seconds=12.5, run_id="CR-done" if status == "COMPLETE" else None))
    monkeypatch.setattr(stability_run_manager, "_state", StabilityRunState(status=status, runtime_seconds=3.0, source_run_id="CR-src"))
    monkeypatch.setattr(walkforward_run_manager, "_state", WalkForwardRunState(status=status, runtime_seconds=7.0))
    monkeypatch.setattr(managed_replay_manager, "_state", ManagedReplayState(status=status, runtime_seconds=9.0))
    monkeypatch.setattr(fixed_r_replay_manager, "_state", FixedRReplayState(status=status, runtime_seconds=5.0))
    monkeypatch.setattr(automation_manager, "_state", AutomationRunState(
        status=status, runtime_seconds=21.0, run_id="AUT-done" if status == "COMPLETE" else None))
    monkeypatch.setattr(coverage_build_manager, "_state", CoverageBuildState(status=status, runtime_seconds=33.0, job_id="RC-done"))
    monkeypatch.setattr(baseline_manager, "_state", {"status": status, "runtime_seconds": 12.0,
        "config": {"run_id": "AUT-src", "result_id": "AR-src"}})
    monkeypatch.setattr(exit_diagnostic_manager, "_state", {"status": status, "runtime_seconds": 12.0,
        "config": {"run_id": "AUT-src", "result_id": "AR-src"}})
    monkeypatch.setattr(next_bar_be_manager, "_state", {"status": status, "runtime_seconds": 12.0,
        "config": {"run_id": "AUT-SOURCE", "result_id": "AR-SOURCE"}, "error": "synthetic failure" if status == "FAILED" else None})
    monkeypatch.setattr(sensitivity_manager, "_state", {"status": status, "runtime_seconds": 12.0,
        "config": {"run_id": "AUT-src", "result_id": "AR-src"}})
    monkeypatch.setattr(walkforward_validation_manager, "_state", {"status": status, "runtime_seconds": 12.0})
    monkeypatch.setattr(study_manager, "_state", {"status": status, "runtime_seconds": 12.0})
    monkeypatch.setattr(pipeline_manager, "_state", {"status": status, "runtime_seconds": 44.0, "pipeline_id": "PIPE-done" if status != "IDLE" else None})

    for definition in JOB_DEFINITIONS:
        state = job_status(definition["kind"])
        assert state["job_state"] == expected
        assert state["cancelling"] is False
        assert state["elapsed_seconds"] == (None if expected == "idle" else state["runtime_seconds"])
    # A finished search links to its run; a stability audit always to its source run.
    assert job_status("research_v2")["workspace_href"] == ("/research/v2/runs/RV2-done" if status == "COMPLETE" else "/research")
    expected_research = "/research/runs/CR-done" if status == "COMPLETE" else "/research/new"
    assert job_status("research")["workspace_href"] == expected_research
    assert job_status("stability")["workspace_href"] == "/research/runs/CR-src"
    assert job_status("walkforward")["workspace_href"] == "/research/walkforward"
    assert job_status("managed_replay")["workspace_href"] == "/research/legacy"
    assert job_status("fixed_r")["workspace_href"] == "/explorer"
    assert job_status("automation")["workspace_href"] == ("/automation/runs/AUT-done" if status == "COMPLETE" else "/automation")
    assert job_status("baseline")["workspace_href"] == "/automation/runs/AUT-src/results/AR-src#baseline-comparison"
    assert job_status("replay_coverage")["workspace_href"] == "/automation/new"      # a build is not an Automation run: no run page
    assert job_status("pipeline")["workspace_href"] == ("/automation/pipelines" if status == "IDLE" else "/automation/pipelines/PIPE-done")


def test_overview_quick_links_never_include_classic(research_api) -> None:  # 7
    client, _ = research_api
    html = client.get("/overview").get_data(as_text=True)
    actions = html.split("data-section='actions'", 1)[1].split("</nav>", 1)[0]

    for href in ("/strategies/setups", "/simulate", "/research", "/settings"):
        assert f"href='{href}'" in actions
    for label in ("Setups", "Simulate", "Research", "Settings"):
        assert label in actions
    assert "/explorer" not in actions and "/execution" not in actions
    assert "classic" not in html.lower()


def test_overview_survives_an_unavailable_metric_without_showing_zero(monkeypatch) -> None:  # 9
    """No fixed-R table and unreadable bars: the page still serves what it can, and says why."""
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE setups AS SELECT 'S1' AS setup_id, DATE '2024-01-02' AS session_date UNION ALL "
                "SELECT 'S2', DATE '2024-02-03'")
    # Fails when the aggregate evaluates the column, as unreadable Parquet would.
    con.execute("CREATE VIEW bars_1m AS SELECT error('bars unreadable') AS ts_event, 'ES' AS instrument")
    with _client(monkeypatch, con) as client:
        response = client.get("/api/overview")
        data = _json(response)

    assert response.status_code == 200
    dataset = data["dataset"]
    assert dataset["setups"] == 2 and (dataset["first_session"], dataset["last_session"]) == ("2024-01-02", "2024-02-03")
    assert dataset["fixed_r_rows"] is None and dataset["fixed_r_targets"] is None  # unavailable, not zero
    assert dataset["managed_rows"] == 0 and dataset["combination_runs"] == 0  # never created: genuinely zero
    checks = {check["id"]: check for check in data["health"]["checks"]}
    assert checks["fixed_r"]["status"] == "error" and checks["fixed_r"]["state_label"] == "Missing"
    assert checks["bars"]["status"] == "unavailable" and "bars unreadable" in checks["bars"]["detail"]
    assert checks["setups"]["status"] in ("ok", "warning")  # unaffected by the unreadable bars
    assert data["health"]["status"] == "error"
    con.close()


def test_overview_returns_a_json_error_when_the_database_cannot_be_opened(monkeypatch) -> None:
    def refuse():
        raise RuntimeError("database is locked by another process")

    monkeypatch.setattr(dashboard_app, "get_db", refuse)
    with dashboard_app.app.test_client() as client:
        for url in ("/api/overview", "/api/system/status"):
            response = client.get(url)
            assert response.status_code == 503
            assert "locked by another process" in response.get_json()["error"]
        # The pages themselves are static shells and still render; the error appears in place.
        assert client.get("/overview").status_code == 200 and client.get("/system").status_code == 200
        # Job state is in memory and needs no database.
        assert client.get("/api/system/status?sections=jobs").status_code == 200


# ---------------------------------------------------------------------------
# System (brief items 10-20)
# ---------------------------------------------------------------------------


def test_system_page_is_a_real_page(research_api) -> None:  # 10
    client, _ = research_api
    response = client.get("/system")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "data-system-page" in html and "<title>System" in html
    assert "/static/js/pages/system.js" in html and "/static/css/status.css" in html
    assert "Migration in progress" not in html and "placeholder.js" not in html
    for panel in ("health", "database", "datasets", "derived", "replay", "research", "versions", "jobs", "diagnostics"):
        assert f"id='system-{panel}'" in html
    assert "classic" not in html.lower() and "data-job-indicator" in html
    for asset in ("/static/js/pages/system.js", "/static/js/pages/overview.js", "/static/js/core/status-view.js",
                  "/static/css/status.css", "/static/js/core/format.js", "/static/js/core/jobs.js"):
        assert client.get(asset).status_code == 200, asset


def test_system_status_schema(research_api) -> None:  # 11
    client, _ = research_api
    data = _json(client.get("/api/system/status"))

    assert set(data) == {"generated_at", "status", *SYSTEM_SECTIONS}
    assert data["status"] in ("ok", "warning", "error")
    assert set(data["datasets"]) == {"setups", "bars_1m", "bars_1s"}
    assert set(data["derived"]) == {"setup_features"}
    assert set(data["replay"]) == {"fixed_r", "reverse", "slipped", "managed"}
    assert set(data["research"]) == {"combination", "stability", "walkforward", "reviews"}
    assert isinstance(data["warnings"], list) and isinstance(data["versions"]["items"], list)
    assert [item["kind"] for item in data["jobs"]["managers"]] == [item["kind"] for item in JOB_DEFINITIONS]
    assert {check["id"] for check in data["health"]["checks"]} == {
        "database", "setups", "bars", "fixed_r", "features", "managed",
    }
    # Every section reports whether it could be read.
    for group in ("datasets", "derived", "replay", "research"):
        assert all("available" in section for section in data[group].values())


def test_system_status_sections_filter_and_validation(research_api) -> None:
    client, _ = research_api
    only = _json(client.get("/api/system/status?sections=versions,warnings"))
    assert set(only) == {"generated_at", "status", "versions", "warnings"}

    bad = client.get("/api/system/status?sections=jobs,nonsense")
    assert bad.status_code == 400
    assert "nonsense" in bad.get_json()["error"] and bad.get_json()["sections"] == list(SYSTEM_SECTIONS)


def test_system_database_health(research_api) -> None:  # 12
    client, _ = research_api
    database = _json(client.get("/api/system/status"))["database"]

    assert database["available"] is True and database["connected"] is True
    assert database["type"] == "DuckDB" and database["engine_version"] == duckdb.__version__
    assert database["in_memory"] is True and database["file_name"] is None and database["size_bytes"] is None
    assert database["latency_ms"] >= 0 and datetime.fromisoformat(database["checked_at"])
    objects = {item["name"]: item for item in database["objects"]}
    assert objects["setups"]["present"] and objects["setups"]["required"] and objects["setups"]["rows"] > 0
    assert objects["combination_runs"]["rows"] == 1
    assert objects["managed_fixed_r_results"]["present"] is False and objects["managed_fixed_r_results"]["required"] is False
    assert objects["bars_1m"]["present"] and objects["bars_1m"]["required"]
    # The synthetic bar view cannot be aggregated; that makes the section unavailable, not the page.
    assert _json(client.get("/api/system/status"))["datasets"]["bars_1m"]["available"] is False


def test_system_reports_a_file_database_by_name_only(tmp_path, combination_rows, monkeypatch) -> None:  # 12
    path = tmp_path / "private-dir" / "research.duckdb"
    path.parent.mkdir()
    con = build_combination_db(combination_rows, con=duckdb.connect(str(path)))
    con.execute(REVIEW_DDL)
    with _client(monkeypatch, con) as client:
        response = client.get("/api/system/status")
    database = response.get_json()["database"]

    assert database["file_name"] == "research.duckdb" and database["in_memory"] is False
    assert database["size_bytes"] == path.stat().st_size > 0
    # A fresh file keeps its data in the write-ahead log until a checkpoint, so only the types are fixed.
    assert isinstance(database["wal_bytes"], int) and database["wal_bytes"] >= 0
    assert isinstance(database["used_bytes"], int) and isinstance(database["free_bytes"], int)
    assert "private-dir" not in response.get_data(as_text=True)  # no local directory is exposed
    con.close()


def test_system_setup_counts_and_range(research_api) -> None:  # 13
    client, ctx = research_api
    setups = _json(client.get("/api/system/status"))["datasets"]["setups"]
    first, last = ctx["con"].execute("SELECT min(session_date), max(session_date) FROM setups").fetchone()
    by_instrument = dict(ctx["con"].execute("SELECT instrument, count(*) FROM setups GROUP BY 1").fetchall())

    assert setups["rows"] == len(ctx["rows"])
    assert (setups["first_session"], setups["last_session"]) == (first.isoformat(), last.isoformat())
    assert {item["instrument"]: item["rows"] for item in setups["by_instrument"]} == by_instrument
    assert setups["signal_versions"] == [] and setups["dataset_versions"] == []  # synthetic data records none


def test_system_fixed_r_coverage(research_api) -> None:  # 14
    client, ctx = research_api
    fixed = _json(client.get("/api/system/status"))["replay"]["fixed_r"]
    total = _count(ctx["con"], "setups")

    assert fixed["present"] and fixed["rows"] == total and fixed["unmatched_rows"] == 0
    assert fixed["available_targets"] == [2.0]
    assert fixed["execution_model_versions"] == ["v1"] and fixed["resolutions"] == ["1m"]
    (config,) = fixed["configurations"]
    assert config["target_r"] == 2.0 and config["rows"] == config["matched_setups"] == total
    assert config["coverage_pct"] == 100.0 and config["complete"] is True


def test_system_flags_partial_and_stale_fixed_r_coverage(bare_api) -> None:  # 14, 19
    client, con = bare_api
    total = _count(con, "setups")
    con.execute("DELETE FROM fixed_r_results WHERE setup_id IN (SELECT setup_id FROM setups ORDER BY setup_id LIMIT 10)")
    con.execute(
        "INSERT INTO fixed_r_results (setup_id, policy_name, target_r, execution_model_version, resolution, side, "
        "instrument, signal_entry_reference, order_creation_ts, structural_stop_price, outcome, effective_target_r, bars_examined) "
        "VALUES ('GHOST-1', 'FixedR', 2.0, 'v1', '1m', 'buy', 'NQ', 100.0, TIMESTAMPTZ '2020-01-02 15:00:00+00', 95.0, 'WIN', 2.0, 5)"
    )
    data = _json(client.get("/api/system/status"))

    (config,) = data["replay"]["fixed_r"]["configurations"]
    assert config["matched_setups"] == total - 10 and config["complete"] is False
    assert config["coverage_pct"] == pytest.approx((total - 10) / total * 100)
    assert data["replay"]["fixed_r"]["unmatched_rows"] == 1
    titles = {item["title"] for item in data["warnings"] if item["check"] == "fixed_r"}
    assert titles == {"Partial coverage", "Stale results"}
    check = next(item for item in data["health"]["checks"] if item["id"] == "fixed_r")
    assert check["status"] == "warning" and check["state_label"] in titles
    assert data["status"] in ("warning", "error")


def _insert_managed(con, *, direction: str, trigger: float, limit: int | None = None, target: float = 2.0) -> None:
    init_managed_results_table(con)
    source = "setups ORDER BY setup_id" + (f" LIMIT {limit}" if limit else "")
    con.execute(
        "INSERT INTO managed_fixed_r_results (setup_id, policy_name, target_r, direction_mode, break_even_trigger_r, "
        "execution_model_version, resolution, side, instrument, signal_entry_reference, order_creation_ts, "
        "structural_stop_price, outcome, bars_examined) "
        f"SELECT setup_id, 'FixedR', ?, ?, ?, 'v1', '1m', side, instrument, 100.0, order_creation_ts, 95.0, 'WIN', 5 FROM {source}",
        [target, direction, trigger],
    )


def test_system_managed_result_coverage(bare_api) -> None:  # 15
    client, con = bare_api
    total = _count(con, "setups")
    before = _json(client.get("/api/system/status"))["replay"]["managed"]
    assert before["present"] is False and before["rows"] == 0 and before["configurations"] == []

    _insert_managed(con, direction="original", trigger=1.0)
    _insert_managed(con, direction="reverse", trigger=0.5, limit=25)
    data = _json(client.get("/api/system/status"))
    managed = data["replay"]["managed"]

    assert managed["present"] and managed["rows"] == total + 25
    by_key = {(c["direction_mode"], c["break_even_trigger_r"]): c for c in managed["configurations"]}
    assert by_key[("original", 1.0)]["complete"] is True and by_key[("original", 1.0)]["coverage_pct"] == 100.0
    assert by_key[("reverse", 0.5)]["complete"] is False and by_key[("reverse", 0.5)]["matched_setups"] == 25
    assert (managed["complete_configurations"], managed["incomplete_configurations"]) == (1, 1)
    warning = next(item for item in data["warnings"] if item["check"] == "managed")
    assert warning["level"] == "warning" and warning["title"] == "Incomplete cache"
    # The overview counts managed rows without judging them.
    assert _json(client.get("/api/overview"))["dataset"]["managed_rows"] == total + 25


def test_system_research_store_counts(research_api) -> None:  # 16
    client, ctx = research_api
    con = ctx["con"]
    research = _json(client.get("/api/system/status"))["research"]

    combination = research["combination"]
    assert combination["runs"] == 1 and combination["results"] == _count(con, "combination_results") > 0
    assert combination["predicates"] == _count(con, "combination_predicates")
    assert combination["latest"]["run_id"] == ctx["run_id"]
    stability = research["stability"]
    assert stability["runs"] == 1 and stability["candidates"] == _count(con, "combination_stability_summary")
    assert stability["yearly_rows"] == _count(con, "combination_stability_yearly")
    assert stability["rolling_rows"] == _count(con, "combination_stability_rolling")
    assert stability["latest"]["source_run_id"] == ctx["run_id"]
    walkforward = research["walkforward"]
    assert walkforward["runs"] == 1 and walkforward["results"] == _count(con, "combination_walkforward_results")
    assert walkforward["latest"]["wf_run_id"] == ctx["wf_run_id"]
    assert research["reviews"]["rows"] == 3 and research["reviews"]["by_status"] == [{"status": "Correct", "rows": 3}]
    assert research["combination"]["present"] and research["stability"]["present"]


def test_stores_that_were_never_created_hold_zero_runs(bare_api) -> None:  # 16
    client, _ = bare_api
    research = _json(client.get("/api/system/status"))["research"]

    for key in ("combination", "stability", "walkforward"):
        assert research[key]["present"] is False and research[key]["runs"] == 0 and research[key]["latest"] is None
    assert _json(client.get("/api/overview"))["recent_runs"]["runs"] == []


def test_system_versions_compare_code_with_stored_values(research_api) -> None:  # 17
    client, _ = research_api
    versions = {item["key"]: item for item in _json(client.get("/api/system/status"))["versions"]["items"]}

    assert versions["setup_features"] == {
        "key": "setup_features", "label": "Setup features", "code": FEATURE_VERSION,
        "stored": [FEATURE_VERSION], "state": "match",
    }
    assert (versions["combination_engine"]["code"], versions["combination_engine"]["stored"]) == (ENGINE_VERSION, [ENGINE_VERSION])
    assert (versions["stability"]["code"], versions["stability"]["stored"]) == (STABILITY_VERSION, [STABILITY_VERSION])
    assert (versions["walkforward"]["code"], versions["walkforward"]["stored"]) == (WF_VERSION, [WF_VERSION])
    assert versions["execution_model"]["stored"] == ["v1"]
    # Versions that are not recorded are said so, never invented.
    for key in ("signal", "dataset"):
        assert versions[key]["stored"] == [] and versions[key]["state"] == "not_recorded"


def test_system_versions_flag_a_mismatch(bare_api) -> None:  # 17, 19
    client, con = bare_api
    con.execute("UPDATE setup_features SET feature_version = 'v0'")
    data = _json(client.get("/api/system/status"))

    item = next(item for item in data["versions"]["items"] if item["key"] == "setup_features")
    assert item["state"] == "mismatch" and item["stored"] == ["v0"] and item["code"] == FEATURE_VERSION
    warning = next(item for item in data["warnings"] if item["check"] == "features")
    assert warning["title"] == "Outdated" and "v0" in warning["detail"] and FEATURE_VERSION in warning["detail"]


def test_system_jobs_report_every_manager_and_failures_become_warnings(research_api, monkeypatch) -> None:  # 18, 19
    client, _ = research_api
    monkeypatch.setattr(stability_run_manager, "_state", StabilityRunState(
        status="FAILED", error="source run vanished", source_run_id="CR-gone", runtime_seconds=1.5))
    data = _json(client.get("/api/system/status"))

    states = {item["kind"]: item["state"]["job_state"] for item in data["jobs"]["managers"]}
    assert states == {"next_bar_be": "idle", "nested_walkforward": "idle", "sensitivity": "idle", "exit_diagnostic": "idle", "baseline": "idle", "research_v2": "idle", "research": "idle", "stability": "failed", "walkforward": "idle", "managed_replay": "idle", "fixed_r": "idle", "automation": "idle", "replay_coverage": "idle", "pipeline": "idle", "signal_validation": "idle"}
    assert data["jobs"]["running_count"] == 0
    failed = next(item for item in data["warnings"] if item["check"] == "jobs")
    assert failed["level"] == "warning" and "source run vanished" in failed["detail"]


def test_system_warnings_distinguish_expected_conditions_from_problems(bare_api) -> None:  # 19
    client, con = bare_api
    data = _json(client.get("/api/system/status"))
    by_title = {item["title"]: item for item in data["warnings"]}

    # Optional stores that were simply never generated are not errors.
    assert not any(item["check"] == "managed" for item in data["warnings"])  # expected: generated on demand
    # Unreadable bar metadata is a warning about the read, not a crash of the page.
    assert by_title["Unavailable"]["level"] == "warning" and by_title["Unavailable"]["check"] == "bars"
    assert all(item["level"] in ("error", "warning", "info") for item in data["warnings"])
    assert [item["level"] for item in data["warnings"]] == sorted(
        (item["level"] for item in data["warnings"]), key=("error", "warning", "info").index
    )
    # The overall status follows the worst notable finding.
    assert data["status"] == "warning"
    checks = {check["id"]: check for check in data["health"]["checks"]}
    assert checks["managed"]["status"] == "info"
    assert checks["managed"]["state_label"] == "None generated"


def _replace_bars(con, *, one_minute: str, one_second: str | None, instruments=("ES", "NQ")) -> None:
    """Swap the tripwire bar views for tiny tables with controlled coverage."""
    for name, start in (("bars_1m", one_minute), ("bars_1s", one_second)):
        con.execute(f"DROP VIEW IF EXISTS {name}")
        if start is None:
            continue
        con.execute(f"CREATE TABLE {name} (ts_event TIMESTAMPTZ, instrument VARCHAR)")
        for instrument in instruments:
            con.execute(
                f"INSERT INTO {name} VALUES (TIMESTAMPTZ '{start} 00:00:00+00', ?), (TIMESTAMPTZ '2019-12-31 21:00:00+00', ?)",
                [instrument, instrument],
            )


def test_system_reports_shorter_1s_history_as_information(bare_api) -> None:  # 19
    client, con = bare_api
    _replace_bars(con, one_minute="2015-12-31", one_second="2018-06-01")
    predating = con.execute("SELECT count(*) FROM setups WHERE order_creation_ts < TIMESTAMPTZ '2018-06-01 00:00:00+00'").fetchone()[0]
    data = _json(client.get("/api/system/status"))

    note = next(item for item in data["warnings"] if item["title"] == "1s history starts later than 1m")
    assert note["level"] == "info" and note["check"] == "bars"
    assert f"{predating:,} of {_count(con, 'setups'):,} setups predate it" in note["detail"] and "expected" in note["detail"]
    bars = next(check for check in data["health"]["checks"] if check["id"] == "bars")
    assert bars["status"] == "ok" and bars["state_label"] == "Available"  # a note, not a state change
    assert bars["note"] == note["detail"]
    assert data["datasets"]["bars_1m"]["instruments"][0]["instrument"] == "ES"
    assert data["datasets"]["bars_1s"]["first_ts"].startswith("2018-06-01")


def test_system_flags_a_missing_instrument_and_a_missing_1s_view(bare_api) -> None:  # 19
    client, con = bare_api
    _replace_bars(con, one_minute="2015-12-31", one_second=None, instruments=("NQ",))
    data = _json(client.get("/api/system/status"))

    titles = {item["title"]: item for item in data["warnings"] if item["check"] == "bars"}
    assert titles["Instruments incomplete"]["level"] == "warning" and "ES, NQ" in titles["Instruments incomplete"]["detail"]
    assert titles["1s bars not present"]["level"] == "info"
    assert data["datasets"]["bars_1s"]["available"] is False and data["datasets"]["bars_1s"]["reason"] == "missing"


def test_system_flags_features_built_for_a_different_setup_set(bare_api) -> None:  # 19
    client, con = bare_api
    total = _count(con, "setups")
    con.execute(
        "INSERT INTO setup_features_build (feature_version, built_at, canonical_setups, feature_rows) "
        "VALUES (?, TIMESTAMPTZ '2026-01-01 00:00:00+00', ?, ?)",
        [FEATURE_VERSION, total - 5, total - 5],
    )
    data = _json(client.get("/api/system/status"))

    titles = {item["title"] for item in data["warnings"] if item["check"] == "features"}
    assert "Built for different setups" in titles
    build = data["derived"]["setup_features"]["build"]
    assert build["canonical_setups"] == total - 5 and build["built_at"].startswith("2026-01-01")


def test_system_status_is_json_safe_and_fast_enough_for_page_load(research_api) -> None:
    client, _ = research_api
    import time

    started = time.perf_counter()
    for _ in range(3):
        assert client.get("/api/overview").status_code == 200
        assert client.get("/api/system/status").status_code == 200
    assert (time.perf_counter() - started) / 6 < 1.0


# ---------------------------------------------------------------------------
# Read-only guarantees (brief item 20)
# ---------------------------------------------------------------------------


class _StatementSpy:
    """A connection wrapper recording every statement and refusing anything that is not a read."""

    def __init__(self, con) -> None:
        self._con = con
        self.statements: list[str] = []

    def execute(self, sql, parameters=None):
        text = " ".join(str(sql).split()).lower()
        self.statements.append(text)
        assert text.startswith(READ_ONLY_HEADS), f"status request issued a non-read statement: {text[:120]}"
        return self._con.execute(sql) if parameters is None else self._con.execute(sql, parameters)

    def __getattr__(self, name):
        return getattr(self._con, name)


def _fingerprint(con):
    relations = sorted(con.execute("SELECT table_name, table_type FROM information_schema.tables").fetchall())
    counts = {name: _count(con, name) for name, kind in relations if kind == "BASE TABLE"}
    return relations, counts


def test_status_endpoints_never_write(research_api, monkeypatch) -> None:  # 20
    client, ctx = research_api
    spy = _StatementSpy(ctx["con"])
    before = _fingerprint(ctx["con"])
    monkeypatch.setattr(dashboard_app, "get_db", lambda: spy)

    for url in ("/api/overview", "/api/system/status", "/api/system/status?sections=database,replay,research"):
        assert client.get(url).status_code == 200
    assert client.get("/overview").status_code == 200 and client.get("/system").status_code == 200

    assert spy.statements, "the endpoints should have queried the database"
    assert _fingerprint(ctx["con"]) == before


def test_status_endpoints_do_not_create_missing_stores(bare_api, monkeypatch) -> None:  # 20
    """The Research APIs create tables on first call; the status APIs must not."""
    client, con = bare_api
    spy = _StatementSpy(con)
    monkeypatch.setattr(dashboard_app, "get_db", lambda: spy)
    created = {"combination_runs", "combination_results", "combination_stability_runs", "combination_walkforward_runs",
               "managed_fixed_r_results"}
    assert created.isdisjoint(name for (name,) in con.execute("SHOW TABLES").fetchall())

    for url in ("/api/overview", "/api/system/status"):
        assert client.get(url).status_code == 200
    assert created.isdisjoint(name for (name,) in con.execute("SHOW TABLES").fetchall())


@pytest.mark.parametrize(
    ("raw", "expected"),
    (
        ("IO Error: Cannot open file C:\\Users\\someone\\data\\bars\\1m\\bars.parquet: not found", "IO Error: Cannot open file bars.parquet: not found"),
        ("No files found that match the pattern '/home/me/project/data/bars/1s/**/*.parquet'", "No files found that match the pattern '*.parquet'"),
        ("Binder Error: column read/write/delete not found", "Binder Error: column read/write/delete not found"),
        ("Referenced column \"instrument\" not found in FROM clause!", "Referenced column \"instrument\" not found in FROM clause!"),
    ),
)
def test_error_text_never_exposes_directories(raw, expected) -> None:
    assert system_status._error_text(RuntimeError(raw)) == expected
    assert system_status._error_text(RuntimeError("first line\nsecond /a/b/c.txt")) == "first line"
    assert system_status._error_text(RuntimeError("")) == "RuntimeError"


def test_status_queries_refuse_anything_but_reads() -> None:  # 20
    con = duckdb.connect(":memory:")
    snapshot = StatusSnapshot(con)
    for statement in (
        "CREATE TABLE t (x INTEGER)", "INSERT INTO t VALUES (1)", "UPDATE t SET x = 2", "DELETE FROM t",
        "DROP TABLE t", "ALTER TABLE t ADD COLUMN y INTEGER", "CHECKPOINT", "ATTACH 'x.db'",
        "PRAGMA enable_progress_bar", "  \n create   table t (x integer)",
    ):
        with pytest.raises(ReadOnlyViolation):
            snapshot.rows(statement)
    assert snapshot.rows("SELECT 1") == [(1,)]
    assert snapshot.rows("WITH x AS (SELECT 2 AS v) SELECT v FROM x") == [(2,)]
    assert con.execute("SHOW TABLES").fetchall() == []
    con.close()


def test_status_builders_work_against_a_genuinely_read_only_database(tmp_path, combination_rows) -> None:  # 20
    """A database opened read-only would raise on any write, so a clean run proves there are none."""
    path = tmp_path / "frozen.duckdb"
    con = build_combination_db(combination_rows, con=duckdb.connect(str(path)))
    con.execute(REVIEW_DDL)
    con.close()

    frozen = duckdb.connect(str(path), read_only=True)
    system = build_system_status(frozen, database_file=str(path))
    overview = build_overview(frozen, database_file=str(path))
    frozen.close()

    assert system["database"]["connected"] and system["datasets"]["setups"]["rows"] == len(combination_rows)
    assert overview["dataset"]["setups"] == len(combination_rows)


def test_replay_and_research_engines_are_never_invoked_by_status_requests(research_api, monkeypatch) -> None:
    client, _ = research_api  # the research_api fixture also installs the no_replay tripwires
    import src.research.combination_search as search
    import src.research.combination_stability as stability

    def forbidden(*args, **kwargs):
        raise AssertionError("a status request must not start research work")

    monkeypatch.setattr(search, "run_search", forbidden)
    monkeypatch.setattr(search, "plan_search", forbidden)
    monkeypatch.setattr(stability, "run_stability_audit", forbidden)
    for url in ("/api/overview", "/api/system/status"):
        assert client.get(url).status_code == 200
    assert run_manager.get_status()["status"] == "IDLE"
    assert managed_replay_manager.get_status()["status"] == "IDLE"
