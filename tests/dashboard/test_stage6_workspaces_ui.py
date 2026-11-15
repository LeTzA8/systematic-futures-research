"""Playwright coverage for Stage 6: Overview, System, navigation, cross-page flows, classic fallback.

The real Flask pages run against a throwaway DuckDB: canonical setup and bar views over the
real Parquet files, with stored outcomes, features and manual reviews living only in the
temporary database. A real (small) Combination Research run is produced by the real engine,
so the flows walk genuine rows. Nothing here touches data/research.duckdb.
"""

from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, quote, urlparse

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

import src.dashboard.app as dashboard_app  # noqa: E402
from src.dashboard.queries import get_dashboard_db  # noqa: E402
from src.automation.runner import AutomationRunState, automation_manager  # noqa: E402
from src.workflow.manager import pipeline_manager  # noqa: E402
from src.replay.managed_runner import ManagedReplayState, managed_replay_manager  # noqa: E402
from src.replay.results import init_reverse_results_table  # noqa: E402
from src.research import combination_store as store  # noqa: E402
from src.research.combination_runner import RunState, run_manager  # noqa: E402
from src.research.combination_search import SearchConfig, run_search  # noqa: E402
from src.research.combination_stability import StabilityRunState, stability_run_manager  # noqa: E402
from src.research.combination_walkforward import WalkForwardRunState, walkforward_run_manager
from src.research.research_v2_runner import RunState as ResearchRunState, run_manager as research_manager  # noqa: E402
from src.research.feature_schema import FEATURE_VERSION  # noqa: E402
from src.dashboard.system_status import CATALOG_OBJECTS, JOB_DEFINITIONS  # noqa: E402

SETUP_ID = "SIG-20240102-0001"
SEED_TARGETS = (1.0, 1.5, 2.0, 3.0)
COUNT_TABLES = ("setups", "fixed_r_results", "managed_fixed_r_results", "combination_runs", "combination_results")


# Serves the dashboard over views of the canonical Parquet data (data/setups, data/bars), which this repository does not ship.
# The browser test needs that private data, so it is not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


def _seed(con) -> None:
    con.execute(
        """
        INSERT INTO setup_features
        SELECT setup_id, ?, (n % 37) + 1, n % 4, (n % 19) + 1, (n % 23) + 2,
               ((n % 9) + 1) / 10.0, (n % 29) + 1, ((n % 7) + 1) / 8.0,
               (n % 44) + 1, ((n % 41) - 20) / 10000.0,
               (n % 300) + 40, (n % 50) + 1
        FROM (SELECT setup_id, row_number() OVER (ORDER BY setup_id) AS n FROM setups_sequenced)
        """,
        [FEATURE_VERSION],
    )
    init_reverse_results_table(con)
    for table, salt in (("fixed_r_results", "original"), ("reverse_fixed_r_results", "reverse")):
        con.execute(
            f"""
            INSERT INTO {table} (
                setup_id, policy_name, target_r, execution_model_version, resolution, side,
                instrument, signal_entry_reference, order_creation_ts, structural_stop_price,
                outcome, effective_target_r, bars_examined
            )
            SELECT s.setup_id, 'FixedR', targets.target_r, 'v1', '1m', s.side, s.instrument,
                   s.entry_price, s.order_creation_ts, s.structural_stop_price,
                   CASE
                       WHEN hash(s.setup_id || ?) % 20 = 0 THEN 'AMBIGUOUS'
                       WHEN hash(s.setup_id || ?) % 3 = 0 THEN 'WIN'
                       ELSE 'LOSS'
                   END,
                   targets.target_r, 5
            FROM setups s
            CROSS JOIN (VALUES (1.0), (1.5), (2.0), (3.0)) targets(target_r)
            """,
            [salt, salt],
        )
    con.execute("INSERT INTO setup_reviews (setup_id, review_status, review_notes) VALUES (?, 'Correct', 'seeded')", [SETUP_ID])


@pytest.fixture(autouse=True)
def idle_job_managers(monkeypatch):
    monkeypatch.setattr(research_manager, "_state", ResearchRunState())
    monkeypatch.setattr(run_manager, "_state", RunState())
    monkeypatch.setattr(stability_run_manager, "_state", StabilityRunState())
    monkeypatch.setattr(walkforward_run_manager, "_state", WalkForwardRunState())
    monkeypatch.setattr(managed_replay_manager, "_state", ManagedReplayState())
    monkeypatch.setattr(automation_manager, "_state", AutomationRunState())
    for manager in (research_manager, run_manager, stability_run_manager, walkforward_run_manager, managed_replay_manager,
                    automation_manager):
        monkeypatch.setattr(manager, "_cancel_flag", threading.Event())
    pipeline_manager.reset_for_tests()                     # no Research -> Automation pipeline carries over from another test


@pytest.fixture
def served(tmp_path, monkeypatch):
    con = get_dashboard_db(tmp_path / "research.duckdb")
    _seed(con)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    monkeypatch.setitem(dashboard_app.app.config, "TESTING", True)
    server = make_server("127.0.0.1", 0, dashboard_app.app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {"url": f"http://127.0.0.1:{server.server_port}", "con": con}
    finally:
        server.shutdown()
        thread.join(timeout=5)
        con.close()


@pytest.fixture
def served_run(served):
    """The served pages plus one stored run produced by the real search engine."""
    con = served["con"]
    result = run_search(
        con,
        SearchConfig(target_r=2.0, discovery_end="2019-12-31", max_depth=1, min_total=100, min_decided=50,
                     min_retained_pct=0.5, top_k=5),
        persist=True,
    )
    candidates = store.get_candidates(con, result["run_id"])["rows"]
    assert candidates, "the seeded population should yield at least one confirmation candidate"
    return {**served, "run_id": result["run_id"], "candidate_id": candidates[0]["candidate_id"]}


@pytest.fixture
def page():
    with playwright_api.sync_playwright() as playwright:
        try:
            browser = playwright.chromium.launch(channel="chrome", headless=True)
        except Exception:
            try:
                browser = playwright.chromium.launch(headless=True)
            except Exception as exc:
                pytest.skip(f"no Chromium available for Playwright: {exc}")
        browser_page = browser.new_page(viewport={"width": 1600, "height": 1200})
        errors: list[str] = []
        requests: list[tuple[str, str]] = []
        browser_page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
        browser_page.on("pageerror", lambda error: errors.append(str(error)))
        browser_page.on("request", lambda request: requests.append((request.method, request.url)))
        browser_page.console_errors = errors
        browser_page.requests = requests
        yield browser_page
        browser.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _count(con, table: str) -> int:
    return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def _wait_overview(page) -> None:
    page.wait_for_function(
        """() => {
            const tone = document.getElementById('overview-status')?.dataset.tone;
            const jobs = document.querySelectorAll('#overview-jobs-body .status-job').length;
            return (tone === 'success' || tone === 'warning' || tone === 'error') && jobs > 0;
        }""",
        timeout=30000,
    )


def _wait_system(page) -> None:
    page.wait_for_function(
        """() => {
            const tone = document.getElementById('system-status')?.dataset.tone;
            return (tone === 'success' || tone === 'warning' || tone === 'error')
                && document.querySelectorAll('#system-jobs-body .status-job').length > 0;
        }""",
        timeout=30000,
    )


def _wait_setup(page) -> str:
    page.wait_for_function(
        """() => {
            const content = document.getElementById('setup-detail-content');
            const title = document.getElementById('setup-title')?.textContent.trim();
            return content && !content.hidden && title && title !== '—';
        }""",
        timeout=30000,
    )
    return page.locator("#setup-title").inner_text().strip()


def _wait_explorer(page) -> None:
    page.wait_for_function(
        """() => {
            const results = document.getElementById('explorer-results');
            return results && !results.hidden && document.querySelectorAll('#explorer-population-body tr').length > 0;
        }""",
        timeout=30000,
    )


def _wait_candidate(page) -> None:
    page.wait_for_function(
        "() => { const rule = document.getElementById('candidate-rule'); return rule && !rule.textContent.includes('Loading frozen rule'); }",
        timeout=30000,
    )


def _workspace_layout_findings(page) -> dict:
    return page.evaluate(
        """() => {
            const visible = (node) => {
                const style = getComputedStyle(node);
                const rect = node.getBoundingClientRect();
                return style.display !== 'none' && style.visibility !== 'hidden' && rect.width > 0 && rect.height > 0;
            };
            const major = [...document.querySelectorAll(
                '.shell-main, .overview-panel, .status-panel, .setups-panel, .explorer-panel, .research-panel, .execution-panel'
            )].filter(visible);
            const outside = major.filter((node) => {
                const rect = node.getBoundingClientRect();
                return rect.left < -1 || rect.right > innerWidth + 1;
            }).map((node) => node.id || node.className);
            const overlaps = [];
            for (let i = 0; i < major.length; i += 1) for (let j = i + 1; j < major.length; j += 1) {
                if (major[i].parentElement !== major[j].parentElement) continue;
                const a = major[i].getBoundingClientRect(), b = major[j].getBoundingClientRect();
                if (Math.min(a.right, b.right) - Math.max(a.left, b.left) > 1
                    && Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top) > 1) {
                    overlaps.push([major[i].id || major[i].className, major[j].id || major[j].className]);
                }
            }
            const chartsOutsideCards = [...document.querySelectorAll('canvas, .candidate-chart svg')]
                .filter(visible).filter((node) => {
                    const card = node.closest('.setups-panel, .research-panel, .execution-panel');
                    if (!card) return false;
                    const rect = node.getBoundingClientRect(), bounds = card.getBoundingClientRect();
                    return rect.left < bounds.left - 1 || rect.right > bounds.right + 1;
                }).length;
            const viewportOutside = [...document.body.querySelectorAll('*')]
                .filter(visible).filter((node) => {
                    const rect = node.getBoundingClientRect();
                    if (rect.left >= -1 && rect.right <= innerWidth + 1) return false;
                    for (let parent = node.parentElement; parent && parent !== document.body; parent = parent.parentElement) {
                        const overflow = getComputedStyle(parent).overflowX;
                        if (['auto', 'scroll', 'hidden', 'clip'].includes(overflow)) return false;
                    }
                    return true;
                }).slice(0, 8).map((node) => node.id || `${node.tagName.toLowerCase()}.${node.className}`);
            const primary = document.querySelector('main button:not([disabled]), main a.btn:not([aria-disabled="true"]), main input:not([disabled]), main select:not([disabled])');
            const primaryStyle = primary ? getComputedStyle(primary) : null;
            return {
                documentOverflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
                outside, overlaps, chartsOutsideCards, viewportOutside,
                primaryUsable: Boolean(primary && visible(primary) && primaryStyle.pointerEvents !== 'none'),
            };
        }"""
    )


def _metrics(page, container: str) -> dict[str, str]:
    return page.evaluate(
        """(selector) => Object.fromEntries([...document.querySelectorAll(`${selector} .status-metric`)]
            .map((tile) => [tile.querySelector('span').textContent, tile.querySelector('strong').textContent]))""",
        container,
    )


def _nav_labels(page) -> list[str]:
    return page.locator(".shell-nav a").all_inner_texts()


def _decode_state(url: str, parameter: str) -> dict:
    encoded = parse_qs(urlparse(url).query)[parameter][0]
    return json.loads(__import__("base64").urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4)).decode("utf-8"))


def _running_stability(run_id: str) -> StabilityRunState:
    started = (datetime.now(timezone.utc) - timedelta(seconds=75)).isoformat()
    return StabilityRunState(
        status="ROLLING", message="Rolling windows", started_at=started, progress_pct=62.5, source_run_id=run_id,
        config={"source_run_id": run_id, "scope": "confirmation", "annual": True},
    )


def _overview_payload(setups: int) -> dict:
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {"available": True, "setups": setups, "first_session": "2024-01-02", "last_session": "2024-06-03",
                    "fixed_r_targets": [2.0], "fixed_r_rows": setups, "managed_rows": 0, "combination_runs": 0,
                    "walkforward_runs": 0, "stability_runs": 0},
        "activity": {key: {"available": True, "error": None, "runs": 0, "latest": None}
                     for key in ("combination", "walkforward", "stability")},
        "recent_runs": {"available": True, "runs": [], "limit": 8},
        "health": {"available": True, "status": "ok", "checks": [
            {"id": "setups", "label": "Canonical setups", "status": "ok", "state_label": "Healthy",
             "detail": f"{setups:,} setups", "note": None}]},
    }


@pytest.mark.parametrize(
    ("width", "height"),
    ((1440, 900), (1200, 800), (1024, 768), (430, 932)),
)
def test_major_workspaces_keep_page_overflow_local_and_panels_separate(served_run, page, width, height):
    """Dynamic layout audit for every non-candidate Stage 7 workspace."""
    base = served_run["url"]
    run_id = served_run["run_id"]
    setup_id = served_run["con"].execute("SELECT setup_id FROM setups_sequenced ORDER BY session_date, order_creation_ts, setup_id LIMIT 1").fetchone()[0]
    page.set_viewport_size({"width": width, "height": height})

    workspaces = (
        ("setups-library", "/strategies/setups", lambda p: p.wait_for_selector(".setup-card")),
        ("simulate", "/simulate", lambda p: p.wait_for_function("() => document.querySelectorAll('#sim-setup-select option').length > 1")),
        ("research", "/research/v2", lambda p: p.wait_for_selector("#research-v2-runs tr")),
        ("research-new", "/research/v2/new", lambda p: p.wait_for_selector("#v2-rulebook-editor .rb-editor")),
        ("settings", "/settings", lambda p: p.wait_for_selector("#rb-table-wrap tbody tr")),
        ("overview", "/overview", _wait_overview),
        ("system", "/system", _wait_system),
        ("setups", f"/setups/{setup_id}", lambda p: _wait_setup(p)),
        ("explorer", "/explorer", _wait_explorer),
        ("legacy-research", "/research/legacy", lambda p: p.wait_for_selector("#research-runs-body tr")),
        ("legacy-research-new", "/research/new", lambda p: p.wait_for_selector("#research-experiment-form")),
        ("research-run", f"/research/runs/{run_id}", lambda p: p.wait_for_selector("#research-candidate-body tr")),
        ("walk-forward", "/research/walkforward", lambda p: p.wait_for_selector("#walkforward-form")),
        ("execution", "/execution", lambda p: p.wait_for_selector("#btn-run-exec-analysis")),
    )

    for name, route, ready in workspaces:
        page.goto(f"{base}{route}", wait_until="networkidle")
        ready(page)
        page.wait_for_timeout(150)
        findings = _workspace_layout_findings(page)
        assert findings == {
            "documentOverflow": 0,
            "outside": [],
            "overlaps": [],
            "chartsOutsideCards": 0,
            "viewportOutside": [],
            "primaryUsable": True,
        }, (width, name, findings)


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------


def test_overview_populates_from_stored_data_and_every_quick_action_works(served, page) -> None:
    base, con = served["url"], served["con"]
    page.goto(f"{base}/overview", wait_until="domcontentloaded")
    _wait_overview(page)

    assert page.title().startswith("Overview")
    assert _nav_labels(page) == ["Setups", "Simulate", "Research", "Automation", "Settings"]
    assert page.locator(".shell-nav a[aria-current='page']").count() == 0          # the Overview is a hidden legacy page

    tiles = _metrics(page, "#overview-dataset-body")
    assert tiles["Canonical setups"] == f"{_count(con, 'setups'):,}"
    first, last = con.execute("SELECT min(session_date), max(session_date) FROM setups").fetchone()
    assert tiles["Setup date range"] == f"{first} → {last}"
    assert tiles["Fixed-R targets"] == "1R · 1.5R · 2R · 3R"
    assert tiles["Fixed-R results"] == f"{_count(con, 'fixed_r_results'):,}"
    assert tiles["Managed results"] == "0" and tiles["Research runs"] == "0" and tiles["Stability audits"] == "0"
    assert "Unavailable" not in "".join(tiles.values())

    checks = page.locator("#overview-health-body .status-check")
    assert checks.count() == 7
    assert page.locator("#overview-health-body [data-check='setups']").get_attribute("data-status") == "ok"
    assert page.locator("#overview-activity-body .status-activity").count() == 3
    assert "No research run has been saved yet" in page.locator("#overview-activity-body").inner_text()
    assert page.locator("#overview-jobs-body .status-job").count() == len(JOB_DEFINITIONS)
    assert page.locator("#overview-jobs-body [data-job-kind='automation']").count() == 1      # Automation is a global job
    assert "No research runs have been saved yet" in page.locator("#overview-runs-body").inner_text()
    assert page.locator("[data-job-indicator]").inner_text() == "Jobs: Idle"

    expected = (
        ("Setups", "/strategies/setups"), ("Simulate", "/simulate"), ("Research", "/research/v2"), ("Settings", "/settings"),
    )
    for label, path in expected:
        with page.expect_navigation():
            page.locator("[data-section='actions'] a", has_text=label).click()
        assert urlparse(page.url).path == path
        page.go_back(wait_until="domcontentloaded")
        _wait_overview(page)
    assert page.locator("[data-section='actions'] a").count() == 4
    assert "classic" not in page.content().lower()
    assert page.console_errors == []


def test_overview_lists_recent_runs_and_opens_the_run(served_run, page) -> None:
    base, run_id = served_run["url"], served_run["run_id"]
    page.goto(f"{base}/overview", wait_until="domcontentloaded")
    _wait_overview(page)

    rows = page.locator("#overview-runs-body tbody tr")
    assert rows.count() == 1 and run_id in rows.first.inner_text()
    assert "1 shown" in page.locator("#overview-runs-count").inner_text()
    cells = rows.first.locator("td").all_inner_texts()
    assert cells[1] == "2R" and cells[2].endswith("→ 2019-12-31") and cells[3].startswith("2020-01-01")
    assert page.locator("#overview-activity-body .status-activity").first.inner_text().count(run_id) == 1
    assert "Recent runs" in page.locator("#overview-runs-title").inner_text()
    assert "best" not in page.locator("#overview-runs-title").locator("xpath=../..").inner_text().lower()

    with page.expect_navigation():
        rows.first.locator("a").click()
    assert urlparse(page.url).path == f"/research/runs/{run_id}"
    page.wait_for_selector("a.research-candidate-id", timeout=30000)
    assert page.console_errors == []


def test_overview_keeps_working_when_its_data_cannot_be_loaded(served, page) -> None:
    base = served["url"]
    page.route("**/api/overview", lambda route: route.fulfill(
        status=503, content_type="application/json", body=json.dumps({"error": "Research database unavailable: locked"})))
    page.goto(f"{base}/overview", wait_until="domcontentloaded")
    page.wait_for_function("() => document.getElementById('overview-status').dataset.tone === 'error'", timeout=30000)

    for section in ("dataset", "activity", "recent_runs", "health"):
        text = page.locator(f"[data-section='{section}']").inner_text()
        assert "Unavailable" in text and "locked" in text, section
    # The static quick actions and the independently loaded job list still render.
    assert page.locator("[data-section='actions'] a").count() == 4
    page.wait_for_function(
        f"() => document.querySelectorAll('#overview-jobs-body .status-job').length === {len(JOB_DEFINITIONS)}", timeout=30000)
    # Refresh retries and recovers once the API answers.
    page.unroute("**/api/overview")
    page.click("#overview-refresh")
    page.wait_for_function(
        "() => ['success', 'warning'].includes(document.getElementById('overview-status').dataset.tone)", timeout=30000)
    assert "Unavailable" not in page.locator("[data-section='dataset']").inner_text()


def test_overview_shows_one_failed_metric_as_unavailable_not_zero(served, page) -> None:
    base = served["url"]
    payload = _overview_payload(1234)
    payload["dataset"]["fixed_r_rows"] = None
    payload["dataset"]["fixed_r_targets"] = None
    page.route("**/api/overview", lambda route: route.fulfill(
        status=200, content_type="application/json", body=json.dumps(payload)))
    page.goto(f"{base}/overview", wait_until="domcontentloaded")
    _wait_overview(page)

    tiles = _metrics(page, "#overview-dataset-body")
    assert tiles["Canonical setups"] == "1,234"
    assert tiles["Fixed-R results"] == "Unavailable" and tiles["Fixed-R targets"] == "Unavailable"
    assert tiles["Managed results"] == "0"  # a real zero stays a zero
    assert page.locator("#overview-dataset-body .status-metric[data-state='unavailable']").count() == 2


def test_a_stale_overview_response_never_overwrites_a_newer_one(served, page) -> None:
    base = served["url"]
    calls: list[object] = []

    def handle(route) -> None:
        calls.append(route)
        if len(calls) == 1:
            return  # the first request never answers while the newer one does
        route.fulfill(status=200, content_type="application/json", body=json.dumps(_overview_payload(222)))

    page.route("**/api/overview", handle)
    page.goto(f"{base}/overview", wait_until="domcontentloaded")
    page.wait_for_function("() => document.querySelector('#overview-dataset-body .status-loading') !== null", timeout=30000)
    page.click("#overview-refresh")
    page.wait_for_function(
        "() => document.querySelector('#overview-dataset-body .status-metric strong')?.textContent === '222'", timeout=30000)
    try:
        calls[0].fulfill(status=200, content_type="application/json", body=json.dumps(_overview_payload(111)))
    except Exception:
        pass  # the browser already cancelled the superseded request, which is the point
    page.wait_for_timeout(400)
    assert page.locator("#overview-dataset-body .status-metric strong").first.inner_text() == "222"


def test_overview_reloads_its_data_when_a_running_job_finishes(served_run, page) -> None:
    base, run_id = served_run["url"], served_run["run_id"]
    stability_run_manager._state = _running_stability(run_id)
    page.goto(f"{base}/overview", wait_until="domcontentloaded")
    _wait_overview(page)
    assert page.locator("#overview-jobs-body [data-job-kind='stability']").get_attribute("data-job-state") == "running"
    assert "Stability audit" in page.locator("[data-section='running']").inner_text()
    assert page.locator("[data-job-indicator]").inner_text().startswith("Stability job")
    loads_before = sum(1 for _, url in page.requests if url.endswith("/api/overview"))

    stability_run_manager._state = StabilityRunState(status="COMPLETE", message="done", source_run_id=run_id, runtime_seconds=80.0)
    page.wait_for_function(
        "() => document.querySelector('#overview-jobs-body [data-job-kind=\"stability\"]')?.dataset.jobState === 'complete'",
        timeout=15000,
    )
    page.wait_for_function(
        "(before) => performance.getEntriesByType('resource').filter((e) => e.name.endsWith('/api/overview')).length > before",
        arg=loads_before, timeout=15000,
    )
    assert "No jobs are running" in page.locator("[data-section='running']").inner_text()
    assert page.console_errors == []


# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------


def test_system_page_populates_refreshes_and_only_reads(served_run, page) -> None:
    base, con = served_run["url"], served_run["con"]
    before = {table: _count(con, table) for table in COUNT_TABLES[:2] + COUNT_TABLES[3:]}
    page.goto(f"{base}/system", wait_until="domcontentloaded")
    _wait_system(page)

    assert page.title().startswith("System")
    assert page.locator(".shell-nav a[aria-current='page']").inner_text() == "Settings"       # System is a Settings section
    assert page.locator("#system-health-body .status-check").count() == 7
    assert page.locator("#system-health-chip .status-pill").count() == 1
    database = page.locator("#system-database-body").inner_text()
    assert "research.duckdb" in database and "Connected" in database and "DuckDB" in database
    # The inventory intentionally includes optional additive replay/research relations.  Pin the rendered
    # count to the declared catalog instead of a stale literal, and still assert the new reverse-penalty
    # layer is visible to users.
    assert "Relations" in database and page.locator("#system-database-body tbody tr").count() == len(CATALOG_OBJECTS)
    assert "reverse_slipped_fixed_r_results" in database
    datasets = page.locator("#system-datasets-body").inner_text()
    assert f"{_count(con, 'setups'):,}" in datasets and "1m bars" in datasets and "1s bars" in datasets
    assert "UTC" in datasets
    replay = page.locator("#system-replay-body").inner_text()
    assert "Fixed-R results" in replay and "100%" in replay and "No managed configuration has been generated" in replay
    research = page.locator("#system-research-body").inner_text()
    assert served_run["run_id"] in research and "Combination Research" in research
    versions = page.locator("#system-versions-body").inner_text()
    assert "Setup features" in versions and FEATURE_VERSION in versions and "Not recorded" in versions
    assert page.locator("#system-jobs-body .status-job").count() == len(JOB_DEFINITIONS)
    assert page.locator("#system-diagnostics-body").inner_text().strip() != ""
    assert page.locator("#system-environment-body").inner_text().startswith("Environment")
    assert page.locator("#system-status").get_attribute("data-tone") in ("success", "warning")
    assert "Unavailable" not in page.locator("#system-database-body").inner_text()

    status_requests = lambda: [url for _, url in page.requests if url.endswith("/api/system/status")]  # noqa: E731
    assert len(status_requests()) == 1
    page.click("#system-refresh")
    page.wait_for_function(
        "() => performance.getEntriesByType('resource').filter((e) => e.name.endsWith('/api/system/status')).length >= 2",
        timeout=15000)
    _wait_system(page)

    api_calls = [(method, url) for method, url in page.requests if "/api/" in url]
    assert api_calls and all(method == "GET" for method, _ in api_calls)  # no mutation from System
    assert {table: _count(con, table) for table in COUNT_TABLES[:2] + COUNT_TABLES[3:]} == before
    assert "managed_fixed_r_results" not in {name for (name,) in con.execute("SHOW TABLES").fetchall()}
    assert page.console_errors == []


def test_system_keeps_other_sections_when_bar_metadata_is_unavailable(served, page) -> None:
    base = served["url"]

    def degraded(route) -> None:
        response = route.fetch()
        payload = response.json()
        payload["datasets"]["bars_1m"] = {"available": False, "reason": "error", "error": "bar metadata unreadable"}
        payload["datasets"]["bars_1s"] = {"available": False, "reason": "missing", "error": "not present"}
        route.fulfill(response=response, body=json.dumps(payload))

    page.route("**/api/system/status", degraded)
    page.goto(f"{base}/system", wait_until="domcontentloaded")
    _wait_system(page)

    datasets = page.locator("#system-datasets-body").inner_text()
    assert "bar metadata unreadable" in datasets and "Not present in this database" in datasets
    assert "Canonical setups" in datasets and f"{_count(served['con'], 'setups'):,}" in datasets
    assert page.locator("#system-research-body .status-subpanel").count() == 4
    assert page.locator("#system-jobs-body .status-job").count() == len(JOB_DEFINITIONS)
    assert page.locator("#system-health-body .status-check").count() == 7


def test_system_identifies_a_running_job_and_links_to_its_workspace(served_run, page) -> None:
    base, run_id = served_run["url"], served_run["run_id"]
    stability_run_manager._state = _running_stability(run_id)
    page.goto(f"{base}/system", wait_until="domcontentloaded")
    _wait_system(page)

    job = page.locator("#system-jobs-body [data-job-kind='stability']")
    assert job.get_attribute("data-job-state") == "running"
    text = job.inner_text()
    assert "Stability audit" in text and "Running" in text and "62.5%" in text
    assert "elapsed" in text.lower()  # labels are uppercased by CSS, so compare case-insensitively
    assert f"Configuration: confirmation scope · source {run_id}" in text
    assert page.locator("#system-jobs-body .status-job").first.get_attribute("data-job-kind") == "stability"  # running first
    assert page.locator("[data-job-indicator]").inner_text().startswith("Stability job")
    assert page.locator("[data-job-indicator]").get_attribute("href") == f"/research/runs/{run_id}"

    stability_run_manager._cancel_flag.set()
    page.wait_for_function(
        "() => document.querySelector('#system-jobs-body [data-job-kind=\"stability\"]')?.dataset.jobState === 'cancelling'",
        timeout=15000,
    )
    assert "Cancelling" in job.inner_text()

    with page.expect_navigation():
        job.get_by_role("link", name="Open progress view").click()
    assert urlparse(page.url).path == f"/research/runs/{run_id}"
    page.wait_for_selector("a.research-candidate-id", timeout=30000)
    assert page.console_errors == []


@pytest.mark.parametrize(
    ("kind", "state", "href"),
    (
        ("research_v2", ResearchRunState(status="SCREENING", started_at=datetime.now(timezone.utc).isoformat(), progress_pct=30.0), "/research"),
        ("research", RunState(status="SEARCHING DEPTH 1", started_at=datetime.now(timezone.utc).isoformat(), progress_pct=30.0), "/research/new"),
        ("walkforward", WalkForwardRunState(status="FOLD 1/2", started_at=datetime.now(timezone.utc).isoformat(), progress_pct=10.0), "/research/walkforward"),
        ("managed_replay", ManagedReplayState(status="RUNNING", started_at=datetime.now(timezone.utc).isoformat(), progress_pct=5.0, job_id="MR-ui"), "/research/legacy"),
    ),
)
def test_the_global_job_indicator_links_each_job_to_its_workspace(served, page, kind, state, href) -> None:
    managers = {"research_v2": research_manager, "research": run_manager, "walkforward": walkforward_run_manager,
                "managed_replay": managed_replay_manager}
    managers[kind]._state = state
    page.goto(f"{served['url']}/system", wait_until="domcontentloaded")
    _wait_system(page)

    indicator = page.locator("[data-job-indicator]")
    page.wait_for_function("() => document.querySelector('[data-job-indicator]')?.dataset.state === 'running'", timeout=30000)
    assert indicator.get_attribute("data-state") == "running"
    assert indicator.get_attribute("href") == href
    assert "%" in indicator.inner_text()
    assert page.locator(f"#system-jobs-body [data-job-kind='{kind}']").get_attribute("data-job-state") == "running"
    assert page.console_errors == []


# ---------------------------------------------------------------------------
# Cross-page flows (brief Part D)
# ---------------------------------------------------------------------------


def test_flow_overview_new_research_run_candidate_paths_setup(served, page) -> None:
    """Flow 1 (legacy Combination Research): New Experiment -> Run -> Results -> Candidate -> Paths -> Setup, no classic."""
    base, con = served["url"], served["con"]
    page.goto(f"{base}/research/new", wait_until="domcontentloaded")
    page.wait_for_function(
        "() => document.getElementById('research-new-status').textContent.startsWith('Configuration ready')", timeout=30000)

    page.select_option("#research-max-depth", "1")
    page.fill("#research-min-total", "100")
    page.fill("#research-min-decided", "50")
    page.fill("#research-min-retained", "0.5")
    page.fill("#research-top-k", "5")
    page.click("#research-run")
    page.wait_for_selector("#research-completion a", timeout=60000)
    assert "Research Complete" in page.locator("#research-completion").inner_text()
    with page.expect_navigation():
        page.get_by_role("link", name="View Run Results").click()
    run_id = urlparse(page.url).path.rsplit("/", 1)[1]
    assert run_id.startswith("CR-")

    candidate = page.locator("a.research-candidate-id").first
    candidate.wait_for(timeout=30000)
    candidate_id = candidate.inner_text()
    with page.expect_navigation():
        candidate.click()
    assert urlparse(page.url).path == f"/research/runs/{run_id}/candidates/{candidate_id}/summary"
    _wait_candidate(page)

    with page.expect_navigation():
        page.locator("[data-candidate-tab-link='paths']").click()
    assert urlparse(page.url).path.endswith(f"/candidates/{candidate_id}/paths")
    _wait_candidate(page)
    with page.expect_response(lambda r: ("start-paths" in r.url or "/paths?" in r.url) and "period_scope=all" in r.url):
        page.locator("#paths-period [data-period='all']").click()
    page.wait_for_function("() => !document.getElementById('paths-content').hidden", timeout=60000)
    link = page.locator("#paths-body a.candidate-setup-link").first
    href = link.get_attribute("href")
    assert href.startswith("/setups/SIG-") and "/classic" not in href
    setup_id = link.inner_text()
    with page.expect_navigation():
        link.click()
    assert urlparse(page.url).path == f"/setups/{setup_id}"
    assert _wait_setup(page) == setup_id
    assert _decode_state(page.url, "population")["source_run"] == run_id

    # And the finished run is now on the Overview.
    page.goto(f"{base}/overview", wait_until="domcontentloaded")
    _wait_overview(page)
    assert run_id in page.locator("#overview-runs-body").inner_text()
    assert _count(con, "combination_runs") == 1
    assert page.console_errors == []


def test_flow_overview_explorer_filter_setup_and_back(served, page) -> None:
    """Flow 2 (hidden Explorer): Explorer -> filter population -> Setup -> Return to Explorer."""
    base = served["url"]
    page.goto(f"{base}/explorer", wait_until="domcontentloaded")
    _wait_explorer(page)

    unfiltered_href = page.locator("#explorer-population-body a").first.get_attribute("href")
    page.click("#explorer-add-filter")
    panel = page.locator("#explorer-filter-panel")
    panel.get_by_role("button", name="Side", exact=True).click()
    with page.expect_response(lambda r: r.url.endswith("/api/analysis/slice") and r.request.method == "POST"):
        panel.get_by_role("button", name="buy", exact=True).click()
    # Rows keep their old links until the new population arrives; open one only after it has.
    page.wait_for_function(
        "(old) => document.querySelector('#explorer-population-body a')?.getAttribute('href') !== old",
        arg=unfiltered_href, timeout=30000)
    assert "Side = buy" in page.locator("#explorer-filter-chips").inner_text()
    population = _decode_state(page.url, "state")

    with page.expect_navigation():
        page.locator("#explorer-population-body a").first.click()
    assert urlparse(page.url).path.startswith("/setups/SIG-")
    _wait_setup(page)
    assert _decode_state(page.url, "population")["filters"] == population["filters"]

    with page.expect_navigation():
        page.click("#setups-return-explorer")
    assert urlparse(page.url).path == "/explorer"
    _wait_explorer(page)
    assert _decode_state(page.url, "state") == population
    assert "Side = buy" in page.locator("#explorer-filter-chips").inner_text()
    assert page.console_errors == []


def test_flow_run_to_candidate_to_execution(served_run, page) -> None:
    """Flow 3: Research run -> Candidate -> Execution."""
    base, run_id, candidate_id = served_run["url"], served_run["run_id"], served_run["candidate_id"]
    page.goto(f"{base}/research/legacy", wait_until="domcontentloaded")
    page.locator(f"a[href$='{run_id}']").first.click()
    page.wait_for_url(re.compile(rf"/research/runs/{run_id}$"), timeout=30000)
    row_link = page.locator(f"a[data-open-candidate='{candidate_id}']")
    row_link.wait_for(timeout=30000)
    with page.expect_navigation():
        page.locator(".research-actions-cell", has=page.locator(f"a[data-open-candidate='{candidate_id}']")).get_by_role(
            "link", name="Execution").click()
    assert urlparse(page.url).path == f"/research/runs/{run_id}/candidates/{candidate_id}/execution"
    _wait_candidate(page)
    page.wait_for_function(
        "() => document.querySelector('[data-candidate-tab-link=\"execution\"][aria-current=\"page\"]') !== null", timeout=30000)
    assert "/classic" not in page.content()
    assert not [e for e in page.console_errors if "abort" not in e.lower()]


def test_flow_candidate_population_to_explorer_copy_to_browse_setups(served_run, page) -> None:
    """Flow 4: Candidate Population -> editable Explorer copy -> Browse Setups."""
    base, run_id, candidate_id = served_run["url"], served_run["run_id"], served_run["candidate_id"]
    page.goto(f"{base}/research/runs/{run_id}/candidates/{candidate_id}/population", wait_until="domcontentloaded")
    _wait_candidate(page)
    page.wait_for_function(
        "() => document.getElementById('population-explorer').getAttribute('href')?.startsWith('/explorer?state=')", timeout=30000)
    copy_href = page.locator("#population-explorer").get_attribute("href")
    assert copy_href.startswith("/explorer?state=") and page.locator("#population-browse").get_attribute("href").startswith("/setups?population=")

    with page.expect_navigation():
        page.click("#population-explorer")
    _wait_explorer(page)
    state = _decode_state(page.url, "state")
    assert state["source_candidate"] == candidate_id and state["source_run"] == run_id and state["filters"]
    assert page.locator("#explorer-filter-chips").inner_text().strip() not in ("", "No filters")

    # The copy is editable: removing a chip changes the population without touching the candidate.
    chip = page.locator("#explorer-filter-chips button").first
    with page.expect_response(lambda r: r.url.endswith("/api/analysis/slice") and r.request.method == "POST"):
        chip.click()
    _wait_explorer(page)

    with page.expect_navigation():
        page.click("#explorer-browse-first")
    page.wait_for_url(re.compile(r"/setups/SIG-"), timeout=30000)
    _wait_setup(page)
    assert "/classic" not in page.url
    assert page.console_errors == []


# ---------------------------------------------------------------------------
# Classic fallback and navigation
# ---------------------------------------------------------------------------


def test_primary_navigation_reaches_every_workspace_and_never_offers_classic(served, page) -> None:
    base = served["url"]
    page.goto(f"{base}/strategies/setups", wait_until="domcontentloaded")
    for label, path in (
        ("Simulate", "/simulate"), ("Research", "/research/v2"), ("Automation", "/automation/runs"),
        ("Settings", "/settings"), ("Setups", "/strategies/setups"),
    ):
        with page.expect_navigation():
            page.locator(".shell-nav a", has_text=re.compile(rf"^{label}$")).click()
        assert urlparse(page.url).path == path
        assert _nav_labels(page) == ["Setups", "Simulate", "Research", "Automation", "Settings"]
        assert page.locator(".shell-nav a[aria-current='page']").inner_text() == label
        assert page.locator("a[href*='classic']").count() == 0
    page.wait_for_function("() => document.querySelector('[data-job-indicator]').dataset.state", timeout=30000)
    page.locator(".shell-brand").click()                                       # the brand is Setups, not the Overview
    page.wait_for_url(re.compile(r"/strategies/setups$"))
    assert page.console_errors == []


def test_classic_is_retired_and_returns_410(served, page) -> None:
    base = served["url"]
    response = page.goto(f"{base}/classic", wait_until="domcontentloaded")
    assert response.status == 410
    assert "Legacy Dashboard Retired" in page.content()
    assert page.locator("#current-setup-id").count() == 0

    # ?setup_id= redirects to modern /setups/<id>
    with page.expect_navigation():
        page.goto(f"{base}/classic?setup_id={SETUP_ID}", wait_until="domcontentloaded")
    assert urlparse(page.url).path == f"/setups/{SETUP_ID}"
    assert _wait_setup(page) == SETUP_ID
    assert not [e for e in page.console_errors if "410" not in e and "404" not in e]
