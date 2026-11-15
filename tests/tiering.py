"""Automatic test tiers, so a fast subset can be selected without editing hundreds of tests.

    tier1  pure logic: no database, no browser, no HTTP client        -> ``pytest -m tier1``
    tier2  integration: synthetic / in-memory DuckDB, Flask test client, job managers   -> ``pytest -m "tier1 or tier2"``
    tier3  browser (Playwright) and full-system flows with a served dashboard           -> ``pytest -m tier3``

A tier is a *selection convenience*, never a certification: the complete suite (``pytest`` with no ``-m``) remains the gate and
nothing is deselected unless you ask.  Classification is deterministic and looks only at what the test requests: a browser
fixture (``page``) makes it tier3; any database / application fixture, or a module that builds one, makes it tier2.

Two further opt-ins live here and are off unless asked for:

    --browser-reuse    one Chromium per pytest process; each test still gets its own isolated browser context

``real_data`` is an additional marker (not a tier) on tests whose module reaches the default on-disk research database
(``DEFAULT_DB_PATH``, ``init_research_db()``, ``get_dashboard_db()`` with no path).  Two pytest-xdist workers cannot both open
one DuckDB file for writing, so ``scripts/test.py parallel`` leaves these to the serial run.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

import pytest

TIERS = ("tier1", "tier2", "tier3")

_BROWSER_FIXTURES = {"page", "browser", "browser_page", "playwright_page"}
_DATABASE_FIXTURES = re.compile(
    r"(^|_)(db|con|conn|connection|duckdb|world|served|served_run|api|client|app|dashboard|combination_db|combination_rows|"
    r"synthetic|store|tmp_db)($|_)")
_REAL_DATA_MARKERS = ("DEFAULT_DB_PATH", "init_research_db()", "get_dashboard_db()", "data/research.duckdb")
_DATABASE_MODULE_MARKERS = (
    "duckdb", "combination_db", "build_combination_db", "get_dashboard_db", "init_research_db", "test_client",
    "dashboard_app", "build_controlled_world", "build_market", "world(", "from src.dashboard", "import src.dashboard",
)


@lru_cache(maxsize=None)
def _module_text(path: str) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def classify(item: pytest.Item) -> str:
    fixtures = set(getattr(item, "fixturenames", ()))
    if fixtures & _BROWSER_FIXTURES and "playwright" in _module_text(str(item.fspath)):
        return "tier3"
    if any(_DATABASE_FIXTURES.search(name) for name in fixtures):
        return "tier2"
    text = _module_text(str(item.fspath))
    if any(marker in text for marker in _DATABASE_MODULE_MARKERS):
        return "tier2"
    return "tier1"


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("performance")
    group.addoption("--browser-reuse", action="store_true", default=False,
                    help="share one Chromium process per pytest process; every test keeps its own isolated browser context")


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "real_data: reaches the default on-disk research database; not safe to share between workers")
    for tier, text in (("tier1", "pure logic: no database, browser or HTTP client"),
                       ("tier2", "integration: synthetic DuckDB, Flask test client, job managers"),
                       ("tier3", "browser (Playwright) and served full-system flows")):
        config.addinivalue_line("markers", f"{tier}: {text}")


_ROOT = Path(__file__).resolve().parents[1]
PRIVATE_DATA_PRESENT = any((_ROOT / "data" / "setups").glob("**/*.parquet"))
PRIVATE_DATA_SKIP_REASON = "needs private canonical market data (data/setups, data/bars), which this repository does not ship"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        # A module that declares ``pytestmark = pytest.mark.real_data`` states that it needs the private data.
        declared = item.get_closest_marker("real_data") is not None
        item.add_marker(getattr(pytest.mark, classify(item)))
        text = _module_text(str(item.fspath))
        if any(marker in text for marker in _REAL_DATA_MARKERS):
            item.add_marker(pytest.mark.real_data)
        if declared and not PRIVATE_DATA_PRESENT:
            item.add_marker(pytest.mark.skip(reason=PRIVATE_DATA_SKIP_REASON))


_shared_browsers = None


def pytest_sessionstart(session: pytest.Session) -> None:
    global _shared_browsers
    if session.config.getoption("--browser-reuse", default=False):
        try:
            from playwright import sync_api
        except ImportError:
            return
        from tests import browser_reuse
        _shared_browsers = browser_reuse.install(sync_api)


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    global _shared_browsers
    if _shared_browsers is not None:
        _shared_browsers.shutdown()
        _shared_browsers = None
