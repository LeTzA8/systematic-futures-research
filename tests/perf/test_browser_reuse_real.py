"""The shared-browser stand-in against a real Chrome: each test gets a clean profile and nothing is left open afterwards.

The fake Playwright in ``test_browser_reuse.py`` checks the bookkeeping; this checks what a shared browser could really get wrong -
state carried from one test to the next (cookies, local/session storage, IndexedDB, the HTTP cache) and pages left alive.
"""

from __future__ import annotations

import collections
import threading
from types import SimpleNamespace

import pytest

playwright_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

from tests import browser_reuse, tiering  # noqa: E402

PAGE = """<!doctype html><html><body><script src="/cached.js"></script><script>
window.__state = (async () => ({
  cookie: document.cookie, local: localStorage.length, session: sessionStorage.length,
  idb: (await indexedDB.databases()).length, cached: window.__cached ?? null,
}))();
</script></body></html>"""


class Site:
    def __init__(self):
        self.hits = collections.Counter()

    def __call__(self, environ, start_response):
        path = environ["PATH_INFO"]
        self.hits[path] += 1
        if path == "/cached.js":
            body, kind, extra = b"window.__cached = 'v1';", "text/javascript", [("Cache-Control", "public, max-age=3600")]
        else:
            body, kind, extra = PAGE.encode(), "text/html", [("Cache-Control", "no-store")]
        start_response("200 OK", [("Content-Type", kind), ("Content-Length", str(len(body))), *extra])
        return [body]


@pytest.fixture(scope="module")
def site():
    app = Site()
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}", app=app)
    finally:
        server.shutdown()
        thread.join(timeout=5)


class BorrowedPlaywright:
    """``sync_playwright()`` over the Playwright the whole run already started: one thread can run only one sync Playwright."""

    def __init__(self, playwright):
        self._playwright = playwright

    def __enter__(self):
        return self._playwright

    def __exit__(self, *exc):
        return None


@pytest.fixture(scope="module")
def shim():
    """A private shared-browser shim (its own Chrome) over the real Playwright, also when the whole run uses ``--browser-reuse``."""
    running = tiering._shared_browsers
    real = (lambda: BorrowedPlaywright(running.start())) if running is not None else playwright_api.sync_playwright
    module = SimpleNamespace(sync_playwright=real)
    shared = browser_reuse.install(module)
    try:
        yield module, shared
    finally:
        shared.shutdown()


def launch(playwright):
    """Chrome, else the bundled Chromium; skip only when no browser is installed (any other error must surface, not skip)."""
    try:
        return playwright.chromium.launch(channel="chrome", headless=True)
    except playwright_api.Error:
        try:
            return playwright.chromium.launch(headless=True)
        except playwright_api.Error as exc:
            pytest.skip(f"no Chromium available for Playwright: {exc}")


def one_test(module, shared, url, populate):
    """What a browser test's ``page`` fixture does; returns what the page saw and how many contexts were open meanwhile."""
    with module.sync_playwright() as playwright:
        browser = launch(playwright)
        page = browser.new_page(viewport={"width": 800, "height": 600})
        try:
            page.goto(url + "/", wait_until="load")
            if populate:
                page.evaluate("""async () => {
                    document.cookie = 'leak=1; path=/';
                    localStorage.setItem('leak', '1');
                    sessionStorage.setItem('leak', '1');
                    await new Promise((resolve, reject) => {
                        const request = indexedDB.open('leak_db', 1);
                        request.onsuccess = () => { request.result.close(); resolve(); };
                        request.onerror = () => reject(request.error);
                    });
                }""")
            seen = page.evaluate("window.__state")
            open_contexts = len(shared._browser.contexts)
        finally:
            browser.close()
        return seen, open_contexts


def test_each_test_gets_a_clean_profile_on_the_shared_browser(site, shim):
    module, shared = shim
    site.app.hits.clear()
    first, first_open = one_test(module, shared, site.url, populate=True)
    assert first == {"cookie": "", "local": 0, "session": 0, "idb": 0, "cached": "v1"}, "the page starts clean, then is dirtied"
    assert site.app.hits["/cached.js"] == 1

    # Same origin (same server, same port), the shared browser, a new test: nothing the first one stored may be visible.
    second, second_open = one_test(module, shared, site.url, populate=False)
    assert second == {"cookie": "", "local": 0, "session": 0, "idb": 0, "cached": "v1"}, second
    assert site.app.hits["/cached.js"] == 2, "a cached script from the previous test must not be served to this one"
    assert first_open == second_open == 1, "exactly one context is open during a test, so the previous one was closed"
    assert shared._browser.contexts == [], "nothing is left open between tests"
    assert shared.launches == 1, "both tests ran on the same Chrome"


def test_a_session_that_never_closes_its_browser_leaves_no_page_open(site, shim):
    module, shared = shim
    with module.sync_playwright() as playwright:
        browser = launch(playwright)
        browser.new_page().goto(site.url + "/", wait_until="load")
        assert len(shared._browser.contexts) == 1
        # no browser.close(): leaving the block must dispose the page, as ending a real sync_playwright() would
    assert shared._browser.contexts == []
    assert shared._browser.is_connected(), "the shared browser itself is still available to the next test"
