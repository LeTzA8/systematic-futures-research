"""The opt-in shared-browser shim, checked against a stand-in Playwright (no browser needed)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests import browser_reuse


class FakePage:
    def __init__(self, context):
        self.context = context


class FakeContext:
    def __init__(self, options):
        self.options = options
        self.closed = False
        self.pages = []

    def new_page(self):
        page = FakePage(self)
        self.pages.append(page)
        return page

    def close(self):
        self.closed = True


class FakeBrowser:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.contexts = []
        self.closed = False
        self.connected = True

    def new_context(self, **options):
        context = FakeContext(options)
        self.contexts.append(context)
        return context

    def is_connected(self):
        return self.connected and not self.closed

    def close(self):
        self.closed = True


class FakePlaywright:
    def __init__(self):
        self.browsers = []
        self.chromium = SimpleNamespace(launch=self._launch)
        self.firefox = "firefox-attribute"

    def _launch(self, *args, **kwargs):
        browser = FakeBrowser(kwargs)
        self.browsers.append(browser)
        return browser


class FakeSyncPlaywright:
    instances = []

    def __enter__(self):
        self.playwright = FakePlaywright()
        FakeSyncPlaywright.instances.append(self.playwright)
        self.exited = False
        return self.playwright

    def __exit__(self, *exc):
        self.exited = True


def make_module():
    FakeSyncPlaywright.instances = []
    module = SimpleNamespace(sync_playwright=FakeSyncPlaywright)
    return module, browser_reuse.install(module)


def one_test(module, viewport):
    """What a test's ``page`` fixture does."""
    with module.sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport=viewport)
        yield page
        browser.close()


def run_test(module, viewport):
    steps = one_test(module, viewport)
    page = next(steps)
    list(steps)
    return page


def test_many_tests_share_one_browser_but_each_gets_its_own_closed_context():
    module, shared = make_module()
    pages = [run_test(module, {"width": 1600 + i, "height": 1200}) for i in range(5)]
    assert shared.launches == 1 and len(FakeSyncPlaywright.instances) == 1
    real = FakeSyncPlaywright.instances[0].browsers[0]
    assert len(real.contexts) == 5 and all(c.closed for c in real.contexts), "every test's context is closed at teardown"
    assert [c.options["viewport"]["width"] for c in real.contexts] == [1600, 1601, 1602, 1603, 1604]
    assert len({id(p.context) for p in pages}) == 5 and not real.closed, "the shared browser outlives the tests"


def test_leaving_sync_playwright_closes_the_contexts_even_when_the_browser_was_never_closed():
    """Without reuse, leaving ``with sync_playwright()`` kills the browser and every page; the stand-in must dispose the same pages.

    A fixture that fails after launching (or simply forgets ``browser.close()``) must not leave a live page behind to keep polling a
    server that no longer exists.
    """
    module, shared = make_module()
    with module.sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        browser.new_page(viewport={"width": 1, "height": 1})
        browser.new_context()
        real = FakeSyncPlaywright.instances[0].browsers[0]
        assert [c.closed for c in real.contexts] == [False, False]
    assert [c.closed for c in real.contexts] == [True, True] and not real.closed, "contexts are disposed; the shared browser lives on"
    assert shared.launches == 1


def test_leaving_one_sync_playwright_does_not_close_the_contexts_of_another():
    module, _ = make_module()
    with module.sync_playwright() as outer:
        outer_page = outer.chromium.launch(channel="chrome", headless=True).new_page()
        with module.sync_playwright() as inner:
            inner.chromium.launch(channel="chrome", headless=True).new_page()
        real = FakeSyncPlaywright.instances[0].browsers[0]
        assert [c.closed for c in real.contexts] == [False, True], "only the inner session's context is disposed"
        assert not outer_page.context.closed


def test_a_dead_browser_is_relaunched_and_different_launch_options_get_their_own_browser():
    module, shared = make_module()
    run_test(module, {"width": 1, "height": 1})
    first = FakeSyncPlaywright.instances[0].browsers[0]
    first.connected = False
    run_test(module, {"width": 2, "height": 2})
    assert shared.launches == 2 and len(FakeSyncPlaywright.instances[0].browsers) == 2

    with module.sync_playwright() as playwright:
        proxy = playwright.chromium.launch(headless=True)            # no channel: a different launch request
        proxy.new_page()
    assert shared.launches == 3


def test_a_playwright_that_fails_to_start_leaves_nothing_half_started_for_shutdown_to_trip_over():
    class FailsOnce(FakeSyncPlaywright):
        attempts = 0

        def __enter__(self):
            FailsOnce.attempts += 1
            if FailsOnce.attempts == 1:
                raise RuntimeError("driver did not start")
            self.entered = True
            return super().__enter__()

        def __exit__(self, *exc):
            if not getattr(self, "entered", False):                  # what Playwright's own context manager does
                raise AttributeError("'PlaywrightContextManager' object has no attribute '_connection'")
            return super().__exit__(*exc)

    FailsOnce.attempts = 0
    FakeSyncPlaywright.instances = []
    module = SimpleNamespace(sync_playwright=FailsOnce)
    shared = browser_reuse.install(module)
    with module.sync_playwright() as playwright:
        with pytest.raises(RuntimeError, match="driver did not start"):
            playwright.chromium.launch(channel="chrome", headless=True)
        shared.shutdown()                                            # must not raise (there is nothing to exit)
        playwright.chromium.launch(channel="chrome", headless=True)  # and a later attempt starts afresh
    assert shared.launches == 1 and len(FakeSyncPlaywright.instances) == 1
    shared.shutdown()


def test_shutdown_closes_the_shared_browser_once_and_exits_playwright():
    module, shared = make_module()
    run_test(module, {"width": 1, "height": 1})
    manager_playwright = FakeSyncPlaywright.instances[0]
    shared.shutdown()
    assert manager_playwright.browsers[0].closed
    shared.shutdown()                                                # idempotent


def test_other_playwright_attributes_pass_through_to_the_real_object():
    module, _ = make_module()
    with module.sync_playwright() as playwright:
        assert playwright.firefox == "firefox-attribute"
