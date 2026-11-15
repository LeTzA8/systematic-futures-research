"""Opt-in (``--browser-reuse``): one Chromium per pytest process instead of one per test.

Every browser test starts ``sync_playwright()`` and launches its own Chromium, so a run with hundreds of them starts and kills
hundreds of browser process trees.  With ``--browser-reuse`` the first launch is kept and later ``sync_playwright()`` /
``chromium.launch()`` calls get thin stand-ins over it:

* ``browser.new_page(**options)`` creates a fresh **browser context** (own cookies, storage and cache, like a new profile) and a
  page in it; ``browser.new_context`` likewise;
* ``browser.close()`` closes the contexts that stand-in opened, not the shared browser; so does leaving ``with sync_playwright()``
  (for every browser launched in that block), as the real exit would end the browser and its pages;
* the shared browser is closed once, at the end of the pytest process (each pytest-xdist worker has its own).

Tests are not edited and see the same Playwright API.  A browser that has died is relaunched.  Without the flag nothing here
runs, so the default (and the certification run) is exactly what it was.
"""

from __future__ import annotations

from typing import Any


class SharedBrowsers:
    """The real Playwright and Chromium for this pytest process, created on first use."""

    def __init__(self, real_sync_playwright: Any) -> None:
        self._real = real_sync_playwright
        self._manager: Any = None
        self.playwright: Any = None
        self._browser: Any = None
        self._launch_key: tuple | None = None
        self.launches = 0

    def start(self) -> Any:
        if self.playwright is None:
            manager = self._real()
            self.playwright = manager.__enter__()                # if this raises nothing is kept: shutdown() has nothing half-started to exit
            self._manager = manager
        return self.playwright

    def browser(self, *args: Any, **kwargs: Any) -> Any:
        key = (args, tuple(sorted(kwargs.items())))
        alive = self._browser is not None and self._browser.is_connected()
        if not alive or key != self._launch_key:
            if self._browser is not None:
                try:
                    self._browser.close()
                except Exception:
                    pass
            self._browser = self.start().chromium.launch(*args, **kwargs)
            self._launch_key = key
            self.launches += 1
        return self._browser

    def shutdown(self) -> None:
        if self._browser is not None:
            try:
                self._browser.close()
            except Exception:
                pass
            self._browser = None
        if self._manager is not None:
            try:
                self._manager.__exit__(None, None, None)
            finally:
                self._manager = self.playwright = None


class ProxyBrowser:
    def __init__(self, real: Any) -> None:
        self._real = real
        self._contexts: list[Any] = []

    def new_context(self, **options: Any) -> Any:
        context = self._real.new_context(**options)
        self._contexts.append(context)
        return context

    def new_page(self, **options: Any) -> Any:
        return self.new_context(**options).new_page()

    def close(self) -> None:
        contexts, self._contexts = self._contexts, []
        for context in contexts:
            try:
                context.close()
            except Exception:
                pass                                   # already closed by the test

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


class ProxyChromium:
    def __init__(self, shared: SharedBrowsers) -> None:
        self._shared = shared
        self.launched: list[ProxyBrowser] = []

    def launch(self, *args: Any, **kwargs: Any) -> ProxyBrowser:
        browser = ProxyBrowser(self._shared.browser(*args, **kwargs))
        self.launched.append(browser)
        return browser


class ProxyPlaywright:
    def __init__(self, shared: SharedBrowsers) -> None:
        self._shared = shared
        self.chromium = ProxyChromium(shared)

    def dispose(self) -> None:
        """Close what this session opened, as leaving a real ``with sync_playwright()`` would."""
        for browser in self.chromium.launched:
            browser.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._shared.start(), name)


class ProxySyncPlaywright:
    def __init__(self, shared: SharedBrowsers) -> None:
        self._shared = shared
        self._playwright: ProxyPlaywright | None = None

    def __enter__(self) -> ProxyPlaywright:
        self._playwright = ProxyPlaywright(self._shared)
        return self._playwright

    def __exit__(self, *exc: object) -> None:
        # Without reuse, leaving the ``with`` kills the browser and every page.  Here the browser is shared, so close the
        # contexts this session opened: a fixture that fails after launching must not leave a live page behind.
        if self._playwright is not None:
            self._playwright.dispose()
            self._playwright = None


def install(playwright_sync_api: Any) -> SharedBrowsers:
    """Replace ``sync_playwright`` on the given ``playwright.sync_api`` module; returns the shared state."""
    shared = SharedBrowsers(playwright_sync_api.sync_playwright)
    playwright_sync_api.sync_playwright = lambda: ProxySyncPlaywright(shared)
    return shared
