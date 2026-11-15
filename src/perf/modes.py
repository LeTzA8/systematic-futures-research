"""Which implementation runs: the serial reference (default) or an accelerated path.

Performance settings are deliberately *not* part of any study request: a request's digest is its identity (``BASE-``,
``EXIT-``, ``SENS-``, ``NBBE-``, ``AUT-`` ...), and choosing a faster way to compute the same numbers must never change a
result's identity.  The mode is process configuration instead:

    BACKTEST_PERF_MODE       reference (default) | fast | parallel
    BACKTEST_PERF_WORKERS    worker processes for ``parallel`` (default: chosen by the resource controller)
    BACKTEST_RESOURCE_PROFILE  quiet | balanced (default) | maximum   (see ``src.perf.resources``)

``reference``  the authoritative serial code, byte for byte what ran before this package existed.
``fast``       the same studies, with the exact-parity account kernel (``account_fast``) in the serial trial loop.
``parallel``   ``fast`` plus bounded worker processes over independent random trials.

Nothing selects ``parallel`` or ``maximum`` automatically.  Tests and tools override the environment with
``override(...)``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
import os
import threading
from typing import Iterator

MODE_REFERENCE = "reference"
MODE_FAST = "fast"
MODE_PARALLEL = "parallel"
MODES = (MODE_REFERENCE, MODE_FAST, MODE_PARALLEL)

ENV_MODE = "BACKTEST_PERF_MODE"
ENV_WORKERS = "BACKTEST_PERF_WORKERS"
ENV_PROFILE = "BACKTEST_RESOURCE_PROFILE"


class PerfConfigError(ValueError):
    """An unrecognised performance setting.  Silent fallback would hide which implementation produced a result."""


@dataclass(frozen=True)
class PerfSettings:
    mode: str = MODE_REFERENCE
    workers: int | None = None          # None: let the resource controller decide (parallel mode only)
    profile: str = "balanced"

    @property
    def fast(self) -> bool:
        return self.mode in (MODE_FAST, MODE_PARALLEL)

    @property
    def parallel(self) -> bool:
        return self.mode == MODE_PARALLEL


_lock = threading.Lock()
_override: PerfSettings | None = None


def _from_environment() -> PerfSettings:
    mode = os.environ.get(ENV_MODE, MODE_REFERENCE).strip().lower() or MODE_REFERENCE
    if mode not in MODES:
        raise PerfConfigError(f"{ENV_MODE}={mode!r} is not one of {', '.join(MODES)}")
    raw_workers = os.environ.get(ENV_WORKERS, "").strip()
    workers: int | None = None
    if raw_workers:
        try:
            workers = int(raw_workers)
        except ValueError as exc:
            raise PerfConfigError(f"{ENV_WORKERS}={raw_workers!r} is not an integer") from exc
        if workers < 1:
            raise PerfConfigError(f"{ENV_WORKERS} must be at least 1")
    profile = os.environ.get(ENV_PROFILE, "balanced").strip().lower() or "balanced"
    return PerfSettings(mode=mode, workers=workers, profile=profile)


def current() -> PerfSettings:
    """The settings in force now: an active ``override`` if any, else the environment (read on every call)."""
    with _lock:
        if _override is not None:
            return _override
    return _from_environment()


@contextmanager
def override(mode: str | None = None, *, workers: int | None = None, profile: str | None = None) -> Iterator[PerfSettings]:
    """Force settings for the duration of a ``with`` block (tests, benchmarks, tools).  Not nestable across threads."""
    global _override
    base = current()
    if mode is not None and mode not in MODES:
        raise PerfConfigError(f"unknown performance mode {mode!r}")
    settings = replace(base, **{k: v for k, v in (("mode", mode), ("workers", workers), ("profile", profile)) if v is not None})
    with _lock:
        previous, _override = _override, settings
    try:
        yield settings
    finally:
        with _lock:
            _override = previous
