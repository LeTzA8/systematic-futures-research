"""Process-level serialization of the users of the stored replay tables.

DuckDB allows one writer per row set and the replay tables are written by long background jobs, so the dashboard keeps the
storage safe by never overlapping a replay WRITE with anything else that uses the same tables:

* a replay coverage build takes the guard EXCLUSIVELY for its whole run;
* an Automation run holds it SHARED for its whole run (it reads stored replay and must not see it change underneath).

Many shared holders may coexist; an exclusive holder excludes everyone.  Acquisition never blocks: a refused claim raises
:class:`ReplayStoreBusyError` naming who holds the store, and the caller reports it (HTTP 409) instead of queueing a second
writer behind the first.
"""

from __future__ import annotations

import threading
from typing import Optional

OWNER_COVERAGE_BUILD = "replay_coverage"
OWNER_AUTOMATION = "automation"
OWNER_AUTOMATION_SYNC = "automation_sync"      # the synchronous (test / in-memory) run inside a request; never the background job's slot

_OWNER_LABELS = {
    OWNER_COVERAGE_BUILD: "A replay coverage build", OWNER_AUTOMATION: "An Automation run", OWNER_AUTOMATION_SYNC: "An Automation run",
}


class ReplayStoreBusyError(RuntimeError):
    """The replay store is in use by a conflicting job (``holder`` names it)."""

    def __init__(self, message: str, holder: Optional[str] = None) -> None:
        super().__init__(message)
        self.holder = holder


def _describe(owner: str) -> str:
    return _OWNER_LABELS.get(owner, owner)


class ReplayStoreGuard:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._exclusive: Optional[str] = None
        self._shared: set[str] = set()

    def acquire_exclusive(self, owner: str) -> None:
        with self._lock:
            if self._exclusive is not None:
                raise ReplayStoreBusyError(f"{_describe(self._exclusive)} is already writing the replay store.", self._exclusive)
            if self._shared:
                holder = sorted(self._shared)[0]
                raise ReplayStoreBusyError(
                    f"{_describe(holder)} is using the replay store; wait for it to finish (or cancel it) before building replay.",
                    holder,
                )
            self._exclusive = owner

    def acquire_shared(self, owner: str) -> None:
        with self._lock:
            if self._exclusive is not None:
                raise ReplayStoreBusyError(
                    f"{_describe(self._exclusive)} is writing the replay store; wait for it to finish before starting this.",
                    self._exclusive,
                )
            self._shared.add(owner)

    def release(self, owner: str) -> None:
        with self._lock:
            if self._exclusive == owner:
                self._exclusive = None
            self._shared.discard(owner)

    def holders(self) -> dict[str, list[str]]:
        with self._lock:
            return {"exclusive": [self._exclusive] if self._exclusive else [], "shared": sorted(self._shared)}

    def writer(self) -> Optional[str]:
        with self._lock:
            return self._exclusive

    def reset_for_tests(self) -> None:
        with self._lock:
            self._exclusive = None
            self._shared.clear()


replay_store_guard = ReplayStoreGuard()

__all__ = [
    "OWNER_AUTOMATION", "OWNER_AUTOMATION_SYNC", "OWNER_COVERAGE_BUILD", "ReplayStoreBusyError", "ReplayStoreGuard", "replay_store_guard",
]
