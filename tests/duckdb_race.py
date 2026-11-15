"""Deterministic collision harness for DuckDB catalog DDL.

A catalog write-write conflict needs two transactions that both alter the same catalog entry before either commits.
Racing threads against each other only produces that by luck, so the harness makes the overlap certain instead: the
first thread to execute a matching statement runs it inside an explicit transaction and holds that transaction open
until every other thread has *attempted* the same statement (or ``hold_seconds`` pass).  Code that issues the DDL
concurrently therefore collides on every run; code that serialises it or skips it never reaches the second attempt, so
the holder simply waits out ``hold_seconds`` and commits.

Everything goes through :class:`ProbedCursor`, which forwards to a real DuckDB cursor, so the conflicts it provokes are
DuckDB's own.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any

DDL_STATEMENT = re.compile(r"^\s*(CREATE|ALTER|DROP)\b", re.IGNORECASE)
VIEW_REPLACEMENT = re.compile(r"CREATE\s+OR\s+REPLACE\s+VIEW\s+v_all_execution_outcomes\b", re.IGNORECASE)


class CollisionProbe:
    """Shared state of one collision experiment: which statements ran, how many collided, what failed."""

    def __init__(self, pattern: re.Pattern[str] = VIEW_REPLACEMENT, *, parties: int = 2, hold_seconds: float = 1.0) -> None:
        self.pattern = pattern
        self.parties = parties
        self.hold_seconds = hold_seconds
        self.statements: list[str] = []
        self.attempts = 0       # matching statements started
        self.settled = 0        # matching statements that finished (succeeded or failed) inside their transaction
        self.failures: list[BaseException] = []
        self._cond = threading.Condition()

    # -- bookkeeping --------------------------------------------------------------------------------------------
    def record(self, sql: str) -> None:
        with self._cond:
            self.statements.append(sql)

    def started(self) -> None:
        with self._cond:
            self.attempts += 1

    def finished(self, error: BaseException | None) -> None:
        with self._cond:
            self.settled += 1
            if error is not None:
                self.failures.append(error)
            self._cond.notify_all()

    def hold_open(self) -> None:
        """Keep the caller's uncommitted transaction alive until the other parties have collided (or time runs out)."""
        with self._cond:
            self._cond.wait_for(lambda: self.settled >= self.parties, timeout=self.hold_seconds)

    # -- views of the experiment --------------------------------------------------------------------------------
    @property
    def conflicts(self) -> list[BaseException]:
        return [e for e in self.failures if "write-write conflict" in str(e)]

    def ddl_statements(self) -> list[str]:
        """Every catalog-writing statement that went through a probed cursor, matching or not."""
        with self._cond:
            return [s for s in self.statements if DDL_STATEMENT.match(s)]

    def wrap(self, cursor: Any) -> "ProbedCursor":
        return ProbedCursor(cursor, self)


class ProbedCursor:
    """A DuckDB cursor whose ``execute`` reports to a :class:`CollisionProbe` and forces matching DDL to overlap."""

    def __init__(self, cursor: Any, probe: CollisionProbe) -> None:
        self._cursor = cursor
        self._probe = probe

    def __getattr__(self, name: str) -> Any:
        return getattr(self._cursor, name)

    def cursor(self) -> "ProbedCursor":
        return ProbedCursor(self._cursor.cursor(), self._probe)

    def execute(self, query: str, *args: Any, **kwargs: Any) -> Any:
        probe = self._probe
        probe.record(query)
        if not probe.pattern.search(query):
            return self._cursor.execute(query, *args, **kwargs)

        probe.started()
        self._cursor.execute("BEGIN TRANSACTION")
        try:
            result = self._cursor.execute(query, *args, **kwargs)
        except BaseException as exc:
            probe.finished(exc)
            self._cursor.execute("ROLLBACK")
            raise
        probe.finished(None)
        probe.hold_open()
        self._cursor.execute("COMMIT")
        return result


class ProbedConnection:
    """Stand-in for the dashboard's shared connection: every ``cursor()`` it hands out is probed."""

    def __init__(self, connection: Any, probe: CollisionProbe) -> None:
        self._connection = connection
        self._probe = probe

    def cursor(self) -> ProbedCursor:
        return self._probe.wrap(self._connection.cursor())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


def run_concurrently(workers: list, *, timeout: float = 60.0) -> list:
    """Start every callable at the same instant; return ``[(result, error), ...]`` in worker order.

    Fails the test (rather than hanging it) if any worker is still running after ``timeout`` seconds.
    """
    barrier = threading.Barrier(len(workers))
    outcomes: list = [(None, None)] * len(workers)

    def runner(index: int, fn) -> None:
        barrier.wait()
        try:
            outcomes[index] = (fn(), None)
        except BaseException as exc:  # reported to the caller, never swallowed
            outcomes[index] = (None, exc)

    threads = [threading.Thread(target=runner, args=(i, fn), daemon=True) for i, fn in enumerate(workers)]
    deadline = time.monotonic() + timeout
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    stuck = [t for t in threads if t.is_alive()]
    assert not stuck, f"{len(stuck)} concurrent worker(s) did not finish within {timeout}s (deadlock?)"
    return outcomes
