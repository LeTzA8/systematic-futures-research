"""Pytest plugin: refuse any connection to the default research database (``data/research.duckdb``).

Load it with ``-p tests.db_guard`` (``scripts/guarded_pytest.py`` does).  It patches ``duckdb.connect`` the moment the plugin is
imported -- before any application module is collected -- and, being a plugin, it is also loaded by every pytest-xdist worker.
Only a file named ``research.duckdb`` inside a ``data`` directory is refused; in-memory and temporary databases are untouched.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

BLOCKED: list[str] = []
_real_connect = duckdb.connect


def _is_default_database(database: object) -> bool:
    try:
        path = Path(str(database))
    except Exception:
        return False
    return path.name == "research.duckdb" and "data" in path.parts


def guarded_connect(database=":memory:", *args, **kwargs):
    if str(database) != ":memory:" and _is_default_database(database):
        BLOCKED.append(str(database))
        raise RuntimeError(f"GUARD: refusing to open the default research database: {database}")
    return _real_connect(database, *args, **kwargs)


duckdb.connect = guarded_connect


def pytest_terminal_summary(terminalreporter) -> None:
    terminalreporter.write_line(f"GUARD: default research database open attempts blocked (this process) = {len(BLOCKED)}")
