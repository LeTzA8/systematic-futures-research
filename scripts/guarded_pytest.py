"""Run pytest with a hard guard against opening the default research database.

    python scripts/guarded_pytest.py tests/replay -q

Some tests call ``init_research_db()`` or ``get_dashboard_db()`` with their default path, which creates or modifies
``data/research.duckdb`` inside the repository.  On a machine without the authoritative data that silently creates a placeholder
database.  This launcher loads ``tests/db_guard.py`` as a plugin before any application code is imported (and, because it is a
plugin, in every pytest-xdist worker too): a connection to a file named ``research.duckdb`` inside a ``data`` directory raises, so
a test that reaches the default database fails loudly instead of touching it.  In-memory and temporary databases are unaffected.

Intended for local development.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str]) -> int:
    sys.path.insert(0, str(ROOT))
    import pytest
    return int(pytest.main(["-p", "tests.db_guard", *(argv or [str(ROOT / "tests")])]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
