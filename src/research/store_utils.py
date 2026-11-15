"""Tiny helpers shared by the additive research stores.

Reads must never create anything: a GET endpoint (or any reader) asks ``table_exists`` first and treats a store that
was never written as empty.  Only the explicit save paths create their table.
"""

from __future__ import annotations

import duckdb


def table_exists(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    """Whether a main-schema table or view exists (a read-only catalog lookup)."""
    row = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'main' AND table_name = ?", [name]
    ).fetchone()
    return bool(row and row[0])
