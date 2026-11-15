"""Storage contract for the derived ``setup_features`` table.

Kept free of signal / market-data imports so read-side consumers (the
results slicer, the dashboard) can depend on it cheaply. The builder lives in
``src.research.setup_features``.

``setup_features`` is derived, rebuildable research data: one row per
canonical ``setup_id``, fully reproducible from canonical_setups.parquet plus
canonical 1m bars. It is never canonical truth and never written back into
the canonical Parquet.
"""

from __future__ import annotations

from typing import Any

import duckdb
import pandas as pd

# Bump whenever any feature formula, window or NULL policy changes. Readers
# join only rows carrying the current version, so rows from an older formula
# are never silently mixed with new ones.
FEATURE_VERSION = "v1"

SETUP_FEATURES_TABLE = "setup_features"
SETUP_FEATURES_BUILD_TABLE = "setup_features_build"

# (column, DuckDB type) for every derived feature, in table order.
# risk_ticks is deliberately absent: it is canonical and read from the setups
# view, never duplicated here.
FEATURE_COLUMN_TYPES: tuple[tuple[str, str], ...] = (
    ("minutes_since_open", "INTEGER"),
    ("return_30m", "DOUBLE"),
    ("range_60m_ticks", "INTEGER"),
)
FEATURE_COLUMNS: tuple[str, ...] = tuple(name for name, _ in FEATURE_COLUMN_TYPES)
TABLE_COLUMNS: tuple[str, ...] = ("setup_id", "feature_version", *FEATURE_COLUMNS)


def _table_ddl(create: str) -> str:
    feature_cols = ",\n    ".join(f"{name} {sql_type}" for name, sql_type in FEATURE_COLUMN_TYPES)
    return f"""
        {create} {SETUP_FEATURES_TABLE} (
            setup_id VARCHAR PRIMARY KEY,
            feature_version VARCHAR NOT NULL,
            {feature_cols}
        )
    """


def _build_table_ddl(create: str) -> str:
    return f"""
        {create} {SETUP_FEATURES_BUILD_TABLE} (
            feature_version VARCHAR NOT NULL,
            built_at TIMESTAMPTZ NOT NULL,
            canonical_setups INTEGER NOT NULL,
            feature_rows INTEGER NOT NULL,
            canonical_setups_sha256 VARCHAR,
            signal_version VARCHAR,
            build_seconds DOUBLE,
            report_json VARCHAR
        )
    """


def init_setup_features_table(con: duckdb.DuckDBPyConnection) -> None:
    """Ensure the (possibly empty) derived tables exist so readers can LEFT JOIN."""
    try:
        con.execute(_table_ddl("CREATE TABLE IF NOT EXISTS"))
        con.execute(_build_table_ddl("CREATE TABLE IF NOT EXISTS"))
    except Exception as exc:
        if "read-only" in str(exc).lower() or "readonly" in str(exc).lower():
            return
        raise


def replace_setup_features(
    con: duckdb.DuckDBPyConnection,
    rows: pd.DataFrame,
    build_record: dict[str, Any],
) -> None:
    """Atomically replace the whole derived table with ``rows``.

    Drop + create + insert run in one transaction, so readers see either the
    previous complete build or the new complete build, never a mix.
    """
    frame = pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
    build_frame = pd.DataFrame([build_record])
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(f"DROP TABLE IF EXISTS {SETUP_FEATURES_TABLE}")
        con.execute(f"DROP TABLE IF EXISTS {SETUP_FEATURES_BUILD_TABLE}")
        con.execute(_table_ddl("CREATE TABLE"))
        con.execute(_build_table_ddl("CREATE TABLE"))
        con.register("_setup_features_incoming", frame)
        con.execute(
            f"INSERT INTO {SETUP_FEATURES_TABLE} ({', '.join(TABLE_COLUMNS)}) "
            f"SELECT {', '.join(TABLE_COLUMNS)} FROM _setup_features_incoming"
        )
        con.unregister("_setup_features_incoming")
        con.register("_setup_features_build_incoming", build_frame)
        con.execute(
            f"INSERT INTO {SETUP_FEATURES_BUILD_TABLE} "
            "SELECT feature_version, built_at, canonical_setups, feature_rows, "
            "canonical_setups_sha256, signal_version, build_seconds, report_json "
            "FROM _setup_features_build_incoming"
        )
        con.unregister("_setup_features_build_incoming")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def setup_features_status(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Describe whether current-version features are available to readers."""
    init_setup_features_table(con)
    current_rows = con.execute(
        f"SELECT count(*) FROM {SETUP_FEATURES_TABLE} WHERE feature_version = ?",
        [FEATURE_VERSION],
    ).fetchone()[0]
    total_rows = con.execute(f"SELECT count(*) FROM {SETUP_FEATURES_TABLE}").fetchone()[0]
    build = con.execute(
        f"SELECT feature_version, built_at FROM {SETUP_FEATURES_BUILD_TABLE} "
        "ORDER BY built_at DESC LIMIT 1"
    ).fetchone()

    if current_rows > 0:
        message = None
    elif total_rows > 0:
        message = (
            f"setup_features holds an outdated feature_version; current is {FEATURE_VERSION}. "
            "Rebuild: python -m src.cli build-setup-features"
        )
    else:
        message = "setup_features has not been built. Run: python -m src.cli build-setup-features"

    return {
        "available": current_rows > 0,
        "feature_version": FEATURE_VERSION,
        "rows": int(current_rows),
        "built_at": str(build[1]) if build else None,
        "message": message,
    }
