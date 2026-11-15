"""DuckDB query and research layer.

Provides SQL views over canonical Parquet bars and setups, plus convenience helpers
for retrieving synchronized market windows around any detected setup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "research.duckdb"
DEFAULT_SETUPS_PARQUET = PROJECT_ROOT / "data" / "setups" / "canonical_setups.parquet"
DEFAULT_BARS_1M_PATTERN = PROJECT_ROOT / "data" / "bars" / "1m" / "**" / "*.parquet"
DEFAULT_BARS_1S_PATTERN = PROJECT_ROOT / "data" / "bars" / "1s" / "**" / "*.parquet"


def create_setups_sequenced_view(con: duckdb.DuckDBPyConnection, source: str = "setups") -> None:
    """Create the `setups_sequenced` derived research view over an existing `setups` relation.

    Adds a per-session `setup_sequence` column without mutating canonical_setups.parquet.
    Ordering is deterministic: PARTITION BY session_date ORDER BY order_creation_ts ASC,
    setup_id ASC (setup_id as a tie-breaker for any identical order_creation_ts).
    """
    con.execute(
        f"""
        CREATE OR REPLACE VIEW setups_sequenced AS
        SELECT
            s.*,
            ROW_NUMBER() OVER (
                PARTITION BY s.session_date
                ORDER BY s.order_creation_ts ASC, s.setup_id ASC
            ) AS setup_sequence
        FROM {source} s
        """
    )


def init_research_db(
    db_path: str | Path = DEFAULT_DB_PATH,
    *,
    setups_path: str | Path = DEFAULT_SETUPS_PARQUET,
    bars_1m_pattern: str | Path = DEFAULT_BARS_1M_PATTERN,
    bars_1s_pattern: str | Path = DEFAULT_BARS_1S_PATTERN,
) -> duckdb.DuckDBPyConnection:
    """Initialize DuckDB database and create interactive SQL views over Parquet."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))

    setups_p = Path(setups_path).resolve().as_posix()
    if Path(setups_path).is_file():
        con.execute(f"CREATE VIEW IF NOT EXISTS setups AS SELECT * FROM read_parquet('{setups_p}')")
        create_setups_sequenced_view(con)

    bars_1m_p = Path(bars_1m_pattern).resolve().as_posix()
    # Check if any 1m parquet exists
    bars_1m_parent = Path(bars_1m_pattern).parents[1]
    if bars_1m_parent.exists() and any(bars_1m_parent.rglob("*.parquet")):
        con.execute(f"CREATE VIEW IF NOT EXISTS bars_1m AS SELECT * FROM read_parquet('{bars_1m_p}', hive_partitioning=1)")

    bars_1s_p = Path(bars_1s_pattern).resolve().as_posix()
    bars_1s_parent = Path(bars_1s_pattern).parents[1]
    if bars_1s_parent.exists() and any(bars_1s_parent.rglob("*.parquet")):
        con.execute(f"CREATE VIEW IF NOT EXISTS bars_1s AS SELECT * FROM read_parquet('{bars_1s_p}', hive_partitioning=1)")

    return con


def get_setup_context(
    con: duckdb.DuckDBPyConnection,
    setup_id: str,
    *,
    lookback_minutes: int = 30,
    lookforward_minutes: int = 120,
    resolution: str = "1m",
) -> dict[str, Any]:
    """Retrieve setup record and surrounding market bars for visualization or audit."""
    setup_df = con.execute(
        "SELECT * FROM setups WHERE setup_id = ?", [setup_id]
    ).df()
    if setup_df.empty:
        raise KeyError(f"Setup '{setup_id}' not found in setups view")

    setup = setup_df.iloc[0].to_dict()
    signal_ts = pd.Timestamp(setup["signal_ts"])
    order_ts = pd.Timestamp(setup["order_creation_ts"])

    start_ts = signal_ts - pd.Timedelta(minutes=lookback_minutes)
    end_ts = order_ts + pd.Timedelta(minutes=lookforward_minutes)

    view_name = "bars_1m" if resolution == "1m" else "bars_1s"
    bars_query = f"""
        SELECT *
        FROM {view_name}
        WHERE ts_event >= ? AND ts_event <= ?
        ORDER BY ts_event, instrument
    """
    bars_df = con.execute(bars_query, [start_ts, end_ts]).df()

    nq_bars = bars_df[bars_df["instrument"] == "NQ"].copy().reset_index(drop=True)
    es_bars = bars_df[bars_df["instrument"] == "ES"].copy().reset_index(drop=True)

    return {
        "setup": setup,
        "nq_bars": nq_bars,
        "es_bars": es_bars,
        "resolution": resolution,
    }
