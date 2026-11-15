"""Database queries, timezone helpers, timeframe aggregation, and review storage.

Provides canonical data access over Parquet bars and setups via DuckDB,
with explicit clock-aligned higher-timeframe aggregation and SGT presentation formatting.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from src.research_db import (
    DEFAULT_DB_PATH,
    init_research_db,
)

SINGAPORE_TZ = "Asia/Singapore"

SUPPORTED_TIMEFRAMES = ("1s", "1m", "5m", "15m", "30m", "1h")

# Explicit clock alignment intervals for DuckDB time_bucket
# Origin is fixed to 2000-01-01 00:00:00 UTC (an exact hour/day boundary)
TIMEFRAME_INTERVAL_MAP = {
    "5m": "5 minutes",
    "15m": "15 minutes",
    "30m": "30 minutes",
    "1h": "1 hour",
}
CLOCK_ALIGNMENT_ORIGIN = "2000-01-01 00:00:00+00"


def init_setup_reviews_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS setup_reviews (
            setup_id VARCHAR PRIMARY KEY,
            review_status VARCHAR NOT NULL,
            review_notes VARCHAR,
            reviewed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def get_dashboard_db(db_path: str | Path = DEFAULT_DB_PATH) -> duckdb.DuckDBPyConnection:
    """Initialize research database connection with UTC settings and reviews/results tables."""
    con = init_research_db(db_path=db_path)
    con.execute("SET TimeZone='UTC'")
    init_setup_reviews_table(con)
    from src.replay.results import init_results_table
    from src.research.feature_schema import init_setup_features_table
    init_results_table(con)
    init_setup_features_table(con)
    return con


def utc_to_sgt(ts: Any) -> pd.Timestamp:
    """Convert any UTC timestamp (aware or naive UTC) to Asia/Singapore."""
    if ts is None or pd.isna(ts):
        raise ValueError("Timestamp cannot be null or NaN")
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert(SINGAPORE_TZ)


def format_sgt_display(ts: Any) -> str:
    """Format timestamp in Singapore Time like: '22 Sep 2026, 21:34 SGT'."""
    sgt = utc_to_sgt(ts)
    return sgt.strftime("%d %b %Y, %H:%M SGT")


def format_sgt_time_only(ts: Any) -> str:
    """Format timestamp time-of-day in Singapore Time like: '21:34 SGT'."""
    sgt = utc_to_sgt(ts)
    return sgt.strftime("%H:%M SGT")


def get_bucket_start(ts: Any, timeframe: str) -> pd.Timestamp:
    """Calculate the deterministic clock-aligned bucket start for a timestamp.

    Clock Alignment Conventions:
      - 1s:  Truncated to the second (HH:MM:SS)
      - 1m:  Truncated to the minute (HH:MM:00)
      - 5m:  Floor to 5-minute clock boundary (e.g. 09:30, 09:35, 09:40)
      - 15m: Floor to 15-minute clock boundary (e.g. 09:30, 09:45, 10:00)
      - 30m: Floor to 30-minute clock boundary (e.g. 09:30, 10:00, 10:30)
      - 1h:  Floor to top of the hour (e.g. 09:00, 10:00, 11:00)

    This python logic produces the EXACT same bucket boundaries as DuckDB's:
      time_bucket(INTERVAL '<N> minutes', ts, TIMESTAMP '2000-01-01 00:00:00+00'::TIMESTAMPTZ)
    """
    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(f"Unsupported timeframe: '{timeframe}'. Must be one of {SUPPORTED_TIMEFRAMES}")

    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    else:
        t = t.tz_convert("UTC")

    if timeframe == "1s":
        return t.replace(microsecond=0)
    elif timeframe == "1m":
        return t.replace(second=0, microsecond=0)
    elif timeframe == "5m":
        m = (t.minute // 5) * 5
        return t.replace(minute=m, second=0, microsecond=0)
    elif timeframe == "15m":
        m = (t.minute // 15) * 15
        return t.replace(minute=m, second=0, microsecond=0)
    elif timeframe == "30m":
        m = (t.minute // 30) * 30
        return t.replace(minute=m, second=0, microsecond=0)
    elif timeframe == "1h":
        return t.replace(minute=0, second=0, microsecond=0)
    raise ValueError(f"Unhandled timeframe {timeframe}")


def setup_exists(con: duckdb.DuckDBPyConnection, setup_id: str) -> bool:
    '''Return whether setup_id exists in the canonical setup population.'''
    row = con.execute(
        'SELECT EXISTS(SELECT 1 FROM setups WHERE setup_id = ?)',
        [setup_id],
    ).fetchone()
    return bool(row[0]) if row else False


def get_canonical_setup_navigation(
    con: duckdb.DuckDBPyConnection,
    setup_id: str | None = None,
    review_status: str | None = None,
) -> dict[str, Any]:
    '''Return a bounded navigation window over all canonical setups.

    The stable order matches the classic setup selector. Window functions
    expose position/count and adjacent ids without transferring every setup.
    '''
    init_setup_reviews_table(con)
    norm_review = (review_status or "").strip().lower()
    pop_join = ""
    pop_where = ""
    pop_params: list[Any] = []
    if norm_review and norm_review != "all":
        pop_join = "LEFT JOIN setup_reviews r ON s.setup_id = r.setup_id"
        if norm_review == "unreviewed":
            pop_where = "WHERE r.review_status IS NULL OR TRIM(r.review_status) = ''"
        else:
            pop_join = "JOIN setup_reviews r ON s.setup_id = r.setup_id"
            pop_where = "WHERE LOWER(r.review_status) = ?"
            pop_params.append(norm_review)

    selector = 'o.setup_id = ?' if setup_id else 'o.position = 1'
    params: list[Any] = [*pop_params, setup_id] if setup_id else pop_params
    row = con.execute(
        f'''
        WITH population AS (
            SELECT s.setup_id, s.signal_ts
            FROM setups s
            {pop_join}
            {pop_where}
        ),
        ordered AS (
            SELECT
                setup_id,
                row_number() OVER (ORDER BY signal_ts, setup_id) AS position,
                lag(setup_id) OVER (ORDER BY signal_ts, setup_id) AS previous_setup_id,
                lead(setup_id) OVER (ORDER BY signal_ts, setup_id) AS next_setup_id
            FROM population
        ),
        summary AS (
            SELECT
                count(*) AS population_count,
                (SELECT setup_id FROM population ORDER BY signal_ts, setup_id LIMIT 1) AS first_setup_id,
                (SELECT setup_id FROM population ORDER BY signal_ts DESC, setup_id DESC LIMIT 1) AS last_setup_id
            FROM population
        )
        SELECT
            summary.population_count,
            summary.first_setup_id,
            summary.last_setup_id,
            o.setup_id,
            o.position,
            o.previous_setup_id,
            o.next_setup_id
        FROM summary
        LEFT JOIN ordered o ON {selector}
        ''',
        params,
    ).fetchone()

    count = int(row[0] or 0) if row else 0
    current = row[3] if row else None
    return {
        'source': 'all',
        'count': count,
        'position': int(row[4]) if row and row[4] is not None else None,
        'setup_id': current,
        'previous_setup_id': row[5] if row else None,
        'next_setup_id': row[6] if row else None,
        'first_setup_id': row[1] if row else None,
        'last_setup_id': row[2] if row else None,
        'in_population': current is not None,
        'review_status': norm_review if norm_review and norm_review != 'all' else None,
    }


def get_random_canonical_setup(
    con: duckdb.DuckDBPyConnection,
    review_status: str | None = None,
) -> str | None:
    '''Return a random setup_id from canonical setups (filtered by review_status if specified).'''
    init_setup_reviews_table(con)
    norm_review = (review_status or "").strip().lower()
    pop_join = ""
    pop_where = ""
    pop_params: list[Any] = []
    if norm_review and norm_review != "all":
        pop_join = "LEFT JOIN setup_reviews r ON s.setup_id = r.setup_id"
        if norm_review == "unreviewed":
            pop_where = "WHERE r.review_status IS NULL OR TRIM(r.review_status) = ''"
        else:
            pop_join = "JOIN setup_reviews r ON s.setup_id = r.setup_id"
            pop_where = "WHERE LOWER(r.review_status) = ?"
            pop_params.append(norm_review)
    query = f'''
        SELECT s.setup_id
        FROM setups s
        {pop_join}
        {pop_where}
        ORDER BY random()
        LIMIT 1
    '''
    row = con.execute(query, pop_params).fetchone()
    return str(row[0]) if row and row[0] is not None else None


def get_slice_setups(
    con: duckdb.DuckDBPyConnection,
    target_r: float,
    filters: list[dict[str, Any]] | None,
    *,
    execution_model_version: str = "v1",
    resolution: str = "1m",
    direction_mode: str = "original",
) -> pd.DataFrame:
    """Setup summaries of a Results Explorer population, in navigator order.

    The population comes from `population_query`, the same join and filter
    definitions `slice_population` counts, so the navigator walks exactly the
    setups behind the Explorer's statistics.
    """
    from src.replay.slicing import population_query, validate_filters

    valid = validate_filters(filters)

    norm_dir = str(direction_mode).strip().lower()
    results_table = "reverse_fixed_r_results" if norm_dir == "reverse" else "fixed_r_results"

    inner_sql, params = population_query(
        "s.setup_id, s.session_date, s.side, s.instrument, s.signal_ts",
        target_r,
        filters,
        execution_model_version,
        resolution,
        results_table=results_table,
    )
    query = f"""
        SELECT p.*, rv.review_status
        FROM ({inner_sql}) p
        LEFT JOIN setup_reviews rv ON rv.setup_id = p.setup_id
        ORDER BY p.signal_ts, p.setup_id
    """
    return con.execute(query, params).df()


def get_slice_setups_page(
    con: duckdb.DuckDBPyConnection,
    target_r: float,
    filters: list[dict[str, Any]] | None,
    *,
    limit: int,
    offset: int = 0,
    execution_model_version: str = 'v1',
    resolution: str = '1m',
    direction_mode: str = 'original',
) -> tuple[pd.DataFrame, int]:
    '''Return one bounded page from the exact Results Explorer population.

    This is separate from get_slice_setups so table callers can request a bounded
    page while navigation/API callers can retain the complete stored population.
    '''
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 200:
        raise ValueError('limit must be an integer between 1 and 200')
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError('offset must be a non-negative integer')

    from src.replay.slicing import population_query, validate_filters

    valid = validate_filters(filters)
    normalized = [item.to_dict() for item in valid]

    norm_dir = str(direction_mode).strip().lower()
    results_table = 'reverse_fixed_r_results' if norm_dir == 'reverse' else 'fixed_r_results'
    select_sql = '''
        s.setup_id, s.session_date, s.side, s.instrument,
        s.signal_ts,
        r.outcome, r.exit_reason,
        CASE
            WHEN r.outcome = 'WIN' THEN r.effective_target_r
            WHEN r.outcome = 'LOSS' THEN -1.0
            ELSE NULL
        END AS r_multiple
    '''
    inner_sql, params = population_query(
        select_sql,
        target_r,
        normalized,
        execution_model_version,
        resolution,
        results_table=results_table,
    )
    total_row = con.execute(f'SELECT count(*) FROM ({inner_sql}) population', params).fetchone()
    total = int(total_row[0] or 0) if total_row else 0
    page = con.execute(
        f'''
        SELECT p.*, rv.review_status
        FROM ({inner_sql}) p
        LEFT JOIN setup_reviews rv ON rv.setup_id = p.setup_id
        ORDER BY p.signal_ts, p.setup_id
        LIMIT ? OFFSET ?
        ''',
        [*params, limit, offset],
    ).df()
    return page, total


def get_slice_setup_navigation(
    con: duckdb.DuckDBPyConnection,
    target_r: float,
    filters: list[dict[str, Any]] | None,
    *,
    setup_id: str | None = None,
    execution_model_version: str = 'v1',
    resolution: str = '1m',
    direction_mode: str = 'original',
    review_status: str | None = None,
) -> dict[str, Any]:
    '''Return adjacent ids and position inside an authoritative slice population.'''
    from src.replay.slicing import (
        build_filter_description,
        build_filter_id,
        population_query,
        validate_filters,
    )

    init_setup_reviews_table(con)
    valid = validate_filters(filters)
    normalized = [item.to_dict() for item in valid]

    norm_dir = str(direction_mode).strip().lower()
    results_table = 'reverse_fixed_r_results' if norm_dir == 'reverse' else 'fixed_r_results'
    inner_sql, params = population_query(
        's.setup_id, s.signal_ts',
        target_r,
        normalized,
        execution_model_version,
        resolution,
        results_table=results_table,
    )
    norm_review = (review_status or "").strip().lower()
    pop_join = ""
    pop_where = ""
    pop_review_params: list[Any] = []
    if norm_review and norm_review != "all":
        pop_join = "LEFT JOIN setup_reviews r ON p.setup_id = r.setup_id"
        if norm_review == "unreviewed":
            pop_where = "WHERE r.review_status IS NULL OR TRIM(r.review_status) = ''"
        else:
            pop_join = "JOIN setup_reviews r ON p.setup_id = r.setup_id"
            pop_where = "WHERE LOWER(r.review_status) = ?"
            pop_review_params.append(norm_review)

    selector = 'o.setup_id = ?' if setup_id else 'o.position = 1'
    query_params = [*params, *pop_review_params, setup_id] if setup_id else [*params, *pop_review_params]
    row = con.execute(
        f'''
        WITH raw_pop AS ({inner_sql}),
        population AS (
            SELECT p.setup_id, p.signal_ts
            FROM raw_pop p
            {pop_join}
            {pop_where}
        ),
        ordered AS (
            SELECT
                setup_id,
                row_number() OVER (ORDER BY signal_ts, setup_id) AS position,
                lag(setup_id) OVER (ORDER BY signal_ts, setup_id) AS previous_setup_id,
                lead(setup_id) OVER (ORDER BY signal_ts, setup_id) AS next_setup_id
            FROM population
        ),
        summary AS (
            SELECT
                count(*) AS population_count,
                (SELECT setup_id FROM population ORDER BY signal_ts, setup_id LIMIT 1) AS first_setup_id,
                (SELECT setup_id FROM population ORDER BY signal_ts DESC, setup_id DESC LIMIT 1) AS last_setup_id
            FROM population
        )
        SELECT
            summary.population_count,
            summary.first_setup_id,
            summary.last_setup_id,
            o.setup_id,
            o.position,
            o.previous_setup_id,
            o.next_setup_id
        FROM summary
        LEFT JOIN ordered o ON {selector}
        ''',
        query_params,
    ).fetchone()

    count = int(row[0] or 0) if row else 0
    current = row[3] if row else None
    return {
        'source': 'explorer',
        'count': count,
        'position': int(row[4]) if row and row[4] is not None else None,
        'setup_id': current,
        'previous_setup_id': row[5] if row else None,
        'next_setup_id': row[6] if row else None,
        'first_setup_id': row[1] if row else None,
        'last_setup_id': row[2] if row else None,
        'in_population': current is not None,
        'target_r': float(target_r),
        'execution_model_version': execution_model_version,
        'resolution': resolution,
        'direction_mode': norm_dir,
        'filters': normalized,
        'filter_description': build_filter_description(valid),
        'filter_id': build_filter_id(valid),
        'review_status': norm_review if norm_review and norm_review != 'all' else None,
    }


def get_random_slice_setup(
    con: duckdb.DuckDBPyConnection,
    target_r: float,
    filters: list[dict[str, Any]] | None,
    *,
    execution_model_version: str = 'v1',
    resolution: str = '1m',
    direction_mode: str = 'original',
    review_status: str | None = None,
) -> str | None:
    '''Return a random setup_id from slice population (filtered by review_status if specified).'''
    from src.replay.slicing import (
        population_query,
        validate_filters,
    )

    init_setup_reviews_table(con)
    valid = validate_filters(filters)
    normalized = [item.to_dict() for item in valid]

    norm_dir = str(direction_mode).strip().lower()
    results_table = 'reverse_fixed_r_results' if norm_dir == 'reverse' else 'fixed_r_results'
    inner_sql, params = population_query(
        's.setup_id, s.signal_ts',
        target_r,
        normalized,
        execution_model_version,
        resolution,
        results_table=results_table,
    )
    norm_review = (review_status or "").strip().lower()
    pop_join = ""
    pop_where = ""
    pop_review_params: list[Any] = []
    if norm_review and norm_review != "all":
        pop_join = "LEFT JOIN setup_reviews r ON p.setup_id = r.setup_id"
        if norm_review == "unreviewed":
            pop_where = "WHERE r.review_status IS NULL OR TRIM(r.review_status) = ''"
        else:
            pop_join = "JOIN setup_reviews r ON p.setup_id = r.setup_id"
            pop_where = "WHERE LOWER(r.review_status) = ?"
            pop_review_params.append(norm_review)

    query = f'''
        WITH raw_pop AS ({inner_sql}),
        population AS (
            SELECT p.setup_id
            FROM raw_pop p
            {pop_join}
            {pop_where}
        )
        SELECT setup_id FROM population
        ORDER BY random()
        LIMIT 1
    '''
    row = con.execute(query, [*params, *pop_review_params]).fetchone()
    return str(row[0]) if row and row[0] is not None else None


def check_1s_availability(con: duckdb.DuckDBPyConnection, signal_ts: Any) -> bool:
    """Check whether canonical 1s data is available around this setup time."""
    ts = pd.Timestamp(signal_ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")

    # Fast bounds check against 1s data range
    check_query = """
        SELECT EXISTS(
            SELECT 1 FROM bars_1s 
            WHERE ts_event >= ? AND ts_event <= ?
            LIMIT 1
        ) AS has_bars
    """
    # Check within 1 hour window around the signal
    start = ts - pd.Timedelta(minutes=30)
    end = ts + pd.Timedelta(minutes=30)
    res = con.execute(check_query, [start, end]).fetchone()
    return bool(res[0]) if res else False


def get_setup_by_id(con: duckdb.DuckDBPyConnection, setup_id: str) -> dict[str, Any]:
    """Retrieve exactly one setup row by its setup_id with review info and formatted times."""
    query = """
        SELECT 
            s.*,
            r.review_status,
            r.review_notes,
            r.reviewed_at
        FROM setups s
        LEFT JOIN setup_reviews r ON s.setup_id = r.setup_id
        WHERE s.setup_id = ?
    """
    df = con.execute(query, [setup_id]).df()
    if df.empty:
        raise KeyError(f"Setup '{setup_id}' not found in canonical setups")
    if len(df) > 1:
        raise ValueError(f"Ambiguous setup_id '{setup_id}' returned {len(df)} rows")

    row = {
        key: None if pd.isna(value) else value
        for key, value in df.iloc[0].to_dict().items()
    }
    # Add SGT display strings
    row["signal_ts_sgt"] = format_sgt_display(row["signal_ts"])
    row["confirm_ts_sgt"] = format_sgt_display(row["confirm_ts"])
    row["order_creation_ts_sgt"] = format_sgt_display(row["order_creation_ts"])

    row["signal_time_sgt"] = format_sgt_time_only(row["signal_ts"])
    row["confirm_time_sgt"] = format_sgt_time_only(row["confirm_ts"])
    row["order_time_sgt"] = format_sgt_time_only(row["order_creation_ts"])

    # Check 1s availability
    row["has_1s"] = check_1s_availability(con, row["signal_ts"])

    return row


def get_setup_features(con: duckdb.DuckDBPyConnection, setup_id: str) -> dict[str, Any]:
    """Stored research features for one setup, for the dashboard's feature inspector.

    Reads the materialized values only (nothing is recomputed):
    ``setups_sequenced LEFT JOIN setup_features`` pinned to the current
    FEATURE_VERSION, exactly like the Results Explorer. ``risk_ticks`` comes from
    the canonical setup row. If the current-version row is absent (table not
    built, stale version, or missing row), every derived value is None and
    ``feature_panel.available`` is False; an older row is never shown.

    Returns ``{"features": {field: raw value}, "feature_panel": {...}}``.
    """
    from src.research.feature_schema import (
        FEATURE_COLUMNS,
        FEATURE_VERSION,
        SETUP_FEATURES_TABLE,
        init_setup_features_table,
        setup_features_status,
    )
    from src.replay.slicing import NUMERIC_FEATURE_DIMENSIONS, format_feature_value

    init_setup_features_table(con)
    feature_select = ", ".join(f"f.{name}" for name in FEATURE_COLUMNS)
    row = con.execute(
        f"""
        SELECT s.setup_id, s.risk_ticks, f.feature_version, {feature_select}
        FROM setups_sequenced s
        LEFT JOIN {SETUP_FEATURES_TABLE} f
               ON f.setup_id = s.setup_id AND f.feature_version = ?
        WHERE s.setup_id = ?
        """,
        [FEATURE_VERSION, setup_id],
    ).fetchone()
    if row is None:
        raise KeyError(f"Setup '{setup_id}' not found in canonical setups")

    risk_ticks = None if row[1] is None else int(row[1])
    feature_row_found = row[2] is not None
    features: dict[str, Any] = {"risk_ticks": risk_ticks}
    features.update(zip(FEATURE_COLUMNS, row[3:]))

    message = None
    if not feature_row_found:
        status = setup_features_status(con)
        message = status["message"] or (
            f"No {FEATURE_VERSION} feature row for {setup_id}. "
            "Rebuild: python -m src.cli build-setup-features"
        )

    groups: list[dict[str, Any]] = []
    for dim in NUMERIC_FEATURE_DIMENSIONS:
        if not groups or groups[-1]["category"] != dim.category:
            groups.append({"category": dim.category, "items": []})
        value = features[dim.field]
        groups[-1]["items"].append(
            {
                "field": dim.field,
                "label": dim.panel_label or dim.label,
                "value": value,
                "display": format_feature_value(dim.quantity, value),
                "description": dim.description,
                "null_hint": dim.null_hint,
                "source": dim.source,
            }
        )

    return {
        "features": features,
        "feature_panel": {
            "setup_id": row[0],
            "feature_version": FEATURE_VERSION,
            "available": feature_row_found,
            "message": message,
            "groups": groups,
        },
    }


def get_setup_candles(
    con: duckdb.DuckDBPyConnection,
    setup_id: str,
    *,
    timeframe: str = "1m",
    lookback_minutes: int = 30,
    lookforward_minutes: int = 60,
) -> dict[str, Any]:
    """Retrieve synchronized NQ and ES candles for a setup window at any supported timeframe.

    Deterministic higher-timeframe aggregation is applied to canonical 1m bars
    using explicit clock-aligned time buckets.

    Returns:
        dict containing setup_id, timeframe, available, markers, nq bars, and es bars.
    """
    if timeframe not in SUPPORTED_TIMEFRAMES:
        raise ValueError(f"Invalid timeframe '{timeframe}'. Must be one of {SUPPORTED_TIMEFRAMES}")

    setup = get_setup_by_id(con, setup_id)
    signal_ts = pd.Timestamp(setup["signal_ts"])
    order_ts = pd.Timestamp(setup["order_creation_ts"])
    confirm_ts = pd.Timestamp(setup["confirm_ts"])

    start_ts = signal_ts - pd.Timedelta(minutes=lookback_minutes)
    end_ts = order_ts + pd.Timedelta(minutes=lookforward_minutes)

    # 1-second view handling
    if timeframe == "1s":
        if not setup["has_1s"]:
            return {
                "setup_id": setup_id,
                "timeframe": "1s",
                "available": False,
                "error": "1s data unavailable for this setup",
                "nq": [],
                "es": [],
                "markers": {},
            }

        bars_query = """
            SELECT 
                ts_event AS time,
                instrument,
                open,
                high,
                low,
                close,
                volume::BIGINT AS volume
            FROM bars_1s
            WHERE ts_event >= ? AND ts_event <= ?
            ORDER BY ts_event, instrument
        """
        bars_df = con.execute(bars_query, [start_ts, end_ts]).df()

    elif timeframe == "1m":
        bars_query = """
            SELECT 
                ts_event AS time,
                instrument,
                open,
                high,
                low,
                close,
                volume::BIGINT AS volume
            FROM bars_1m
            WHERE ts_event >= ? AND ts_event <= ?
            ORDER BY ts_event, instrument
        """
        bars_df = con.execute(bars_query, [start_ts, end_ts]).df()

    else:
        # Aggregated higher timeframes (5m, 15m, 30m, 1h)
        interval_spec = TIMEFRAME_INTERVAL_MAP[timeframe]
        bars_query = f"""
            SELECT 
                time_bucket(INTERVAL '{interval_spec}', ts_event, TIMESTAMP '{CLOCK_ALIGNMENT_ORIGIN}'::TIMESTAMPTZ) AS time,
                instrument,
                first(open ORDER BY ts_event) AS open,
                max(high) AS high,
                min(low) AS low,
                last(close ORDER BY ts_event) AS close,
                sum(volume)::BIGINT AS volume
            FROM bars_1m
            WHERE ts_event >= ? AND ts_event <= ?
            GROUP BY 1, 2
            ORDER BY 1, 2
        """
        bars_df = con.execute(bars_query, [start_ts, end_ts]).df()

    # Split into NQ and ES series
    def _df_to_series(df_inst: pd.DataFrame) -> list[dict[str, Any]]:
        if df_inst.empty:
            return []
        # Convert timestamp to integer UTC epoch seconds
        res = []
        for _, row in df_inst.iterrows():
            ts_sec = int(pd.Timestamp(row["time"]).timestamp())
            res.append(
                {
                    "time": ts_sec,
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": int(row["volume"]) if pd.notna(row["volume"]) else 0,
                }
            )
        return res

    nq_df = bars_df[bars_df["instrument"] == "NQ"].copy() if not bars_df.empty else pd.DataFrame()
    es_df = bars_df[bars_df["instrument"] == "ES"].copy() if not bars_df.empty else pd.DataFrame()

    nq_candles = _df_to_series(nq_df)
    es_candles = _df_to_series(es_df)

    # Compute candle-attached marker timestamps using the exact same bucket convention
    signal_bucket = get_bucket_start(signal_ts, timeframe)
    confirm_bucket = get_bucket_start(confirm_ts, timeframe)
    order_bucket = get_bucket_start(order_ts, timeframe)

    markers = {
        "signal_time": int(signal_bucket.timestamp()),
        "confirm_time": int(confirm_bucket.timestamp()),
        "order_time": int(order_bucket.timestamp()),
        "exact_signal_sgt": setup["signal_time_sgt"],
        "exact_confirm_sgt": setup["confirm_time_sgt"],
        "exact_order_sgt": setup["order_time_sgt"],
    }

    return {
        "setup_id": setup_id,
        "timeframe": timeframe,
        "available": True,
        "nq": nq_candles,
        "es": es_candles,
        "markers": markers,
    }


def save_review(
    con: duckdb.DuckDBPyConnection,
    setup_id: str,
    review_status: str,
    review_notes: str = "",
) -> None:
    """Save or update manual review in DuckDB setup_reviews table."""
    valid_statuses = ("Correct", "Incorrect", "Unsure")
    status_clean = review_status.strip().capitalize()
    if status_clean not in valid_statuses:
        raise ValueError(f"Invalid review_status '{review_status}'. Must be one of {valid_statuses}")

    con.execute(
        """
        INSERT INTO setup_reviews (setup_id, review_status, review_notes, reviewed_at)
        VALUES (?, ?, ?, now())
        ON CONFLICT (setup_id) DO UPDATE SET
            review_status = EXCLUDED.review_status,
            review_notes = EXCLUDED.review_notes,
            reviewed_at = now()
        """,
        [setup_id, status_clean, review_notes.strip() if review_notes else ""],
    )


def get_review(con: duckdb.DuckDBPyConnection, setup_id: str) -> dict[str, Any] | None:
    """Retrieve manual review record if present."""
    df = con.execute(
        "SELECT setup_id, review_status, review_notes, reviewed_at FROM setup_reviews WHERE setup_id = ?",
        [setup_id],
    ).df()
    if df.empty:
        return None
    row = df.iloc[0].to_dict()
    if row.get("reviewed_at") is not None:
        row["reviewed_at"] = str(row["reviewed_at"])
    return row


def get_setup_chart_context(
    con: duckdb.DuckDBPyConnection,
    setup_id: str,
    *,
    lookback_minutes: int = 30,
    lookforward_minutes: int = 60,
) -> dict[str, Any]:
    """Retrieve setup details and surrounding 1-minute bars for both NQ and ES."""
    from src.research_db import get_setup_context
    return get_setup_context(
        con,
        setup_id,
        lookback_minutes=lookback_minutes,
        lookforward_minutes=lookforward_minutes,
        resolution="1m",
    )


def get_setup_fixed_r_outcome(
    con: duckdb.DuckDBPyConnection,
    setup_id: str,
    target_r: float = 2.0,
    resolution: str = "1m",
    version: str = "v1",
    risk_budget_usd: float | None = None,
    fee_profile: str | None = None,
    slippage_profile: str | None = None,
) -> dict[str, Any]:
    """Retrieve one stored Fixed-R result without triggering replay work."""
    from src.replay.results import require_fixed_r_results

    setup_exists = con.execute(
        "SELECT count(*) FROM setups WHERE setup_id = ?", [setup_id]
    ).fetchone()[0]
    if not setup_exists:
        raise KeyError(setup_id)

    require_fixed_r_results(
        con,
        target_r=target_r,
        execution_model_version=version,
        resolution=resolution,
    )

    query = """
        SELECT * FROM fixed_r_results
        WHERE setup_id = ?
          AND abs(target_r - ?) < 0.0001
          AND execution_model_version = ?
          AND resolution = ?
    """
    df = con.execute(query, [setup_id, target_r, version, resolution]).df()
    if df.empty:
        raise RuntimeError(
            "Fixed-R cache reported complete but the requested setup result is missing."
        )
    rec = df.iloc[0].to_dict()

    if rec.get("fill_time") is not None and pd.notna(rec["fill_time"]):
        rec["fill_time_sgt"] = format_sgt_display(rec["fill_time"])
        rec["fill_time_clock_sgt"] = format_sgt_time_only(rec["fill_time"])
    else:
        rec["fill_time_sgt"] = None
        rec["fill_time_clock_sgt"] = None

    if rec.get("exit_time") is not None and pd.notna(rec["exit_time"]):
        rec["exit_time_sgt"] = format_sgt_display(rec["exit_time"])
        rec["exit_time_clock_sgt"] = format_sgt_time_only(rec["exit_time"])
    else:
        rec["exit_time_sgt"] = None
        rec["exit_time_clock_sgt"] = None

    clean: dict[str, Any] = {}
    for k, v in rec.items():
        if pd.isna(v):
            clean[k] = None
        elif hasattr(v, "isoformat"):
            clean[k] = str(v)
        else:
            clean[k] = v

    # Optional point-in-time position sizing
    sz_result = None
    if risk_budget_usd is not None:
        from src.replay.position_sizing import size_position
        instrument = rec.get("instrument") or "NQ"
        ref_entry = rec.get("signal_entry_reference")
        stop_price = rec.get("structural_stop_price")
        actual_fill = rec.get("fill_price")

        clean["risk_budget_usd"] = risk_budget_usd
        if ref_entry is not None and stop_price is not None:
            try:
                sz_result = size_position(
                    instrument=instrument,
                    risk_budget_usd=risk_budget_usd,
                    sizing_reference_price=float(ref_entry),
                    stop_price=float(stop_price),
                    actual_fill_price=float(actual_fill) if actual_fill is not None and pd.notna(actual_fill) else None,
                )
                clean["position_sizing"] = sz_result.to_dict()
            except Exception as ex:
                clean["position_sizing"] = None
                clean["position_sizing_error"] = str(ex)
        else:
            clean["position_sizing"] = None
    else:
        clean["risk_budget_usd"] = None
        clean["position_sizing"] = None

    # Optional execution fee calculation
    if fee_profile is not None and str(fee_profile).strip() != "" and str(fee_profile).strip().lower() != "none":
        from src.replay.fees import calculate_trade_fees, get_fee_profile
        try:
            profile = get_fee_profile(fee_profile)
            instrument = rec.get("instrument") or "NQ"
            contracts = sz_result.contracts if sz_result is not None else 1
            planned_risk = sz_result.planned_position_risk_usd if sz_result is not None else 0.0
            actual_fill = rec.get("fill_price")
            exit_pr = rec.get("exit_price")

            fee_calc = calculate_trade_fees(
                instrument=instrument,
                contracts=contracts,
                planned_position_risk_usd=planned_risk,
                fee_profile=profile,
                side=rec.get("side", "buy"),
                fill_price=float(actual_fill) if actual_fill is not None and pd.notna(actual_fill) else None,
                exit_price=float(exit_pr) if exit_pr is not None and pd.notna(exit_pr) else None,
                outcome=rec.get("outcome"),
            )
            clean["fee_calculation"] = fee_calc.to_dict()
            clean["fee_profile"] = profile.name
        except Exception as ex:
            clean["fee_calculation"] = None
            clean["fee_profile_error"] = str(ex)
    else:
        clean["fee_calculation"] = None
        clean["fee_profile"] = None

    # Optional deterministic slippage and side-by-side execution evaluation
    if (
        slippage_profile is not None
        and str(slippage_profile).strip() != ""
        and str(slippage_profile).strip().lower() != "none"
    ):
        from src.replay.slippage import evaluate_trade_side_by_side, get_slippage_profile
        from src.replay.path import get_replay_session_boundary, iterate_bars, ReplayConfig

        try:
            s_prof = get_slippage_profile(slippage_profile)
            cfg = ReplayConfig(resolution=resolution)

            # Query setup row and bars to run slippage-adjusted replay
            setup_df = con.execute("SELECT * FROM setups WHERE setup_id = ?", [setup_id]).df()
            if not setup_df.empty:
                s_row = setup_df.iloc[0].to_dict()
                order_creation_ts = pd.Timestamp(s_row["order_creation_ts"])
                session_end = get_replay_session_boundary(
                    order_creation_ts, exit_time=cfg.exit_time, tz_name=cfg.timezone
                )
                bars = iterate_bars(
                    con,
                    instrument=str(s_row["instrument"]).upper(),
                    start=order_creation_ts,
                    end=session_end,
                    resolution=resolution,
                )

                contracts = sz_result.contracts if sz_result is not None else 1
                planned_risk = sz_result.planned_position_risk_usd if sz_result is not None else 0.0

                sbs = evaluate_trade_side_by_side(
                    setup=s_row,
                    bars=bars,
                    contracts=contracts,
                    planned_position_risk_usd=planned_risk,
                    fee_profile=fee_profile or "zero_fee",
                    slippage_profile=s_prof,
                    target_r=target_r,
                    config=cfg,
                )
                clean["slippage_profile"] = s_prof.name
                clean["slippage_calculation"] = sbs.slippage_adjusted.to_dict()
                clean["side_by_side"] = sbs.to_dict()
                clean["net_calculation"] = sbs.net_fee_slippage.to_dict()
            else:
                clean["slippage_profile"] = None
                clean["slippage_calculation"] = None
                clean["side_by_side"] = None
                clean["net_calculation"] = None
        except Exception as ex:
            clean["slippage_profile"] = None
            clean["slippage_calculation"] = None
            clean["side_by_side"] = None
            clean["net_calculation"] = None
            clean["slippage_profile_error"] = str(ex)
    else:
        clean["slippage_profile"] = None
        clean["slippage_calculation"] = None
        clean["side_by_side"] = None
        clean["net_calculation"] = None

    return clean




def get_fixed_r_summary_db(
    con: duckdb.DuckDBPyConnection,
    target_r: float = 2.0,
    resolution: str = "1m",
    version: str = "v1",
) -> dict[str, Any]:
    """Retrieve summary statistics for a target_r from fixed_r_results."""
    from src.replay.results import load_results, summarize_fixed_r
    df = load_results(con, target_r=target_r, execution_model_version=version, resolution=resolution)
    summary = summarize_fixed_r(df, target_r=target_r, resolution=resolution, version=version)
    return summary.to_dict()



