"""Historical 30-calendar-day evaluation window path simulator for frozen candidate strategies.

Answers the question:
    "What would have happened if I started one 30-calendar-day evaluation
     at different historical points?"

Key Principles:
1. Fixed 30-calendar-day window: [D, D + 30 days) half-open interval.
2. Market-calendar start dates: Derived from authoritative CME equity session calendar,
   independent of candidate trade dates (prevents conditioning on trade occurrence).
3. Full-window constraint: The entire 30-day window must fit strictly within the selected
   analysis period and available market data coverage.
4. Zero-trade windows: Preserved with trade_count=0 and 0.0 terminal/drawdown/run-up R.
5. Deterministic subsampling: round(i * (M - 1) / (N - 1)) for even chronological coverage.
6. Non-overlapping benchmark: Earliest eligible start D, next start >= D + 30 calendar days.
7. Gross & Net execution: Exact per-trade position sizing, fees, and adverse execution adjustments
   accumulated chronologically (no average-cost approximation).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from datetime import date, timedelta
import logging
import math
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

from src.research.mode_stats import categorical_mode, quantized_value_mode
from src.research.session_calendar import cme_equity_session_dates
from src.replay.execution_analysis import execution_trade_rows

logger = logging.getLogger(__name__)

EVALUATION_WINDOW_DAYS: int = 30

DECIDED_OUTCOMES = {"WIN", "LOSS", "BREAK_EVEN"}
EXCLUDED_OUTCOMES = {"AMBIGUOUS", "NO_EXIT", "INVALID_AT_ENTRY", "NO_DATA"}


@dataclass(frozen=True)
class PathRecord:
    """Performance and risk metrics for a single historical 30-calendar-day evaluation window."""

    path_id: int
    start_date: str
    end_date: str
    trade_count: int
    first_setup_id: str | None
    last_setup_id: str | None

    # Gross metrics
    gross_terminal_r: float
    gross_max_drawdown_r: float
    gross_max_runup_r: float
    gross_min_cumulative_r: float
    gross_max_cumulative_r: float
    gross_profitable: bool
    gross_breakeven: bool
    gross_losing: bool

    # Net metrics (None when net execution is not supported under the active lens)
    net_terminal_r: float | None = None
    net_max_drawdown_r: float | None = None
    net_max_runup_r: float | None = None
    net_min_cumulative_r: float | None = None
    net_max_cumulative_r: float | None = None
    net_profitable: bool | None = None
    net_breakeven: bool | None = None
    net_losing: bool | None = None

    # Backward compatibility aliases
    terminal_r: float = 0.0
    max_drawdown_r: float = 0.0
    max_runup_r: float = 0.0
    min_cumulative_r: float = 0.0
    max_cumulative_r: float = 0.0
    profitable: bool = False
    breakeven: bool = False
    losing: bool = False
    horizon_trades: int = 30
    start_trade_index: int = 0
    end_trade_index: int = 0
    start_setup_id: str = ""
    end_setup_id: str = ""
    trades_underwater: int = 0
    fraction_underwater: float = 0.0

    cumulative_r: list[list[float]] | list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.cumulative_r is None:
            d.pop("cumulative_r", None)
        return d


@dataclass(frozen=True)
class RepresentativePath:
    """Historical path selected to represent a key percentile for charting."""

    label: str
    percentile_target: str
    path_id: int
    start_date: str
    end_date: str
    trade_count: int
    gross_terminal_r: float
    net_terminal_r: float | None
    gross_max_drawdown_r: float
    net_max_drawdown_r: float | None
    series: list[list[float]]  # [[step, gross_cum_r, net_cum_r], ...]
    terminal_r: float = 0.0
    max_drawdown_r: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TerminalRBucket:
    """Histogram bucket for terminal R distribution."""

    label: str
    min_r: float | None
    max_r: float | None
    count: int
    pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StartPathSummary:
    """Aggregate distribution metrics across all evaluated 30-day start points."""

    window_days: int
    eligible_start_count: int
    selected_start_count: int
    zero_trade_window_count: int
    zero_trade_window_pct: float

    # Trade counts per window
    min_trades: int
    p10_trades: float
    median_trades: float
    p90_trades: float
    max_trades: int

    # Gross metrics
    min_terminal_r: float
    p05_terminal_r: float
    p10_terminal_r: float
    p25_terminal_r: float
    median_terminal_r: float
    mean_terminal_r: float
    p75_terminal_r: float
    p90_terminal_r: float
    p95_terminal_r: float
    max_terminal_r: float
    std_terminal_r: float
    profitable_paths: int
    profitable_path_pct: float
    breakeven_paths: int
    breakeven_path_pct: float
    losing_paths: int
    losing_path_pct: float
    median_max_drawdown_r: float
    p75_max_drawdown_r: float
    p90_max_drawdown_r: float
    worst_max_drawdown_r: float
    median_max_runup_r: float
    p90_max_runup_r: float

    # Net metrics (None when net execution is unsupported under the active lens)
    net_min_terminal_r: float | None = None
    net_p10_terminal_r: float | None = None
    net_median_terminal_r: float | None = None
    net_mean_terminal_r: float | None = None
    net_p90_terminal_r: float | None = None
    net_max_terminal_r: float | None = None
    net_profitable_path_pct: float | None = None
    net_breakeven_path_pct: float | None = None
    net_losing_path_pct: float | None = None
    net_median_max_drawdown_r: float | None = None
    net_p90_max_drawdown_r: float | None = None
    net_worst_max_drawdown_r: float | None = None
    net_median_max_runup_r: float | None = None
    net_p90_max_runup_r: float | None = None

    net_supported: bool = True
    net_notice: str | None = None

    # Most-common statistics. The categorical outcome mode is the primary one; an exact terminal-R
    # mode is shown only when a value genuinely repeats (rounded to 3 decimals for Gross). Net is
    # effectively continuous, so only a repeating zero (zero-trade / unaffected windows) is reported.
    modal_outcome: dict[str, Any] | None = None
    net_modal_outcome: dict[str, Any] | None = None
    modal_gross_terminal_r: dict[str, Any] | None = None
    modal_net_terminal_r: dict[str, Any] | None = None

    # Backward compatibility aliases
    horizon_trades: int = 30
    decided_trade_count: int = 0
    total_valid_start_paths: int = 0
    earliest_start_date: str = ""
    latest_start_date: str = ""
    earliest_end_date: str = ""
    latest_end_date: str = ""
    mean_max_drawdown_r: float = 0.0
    p95_max_drawdown_r: float = 0.0
    mean_fraction_underwater: float = 0.0
    median_fraction_underwater: float = 0.0
    fully_underwater_paths: int = 0
    fully_underwater_path_pct: float = 0.0

    methodology_note: str = (
        "Historical start windows overlap heavily and are not independent trials. "
        "This analysis measures historical start-date sensitivity under fixed 30-calendar-day evaluation windows."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidatePathSimulationResult:
    """Complete 30-day calendar path simulation result for a frozen candidate strategy."""

    candidate_id: str
    run_id: str
    target_r: float
    rule_description: str
    predicate_labels: list[str]
    period_scope: str
    direction_mode: str
    break_even_trigger_r: float | None

    # Execution assumptions
    risk_budget_usd: float = 300.0
    fee_profile: str = "prop_firm_standard"
    penalty_profile: str = "moderate"
    calendar_source: str = "Canonical CME equity session calendar bounded by bars_1m coverage"
    available_data_start: str | None = None
    available_data_end: str | None = None

    # Counts
    window_days: int = EVALUATION_WINDOW_DAYS
    eligible_start_count: int = 0
    selected_start_count: int = 0
    raw_setup_count: int = 0
    decided_trade_count: int = 0
    excluded_trade_count: int = 0
    horizon_trades: int = 30
    has_sufficient_history: bool = True
    status_message: str = ""

    net_supported: bool = True
    net_notice: str | None = None

    # Core outputs
    summary: StartPathSummary | None = None
    representative_paths: list[RepresentativePath] = field(default_factory=list)
    terminal_r_distribution: list[TerminalRBucket] = field(default_factory=list)
    paths: list[PathRecord] = field(default_factory=list)
    non_overlapping_summary: StartPathSummary | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "run_id": self.run_id,
            "target_r": self.target_r,
            "rule_description": self.rule_description,
            "predicate_labels": self.predicate_labels,
            "period_scope": self.period_scope,
            "direction_mode": self.direction_mode,
            "break_even_trigger_r": self.break_even_trigger_r,
            "risk_budget_usd": self.risk_budget_usd,
            "fee_profile": self.fee_profile,
            "penalty_profile": self.penalty_profile,
            "calendar_source": self.calendar_source,
            "available_data_start": self.available_data_start,
            "available_data_end": self.available_data_end,
            "window_days": self.window_days,
            "eligible_start_count": self.eligible_start_count,
            "selected_start_count": self.selected_start_count,
            "raw_setup_count": self.raw_setup_count,
            "decided_trade_count": self.decided_trade_count,
            "excluded_trade_count": self.excluded_trade_count,
            "horizon_trades": self.horizon_trades,
            "has_sufficient_history": self.has_sufficient_history,
            "status_message": self.status_message,
            "net_supported": self.net_supported,
            "net_notice": self.net_notice,
            "summary": self.summary.to_dict() if self.summary else None,
            "representative_paths": [p.to_dict() for p in self.representative_paths],
            "terminal_r_distribution": [b.to_dict() for b in self.terminal_r_distribution],
            "paths": [p.to_dict() for p in self.paths],
            "non_overlapping_summary": self.non_overlapping_summary.to_dict() if self.non_overlapping_summary else None,
        }


# ===========================================================================
# Calendar Window Start Dates & Subsampling Algorithms
# ===========================================================================


def get_eligible_start_dates(
    period_start: date,
    period_end: date,
    window_days: int = EVALUATION_WINDOW_DAYS,
    *,
    coverage_start: date | None = None,
    coverage_end: date | None = None,
) -> list[date]:
    """Derive eligible session start dates where [D, D + window_days) fits strictly in the period.

    Uses authoritative CME equity session calendar independent of candidate trades.
    """
    effective_start = max(period_start, coverage_start) if coverage_start else period_start
    effective_end = min(period_end, coverage_end) if coverage_end else period_end
    latest_start = effective_end - timedelta(days=window_days - 1)
    if latest_start < effective_start:
        return []
    return list(cme_equity_session_dates(effective_start, latest_start))


def market_data_session_coverage(
    con: duckdb.DuckDBPyConnection,
    *,
    resolution: str = "1m",
) -> tuple[date, date]:
    """Return first/last CME equity session dates backed by canonical market bars.

    Bar timestamps are converted to America/New_York. Bars at or after 18:00 belong to the
    following CME equity session date; all earlier bars belong to their local calendar date.
    """
    view = "bars_1s" if str(resolution).lower() == "1s" else "bars_1m"
    bounds = con.execute(
        f"""
        WITH local_bars AS (
            SELECT ts_event AT TIME ZONE 'America/New_York' AS local_ts
            FROM {view}
        ), sessions AS (
            SELECT CAST(local_ts AS DATE)
                   + CASE WHEN EXTRACT(hour FROM local_ts) >= 18 THEN 1 ELSE 0 END AS session_date
            FROM local_bars
        )
        SELECT min(session_date), max(session_date) FROM sessions
        """
    ).fetchone()
    if not bounds or bounds[0] is None or bounds[1] is None:
        raise ValueError(f"Canonical {resolution} market bars have no usable session coverage.")
    return bounds[0], bounds[1]


def subsample_start_dates(
    eligible_dates: Sequence[date],
    requested_count: int | str | None = None,
) -> list[date]:
    """Deterministically subsample N start dates from M eligible dates.

    Algorithm: index_i = round(i * (M - 1) / (N - 1)) for i in 0..N-1.
    For N=1: Chronological midpoint M // 2.
    Ensures exactly N unique dates.
    """
    m = len(eligible_dates)
    if m == 0:
        return []
    if requested_count is None or str(requested_count).strip().lower() in ("all", "none", "", "null"):
        return list(eligible_dates)

    try:
        n = int(requested_count)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"requested_paths must be an integer, got '{requested_count}'") from exc

    if n <= 0:
        raise ValueError(f"requested_paths must be positive (>= 1), got {n}")
    if n > m:
        raise ValueError(f"requested_paths ({n}) cannot exceed eligible_start_count ({m})")
    if n == m:
        return list(eligible_dates)
    if n == 1:
        return [eligible_dates[m // 2]]

    indices = [round(i * (m - 1) / (n - 1)) for i in range(n)]
    seen: set[int] = set()
    unique_indices: list[int] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            unique_indices.append(idx)

    # Edge-case fallback if extreme rounding caused duplicate indices
    if len(unique_indices) < n:
        for i in range(m):
            if i not in seen:
                seen.add(i)
                unique_indices.append(i)
                if len(unique_indices) == n:
                    break
        unique_indices.sort()

    return [eligible_dates[i] for i in unique_indices]


def compute_non_overlapping_start_dates(
    eligible_dates: Sequence[date],
    window_days: int = EVALUATION_WINDOW_DAYS,
) -> list[date]:
    """Deterministic non-overlapping benchmark: earliest start D, next start >= D + window_days."""
    if not eligible_dates:
        return []
    non_overlapping: list[date] = []
    next_min_date: date | None = None
    for d in eligible_dates:
        if next_min_date is None or d >= next_min_date:
            non_overlapping.append(d)
            next_min_date = d + timedelta(days=window_days)
    return non_overlapping


# ===========================================================================
# Pure Simulation Engine
# ===========================================================================


def _build_terminal_r_buckets(terminal_r_array: np.ndarray) -> list[TerminalRBucket]:
    """Standard bucketed distribution for terminal R."""
    if len(terminal_r_array) == 0:
        return []

    definitions = [
        ("<= -10R", -float("inf"), -10.0),
        ("-10 to -5R", -10.0, -5.0),
        ("-5 to 0R", -5.0, 0.0),
        ("0 to +5R", 0.0, 5.0),
        ("+5 to +10R", 5.0, 10.0),
        ("> +10R", 10.0, float("inf")),
    ]

    total = float(len(terminal_r_array))
    buckets = []
    for label, low, high in definitions:
        if math.isinf(low):
            mask = terminal_r_array <= high
        elif math.isinf(high):
            mask = terminal_r_array > low
        elif low == 0.0:
            mask = (terminal_r_array >= low) & (terminal_r_array <= high)
        else:
            mask = (terminal_r_array > low) & (terminal_r_array <= high)

        count = int(np.sum(mask))
        pct = round(count / total * 100.0, 2)
        buckets.append(
            TerminalRBucket(
                label=label,
                min_r=None if math.isinf(low) else low,
                max_r=None if math.isinf(high) else high,
                count=count,
                pct=pct,
            )
        )
    return buckets


def simulate_calendar_start_paths(
    trades_df: pd.DataFrame,
    start_dates: Sequence[date],
    window_days: int = EVALUATION_WINDOW_DAYS,
    *,
    net_supported: bool = True,
    net_notice: str | None = None,
    include_cumulative_series: bool = True,
) -> tuple[StartPathSummary | None, list[RepresentativePath], list[TerminalRBucket], list[PathRecord]]:
    """Simulate 30-calendar-day evaluation windows over a chronological DataFrame of candidate trades."""
    k = len(start_dates)
    if k == 0:
        return None, [], [], []

    path_records: list[PathRecord] = []
    trade_counts_arr = np.zeros(k, dtype=np.int32)
    gross_terminal_arr = np.zeros(k, dtype=np.float64)
    gross_max_dd_arr = np.zeros(k, dtype=np.float64)
    gross_max_runup_arr = np.zeros(k, dtype=np.float64)

    net_terminal_arr = np.zeros(k, dtype=np.float64) if net_supported else None
    net_max_dd_arr = np.zeros(k, dtype=np.float64) if net_supported else None
    net_max_runup_arr = np.zeros(k, dtype=np.float64) if net_supported else None

    has_trades = not trades_df.empty

    # Windows are contiguous slices of a chronologically sorted trade frame, so locate them by binary
    # search on a datetime64[D] column (identical rows to the boolean mask, without comparing Python dates
    # per window).  An unsorted frame keeps the original mask.
    trade_days = None
    if has_trades:
        days = pd.to_datetime(trades_df["session_date"]).to_numpy(dtype="datetime64[D]")
        if bool(np.all(days[1:] >= days[:-1])):
            trade_days = days

    for i, s_date in enumerate(start_dates):
        e_date = s_date + timedelta(days=window_days)
        s_date_str = str(s_date)
        e_date_str = str(e_date)

        if has_trades:
            # Half-open interval [s_date, e_date)
            if trade_days is not None:
                lo = int(np.searchsorted(trade_days, np.datetime64(s_date, "D"), side="left"))
                hi = int(np.searchsorted(trade_days, np.datetime64(e_date, "D"), side="left"))
                w_trades = trades_df.iloc[lo:hi]
            else:
                mask = (trades_df["session_date"] >= s_date) & (trades_df["session_date"] < e_date)
                w_trades = trades_df[mask]
        else:
            w_trades = pd.DataFrame()

        t_count = len(w_trades)
        trade_counts_arr[i] = t_count

        if t_count == 0:
            rec = PathRecord(
                path_id=i + 1,
                start_date=s_date_str,
                end_date=e_date_str,
                trade_count=0,
                first_setup_id=None,
                last_setup_id=None,
                gross_terminal_r=0.0,
                gross_max_drawdown_r=0.0,
                gross_max_runup_r=0.0,
                gross_min_cumulative_r=0.0,
                gross_max_cumulative_r=0.0,
                gross_profitable=False,
                gross_breakeven=True,
                gross_losing=False,
                net_terminal_r=0.0 if net_supported else None,
                net_max_drawdown_r=0.0 if net_supported else None,
                net_max_runup_r=0.0 if net_supported else None,
                net_min_cumulative_r=0.0 if net_supported else None,
                net_max_cumulative_r=0.0 if net_supported else None,
                net_profitable=False if net_supported else None,
                net_breakeven=True if net_supported else None,
                net_losing=False if net_supported else None,
                terminal_r=0.0,
                max_drawdown_r=0.0,
                max_runup_r=0.0,
                min_cumulative_r=0.0,
                max_cumulative_r=0.0,
                profitable=False,
                breakeven=True,
                losing=False,
                cumulative_r=[[0, 0.0, 0.0 if net_supported else None]] if include_cumulative_series else None,
            )
            path_records.append(rec)
            continue

        first_sid = str(w_trades.iloc[0]["setup_id"])
        last_sid = str(w_trades.iloc[-1]["setup_id"])

        g_r = w_trades["gross_r"].to_numpy(dtype=np.float64)
        g_cum = np.cumsum(g_r)
        g_full = np.concatenate(([0.0], g_cum))
        g_peaks = np.maximum.accumulate(g_full)
        g_dds = g_peaks - g_full
        g_max_dd = float(np.max(g_dds))
        g_troughs = np.minimum.accumulate(g_full)
        g_runups = g_full - g_troughs
        g_max_runup = float(np.max(g_runups))
        g_term = float(g_cum[-1])

        gross_terminal_arr[i] = g_term
        gross_max_dd_arr[i] = g_max_dd
        gross_max_runup_arr[i] = g_max_runup

        n_term: float | None = None
        n_max_dd: float | None = None
        n_max_runup: float | None = None
        n_min_cum: float | None = None
        n_max_cum: float | None = None
        n_full = None

        if net_supported:
            n_r = w_trades["net_r"].to_numpy(dtype=np.float64)
            n_cum = np.cumsum(n_r)
            n_full = np.concatenate(([0.0], n_cum))
            n_peaks = np.maximum.accumulate(n_full)
            n_dds = n_peaks - n_full
            n_max_dd = float(np.max(n_dds))
            n_troughs = np.minimum.accumulate(n_full)
            n_runups = n_full - n_troughs
            n_max_runup = float(np.max(n_runups))
            n_term = float(n_cum[-1])
            n_min_cum = float(np.min(n_full))
            n_max_cum = float(np.max(n_full))

            net_terminal_arr[i] = n_term
            net_max_dd_arr[i] = n_max_dd
            net_max_runup_arr[i] = n_max_runup

        cum_series = None
        if include_cumulative_series:
            cum_series = []
            for step in range(t_count + 1):
                g_val = round(float(g_full[step]), 3)
                n_val = round(float(n_full[step]), 3) if net_supported else None
                cum_series.append([step, g_val, n_val])

        rec = PathRecord(
            path_id=i + 1,
            start_date=s_date_str,
            end_date=e_date_str,
            trade_count=t_count,
            first_setup_id=first_sid,
            last_setup_id=last_sid,
            gross_terminal_r=round(g_term, 3),
            gross_max_drawdown_r=round(g_max_dd, 3),
            gross_max_runup_r=round(g_max_runup, 3),
            gross_min_cumulative_r=round(float(np.min(g_full)), 3),
            gross_max_cumulative_r=round(float(np.max(g_full)), 3),
            gross_profitable=g_term > 1e-6,
            gross_breakeven=abs(g_term) <= 1e-6,
            gross_losing=g_term < -1e-6,
            net_terminal_r=round(n_term, 3) if n_term is not None else None,
            net_max_drawdown_r=round(n_max_dd, 3) if n_max_dd is not None else None,
            net_max_runup_r=round(n_max_runup, 3) if n_max_runup is not None else None,
            net_min_cumulative_r=round(n_min_cum, 3) if n_min_cum is not None else None,
            net_max_cumulative_r=round(n_max_cum, 3) if n_max_cum is not None else None,
            net_profitable=(n_term > 1e-6) if n_term is not None else None,
            net_breakeven=(abs(n_term) <= 1e-6) if n_term is not None else None,
            net_losing=(n_term < -1e-6) if n_term is not None else None,
            terminal_r=round(g_term, 3),
            max_drawdown_r=round(g_max_dd, 3),
            max_runup_r=round(g_max_runup, 3),
            min_cumulative_r=round(float(np.min(g_full)), 3),
            max_cumulative_r=round(float(np.max(g_full)), 3),
            profitable=g_term > 1e-6,
            breakeven=abs(g_term) <= 1e-6,
            losing=g_term < -1e-6,
            cumulative_r=cum_series,
        )
        path_records.append(rec)

    # Compute aggregate summary
    zero_cnt = int(np.sum(trade_counts_arr == 0))
    zero_pct = round(zero_cnt / k * 100.0, 1)

    g_prof = int(np.sum(gross_terminal_arr > 1e-6))
    g_be = int(np.sum(np.abs(gross_terminal_arr) <= 1e-6))
    g_loss = int(np.sum(gross_terminal_arr < -1e-6))
    modal_outcome = categorical_mode(
        _path_outcome_labels(gross_terminal_arr), order=PATH_OUTCOME_ORDER
    )
    net_modal_outcome = (
        categorical_mode(_path_outcome_labels(net_terminal_arr), order=PATH_OUTCOME_ORDER)
        if net_supported
        else None
    )
    modal_gross = quantized_value_mode(gross_terminal_arr, decimals=3)
    modal_net = quantized_value_mode(net_terminal_arr, decimals=2) if net_supported else None
    if modal_net is not None and modal_net["values"] != [0.0]:
        modal_net = None

    summary = StartPathSummary(
        window_days=window_days,
        eligible_start_count=k,
        selected_start_count=k,
        zero_trade_window_count=zero_cnt,
        zero_trade_window_pct=zero_pct,
        min_trades=int(np.min(trade_counts_arr)),
        p10_trades=round(float(np.percentile(trade_counts_arr, 10)), 1),
        median_trades=round(float(np.median(trade_counts_arr)), 1),
        p90_trades=round(float(np.percentile(trade_counts_arr, 90)), 1),
        max_trades=int(np.max(trade_counts_arr)),
        min_terminal_r=round(float(np.min(gross_terminal_arr)), 3),
        p05_terminal_r=round(float(np.percentile(gross_terminal_arr, 5)), 3),
        p10_terminal_r=round(float(np.percentile(gross_terminal_arr, 10)), 3),
        p25_terminal_r=round(float(np.percentile(gross_terminal_arr, 25)), 3),
        median_terminal_r=round(float(np.median(gross_terminal_arr)), 3),
        mean_terminal_r=round(float(np.mean(gross_terminal_arr)), 3),
        p75_terminal_r=round(float(np.percentile(gross_terminal_arr, 75)), 3),
        p90_terminal_r=round(float(np.percentile(gross_terminal_arr, 90)), 3),
        p95_terminal_r=round(float(np.percentile(gross_terminal_arr, 95)), 3),
        max_terminal_r=round(float(np.max(gross_terminal_arr)), 3),
        std_terminal_r=round(float(np.std(gross_terminal_arr)), 3),
        profitable_paths=g_prof,
        profitable_path_pct=round(g_prof / k * 100.0, 1),
        breakeven_paths=g_be,
        breakeven_path_pct=round(g_be / k * 100.0, 1),
        losing_paths=g_loss,
        losing_path_pct=round(g_loss / k * 100.0, 1),
        median_max_drawdown_r=round(float(np.median(gross_max_dd_arr)), 3),
        p75_max_drawdown_r=round(float(np.percentile(gross_max_dd_arr, 75)), 3),
        p90_max_drawdown_r=round(float(np.percentile(gross_max_dd_arr, 90)), 3),
        worst_max_drawdown_r=round(float(np.max(gross_max_dd_arr)), 3),
        median_max_runup_r=round(float(np.median(gross_max_runup_arr)), 3),
        p90_max_runup_r=round(float(np.percentile(gross_max_runup_arr, 90)), 3),
        net_min_terminal_r=round(float(np.min(net_terminal_arr)), 3) if net_supported else None,
        net_p10_terminal_r=round(float(np.percentile(net_terminal_arr, 10)), 3) if net_supported else None,
        net_median_terminal_r=round(float(np.median(net_terminal_arr)), 3) if net_supported else None,
        net_mean_terminal_r=round(float(np.mean(net_terminal_arr)), 3) if net_supported else None,
        net_p90_terminal_r=round(float(np.percentile(net_terminal_arr, 90)), 3) if net_supported else None,
        net_max_terminal_r=round(float(np.max(net_terminal_arr)), 3) if net_supported else None,
        net_profitable_path_pct=round(float(np.sum(net_terminal_arr > 1e-6)) / k * 100.0, 1) if net_supported else None,
        net_breakeven_path_pct=round(float(np.sum(np.abs(net_terminal_arr) <= 1e-6)) / k * 100.0, 1) if net_supported else None,
        net_losing_path_pct=round(float(np.sum(net_terminal_arr < -1e-6)) / k * 100.0, 1) if net_supported else None,
        net_median_max_drawdown_r=round(float(np.median(net_max_dd_arr)), 3) if net_supported else None,
        net_p90_max_drawdown_r=round(float(np.percentile(net_max_dd_arr, 90)), 3) if net_supported else None,
        net_worst_max_drawdown_r=round(float(np.max(net_max_dd_arr)), 3) if net_supported else None,
        net_median_max_runup_r=round(float(np.median(net_max_runup_arr)), 3) if net_supported else None,
        net_p90_max_runup_r=round(float(np.percentile(net_max_runup_arr, 90)), 3) if net_supported else None,
        net_supported=net_supported,
        net_notice=net_notice,
        modal_outcome=modal_outcome,
        net_modal_outcome=net_modal_outcome,
        modal_gross_terminal_r=modal_gross,
        modal_net_terminal_r=modal_net,
        total_valid_start_paths=k,
        earliest_start_date=str(start_dates[0]),
        latest_start_date=str(start_dates[-1]),
        earliest_end_date=str(start_dates[0] + timedelta(days=window_days)),
        latest_end_date=str(start_dates[-1] + timedelta(days=window_days)),
    )

    buckets = _build_terminal_r_buckets(gross_terminal_arr)

    # Representative paths (p10, median, p90, worst DD)
    rep_paths: list[RepresentativePath] = []
    targets = [
        ("10th Percentile", 10.0, "p10"),
        ("Median (50th)", 50.0, "p50"),
        ("90th Percentile", 90.0, "p90"),
    ]
    selected_indices: set[int] = set()
    for label, pct, code in targets:
        target_val = float(np.percentile(gross_terminal_arr, pct))
        diffs = np.abs(gross_terminal_arr - target_val)
        sorted_indices = np.argsort(diffs)
        chosen = int(sorted_indices[0])
        for idx in sorted_indices:
            if int(idx) not in selected_indices:
                chosen = int(idx)
                break
        selected_indices.add(chosen)
        rec = path_records[chosen]
        rep_paths.append(
            RepresentativePath(
                label=f"{label} ({rec.gross_terminal_r:+g}R) · Start {rec.start_date}",
                percentile_target=code,
                path_id=rec.path_id,
                start_date=rec.start_date,
                end_date=rec.end_date,
                trade_count=rec.trade_count,
                gross_terminal_r=rec.gross_terminal_r,
                net_terminal_r=rec.net_terminal_r,
                gross_max_drawdown_r=rec.gross_max_drawdown_r,
                net_max_drawdown_r=rec.net_max_drawdown_r,
                series=rec.cumulative_r or [],
                terminal_r=rec.gross_terminal_r,
                max_drawdown_r=rec.gross_max_drawdown_r,
            )
        )

    # Worst drawdown representative path
    worst_idx = int(np.argmax(gross_max_dd_arr))
    rec = path_records[worst_idx]
    rep_paths.append(
        RepresentativePath(
            label=f"Worst Drawdown ({rec.gross_max_drawdown_r:g}R DD) · Start {rec.start_date}",
            percentile_target="worst_dd",
            path_id=rec.path_id,
            start_date=rec.start_date,
            end_date=rec.end_date,
            trade_count=rec.trade_count,
            gross_terminal_r=rec.gross_terminal_r,
            net_terminal_r=rec.net_terminal_r,
            gross_max_drawdown_r=rec.gross_max_drawdown_r,
            net_max_drawdown_r=rec.net_max_drawdown_r,
            series=rec.cumulative_r or [],
            terminal_r=rec.gross_terminal_r,
            max_drawdown_r=rec.gross_max_drawdown_r,
        )
    )

    return summary, rep_paths, buckets, path_records


# ===========================================================================
# Candidate Workspace Historical Path Simulation
# ===========================================================================


def normalize_lens(direction_mode: str, break_even_trigger_r: float | str | None) -> tuple[str, float | None]:
    """Validate a direction / break-even lens and return ``(direction, break_even_or_None)``."""
    norm_dir = str(direction_mode).strip().lower()
    if norm_dir not in ("original", "reverse"):
        raise ValueError(f"direction_mode must be 'original' or 'reverse', got '{direction_mode}'")
    be_r = (
        float(break_even_trigger_r)
        if (break_even_trigger_r is not None and str(break_even_trigger_r).strip().lower() not in ("off", "none", "", "null"))
        else None
    )
    return norm_dir, be_r


PATH_OUTCOME_ORDER = ("profitable", "breakeven", "losing")


def _path_outcome_labels(terminal_r: np.ndarray) -> list[str]:
    """Categorical outcome of each window's terminal R (same +/-1e-6 R band as the path counts)."""
    return [
        "profitable" if value > 1e-6 else ("losing" if value < -1e-6 else "breakeven")
        for value in terminal_r
    ]


@dataclass(frozen=True)
class WindowUniverse:
    """Resolved opportunity matches, period and historical 30-day start universe.

    Shared by Strategy and Prop analyses and independent of where the matches came from: a frozen
    Combination Research candidate (``resolve_window_universe``) or a saved SetupDefinition
    (``build_window_universe``).  ``run_id`` / ``candidate_id`` / ``*_record`` are provenance of the
    candidate adapter only; nothing downstream reads them.
    """

    matching_setup_ids: Any
    raw_setup_count: int
    target_r: float
    period_scope: str
    direction_mode: str
    break_even_trigger_r: float | None
    rule_description: str
    predicate_labels: Any
    execution_model_version: str
    resolution: str
    coverage_start: date
    coverage_end: date
    period_start: date
    period_end: date
    eligible_starts: list[date]
    selected_starts: list[date]
    run_id: str | None = None
    candidate_id: str | None = None
    run_record: Mapping[str, Any] | None = None
    candidate_record: Mapping[str, Any] | None = None


def build_window_universe(
    con: duckdb.DuckDBPyConnection,
    *,
    matching_setup_ids: Any,
    target_r: float,
    period_start: date | None,
    period_end: date | None,
    period_scope: str,
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
    requested_paths: int | str | None = None,
    execution_model_version: str = "v1",
    resolution: str = "1m",
    rule_description: str = "",
    predicate_labels: Any = (),
    **provenance: Any,
) -> WindowUniverse:
    """Eligible/selected 30-day start dates for already-resolved matches.

    Eligible starts come from the CME session calendar, independent of the matched trades, and are
    intersected with the requested period and the actual market-data coverage.  An open period bound
    (``None``) is bounded by that coverage.  ``requested_paths`` of ``None`` means ALL eligible starts.
    """

    norm_dir, be_r = normalize_lens(direction_mode, break_even_trigger_r)
    coverage_start, coverage_end = market_data_session_coverage(con, resolution=resolution)
    p_start = period_start or coverage_start
    p_end = period_end or coverage_end
    all_eligible_starts = get_eligible_start_dates(
        p_start, p_end, window_days=EVALUATION_WINDOW_DAYS,
        coverage_start=coverage_start, coverage_end=coverage_end,
    )
    selected_starts = subsample_start_dates(all_eligible_starts, requested_paths)
    return WindowUniverse(
        matching_setup_ids=matching_setup_ids,
        raw_setup_count=len(matching_setup_ids),
        target_r=float(target_r),
        period_scope=period_scope,
        direction_mode=norm_dir,
        break_even_trigger_r=be_r,
        rule_description=rule_description,
        predicate_labels=predicate_labels,
        execution_model_version=execution_model_version,
        resolution=resolution,
        coverage_start=coverage_start,
        coverage_end=coverage_end,
        period_start=p_start,
        period_end=p_end,
        eligible_starts=all_eligible_starts,
        selected_starts=selected_starts,
        **provenance,
    )


def resolve_window_universe(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    candidate_id: str,
    *,
    target_r: float | None = None,
    period_scope: str = "confirmation",
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
    requested_paths: int | str | None = None,
) -> WindowUniverse:
    """Candidate adapter: resolve a frozen candidate's matches and period, then build the shared universe."""
    from src.research.combination_store import get_run, get_candidate
    from src.replay.execution_analysis import reconstruct_candidate_mask

    run_record = get_run(con, run_id)
    if run_record is None:
        raise ValueError(f"Combination run '{run_id}' not found.")

    norm_dir, be_r = normalize_lens(direction_mode, break_even_trigger_r)

    candidate_record = get_candidate(con, run_id, candidate_id, direction_mode=norm_dir, break_even_trigger_r=be_r)
    if candidate_record is None:
        raise ValueError(f"Candidate '{candidate_id}' not found in run '{run_id}'.")

    run_target = float(run_record["target_r"])
    eff_target = run_target if target_r is None else float(target_r)
    if abs(eff_target - run_target) > 1e-4:
        raise ValueError(f"Requested target_r {target_r} does not match candidate run target {run_target}.")

    scope = str(period_scope).strip().lower()
    if scope not in ("all", "discovery", "confirmation"):
        raise ValueError(f"Unknown period_scope '{period_scope}'. Choose from: 'all', 'discovery', 'confirmation'.")

    _, matching_setup_ids, _, _, pred_labels = reconstruct_candidate_mask(
        con, run_id, candidate_id, period_scope=scope
    )

    resolution = run_record.get("resolution", "1m")

    # Period boundaries. Missing open-ended metadata is bounded by actual bar coverage (the shared
    # builder substitutes it for a None bound).
    if scope == "discovery":
        p_start_raw, p_end_raw = run_record.get("discovery_start"), run_record["discovery_end"]
    elif scope == "confirmation":
        p_start_raw, p_end_raw = run_record["confirmation_start"], run_record.get("confirmation_end")
    else:  # all
        p_start_raw, p_end_raw = run_record.get("discovery_start"), run_record.get("confirmation_end")

    return build_window_universe(
        con,
        matching_setup_ids=matching_setup_ids,
        target_r=eff_target,
        period_start=pd.to_datetime(p_start_raw).date() if p_start_raw else None,
        period_end=pd.to_datetime(p_end_raw).date() if p_end_raw else None,
        period_scope=scope,
        direction_mode=norm_dir,
        break_even_trigger_r=be_r,
        requested_paths=requested_paths,
        execution_model_version=run_record.get("execution_model_version", "v1"),
        resolution=resolution,
        rule_description=candidate_record.get("filter_description", ""),
        predicate_labels=pred_labels,
        run_id=run_id,
        candidate_id=candidate_id,
        run_record=run_record,
        candidate_record=candidate_record,
    )


@dataclass(frozen=True)
class StartPathOutcome:
    """Everything one Strategy 30-day-path run produces, independent of its match source."""

    target_r: float
    period_scope: str
    direction_mode: str
    break_even_trigger_r: float | None
    risk_budget_usd: float
    fee_profile: str
    penalty_profile: str
    calendar_source: str
    available_data_start: str | None
    available_data_end: str | None
    window_days: int
    eligible_start_count: int
    selected_start_count: int
    raw_setup_count: int
    decided_trade_count: int
    excluded_trade_count: int
    horizon_trades: int
    has_sufficient_history: bool
    status_message: str
    net_supported: bool
    net_notice: str | None
    summary: StartPathSummary | None
    representative_paths: list[RepresentativePath]
    terminal_r_distribution: list[TerminalRBucket]
    paths: list[PathRecord]
    non_overlapping_summary: StartPathSummary | None
    # Trading-policy layer (additive; ``decided_trade_count`` is always the count BEFORE the policy).
    trading_policy_skipped_count: int = 0
    replay_covered_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_r": self.target_r,
            "period_scope": self.period_scope,
            "direction_mode": self.direction_mode,
            "break_even_trigger_r": self.break_even_trigger_r,
            "risk_budget_usd": self.risk_budget_usd,
            "fee_profile": self.fee_profile,
            "penalty_profile": self.penalty_profile,
            "calendar_source": self.calendar_source,
            "available_data_start": self.available_data_start,
            "available_data_end": self.available_data_end,
            "window_days": self.window_days,
            "eligible_start_count": self.eligible_start_count,
            "selected_start_count": self.selected_start_count,
            "raw_setup_count": self.raw_setup_count,
            "decided_trade_count": self.decided_trade_count,
            "excluded_trade_count": self.excluded_trade_count,
            "trading_policy_skipped_count": self.trading_policy_skipped_count,
            "replay_covered_count": self.replay_covered_count,
            "horizon_trades": self.horizon_trades,
            "has_sufficient_history": self.has_sufficient_history,
            "status_message": self.status_message,
            "net_supported": self.net_supported,
            "net_notice": self.net_notice,
            "summary": self.summary.to_dict() if self.summary else None,
            "representative_paths": [p.to_dict() for p in self.representative_paths],
            "terminal_r_distribution": [b.to_dict() for b in self.terminal_r_distribution],
            "paths": [p.to_dict() for p in self.paths],
            "non_overlapping_summary": self.non_overlapping_summary.to_dict() if self.non_overlapping_summary else None,
        }


def simulate_universe_start_paths(
    con: duckdb.DuckDBPyConnection,
    universe: WindowUniverse,
    *,
    risk_budget_usd: float = 300.0,
    fee_profile: str = "prop_firm_standard",
    penalty_profile: str = "moderate",
    include_cumulative_series: bool = True,
    include_all_paths: bool = True,
    one_trade_per_session: bool = False,
) -> StartPathOutcome:
    """Evaluate historical 30-calendar-day evaluation windows over already-resolved matches.

    The one Strategy simulation path: frozen candidates and saved SetupDefinitions both reach it through a
    :class:`WindowUniverse`.

    - Fixed 30-calendar-day evaluation windows [D, D + 30 days).
    - Start dates derived from canonical CME equity calendar independent of trade occurrence.
    - Full-window period constraint strictly enforced.
    - Zero-trade windows preserved.
    - Exact point-in-time sizing, fees, and deterministic adverse execution adjustments.
    - ``one_trade_per_session`` (TradingPolicy): only the first decided trade of each session is taken.
    """
    norm_dir = universe.direction_mode
    be_r = universe.break_even_trigger_r
    eff_target = universe.target_r
    scope = universe.period_scope
    matching_setup_ids = universe.matching_setup_ids
    raw_setup_count = universe.raw_setup_count
    exec_version = universe.execution_model_version
    resolution = universe.resolution
    coverage_start = universe.coverage_start
    coverage_end = universe.coverage_end
    p_start = universe.period_start
    p_end = universe.period_end
    all_eligible_starts = universe.eligible_starts
    eligible_count = len(all_eligible_starts)
    calendar_source = f"Canonical CME equity session calendar bounded by bars_{resolution} coverage"

    if eligible_count == 0:
        return StartPathOutcome(
            target_r=eff_target,
            period_scope=scope,
            direction_mode=norm_dir,
            break_even_trigger_r=be_r,
            risk_budget_usd=risk_budget_usd,
            fee_profile=fee_profile,
            penalty_profile=penalty_profile,
            calendar_source=calendar_source,
            available_data_start=str(coverage_start),
            available_data_end=str(coverage_end),
            window_days=EVALUATION_WINDOW_DAYS,
            eligible_start_count=0,
            selected_start_count=0,
            raw_setup_count=raw_setup_count,
            decided_trade_count=0,
            excluded_trade_count=0,
            horizon_trades=EVALUATION_WINDOW_DAYS,
            has_sufficient_history=False,
            status_message=f"No eligible {EVALUATION_WINDOW_DAYS}-day start dates in '{scope}' period.",
            net_supported=False,
            net_notice=None,
            summary=None,
            representative_paths=[],
            terminal_r_distribution=[],
            paths=[],
            non_overlapping_summary=None,
        )

    selected_starts = universe.selected_starts
    non_overlapping_starts = compute_non_overlapping_start_dates(all_eligible_starts, window_days=EVALUATION_WINDOW_DAYS)

    # Execution matrix support
    # Net path is supported for Original unmanaged execution only.
    if norm_dir == "original" and be_r is None:
        net_supported = True
        net_notice = None
    elif norm_dir == "reverse":
        net_supported = False
        net_notice = (
            "Net execution analysis currently models unmanaged original outcomes. "
            "Net 30-day paths are disabled under the Reverse lens."
        )
    else:
        net_supported = False
        net_notice = (
            "Net execution analysis currently models unmanaged original outcomes. "
            "Net 30-day paths are disabled under the Break-Even lens."
        )

    # Query matched trades chronologically
    if be_r is not None and be_r > 0:
        results_table = "managed_fixed_r_results"
        where_conds = [
            "abs(r.target_r - ?) < 0.0001",
            "r.direction_mode = ?",
            "abs(r.break_even_trigger_r - ?) < 0.0001",
            "r.execution_model_version = ?",
            "r.resolution = ?",
        ]
        params: list[Any] = [eff_target, norm_dir, be_r, exec_version, resolution]
    elif norm_dir == "reverse":
        results_table = "reverse_fixed_r_results"
        where_conds = [
            "abs(r.target_r - ?) < 0.0001",
            "r.execution_model_version = ?",
            "r.resolution = ?",
        ]
        params = [eff_target, exec_version, resolution]
    else:
        results_table = "fixed_r_results"
        where_conds = [
            "abs(r.target_r - ?) < 0.0001",
            "r.execution_model_version = ?",
            "r.resolution = ?",
        ]
        params = [eff_target, exec_version, resolution]

    where_conds.append("s.session_date >= ? AND s.session_date <= ?")
    params.extend([str(p_start), str(p_end)])
    where_sql = " AND ".join(where_conds)

    query = f"""
        SELECT
            s.setup_id,
            s.session_date,
            s.order_creation_ts,
            s.instrument,
            s.side,
            r.signal_entry_reference,
            r.structural_stop_price,
            r.outcome,
            r.effective_target_r
        FROM {results_table} r
        JOIN setups_sequenced s ON s.setup_id = r.setup_id
        WHERE s.setup_id IN (SELECT unnest(?))
          AND {where_sql}
        ORDER BY s.session_date ASC, s.order_creation_ts ASC, s.setup_id ASC
    """
    df_raw = con.execute(query, [list(matching_setup_ids)] + params).df()

    net_r_by_setup: dict[str, float] = {}
    if net_supported and not df_raw.empty:
        try:
            net_rows = execution_trade_rows(
                con,
                target_r=eff_target,
                risk_budget_usd=risk_budget_usd,
                fee_profile=fee_profile,
                slippage_profile=penalty_profile,
                execution_model_version=exec_version,
                resolution=resolution,
                setup_ids=matching_setup_ids,
            )
            net_r_by_setup = {str(row["setup_id"]): float(row["net_r"]) for row in net_rows}
        except ValueError as exc:
            net_supported = False
            net_notice = str(exc)

    # Build chronological trades DataFrame
    trades: list[dict[str, Any]] = []
    decided_count = 0
    policy_skipped = 0
    traded_sessions: set[date] = set()

    for _, row in df_raw.iterrows():
        sid = str(row["setup_id"])
        outcome = str(row["outcome"])
        if outcome not in DECIDED_OUTCOMES:
            continue
        decided_count += 1

        s_date = pd.to_datetime(row["session_date"]).date()
        if one_trade_per_session:
            # TradingPolicy: the session's single trade slot is taken by its first decided trade.
            if s_date in traded_sessions:
                policy_skipped += 1
                continue
            traded_sessions.add(s_date)
        eff_r = float(row["effective_target_r"]) if pd.notna(row["effective_target_r"]) else eff_target
        gross_r = eff_r if outcome == "WIN" else (-1.0 if outcome == "LOSS" else 0.0)

        # Untradeable setups contribute 0 net R, matching Candidate Execution totals.
        net_r = net_r_by_setup.get(sid, 0.0) if net_supported else 0.0

        trades.append({
            "setup_id": sid,
            "session_date": s_date,
            "gross_r": gross_r,
            "net_r": net_r,
        })

    trades_df = pd.DataFrame(trades)

    # Run simulations
    summary, rep_paths, buckets, path_records = simulate_calendar_start_paths(
        trades_df,
        selected_starts,
        window_days=EVALUATION_WINDOW_DAYS,
        net_supported=net_supported,
        net_notice=net_notice,
        include_cumulative_series=include_cumulative_series,
    )
    if summary is not None:
        summary = replace(
            summary,
            eligible_start_count=eligible_count,
            selected_start_count=len(selected_starts),
        )

    non_ov_summary, _, _, _ = simulate_calendar_start_paths(
        trades_df,
        non_overlapping_starts,
        window_days=EVALUATION_WINDOW_DAYS,
        net_supported=net_supported,
        net_notice=net_notice,
        include_cumulative_series=False,
    )

    return StartPathOutcome(
        target_r=eff_target,
        period_scope=scope,
        direction_mode=norm_dir,
        break_even_trigger_r=be_r,
        risk_budget_usd=risk_budget_usd,
        fee_profile=fee_profile,
        penalty_profile=penalty_profile,
        calendar_source=calendar_source,
        available_data_start=str(coverage_start),
        available_data_end=str(coverage_end),
        window_days=EVALUATION_WINDOW_DAYS,
        eligible_start_count=eligible_count,
        selected_start_count=len(selected_starts),
        raw_setup_count=raw_setup_count,
        decided_trade_count=decided_count,
        excluded_trade_count=raw_setup_count - decided_count,
        horizon_trades=EVALUATION_WINDOW_DAYS,
        has_sufficient_history=True,
        status_message=f"Successfully evaluated {len(selected_starts)} historical 30-day start windows ({eligible_count} eligible).",
        net_supported=net_supported,
        net_notice=net_notice,
        summary=summary,
        representative_paths=rep_paths,
        terminal_r_distribution=buckets,
        paths=path_records if include_all_paths else [],
        non_overlapping_summary=non_ov_summary,
        trading_policy_skipped_count=policy_skipped,
        replay_covered_count=len(df_raw),
    )


def simulate_candidate_start_paths(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    candidate_id: str,
    target_r: float | None = None,
    period_scope: str = "confirmation",
    horizon_trades: int = 100,  # Legacy parameter: retained for signature compatibility
    direction_mode: str = "original",
    break_even_trigger_r: float | None = None,
    *,
    requested_paths: int | str | None = None,
    risk_budget_usd: float = 300.0,
    fee_profile: str = "prop_firm_standard",
    penalty_profile: str = "moderate",
    include_cumulative_series: bool = True,
    include_all_paths: bool = True,
) -> CandidatePathSimulationResult:
    """Compatibility adapter: Strategy 30-day paths for a frozen candidate.

    Resolves the candidate's matches and period into a :class:`WindowUniverse` and runs the shared
    :func:`simulate_universe_start_paths`; it contains no simulation logic of its own.
    """
    universe = resolve_window_universe(
        con,
        run_id,
        candidate_id,
        target_r=target_r,
        period_scope=period_scope,
        direction_mode=direction_mode,
        break_even_trigger_r=break_even_trigger_r,
        requested_paths=requested_paths,
    )
    outcome = simulate_universe_start_paths(
        con,
        universe,
        risk_budget_usd=risk_budget_usd,
        fee_profile=fee_profile,
        penalty_profile=penalty_profile,
        include_cumulative_series=include_cumulative_series,
        include_all_paths=include_all_paths,
    )
    return CandidatePathSimulationResult(
        candidate_id=candidate_id,
        run_id=run_id,
        target_r=outcome.target_r,
        rule_description=universe.rule_description,
        predicate_labels=universe.predicate_labels,
        period_scope=outcome.period_scope,
        direction_mode=outcome.direction_mode,
        break_even_trigger_r=outcome.break_even_trigger_r,
        risk_budget_usd=outcome.risk_budget_usd,
        fee_profile=outcome.fee_profile,
        penalty_profile=outcome.penalty_profile,
        calendar_source=outcome.calendar_source,
        available_data_start=outcome.available_data_start,
        available_data_end=outcome.available_data_end,
        window_days=outcome.window_days,
        eligible_start_count=outcome.eligible_start_count,
        selected_start_count=outcome.selected_start_count,
        raw_setup_count=outcome.raw_setup_count,
        decided_trade_count=outcome.decided_trade_count,
        excluded_trade_count=outcome.excluded_trade_count,
        horizon_trades=outcome.horizon_trades,
        has_sufficient_history=outcome.has_sufficient_history,
        status_message=outcome.status_message,
        net_supported=outcome.net_supported,
        net_notice=outcome.net_notice,
        summary=outcome.summary,
        representative_paths=outcome.representative_paths,
        terminal_r_distribution=outcome.terminal_r_distribution,
        paths=outcome.paths,
        non_overlapping_summary=outcome.non_overlapping_summary,
    )


# ===========================================================================
# Pure Array Trade-Count Simulation (Backward Compatibility for Unit Tests)
# ===========================================================================


def simulate_start_paths(
    trade_ids: Sequence[Any],
    timestamps: Sequence[Any],
    realized_r: Sequence[float] | np.ndarray,
    horizon_trades: int,
    *,
    start_mode: str = "all",
    include_cumulative_series: bool = False,
    include_all_paths: bool = True,
) -> tuple[StartPathSummary | None, list[RepresentativePath], list[TerminalRBucket], list[PathRecord], StartPathSummary | None]:
    """Pure mathematical simulation of sliding trade-count windows (kept for unit testing array math)."""
    m = len(realized_r)
    h = int(horizon_trades)
    if h <= 0:
        raise ValueError(f"horizon_trades must be positive, got {h}")
    if m < h:
        return None, [], [], [], None

    r_arr = np.asarray(realized_r, dtype=np.float64)
    windows = np.lib.stride_tricks.sliding_window_view(r_arr, window_shape=h)
    k = len(windows)

    cum_r = np.zeros((k, h + 1), dtype=np.float64)
    np.cumsum(windows, axis=1, out=cum_r[:, 1:])
    terminal_r = cum_r[:, -1]

    running_peaks = np.maximum.accumulate(cum_r, axis=1)
    drawdowns = running_peaks - cum_r
    max_drawdowns = np.max(drawdowns, axis=1)

    running_troughs = np.minimum.accumulate(cum_r, axis=1)
    runups = cum_r - running_troughs
    max_runups = np.max(runups, axis=1)

    str_timestamps = [str(ts)[:10] if str(ts).count("-") >= 2 else str(ts) for ts in timestamps]
    start_dates = [str_timestamps[i] for i in range(k)]
    end_dates = [str_timestamps[i + h - 1] for i in range(k)]

    prof_count = int(np.sum(terminal_r > 1e-9))
    be_count = int(np.sum(np.abs(terminal_r) <= 1e-9))
    loss_count = int(np.sum(terminal_r < -1e-9))

    summary = StartPathSummary(
        window_days=h,
        eligible_start_count=k,
        selected_start_count=k,
        zero_trade_window_count=0,
        zero_trade_window_pct=0.0,
        min_trades=h,
        p10_trades=float(h),
        median_trades=float(h),
        p90_trades=float(h),
        max_trades=h,
        mean_terminal_r=round(float(np.mean(terminal_r)), 3),
        median_terminal_r=round(float(np.median(terminal_r)), 3),
        min_terminal_r=round(float(np.min(terminal_r)), 3),
        max_terminal_r=round(float(np.max(terminal_r)), 3),
        std_terminal_r=round(float(np.std(terminal_r)), 3),
        p05_terminal_r=round(float(np.percentile(terminal_r, 5)), 3),
        p10_terminal_r=round(float(np.percentile(terminal_r, 10)), 3),
        p25_terminal_r=round(float(np.percentile(terminal_r, 25)), 3),
        p75_terminal_r=round(float(np.percentile(terminal_r, 75)), 3),
        p90_terminal_r=round(float(np.percentile(terminal_r, 90)), 3),
        p95_terminal_r=round(float(np.percentile(terminal_r, 95)), 3),
        profitable_paths=prof_count,
        profitable_path_pct=round(prof_count / k * 100.0, 2),
        losing_paths=loss_count,
        losing_path_pct=round(loss_count / k * 100.0, 2),
        breakeven_paths=be_count,
        breakeven_path_pct=round(be_count / k * 100.0, 2),
        mean_max_drawdown_r=round(float(np.mean(max_drawdowns)), 3),
        median_max_drawdown_r=round(float(np.median(max_drawdowns)), 3),
        p75_max_drawdown_r=round(float(np.percentile(max_drawdowns, 75)), 3),
        p90_max_drawdown_r=round(float(np.percentile(max_drawdowns, 90)), 3),
        p95_max_drawdown_r=round(float(np.percentile(max_drawdowns, 95)), 3),
        worst_max_drawdown_r=round(float(np.max(max_drawdowns)), 3),
        median_max_runup_r=round(float(np.median(max_runups)), 3),
        p90_max_runup_r=round(float(np.percentile(max_runups, 90)), 3),
        total_valid_start_paths=k,
        decided_trade_count=m,
        horizon_trades=h,
        earliest_start_date=start_dates[0],
        latest_start_date=start_dates[-1],
        earliest_end_date=end_dates[0],
        latest_end_date=end_dates[-1],
    )

    buckets = _build_terminal_r_buckets(terminal_r)

    rep_paths: list[RepresentativePath] = []
    targets = [
        ("10th Percentile", 10.0),
        ("25th Percentile", 25.0),
        ("Median (50th)", 50.0),
        ("75th Percentile", 75.0),
        ("90th Percentile", 90.0),
    ]
    selected_indices: set[int] = set()
    for label, pct in targets:
        target_val = float(np.percentile(terminal_r, pct))
        diffs = np.abs(terminal_r - target_val)
        sorted_cand = np.argsort(diffs)
        chosen = int(sorted_cand[0])
        for idx in sorted_cand:
            if int(idx) not in selected_indices:
                chosen = int(idx)
                break
        selected_indices.add(chosen)
        path_series = [[step, round(float(cum_r[chosen, step]), 3)] for step in range(h + 1)]
        term_val = round(float(terminal_r[chosen]), 2)
        r_str = f"+{term_val:g}R" if term_val > 0 else f"{term_val:g}R"
        rep_paths.append(
            RepresentativePath(
                label=f"{label} ({r_str}) · Start {start_dates[chosen]}",
                percentile_target=f"p{int(pct):02d}",
                path_id=chosen + 1,
                start_date=start_dates[chosen],
                end_date=end_dates[chosen],
                trade_count=h,
                gross_terminal_r=term_val,
                net_terminal_r=None,
                gross_max_drawdown_r=round(float(max_drawdowns[chosen]), 2),
                net_max_drawdown_r=None,
                series=path_series,
                terminal_r=term_val,
                max_drawdown_r=round(float(max_drawdowns[chosen]), 2),
            )
        )

    path_records = []
    if include_all_paths:
        for idx in range(k):
            t_r = round(float(terminal_r[idx]), 3)
            dd_r = round(float(max_drawdowns[idx]), 3)
            ru_r = round(float(max_runups[idx]), 3)
            min_r = round(float(np.min(cum_r[idx, :])), 3)
            max_r = round(float(np.max(cum_r[idx, :])), 3)
            series = [round(float(val), 3) for val in cum_r[idx, :]] if include_cumulative_series else None
            path_records.append(
                PathRecord(
                    path_id=idx + 1,
                    start_trade_index=idx,
                    end_trade_index=idx + h - 1,
                    start_setup_id=str(trade_ids[idx]),
                    end_setup_id=str(trade_ids[idx + h - 1]),
                    start_date=start_dates[idx],
                    end_date=end_dates[idx],
                    horizon_trades=h,
                    trade_count=h,
                    first_setup_id=str(trade_ids[idx]),
                    last_setup_id=str(trade_ids[idx + h - 1]),
                    gross_terminal_r=t_r,
                    gross_max_drawdown_r=dd_r,
                    gross_max_runup_r=ru_r,
                    gross_min_cumulative_r=min_r,
                    gross_max_cumulative_r=max_r,
                    gross_profitable=t_r > 1e-6,
                    gross_breakeven=abs(t_r) <= 1e-6,
                    gross_losing=t_r < -1e-6,
                    terminal_r=t_r,
                    max_drawdown_r=dd_r,
                    max_runup_r=ru_r,
                    min_cumulative_r=min_r,
                    max_cumulative_r=max_r,
                    profitable=t_r > 1e-6,
                    breakeven=abs(t_r) <= 1e-6,
                    losing=t_r < -1e-6,
                    cumulative_r=series,
                )
            )

    return summary, rep_paths, buckets, path_records, None
