"""Batch execution-cost analysis layer for futures backtesting.

Quantifies the empirical impact of discrete futures position sizing,
execution fee schedules, and deterministic slippage profiles across the entire
canonical setup population and all fixed-R target levels.

Core Architecture:
1. Persistence: Slipped replay paths (requiring chronological bar traversal)
   are stored in `slipped_fixed_r_results`, keyed by (setup_id, target_r, slippage_profile).
   Zero slippage is queried directly from `fixed_r_results` without data duplication.
2. Vectorized On-Demand Sizing & Fees: Point-in-time position sizing (for any
   arbitrary risk_budget_usd) and fee schedules are computed dynamically in
   milliseconds without modifying canonical gross data.
3. Denominator Discipline:
   - Eligible setups: All canonical setups meeting filter.
   - Tradeable setups: Setups where sized contracts > 0 and geometry is valid.
   - Untradeable setups: Setups where contracts == 0 or invalid (strictly tracked in tradeability).
   - Decided trades: Wins + Losses (strictly excludes ambiguous, no-exit, and 0-contract setups).
   - Win rates: Wins / Decided Trades.
   - Expectancy (R/trade): Total realized R / Decided Trades.
   - Realized R denominator: Planned position risk USD (strictly frozen, never resized).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Mapping, Sequence

import duckdb
import numpy as np
import pandas as pd

from src.market_data.instruments import InstrumentSpec, get_instrument_spec
from src.replay.fees import (
    FeeProfile,
    ZERO_FEE_PROFILE,
    RETAIL_STANDARD_PROFILE,
    PROP_FIRM_STANDARD_PROFILE,
    get_fee_profile,
    calculate_trade_fees,
)
from src.replay.results import load_slipped_results, init_slipped_results_table
from src.replay.slippage import (
    SlippageProfile,
    ZERO_SLIPPAGE_PROFILE,
    LIGHT_SLIPPAGE_PROFILE,
    MODERATE_SLIPPAGE_PROFILE,
    STRESS_SLIPPAGE_PROFILE,
    get_slippage_profile,
)


class CandidateTargetMismatchError(ValueError):
    """Raised when a caller tries to override a frozen research run target."""

    code = "candidate_target_mismatch"


def _resolve_candidate_target(run: Mapping[str, Any], target_r: float | None) -> float:
    """Return the frozen run target, rejecting any explicit conflicting value."""
    run_target_r = float(run["target_r"])
    if target_r is None:
        return run_target_r

    requested_target_r = float(target_r)
    if not math.isfinite(requested_target_r) or abs(requested_target_r - run_target_r) > 1e-4:
        run_id = run.get("run_id", "unknown")
        raise CandidateTargetMismatchError(
            f"Requested target_r {requested_target_r:g} does not match "
            f"candidate run '{run_id}' target_r {run_target_r:g}."
        )
    return run_target_r


@dataclass(frozen=True)
class ExecutionPopulationAnalysis:
    """Comprehensive population-level execution cost analysis result."""

    # Configuration metadata
    target_r: float
    risk_budget_usd: float
    fee_profile_name: str
    fee_description: str
    fee_profile_is_provisional: bool
    slippage_profile_name: str
    slippage_description: str
    execution_model_version: str
    resolution: str

    # Population & Tradeability
    eligible_setups: int
    tradeable_setups: int
    untradeable_setups: int
    tradeability_rate: float
    zero_contract_setups: int
    invalid_setups: int

    # Gross outcomes (over tradeable setups)
    gross_wins: int
    gross_losses: int
    gross_ambiguous: int
    gross_no_exit: int
    gross_decided_trades: int
    gross_wr: float | None

    # Slipped outcomes (over tradeable setups)
    slipped_wins: int
    slipped_losses: int
    slipped_ambiguous: int
    slipped_no_exit: int
    slipped_decided_trades: int
    slipped_wr: float | None

    # Outcome shift dynamics
    outcome_changed_count: int
    outcome_changed_pct: float
    transition_matrix: list[dict[str, Any]]

    # Expectancy (R/trade over respective decided trades)
    gross_expectancy_r: float | None
    fee_adjusted_expectancy_r: float | None
    slippage_adjusted_expectancy_r: float | None
    all_in_net_expectancy_r: float | None

    # Aggregate R metrics (summed across tradeable setups)
    gross_total_r: float
    fee_drag_r: float
    slippage_drag_r: float
    total_execution_drag_r: float
    net_total_r: float

    # Aggregate USD metrics (summed across tradeable setups)
    gross_pnl_usd: float
    fees_usd: float
    slippage_drag_usd: float
    net_pnl_usd: float

    # Sizing metrics
    avg_contracts: float
    avg_planned_risk_usd: float

    # Diagnostic breakdowns
    risk_tick_buckets: list[dict[str, Any]]
    planned_risk_buckets: list[dict[str, Any]]
    contract_quantity_buckets: list[dict[str, Any]]
    instrument_breakdown: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        """Convert entire analysis to serializable dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class ExecutionCandidateAnalysis:
    """Comprehensive candidate-level execution cost analysis result."""

    # Identity
    candidate_id: str
    run_id: str
    target_r: float
    rule_description: str
    predicate_labels: list[str]
    period_scope: str
    fee_profile_name: str
    fee_description: str
    fee_profile_is_provisional: bool
    slippage_profile_name: str
    slippage_description: str
    execution_model_version: str
    resolution: str

    # Population & Tradeability
    matched_setups: int
    tradeable_setups: int
    untradeable_setups: int
    tradeability_rate: float
    decided_trades: int
    gross_decided_trades: int
    ambiguous: int
    no_exit: int
    zero_contract_setups: int
    invalid_setups: int

    # Gross outcomes (over tradeable setups)
    gross_wins: int
    gross_losses: int
    gross_ambiguous: int
    gross_no_exit: int
    gross_wr: float | None
    gross_expectancy_r: float | None
    gross_total_r: float
    gross_pnl_usd: float

    # Fees only
    fee_adjusted_expectancy_r: float | None
    fee_drag_r: float
    fee_drag_usd: float

    # Execution adjusted (over tradeable setups)
    executable_wins: int
    executable_losses: int
    executable_wr: float | None
    execution_adjusted_expectancy_r: float | None
    execution_drag_r: float
    execution_drag_usd: float
    outcome_changed_count: int
    outcome_changed_pct: float

    # All-in net metrics
    all_in_net_expectancy_r: float | None
    net_total_r: float
    net_pnl_usd: float
    total_drag_r: float

    # Sizing & Structure
    avg_contracts: float
    median_contracts: float
    avg_planned_risk_usd: float
    avg_risk_ticks: float
    median_risk_ticks: float
    instrument_counts: dict[str, int]
    instrument_net_expectancy: dict[str, float | None]

    # Diagnostics & Transitions
    transition_matrix: list[dict[str, Any]]
    risk_tick_buckets: list[dict[str, Any]]
    planned_risk_buckets: list[dict[str, Any]]
    contract_quantity_buckets: list[dict[str, Any]]
    instrument_breakdown: list[dict[str, Any]]

    @property
    def eligible_setups(self) -> int:
        return self.matched_setups

    @property
    def slipped_wins(self) -> int:
        return self.executable_wins

    @property
    def slipped_losses(self) -> int:
        return self.executable_losses

    @property
    def slipped_wr(self) -> float | None:
        return self.executable_wr

    @property
    def slipped_decided_trades(self) -> int:
        return self.decided_trades

    @property
    def slippage_adjusted_expectancy_r(self) -> float | None:
        return self.execution_adjusted_expectancy_r

    @property
    def slippage_drag_r(self) -> float:
        return self.execution_drag_r

    @property
    def slippage_drag_usd(self) -> float:
        return self.execution_drag_usd

    @property
    def total_execution_drag_r(self) -> float:
        return self.total_drag_r

    @property
    def fees_usd(self) -> float:
        return self.fee_drag_usd

    @property
    def rule_summary(self) -> str:
        return self.rule_description

    @property
    def filter_description(self) -> str:
        return self.rule_description

    @property
    def avg_structural_risk_ticks(self) -> float:
        return self.avg_risk_ticks

    @property
    def median_structural_risk_ticks(self) -> float:
        return self.median_risk_ticks

    def to_dict(self) -> dict[str, Any]:
        """Convert entire analysis to serializable dictionary including standard aliases."""
        d = asdict(self)
        d["eligible_setups"] = self.matched_setups
        d["slipped_wins"] = self.executable_wins
        d["slipped_losses"] = self.executable_losses
        d["slipped_wr"] = self.executable_wr
        d["slipped_decided_trades"] = self.decided_trades
        d["slippage_adjusted_expectancy_r"] = self.execution_adjusted_expectancy_r
        d["slippage_drag_r"] = self.execution_drag_r
        d["slippage_drag_usd"] = self.execution_drag_usd
        d["total_execution_drag_r"] = self.total_drag_r
        d["fees_usd"] = self.fee_drag_usd
        d["rule_summary"] = self.rule_description
        d["filter_description"] = self.rule_description
        d["avg_structural_risk_ticks"] = self.avg_risk_ticks
        d["median_structural_risk_ticks"] = self.median_risk_ticks
        return d


# Outcomes whose exit price books a P&L.  WIN / LOSS are the fixed-R target and stop; BREAK_EVEN is a stop at the
# entry fill and MANAGED_EXIT a stop moved by a trail or a profit lock (src.replay.managed_exit) -- both exit at a real
# price (the entry fill or a trailed level, worsened by the stop penalty).  AMBIGUOUS / NO_EXIT book nothing.
PRICED_OUTCOMES = ("WIN", "LOSS", "BREAK_EVEN", "MANAGED_EXIT")


def slipped_trade_dollars(
    *,
    contracts: Sequence[int] | np.ndarray,
    instrument: Sequence[str] | np.ndarray | pd.Series,
    is_buy: Sequence[bool] | np.ndarray,
    outcome_slipped: Sequence[str] | np.ndarray | pd.Series,
    fill_price: Sequence[float] | np.ndarray,
    exit_price: Sequence[float] | np.ndarray,
    fee_profile: FeeProfile,
) -> dict[str, np.ndarray]:
    """Dollar P&L, round-turn fees and net P&L of already-sized trades under stored slipped outcomes.

    Single implementation shared by the population/candidate execution engine and by account
    simulators that size each trade from their own, changing risk budget. ``contracts`` is the
    integer position decided by the position sizer before execution.
    """
    contracts_arr = np.asarray(contracts)
    inst = np.asarray(instrument).astype(str)
    outcome = np.asarray(outcome_slipped).astype(str)
    fee_per_side = np.where(
        inst == "ES",
        fee_profile.get_schedule("ES").total_per_contract_side_usd,
        fee_profile.get_schedule("NQ").total_per_contract_side_usd,
    )
    entry_fee = contracts_arr * fee_per_side
    has_exit = outcome != "NO_EXIT"
    fee_usd = entry_fee + np.where(has_exit, contracts_arr * fee_per_side, 0.0)

    fill = np.asarray(fill_price, dtype=float)
    exit_ = np.asarray(exit_price, dtype=float)
    pnl_points = np.where(np.asarray(is_buy, dtype=bool), exit_ - fill, fill - exit_)
    pnl_usd = np.where(
        np.isin(outcome, PRICED_OUTCOMES),
        np.round(contracts_arr * pnl_points * t_point_values_from_inst(inst), 2),
        0.0,
    )
    return {
        "fee_usd": fee_usd,
        "pnl_usd": pnl_usd,
        "net_pnl_usd": np.round(pnl_usd - fee_usd, 2),
    }


def _round2(value: float) -> float:
    """``float(np.round(value, 2))`` without the NumPy dispatch cost (it dominated large Prop searches).

    NumPy rounds to two decimals as ``rint(value * 100) / 100`` (ties to even); Python's integer ``round`` is the
    same half-even operation on the same float product.  Non-finite values keep the NumPy path.
    """
    if value != value or value in (float("inf"), float("-inf")):
        return float(np.round(value, 2))
    return round(value * 100.0) / 100.0


def slipped_trade_dollar(
    *,
    contracts: int,
    instrument: str,
    is_buy: bool,
    outcome_slipped: str,
    fill_price: float,
    exit_price: float,
    fee_profile: FeeProfile,
) -> tuple[float, float]:
    """Scalar equivalent of :func:`slipped_trade_dollars` for stateful account simulators.

    The vector helper remains the population-analysis API.  A Prop path sizes one
    trade at a time, however, and wrapping every scalar in six one-element NumPy
    arrays dominates a large setup search.  This uses the exact same ES/NQ,
    outcome, fee, and NumPy-rounding semantics as the vector implementation.
    """
    count = int(contracts)
    # Keep this branch intentionally identical to the vector helper: all
    # non-ES instruments use the NQ schedule and point value.
    schedule = fee_profile.get_schedule("ES" if instrument == "ES" else "NQ")
    fee_per_side = schedule.total_per_contract_side_usd
    fee_usd = count * fee_per_side * (1 if outcome_slipped == "NO_EXIT" else 2)
    if outcome_slipped not in PRICED_OUTCOMES:
        pnl_usd = 0.0
    else:
        point_value = 50.0 if instrument == "ES" else 20.0
        pnl_points = (exit_price - fill_price) if is_buy else (fill_price - exit_price)
        pnl_usd = _round2(count * pnl_points * point_value)
    return _round2(pnl_usd - fee_usd), float(fee_usd)


def _compute_execution_analysis(
    con: duckdb.DuckDBPyConnection | None,
    df_gross: pd.DataFrame | None,
    df_slipped: pd.DataFrame | None,
    target_r: float,
    risk_budget_usd: float,
    f_profile: FeeProfile,
    s_profile: SlippageProfile,
    execution_model_version: str = "v1",
    resolution: str = "1m",
    setup_ids: Sequence[str] | set[str] | np.ndarray | None = None,
    return_trade_rows: bool = False,
) -> dict[str, Any]:
    """Internal calculation engine shared by population and candidate execution analyzers."""
    if not isinstance(risk_budget_usd, (int, float)) or math.isnan(risk_budget_usd) or risk_budget_usd <= 0:
        raise ValueError(f"risk_budget_usd must be a positive finite number, got {risk_budget_usd!r}")

    # 1. Load canonical gross outcomes if not provided
    if df_gross is None:
        if con is None:
            raise ValueError("con cannot be None when df_gross is not provided")
        df_gross = load_slipped_results(
            con,
            target_r=target_r,
            slippage_profile="zero",
            execution_model_version=execution_model_version,
            resolution=resolution,
        )
    if df_gross.empty:
        raise ValueError(
            f"No gross outcomes found in fixed_r_results for target_r={target_r}, "
            f"version={execution_model_version}, resolution={resolution}."
        )

    # 2. Load slipped outcomes if not provided
    if df_slipped is None:
        if con is None:
            raise ValueError("con cannot be None when df_slipped is not provided")
        df_slipped = load_slipped_results(
            con,
            target_r=target_r,
            slippage_profile=s_profile.name,
            execution_model_version=execution_model_version,
            resolution=resolution,
        )
    if df_slipped.empty:
        raise ValueError(
            f"No slipped outcomes found in slipped_fixed_r_results for target_r={target_r}, "
            f"profile='{s_profile.name}'. Please run batch population first."
        )

    # Align DataFrames on setup_id
    df_gross = df_gross.sort_values("setup_id").reset_index(drop=True)
    df_slipped = df_slipped.sort_values("setup_id").reset_index(drop=True)

    if len(df_gross) != len(df_slipped) or not (df_gross["setup_id"] == df_slipped["setup_id"]).all():
        merged = pd.merge(
            df_gross,
            df_slipped,
            on="setup_id",
            suffixes=("_gross", "_slipped"),
            how="inner",
        )
    else:
        merged = df_gross.copy()
        for col in [
            "outcome",
            "fill_price",
            "exit_price",
            "target_price",
            "target_distance_ticks",
            "effective_target_r",
            "risk_ticks",
            "risk_points",
        ]:
            merged[f"{col}_slipped"] = df_slipped[col]
        merged.rename(
            columns={
                "outcome": "outcome_gross",
                "fill_price": "fill_price_gross",
                "exit_price": "exit_price_gross",
                "target_price": "target_price_gross",
                "target_distance_ticks": "target_distance_ticks_gross",
                "effective_target_r": "effective_target_r_gross",
                "risk_ticks": "risk_ticks_gross",
                "risk_points": "risk_points_gross",
            },
            inplace=True,
        )

    # Filter to requested setup_ids if specified (e.g. for candidate analysis)
    if setup_ids is not None:
        setup_id_set = set(setup_ids)
        merged = merged[merged["setup_id"].isin(setup_id_set)].reset_index(drop=True)

    eligible_setups = len(merged)

    # 3. Vectorized Position Sizing (Strictly Point-in-Time Safe)
    inst_upper = merged["instrument"].astype(str).str.upper() if eligible_setups > 0 else pd.Series(dtype=str)
    tick_values = np.where(inst_upper == "ES", 12.50, 5.00) if eligible_setups > 0 else np.array([])
    point_values = np.where(inst_upper == "ES", 50.0, 20.0) if eligible_setups > 0 else np.array([])

    if eligible_setups > 0:
        ref_price = merged["signal_entry_reference"].astype(float)
        stop_price = merged["structural_stop_price"].astype(float)
        geom_risk_points = (ref_price - stop_price).abs()
        geom_risk_ticks = np.round(geom_risk_points / 0.25).astype(int)

        risk_per_contract_usd = geom_risk_ticks * tick_values
        contracts = np.where(
            risk_per_contract_usd > 0,
            np.floor(risk_budget_usd / risk_per_contract_usd).astype(int),
            0,
        )
        planned_position_risk_usd = contracts * risk_per_contract_usd

        valid_outcome_gross = merged["outcome_gross"].isin(["WIN", "LOSS", "AMBIGUOUS", "NO_EXIT"])
        is_tradeable = (contracts > 0) & valid_outcome_gross & (geom_risk_ticks > 0)

        tradeable_setups = int(is_tradeable.sum())
        untradeable_setups = eligible_setups - tradeable_setups
        tradeability_rate = tradeable_setups / eligible_setups if eligible_setups > 0 else 0.0

        zero_contract_setups = int(((contracts == 0) & valid_outcome_gross & (geom_risk_ticks > 0)).sum())
        invalid_setups = int((~valid_outcome_gross | (geom_risk_ticks <= 0)).sum())
    else:
        geom_risk_ticks = np.array([], dtype=int)
        contracts = np.array([], dtype=int)
        planned_position_risk_usd = np.array([], dtype=float)
        is_tradeable = np.array([], dtype=bool)
        tradeable_setups = 0
        untradeable_setups = 0
        tradeability_rate = 0.0
        zero_contract_setups = 0
        invalid_setups = 0

    if tradeable_setups == 0:
        result = {
            "target_r": target_r,
            "risk_budget_usd": risk_budget_usd,
            "fee_profile_name": f_profile.name,
            "fee_description": f_profile.description,
            "fee_profile_is_provisional": f_profile.is_provisional,
            "slippage_profile_name": s_profile.name,
            "slippage_description": s_profile.description,
            "execution_model_version": execution_model_version,
            "resolution": resolution,
            "eligible_setups": eligible_setups,
            "matched_setups": eligible_setups,
            "tradeable_setups": 0,
            "untradeable_setups": untradeable_setups,
            "tradeability_rate": 0.0,
            "zero_contract_setups": zero_contract_setups,
            "invalid_setups": invalid_setups,
            "gross_wins": 0,
            "gross_losses": 0,
            "gross_ambiguous": 0,
            "gross_no_exit": 0,
            "gross_decided_trades": 0,
            "gross_wr": None,
            "slipped_wins": 0,
            "slipped_losses": 0,
            "slipped_ambiguous": 0,
            "slipped_no_exit": 0,
            "slipped_decided_trades": 0,
            "slipped_wr": None,
            "executable_wins": 0,
            "executable_losses": 0,
            "executable_wr": None,
            "decided_trades": 0,
            "ambiguous": 0,
            "no_exit": 0,
            "outcome_changed_count": 0,
            "outcome_changed_pct": 0.0,
            "transition_matrix": [],
            "gross_expectancy_r": None,
            "fee_adjusted_expectancy_r": None,
            "slippage_adjusted_expectancy_r": None,
            "execution_adjusted_expectancy_r": None,
            "all_in_net_expectancy_r": None,
            "gross_total_r": 0.0,
            "fee_drag_r": 0.0,
            "fee_drag_usd": 0.0,
            "fees_usd": 0.0,
            "slippage_drag_r": 0.0,
            "execution_drag_r": 0.0,
            "slippage_drag_usd": 0.0,
            "execution_drag_usd": 0.0,
            "total_execution_drag_r": 0.0,
            "total_drag_r": 0.0,
            "gross_pnl_usd": 0.0,
            "net_total_r": 0.0,
            "net_pnl_usd": 0.0,
            "avg_contracts": 0.0,
            "median_contracts": 0.0,
            "avg_planned_risk_usd": 0.0,
            "avg_risk_ticks": 0.0,
            "median_risk_ticks": 0.0,
            "instrument_counts": {"ES": 0, "NQ": 0},
            "instrument_net_expectancy": {"ES": None, "NQ": None},
            "risk_tick_buckets": [],
            "planned_risk_buckets": [],
            "contract_quantity_buckets": [],
            "instrument_breakdown": [],
        }
        if return_trade_rows:
            result["trade_rows"] = []
        return result

    # Filter to tradeable population
    t_df = merged[is_tradeable].copy()
    t_contracts = contracts[is_tradeable]
    t_planned_risk = planned_position_risk_usd[is_tradeable]
    t_inst = inst_upper[is_tradeable]
    t_point_val = point_values[is_tradeable]
    t_risk_ticks = geom_risk_ticks[is_tradeable]

    # 4. Vectorized Fee Computation
    # Slipped (executable) fees come from the shared per-trade helper; the gross reference
    # applies the same fee schedule to the gross outcome.
    is_buy = t_df["side"].astype(str).str.lower() == "buy"
    slipped_dollars = slipped_trade_dollars(
        contracts=t_contracts,
        instrument=t_inst,
        is_buy=is_buy.values,
        outcome_slipped=t_df["outcome_slipped"],
        fill_price=t_df["fill_price_slipped"].astype(float).values,
        exit_price=t_df["exit_price_slipped"].astype(float).values,
        fee_profile=f_profile,
    )
    t_fee_per_side = np.where(
        t_inst == "ES",
        f_profile.get_schedule("ES").total_per_contract_side_usd,
        f_profile.get_schedule("NQ").total_per_contract_side_usd,
    )
    t_entry_fee = t_contracts * t_fee_per_side
    gross_has_exit = t_df["outcome_gross"] != "NO_EXIT"

    t_gross_fee_usd = t_entry_fee + np.where(gross_has_exit, t_contracts * t_fee_per_side, 0.0)
    t_slipped_fee_usd = slipped_dollars["fee_usd"]

    t_gross_fee_r = t_gross_fee_usd / t_planned_risk
    t_slipped_fee_r = t_slipped_fee_usd / t_planned_risk

    # 5. Vectorized Gross P&L and R (Ideal Execution)
    g_fill = t_df["fill_price_gross"].astype(float).values
    g_exit = t_df["exit_price_gross"].astype(float).values

    g_pnl_points = np.where(is_buy, g_exit - g_fill, g_fill - g_exit)
    t_gross_pnl_usd = np.where(
        t_df["outcome_gross"].isin(["WIN", "LOSS"]),
        np.round(t_contracts * g_pnl_points * t_point_values_from_inst(t_inst), 2),
        0.0,
    )
    t_gross_r = np.where(
        t_df["outcome_gross"].isin(["WIN", "LOSS"]),
        np.round(t_gross_pnl_usd / t_planned_risk, 4),
        0.0,
    )

    # 6. Vectorized Slipped P&L and R
    t_slipped_pnl_usd = slipped_dollars["pnl_usd"]
    t_slipped_gross_r = np.where(
        t_df["outcome_slipped"].isin(["WIN", "LOSS"]),
        np.round(t_slipped_pnl_usd / t_planned_risk, 4),
        0.0,
    )

    # Net P&L and Net R
    t_net_pnl_usd = slipped_dollars["net_pnl_usd"]
    t_net_r = np.round(t_slipped_gross_r - t_slipped_fee_r, 4)

    # Drags
    t_slippage_drag_usd = np.round(t_gross_pnl_usd - t_slipped_pnl_usd, 2)
    t_slippage_drag_r = np.round(t_gross_r - t_slipped_gross_r, 4)
    t_total_drag_r = np.round(t_gross_r - t_net_r, 4)

    t_df["contracts"] = t_contracts
    t_df["planned_position_risk_usd"] = t_planned_risk
    t_df["gross_pnl_usd"] = t_gross_pnl_usd
    t_df["gross_r"] = t_gross_r
    t_df["gross_fee_usd"] = t_gross_fee_usd
    t_df["gross_fee_r"] = t_gross_fee_r
    t_df["slipped_pnl_usd"] = t_slipped_pnl_usd
    t_df["slipped_gross_r"] = t_slipped_gross_r
    t_df["slipped_fee_usd"] = t_slipped_fee_usd
    t_df["slipped_fee_r"] = t_slipped_fee_r
    t_df["net_pnl_usd"] = t_net_pnl_usd
    t_df["net_r"] = t_net_r
    t_df["slippage_drag_usd"] = t_slippage_drag_usd
    t_df["slippage_drag_r"] = t_slippage_drag_r
    t_df["total_drag_r"] = t_total_drag_r
    t_df["risk_ticks"] = t_risk_ticks

    # 7. Aggregate Outcome Counts
    g_counts = t_df["outcome_gross"].value_counts().to_dict()
    gross_wins = int(g_counts.get("WIN", 0))
    gross_losses = int(g_counts.get("LOSS", 0))
    gross_ambiguous = int(g_counts.get("AMBIGUOUS", 0))
    gross_no_exit = int(g_counts.get("NO_EXIT", 0))
    gross_decided = gross_wins + gross_losses

    s_counts = t_df["outcome_slipped"].value_counts().to_dict()
    slipped_wins = int(s_counts.get("WIN", 0))
    slipped_losses = int(s_counts.get("LOSS", 0))
    slipped_ambiguous = int(s_counts.get("AMBIGUOUS", 0))
    slipped_no_exit = int(s_counts.get("NO_EXIT", 0))
    slipped_decided = slipped_wins + slipped_losses

    gross_wr = round(gross_wins / gross_decided, 4) if gross_decided > 0 else None
    slipped_wr = round(slipped_wins / slipped_decided, 4) if slipped_decided > 0 else None

    # Outcome shift dynamics
    outcome_changed_mask = t_df["outcome_gross"] != t_df["outcome_slipped"]
    outcome_changed_count = int(outcome_changed_mask.sum())
    outcome_changed_pct = round(outcome_changed_count / tradeable_setups * 100.0, 2)

    # 8. Expectancy
    gross_decided_mask = t_df["outcome_gross"].isin(["WIN", "LOSS"])
    slipped_decided_mask = t_df["outcome_slipped"].isin(["WIN", "LOSS"])

    gross_expectancy_r = (
        round(float(t_df.loc[gross_decided_mask, "gross_r"].sum() / gross_decided), 4)
        if gross_decided > 0
        else None
    )
    fee_adjusted_expectancy_r = (
        round(
            float(
                (
                    t_df.loc[gross_decided_mask, "gross_r"]
                    - t_df.loc[gross_decided_mask, "gross_fee_r"]
                ).sum()
                / gross_decided
            ),
            4,
        )
        if gross_decided > 0
        else None
    )
    slippage_adjusted_expectancy_r = (
        round(float(t_df.loc[slipped_decided_mask, "slipped_gross_r"].sum() / slipped_decided), 4)
        if slipped_decided > 0
        else None
    )
    all_in_net_expectancy_r = (
        round(float(t_df.loc[slipped_decided_mask, "net_r"].sum() / slipped_decided), 4)
        if slipped_decided > 0
        else None
    )

    # 9. Aggregate Totals
    gross_total_r = round(float(t_df["gross_r"].sum()), 2)
    fee_drag_r = round(float(t_df["slipped_fee_r"].sum()), 2)
    slippage_drag_r = round(float(t_df["slippage_drag_r"].sum()), 2)
    total_execution_drag_r = round(float(t_df["total_drag_r"].sum()), 2)
    net_total_r = round(float(t_df["net_r"].sum()), 2)

    gross_pnl_usd = round(float(t_df["gross_pnl_usd"].sum()), 2)
    fees_usd = round(float(t_df["slipped_fee_usd"].sum()), 2)
    slippage_drag_usd = round(float(t_df["slippage_drag_usd"].sum()), 2)
    net_pnl_usd = round(float(t_df["net_pnl_usd"].sum()), 2)

    avg_contracts = round(float(t_contracts.mean()), 2)
    median_contracts = round(float(np.median(t_contracts)), 2)
    avg_planned_risk_usd = round(float(t_planned_risk.mean()), 2)
    avg_risk_ticks = round(float(t_risk_ticks.mean()), 2)
    median_risk_ticks = round(float(np.median(t_risk_ticks)), 2)

    # Instrument split
    es_count = int((t_inst == "ES").sum())
    nq_count = int((t_inst == "NQ").sum())
    instrument_counts = {"ES": es_count, "NQ": nq_count}

    sub_es = t_df[t_inst == "ES"]
    dec_es = int(sub_es["outcome_slipped"].isin(["WIN", "LOSS"]).sum())
    exp_es = round(float(sub_es.loc[sub_es["outcome_slipped"].isin(["WIN", "LOSS"]), "net_r"].sum() / dec_es), 4) if dec_es > 0 else None

    sub_nq = t_df[t_inst == "NQ"]
    dec_nq = int(sub_nq["outcome_slipped"].isin(["WIN", "LOSS"]).sum())
    exp_nq = round(float(sub_nq.loc[sub_nq["outcome_slipped"].isin(["WIN", "LOSS"]), "net_r"].sum() / dec_nq), 4) if dec_nq > 0 else None
    instrument_net_expectancy = {"ES": exp_es, "NQ": exp_nq}

    # 10. Outcome Transition Matrix
    matrix_df = (
        t_df.groupby(["outcome_gross", "outcome_slipped"])
        .size()
        .reset_index(name="count")
    )
    transition_matrix = []
    ordered_outcomes = ["WIN", "LOSS", "AMBIGUOUS", "NO_EXIT"]
    for from_o in ordered_outcomes:
        for to_o in ordered_outcomes:
            sub = matrix_df[
                (matrix_df["outcome_gross"] == from_o) & (matrix_df["outcome_slipped"] == to_o)
            ]
            cnt = int(sub["count"].iloc[0]) if not sub.empty else 0
            pct = round(cnt / tradeable_setups * 100.0, 2)
            transition_matrix.append(
                {
                    "from_outcome": from_o,
                    "to_outcome": to_o,
                    "count": cnt,
                    "pct_of_tradeable": pct,
                }
            )

    # 11. Diagnostic Distributions / Buckets
    risk_tick_buckets = _build_risk_tick_buckets(merged, is_tradeable, t_df)
    planned_risk_buckets = _build_planned_risk_buckets(merged, is_tradeable, t_df, risk_budget_usd)
    contract_quantity_buckets = _build_contract_buckets(merged, is_tradeable, t_df, contracts)
    instrument_breakdown = _build_instrument_breakdown(merged, is_tradeable, t_df)

    result = {
        "target_r": target_r,
        "risk_budget_usd": risk_budget_usd,
        "fee_profile_name": f_profile.name,
        "fee_description": f_profile.description,
        "fee_profile_is_provisional": f_profile.is_provisional,
        "slippage_profile_name": s_profile.name,
        "slippage_description": s_profile.description,
        "execution_model_version": execution_model_version,
        "resolution": resolution,
        "eligible_setups": eligible_setups,
        "matched_setups": eligible_setups,
        "tradeable_setups": tradeable_setups,
        "untradeable_setups": untradeable_setups,
        "tradeability_rate": round(tradeability_rate, 4),
        "zero_contract_setups": zero_contract_setups,
        "invalid_setups": invalid_setups,
        "gross_wins": gross_wins,
        "gross_losses": gross_losses,
        "gross_ambiguous": gross_ambiguous,
        "gross_no_exit": gross_no_exit,
        "gross_decided_trades": gross_decided,
        "gross_wr": gross_wr,
        "slipped_wins": slipped_wins,
        "slipped_losses": slipped_losses,
        "slipped_ambiguous": slipped_ambiguous,
        "slipped_no_exit": slipped_no_exit,
        "slipped_decided_trades": slipped_decided,
        "slipped_wr": slipped_wr,
        "executable_wins": slipped_wins,
        "executable_losses": slipped_losses,
        "executable_wr": slipped_wr,
        "decided_trades": slipped_decided,
        "ambiguous": slipped_ambiguous,
        "no_exit": slipped_no_exit,
        "outcome_changed_count": outcome_changed_count,
        "outcome_changed_pct": outcome_changed_pct,
        "transition_matrix": transition_matrix,
        "gross_expectancy_r": gross_expectancy_r,
        "fee_adjusted_expectancy_r": fee_adjusted_expectancy_r,
        "slippage_adjusted_expectancy_r": slippage_adjusted_expectancy_r,
        "execution_adjusted_expectancy_r": slippage_adjusted_expectancy_r,
        "all_in_net_expectancy_r": all_in_net_expectancy_r,
        "gross_total_r": gross_total_r,
        "fee_drag_r": fee_drag_r,
        "fee_drag_usd": fees_usd,
        "fees_usd": fees_usd,
        "slippage_drag_r": slippage_drag_r,
        "execution_drag_r": slippage_drag_r,
        "slippage_drag_usd": slippage_drag_usd,
        "execution_drag_usd": slippage_drag_usd,
        "total_execution_drag_r": total_execution_drag_r,
        "total_drag_r": total_execution_drag_r,
        "gross_pnl_usd": gross_pnl_usd,
        "net_total_r": net_total_r,
        "net_pnl_usd": net_pnl_usd,
        "avg_contracts": avg_contracts,
        "median_contracts": median_contracts,
        "avg_planned_risk_usd": avg_planned_risk_usd,
        "avg_risk_ticks": avg_risk_ticks,
        "median_risk_ticks": median_risk_ticks,
        "instrument_counts": instrument_counts,
        "instrument_net_expectancy": instrument_net_expectancy,
        "risk_tick_buckets": risk_tick_buckets,
        "planned_risk_buckets": planned_risk_buckets,
        "contract_quantity_buckets": contract_quantity_buckets,
        "instrument_breakdown": instrument_breakdown,
    }
    if return_trade_rows:
        result["trade_rows"] = t_df[
            [
                "setup_id", "gross_r", "net_r", "contracts", "outcome_gross", "outcome_slipped",
                "net_pnl_usd", "slipped_fee_usd", "slipped_pnl_usd", "planned_position_risk_usd",
            ]
        ].to_dict(orient="records")
    return result


def execution_trade_rows(
    con: duckdb.DuckDBPyConnection,
    *,
    target_r: float,
    risk_budget_usd: float,
    fee_profile: str | FeeProfile,
    slippage_profile: str | SlippageProfile,
    execution_model_version: str = "v1",
    resolution: str = "1m",
    setup_ids: Sequence[str] | set[str] | np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Return per-trade net-R rows from the authoritative execution-cost engine.

    This is the shared per-trade source for chronological path aggregation. Position sizing,
    stored slipped outcomes, fees, and net R therefore cannot drift from Candidate Execution.
    """
    metrics = _compute_execution_analysis(
        con=con,
        df_gross=None,
        df_slipped=None,
        target_r=target_r,
        risk_budget_usd=risk_budget_usd,
        f_profile=get_fee_profile(fee_profile),
        s_profile=get_slippage_profile(slippage_profile),
        execution_model_version=execution_model_version,
        resolution=resolution,
        setup_ids=setup_ids,
        return_trade_rows=True,
    )
    return list(metrics.get("trade_rows") or [])


def analyze_population_execution_costs(
    con: duckdb.DuckDBPyConnection,
    target_r: float = 2.0,
    risk_budget_usd: float = 300.0,
    fee_profile: str | FeeProfile = "prop_firm_standard",
    slippage_profile: str | SlippageProfile = "moderate",
    execution_model_version: str = "v1",
    resolution: str = "1m",
    setup_ids: Sequence[str] | set[str] | np.ndarray | None = None,
) -> ExecutionPopulationAnalysis:
    """Evaluate population-level execution costs for a given configuration.

    Args:
        con: Active DuckDB connection.
        target_r: Target R multiple (e.g. 1.0, 1.5, 2.0, 3.0).
        risk_budget_usd: Maximum dollar risk budget per trade (> 0).
        fee_profile: Fee profile name or FeeProfile instance.
        slippage_profile: Slippage profile name or SlippageProfile instance.
        execution_model_version: Execution model version string (default 'v1').
        resolution: Bar resolution (default '1m').
        setup_ids: Optional sequence of setup IDs to restrict analysis to.

    Returns:
        ExecutionPopulationAnalysis with all population metrics, distributions,
        and transition matrix.
    """
    f_profile = get_fee_profile(fee_profile)
    s_profile = get_slippage_profile(slippage_profile)

    m = _compute_execution_analysis(
        con=con,
        df_gross=None,
        df_slipped=None,
        target_r=target_r,
        risk_budget_usd=risk_budget_usd,
        f_profile=f_profile,
        s_profile=s_profile,
        execution_model_version=execution_model_version,
        resolution=resolution,
        setup_ids=setup_ids,
    )

    return ExecutionPopulationAnalysis(
        target_r=m["target_r"],
        risk_budget_usd=m["risk_budget_usd"],
        fee_profile_name=m["fee_profile_name"],
        fee_description=m["fee_description"],
        fee_profile_is_provisional=m["fee_profile_is_provisional"],
        slippage_profile_name=m["slippage_profile_name"],
        slippage_description=m["slippage_description"],
        execution_model_version=m["execution_model_version"],
        resolution=m["resolution"],
        eligible_setups=m["eligible_setups"],
        tradeable_setups=m["tradeable_setups"],
        untradeable_setups=m["untradeable_setups"],
        tradeability_rate=m["tradeability_rate"],
        zero_contract_setups=m["zero_contract_setups"],
        invalid_setups=m["invalid_setups"],
        gross_wins=m["gross_wins"],
        gross_losses=m["gross_losses"],
        gross_ambiguous=m["gross_ambiguous"],
        gross_no_exit=m["gross_no_exit"],
        gross_decided_trades=m["gross_decided_trades"],
        gross_wr=m["gross_wr"],
        slipped_wins=m["slipped_wins"],
        slipped_losses=m["slipped_losses"],
        slipped_ambiguous=m["slipped_ambiguous"],
        slipped_no_exit=m["slipped_no_exit"],
        slipped_decided_trades=m["slipped_decided_trades"],
        slipped_wr=m["slipped_wr"],
        outcome_changed_count=m["outcome_changed_count"],
        outcome_changed_pct=m["outcome_changed_pct"],
        transition_matrix=m["transition_matrix"],
        gross_expectancy_r=m["gross_expectancy_r"],
        fee_adjusted_expectancy_r=m["fee_adjusted_expectancy_r"],
        slippage_adjusted_expectancy_r=m["slippage_adjusted_expectancy_r"],
        all_in_net_expectancy_r=m["all_in_net_expectancy_r"],
        gross_total_r=m["gross_total_r"],
        fee_drag_r=m["fee_drag_r"],
        slippage_drag_r=m["slippage_drag_r"],
        total_execution_drag_r=m["total_execution_drag_r"],
        net_total_r=m["net_total_r"],
        gross_pnl_usd=m["gross_pnl_usd"],
        fees_usd=m["fees_usd"],
        slippage_drag_usd=m["slippage_drag_usd"],
        net_pnl_usd=m["net_pnl_usd"],
        avg_contracts=m["avg_contracts"],
        avg_planned_risk_usd=m["avg_planned_risk_usd"],
        risk_tick_buckets=m["risk_tick_buckets"],
        planned_risk_buckets=m["planned_risk_buckets"],
        contract_quantity_buckets=m["contract_quantity_buckets"],
        instrument_breakdown=m["instrument_breakdown"],
    )


def reconstruct_candidate_mask(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    candidate_id: str,
    period_scope: str = "all",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any], list[str]]:
    """Reconstruct exact boolean mask and matching setup IDs for a frozen candidate.

    Args:
        con: Active DuckDB connection.
        run_id: Combination research run ID.
        candidate_id: Candidate ID within that run.
        period_scope: 'all', 'discovery', or 'confirmation'.

    Returns:
        tuple of (candidate_mask_bool_array, matching_setup_ids, candidate_row, run_row, predicate_labels)
    """
    from src.research.combination_store import get_run, get_candidate, get_predicates
    from src.research.combination_matrix import load_population, evaluate_predicate_matrix, PredicateDraft

    run = get_run(con, run_id)
    if run is None:
        raise ValueError(f"Combination run '{run_id}' not found in combination_runs.")

    candidate = get_candidate(con, run_id, candidate_id)
    if candidate is None:
        raise ValueError(f"Candidate '{candidate_id}' not found in run '{run_id}'.")

    scope = str(period_scope).lower().strip()
    if scope not in ("all", "discovery", "confirmation"):
        raise ValueError(f"Unknown period_scope '{period_scope}'. Choose from: 'all', 'discovery', 'confirmation'.")

    pop = load_population(
        con,
        target_r=float(run["target_r"]),
        execution_model_version=run.get("execution_model_version", "v1"),
        resolution=run.get("resolution", "1m"),
    )

    preds = get_predicates(con, run_id)
    pred_map = {p["predicate_id"]: p for p in preds}

    pids = [pid.strip() for pid in candidate["predicate_ids"].split(",") if pid.strip()]
    predicate_labels = [pred_map[pid]["label"] for pid in pids if pid in pred_map]

    drafts = [
        PredicateDraft(
            field=pred_map[pid]["field"],
            operator=pred_map[pid]["operator"],
            value=pred_map[pid]["value"],
            source=pred_map[pid]["source"],
            rule_source=pred_map[pid].get("rule_source", "setup"),
            timeframe=pred_map[pid].get("timeframe"),
        )
        for pid in pids
        if pid in pred_map
    ]

    if drafts:
        mat = evaluate_predicate_matrix(con, pop, drafts)
        cand_mask = mat.all(axis=1)
    else:
        cand_mask = np.ones(len(pop), dtype=bool)

    # Apply exact persisted period boundaries
    if scope == "discovery":
        disc_end = np.datetime64(run["discovery_end"], "D")
        p_mask = pop.session_dates <= disc_end
        if run.get("discovery_start"):
            disc_start = np.datetime64(run["discovery_start"], "D")
            p_mask &= pop.session_dates >= disc_start
        cand_mask &= p_mask
    elif scope == "confirmation":
        conf_start = np.datetime64(run["confirmation_start"], "D")
        p_mask = pop.session_dates >= conf_start
        if run.get("confirmation_end"):
            conf_end = np.datetime64(run["confirmation_end"], "D")
            p_mask &= pop.session_dates <= conf_end
        cand_mask &= p_mask

    matching_setup_ids = pop.setup_ids[cand_mask]
    return cand_mask, matching_setup_ids, candidate, run, predicate_labels


def analyze_candidate_execution_costs(
    con: duckdb.DuckDBPyConnection,
    candidate_id: str,
    run_id: str,
    target_r: float | None = None,
    risk_budget_usd: float = 300.0,
    fee_profile: str | FeeProfile = "prop_firm_standard",
    slippage_profile: str | SlippageProfile | None = None,
    execution_profile: str | SlippageProfile | None = None,
    period_scope: str = "all",
    execution_model_version: str = "v1",
    resolution: str = "1m",
    *,
    _precomputed_setup_ids: Sequence[str] | set[str] | None = None,
    _candidate_record: dict[str, Any] | None = None,
    _run_record: dict[str, Any] | None = None,
    _df_gross: pd.DataFrame | None = None,
    _df_slipped: pd.DataFrame | None = None,
) -> ExecutionCandidateAnalysis:
    """Evaluate candidate-level execution costs for a frozen Combination Research candidate.

    Args:
        con: Active DuckDB connection.
        candidate_id: Frozen candidate ID.
        run_id: Combination research run ID.
        target_r: Target R multiple (defaults to run's target_r if None).
        risk_budget_usd: Dollar risk budget per trade.
        fee_profile: Fee profile name or FeeProfile instance.
        slippage_profile: Adverse execution profile name or SlippageProfile instance (alias execution_profile).
        execution_profile: Alias for slippage_profile.
        period_scope: 'all', 'discovery', or 'confirmation'.
        execution_model_version: Execution model version string ('v1').
        resolution: Replay resolution ('1m').

    Returns:
        ExecutionCandidateAnalysis containing exact candidate-level statistics.
    """
    slip_prof = execution_profile if execution_profile is not None else (slippage_profile or "moderate")
    f_profile = get_fee_profile(fee_profile)
    s_profile = get_slippage_profile(slip_prof)

    if _precomputed_setup_ids is not None:
        from src.research.combination_store import get_run, get_candidate

        matching_setup_ids = _precomputed_setup_ids
        cand_record = _candidate_record or get_candidate(con, run_id, candidate_id)
        if cand_record is None:
            raise ValueError(f"Candidate '{candidate_id}' not found in run '{run_id}'.")
        run_record = _run_record or get_run(con, run_id)
        if run_record is None:
            raise ValueError(f"Run '{run_id}' not found.")
        pred_labels = []
        rule_desc = cand_record.get("filter_description", "")
    else:
        cand_mask, matching_setup_ids, cand_record, run_record, pred_labels = reconstruct_candidate_mask(
            con, run_id, candidate_id, period_scope=period_scope
        )
        rule_desc = cand_record.get("filter_description", "")

    eff_target_r = _resolve_candidate_target(run_record, target_r)

    metrics = _compute_execution_analysis(
        con=con,
        df_gross=_df_gross,
        df_slipped=_df_slipped,
        target_r=eff_target_r,
        risk_budget_usd=risk_budget_usd,
        f_profile=f_profile,
        s_profile=s_profile,
        execution_model_version=execution_model_version,
        resolution=resolution,
        setup_ids=matching_setup_ids,
    )

    return ExecutionCandidateAnalysis(
        candidate_id=candidate_id,
        run_id=run_id,
        target_r=eff_target_r,
        rule_description=rule_desc,
        predicate_labels=pred_labels,
        period_scope=period_scope,
        fee_profile_name=metrics["fee_profile_name"],
        fee_description=metrics["fee_description"],
        fee_profile_is_provisional=metrics["fee_profile_is_provisional"],
        slippage_profile_name=metrics["slippage_profile_name"],
        slippage_description=metrics["slippage_description"],
        execution_model_version=metrics["execution_model_version"],
        resolution=metrics["resolution"],
        matched_setups=metrics["matched_setups"],
        tradeable_setups=metrics["tradeable_setups"],
        untradeable_setups=metrics["untradeable_setups"],
        tradeability_rate=metrics["tradeability_rate"],
        decided_trades=metrics["decided_trades"],
        gross_decided_trades=metrics["gross_decided_trades"],
        ambiguous=metrics["ambiguous"],
        no_exit=metrics["no_exit"],
        zero_contract_setups=metrics["zero_contract_setups"],
        invalid_setups=metrics["invalid_setups"],
        gross_wins=metrics["gross_wins"],
        gross_losses=metrics["gross_losses"],
        gross_ambiguous=metrics["gross_ambiguous"],
        gross_no_exit=metrics["gross_no_exit"],
        gross_wr=metrics["gross_wr"],
        gross_expectancy_r=metrics["gross_expectancy_r"],
        gross_total_r=metrics["gross_total_r"],
        gross_pnl_usd=metrics["gross_pnl_usd"],
        fee_adjusted_expectancy_r=metrics["fee_adjusted_expectancy_r"],
        fee_drag_r=metrics["fee_drag_r"],
        fee_drag_usd=metrics["fee_drag_usd"],
        executable_wins=metrics["executable_wins"],
        executable_losses=metrics["executable_losses"],
        executable_wr=metrics["executable_wr"],
        execution_adjusted_expectancy_r=metrics["execution_adjusted_expectancy_r"],
        execution_drag_r=metrics["execution_drag_r"],
        execution_drag_usd=metrics["execution_drag_usd"],
        outcome_changed_count=metrics["outcome_changed_count"],
        outcome_changed_pct=metrics["outcome_changed_pct"],
        all_in_net_expectancy_r=metrics["all_in_net_expectancy_r"],
        net_total_r=metrics["net_total_r"],
        net_pnl_usd=metrics["net_pnl_usd"],
        total_drag_r=metrics["total_drag_r"],
        avg_contracts=metrics["avg_contracts"],
        median_contracts=metrics["median_contracts"],
        avg_planned_risk_usd=metrics["avg_planned_risk_usd"],
        avg_risk_ticks=metrics["avg_risk_ticks"],
        median_risk_ticks=metrics["median_risk_ticks"],
        instrument_counts=metrics["instrument_counts"],
        instrument_net_expectancy=metrics["instrument_net_expectancy"],
        transition_matrix=metrics["transition_matrix"],
        risk_tick_buckets=metrics["risk_tick_buckets"],
        planned_risk_buckets=metrics["planned_risk_buckets"],
        contract_quantity_buckets=metrics["contract_quantity_buckets"],
        instrument_breakdown=metrics["instrument_breakdown"],
    )


def compare_candidate_execution_scenarios(
    con: duckdb.DuckDBPyConnection,
    candidate_id: str,
    run_id: str,
    target_r: float | None = None,
    risk_budget_usd: float = 300.0,
    fee_profile: str | FeeProfile = "prop_firm_standard",
    period_scope: str = "all",
    slippages: Sequence[str] = ("zero", "light", "moderate", "heavy", "stress"),
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> list[dict[str, Any]]:
    """Compare one candidate across execution penalty scenarios."""
    cand_mask, matching_setup_ids, cand_row, run_row, pred_labels = reconstruct_candidate_mask(
        con, run_id, candidate_id, period_scope=period_scope
    )

    eff_target_r = _resolve_candidate_target(run_row, target_r)

    # Preload gross outcomes once
    df_gross = load_slipped_results(
        con,
        target_r=eff_target_r,
        slippage_profile="zero",
        execution_model_version=execution_model_version,
        resolution=resolution,
    )

    results = []

    # 1. Ideal reference: 0 penalty, 0 fees
    an_ideal = analyze_candidate_execution_costs(
        con=con,
        candidate_id=candidate_id,
        run_id=run_id,
        target_r=eff_target_r,
        risk_budget_usd=risk_budget_usd,
        fee_profile="zero_fee",
        slippage_profile="zero",
        period_scope=period_scope,
        execution_model_version=execution_model_version,
        resolution=resolution,
        _precomputed_setup_ids=matching_setup_ids,
        _candidate_record=cand_row,
        _run_record=run_row,
        _df_gross=df_gross,
        _df_slipped=df_gross,
    )
    results.append({
        "scenario": "Ideal Reference (0 penalty, 0 fees)",
        "slippage_profile": "zero",
        "fee_profile": "zero_fee",
        "matched_setups": an_ideal.matched_setups,
        "tradeable_setups": an_ideal.tradeable_setups,
        "decided_trades": an_ideal.decided_trades,
        "wr": an_ideal.executable_wr,
        "expectancy_r": an_ideal.all_in_net_expectancy_r,
        "total_r": an_ideal.net_total_r,
        "net_pnl_usd": an_ideal.net_pnl_usd,
        "fee_drag_r": 0.0,
        "execution_drag_r": 0.0,
        "total_drag_r": 0.0,
        "outcome_shift_pct": 0.0,
    })

    # 2. Zero execution penalty + fees
    an_zero = analyze_candidate_execution_costs(
        con=con,
        candidate_id=candidate_id,
        run_id=run_id,
        target_r=eff_target_r,
        risk_budget_usd=risk_budget_usd,
        fee_profile=fee_profile,
        slippage_profile="zero",
        period_scope=period_scope,
        execution_model_version=execution_model_version,
        resolution=resolution,
        _precomputed_setup_ids=matching_setup_ids,
        _candidate_record=cand_row,
        _run_record=run_row,
        _df_gross=df_gross,
        _df_slipped=df_gross,
    )
    results.append({
        "scenario": "Zero execution penalty + fees",
        "slippage_profile": "zero",
        "fee_profile": an_zero.fee_profile_name,
        "matched_setups": an_zero.matched_setups,
        "tradeable_setups": an_zero.tradeable_setups,
        "decided_trades": an_zero.decided_trades,
        "wr": an_zero.executable_wr,
        "expectancy_r": an_zero.all_in_net_expectancy_r,
        "total_r": an_zero.net_total_r,
        "net_pnl_usd": an_zero.net_pnl_usd,
        "fee_drag_r": an_zero.fee_drag_r,
        "execution_drag_r": 0.0,
        "total_drag_r": an_zero.total_drag_r,
        "outcome_shift_pct": 0.0,
    })

    scenario_names = {
        "light": "Light execution penalty (1 tick) + fees",
        "moderate": "Moderate execution penalty (2 ticks) + fees",
        "heavy": "Heavy execution penalty (4 ticks) + fees",
        "stress": "Stress sensitivity (8 ticks) + fees",
    }

    # 3. Penalties + fees
    for slip in slippages:
        if slip in ("zero", "ideal"):
            continue
        df_slip = load_slipped_results(
            con,
            target_r=eff_target_r,
            slippage_profile=slip,
            execution_model_version=execution_model_version,
            resolution=resolution,
        )
        an_slip = analyze_candidate_execution_costs(
            con=con,
            candidate_id=candidate_id,
            run_id=run_id,
            target_r=eff_target_r,
            risk_budget_usd=risk_budget_usd,
            fee_profile=fee_profile,
            slippage_profile=slip,
            period_scope=period_scope,
            execution_model_version=execution_model_version,
            resolution=resolution,
            _precomputed_setup_ids=matching_setup_ids,
            _candidate_record=cand_row,
            _run_record=run_row,
            _df_gross=df_gross,
            _df_slipped=df_slip,
        )
        label = scenario_names.get(slip.lower(), f"{slip.capitalize()} execution penalty + fees")
        results.append({
            "scenario": label,
            "slippage_profile": slip,
            "fee_profile": an_slip.fee_profile_name,
            "matched_setups": an_slip.matched_setups,
            "tradeable_setups": an_slip.tradeable_setups,
            "decided_trades": an_slip.decided_trades,
            "wr": an_slip.executable_wr,
            "expectancy_r": an_slip.all_in_net_expectancy_r,
            "total_r": an_slip.net_total_r,
            "net_pnl_usd": an_slip.net_pnl_usd,
            "fee_drag_r": an_slip.fee_drag_r,
            "execution_drag_r": an_slip.execution_drag_r,
            "total_drag_r": an_slip.total_drag_r,
            "outcome_shift_pct": an_slip.outcome_changed_pct,
        })

    return results


def compare_candidate_set(
    con: duckdb.DuckDBPyConnection,
    run_id: str,
    candidate_ids: Sequence[str] | None = None,
    target_r: float | None = None,
    risk_budget_usd: float = 300.0,
    fee_profile: str | FeeProfile = "prop_firm_standard",
    execution_profiles: Sequence[str] = ("zero", "light", "moderate", "heavy", "stress"),
    period_scope: str = "all",
    candidate_view: str = "pareto",
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> list[dict[str, Any]]:
    """Batch evaluate multiple candidates across execution penalty levels."""
    from src.research.combination_store import get_run, get_candidates, get_predicates
    from src.research.combination_matrix import load_population, evaluate_predicate_matrix, PredicateDraft

    run = get_run(con, run_id)
    if run is None:
        raise ValueError(f"Combination run '{run_id}' not found in combination_runs.")

    eff_target_r = _resolve_candidate_target(run, target_r)

    # 1. Fetch candidates
    if candidate_ids is not None:
        cid_list = list(candidate_ids)
        if not cid_list:
            return []
        placeholders = ", ".join("?" for _ in cid_list)
        rows_raw = con.execute(
            f"SELECT candidate_id, filter_description, predicate_ids, is_pareto, selection_reasons, "
            f"discovery_total, confirmation_total, discovery_expectancy_r, confirmation_expectancy_r "
            f"FROM combination_results WHERE run_id = ? AND candidate_id IN ({placeholders})",
            [run_id, *cid_list],
        ).fetchall()
        row_map = {r[0]: r for r in rows_raw}
        cand_rows = [row_map[cid] for cid in cid_list if cid in row_map]
    else:
        cands_data = get_candidates(con, run_id, view=candidate_view, limit=5000)
        cand_rows = [
            (
                c["candidate_id"],
                c["filter_description"],
                c["predicate_ids"],
                c["is_pareto"],
                c.get("selection_reasons"),
                c["discovery_total"],
                c["confirmation_total"],
                c["discovery_expectancy_r"],
                c.get("confirmation_expectancy_r"),
            )
            for c in cands_data["rows"]
        ]

    if not cand_rows:
        return []

    # 2. Load population and evaluate full predicate matrix once
    pop = load_population(
        con,
        target_r=eff_target_r,
        execution_model_version=execution_model_version,
        resolution=resolution,
    )

    preds = get_predicates(con, run_id)
    pred_id_to_idx = {p["predicate_id"]: i for i, p in enumerate(preds)}
    all_drafts = [
        PredicateDraft(
            field=p["field"],
            operator=p["operator"],
            value=p["value"],
            source=p["source"],
            rule_source=p.get("rule_source", "setup"),
            timeframe=p.get("timeframe"),
        )
        for p in preds
    ]
    matrix = evaluate_predicate_matrix(con, pop, all_drafts)

    # Period scope mask
    scope = str(period_scope).lower().strip()
    if scope == "discovery":
        disc_end = np.datetime64(run["discovery_end"], "D")
        scope_mask = pop.session_dates <= disc_end
        if run.get("discovery_start"):
            scope_mask &= pop.session_dates >= np.datetime64(run["discovery_start"], "D")
    elif scope == "confirmation":
        conf_start = np.datetime64(run["confirmation_start"], "D")
        scope_mask = pop.session_dates >= conf_start
        if run.get("confirmation_end"):
            scope_mask &= pop.session_dates <= np.datetime64(run["confirmation_end"], "D")
    else:
        scope_mask = np.ones(len(pop), dtype=bool)

    # Optional confirmation mask for reporting confirmation metrics alongside
    conf_boundary = np.datetime64(run["confirmation_start"], "D")
    conf_only_mask = pop.session_dates >= conf_boundary

    # 3. Preload execution profiles aligned with pop.setup_ids
    f_prof = get_fee_profile(fee_profile)
    req_profiles = list(dict.fromkeys(["zero", *execution_profiles]))
    profile_dfs = {}
    for p in req_profiles:
        raw_df = load_slipped_results(
            con,
            target_r=eff_target_r,
            slippage_profile=p,
            execution_model_version=execution_model_version,
            resolution=resolution,
        )
        profile_dfs[p] = raw_df.set_index("setup_id").reindex(pop.setup_ids).reset_index()

    df_gross = profile_dfs["zero"]

    aligned_profiles = {}
    for p in req_profiles:
        df_s = profile_dfs[p]
        merged = df_gross.copy()
        for col in ["outcome", "fill_price", "exit_price", "target_price", "target_distance_ticks", "effective_target_r", "risk_ticks", "risk_points"]:
            merged[f"{col}_slipped"] = df_s[col]
        merged.rename(columns={
            "outcome": "outcome_gross",
            "fill_price": "fill_price_gross",
            "exit_price": "exit_price_gross",
            "target_price": "target_price_gross",
            "target_distance_ticks": "target_distance_ticks_gross",
            "effective_target_r": "effective_target_r_gross",
            "risk_ticks": "risk_ticks_gross",
            "risk_points": "risk_points_gross",
        }, inplace=True)

        inst_upper = merged["instrument"].astype(str).str.upper()
        tick_values = np.where(inst_upper == "ES", 12.50, 5.00)
        point_values = np.where(inst_upper == "ES", 50.0, 20.0)

        ref_price = merged["signal_entry_reference"].astype(float)
        stop_price = merged["structural_stop_price"].astype(float)
        geom_risk_points = (ref_price - stop_price).abs()
        geom_risk_ticks = np.round(geom_risk_points / 0.25).astype(int)

        risk_per_contract_usd = geom_risk_ticks * tick_values
        contracts = np.where(risk_per_contract_usd > 0, np.floor(risk_budget_usd / risk_per_contract_usd).astype(int), 0)
        planned_risk = contracts * risk_per_contract_usd
        valid_outcome_gross = merged["outcome_gross"].isin(["WIN", "LOSS", "AMBIGUOUS", "NO_EXIT"])
        is_tradeable = (contracts > 0) & valid_outcome_gross & (geom_risk_ticks > 0)

        fee_side_es = f_prof.get_schedule("ES").total_per_contract_side_usd
        fee_side_nq = f_prof.get_schedule("NQ").total_per_contract_side_usd
        t_fee_per_side = np.where(inst_upper == "ES", fee_side_es, fee_side_nq)

        t_entry_fee = contracts * t_fee_per_side
        gross_has_exit = merged["outcome_gross"] != "NO_EXIT"
        slipped_has_exit = merged["outcome_slipped"] != "NO_EXIT"

        gross_fee_usd = t_entry_fee + np.where(gross_has_exit, contracts * t_fee_per_side, 0.0)
        slipped_fee_usd = t_entry_fee + np.where(slipped_has_exit, contracts * t_fee_per_side, 0.0)

        is_buy = merged["side"].astype(str).str.lower() == "buy"

        g_fill = merged["fill_price_gross"].astype(float).values
        g_exit = merged["exit_price_gross"].astype(float).values
        g_pnl_points = np.where(is_buy, g_exit - g_fill, g_fill - g_exit)
        gross_pnl_usd = np.where(merged["outcome_gross"].isin(["WIN", "LOSS"]), np.round(contracts * g_pnl_points * point_values, 2), 0.0)
        gross_r = np.where((planned_risk > 0) & merged["outcome_gross"].isin(["WIN", "LOSS"]), np.round(gross_pnl_usd / np.maximum(planned_risk, 1e-9), 4), 0.0)

        gross_fee_r = np.where(planned_risk > 0, gross_fee_usd / np.maximum(planned_risk, 1e-9), 0.0)
        slipped_fee_r = np.where(planned_risk > 0, slipped_fee_usd / np.maximum(planned_risk, 1e-9), 0.0)

        s_fill = merged["fill_price_slipped"].astype(float).values
        s_exit = merged["exit_price_slipped"].astype(float).values
        s_pnl_points = np.where(is_buy, s_exit - s_fill, s_fill - s_exit)
        slipped_pnl_usd = np.where(merged["outcome_slipped"].isin(["WIN", "LOSS"]), np.round(contracts * s_pnl_points * point_values, 2), 0.0)
        slipped_gross_r = np.where((planned_risk > 0) & merged["outcome_slipped"].isin(["WIN", "LOSS"]), np.round(slipped_pnl_usd / np.maximum(planned_risk, 1e-9), 4), 0.0)

        net_r = np.round(slipped_gross_r - slipped_fee_r, 4)

        aligned_profiles[p] = {
            "is_tradeable": is_tradeable,
            "contracts": contracts,
            "geom_risk_ticks": geom_risk_ticks,
            "gross_r": gross_r,
            "gross_fee_r": gross_fee_r,
            "net_r": net_r,
            "outcome_gross": merged["outcome_gross"].values,
            "outcome_slipped": merged["outcome_slipped"].values,
        }

    # 4. Evaluate each candidate
    batch_rows = []
    base_data = aligned_profiles["zero"]

    for row in cand_rows:
        cid = row[0]
        rule_desc = row[1]
        pids_str = row[2]
        is_pareto = bool(row[3])
        reasons = row[4]
        disc_tot = row[5]
        conf_tot = row[6]

        cand_pids = [pid.strip() for pid in pids_str.split(",") if pid.strip()]
        col_indices = [pred_id_to_idx[pid] for pid in cand_pids if pid in pred_id_to_idx]
        if col_indices:
            cand_mask = matrix[:, col_indices].all(axis=1)
        else:
            cand_mask = np.ones(len(pop), dtype=bool)

        scoped_mask = cand_mask & scope_mask
        matched_n = int(scoped_mask.sum())

        t_mask = scoped_mask & base_data["is_tradeable"]
        tradeable_n = int(t_mask.sum())
        tradeability_pct = round(tradeable_n / matched_n * 100.0, 1) if matched_n > 0 else 0.0
        avg_risk = round(float(base_data["geom_risk_ticks"][t_mask].mean()), 1) if tradeable_n > 0 else 0.0
        median_risk = round(float(np.median(base_data["geom_risk_ticks"][t_mask])), 1) if tradeable_n > 0 else 0.0
        avg_contracts = round(float(base_data["contracts"][t_mask].mean()), 2) if tradeable_n > 0 else 0.0

        # Gross exp
        g_dec = (base_data["outcome_gross"][t_mask] == "WIN") | (base_data["outcome_gross"][t_mask] == "LOSS")
        g_dec_n = int(g_dec.sum())
        gross_exp = round(float(base_data["gross_r"][t_mask][g_dec].sum() / g_dec_n), 4) if g_dec_n > 0 else None

        # Fees only exp
        fees_exp = round(float((base_data["gross_r"][t_mask][g_dec] - base_data["gross_fee_r"][t_mask][g_dec]).sum() / g_dec_n), 4) if g_dec_n > 0 else None

        # Net exp per profile
        profile_exps = {}
        for p in ("light", "moderate", "heavy", "stress"):
            if p in aligned_profiles:
                dp = aligned_profiles[p]
                p_t_mask = scoped_mask & dp["is_tradeable"]
                s_dec = (dp["outcome_slipped"][p_t_mask] == "WIN") | (dp["outcome_slipped"][p_t_mask] == "LOSS")
                s_dec_n = int(s_dec.sum())
                exp = round(float(dp["net_r"][p_t_mask][s_dec].sum() / s_dec_n), 4) if s_dec_n > 0 else None
                profile_exps[p] = exp
            else:
                profile_exps[p] = None

        # Outcome shift @ 2t (moderate)
        shift_2t = 0.0
        if "moderate" in aligned_profiles and tradeable_n > 0:
            d_mod = aligned_profiles["moderate"]
            p_t_mask = scoped_mask & d_mod["is_tradeable"]
            changed = int((d_mod["outcome_gross"][p_t_mask] != d_mod["outcome_slipped"][p_t_mask]).sum())
            shift_2t = round(changed / tradeable_n * 100.0, 2)

        # Optional confirmation period metrics
        conf_cand_mask = cand_mask & conf_only_mask
        conf_t_mask = conf_cand_mask & base_data["is_tradeable"]
        conf_g_dec = (base_data["outcome_gross"][conf_t_mask] == "WIN") | (base_data["outcome_gross"][conf_t_mask] == "LOSS")
        conf_g_dec_n = int(conf_g_dec.sum())
        conf_gross_exp = round(float(base_data["gross_r"][conf_t_mask][conf_g_dec].sum() / conf_g_dec_n), 4) if conf_g_dec_n > 0 else None

        conf_1t_exp = None
        if "light" in aligned_profiles:
            d_light = aligned_profiles["light"]
            cl_t_mask = conf_cand_mask & d_light["is_tradeable"]
            cl_dec = (d_light["outcome_slipped"][cl_t_mask] == "WIN") | (d_light["outcome_slipped"][cl_t_mask] == "LOSS")
            cl_dec_n = int(cl_dec.sum())
            conf_1t_exp = round(float(d_light["net_r"][cl_t_mask][cl_dec].sum() / cl_dec_n), 4) if cl_dec_n > 0 else None

        conf_2t_exp = None
        if "moderate" in aligned_profiles:
            d_mod = aligned_profiles["moderate"]
            cm_t_mask = conf_cand_mask & d_mod["is_tradeable"]
            cm_dec = (d_mod["outcome_slipped"][cm_t_mask] == "WIN") | (d_mod["outcome_slipped"][cm_t_mask] == "LOSS")
            cm_dec_n = int(cm_dec.sum())
            conf_2t_exp = round(float(d_mod["net_r"][cm_t_mask][cm_dec].sum() / cm_dec_n), 4) if cm_dec_n > 0 else None

        batch_rows.append({
            "candidate_id": cid,
            "rule_summary": rule_desc,
            "filter_description": rule_desc,
            "matched_setups": matched_n,
            "gross_n": matched_n,
            "tradeable_setups": tradeable_n,
            "tradeable_n": tradeable_n,
            "tradeability_pct": tradeability_pct,
            "gross_expectancy_r": gross_exp,
            "gross_exp": gross_exp,
            "fee_adjusted_expectancy_r": fees_exp,
            "fees_only_exp": fees_exp,
            "exp_1t": profile_exps.get("light"),
            "exp_2t": profile_exps.get("moderate"),
            "exp_4t": profile_exps.get("heavy"),
            "exp_8t": profile_exps.get("stress"),
            "avg_risk_ticks": avg_risk,
            "median_risk_ticks": median_risk,
            "avg_contracts": avg_contracts,
            "outcome_shift_2t": shift_2t,
            "outcome_shift_pct": shift_2t,
            "is_pareto": is_pareto,
            "selection_reasons": reasons,
            "discovery_total": disc_tot,
            "confirmation_total": conf_tot,
            "conf_gross_exp": conf_gross_exp,
            "conf_exp_1t": conf_1t_exp,
            "conf_exp_2t": conf_2t_exp,
        })

    return batch_rows


def t_point_values_from_inst(inst_series: pd.Series | np.ndarray) -> np.ndarray:
    """Helper to resolve point value in USD per instrument."""
    return np.where(inst_series == "ES", 50.0, 20.0)


def _build_risk_tick_buckets(
    merged: pd.DataFrame,
    is_tradeable: np.ndarray,
    t_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Build summary metrics across structural risk tick bands."""
    bands = [
        ("1-8 ticks", 1, 8),
        ("9-16 ticks", 9, 16),
        ("17-32 ticks", 17, 32),
        ("33-64 ticks", 33, 64),
        ("65-128 ticks", 65, 128),
        (">128 ticks", 129, 999999),
    ]

    # Calculate structural risk ticks for entire merged population
    ref_p = merged["signal_entry_reference"].astype(float)
    stop_p = merged["structural_stop_price"].astype(float)
    all_ticks = np.round((ref_p - stop_p).abs() / 0.25).astype(int)

    results = []
    for label, min_t, max_t in bands:
        in_band_all = (all_ticks >= min_t) & (all_ticks <= max_t)
        n_eligible = int(in_band_all.sum())

        t_sub = t_df[(t_df["risk_ticks"] >= min_t) & (t_df["risk_ticks"] <= max_t)]
        n_tradeable = len(t_sub)
        tradeability_rate = round(n_tradeable / n_eligible, 4) if n_eligible > 0 else 0.0

        if n_tradeable == 0:
            results.append(
                {
                    "bucket": label,
                    "min_ticks": min_t,
                    "max_ticks": max_t,
                    "eligible_n": n_eligible,
                    "tradeable_n": 0,
                    "tradeability_rate": tradeability_rate,
                    "avg_contracts": 0.0,
                    "gross_decided_trades": 0,
                    "slipped_decided_trades": 0,
                    "gross_wr": None,
                    "slipped_wr": None,
                    "fee_cost_r": None,
                    "slippage_drag_r": None,
                    "gross_expectancy_r": None,
                    "net_expectancy_r": None,
                    "outcome_changed_count": 0,
                    "outcome_change_rate": 0.0,
                    "gross_pnl_usd": 0.0,
                    "net_pnl_usd": 0.0,
                }
            )
            continue

        avg_c = round(float(t_sub["contracts"].mean()), 2)
        g_dec = int(t_sub["outcome_gross"].isin(["WIN", "LOSS"]).sum())
        s_dec = int(t_sub["outcome_slipped"].isin(["WIN", "LOSS"]).sum())

        g_wins = int((t_sub["outcome_gross"] == "WIN").sum())
        s_wins = int((t_sub["outcome_slipped"] == "WIN").sum())

        g_wr = round(g_wins / g_dec, 4) if g_dec > 0 else None
        s_wr = round(s_wins / s_dec, 4) if s_dec > 0 else None

        g_exp_r = (
            round(float(t_sub.loc[t_sub["outcome_gross"].isin(["WIN", "LOSS"]), "gross_r"].sum() / g_dec), 4)
            if g_dec > 0
            else None
        )
        s_exp_r = (
            round(float(t_sub.loc[t_sub["outcome_slipped"].isin(["WIN", "LOSS"]), "net_r"].sum() / s_dec), 4)
            if s_dec > 0
            else None
        )

        fee_cost_r = (
            round(float(t_sub["slipped_fee_r"].sum() / s_dec), 4)
            if s_dec > 0
            else round(float(t_sub["slipped_fee_r"].mean()), 4)
        )
        slip_drag_r = (
            round(float(t_sub["slippage_drag_r"].sum() / s_dec), 4)
            if s_dec > 0
            else round(float(t_sub["slippage_drag_r"].mean()), 4)
        )

        changed = int((t_sub["outcome_gross"] != t_sub["outcome_slipped"]).sum())
        change_rate = round(changed / n_tradeable, 4)

        results.append(
            {
                "bucket": label,
                "min_ticks": min_t,
                "max_ticks": max_t,
                "eligible_n": n_eligible,
                "tradeable_n": n_tradeable,
                "tradeability_rate": tradeability_rate,
                "avg_contracts": avg_c,
                "gross_decided_trades": g_dec,
                "slipped_decided_trades": s_dec,
                "gross_wr": g_wr,
                "slipped_wr": s_wr,
                "fee_cost_r": fee_cost_r,
                "slippage_drag_r": slip_drag_r,
                "gross_expectancy_r": g_exp_r,
                "net_expectancy_r": s_exp_r,
                "outcome_changed_count": changed,
                "outcome_change_rate": change_rate,
                "gross_pnl_usd": round(float(t_sub["gross_pnl_usd"].sum()), 2),
                "net_pnl_usd": round(float(t_sub["net_pnl_usd"].sum()), 2),
            }
        )

    return results


def _build_planned_risk_buckets(
    merged: pd.DataFrame,
    is_tradeable: np.ndarray,
    t_df: pd.DataFrame,
    risk_budget_usd: float,
) -> list[dict[str, Any]]:
    """Build summary metrics across planned dollar risk bands."""
    bands = [
        ("$0 - $100", 0.0, 100.0),
        ("$101 - $200", 100.01, 200.0),
        ("$201 - $250", 200.01, 250.0),
        ("$251 - $300", 250.01, 300.0),
        (">$300", 300.01, 999999.0),
    ]

    results = []
    for label, min_val, max_val in bands:
        sub = t_df[(t_df["planned_position_risk_usd"] >= min_val) & (t_df["planned_position_risk_usd"] <= max_val)]
        count = len(sub)
        if count == 0:
            continue
        g_dec = int(sub["outcome_gross"].isin(["WIN", "LOSS"]).sum())
        s_dec = int(sub["outcome_slipped"].isin(["WIN", "LOSS"]).sum())
        g_wins = int((sub["outcome_gross"] == "WIN").sum())
        s_wins = int((sub["outcome_slipped"] == "WIN").sum())

        results.append(
            {
                "bucket": label,
                "tradeable_n": count,
                "pct_of_tradeable": round(count / len(t_df) * 100.0, 2),
                "avg_contracts": round(float(sub["contracts"].mean()), 2),
                "avg_planned_risk_usd": round(float(sub["planned_position_risk_usd"].mean()), 2),
                "gross_wr": round(g_wins / g_dec, 4) if g_dec > 0 else None,
                "slipped_wr": round(s_wins / s_dec, 4) if s_dec > 0 else None,
                "net_expectancy_r": (
                    round(float(sub.loc[sub["outcome_slipped"].isin(["WIN", "LOSS"]), "net_r"].sum() / s_dec), 4)
                    if s_dec > 0
                    else None
                ),
                "net_pnl_usd": round(float(sub["net_pnl_usd"].sum()), 2),
            }
        )
    return results


def _build_contract_buckets(
    merged: pd.DataFrame,
    is_tradeable: np.ndarray,
    t_df: pd.DataFrame,
    contracts: np.ndarray,
) -> list[dict[str, Any]]:
    """Build summary metrics across contract quantity bands."""
    bands = [
        ("0 contracts (untradeable)", 0, 0),
        ("1 contract", 1, 1),
        ("2 contracts", 2, 2),
        ("3-5 contracts", 3, 5),
        ("6-10 contracts", 6, 10),
        (">10 contracts", 11, 999999),
    ]

    total_eligible = len(merged)
    results = []

    for label, min_c, max_c in bands:
        if min_c == 0:
            count = int((contracts == 0).sum())
            results.append(
                {
                    "contracts_band": label,
                    "count": count,
                    "pct_of_eligible": round(count / total_eligible * 100.0, 2),
                    "gross_wr": None,
                    "slipped_wr": None,
                    "fee_drag_r": 0.0,
                    "slippage_drag_r": 0.0,
                    "net_expectancy_r": None,
                    "net_pnl_usd": 0.0,
                }
            )
            continue

        sub = t_df[(t_df["contracts"] >= min_c) & (t_df["contracts"] <= max_c)]
        count = len(sub)
        if count == 0:
            continue

        g_dec = int(sub["outcome_gross"].isin(["WIN", "LOSS"]).sum())
        s_dec = int(sub["outcome_slipped"].isin(["WIN", "LOSS"]).sum())
        g_wins = int((sub["outcome_gross"] == "WIN").sum())
        s_wins = int((sub["outcome_slipped"] == "WIN").sum())

        results.append(
            {
                "contracts_band": label,
                "count": count,
                "pct_of_eligible": round(count / total_eligible * 100.0, 2),
                "gross_wr": round(g_wins / g_dec, 4) if g_dec > 0 else None,
                "slipped_wr": round(s_wins / s_dec, 4) if s_dec > 0 else None,
                "fee_drag_r": round(float(sub["slipped_fee_r"].sum()), 2),
                "slippage_drag_r": round(float(sub["slippage_drag_r"].sum()), 2),
                "net_expectancy_r": (
                    round(float(sub.loc[sub["outcome_slipped"].isin(["WIN", "LOSS"]), "net_r"].sum() / s_dec), 4)
                    if s_dec > 0
                    else None
                ),
                "net_pnl_usd": round(float(sub["net_pnl_usd"].sum()), 2),
            }
        )

    return results


def _build_instrument_breakdown(
    merged: pd.DataFrame,
    is_tradeable: np.ndarray,
    t_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Build comparative execution breakdown between ES and NQ."""
    inst_all = merged["instrument"].astype(str).str.upper()
    results = []

    for inst in ["ES", "NQ"]:
        eligible_n = int((inst_all == inst).sum())
        sub = t_df[t_df["instrument"].astype(str).str.upper() == inst]
        tradeable_n = len(sub)
        tradeability_rate = round(tradeable_n / eligible_n, 4) if eligible_n > 0 else 0.0

        if tradeable_n == 0:
            continue

        g_dec = int(sub["outcome_gross"].isin(["WIN", "LOSS"]).sum())
        s_dec = int(sub["outcome_slipped"].isin(["WIN", "LOSS"]).sum())
        g_wins = int((sub["outcome_gross"] == "WIN").sum())
        s_wins = int((sub["outcome_slipped"] == "WIN").sum())

        g_wr = round(g_wins / g_dec, 4) if g_dec > 0 else None
        s_wr = round(s_wins / s_dec, 4) if s_dec > 0 else None

        g_exp_r = (
            round(float(sub.loc[sub["outcome_gross"].isin(["WIN", "LOSS"]), "gross_r"].sum() / g_dec), 4)
            if g_dec > 0
            else None
        )
        s_net_exp_r = (
            round(float(sub.loc[sub["outcome_slipped"].isin(["WIN", "LOSS"]), "net_r"].sum() / s_dec), 4)
            if s_dec > 0
            else None
        )

        changed = int((sub["outcome_gross"] != sub["outcome_slipped"]).sum())

        results.append(
            {
                "instrument": inst,
                "eligible_setups": eligible_n,
                "tradeable_setups": tradeable_n,
                "untradeable_setups": eligible_n - tradeable_n,
                "tradeability_rate": tradeability_rate,
                "avg_contracts": round(float(sub["contracts"].mean()), 2),
                "avg_planned_risk_usd": round(float(sub["planned_position_risk_usd"].mean()), 2),
                "gross_decided_trades": g_dec,
                "slipped_decided_trades": s_dec,
                "gross_wr": g_wr,
                "slipped_wr": s_wr,
                "gross_expectancy_r": g_exp_r,
                "net_expectancy_r": s_net_exp_r,
                "fee_drag_r_per_decided": (
                    round(float(sub["slipped_fee_r"].sum() / s_dec), 4) if s_dec > 0 else None
                ),
                "slippage_drag_r_per_decided": (
                    round(float(sub["slippage_drag_r"].sum() / s_dec), 4) if s_dec > 0 else None
                ),
                "gross_total_r": round(float(sub["gross_r"].sum()), 2),
                "fee_drag_r": round(float(sub["slipped_fee_r"].sum()), 2),
                "slippage_drag_r": round(float(sub["slippage_drag_r"].sum()), 2),
                "net_total_r": round(float(sub["net_r"].sum()), 2),
                "gross_pnl_usd": round(float(sub["gross_pnl_usd"].sum()), 2),
                "fees_usd": round(float(sub["slipped_fee_usd"].sum()), 2),
                "slippage_drag_usd": round(float(sub["slippage_drag_usd"].sum()), 2),
                "net_pnl_usd": round(float(sub["net_pnl_usd"].sum()), 2),
                "outcome_changed_count": changed,
                "outcome_changed_pct": round(changed / tradeable_n * 100.0, 2),
            }
        )

    return results


def compare_risk_budgets(
    con: duckdb.DuckDBPyConnection,
    target_r: float = 2.0,
    fee_profile: str | FeeProfile = "prop_firm_standard",
    slippage_profile: str | SlippageProfile = "moderate",
    budgets: Sequence[float] = (100.0, 200.0, 300.0, 500.0),
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> list[dict[str, Any]]:
    """Compare population execution sensitivity across varying risk budgets."""
    results = []
    for b in budgets:
        an = analyze_population_execution_costs(
            con,
            target_r=target_r,
            risk_budget_usd=b,
            fee_profile=fee_profile,
            slippage_profile=slippage_profile,
            execution_model_version=execution_model_version,
            resolution=resolution,
        )
        results.append(
            {
                "risk_budget_usd": b,
                "eligible_setups": an.eligible_setups,
                "tradeable_setups": an.tradeable_setups,
                "tradeability_rate": an.tradeability_rate,
                "avg_contracts": an.avg_contracts,
                "avg_planned_risk_usd": an.avg_planned_risk_usd,
                "gross_wr": an.gross_wr,
                "slipped_wr": an.slipped_wr,
                "gross_expectancy_r": an.gross_expectancy_r,
                "fee_adjusted_expectancy_r": an.fee_adjusted_expectancy_r,
                "slippage_adjusted_expectancy_r": an.slippage_adjusted_expectancy_r,
                "all_in_net_expectancy_r": an.all_in_net_expectancy_r,
                "gross_total_r": an.gross_total_r,
                "fee_drag_r": an.fee_drag_r,
                "slippage_drag_r": an.slippage_drag_r,
                "net_total_r": an.net_total_r,
                "gross_pnl_usd": an.gross_pnl_usd,
                "fees_usd": an.fees_usd,
                "slippage_drag_usd": an.slippage_drag_usd,
                "net_pnl_usd": an.net_pnl_usd,
            }
        )
    return results


def compare_execution_scenarios(
    con: duckdb.DuckDBPyConnection,
    target_r: float = 2.0,
    risk_budget_usd: float = 300.0,
    fee_profile: str | FeeProfile = "prop_firm_standard",
    slippages: Sequence[str] = ("zero", "light", "moderate", "heavy", "stress"),
    execution_model_version: str = "v1",
    resolution: str = "1m",
) -> list[dict[str, Any]]:
    """Compare population metrics across slippage scenarios."""
    results = []
    # 1. Gross / ideal reference (0 fees, 0 execution penalty)
    an_gross = analyze_population_execution_costs(
        con,
        target_r=target_r,
        risk_budget_usd=risk_budget_usd,
        fee_profile="zero_fee",
        slippage_profile="zero",
        execution_model_version=execution_model_version,
        resolution=resolution,
    )
    results.append(
        {
            "scenario": "Ideal Reference (0 penalty, 0 fees)",
            "slippage_profile": "zero",
            "fee_profile": "zero_fee",
            "tradeable_setups": an_gross.tradeable_setups,
            "decided_trades": an_gross.slipped_decided_trades,
            "wr": an_gross.slipped_wr,
            "expectancy_r": an_gross.all_in_net_expectancy_r,
            "fee_drag_r": an_gross.fee_drag_r,
            "slippage_drag_r": an_gross.slippage_drag_r,
            "total_drag_r": an_gross.total_execution_drag_r,
            "total_r": an_gross.net_total_r,
            "net_pnl_usd": an_gross.net_pnl_usd,
            "outcome_changed_pct": 0.0,
        }
    )

    # 2. Fees baseline: Zero execution penalty + fees
    an_fees = analyze_population_execution_costs(
        con,
        target_r=target_r,
        risk_budget_usd=risk_budget_usd,
        fee_profile=fee_profile,
        slippage_profile="zero",
        execution_model_version=execution_model_version,
        resolution=resolution,
    )
    results.append(
        {
            "scenario": "Zero execution penalty + fees",
            "slippage_profile": "zero",
            "fee_profile": an_fees.fee_profile_name,
            "tradeable_setups": an_fees.tradeable_setups,
            "decided_trades": an_fees.slipped_decided_trades,
            "wr": an_fees.slipped_wr,
            "expectancy_r": an_fees.all_in_net_expectancy_r,
            "fee_drag_r": an_fees.fee_drag_r,
            "slippage_drag_r": an_fees.slippage_drag_r,
            "total_drag_r": an_fees.total_execution_drag_r,
            "total_r": an_fees.net_total_r,
            "net_pnl_usd": an_fees.net_pnl_usd,
            "outcome_changed_pct": 0.0,
        }
    )

    # Human-readable scenario labels for execution penalty research sensitivities
    scenario_display_names = {
        "light": "Light execution penalty (1 tick) + fees",
        "moderate": "Moderate execution penalty (2 ticks) + fees",
        "heavy": "Heavy execution penalty (4 ticks) + fees",
        "stress": "Stress sensitivity (8 ticks) + fees",
        "stress_4t": "Heavy execution penalty (4 ticks) + fees",
        "stress_8t": "Stress sensitivity (8 ticks) + fees",
    }

    # 3. Fees + execution penalty scenarios
    for slip in slippages:
        if slip in ("zero", "ideal"):
            continue
        an_slip = analyze_population_execution_costs(
            con,
            target_r=target_r,
            risk_budget_usd=risk_budget_usd,
            fee_profile=fee_profile,
            slippage_profile=slip,
            execution_model_version=execution_model_version,
            resolution=resolution,
        )
        display_label = scenario_display_names.get(
            slip.lower(), f"{slip.capitalize()} execution penalty + fees"
        )
        results.append(
            {
                "scenario": display_label,
                "slippage_profile": slip,
                "fee_profile": an_slip.fee_profile_name,
                "tradeable_setups": an_slip.tradeable_setups,
                "decided_trades": an_slip.slipped_decided_trades,
                "wr": an_slip.slipped_wr,
                "expectancy_r": an_slip.all_in_net_expectancy_r,
                "fee_drag_r": an_slip.fee_drag_r,
                "slippage_drag_r": an_slip.slippage_drag_r,
                "total_drag_r": an_slip.total_execution_drag_r,
                "total_r": an_slip.net_total_r,
                "net_pnl_usd": an_slip.net_pnl_usd,
                "outcome_changed_pct": an_slip.outcome_changed_pct,
            }
        )

    return results
