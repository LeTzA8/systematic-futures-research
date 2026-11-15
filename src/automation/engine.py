"""Automation execution engine.

Coordinates, for every fixed Research candidate of a run:

* setup matching resolution (once per SetupDefinition);
* exact coverage preflight (stored fixed-target replay, or the canonical bars managed exits are generated from);
* ONE immutable trade book per (setup, direction, exit configuration), shared by every candidate of that group (they differ
  only in risk policy) and by every account configuration -- account state is simulated independently for each;
* the shared Prop account simulator over ALL eligible Discovery starts, then ALL eligible Confirmation starts, under the same
  frozen configuration (Confirmation never tunes anything);
* summary aggregation only: account paths are never persisted, one result's paths are rebuilt on demand.

This module contains NO trade-management or fee / slippage maths.  Trades come from the shared replay layer
(``load_prop_trades`` for stored fixed-target replay, ``load_managed_prop_trades`` for managed exits) and accounts from the
shared Prop simulator, so Research, Simulate and Automation cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import itertools
import logging
import time
from typing import Any, Callable, Mapping, Optional

import duckdb
import numpy as np
import pandas as pd

from src.automation.candidates import ResearchCandidate
from src.automation.config import (
    AUTOMATION_ENGINE_VERSION,
    AUTOMATION_SCHEMA_VERSION,
    NOT_PROOF_NOTICE,
    RUN_TYPE,
    RUN_TYPE_LABEL,
    AutomationConfig,
)
from src.automation.coverage import check_replay_coverage, raise_if_uncovered
from src.automation.grid import candidate_groups, expand_account_configs, expand_exit_configs, iter_deployments
from src.perf.accounts import PATH_ID_INDEX, AccountEvaluator
from src.replay.exit_management import ExitManagement, ExitManagementError
from src.replay.fees import get_fee_profile
from src.replay.managed_trades import ManagedReplaySource
from src.research.path_simulator import (
    EVALUATION_WINDOW_DAYS,
    build_window_universe,
    get_eligible_start_dates,
    market_data_session_coverage,
)
from src.research.prop_simulator import (
    PROP_SIMULATOR_VERSION,
    PropRuleBook,
    aggregate_prop_results,
    load_managed_prop_trades,
    load_prop_trades,
    simulate_prop_start_paths,
    simulate_universe_prop_paths,
    trade_book_mix,
)
from src.research.risk_policies import RiskPolicyDefinition
from src.research.setup_definitions import SetupDefinition
from src.research.setup_matches import (
    PeriodBounds,
    SetupNotFoundError,
    load_definition_or_raise,
    resolve_setup_matches,
)

logger = logging.getLogger("automation.engine")

ProgressCallback = Callable[[str, str, float, int, int], None]
RowSink = Callable[[list], None]


class AutomationCancelled(RuntimeError):
    """Raised when an active Automation run is cancelled."""


@dataclass
class AutomationRunResult:
    run_id: str
    config: AutomationConfig
    rows: list[dict[str, Any]]
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Resolution helpers
# ---------------------------------------------------------------------------


def resolve_definition(
    con: duckdb.DuckDBPyConnection, setup_definition_id: str, predicate_ids: tuple[str, ...] = (),
) -> SetupDefinition:
    """The SetupDefinition a candidate froze: the saved one, else rebuilt EXACTLY from its Research predicates.

    A Research result carries its predicates, so a candidate does not need its setup saved to the library to be matched.  The
    rebuilt definition must have the very same id; a mismatch means the predicate registry changed since the Research run, and
    the candidate is refused rather than matched against a different setup.
    """
    try:
        return load_definition_or_raise(con, setup_definition_id)
    except SetupNotFoundError:
        if not predicate_ids:
            raise
    from src.research import research_v2_predicates as registry

    definition = registry.build_setup_definition(predicate_ids)
    if definition.id != setup_definition_id:
        raise SetupNotFoundError(
            f"SetupDefinition '{setup_definition_id}' not found, and its Research conditions no longer rebuild to the same "
            f"setup (the registry produced '{definition.id}')"
        )
    return definition


def resolve_candidate_definition(con: duckdb.DuckDBPyConnection, candidate: ResearchCandidate) -> SetupDefinition:
    return resolve_definition(con, candidate.setup_definition_id, candidate.predicate_ids)


def _resolve_setups(
    con: duckdb.DuckDBPyConnection, config: AutomationConfig,
) -> tuple[dict[str, SetupDefinition], dict[str, list[str]]]:
    """SetupDefinition and matched opportunity ids per distinct setup of the run (each resolved once)."""
    definitions: dict[str, SetupDefinition] = {}
    matches: dict[str, list[str]] = {}
    for candidate in config.candidates:
        sid = candidate.setup_definition_id
        if sid in definitions:
            continue
        definition = resolve_candidate_definition(con, candidate)
        definitions[sid] = definition
        matches[sid] = list(resolve_setup_matches(con, definition).opportunity_ids)
    return definitions, matches


def resolve_run_setups(
    con: duckdb.DuckDBPyConnection, config: AutomationConfig,
) -> tuple[dict[str, SetupDefinition], dict[str, list[str]]]:
    """Public name of :func:`_resolve_setups` for the coverage planner: the SAME matched opportunity ids the run itself uses."""
    return _resolve_setups(con, config)


def _period_starts(con: duckdb.DuckDBPyConnection, config: AutomationConfig) -> tuple[date, date, list[date], list[date]]:
    cov_start, cov_end = market_data_session_coverage(con, resolution=config.execution.resolution)
    d_start = config.periods.discovery_start or cov_start
    d_end = config.periods.discovery_end
    disc_starts = get_eligible_start_dates(
        d_start, d_end, window_days=EVALUATION_WINDOW_DAYS, coverage_start=cov_start, coverage_end=cov_end,
    )
    c_start = config.periods.confirmation_start or (d_end + pd.Timedelta(days=1)).date()
    c_end = config.periods.confirmation_end or cov_end
    conf_starts = get_eligible_start_dates(
        c_start, c_end, window_days=EVALUATION_WINDOW_DAYS, coverage_start=cov_start, coverage_end=cov_end,
    )
    return cov_start, cov_end, disc_starts, conf_starts


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------


def plan_automation(
    con: duckdb.DuckDBPyConnection,
    config: AutomationConfig,
    *,
    check_coverage: bool = True,
) -> dict[str, Any]:
    """Preflight planning: the exact experiment size, per-candidate matches, starts and (optionally) replay coverage."""
    definitions, matches = _resolve_setups(con, config)
    cov_start, cov_end, disc_starts, conf_starts = _period_starts(con, config)
    size = config.size()
    total = size["total_configurations"]
    coverage = (
        check_replay_coverage(con, config, matches_by_setup=matches) if check_coverage else None
    )
    candidates = []
    for candidate in config.candidates:
        item = candidate.to_dict()
        item["matching_count"] = len(matches[candidate.setup_definition_id])
        item["setup_name"] = definitions[candidate.setup_definition_id].name
        candidates.append(item)
    return {
        "run_id": config.run_id(),
        "automation_version": AUTOMATION_SCHEMA_VERSION,
        "run_type": RUN_TYPE,
        "run_type_label": RUN_TYPE_LABEL,
        "source": config.source.canonical(),
        "candidates": candidates,
        "size": size,
        "total_configurations": total,
        "search_space": {
            "exit_space": config.exit_space.to_dict(),
            "account_space": {**config.account_space.to_dict(), "dlls_resolved_usd": list(config.dll_values),
                              "dll_resolution": [dict(r) for r in config.dll_resolution]},
        },
        "execution": config.execution.to_dict(),
        "discovery": {
            "start": str(config.periods.discovery_start or cov_start), "end": str(config.periods.discovery_end),
            "eligible_starts": len(disc_starts), "evaluations": total * len(disc_starts),
        },
        "confirmation": {
            "start": str(config.periods.confirmation_start), "end": str(config.periods.confirmation_end or cov_end),
            "eligible_starts": len(conf_starts), "evaluations": total * len(conf_starts),
        },
        "coverage": coverage,
    }


# ---------------------------------------------------------------------------
# Trade books (stored fixed target, or managed replay generated from the bars)
# ---------------------------------------------------------------------------


@dataclass
class _GroupState:
    """What one (setup, direction) group keeps while its exit configurations are evaluated."""

    source: Optional[ManagedReplaySource] = None
    sizing_cache: dict = field(default_factory=dict)
    runtime_policies: dict = field(default_factory=dict)


def _build_book(
    con: duckdb.DuckDBPyConnection,
    config: AutomationConfig,
    *,
    ids: list[str],
    direction: str,
    target_r: float,
    exit_management: ExitManagement,
    state: _GroupState,
):
    execution = config.execution
    if not exit_management.is_managed:
        return load_prop_trades(
            con, setup_ids=ids, target_r=target_r, penalty_profile=execution.penalty_profile,
            execution_model_version=execution.execution_model_version, resolution=execution.resolution,
            direction_mode=direction,
        )
    if state.source is None:
        state.source = ManagedReplaySource(con, ids, resolution=execution.resolution)
    return load_managed_prop_trades(
        con, setup_ids=ids, target_r=target_r, exit_management=exit_management,
        penalty_profile=execution.penalty_profile, direction_mode=direction,
        execution_model_version=execution.execution_model_version, resolution=execution.resolution,
        source=state.source,
    )


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


def run_automation(
    con: duckdb.DuckDBPyConnection,
    config: AutomationConfig,
    *,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    row_sink: Optional[RowSink] = None,
) -> AutomationRunResult:
    """Execute the full deployment search.

    With ``row_sink`` the result rows are handed over in batches (one per replayed exit configuration) and not retained, so an
    overnight run's memory stays bounded; without it they accumulate in ``AutomationRunResult.rows``.
    """
    def check_cancel() -> None:
        if cancel_check and cancel_check():
            raise AutomationCancelled("Automation run cancelled by user")

    def report(stage: str, message: str, fraction: float, done: int, total: int) -> None:
        if progress_callback:
            progress_callback(stage, message, fraction, done, total)

    started = time.perf_counter()
    check_cancel()

    # Stage 1: planning
    report("planning", "Resolving the fixed Research candidates and their matched opportunities…", 0.03, 0, 0)
    definitions, matches = _resolve_setups(con, config)

    # Stage 2: exact coverage (no fallback of any kind)
    report("coverage", "Validating replay coverage for every candidate and configuration…", 0.08, 0, 0)
    coverage = check_replay_coverage(con, config, matches_by_setup=matches)
    raise_if_uncovered(coverage)
    check_cancel()

    cov_start, cov_end, disc_starts, conf_starts = _period_starts(con, config)
    fee_profile = get_fee_profile(config.execution.fee_profile)
    evaluator = AccountEvaluator(fee_profile)  # fast only when BACKTEST_PERF_MODE says so; the default keeps the reference call
    size = config.size()
    total = size["total_configurations"]
    groups = candidate_groups(config)
    exits = expand_exit_configs(config)
    accounts = expand_account_configs(config)

    rows: list[dict[str, Any]] = []
    done = 0
    streamed = 0
    state: Optional[_GroupState] = None
    current_group = -1
    book = None

    report("loading", "Preparing trade books…", 0.10, 0, total)
    for (group_index, exit_index), chunk in itertools.groupby(iter_deployments(config), key=lambda item: (item[0], item[1])):
        check_cancel()
        deployments = [item[2] for item in chunk]
        group = groups[group_index]
        exit_config = exits[exit_index]
        if group_index != current_group:
            previous = state
            current_group, state, book = group_index, _GroupState(), None
            if (previous is not None and previous.source is not None
                    and groups[group_index - 1].setup_definition_id == group.setup_definition_id):
                # Original and Reverse of one setup replay the very same bars (direction only changes the geometry), and
                # groups are ordered so they are adjacent: load them once.
                state.source = previous.source
        ids = matches[group.setup_definition_id]

        first = group.candidates[0][1]
        report(
            "loading",
            f"{first.setup_label or first.setup_definition_id} · {first.direction_label}: replaying {exit_config.label()}…",
            0.10 + 0.88 * (done / total if total else 0.0), done, total,
        )
        book = _build_book(
            con, config, ids=ids, direction=group.direction, target_r=exit_config.target_r,
            exit_management=exit_config.exit_management, state=state,
        )

        mix = trade_book_mix(book)
        batch: list[dict[str, Any]] = []
        for number, deployment in enumerate(deployments):
            if number % 10 == 0:
                check_cancel()
            candidate = deployment.candidate
            runtime_policy = state.runtime_policies.get(candidate.candidate_key())
            if runtime_policy is None:
                runtime_policy = state.runtime_policies[candidate.candidate_key()] = candidate.risk_policy.runtime()

            def evaluate(starts):
                if evaluator.fast:
                    results = evaluator.simulate_starts(
                        book, starts, deployment.rulebook, runtime_policy, window_days=EVALUATION_WINDOW_DAYS,
                        one_trade_per_session=deployment.account.one_trade_per_session,
                        sizing_cache=state.sizing_cache, path_ids=PATH_ID_INDEX,
                    )
                    return aggregate_prop_results(results, deployment.rulebook, runtime_policy)
                results = simulate_prop_start_paths(
                    book, starts, deployment.rulebook, runtime_policy, fee_profile, window_days=EVALUATION_WINDOW_DAYS,
                    one_trade_per_session=deployment.account.one_trade_per_session, record_curves=False,
                    sizing_cache=state.sizing_cache,
                )
                return aggregate_prop_results(results, deployment.rulebook, runtime_policy)

            discovery = evaluate(disc_starts)
            confirmation = evaluate(conf_starts)
            batch.append(_row(config, deployment, discovery, confirmation, mix))
            done += 1
            if done % 10 == 0 or done == total:
                report("discovery", f"Evaluating configuration {done:,} of {total:,}…",
                       0.10 + 0.88 * (done / total), done, total)
        if row_sink is not None:
            row_sink(batch)
            streamed += len(batch)
        else:
            rows.extend(batch)

    report("finalize", "Finalizing results…", 0.99, total, total)
    elapsed = time.perf_counter() - started

    candidates_meta = []
    for candidate in config.candidates:
        item = candidate.to_dict()
        item["matching_count"] = len(matches[candidate.setup_definition_id])
        item["setup_name"] = definitions[candidate.setup_definition_id].name
        candidates_meta.append(item)

    metadata = {
        "run_id": config.run_id(),
        "automation_version": AUTOMATION_SCHEMA_VERSION,
        "run_type": RUN_TYPE,
        "run_type_label": RUN_TYPE_LABEL,
        "engine_version": AUTOMATION_ENGINE_VERSION,
        "simulator_version": PROP_SIMULATOR_VERSION,
        "replay_version": config.execution.execution_model_version,
        "managed_exit_version": config.execution.managed_exit_version,
        "source": config.source.canonical(),
        "candidate_count": len(config.candidates),
        "candidates": candidates_meta,
        "size": size,
        "total_configurations": total,
        "runtime_seconds": round(elapsed, 2),
        "discovery_starts_count": len(disc_starts),
        "confirmation_starts_count": len(conf_starts),
        "coverage_notices": [
            {k: n[k] for k in ("candidate_key", "label", "status", "matched", "covered", "reason")} for n in coverage["notices"]
        ],
        "notice": NOT_PROOF_NOTICE,
    }
    if row_sink is not None:
        metadata["rows_streamed"] = streamed
    return AutomationRunResult(run_id=config.run_id(), config=config, rows=rows, metadata=metadata)


def _row(config: AutomationConfig, deployment, discovery: dict, confirmation: dict, mix: dict) -> dict[str, Any]:
    """One result row: the fixed candidate, the deployment, the frozen rulebook and the two periods' summaries."""
    candidate = deployment.candidate
    return {
        "result_id": deployment.result_id(config),
        "config_index": deployment.config_index,
        "candidate_key": candidate.candidate_key(),
        "candidate_index": deployment.candidate_index,
        "setup_definition_id": candidate.setup_definition_id,
        "setup_label": candidate.setup_label,
        "source_research_run_id": candidate.source_research_run_id,
        "source_research_result_id": candidate.source_research_result_id,
        "direction": candidate.direction,
        "risk_policy": candidate.risk_policy.to_dict(),
        "target_r": deployment.exit.target_r,
        "exit": deployment.exit.exit_management.to_dict(),
        "dll_usd": deployment.account.dll_usd,
        "one_trade_per_session": deployment.account.one_trade_per_session,
        "minimum_trading_days": deployment.account.minimum_trading_days,
        "frozen_rulebook": deployment.rulebook.to_dict(),
        "discovery_metrics": discovery,
        "confirmation_metrics": confirmation,
        "replay_mix": mix,
    }


# ---------------------------------------------------------------------------
# On-demand reconstruction of ONE frozen deployment
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrozenDeployment:
    """The exact deployment a stored result froze, normalised for both automation versions."""

    setup_definition_id: str
    predicate_ids: tuple[str, ...]
    risk_policy: Mapping[str, Any]
    direction: str
    target_r: float
    exit_management: ExitManagement
    dll_usd: Optional[float]
    one_trade_per_session: bool
    minimum_trading_days: int
    frozen_rulebook: Mapping[str, Any]
    execution: Mapping[str, Any]
    periods: Mapping[str, Any]
    candidate: Mapping[str, Any]
    legacy: bool


def frozen_deployment(run_record: Mapping[str, Any], result_record: Mapping[str, Any]) -> FrozenDeployment:
    """The frozen deployment of one stored result.

    A version-2 result carries its fixed candidate and exit management.  A version-1 result (one setup, Direction and Risk
    Policy were swept) is read as the equivalent fixed candidate with the fixed-target exit, so old runs stay inspectable
    and loadable in Simulate without their stored rows being rewritten.
    """
    config = run_record.get("config") or {}
    execution = dict(config.get("execution") or {})
    execution.setdefault("managed_exit_version", None)
    exit_payload = result_record.get("exit")
    legacy = not exit_payload and int(config.get("automation_version") or 1) < 2
    if exit_payload:
        try:
            exit_management = ExitManagement.from_payload(exit_payload)
        except ExitManagementError as exc:
            raise ValueError(f"Stored exit management is invalid: {exc}") from exc
    else:
        exit_management = ExitManagement()
    candidate = {
        "candidate_key": result_record.get("candidate_key"),
        "setup_definition_id": result_record.get("setup_definition_id") or run_record.get("setup_definition_id"),
        "setup_label": result_record.get("setup_label"),
        "direction": result_record["direction"],
        "risk_policy": result_record["risk_policy"],
        "source_research_run_id": result_record.get("source_research_run_id"),
        "source_research_result_id": result_record.get("source_research_result_id"),
    }
    predicate_ids: tuple[str, ...] = ()
    for item in config.get("candidates") or []:
        if item.get("setup_definition_id") == candidate["setup_definition_id"] and item.get("predicate_ids"):
            predicate_ids = tuple(item["predicate_ids"])
            break
    return FrozenDeployment(
        setup_definition_id=str(candidate["setup_definition_id"]),
        predicate_ids=predicate_ids,
        risk_policy=result_record["risk_policy"],
        direction=str(result_record["direction"]),
        target_r=float(result_record["target_r"]),
        exit_management=exit_management,
        dll_usd=None if result_record.get("dll_usd") is None else float(result_record["dll_usd"]),
        one_trade_per_session=bool(result_record.get("one_trade_per_session")),
        minimum_trading_days=int(result_record.get("minimum_trading_days") or 0),
        frozen_rulebook=result_record["frozen_rulebook"],
        execution=execution,
        periods=dict(config.get("periods") or {}),
        candidate=candidate,
        legacy=legacy,
    )


def reconstruct_result_detail(
    con: duckdb.DuckDBPyConnection,
    run_record: Mapping[str, Any],
    result_record: Mapping[str, Any],
    *,
    period: str = "discovery",
    detail_start_date: str | date | None = None,
) -> dict[str, Any]:
    """On-demand reconstruction of ONE exact frozen deployment with full path curves and histogram.

    The simulation is the generic Prop simulation of the frozen candidate and deployment: ALL eligible account paths of the
    period, nothing sampled.
    """
    spec = frozen_deployment(run_record, result_record)
    definition = resolve_definition(con, spec.setup_definition_id, spec.predicate_ids)
    execution, periods = spec.execution, spec.periods

    cov_start, cov_end = market_data_session_coverage(con, resolution=execution["resolution"])
    if period == "discovery":
        p_start = date.fromisoformat(periods["discovery_start"]) if periods.get("discovery_start") else cov_start
        p_end = date.fromisoformat(periods["discovery_end"])
        period_label = "Discovery"
    elif period == "confirmation":
        p_start = date.fromisoformat(periods["confirmation_start"])
        p_end = date.fromisoformat(periods["confirmation_end"]) if periods.get("confirmation_end") else cov_end
        period_label = "Confirmation"
    else:
        raise ValueError(f"period must be 'discovery' or 'confirmation', got '{period}'")

    # Matches are resolved inside the period, exactly as the Simulate workflow does, so the reconstructed universe (and the
    # loaded trade book) is the one a manual run of this configuration and period would use.
    matches = resolve_setup_matches(con, definition, period=PeriodBounds(p_start, p_end))

    universe = build_window_universe(
        con,
        matching_setup_ids=np.array(matches.opportunity_ids, dtype=object),
        target_r=spec.target_r,
        period_start=p_start,
        period_end=p_end,
        period_scope=period_label.lower(),
        direction_mode="original",
        break_even_trigger_r=None,
        requested_paths=None,
        execution_model_version=execution["execution_model_version"],
        resolution=execution["resolution"],
        rule_description=definition.name,
    )

    frozen_rb = spec.frozen_rulebook
    rulebook = PropRuleBook(
        rulebook_id=f"auto_{result_record['result_id']}",
        display_name=f"Automation RB {spec.target_r}R",
        starting_balance_usd=float(frozen_rb["starting_balance_usd"]),
        profit_target_usd=float(frozen_rb["profit_target_usd"]),
        max_loss_usd=float(frozen_rb["max_loss_usd"]),
        trailing_mode=str(frozen_rb["trailing_mode"]),
        trailing_lock_threshold_usd=(
            float(frozen_rb["trailing_lock_threshold_usd"]) if frozen_rb.get("trailing_lock_threshold_usd") is not None else None
        ),
        daily_loss_limit_usd=spec.dll_usd,
        minimum_trading_days=spec.minimum_trading_days,
    )
    risk = spec.risk_policy
    runtime_risk_policy = RiskPolicyDefinition.build(
        name=risk.get("name") or risk.get("label") or "Risk Policy", type=risk["type"], parameters=risk["parameters"],
    ).runtime()

    managed = spec.exit_management if spec.exit_management.is_managed else None
    sim_result = simulate_universe_prop_paths(
        con,
        universe,
        direction_mode=spec.direction,
        break_even_trigger_r=None,
        rulebook=rulebook,
        risk_policy=runtime_risk_policy,
        fee_profile=execution["fee_profile"],
        penalty_profile=execution["penalty_profile"],
        detail_start_date=detail_start_date,
        include_paths=True,
        one_trade_per_session=spec.one_trade_per_session,
        exit_management=managed,
    )

    sim_result["period_label"] = period_label
    sim_result["period_name"] = period
    sim_result["result_id"] = result_record["result_id"]
    sim_result["run_id"] = run_record["run_id"]
    sim_result["candidate"] = dict(spec.candidate)
    sim_result["deployment"] = {
        "target_r": spec.target_r,
        "exit": spec.exit_management.to_dict(),
        "dll_usd": spec.dll_usd,
        "one_trade_per_session": spec.one_trade_per_session,
        "minimum_trading_days": spec.minimum_trading_days,
    }
    return sim_result
