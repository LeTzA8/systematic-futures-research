"""Setup-driven simulation service: *for this setup, simulate it*.

::

    SetupDefinition --resolve_setup_matches--> ordered legacy opportunities
        --> replay coverage check (explicit; nothing is silently dropped)
        --> 30-day window universe (CME calendar ∩ period ∩ bar coverage; default ALL starts)
        --> the ONE shared core:  simulate_universe_start_paths  (Strategy)
                                  simulate_universe_prop_paths   (Prop Evaluation)
        --> result + reproducible provenance

There is no second simulator here.  The frozen-candidate pages reach the same two cores through
``simulate_candidate_start_paths`` / ``simulate_candidate_prop_paths``; this module only supplies
their inputs from a saved SetupDefinition.

Nothing is recomputed that already exists: no signal generation, no feature build, no Combination
Research and no replay.  Matches come from the stored opportunity rows and features; outcomes come from
the stored fixed-R / reverse / managed / slipped result tables; the account and execution maths are the
existing ``size_position`` / ``slipped_trade_dollars`` / ``PropAccountState``.

Universe limitation (V2): matching is bounded by ``canonical_setups_v1``.  A simulation can only trade
opportunities in the canonical setup table; it cannot simulate an event the table does not contain.
"""

from __future__ import annotations

from typing import Any, Sequence

import duckdb
import numpy as np

from src.replay.fees import get_fee_profile
from src.replay.managed_trades import ManagedReplaySource, ManagedReplayUnavailable
from src.replay.slippage import get_slippage_profile
from src.research.path_simulator import (
    EVALUATION_WINDOW_DAYS,
    WindowUniverse,
    build_window_universe,
    market_data_session_coverage,
    simulate_universe_start_paths,
)
from src.research.prop_simulator import PROP_RULEBOOK_PRESETS, simulate_universe_prop_paths
from src.research.risk_policies import RISK_POLICY_TYPES
from src.research.setup_definitions import (
    OPPORTUNITY_UNIVERSE_DISPLAY, OPPORTUNITY_UNIVERSE_ID, OPPORTUNITY_UNIVERSE_LABEL, SetupDefinition,
)
from src.research.setup_matches import (
    PeriodBounds,
    SetupMatchSet,
    SetupNotFoundError,
    load_definition_or_raise,
    resolve_setup_matches,
)
from src.replay.results import REVERSE_EXECUTION_REMEDY, ReplayCoverageMissingError
from src.research.simulation_request import (
    MODE_PROP,
    MODE_STRATEGY,
    NoEligibleStartsError,
    ReplayCoverageError,
    SIMULATION_ENGINE_VERSION,
    SimulationRequest,
    SimulationRequestError,
    simulation_identity,
)

__all__ = [
    "NoEligibleStartsError", "ReplayCoverageError", "SetupNotFoundError", "SimulationRequestError",
    "replay_coverage", "simulate_setup",
]

UNIVERSE_NOTICE = (
    "Simulated over the canonical setup universe (canonical_setups_v1) only: the setup can "
    "trade opportunities in the canonical setup table, and cannot simulate an event the table does not contain."
)
RULEBOOK_NOTICE = (
    "Local research rulebook preset, not an official provider rule set. Edit it to match the account you want to study."
)
_SAMPLE = 10


# ---------------------------------------------------------------------------
# Replay coverage
# ---------------------------------------------------------------------------


def _table_exists(con: duckdb.DuckDBPyConnection, table: str) -> bool:
    return bool(con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]).fetchone()[0])


def _covered_ids(
    con: duckdb.DuckDBPyConnection, ids: Sequence[str], table: str, conditions: Sequence[str], params: Sequence[Any],
) -> set[str]:
    # A result table that was never created holds no results: that is missing coverage, not a fault.
    if not ids or not _table_exists(con, table):
        return set()
    where = " AND ".join(["setup_id IN (SELECT unnest(?))", *conditions])
    rows = con.execute(f"SELECT DISTINCT setup_id FROM {table} WHERE {where}", [list(ids), *params]).fetchall()
    return {str(row[0]) for row in rows}


def _layer(
    key: str, label: str, table: str, ids: Sequence[str], covered: set[str], *, blocking: bool, consequence: str,
    remedy: str | None = None,
) -> dict[str, Any]:
    missing = [sid for sid in ids if sid not in covered]
    return {
        "key": key, "label": label, "table": table, "matched": len(ids), "covered": len(ids) - len(missing),
        "missing": len(missing), "missing_sample": missing[:_SAMPLE], "blocking": blocking, "consequence": consequence,
        "status": "complete" if not missing else ("missing" if len(missing) == len(ids) else "partial"),
        "remedy": remedy,
    }


def _lens_label(direction: str, break_even: float | None, exit_label: str | None = None) -> str:
    base = "Reverse" if direction == "reverse" else "Original"
    if exit_label:
        return f"{base} · {exit_label}"
    return f"{base} · BE @ +{break_even:g}R" if break_even else f"{base} · unmanaged"


def _managed_coverage(
    ids: Sequence[str], request: SimulationRequest, source: ManagedReplaySource | None,
) -> dict[str, Any]:
    """Coverage of a managed exit: its trades are generated from the canonical one-minute bars, so the layer is the bars."""
    execution = request.execution_policy
    managed = execution.managed_exit
    lens = _lens_label(execution.direction, None, managed.label())
    if source is None:
        message = "Canonical one-minute bars are not available, so this managed exit cannot be replayed."
        covered: set[str] = set()
    else:
        without = set(source.without_bars)
        covered = {sid for sid in source.setup_ids if sid not in without}
        message = None
    layer = _layer(
        "managed_bars", f"One-minute bars · generated {lens} replay", "bars_1m", ids, covered, blocking=True,
        consequence=(
            "Opportunities without any bar after their order time replay as NO_DATA and are not traded, exactly as in "
            "the stored replay; nothing is substituted."
        ),
    )
    status = "missing" if layer["status"] == "missing" and ids else "partial" if layer["status"] != "complete" else "complete"
    if message is None and layer["missing"]:
        message = (
            f"{layer['label']}: {layer['covered']} of {layer['matched']} matched opportunities have bars "
            f"({layer['missing']} without). {layer['consequence']}"
        )
    return {"matched": len(ids), "layers": [layer], "status": status, "missing_total": layer["missing"], "message": message}


def replay_coverage(
    con: duckdb.DuckDBPyConnection, ids: Sequence[str], request: SimulationRequest,
    *, managed_source: ManagedReplaySource | None = None,
) -> dict[str, Any]:
    """Which matched opportunities have stored replay results for the requested configuration.

    Read-only.  Each layer is ``complete``, ``partial`` or ``missing``; opportunities that cannot be
    simulated are reported with counts, a sample and the consequence, never excluded without trace.
    ``status`` is ``missing`` when a layer the requested mode cannot run without has no results at all
    (the simulation is then refused), otherwise ``partial`` if any layer is incomplete, else ``complete``.
    A managed exit has no stored results: its layer is the canonical one-minute bars it is generated from.
    """

    replay, execution = request.replay_policy, request.execution_policy
    if execution.managed_exit is not None:
        return _managed_coverage(ids, request, managed_source)
    target, version, resolution = replay.target_r, replay.execution_model_version, replay.resolution
    base_conditions = ["abs(target_r - ?) < 0.0001", "execution_model_version = ?", "resolution = ?"]
    base_params: list[Any] = [target, version, resolution]
    direction, be = execution.direction, execution.break_even_trigger_r
    prop = request.mode == MODE_PROP

    # Prop Evaluation simulates Original and Reverse, unmanaged only: break-even has no stored fee- and
    # penalty-adjusted dollar outcomes (the core reports the unsupported lens itself).
    unmanaged = be is None
    if prop and not unmanaged:
        return {"matched": len(ids), "layers": [], "status": "not_applicable", "missing_total": 0, "message": None}

    if be is not None:
        table = "managed_fixed_r_results"
        conditions = [*base_conditions, "direction_mode = ?", "abs(break_even_trigger_r - ?) < 0.0001"]
        params = [*base_params, direction, be]
    elif direction == "reverse":
        table, conditions, params = "reverse_fixed_r_results", base_conditions, base_params
    else:
        table, conditions, params = "fixed_r_results", base_conditions, base_params
    layers: list[dict[str, Any]] = [_layer(
        "outcomes", f"Stored +{target:g}R outcomes · {_lens_label(direction, be)}", table, ids,
        _covered_ids(con, ids, table, conditions, params), blocking=True,
        consequence="Opportunities without a stored outcome are not simulated.",
    )]

    # Net execution (Strategy) and the account's dollar outcomes (Prop) read the stored execution-penalty
    # results of the SAME direction.  Strategy models net R for Original only; Prop needs them for both.
    penalty = get_slippage_profile(execution.penalty_profile).name
    if unmanaged and penalty != "zero" and (direction == "original" or prop):
        penalty_table = "reverse_slipped_fixed_r_results" if direction == "reverse" else "slipped_fixed_r_results"
        layers.append(_layer(
            "execution_penalty", f"Stored {'Reverse ' if direction == 'reverse' else ''}execution-penalty outcomes · {penalty}",
            penalty_table, ids,
            _covered_ids(con, ids, penalty_table, [*base_conditions, "slippage_profile = ?"], [*base_params, penalty]),
            blocking=prop,
            consequence=(
                "Opportunities without a stored penalty outcome are not simulated." if prop
                else "Net R is unavailable for opportunities without a stored penalty outcome; gross R is unaffected."
            ),
            remedy=(REVERSE_EXECUTION_REMEDY.format(target=f"{target:g}") if direction == "reverse" else None),
        ))

    blocked = [layer for layer in layers if layer["blocking"] and layer["status"] == "missing"]
    incomplete = [layer for layer in layers if layer["status"] != "complete"]
    status = "missing" if blocked and ids else "partial" if incomplete else "complete"
    message = None
    if incomplete:
        worst = (blocked or incomplete)[0]
        message = (
            f"{worst['label']}: {worst['covered']} of {worst['matched']} matched opportunities have stored results "
            f"({worst['missing']} missing). {worst['consequence']} Replay is not re-run by a simulation."
        )
        if worst.get("remedy"):
            message += f" {worst['remedy']}"
    return {
        "matched": len(ids), "layers": layers, "status": status,
        "missing_total": sum(layer["missing"] for layer in layers), "message": message,
    }


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def _setup_summary(definition: SetupDefinition) -> dict[str, Any]:
    return {
        "id": definition.id,
        "name": definition.name,
        "description": definition.description,
        "deployability": definition.deployability.value,
        "condition_count": len(definition.predicates),
        "opportunity_universe": {
            "id": definition.opportunity_universe, "label": OPPORTUNITY_UNIVERSE_LABEL,
            "display_name": OPPORTUNITY_UNIVERSE_DISPLAY,
        },
        "provenance": definition.provenance,
    }


def _condition_text(definition: SetupDefinition) -> str:
    return " AND ".join(f"{p.feature.label} {p.operator} {p.value!r}" for p in definition.predicates)


def _provenance(
    request: SimulationRequest, definition: SetupDefinition, identity: str, period: PeriodBounds,
    coverage_span: tuple[Any, Any], eligible: int, selected: int,
) -> dict[str, Any]:
    execution = request.execution_policy
    rulebook = None
    if request.rulebook is not None:
        rulebook = {**request.rulebook.to_dict(), "is_official": False, "notice": RULEBOOK_NOTICE}
    return {
        "simulation_id": identity,
        "engine_version": SIMULATION_ENGINE_VERSION,
        "mode": request.mode,
        "mode_label": request.mode_label,
        "setup": _setup_summary(definition),
        "trading_policy": {**request.trading_policy.canonical(), "label": request.trading_policy.describe()},
        "execution_policy": {
            **execution.canonical(),
            "fee_profile_label": get_fee_profile(execution.fee_profile).name.replace("_", " "),
            "lens_label": _lens_label(
                execution.direction, execution.break_even_trigger_r,
                None if execution.managed_exit is None else execution.managed_exit.label(),
            ),
        },
        "risk_policy": request.risk_policy.to_dict(),
        "rulebook": rulebook,
        "replay_policy": request.replay_policy.canonical(),
        "period": {
            "mode": request.period.mode,
            "requested": {"start": None if request.period.start is None else request.period.start.isoformat(),
                          "end": None if request.period.end is None else request.period.end.isoformat()},
            "resolved": period.to_dict(),
            "available_coverage": {"start": str(coverage_span[0]), "end": str(coverage_span[1])},
        },
        "starts": {
            "mode": request.starts.mode, "requested_count": request.starts.requested,
            "eligible_start_count": eligible, "selected_start_count": selected,
            "window": f"{EVALUATION_WINDOW_DAYS} calendar days, [D, D+{EVALUATION_WINDOW_DAYS})",
        },
        "config": request.canonical(),
        "notes": [UNIVERSE_NOTICE],
    }


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


def simulate_setup(
    con: duckdb.DuckDBPyConnection, request: SimulationRequest, *, definition: SetupDefinition | None = None,
) -> dict[str, Any]:
    """Run one simulation of one saved SetupDefinition under one manually chosen configuration.

    ``definition`` lets a caller that already holds the definition (for example an unsaved candidate
    expansion in a read-only audit) skip the lookup; its ID must equal ``request.setup_definition_id``.

    Raises :class:`SetupNotFoundError` (unknown ID), :class:`SimulationRequestError` (unsupported universe,
    inapplicable configuration, too many requested starts), :class:`ReplayCoverageError` (no stored replay results
    for the configuration) and :class:`NoEligibleStartsError` (no 30-day window fits the period).
    """

    if definition is None:
        definition = load_definition_or_raise(con, request.setup_definition_id)
    elif definition.id != request.setup_definition_id:
        raise SimulationRequestError(
            f"Definition '{definition.id}' does not match request setup_definition_id '{request.setup_definition_id}'"
        )
    if definition.opportunity_universe != OPPORTUNITY_UNIVERSE_ID:
        raise SimulationRequestError(
            f"Setup '{definition.name}' belongs to opportunity universe '{definition.opportunity_universe}', which is "
            f"unavailable. Simulation supports only '{OPPORTUNITY_UNIVERSE_ID}'."
        )

    replay = request.replay_policy
    try:
        coverage_span = market_data_session_coverage(con, resolution=replay.resolution)
    except ValueError as exc:
        raise SimulationRequestError(str(exc)) from exc
    try:
        period = PeriodBounds(request.period.start or coverage_span[0], request.period.end or coverage_span[1])
    except ValueError as exc:
        raise SimulationRequestError(f"{exc}. Available market data: {coverage_span[0]} → {coverage_span[1]}.") from exc

    matches: SetupMatchSet = resolve_setup_matches(con, definition, period=period)
    ids = matches.opportunity_ids
    execution = request.execution_policy
    managed_source: ManagedReplaySource | None = None
    if execution.managed_exit is not None:
        # One load of the matched setups' bars serves both the coverage report and the simulation.
        try:
            managed_source = ManagedReplaySource(con, ids, resolution=replay.resolution)
        except ManagedReplayUnavailable as exc:
            coverage = _managed_coverage(ids, request, None)
            coverage["message"] = str(exc)
            raise ReplayCoverageError(str(exc), coverage) from exc
    coverage = replay_coverage(con, ids, request, managed_source=managed_source)
    if coverage["status"] == "missing" and ids:
        raise ReplayCoverageError(coverage["message"], coverage)

    try:
        universe = _build_universe(con, request, definition, ids, period)
    except ValueError as exc:
        raise SimulationRequestError(str(exc)) from exc
    if not universe.eligible_starts:
        raise NoEligibleStartsError(
            f"No {EVALUATION_WINDOW_DAYS}-day evaluation window fits {period.start} → {period.end} within available "
            f"market data ({coverage_span[0]} → {coverage_span[1]}). Widen the period."
        )

    identity = simulation_identity(request, (universe.period_start, universe.period_end))
    one_per_session = request.trading_policy.one_trade_per_session

    layers: dict[str, Any] = {
        "setup_matches": len(ids),
        # None when nothing was checked (Prop with an unsupported lens never reads replay results).
        "replay_covered": coverage["layers"][0]["covered"] if coverage["layers"] else None,
    }
    if request.mode == MODE_STRATEGY:
        outcome = simulate_universe_start_paths(
            con, universe,
            risk_budget_usd=float(request.risk_policy.parameters["risk_usd"]),
            fee_profile=execution.fee_profile, penalty_profile=execution.penalty_profile,
            include_all_paths=request.include_paths, one_trade_per_session=one_per_session,
        )
        result = outcome.to_dict()
        layers["tradeable"] = outcome.decided_trade_count
        layers["after_trading_policy"] = outcome.decided_trade_count - outcome.trading_policy_skipped_count
        layers["trading_policy_skipped"] = outcome.trading_policy_skipped_count
    else:
        try:
            result = simulate_universe_prop_paths(
                con, universe,
                direction_mode=execution.direction, break_even_trigger_r=execution.break_even_trigger_r,
                rulebook=request.rulebook, risk_policy=request.risk_policy.runtime(),
                fee_profile=execution.fee_profile, penalty_profile=execution.penalty_profile,
                compare_rulebooks=(
                    [PROP_RULEBOOK_PRESETS[key].to_dict() for key in ("custom_50k", "custom_100k", "custom_150k")]
                    if request.compare_accounts else None
                ),
                detail_start_date=request.detail_start_date, include_paths=request.include_paths,
                one_trade_per_session=one_per_session,
                exit_management=execution.managed_exit, managed_source=managed_source,
            )
        except ManagedReplayUnavailable as exc:
            raise ReplayCoverageError(str(exc), {**coverage, "status": "missing", "message": str(exc)}) from exc
        except ReplayCoverageMissingError as exc:
            # Never a fallback to the other direction and never synthesised: the same explicit 409 the
            # coverage check raises, with the remedy.
            message = f"{exc} {exc.remedy}" if exc.remedy else str(exc)
            raise ReplayCoverageError(message, {**coverage, "status": "missing", "message": message}) from exc
        layers["tradeable"] = result.get("trade_count")
        summary = result.get("summary")
        if summary:
            layers["per_evaluation_totals"] = summary.get("trade_layers")

    result.update({
        "mode": request.mode,
        "setup_definition_id": definition.id,
        "simulation": _provenance(
            request, definition, identity, PeriodBounds(universe.period_start, universe.period_end), coverage_span,
            len(universe.eligible_starts), len(universe.selected_starts),
        ),
        "layers": layers,
        "replay_coverage": coverage,
        "risk_policy_type_label": RISK_POLICY_TYPES[request.risk_policy.type]["label"],
    })
    return result


def _build_universe(
    con: duckdb.DuckDBPyConnection, request: SimulationRequest, definition: SetupDefinition,
    ids: Sequence[str], period: PeriodBounds,
) -> WindowUniverse:
    replay, execution = request.replay_policy, request.execution_policy
    prop = request.mode == MODE_PROP
    return build_window_universe(
        con,
        matching_setup_ids=np.array(ids, dtype=object),
        target_r=replay.target_r,
        period_start=period.start,
        period_end=period.end,
        period_scope=request.period.mode,
        # The window universe is lens-independent; Prop never reads managed/reverse results.
        direction_mode="original" if prop else execution.direction,
        break_even_trigger_r=None if prop else execution.break_even_trigger_r,
        requested_paths=request.starts.requested,
        execution_model_version=replay.execution_model_version,
        resolution=replay.resolution,
        rule_description=_condition_text(definition),
        predicate_labels=[p.feature.label for p in definition.predicates],
    )
