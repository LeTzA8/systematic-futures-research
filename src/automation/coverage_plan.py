"""The exact stored replay a requested Automation configuration is missing, as a build plan.

    requested coverage  -  existing complete coverage  =  the build plan

Read-only: nothing here writes.  The plan is the answer to "what would Fill Missing Coverage build?", shown to the user before
anything is built, and the frozen description of the job that builds it.

Which strategies need stored replay
-----------------------------------
Only ``fixed_target``.  Managed strategies (break-even, trails, profit lock) are generated at run time from the canonical
one-minute bars and have no stored results, so they never enter a build plan; their one prerequisite is the bars themselves,
which are market data, not replay, and cannot be repaired from here (the preflight reports that, this module does not offer it).

What a plan item is
-------------------
Stored replay is keyed by opportunity (``setup_id``), not by SetupDefinition, so the unit is a replay LAYER
(:class:`src.replay.layer_builder.ReplayLayer`): ``(direction, target R, penalty, version, resolution)``.  Candidates that need
the same layer share one plan item, however many there are.  The requested layer is built whole (the shared builders replay every
canonical opportunity and every other reader treats a layer as all-or-nothing); a layer that is already complete for every
requested opportunity is not touched, and no other direction, target or penalty is.

A penalty layer needs its GROSS layer too (a Prop Evaluation trade is the gross outcome adjusted by the penalty outcome, and the
coverage check requires both), so a missing gross layer is planned as a PREREQUISITE and ordered first.  Nothing is ever
substituted: Reverse is never Original, Moderate is never zero, 1.25R is never 1.5R.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Mapping, Optional, Sequence

import duckdb

from src.automation.config import AutomationConfig
from src.automation.coverage import STATUS_COMPLETE, STATUS_MISSING, STATUS_PARTIAL, stored_fixed_target_layers
from src.replay.exit_management import STRATEGY_FIXED_TARGET
from src.replay.layer_builder import ReplayLayer
from src.replay.managed_trades import bars_available, managed_bars_coverage
from src.research.store_utils import table_exists

ROLE_REQUESTED = "requested"
ROLE_PREREQUISITE = "prerequisite"

_DIRECTION_ORDER = {"original": 0, "reverse": 1}

BARS_NOT_REPAIRABLE = "Missing source bars cannot be repaired by the replay coverage builder (replay generation is not market-data ingestion)."


@dataclass(frozen=True)
class RequirementState:
    """One requested stored layer and what is stored for it today (the pure planner's input)."""

    direction: str
    target_r: float
    penalty_profile: str
    matched: int                      # distinct opportunities the requesting candidates match (this direction)
    gross_covered: int                # of those, how many have the stored gross row
    penalty_covered: int              # ... the profile's penalty row (== gross_covered for the zero penalty)
    execution_model_version: str = "v1"
    resolution: str = "1m"
    candidates: tuple[str, ...] = ()
    source_problem: Optional[str] = None     # the source bars the replay reads are unavailable: not buildable
    source_notice: Optional[str] = None      # buildable, but something deserves saying (partial bars)

    def layer(self) -> ReplayLayer:
        return ReplayLayer(self.direction, self.target_r, self.penalty_profile, self.execution_model_version, self.resolution)


@dataclass(frozen=True)
class RequirementReport:
    layer: ReplayLayer
    status: str
    matched: int
    gross_covered: int
    penalty_covered: int
    candidates: tuple[str, ...]
    steps: tuple[str, ...]            # keys of the build steps that complete it
    problem: Optional[str] = None
    notice: Optional[str] = None

    @property
    def complete(self) -> bool:
        return self.status == STATUS_COMPLETE

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.layer.to_dict(), "status": self.status, "matched": self.matched, "gross_covered": self.gross_covered,
            "penalty_covered": self.penalty_covered, "candidates": list(self.candidates), "steps": list(self.steps),
            "buildable": self.problem is None and not self.complete, "problem": self.problem, "notice": self.notice,
        }


@dataclass(frozen=True)
class BuildStep:
    """One layer to build.  ``role`` says whether the user asked for it or it only completes a requested penalty layer."""

    layer: ReplayLayer
    role: str
    matched: int
    covered: int
    serves: tuple[str, ...]           # labels of the requested layers this step completes

    @property
    def key(self) -> str:
        return self.layer.key

    def to_dict(self) -> dict[str, Any]:
        return {**self.layer.to_dict(), "role": self.role, "matched": self.matched, "covered": self.covered,
                "missing": max(0, self.matched - self.covered), "serves": list(self.serves)}


@dataclass(frozen=True)
class CoveragePlan:
    requirements: tuple[RequirementReport, ...]
    steps: tuple[BuildStep, ...]
    setups_total: Optional[int] = None
    notices: tuple[str, ...] = ()

    @property
    def plan_id(self) -> str:
        """Identity of the work: the same layers in the same roles are the same plan, whoever asks."""
        raw = json.dumps(sorted((s.key, s.role) for s in self.steps), separators=(",", ":"))
        return f"RC-{hashlib.sha256(raw.encode()).hexdigest()[:12]}"

    @property
    def errors(self) -> tuple[dict[str, Any], ...]:
        return tuple({"label": r.layer.label, "reason": r.problem, "layer": r.layer.to_dict()}
                     for r in self.requirements if r.problem and not r.complete)

    @property
    def buildable(self) -> bool:
        return bool(self.steps)

    @property
    def nothing_to_build(self) -> bool:
        """Complete already: no step to run and nothing that blocks one (an unbuildable layer is NOT 'nothing to build')."""
        return not self.steps and not self.errors

    def step_keys(self) -> list[str]:
        return [s.key for s in self.steps]

    def message(self) -> str:
        if self.nothing_to_build:
            return "Nothing to build. Coverage is already complete."
        if not self.steps:
            return "Nothing can be built: " + "; ".join(f"{e['label']} — {e['reason']}" for e in self.errors)
        return (f"{len(self.steps)} replay layer{'s' if len(self.steps) != 1 else ''} will be built"
                + (f"; {len(self.errors)} requested layer{'s' if len(self.errors) != 1 else ''} cannot be built." if self.errors else "."))

    def to_dict(self) -> dict[str, Any]:
        requested = [r.to_dict() for r in self.requirements]
        steps = [s.to_dict() for s in self.steps]
        return {
            "plan_id": self.plan_id,
            "requested": requested,
            "covered": [r for r in requested if r["status"] == STATUS_COMPLETE],
            "missing": [r for r in requested if r["status"] != STATUS_COMPLETE],
            "steps": steps,
            "step_keys": self.step_keys(),
            "prerequisites": [s for s in steps if s["role"] == ROLE_PREREQUISITE],
            "builds": [s for s in steps if s["role"] == ROLE_REQUESTED],
            "buildable": self.buildable,
            "nothing_to_build": self.nothing_to_build,
            "errors": list(self.errors),
            "notices": list(self.notices),
            "message": self.message(),
            "summary": {
                "requested_combinations": len(requested),
                "missing_combinations": sum(1 for r in requested if r["status"] != STATUS_COMPLETE),
                "existing_combinations": sum(1 for r in requested if r["status"] == STATUS_COMPLETE),
                "layers_to_build": len(steps),
                "prerequisite_builds": sum(1 for s in steps if s["role"] == ROLE_PREREQUISITE),
                "unbuildable_combinations": len(self.errors),
                "setups_per_layer": self.setups_total,
            },
        }


def _sort_key(step: BuildStep) -> tuple:
    layer = step.layer
    return (0 if step.role == ROLE_PREREQUISITE else 1, _DIRECTION_ORDER.get(layer.direction, 9), layer.target_r,
            0 if layer.is_gross else 1, layer.penalty_profile)


def plan_from_states(states: Sequence[RequirementState], *, setups_total: Optional[int] = None) -> CoveragePlan:
    """The pure planner: requested layers and what is stored for them -> the exact, ordered, deduplicated build plan."""
    reports: dict[str, RequirementReport] = {}
    steps: dict[str, BuildStep] = {}
    notices: list[str] = []

    for state in states:
        layer = state.layer()
        if layer.key in reports:                      # the same layer requested twice is one requirement
            previous = reports[layer.key]
            merged = tuple(dict.fromkeys((*previous.candidates, *state.candidates)))
            reports[layer.key] = RequirementReport(**{**previous.__dict__, "candidates": merged})
            continue
        matched = int(state.matched)
        zero = layer.is_gross
        need_gross = state.gross_covered < matched
        need_penalty = (not zero) and state.penalty_covered < matched
        complete = matched > 0 and not need_gross and not need_penalty
        stored_any = state.gross_covered > 0 or (not zero and state.penalty_covered > 0)
        status = STATUS_COMPLETE if complete else (STATUS_PARTIAL if stored_any else STATUS_MISSING)

        problem: Optional[str] = None
        if not complete:
            if matched == 0:
                problem = "The setup matches no opportunities"
            else:
                problem = layer.problem() or state.source_problem
        needed: list[tuple[ReplayLayer, str, int]] = []
        if problem is None and not complete:
            if need_gross:
                needed.append((layer.gross(), ROLE_REQUESTED if zero else ROLE_PREREQUISITE, state.gross_covered))
            if need_penalty:
                needed.append((layer, ROLE_REQUESTED, state.penalty_covered))
        for step_layer, role, covered in needed:
            existing = steps.get(step_layer.key)
            serves = (*(existing.serves if existing else ()), layer.label)
            if existing is not None and existing.role == ROLE_REQUESTED:
                role = ROLE_REQUESTED                  # asked for in its own right: it stays a requested build
            steps[step_layer.key] = BuildStep(step_layer, role, matched, covered, tuple(dict.fromkeys(serves)))
        if state.source_notice and not complete:
            notices.append(f"{layer.label}: {state.source_notice}")
        reports[layer.key] = RequirementReport(
            layer, status, matched, int(state.gross_covered), int(state.penalty_covered), tuple(state.candidates),
            tuple(step_layer.key for step_layer, _r, _c in needed), problem, state.source_notice if not complete else None,
        )

    ordered = tuple(sorted(steps.values(), key=_sort_key))
    ordered_reports = tuple(sorted(
        reports.values(), key=lambda r: (_DIRECTION_ORDER.get(r.layer.direction, 9), r.layer.target_r, r.layer.penalty_profile)))
    return CoveragePlan(ordered_reports, ordered, setups_total, tuple(dict.fromkeys(notices)))


# ---------------------------------------------------------------------------
# Reading the database (no writes)
# ---------------------------------------------------------------------------


def source_bars_state(con: duckdb.DuckDBPyConnection, ids: Sequence[str], resolution: str) -> tuple[Optional[str], Optional[str]]:
    """``(problem, notice)`` for the bars a stored replay of ``ids`` reads.

    A replay of a setup that has no bar after its order time is stored as ``NO_DATA`` (never traded), exactly as the existing
    stored replay does, so that is a notice.  But if the bars relation is absent, or NO matched setup has a bar, building would
    only manufacture ``NO_DATA`` rows and call the coverage complete: that is a problem, reported instead of a build.
    """
    resolution = str(resolution).lower()
    if resolution != "1m":
        if not bars_available(con, resolution):
            return f"The canonical {resolution} bars (bars_{resolution}) are not available in this database. {BARS_NOT_REPAIRABLE}", None
        return None, None
    coverage = managed_bars_coverage(con, ids, "1m")
    if not coverage["available"]:
        return f"{coverage['reason']}. {BARS_NOT_REPAIRABLE}", None
    if coverage["unknown_ids"]:
        return (f"{len(coverage['unknown_ids'])} requested opportunities are not in the canonical setups relation, so no replay layer can "
                f"cover them ({', '.join(coverage['unknown_ids'][:3])}…)"), None
    if coverage["with_bars"] == 0:
        return f"None of the {coverage['requested']:,} requested opportunities has a one-minute bar after its order time. {BARS_NOT_REPAIRABLE}", None
    if coverage["without_bars"]:
        return None, (f"{coverage['without_bars']:,} of {coverage['requested']:,} requested opportunities have no one-minute bar after their "
                      "order time; the replay stores them as NO_DATA (never traded), as the existing stored replay does")
    return None, None


@dataclass
class PlanContext:
    """A plan together with what produced it: the frozen configuration and the opportunity ids it was planned over."""

    plan: CoveragePlan
    config: AutomationConfig
    matches_by_setup: Mapping[str, Sequence[str]]
    ids_by_direction: Mapping[str, tuple[str, ...]] = field(default_factory=dict)


def requested_targets(config: AutomationConfig) -> list[float]:
    """The fixed-target Target R values the run asks stored replay for (managed strategies need none)."""
    return sorted({float(e.target_r) for e in config.exit_space.expand() if e.strategy == STRATEGY_FIXED_TARGET})


def plan_coverage_build(
    con: duckdb.DuckDBPyConnection,
    config: AutomationConfig,
    *,
    matches_by_setup: Optional[Mapping[str, Sequence[str]]] = None,
) -> PlanContext:
    """Plan the stored fixed-target replay ``config`` is missing.  Reads only: it never creates a table or writes a row."""
    if matches_by_setup is None:
        from src.automation.engine import resolve_run_setups

        _definitions, matches_by_setup = resolve_run_setups(con, config)
    targets = requested_targets(config)
    execution = config.execution

    ids_by_direction: dict[str, list[str]] = {}
    candidates_by_direction: dict[str, list[str]] = {}
    for candidate in config.candidates:
        ids = ids_by_direction.setdefault(candidate.direction, [])
        ids.extend(str(i) for i in matches_by_setup.get(candidate.setup_definition_id, ()))
        candidates_by_direction.setdefault(candidate.direction, []).append(candidate.candidate_key())
    unique_ids = {direction: tuple(dict.fromkeys(ids)) for direction, ids in ids_by_direction.items()}

    states: list[RequirementState] = []
    for direction in sorted(unique_ids, key=lambda d: _DIRECTION_ORDER.get(d, 9)):
        ids = unique_ids[direction]
        layers = stored_fixed_target_layers(
            con, ids, direction=direction, penalty_profile=execution.penalty_profile,
            execution_model_version=execution.execution_model_version, resolution=execution.resolution,
        ) if ids else {}
        problem = notice = None
        bars_checked = False
        for target in targets:
            counts = layers.get(round(target, 4), {"gross": 0, "penalty": 0})
            zero = str(execution.penalty_profile).lower() in ("zero", "ideal")
            incomplete = bool(ids) and (counts["gross"] < len(ids) or (not zero and counts["penalty"] < len(ids)))
            if incomplete and not bars_checked:
                problem, notice = source_bars_state(con, ids, execution.resolution)
                bars_checked = True
            states.append(RequirementState(
                direction=direction, target_r=target, penalty_profile=execution.penalty_profile, matched=len(ids),
                gross_covered=counts["gross"], penalty_covered=counts["penalty"],
                execution_model_version=execution.execution_model_version, resolution=execution.resolution,
                candidates=tuple(candidates_by_direction[direction]), source_problem=problem, source_notice=notice,
            ))

    setups_total: Optional[int] = None
    try:
        if table_exists(con, "setups"):
            setups_total = int(con.execute("SELECT count(*) FROM setups").fetchone()[0])
    except Exception:
        setups_total = None
    plan = plan_from_states(states, setups_total=setups_total)
    return PlanContext(plan, config, matches_by_setup, unique_ids)


def layer_is_complete(
    con: duckdb.DuckDBPyConnection, layer: ReplayLayer, ids: Sequence[str],
) -> bool:
    """Whether every id in ``ids`` has the stored row(s) of exactly ``layer`` (the gross row, or the layer's penalty row)."""
    if not len(ids):
        return False
    counts = stored_fixed_target_layers(
        con, ids, direction=layer.direction, penalty_profile=layer.penalty_profile,
        execution_model_version=layer.execution_model_version, resolution=layer.resolution,
    ).get(round(layer.target_r, 4))
    if counts is None:
        return False
    return counts["gross" if layer.is_gross else "penalty"] >= len(set(map(str, ids)))


__all__ = [
    "BARS_NOT_REPAIRABLE", "BuildStep", "CoveragePlan", "PlanContext", "RequirementReport", "RequirementState", "ROLE_PREREQUISITE",
    "ROLE_REQUESTED", "layer_is_complete", "plan_coverage_build", "plan_from_states", "requested_targets", "source_bars_state",
]
