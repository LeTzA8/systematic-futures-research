"""The fixed Research candidates an Automation run deploys.

RESEARCH answers *what should I trade?*  A Research candidate is exactly::

    SetupDefinition + RiskPolicy + Direction

and those three are FIXED for everything Automation does with it.  Automation never re-searches the risk policy, the
direction or the setup conditions: it takes the candidate as given and tests how to deploy it (target, exit management, DLL,
one trade per session, minimum trading days).

Two candidates that differ only in risk policy or direction are DIFFERENT candidates (``Setup A + Original + Fixed $300`` and
``Setup A + Reverse + Buffer / 3`` are two deployments to optimise, not one).  Only candidates that resolve to the same
semantic ``(SetupDefinition, RiskPolicy, Direction)`` are duplicates; they are collapsed deterministically and every Research
result id that resolved to the candidate is kept as provenance.

This module has two parts: the pure candidate model (identity, provenance, de-duplication) and the read-only resolvers that
freeze the exact candidate set from a Research run, several Research runs, a single Research result or a manual choice.
Resolving reads the Research store; it never writes, and it never recomputes Pareto status (that is stored on each Research
result).  The row reading, the de-duplication and the pool description are ONE implementation (``candidate_pool.py`` and
``normalize_candidates``) shared by every mode.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Iterable, Mapping, Optional, Sequence

from src.automation.compat import RiskPolicyDefinition, RiskPolicyError
from src.automation.errors import AutomationConfigError

DIRECTIONS = ("original", "reverse")
DIRECTION_LABELS: Mapping[str, str] = {"original": "Original", "reverse": "Reverse"}

SOURCE_RESEARCH_RESULT = "research_result"
SOURCE_RESEARCH_RUN = "research_run"
SOURCE_RESEARCH_RUNS = "research_runs"        # a Candidate Pool taken from SEVERAL Research runs
SOURCE_MANUAL = "manual"
SOURCE_MODES = (SOURCE_RESEARCH_RESULT, SOURCE_RESEARCH_RUN, SOURCE_RESEARCH_RUNS, SOURCE_MANUAL)

SELECTION_PARETO = "pareto"
SELECTION_ALL_RETAINED = "all_retained"
SELECTION_SELECTED = "selected"
SELECTIONS = (SELECTION_PARETO, SELECTION_ALL_RETAINED, SELECTION_SELECTED)


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def candidate_key_of(semantic: Mapping[str, Any]) -> str:
    """``CAND-`` + hash of a semantic candidate ``{setup_definition_id, risk_policy, direction}`` (the one identity formula)."""
    return "CAND-" + hashlib.sha256(_stable_json(semantic).encode("utf-8")).hexdigest()[:12]


def candidate_key_from_canonical(data: Mapping[str, Any]) -> str:
    """The key of a candidate in its frozen (canonical) form, without rebuilding its risk policy (a stored run's candidates)."""
    return candidate_key_of({
        "setup_definition_id": data.get("setup_definition_id"), "risk_policy": data.get("risk_policy"),
        "direction": data.get("direction"),
    })


def source_ref(
    research_run_id: Any, research_result_id: Any, *, pareto_discovery: Optional[bool] = None, selection: Optional[str] = None,
) -> dict[str, Any]:
    """One Research result a candidate came from: which run, which result, whether it was Discovery-Pareto, how it was selected."""
    run, result = str(research_run_id or "").strip(), str(research_result_id or "").strip()
    if not run or not result:
        raise AutomationConfigError("A candidate source needs both a Research run id and a Research result id")
    return {"research_run_id": run, "research_result_id": result,
            "pareto_discovery": None if pareto_discovery is None else bool(pareto_discovery), "selection": selection or None}


def _normalize_sources(raw: Iterable[Mapping[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Canonical order, one entry per ``(run, result)`` (the first mention wins; the order of mention never matters)."""
    kept: dict[tuple[str, str], dict[str, Any]] = {}
    for item in raw:
        ref = source_ref(item.get("research_run_id"), item.get("research_result_id"),
                         pareto_discovery=item.get("pareto_discovery"), selection=item.get("selection"))
        kept.setdefault((ref["research_run_id"], ref["research_result_id"]), ref)
    return tuple(kept[key] for key in sorted(kept))


def provenance_of(
    sources: Iterable[Mapping[str, Any]], run_id: Any, result_id: Any, merged: Iterable[Any] = (),
) -> list[dict[str, Any]]:
    """Every Research ``(run, result)`` a candidate resolved from: its recorded ``sources``, else its single source + merged ids."""
    recorded = list(_normalize_sources(sources))
    if recorded:
        return recorded
    out = []
    for result in dict.fromkeys(str(r) for r in (result_id, *merged) if r):
        if run_id:
            out.append(source_ref(run_id, result))
    return out


def provenance_from_canonical(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """:func:`provenance_of` for a candidate in its frozen (canonical) form: works for a run of ANY version."""
    return provenance_of(data.get("sources") or (), data.get("source_research_run_id"), data.get("source_research_result_id"),
                         data.get("merged_research_result_ids") or ())


@dataclass(frozen=True)
class ResearchCandidate:
    """One fixed ``(SetupDefinition, RiskPolicy, Direction)`` plus where it came from."""

    setup_definition_id: str
    risk_policy: RiskPolicyDefinition
    direction: str
    # Display / reconstruction helpers; never part of the semantic identity.
    setup_label: str = ""
    predicate_ids: tuple[str, ...] = ()
    # Provenance: the Research run / result this candidate was taken from.
    source_research_run_id: Optional[str] = None
    source_research_result_id: Optional[str] = None
    # Other Research results that resolved to the very same semantic candidate (kept for traceability).
    merged_research_result_ids: tuple[str, ...] = ()
    # EVERY Research result (of any run) that resolved to this candidate: run id, result id, Discovery-Pareto flag, selection.
    # Only a Candidate Pool taken from several runs sets it; a candidate of a single run / result / manual choice has none and
    # reads its provenance from the three fields above (so those runs keep their identity).
    sources: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not str(self.setup_definition_id or "").strip():
            raise AutomationConfigError("A candidate needs a setup_definition_id")
        direction = str(self.direction or "").strip().lower()
        if direction not in DIRECTIONS:
            raise AutomationConfigError(f"A candidate's direction must be 'original' or 'reverse', got {self.direction!r}")
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "setup_definition_id", str(self.setup_definition_id).strip())
        object.__setattr__(self, "predicate_ids", tuple(str(p) for p in self.predicate_ids))
        object.__setattr__(self, "merged_research_result_ids", tuple(sorted(str(r) for r in self.merged_research_result_ids)))
        object.__setattr__(self, "sources", _normalize_sources(self.sources))

    # -- identity --------------------------------------------------------------------------------------------------------

    def semantic(self) -> dict[str, Any]:
        """What the candidate IS: nothing else may vary inside its Automation sweep."""
        return {
            "setup_definition_id": self.setup_definition_id,
            "risk_policy": self.risk_policy.semantic(),
            "direction": self.direction,
        }

    def candidate_key(self) -> str:
        """``CAND-`` + hash of the semantic candidate.  Provenance and labels are not identity."""
        return candidate_key_of(self.semantic())

    def provenance(self) -> list[dict[str, Any]]:
        """Every Research result this candidate resolved from, as ``{research_run_id, research_result_id, pareto_discovery, selection}``.

        A pooled candidate reports its recorded ``sources``.  A candidate of a single run / result reports its source result
        and the results merged into it (all of that one run); their Pareto flag was not recorded with them, so it is ``None``.
        """
        return provenance_of(self.sources, self.source_research_run_id, self.source_research_result_id,
                             self.merged_research_result_ids)

    def canonical(self) -> dict[str, Any]:
        """The frozen form stored with a run and hashed into its identity (provenance included, labels excluded)."""
        data = {
            **self.semantic(),
            "predicate_ids": list(self.predicate_ids),
            "source_research_run_id": self.source_research_run_id,
            "source_research_result_id": self.source_research_result_id,
            "merged_research_result_ids": list(self.merged_research_result_ids),
        }
        if self.sources:                                   # only a pooled candidate: every other run keeps its identity
            data["sources"] = [dict(s) for s in self.sources]
        return data

    @property
    def direction_label(self) -> str:
        return DIRECTION_LABELS[self.direction]

    @property
    def risk_label(self) -> str:
        return str(self.risk_policy.to_dict().get("label") or self.risk_policy.name)

    def label(self) -> str:
        setup = self.setup_label or self.setup_definition_id
        return f"{setup} · {self.direction_label} · {self.risk_label}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_key": self.candidate_key(),
            "setup_definition_id": self.setup_definition_id,
            "setup_label": self.setup_label,
            "predicate_ids": list(self.predicate_ids),
            "risk_policy": self.risk_policy.to_dict(),
            "direction": self.direction,
            "direction_label": self.direction_label,
            "label": self.label(),
            "source_research_run_id": self.source_research_run_id,
            "source_research_result_id": self.source_research_result_id,
            "merged_research_result_ids": list(self.merged_research_result_ids),
            "sources": [dict(s) for s in self.sources],
            "provenance": self.provenance(),
        }

    @classmethod
    def from_payload(cls, data: Any) -> "ResearchCandidate":
        """A candidate from its canonical / ``to_dict`` form (or a hand-written one)."""
        if not isinstance(data, Mapping):
            raise AutomationConfigError("A candidate must be an object")
        risk = data.get("risk_policy")
        if isinstance(risk, str) or risk is None:
            raise AutomationConfigError("A candidate's risk_policy must be an object with a type and parameters")
        return cls(
            setup_definition_id=str(data.get("setup_definition_id") or data.get("setup_id") or ""),
            risk_policy=risk_from_mapping(risk),
            direction=str(data.get("direction") or ""),
            setup_label=str(data.get("setup_label") or ""),
            predicate_ids=tuple(data.get("predicate_ids") or ()),
            source_research_run_id=data.get("source_research_run_id") or None,
            source_research_result_id=data.get("source_research_result_id") or None,
            merged_research_result_ids=tuple(data.get("merged_research_result_ids") or ()),
            sources=tuple(data.get("sources") or ()),
        )


def risk_from_mapping(data: Mapping[str, Any], *, name: Optional[str] = None) -> RiskPolicyDefinition:
    """A RiskPolicyDefinition from ``{type, parameters}``, ``{type, risk_usd}`` or a stored ``to_dict`` form."""
    if not isinstance(data, Mapping):
        raise AutomationConfigError("risk_policy must be an object")
    kind = str(data.get("type") or data.get("policy") or "").strip().lower()
    if kind == "fixed_dollar":
        kind = "fixed"
    parameters = data.get("parameters")
    if not isinstance(parameters, Mapping):
        parameters = {k: v for k, v in data.items() if k in ("risk_usd", "divisor", "floor_usd")}
    label = name or str(data.get("name") or data.get("label") or f"{kind} risk policy")
    try:
        return RiskPolicyDefinition.build(
            name=label, type=kind, parameters=parameters, provenance=dict(data.get("provenance") or {"kind": "automation_candidate"}),
        )
    except (RiskPolicyError, ValueError, KeyError) as exc:
        raise AutomationConfigError(f"Invalid candidate risk policy: {exc}") from exc


# ---------------------------------------------------------------------------------------------------------------------------
# Candidate source + de-duplication
# ---------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateSource:
    """How the candidate set was chosen (frozen with the run; never recomputed from current Research defaults).

    ``research_runs`` (a Candidate Pool taken from several Research runs) also freezes: the selected run ids, every selected
    ``(run, result)`` reference with its Discovery-Pareto flag, the facts of each source run's context (provenance, never a
    setting Automation inherits), the period policy and the pool's deterministic id.  Their canonical form is only emitted for
    that mode, so a run created from one run / one result / a manual choice keeps exactly the identity it always had.
    """

    mode: str = SOURCE_MANUAL
    research_run_id: Optional[str] = None
    selection: Optional[str] = None                       # research_run(s) only: pareto | all_retained | selected
    requested_result_ids: tuple[str, ...] = ()            # the exact Research result ids that were chosen
    duplicates: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)
    # research_runs only ------------------------------------------------------------------------------------------------------
    research_run_ids: tuple[str, ...] = ()
    requested_sources: tuple[Mapping[str, Any], ...] = ()  # every chosen (run, result): the raw references before de-duplication
    run_contexts: Mapping[str, Any] = field(default_factory=dict)
    period_policy: Optional[str] = None
    pool_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.mode not in SOURCE_MODES:
            raise AutomationConfigError(f"Candidate source mode must be one of {', '.join(SOURCE_MODES)}, got {self.mode!r}")
        if self.mode in (SOURCE_RESEARCH_RUN, SOURCE_RESEARCH_RUNS) and self.selection not in SELECTIONS:
            raise AutomationConfigError(f"A Research run selection must be one of {', '.join(SELECTIONS)}, got {self.selection!r}")
        if self.mode in (SOURCE_RESEARCH_RUN, SOURCE_RESEARCH_RESULT) and not self.research_run_id:
            raise AutomationConfigError("A Research source needs a research_run_id")
        if self.mode == SOURCE_RESEARCH_RUNS and not self.research_run_ids:
            raise AutomationConfigError("A Candidate Pool needs at least one Research run")
        object.__setattr__(self, "requested_result_ids", tuple(sorted({str(r) for r in self.requested_result_ids})))
        object.__setattr__(self, "duplicates", tuple(dict(d) for d in self.duplicates))
        object.__setattr__(self, "research_run_ids", tuple(sorted({str(r) for r in self.research_run_ids})))
        object.__setattr__(self, "requested_sources", _normalize_sources(self.requested_sources))
        object.__setattr__(self, "run_contexts", {str(k): dict(v) for k, v in sorted(dict(self.run_contexts).items())})

    @property
    def is_pool(self) -> bool:
        return self.mode == SOURCE_RESEARCH_RUNS

    def canonical(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "mode": self.mode, "research_run_id": self.research_run_id, "selection": self.selection,
            "requested_result_ids": list(self.requested_result_ids), "duplicates": [dict(d) for d in self.duplicates],
        }
        if self.is_pool:
            data.update({
                "research_run_ids": list(self.research_run_ids),
                "requested_sources": [dict(s) for s in self.requested_sources],
                "run_contexts": {k: dict(v) for k, v in self.run_contexts.items()},
                "period_policy": self.period_policy,
                "pool_id": self.pool_id,
            })
        return data

    @classmethod
    def from_payload(cls, data: Any) -> "CandidateSource":
        if data in (None, ""):
            return cls()
        if not isinstance(data, Mapping):
            raise AutomationConfigError("source must be an object")
        return cls(
            mode=str(data.get("mode") or SOURCE_MANUAL),
            research_run_id=data.get("research_run_id") or None,
            selection=data.get("selection") or None,
            requested_result_ids=tuple(data.get("requested_result_ids") or ()),
            duplicates=tuple(data.get("duplicates") or ()),
            research_run_ids=tuple(data.get("research_run_ids") or ()),
            requested_sources=tuple(data.get("requested_sources") or ()),
            run_contexts=dict(data.get("run_contexts") or {}),
            period_policy=data.get("period_policy") or None,
            pool_id=data.get("pool_id") or None,
        )


def candidate_sort_key(candidate: ResearchCandidate) -> tuple[str, str, str, str, str]:
    """Deterministic order: candidates sharing a setup and direction are adjacent (their replays are shared).

    The Research run precedes the result id so candidates pooled from several runs order the same however the runs were listed.
    Within one run (every single-run mode) it is constant, so those orders are exactly what they always were.
    """
    return (candidate.setup_definition_id, candidate.direction, candidate.risk_policy.id,
            candidate.source_research_run_id or "", candidate.source_research_result_id or "")


def normalize_candidates(
    candidates: Iterable[ResearchCandidate],
) -> tuple[tuple[ResearchCandidate, ...], list[dict[str, Any]]]:
    """Order candidates deterministically and collapse ACCIDENTAL duplicates.

    Duplicates are only candidates with the same semantic ``(SetupDefinition, RiskPolicy, Direction)``.  The kept one is the
    first in deterministic order; the others' Research result ids are merged into its provenance and reported.  A different
    risk policy or direction is NEVER a duplicate.  A pooled candidate keeps EVERY source ``(run, result)`` it resolved from, so
    a candidate found by three Research runs knows all three.
    """
    ordered = sorted(candidates, key=candidate_sort_key)
    kept: dict[str, ResearchCandidate] = {}
    merged: dict[str, list[str]] = {}
    pooled: dict[str, list[Mapping[str, Any]]] = {}
    occurrences: dict[str, int] = {}
    for candidate in ordered:
        key = candidate.candidate_key()
        occurrences[key] = occurrences.get(key, 0) + 1
        pooled.setdefault(key, []).extend(candidate.sources)
        if key not in kept:
            kept[key] = candidate
            merged[key] = list(candidate.merged_research_result_ids)
            continue
        extra = [r for r in (candidate.source_research_result_id, *candidate.merged_research_result_ids) if r]
        merged[key].extend(r for r in extra if r not in merged[key])
    out: list[ResearchCandidate] = []
    duplicates: list[dict[str, Any]] = []
    for key, candidate in kept.items():
        others = sorted(set(merged[key]) - {candidate.source_research_result_id or ""})
        sources = _normalize_sources(pooled[key])
        if occurrences[key] > 1:
            record = {"candidate_key": key, "kept": candidate.source_research_result_id, "merged": others,
                      "occurrences": occurrences[key]}
            if sources:
                record["research_run_ids"] = sorted({s["research_run_id"] for s in sources})
            duplicates.append(record)
        out.append(ResearchCandidate(
            setup_definition_id=candidate.setup_definition_id, risk_policy=candidate.risk_policy,
            direction=candidate.direction, setup_label=candidate.setup_label, predicate_ids=candidate.predicate_ids,
            source_research_run_id=candidate.source_research_run_id,
            source_research_result_id=candidate.source_research_result_id, merged_research_result_ids=tuple(others),
            sources=sources,
        ))
    return tuple(out), duplicates


# ---------------------------------------------------------------------------------------------------------------------------
# Read-only resolvers (freeze the exact candidate set)
# ---------------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedCandidates:
    candidates: tuple[ResearchCandidate, ...]
    source: CandidateSource


def candidate_from_research_row(row: Mapping[str, Any], run_id: str) -> ResearchCandidate:
    """The fixed candidate a stored Research result froze: its setup, its exact risk policy and its direction."""
    risk = row["risk_policy"]
    return ResearchCandidate(
        setup_definition_id=str(row["setup_definition_id"]),
        risk_policy=risk_from_mapping(risk, name=str(risk.get("label") or risk.get("name") or "Research risk policy")),
        direction=str(row["direction"]),
        setup_label=str(row.get("setup_label") or ""),
        predicate_ids=tuple(row.get("predicate_ids") or ()),
        source_research_run_id=run_id,
        source_research_result_id=str(row["result_id"]),
    )


def _research_store():
    from src.research import research_v2_store

    return research_v2_store


def read_run_rows(
    con: Any, run_id: str, selection: str, result_ids: Optional[Sequence[str]] = None, *, allow_empty: bool = False,
) -> list[dict[str, Any]]:
    """The Research results of ONE run a selection takes, read once, in a fixed order (the single reader of every mode).

    ``pareto`` is the Discovery-Pareto flag STORED when the run was frozen and ``all_retained`` every frozen result; neither is
    recomputed, and Confirmation never takes part.  ``selected`` reads exactly ``result_ids`` and refuses an unknown one.  An
    empty Pareto / retained set is an error unless ``allow_empty`` (a pool of several runs tolerates a run that froze none).
    """
    if selection not in SELECTIONS:
        raise AutomationConfigError(f"selection must be one of {', '.join(SELECTIONS)}, got {selection!r}")
    store = _research_store()
    if store.get_run(con, run_id) is None:
        raise AutomationConfigError(f"Research run '{run_id}' not found")
    if selection == SELECTION_SELECTED:
        wanted = [str(r) for r in dict.fromkeys(result_ids or ())]
        if not wanted:
            if allow_empty:
                return []
            raise AutomationConfigError("Select at least one Research candidate")
        rows = store.candidate_rows(con, run_id, result_ids=wanted)
        found = {r["result_id"] for r in rows}
        missing = [r for r in wanted if r not in found]
        if missing:
            raise AutomationConfigError(
                f"Research result(s) not found in run '{run_id}': {', '.join(missing[:10])}{' …' if len(missing) > 10 else ''}"
            )
        return rows
    rows = store.candidate_rows(con, run_id, pareto_only=selection == SELECTION_PARETO)
    if not rows and not allow_empty:
        raise AutomationConfigError(
            f"Research run '{run_id}' has no {'Pareto' if selection == SELECTION_PARETO else 'retained'} candidates"
        )
    return rows


def research_run_overview(con: Any) -> list[dict[str, Any]]:
    """The stored Research runs with their candidate counts and enough context to tell them apart (read-only).

    Empty when Research never ran.  Everything shown comes from each run's own frozen record: what it searched, its Discovery /
    Confirmation periods, rulebook and execution context.  A value a run never recorded is "Not recorded".
    """
    from src.automation.candidate_pool import describe_research_run
    from src.research.store_utils import table_exists

    store = _research_store()
    if not table_exists(con, store.RESULTS_TABLE):
        return []
    pareto = {
        row[0]: int(row[1]) for row in con.execute(
            f"SELECT run_id, count(*) FILTER (WHERE pareto_discovery) FROM {store.RESULTS_TABLE} GROUP BY run_id").fetchall()
    }
    out = []
    for run in store.list_runs(con):
        full = store.get_run(con, run["run_id"]) or run
        out.append({
            "run_id": run["run_id"], "created_at": run["created_at"], "status": run["status"],
            "retained_count": int(run["result_count"]), "pareto_count": pareto.get(run["run_id"], 0),
            "summary": run.get("summary"), **describe_research_run(full),
        })
    return out


def resolve_research_result(con: Any, run_id: str, result_id: str) -> ResolvedCandidates:
    """Mode A: exactly one Research result."""
    store = _research_store()
    if store.get_run(con, run_id) is None:
        raise AutomationConfigError(f"Research run '{run_id}' not found")
    rows = store.candidate_rows(con, run_id, result_ids=[result_id])
    if not rows:
        raise AutomationConfigError(f"Research result '{result_id}' not found in run '{run_id}'")
    candidates, duplicates = normalize_candidates([candidate_from_research_row(rows[0], run_id)])
    return ResolvedCandidates(candidates, CandidateSource(
        mode=SOURCE_RESEARCH_RESULT, research_run_id=run_id, requested_result_ids=(result_id,), duplicates=tuple(duplicates)))


def resolve_research_run(
    con: Any, run_id: str, selection: str = SELECTION_PARETO, result_ids: Optional[Sequence[str]] = None,
) -> ResolvedCandidates:
    """Mode B: a Research run's Pareto candidates (default), all retained candidates, or an explicit selection.

    The exact result ids are frozen here; Pareto status is the one STORED on each Research result (computed from Discovery
    when the run was frozen), never recomputed and never tuned with Confirmation.  The rows come from the same reader the
    multi-run Candidate Pool uses.
    """
    rows = read_run_rows(con, run_id, selection, result_ids)
    candidates, duplicates = normalize_candidates([candidate_from_research_row(r, run_id) for r in rows])
    return ResolvedCandidates(candidates, CandidateSource(
        mode=SOURCE_RESEARCH_RUN, research_run_id=run_id, selection=selection,
        requested_result_ids=tuple(str(r["result_id"]) for r in rows), duplicates=tuple(duplicates)))


def resolve_manual(con: Any, entries: Sequence[Mapping[str, Any]]) -> ResolvedCandidates:
    """Mode C: the user names SetupDefinition + RiskPolicy + Direction explicitly (nothing is defaulted)."""
    from src.research.risk_policies import RiskPolicyError as _RiskError, resolve_risk_policy
    from src.research.setup_matches import SetupNotFoundError, load_definition_or_raise

    if not entries:
        raise AutomationConfigError("Choose a Setup, a Risk Policy and a Direction")
    candidates = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise AutomationConfigError("A manual candidate must be an object")
        setup_id = str(entry.get("setup_definition_id") or "").strip()
        if not setup_id:
            raise AutomationConfigError("Choose a Setup for the candidate")
        if not entry.get("risk_policy"):
            raise AutomationConfigError("Choose a Risk Policy for the candidate (Automation does not search risk)")
        if not entry.get("direction"):
            raise AutomationConfigError("Choose a Direction for the candidate (Automation does not search direction)")
        try:
            definition = load_definition_or_raise(con, setup_id)
        except SetupNotFoundError as exc:
            raise AutomationConfigError(f"Setup '{setup_id}' not found") from exc
        try:
            policy = resolve_risk_policy(con, entry["risk_policy"])
        except (_RiskError, KeyError) as exc:
            raise AutomationConfigError(f"Invalid risk policy: {exc}") from exc
        candidates.append(ResearchCandidate(
            setup_definition_id=definition.id, risk_policy=policy, direction=str(entry["direction"]),
            setup_label=definition.name,
            predicate_ids=tuple((definition.provenance or {}).get("research_predicates") or ()),
        ))
    ordered, duplicates = normalize_candidates(candidates)
    return ResolvedCandidates(ordered, CandidateSource(mode=SOURCE_MANUAL, duplicates=tuple(duplicates)))


def resolve_candidate_source(con: Any, spec: Any) -> ResolvedCandidates:
    """Dispatch a ``candidate_source`` request object to the right resolver."""
    if not isinstance(spec, Mapping):
        raise AutomationConfigError("candidate_source must be an object")
    mode = str(spec.get("mode") or "").strip().lower()
    if mode == SOURCE_RESEARCH_RESULT:
        run_id, result_id = str(spec.get("research_run_id") or ""), str(spec.get("research_result_id") or "")
        if not run_id or not result_id:
            raise AutomationConfigError("A Research result source needs research_run_id and research_result_id")
        return resolve_research_result(con, run_id, result_id)
    if mode == SOURCE_RESEARCH_RUN:
        run_id = str(spec.get("research_run_id") or "")
        if not run_id:
            raise AutomationConfigError("A Research run source needs research_run_id")
        return resolve_research_run(con, run_id, str(spec.get("selection") or SELECTION_PARETO),
                                    spec.get("research_result_ids"))
    if mode == SOURCE_RESEARCH_RUNS:
        from src.automation.candidate_pool import resolve_research_runs

        return resolve_research_runs(con, spec)
    if mode == SOURCE_MANUAL:
        return resolve_manual(con, spec.get("candidates") or [])
    raise AutomationConfigError(f"candidate_source.mode must be one of {', '.join(SOURCE_MODES)}, got {spec.get('mode')!r}")
