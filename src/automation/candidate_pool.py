"""The Candidate Pool: frozen Research candidates taken from one or several Research runs.

RESEARCH answers *what should I trade?* and produces candidates (``SetupDefinition + RiskPolicy + Direction``).  A Candidate Pool
is the frozen set of those candidates Automation will deploy; it is built from outputs Research already froze, never by searching.
AUTOMATION then answers *how should I deploy them?*  Nothing here evaluates, ranks or re-selects a candidate.

This module is the ONE builder for every way in (a single result, one run, several runs, a manual choice, a Research run that
has just completed inside a pipeline): rows are read once (:func:`src.automation.candidates.read_run_rows`), turned into
candidates, collapsed by :func:`src.automation.candidates.normalize_candidates` and described by :func:`describe_pool`.

What a multi-run pool is, exactly
---------------------------------
``Pareto(A) ∪ Pareto(B) ∪ Pareto(C)`` followed by a semantic de-duplication.  Each run's Pareto set is the one Research STORED when it
froze that run (Discovery-only; Confirmation never decides what enters).  The union of several runs' frontiers is NOT a new global
Pareto frontier: a candidate that was non-dominated within its own run can be dominated by another run's candidate, and no
dominance is recomputed here.  The pool is called the *Union of Pareto candidates from the selected runs*, never "combined" or
"global" Pareto.

Candidate identity stays ``Setup + Risk + Direction``.  Context (rulebook, periods, target R, penalty, versions) is provenance: runs
that differ are merged anyway and the differences are reported, because Automation deploys under its OWN frozen context.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Iterable, Mapping, Optional, Sequence

from src.automation.candidates import (
    SELECTION_ALL_RETAINED,
    SELECTION_PARETO,
    SELECTION_SELECTED,
    SELECTIONS,
    SOURCE_RESEARCH_RUNS,
    CandidateSource,
    ResearchCandidate,
    ResolvedCandidates,
    candidate_from_research_row,
    normalize_candidates,
    read_run_rows,
    source_ref,
)
from src.automation.errors import AutomationConfigError

NOT_RECORDED = "Not recorded"

PERIOD_POLICY_COMMON = "common"
PERIOD_POLICY_EXPLICIT = "explicit"
PERIOD_POLICIES = (PERIOD_POLICY_COMMON, PERIOD_POLICY_EXPLICIT)
PERIOD_FIELDS = ("discovery_start", "discovery_end", "confirmation_start", "confirmation_end")

SELECTION_LABELS: Mapping[str, str] = {
    SELECTION_PARETO: "Pareto candidates from each selected run",
    SELECTION_ALL_RETAINED: "All retained candidates from each selected run",
    SELECTION_SELECTED: "Candidates selected manually",
}
# What the union IS called.  It is never a global / combined Pareto frontier.
POOL_TITLES: Mapping[str, str] = {
    SELECTION_PARETO: "Union of Pareto candidates from the selected Research runs",
    SELECTION_ALL_RETAINED: "All retained candidates from the selected Research runs",
    SELECTION_SELECTED: "Candidates selected from the selected Research runs",
}
PARETO_NOTE = (
    "Each run contributes the Discovery-Pareto candidates it froze itself. Their union is not a new global Pareto frontier: "
    "no dominance is recomputed across runs, and Confirmation never decides which candidates enter."
)

LARGE_POOL_CANDIDATES = 500
VERY_LARGE_POOL_CANDIDATES = 2_000


class EmptyPoolError(AutomationConfigError):
    """The selection took no candidate from the Research run(s) (for example a run with no Pareto candidates)."""

    code = "empty_candidate_pool"


class PeriodSelectionRequired(AutomationConfigError):
    """The selected Research runs disagree about the Discovery / Confirmation periods and none was chosen explicitly."""

    code = "period_selection_required"


# ---------------------------------------------------------------------------------------------------------------------------
# What a Research run froze about its context (provenance, never a setting Automation inherits)
# ---------------------------------------------------------------------------------------------------------------------------


def run_context(run: Mapping[str, Any]) -> dict[str, Any]:
    """The frozen facts of one stored Research run that matter when its candidates are pooled with another run's.

    Read ONLY from the run's own stored record; a value the run did not record is ``None`` (shown as "Not recorded"), never
    filled from today's defaults.
    """
    config = run.get("config") if isinstance(run.get("config"), Mapping) else {}
    meta = run.get("metadata") if isinstance(run.get("metadata"), Mapping) else {}
    rulebook = config.get("rulebook") if isinstance(config.get("rulebook"), Mapping) else {}
    trading = config.get("trading_policy") if isinstance(config.get("trading_policy"), Mapping) else {}
    replay = config.get("replay") if isinstance(config.get("replay"), Mapping) else {}
    periods = config.get("periods") if isinstance(config.get("periods"), Mapping) else None
    if periods is None:                                        # a record without the frozen config keeps its periods in the metadata
        recorded = meta.get("period") if isinstance(meta.get("period"), Mapping) else {}
        discovery = recorded.get("discovery") if isinstance(recorded.get("discovery"), Mapping) else {}
        confirmation = recorded.get("confirmation") if isinstance(recorded.get("confirmation"), Mapping) else {}
        periods = {"discovery_start": discovery.get("start"), "discovery_end": discovery.get("end"),
                   "confirmation_start": confirmation.get("start"), "confirmation_end": confirmation.get("end")}
    return {
        "rulebook": {
            "starting_balance_usd": rulebook.get("starting_balance_usd"), "profit_target_usd": rulebook.get("profit_target_usd"),
            "max_loss_usd": rulebook.get("max_loss_usd"), "trailing_mode": rulebook.get("trailing_mode"),
            "trailing_lock_threshold_usd": rulebook.get("trailing_lock_threshold_usd"),
        },
        "daily_loss_limit_usd": rulebook.get("daily_loss_limit_usd"),
        "minimum_trading_days": rulebook.get("minimum_trading_days"),
        "one_trade_per_session": trading.get("one_trade_per_session"),
        "target_r": config.get("target_r"),
        "fee_profile": config.get("fee_profile"),
        "penalty_profile": config.get("penalty_profile"),
        "periods": {name: (str(periods.get(name))[:10] if periods.get(name) else None) for name in PERIOD_FIELDS},
        "replay": {"execution_model_version": replay.get("execution_model_version"), "resolution": replay.get("resolution")},
        "versions": {
            "research_engine": run.get("engine_version") or config.get("engine_version"),
            "registry": run.get("registry_version") or config.get("registry_version"),
            "simulator": run.get("simulator_version") or config.get("prop_simulator_version"),
        },
    }


def _usd(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return NOT_RECORDED
    try:
        number = float(value)
    except (TypeError, ValueError):
        return NOT_RECORDED
    return f"${number:,.0f}" if number.is_integer() else f"${number:,.2f}"


def _plain(value: Any) -> str:
    return NOT_RECORDED if value in (None, "") else str(value)


def _rulebook_text(ctx: Mapping[str, Any]) -> str:
    book = ctx.get("rulebook") or {}
    if all(book.get(k) is None for k in ("starting_balance_usd", "profit_target_usd", "max_loss_usd")):
        return NOT_RECORDED
    text = (f"{_usd(book.get('starting_balance_usd'))} balance · target {_usd(book.get('profit_target_usd'))} · "
            f"MLL {_usd(book.get('max_loss_usd'))} · {_plain(book.get('trailing_mode'))}")
    if book.get("trailing_lock_threshold_usd") is not None:
        text += f" · lock {_usd(book['trailing_lock_threshold_usd'])}"
    return text


def _dll_text(ctx: Mapping[str, Any]) -> str:
    book_known = any((ctx.get("rulebook") or {}).get(k) is not None for k in ("starting_balance_usd", "max_loss_usd"))
    value = ctx.get("daily_loss_limit_usd")
    if value is None:
        return "Off" if book_known else NOT_RECORDED
    return _usd(value)


def _days_text(ctx: Mapping[str, Any]) -> str:
    value = ctx.get("minimum_trading_days")
    if value is None:
        return "0" if any((ctx.get("rulebook") or {}).get(k) is not None for k in ("starting_balance_usd", "max_loss_usd")) else NOT_RECORDED
    return str(value)


def _flag_text(value: Any) -> str:
    return NOT_RECORDED if value is None else ("On" if value else "Off")


def _period_text(ctx: Mapping[str, Any], start_key: str, end_key: str, open_start: str, open_end: str) -> str:
    periods = ctx.get("periods") or {}
    start, end = periods.get(start_key), periods.get(end_key)
    if not start and not end and not periods.get("discovery_end"):
        return NOT_RECORDED
    return f"{start or open_start} → {end or open_end}"


def _target_text(ctx: Mapping[str, Any]) -> str:
    value = ctx.get("target_r")
    return NOT_RECORDED if value is None else f"{float(value):g}R"


def _research_version_text(ctx: Mapping[str, Any]) -> str:
    versions = ctx.get("versions") or {}
    parts = [str(v) for v in (versions.get("research_engine"), versions.get("registry")) if v]
    return " · ".join(parts) if parts else NOT_RECORDED


# key, label, group, formatter.  The order is the order differences are shown in.
CONTEXT_DIMENSIONS: tuple[tuple[str, str, str, Any], ...] = (
    ("rulebook", "Account rulebook", "account", _rulebook_text),
    ("daily_loss_limit", "Daily loss limit", "account", _dll_text),
    ("minimum_trading_days", "Minimum trading days", "account", _days_text),
    ("one_trade_per_session", "One trade per session", "account", lambda c: _flag_text(c.get("one_trade_per_session"))),
    ("discovery_period", "Discovery period", "periods",
     lambda c: _period_text(c, "discovery_start", "discovery_end", "start of data", "?")),
    ("confirmation_period", "Confirmation period", "periods",
     lambda c: _period_text(c, "confirmation_start", "confirmation_end", "?", "end of data")),
    ("target_r", "Target R used by Research", "execution", _target_text),
    ("penalty_profile", "Execution penalty", "execution", lambda c: _plain(c.get("penalty_profile"))),
    ("fee_profile", "Fee profile", "execution", lambda c: _plain(c.get("fee_profile"))),
    ("simulator_version", "Prop simulator version", "versions", lambda c: _plain((c.get("versions") or {}).get("simulator"))),
    ("research_version", "Research version", "versions", _research_version_text),
)
GROUP_MESSAGES: Mapping[str, tuple[str, str]] = {
    "account": ("Account context", "Source Research runs used different account contexts."),
    "periods": ("Periods", "Source Research runs used different Discovery / Confirmation periods."),
    "execution": ("Execution context", "Source Research runs used different execution contexts."),
    "versions": ("Versions", "Source Research runs were produced by different simulator / Research versions."),
}
CONTEXT_NOTE = (
    "Automation uses its OWN frozen deployment and account configuration for every candidate. The source runs' contexts are "
    "provenance only: they were not identical, and they are not carried forward as Automation settings."
)


def describe_context(ctx: Mapping[str, Any]) -> dict[str, str]:
    """One run's context as readable strings (the Automation planner's run list)."""
    out = {key: formatter(ctx) for key, _label, _group, formatter in CONTEXT_DIMENSIONS}
    out["execution"] = f"{out['target_r']} · {out['fee_profile']} fees · {out['penalty_profile']} penalty"
    return out


def context_differences(contexts: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Where the source runs' frozen contexts disagree, grouped (account / periods / execution / versions).

    Nothing is hidden and nothing blocks: this is the warning shown beside the pool.  A run that did not record a value is a
    distinct value ("Not recorded"), because it cannot be claimed identical to a run that did.
    """
    if len(contexts) < 2:
        return []
    groups: dict[str, list[dict[str, Any]]] = {}
    for key, label, group, formatter in CONTEXT_DIMENSIONS:
        by_value: dict[str, list[str]] = {}
        for run_id in sorted(contexts):
            by_value.setdefault(str(formatter(contexts[run_id])), []).append(run_id)
        if len(by_value) > 1:
            groups.setdefault(group, []).append({
                "key": key, "label": label,
                "values": [{"value": value, "runs": runs} for value, runs in sorted(by_value.items(), key=lambda kv: kv[1])],
            })
    out = []
    for group in ("account", "periods", "execution", "versions"):
        if group in groups:
            label, message = GROUP_MESSAGES[group]
            out.append({"group": group, "label": label, "message": message, "dimensions": groups[group]})
    return out


def setup_search_description(run: Mapping[str, Any]) -> str:
    """What a stored Research run searched, in one line (from its own frozen configuration; "Not recorded" where it has none)."""
    config = run.get("config") if isinstance(run.get("config"), Mapping) else {}
    meta = run.get("metadata") if isinstance(run.get("metadata"), Mapping) else {}
    parts = []
    depth = config.get("max_depth")
    if depth is not None:
        parts.append(f"depth ≤ {depth}")
    families = config.get("families")
    if isinstance(families, Sequence) and not isinstance(families, str):
        parts.append(f"{len(families)} families")
    predicates = config.get("predicate_ids")
    if isinstance(predicates, Sequence) and not isinstance(predicates, str):
        parts.append(f"{len(predicates)} predicates")
    grid = config.get("risk_grid") if isinstance(config.get("risk_grid"), Mapping) else None
    if grid is not None:
        buffer = grid.get("buffer") if isinstance(grid.get("buffer"), Mapping) else {}
        fixed, buffered = len(grid.get("fixed_usd") or []), len(buffer.get("divisors") or []) * len(buffer.get("floors_usd") or [])
        parts.append(f"{fixed} fixed + {buffered} buffer risk policies")
    elif meta.get("risk_policies") is not None:
        parts.append(f"{meta['risk_policies']} risk policies")
    directions = config.get("directions") or meta.get("directions")
    if isinstance(directions, Sequence) and not isinstance(directions, str) and directions:
        parts.append(" + ".join(str(d).capitalize() for d in directions))
    if config.get("min_support") is not None:
        parts.append(f"min support {config['min_support']}")
    return " · ".join(parts) if parts else NOT_RECORDED


def describe_research_run(run: Mapping[str, Any]) -> dict[str, Any]:
    """A Research run's identifying context for the planner's run list: what it searched, its periods, account and execution."""
    context = run_context(run)
    text = describe_context(context)
    return {
        "description": setup_search_description(run), "context": context,
        "discovery_period": text["discovery_period"], "confirmation_period": text["confirmation_period"],
        "rulebook_text": text["rulebook"], "execution_text": text["execution"],
        "dll_text": text["daily_loss_limit"], "minimum_trading_days_text": text["minimum_trading_days"],
        "one_trade_text": text["one_trade_per_session"], "target_r": context.get("target_r"),
    }


# ---------------------------------------------------------------------------------------------------------------------------
# Periods: ONE Discovery / Confirmation period per Automation run, never silently picked
# ---------------------------------------------------------------------------------------------------------------------------


def period_check(contexts: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Whether every source run used the same Discovery and Confirmation periods (and which)."""
    by_period: dict[tuple, list[str]] = {}
    for run_id in sorted(contexts):
        periods = contexts[run_id].get("periods") or {}
        by_period.setdefault(tuple(periods.get(name) for name in PERIOD_FIELDS), []).append(run_id)
    distinct = [{"periods": dict(zip(PERIOD_FIELDS, key)), "runs": runs} for key, runs in sorted(
        by_period.items(), key=lambda kv: kv[1])]
    match = len(distinct) == 1
    common = distinct[0]["periods"] if match and distinct[0]["periods"].get("discovery_end") else None
    return {"match": match, "common": common, "distinct": distinct, "requires_explicit": not match or common is None}


def resolve_automation_periods(
    source: CandidateSource, requested: Optional[Mapping[str, Any]], policy: Optional[str],
) -> tuple[Optional[Mapping[str, Any]], Optional[str]]:
    """``(periods payload, policy used)`` for an Automation run built from ``source``.

    Only a pool has a policy.  ``common`` takes the one period every source run used (refused if they differ); ``explicit`` takes
    the Discovery / Confirmation periods the user chose (``discovery_end`` must be present).  The default is ``common`` when the
    runs agree and ``explicit`` when they do not, in which case the periods must be supplied: nothing is averaged, intersected
    or taken from one run on the user's behalf.
    """
    if not source.is_pool:
        if policy not in (None, ""):
            raise AutomationConfigError("period_policy only applies to a Candidate Pool taken from several Research runs")
        return requested, None
    check = period_check(source.run_contexts)
    chosen = policy or (PERIOD_POLICY_COMMON if not check["requires_explicit"] else PERIOD_POLICY_EXPLICIT)
    if chosen not in PERIOD_POLICIES:
        raise AutomationConfigError(f"period_policy must be one of {', '.join(PERIOD_POLICIES)}, got {policy!r}")
    supplied = requested if isinstance(requested, Mapping) else {}
    if chosen == PERIOD_POLICY_COMMON:
        if check["common"] is None:
            raise PeriodSelectionRequired(
                "The selected Research runs do not share one Discovery / Confirmation period, so there is no common period to "
                "use. Choose explicit Automation periods.")
        common = check["common"]
        if supplied.get("discovery_end") and str(supplied["discovery_end"])[:10] != common["discovery_end"]:
            raise AutomationConfigError(
                "period_policy 'common' uses the source runs' period; remove the periods or choose explicit Automation periods")
        return {k: common[k] for k in PERIOD_FIELDS if common.get(k)}, chosen
    if not supplied.get("discovery_end"):
        detail = "" if check["match"] else " The selected Research runs used different periods: " + "; ".join(
            f"{', '.join(item['runs'])}: {item['periods'].get('discovery_end') or '?'} / {item['periods'].get('confirmation_start') or '?'}"
            for item in check["distinct"]) + "."
        raise PeriodSelectionRequired(
            "Explicit Automation periods are required: give the Discovery end date (and the Confirmation period)." + detail)
    return supplied, chosen


# ---------------------------------------------------------------------------------------------------------------------------
# The pool
# ---------------------------------------------------------------------------------------------------------------------------


def pool_identity(selection: str, refs: Iterable[Mapping[str, Any]], candidate_keys: Iterable[str]) -> str:
    """``POOL-`` + hash of (selection mode, the exact source ``(run, result)`` set, the candidate keys).  Order never matters."""
    payload = {
        "selection": selection,
        "sources": sorted([r["research_run_id"], r["research_result_id"]] for r in refs),
        "candidates": sorted(candidate_keys),
    }
    return "POOL-" + hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class FrozenCandidatePool:
    """The candidates Automation will deploy, and everything that says where each one came from (all frozen, none recomputed)."""

    candidates: tuple[ResearchCandidate, ...]
    source: CandidateSource
    selection_mode: str
    raw_source_count: int
    unique_candidate_count: int
    duplicate_count: int
    source_run_ids: tuple[str, ...]
    source_result_ids: tuple[str, ...]
    provenance: Mapping[str, tuple[Mapping[str, Any], ...]]
    per_run: tuple[Mapping[str, Any], ...]
    context_differences: tuple[Mapping[str, Any], ...]
    periods: Mapping[str, Any]
    pool_id: str
    title: str = ""
    size_warning: Optional[str] = None
    # Not a global Pareto frontier.  Always False; stated so no caller has to infer it.
    is_global_pareto: bool = field(default=False, init=False)

    def resolved(self) -> ResolvedCandidates:
        return ResolvedCandidates(self.candidates, self.source)

    def to_dict(self, *, include_candidates: bool = False) -> dict[str, Any]:
        data = {
            "pool_id": self.pool_id, "title": self.title, "selection": self.selection_mode,
            "selection_label": SELECTION_LABELS.get(self.selection_mode, self.selection_mode),
            "mode": self.source.mode, "run_count": len(self.source_run_ids), "source_run_ids": list(self.source_run_ids),
            "raw_source_count": self.raw_source_count, "duplicate_count": self.duplicate_count,
            "unique_candidate_count": self.unique_candidate_count, "source_result_count": len(self.source_result_ids),
            "per_run": [dict(r) for r in self.per_run], "context_differences": [dict(d) for d in self.context_differences],
            "context_note": CONTEXT_NOTE if self.context_differences else None, "periods": dict(self.periods),
            "pareto_note": PARETO_NOTE if self.selection_mode == SELECTION_PARETO else None,
            "is_global_pareto": self.is_global_pareto, "size_warning": self.size_warning,
            "multi_source_candidates": sum(1 for sources in self.provenance.values() if len(sources) > 1),
        }
        if include_candidates:
            data["candidates"] = [c.to_dict() for c in self.candidates]
        return data


def _size_warning(unique: int) -> Optional[str]:
    if unique >= VERY_LARGE_POOL_CANDIDATES:
        return (f"Very large Candidate Pool: {unique:,} unique candidates. Every deployment configuration runs on every one of them; "
                "consider fewer runs or Pareto candidates only.")
    if unique >= LARGE_POOL_CANDIDATES:
        return f"Large Candidate Pool: {unique:,} unique candidates. The experiment multiplies by every deployment configuration."
    return None


def freeze_pool(candidates: Sequence[ResearchCandidate], source: CandidateSource) -> FrozenCandidatePool:
    """Describe an already de-duplicated candidate set and its source (pure; every resolver ends here)."""
    duplicate_count = sum(max(0, int(d.get("occurrences", 1)) - 1) for d in source.duplicates)
    unique = len(candidates)
    selection = source.selection or ("manual" if source.mode == "manual" else "single")
    provenance = {c.candidate_key(): tuple(c.provenance()) for c in candidates}
    refs = [ref for sources in provenance.values() for ref in sources]
    run_ids = tuple(sorted(source.research_run_ids or ({source.research_run_id} if source.research_run_id else ())))
    if not run_ids:
        run_ids = tuple(sorted({r["research_run_id"] for r in refs}))
    result_ids = tuple(sorted({r["research_result_id"] for r in refs} | set(source.requested_result_ids)))

    per_run = []
    requested = source.requested_sources
    for run_id in run_ids:
        in_run = [c for c in candidates if any(s["research_run_id"] == run_id for s in provenance[c.candidate_key()])]
        shared = [c for c in in_run if any(s["research_run_id"] != run_id for s in provenance[c.candidate_key()])]
        taken = [s for s in requested if s["research_run_id"] == run_id] if requested else []
        per_run.append({
            "run_id": run_id,
            "refs": len(taken) if requested else len({s["research_result_id"] for c in in_run for s in provenance[c.candidate_key()]
                                                         if s["research_run_id"] == run_id}),
            "pareto_refs": sum(1 for s in taken if s.get("pareto_discovery")),
            "unique_candidates": len(in_run), "shared_with_other_runs": len(shared),
        })
    raw = unique + duplicate_count
    title = POOL_TITLES.get(selection, "Research candidates") if source.is_pool else "Research candidates"
    check = period_check(source.run_contexts) if source.run_contexts else {"match": True, "common": None, "distinct": [],
                                                                            "requires_explicit": False}
    pool_id = source.pool_id or pool_identity(selection, refs, (c.candidate_key() for c in candidates))
    return FrozenCandidatePool(
        candidates=tuple(candidates), source=source, selection_mode=selection, raw_source_count=raw,
        unique_candidate_count=unique, duplicate_count=duplicate_count, source_run_ids=run_ids, source_result_ids=result_ids,
        provenance=provenance, per_run=tuple(per_run),
        context_differences=tuple(context_differences(source.run_contexts)) if source.is_pool else (),
        periods={"match": check["match"], "common": check["common"], "distinct": check["distinct"],
                 "requires_explicit": check["requires_explicit"], "policy": source.period_policy},
        pool_id=pool_id, title=title, size_warning=_size_warning(unique),
    )


def build_pool(
    rows_by_run: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    selection: str,
    run_contexts: Optional[Mapping[str, Mapping[str, Any]]] = None,
    period_policy: Optional[str] = None,
) -> FrozenCandidatePool:
    """The pool of every given Research row (already chosen by ``selection``), de-duplicated by semantic identity (PURE).

    ``rows_by_run`` maps a Research run id to the rows taken from it (``candidate_rows`` shape).  Every row becomes a candidate
    carrying one source ``(run, result, Pareto flag, selection)``; candidates with the same Setup + Risk + Direction collapse and
    keep ALL their sources.  The result depends only on the rows and the selection, never on the order they were supplied in.
    """
    if selection not in SELECTIONS:
        raise AutomationConfigError(f"selection must be one of {', '.join(SELECTIONS)}, got {selection!r}")
    run_ids = sorted(rows_by_run)
    if not run_ids:
        raise AutomationConfigError("Select at least one Research run")
    candidates = []
    refs = []
    for run_id in run_ids:
        for row in rows_by_run[run_id]:
            candidate = candidate_from_research_row(row, run_id)
            ref = source_ref(run_id, row["result_id"], pareto_discovery=row.get("pareto_discovery"), selection=selection)
            refs.append(ref)
            candidates.append(ResearchCandidate(
                setup_definition_id=candidate.setup_definition_id, risk_policy=candidate.risk_policy,
                direction=candidate.direction, setup_label=candidate.setup_label, predicate_ids=candidate.predicate_ids,
                source_research_run_id=run_id, source_research_result_id=str(row["result_id"]), sources=(ref,)))
    if not candidates:
        raise EmptyPoolError(
            "The selected Research runs have no "
            + {SELECTION_PARETO: "Pareto", SELECTION_ALL_RETAINED: "retained", SELECTION_SELECTED: "selected"}[selection]
            + " candidates")
    ordered, duplicates = normalize_candidates(candidates)
    contexts = {run_id: dict((run_contexts or {}).get(run_id) or {}) for run_id in run_ids}
    source = CandidateSource(
        mode=SOURCE_RESEARCH_RUNS, selection=selection, research_run_ids=tuple(run_ids),
        requested_result_ids=tuple(r["research_result_id"] for r in refs), duplicates=tuple(duplicates), requested_sources=tuple(refs),
        run_contexts=contexts, period_policy=period_policy,
        pool_id=pool_identity(selection, refs, (c.candidate_key() for c in ordered)),
    )
    return freeze_pool(ordered, source)


def describe_pool(candidates: Sequence[ResearchCandidate], source: CandidateSource) -> dict[str, Any]:
    """The pool summary of ANY frozen source (a pool, one run, one result, a manual choice): what the planner and run page show."""
    return freeze_pool(candidates, source).to_dict()


# ---------------------------------------------------------------------------------------------------------------------------
# Resolver (reads the Research store, writes nothing)
# ---------------------------------------------------------------------------------------------------------------------------


def parse_pool_spec(spec: Mapping[str, Any]) -> tuple[list[str], str, dict[str, list[str]], Optional[str]]:
    """``(run ids, selection, explicit result ids per run, period policy)`` from a ``research_runs`` source request."""
    raw_ids = spec.get("research_run_ids")
    if raw_ids is not None and (isinstance(raw_ids, (str, bytes)) or not isinstance(raw_ids, Sequence)):
        raise AutomationConfigError("research_run_ids must be a list of Research run ids")
    run_ids = [str(r).strip() for r in dict.fromkeys(raw_ids or ()) if str(r).strip()]
    selection = str(spec.get("selection") or SELECTION_PARETO)
    if selection not in SELECTIONS:
        raise AutomationConfigError(f"selection must be one of {', '.join(SELECTIONS)}, got {selection!r}")
    chosen: dict[str, list[str]] = {}
    if selection == SELECTION_SELECTED:
        refs = spec.get("selected")
        if isinstance(refs, (str, bytes)) or not isinstance(refs, Sequence) or not refs:
            raise AutomationConfigError("Select at least one Research candidate")
        for ref in refs:
            if not isinstance(ref, Mapping) or not ref.get("research_run_id") or not ref.get("research_result_id"):
                raise AutomationConfigError("Each selected candidate needs a research_run_id and a research_result_id")
            chosen.setdefault(str(ref["research_run_id"]), []).append(str(ref["research_result_id"]))
        if not run_ids:
            run_ids = sorted(chosen)
        stray = sorted(set(chosen) - set(run_ids))
        if stray:
            raise AutomationConfigError(f"Selected candidates belong to Research run(s) that are not selected: {', '.join(stray)}")
    if not run_ids:
        raise AutomationConfigError("Select at least one Research run")
    return run_ids, selection, chosen, spec.get("period_policy")


def resolve_research_runs(con: Any, spec: Mapping[str, Any]) -> ResolvedCandidates:
    """The Candidate Pool of several Research runs: per-run Pareto (default) / all retained / selected candidates, de-duplicated.

    Read-only.  Pareto status is the one STORED on each Research result; each run's frozen context is recorded as provenance.
    """
    from src.research import research_v2_store as store

    run_ids, selection, chosen, policy = parse_pool_spec(spec)
    rows_by_run: dict[str, list[Mapping[str, Any]]] = {}
    contexts: dict[str, Mapping[str, Any]] = {}
    for run_id in sorted(run_ids):
        run = store.get_run(con, run_id)
        if run is None:
            raise AutomationConfigError(f"Research run '{run_id}' not found")
        contexts[run_id] = run_context(run)
        if selection == SELECTION_SELECTED:
            rows_by_run[run_id] = read_run_rows(con, run_id, selection, chosen.get(run_id, []), allow_empty=True)
        else:
            rows_by_run[run_id] = read_run_rows(con, run_id, selection, allow_empty=True)
    return build_pool(rows_by_run, selection=selection, run_contexts=contexts, period_policy=policy).resolved()


def pool_from_config(config: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """The pool summary of a stored run, rebuilt from the run's OWN frozen candidates and source (never from current Research state).

    ``None`` for a version-1 run (it has no candidates).
    """
    raw = config.get("candidates")
    if not raw:
        return None
    candidates = [ResearchCandidate.from_payload(item) for item in raw]
    return describe_pool(candidates, CandidateSource.from_payload(config.get("source")))
