"""Nested walk-forward validation, Level A: a bounded, predefined Research -> Automation selection procedure.

The question is not "which strategy was best" but "if this fixed selection procedure had only ever been allowed to use earlier
history, what would it have chosen, and how did that frozen choice do in the next unseen year?"  For each fold:

1. TRAINING (fixed 2R, account starts fitting inside the training segment): rank the manifest's SetupDefinition x RiskPolicy x
   direction arms by one lexicographic rule, drop duplicates, keep at most two.
2. INNER VALIDATION (the next calendar year): rank those candidates under Fixed 2R / Fixed 3R / Managed 3R, keep one.
3. FREEZE the choice and hash everything selection saw.
4. OUTER TEST (the following calendar year): evaluate the frozen deployment once.  Never reconsidered, never replaced.

Selection is structurally unable to see the outer year: every opportunity it requests is bounded by the fold's cutoff in SQL and
re-checked in Python, the outer segment's events are not even replayed until the choice is frozen, and ``selection_digest`` hashes
exactly what selection received.  A mutation test rewrites every outer-year outcome and requires that digest, and the choice, to
stay byte-identical.

Level A does NOT regenerate Research V2's search inside each fold; it evaluates a short list fixed in advance.  It validates a
reduced selection procedure, not the unrestricted Research V2 search (Level B, deferred).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import date
import re
import time
from typing import Any, Callable, Mapping, Sequence

from src.baseline.engine import BaselineCancelled, compact_account_summary
from src.baseline.statistics import distribution
from src.nested_walkforward.books import TradeCache, book_digest
from src.nested_walkforward.folds import (
    FoldSpec,
    Segment,
    build_schedule,
    eligible_test_years,
    segment_starts,
    session_coverage,
    starts_digest,
)
from src.nested_walkforward.manifest import (
    EXIT_ORDER,
    EXIT_POLICIES,
    ID_PREFIX,
    IDENTITY_VERSION_V1_1,
    MAX_FOLDS,
    TRAINING_EXIT,
    WALKFORWARD_VERSION,
    WALKFORWARD_VERSION_V1_1,
    WALKFORWARD_VERSIONS,
    Manifest,
    ManifestError,
    ResolvedCandidate,
    digest,
    reference_manifest,
)
from src.nested_walkforward.selection import ArmMetrics, select_deployment, shortlist
from src.replay.exit_management import MANAGED_EXIT_VERSION
from src.replay.fees import get_fee_profile
from src.research.path_simulator import EVALUATION_WINDOW_DAYS
from src.research.prop_simulator import (
    PROP_SIMULATOR_VERSION,
    STATUS_EXPIRED,
    STATUS_FAILED,
    STATUS_PASSED,
    aggregate_prop_results,
    simulate_prop_evaluation,
)
from src.research.setup_definitions import CATALOG_VERSION, OPPORTUNITY_UNIVERSE_VERSION
from src.research.setup_matches import resolve_setup_matches

MAX_PLANNED_EVALUATIONS = 5_000_000
MAX_EVENTS_PER_FOLD = 100_000

# Memory preflight.  An ESTIMATE for sizing a run, not a measurement of the machine that will run it: the shared replay loads, for every
# (session, instrument) window of the events it replays, each one-minute bar from the first order time to the 16:00 CT boundary (at most
# 450 bars: 08:30-16:00 CT) as Python objects.  The per-bar cost was measured on 2026-10-14 (CPython 3.12.15, pandas 2.3.3, tracemalloc);
# re-measure on the Windows host before trusting the absolute figure.
MAX_BARS_PER_REPLAY_WINDOW = 450
BYTES_PER_BAR_RECORD = 368

STATE_COMPLETE = "COMPLETE"
STATE_NO_SELECTION = "NO_SELECTION"

LIMITATIONS = [
    "Retrospective historical process validation, not a pristine prospective experiment: the study design was created after prior "
    "historical research, the candidate setups come from a registry explored on the full history, later folds reuse earlier years, "
    "account starts overlap, and no new future market data was collected.",
    "Level A evaluates a small predefined candidate universe. It does not regenerate Research V2's search inside each fold and does "
    "not validate the unrestricted Research V2 or the 158,000-deployment Automation search.",
    "Selecting from today's predefined setups is not what a trader would independently have invented in the training years: "
    "retrospective design bias remains even though every feature is point-in-time.",
    "Per-fold account windows overlap and are dependent. No interval here assumes independent starts; counts are descriptive.",
    "Pooled outer-test totals add disjoint calendar years of the frozen choices; they are not one executable sequential account and "
    "never include any candidate that was not selected.",
    "Selection used the authoritative simulator only. Sensitivity scenarios were not used to choose anything; if independent "
    "sensitivity results show the simulator is materially unreliable, treat these results as weak evidence.",
]


class WalkForwardCancelled(BaselineCancelled):
    pass


@dataclass(frozen=True)
class WalkForwardRequest:
    """One study request.  ``walkforward_version`` selects the study IDENTITY contract only (v1 by default; v1.1 is an explicit opt-in): the
    candidates, ranking, replay, accounts and calendar are identical under both, and the version is part of ``request_id`` so a v1 and a v1.1
    request for the same manifest and years are different requests (never deduplicated into each other's job or result)."""

    manifest: Manifest
    test_years: tuple[int, ...]
    walkforward_version: str = WALKFORWARD_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.walkforward_version, str) or self.walkforward_version not in WALKFORWARD_VERSIONS:
            raise ManifestError(f"Unsupported walkforward_version {self.walkforward_version!r}; this server reads {', '.join(WALKFORWARD_VERSIONS)}")
        years = tuple(self.test_years)
        if not years or len(set(years)) != len(years) or any(isinstance(y, bool) or not isinstance(y, int) for y in years):
            raise ManifestError("Name at least one unique integer test year; a full schedule is never started implicitly")
        if len(years) > MAX_FOLDS:
            raise ManifestError(f"At most {MAX_FOLDS} folds per study")
        object.__setattr__(self, "test_years", tuple(sorted(years)))

    def to_dict(self) -> dict[str, Any]:
        return {"walkforward_version": self.walkforward_version, "manifest": self.manifest.to_dict(), "test_years": list(self.test_years)}

    @property
    def request_id(self) -> str:
        try:                                         # semantic: order, names and prose do not matter (no database needed for registry setups)
            basis: Any = self.manifest.canonical()
        except ManifestError:                        # a saved SetupDefinition needs the database: fall back to the normalized spelling
            basis = self.manifest.normalized_dict()
        return ID_PREFIX + digest({"walkforward_version": self.walkforward_version, "manifest": basis, "test_years": list(self.test_years)})[:20]

    @classmethod
    def parse(cls, payload: Any) -> "WalkForwardRequest":
        if not isinstance(payload, Mapping):
            raise ManifestError("The request must be a JSON object")
        extra = sorted(set(payload) - {"manifest", "test_years", "walkforward_version"})
        if extra:
            raise ManifestError(f"Unknown request field(s): {', '.join(extra)}")
        version = payload.get("walkforward_version", WALKFORWARD_VERSION)
        if not isinstance(version, str):
            raise ManifestError("walkforward_version must be a string")
        manifest = Manifest.from_payload(payload["manifest"]) if payload.get("manifest") is not None else reference_manifest()
        years = payload.get("test_years")
        if isinstance(years, str) or not isinstance(years, (list, tuple)):
            raise ManifestError("test_years must be a list of integer years")
        return cls(manifest, tuple(years), version)


# ---------------------------------------------------------------------------------------------------------------------
# Account helpers (all arithmetic is the shared simulator's)
# ---------------------------------------------------------------------------------------------------------------------


def run_accounts(book: Any, starts: Sequence[date], rulebook: Any, policy: Any, fee: Any, one_trade: bool,
                 check: Callable[[], None]) -> list[Any]:
    sizing_cache: dict = {}
    results = []
    for start in starts:
        check()
        results.append(simulate_prop_evaluation(book, start, rulebook, policy, fee, window_days=EVALUATION_WINDOW_DAYS,
                                                one_trade_per_session=one_trade, record_curves=False, _sizing_cache=sizing_cache))
    return results


def tally(results: Sequence[Any]) -> tuple[int, int, int, float]:
    passed = sum(r.outcome == STATUS_PASSED for r in results)
    failed = sum(r.outcome == STATUS_FAILED for r in results)
    expired = sum(r.outcome == STATUS_EXPIRED for r in results)
    mean = sum(r.terminal_pnl for r in results) / len(results) if results else 0.0
    return passed, failed, expired, mean


def full_metrics(results: Sequence[Any], rulebook: Any, policy: Any, support: int, starts: Sequence[date]) -> dict[str, Any]:
    """Outer-test / reference metrics: the shared aggregate plus a compact per-start list (no curves)."""
    if not results:
        return {"evaluations": 0, "support": support, "starts": 0}
    summary = aggregate_prop_results(results, rulebook, policy)
    compact = compact_account_summary(results, summary)
    compact.update(support=support, starts=len(starts),
                   per_start=[{"start": str(r.start_date), "outcome": r.outcome, "ending_pnl": r.terminal_pnl,
                               "trades_taken": r.trades_taken, "max_drawdown": r.max_drawdown_usd} for r in results])
    compact["max_drawdown_p90"] = summary["max_drawdown_usd"]["p90"]
    return compact


PRESENTATION_KEYS = frozenset({"entry", "setup", "risk", "rationale", "name", "label"})


def semantic(value: Any) -> Any:
    """Drop display names and prose, recursively: identity and digests hash what a thing IS, never what it is called."""
    if isinstance(value, dict):
        return {k: semantic(v) for k, v in value.items() if k not in PRESENTATION_KEYS}
    if isinstance(value, (list, tuple)):
        return [semantic(v) for v in value]
    return value


def arm_description(arm: ResolvedCandidate, risk_labels: Mapping[str, str]) -> dict[str, Any]:
    return {**arm.to_dict(), "risk": risk_labels[arm.risk_id]}


# ---------------------------------------------------------------------------------------------------------------------
# Planning: everything knowable without a single replay
# ---------------------------------------------------------------------------------------------------------------------


def validate_request(con: Any, request: WalkForwardRequest) -> list[FoldSpec]:
    """Refuse an unresolvable manifest or an impossible fold before any job starts (one coverage query; nothing is replayed)."""
    request.manifest.resolve(con)
    start, end = session_coverage(con)
    return build_schedule(request.test_years, start, end, request.manifest.selection.min_training_years)


def replay_windows(con: Any, ids: Any) -> int:
    """Distinct (session, instrument) replay windows of these events: the unit the shared replay loads bars for."""
    ordered = sorted(ids)
    if not ordered:
        return 0
    return int(con.execute("SELECT count(*) FROM (SELECT DISTINCT session_date, instrument FROM setups WHERE setup_id IN (SELECT unnest(?)))",
                           [ordered]).fetchone()[0])


def plan_walkforward(con: Any, request: WalkForwardRequest) -> dict[str, Any]:
    """Study size, fold geometry and data availability.  Reads event counts and bar availability; replays nothing, ranks nothing."""
    from src.replay.managed_trades import managed_bars_coverage

    manifest = request.manifest
    arms = manifest.resolve(con)
    definitions = {a.definition.id: a.definition for a in arms}
    cov_start, cov_end = session_coverage(con)
    folds = build_schedule(request.test_years, cov_start, cov_end, manifest.selection.min_training_years)
    rules = manifest.selection
    planned = 0
    fold_rows, all_selection_ids, per_fold_event_counts, training_windows = [], set(), [], []
    for fold in folds:
        cuts = {s.name: session_coverage(con, upto=s.end)[1] for s in fold.segments()}
        starts = {s.name: segment_starts(s, cov_start, cuts[s.name]) for s in fold.segments()}
        counts = {}
        union_selection: set[str] = set()
        union_outer: set[str] = set()
        union_training: set[str] = set()
        for definition in definitions.values():
            per = {}
            for segment in fold.segments():
                ids = resolve_setup_matches(con, definition, period=(segment.start, segment.end)).opportunity_ids
                per[segment.name] = len(ids)
                if segment.name == "outer":
                    union_outer.update(ids)
                else:
                    union_selection.update(ids)
                if segment.name == "training":
                    union_training.update(ids)
            counts[definition.id] = per
        outer_counts = {d: c["outer"] for d, c in counts.items()}
        selection_counts = {d: {k: v for k, v in c.items() if k != "outer"} for d, c in counts.items()}
        coverage = managed_bars_coverage(con, sorted(union_selection | union_outer), manifest.execution.resolution)
        evaluations = (len(arms) * len(starts["training"]) + rules.shortlist_size * len(EXIT_ORDER) * len(starts["inner"])
                       + (2 if manifest.reference else 1) * len(starts["outer"]))
        planned += evaluations
        all_selection_ids |= union_selection | union_outer
        windows_fold = replay_windows(con, union_selection | union_outer)
        windows_training = replay_windows(con, union_training)
        training_windows.append(windows_training)
        per_fold_event_counts.append(len(union_selection | union_outer))
        fold_rows.append({
            **fold.to_dict(),
            "starts": {name: {"count": len(v), "sha256": starts_digest(v)} for name, v in starts.items()},
            "starts_meet_floor": {name: len(v) >= rules.min_starts for name, v in starts.items() if name != "outer"},
            "matched_opportunities_selection_segments": selection_counts,
            "matched_opportunities_outer_all_candidates": sum(outer_counts.values()),
            "events_needing_bars": len(union_selection | union_outer),
            "replay_windows": windows_fold, "training_replay_windows": windows_training,
            "replay_coverage": {"available": coverage.get("available"), "reason": coverage.get("reason"),
                                "requested": coverage["requested"], "without_bars": coverage["without_bars"],
                                "without_bars_sample": coverage["without_bars_sample"]},
            "planned_account_evaluations": evaluations})
    distinct = len(all_selection_ids)
    distinct_windows = replay_windows(con, all_selection_ids)
    summed = sum(per_fold_event_counts)
    category = ("small" if planned <= 200_000 and distinct <= 5_000 else
                "moderate" if planned <= 1_500_000 and distinct <= 25_000 else "large")
    return {
        "walkforward_version": request.walkforward_version, "manifest_id": manifest.manifest_id(con), "manifest": manifest.to_dict(),
        "coverage": {"start": str(cov_start), "end": str(cov_end), "eligible_test_years": eligible_test_years(cov_start, cov_end, rules.min_training_years)},
        "folds": fold_rows,
        "size": {"folds": len(folds), "candidate_arms": len(arms), "inner_deployments_per_fold": rules.shortlist_size * len(EXIT_ORDER),
                 "planned_account_evaluations": planned, "limit": MAX_PLANNED_EVALUATIONS,
                 "distinct_events_replayed_at_most": distinct, "event_fold_requests": summed,
                 "duplicate_event_work_avoided_by_cache": summed - distinct, "workload": category,
                 "replay_windows_at_most": distinct_windows, "bar_rows_upper_bound": distinct_windows * MAX_BARS_PER_REPLAY_WINDOW,
                 "peak_bar_memory_mib_upper_bound": round(max(training_windows, default=0) * MAX_BARS_PER_REPLAY_WINDOW * BYTES_PER_BAR_RECORD / 2 ** 20, 1),
                 "memory_basis": f"largest single cold training request: windows x {MAX_BARS_PER_REPLAY_WINDOW} bars x {BYTES_PER_BAR_RECORD} bytes per bar object "
                                 "(an estimate measured on another machine; one replay source is alive at a time)",
                 "replay_layers_per_event": "Fixed 2R x 2 directions in training; Fixed 3R and Managed 3R only for shortlisted candidates",
                 "memory": "market outcomes only (one compact record per event, direction and exit policy); no account curves"},
        "coverage_complete": all(row["replay_coverage"]["without_bars"] == 0 and row["replay_coverage"]["available"] for row in fold_rows),
        "limitations": LIMITATIONS,
    }


# ---------------------------------------------------------------------------------------------------------------------
# Study identity
# ---------------------------------------------------------------------------------------------------------------------

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _is_fingerprint(value: Any) -> bool:
    return isinstance(value, str) and _HEX64.match(value) is not None


def study_identity(version: str, *, test_years: Sequence[int], manifest: Mapping[str, Any], manifest_id: str, folds: Sequence[Mapping[str, Any]],
                   versions: Mapping[str, Any]) -> dict[str, Any]:
    """The block whose digest is ``study_id``.  Pure: it reads fold records and nothing else (no clock, no telemetry, no mutable state).

    ``nested-walkforward-v1``   per fold: fold_id, selection_digest, the frozen deployment's outer book (``test_fingerprint``) and the start summaries.
                                Exactly the historical block: every existing v1 ``study_id`` is reproduced bit for bit.
    ``nested-walkforward-v1.1`` the same, plus per fold the reference arm's outer book (``reference_fingerprint``) and a top-level ``identity_version``
                                marker.  The ``versions.walkforward`` entry differs too, so a v1 and a v1.1 block can never hash alike.
    v1.1 refuses to mint an identity from a record whose fingerprints are missing or malformed.
    """
    if version not in WALKFORWARD_VERSIONS:
        raise ManifestError(f"Unsupported walkforward_version {version!r}")
    rows = []
    for fold in folds:
        row = {"fold_id": fold["fold_id"], "selection_digest": fold["selection_digest"], "test_fingerprint": fold["outer"].get("test_fingerprint"),
               "starts": fold["starts"]}
        if version == WALKFORWARD_VERSION_V1_1:
            row["reference_fingerprint"] = fold["outer"].get("reference_fingerprint")
            has_reference = manifest.get("reference") is not None
            if has_reference != _is_fingerprint(row["reference_fingerprint"]) or (not has_reference and row["reference_fingerprint"] is not None):
                raise ManifestError(f"fold {fold['fold_id']}: a {version} identity needs a 64-hex reference_fingerprint exactly when the manifest names a reference arm")
            complete = fold.get("state") == STATE_COMPLETE
            if complete != _is_fingerprint(row["test_fingerprint"]) or (not complete and row["test_fingerprint"] is not None):
                raise ManifestError(f"fold {fold['fold_id']}: a {version} identity needs a 64-hex test_fingerprint exactly when the fold is {STATE_COMPLETE}")
        rows.append(row)
    identity = {"test_years": list(test_years), "manifest": manifest, "manifest_id": manifest_id, "folds": rows, "versions": dict(versions)}
    if version == WALKFORWARD_VERSION_V1_1:
        identity["identity_version"] = IDENTITY_VERSION_V1_1
    return identity


def study_id_of(identity: Mapping[str, Any]) -> str:
    return ID_PREFIX + digest(identity)[:20]


# ---------------------------------------------------------------------------------------------------------------------
# The study
# ---------------------------------------------------------------------------------------------------------------------


def _bounded(ids_with_dates: Any, segment: Segment, cutoff: date) -> list[str]:
    """Opportunity ids of ``segment``; asserts nothing after ``cutoff`` (and nothing outside the segment) reached selection."""
    out = []
    for item in ids_with_dates:
        if not segment.contains(item.session_date) or item.session_date > cutoff:
            raise AssertionError(f"opportunity {item.opportunity_id} dated {item.session_date} is outside {segment.name} {segment.to_dict()}")
        out.append(item.opportunity_id)
    return out


def run_walkforward(con: Any, request: WalkForwardRequest, *, progress: Any = None, cancel: Any = None) -> dict[str, Any]:
    if not isinstance(request, WalkForwardRequest):
        raise ValueError("The nested walk-forward requires a WalkForwardRequest")
    began = time.perf_counter()

    def check() -> None:
        if cancel and cancel():
            raise WalkForwardCancelled("Nested walk-forward cancelled")

    def report(message: str, pct: float) -> None:
        check()
        if progress:
            progress(message, pct)

    manifest = request.manifest
    rules = manifest.selection
    report("Resolve the frozen candidate manifest", 1)
    arms = manifest.resolve(con)
    manifest_id = manifest.manifest_id(con)
    arm_by_key = {a.key: a for a in arms}
    definitions = {a.definition.id: a.definition for a in arms}
    risk_definitions = {entry.definition().id: entry.definition() for entry in manifest.risk_policies}
    risk_labels = {rid: d.describe() for rid, d in risk_definitions.items()}
    risk_runtime = {rid: d.runtime() for rid, d in risk_definitions.items()}
    rulebook, fee, one_trade = manifest.account.rulebook(), get_fee_profile(manifest.execution.fee_profile), manifest.account.one_trade_per_session
    cov_start, cov_end = session_coverage(con)
    folds = build_schedule(request.test_years, cov_start, cov_end, rules.min_training_years)
    cache = TradeCache(manifest.execution)
    planned = plan_walkforward(con, request)
    if planned["size"]["planned_account_evaluations"] > MAX_PLANNED_EVALUATIONS:
        raise ValueError(f"Study requires {planned['size']['planned_account_evaluations']:,} account evaluations; limit is "
                         f"{MAX_PLANNED_EVALUATIONS:,}. Run fewer folds first")
    if not planned["coverage_complete"]:
        bad = [(f["test_year"], f["replay_coverage"]) for f in planned["folds"] if f["replay_coverage"]["without_bars"] or not f["replay_coverage"]["available"]]
        raise ValueError(f"Canonical bars are missing for events the folds need: {bad}. Validate coverage on Windows; nothing is built or substituted")

    matched_cache: dict[tuple[str, str], list[str]] = {}

    def matched(definition_id: str, segment: Segment, cutoff: date) -> list[str]:
        key = (definition_id, segment.start.isoformat() + segment.end.isoformat())
        if key not in matched_cache:
            found = resolve_setup_matches(con, definitions[definition_id], period=(segment.start, segment.end))
            matched_cache[key] = _bounded(found.opportunities, segment, cutoff)
        return matched_cache[key]

    fold_records: list[dict[str, Any]] = []
    total_folds = len(folds)

    for index, fold in enumerate(folds):
        base = 3 + 94 * index / total_folds
        span = 94 / total_folds
        label = f"Fold {index + 1}/{total_folds} (test {fold.test_year})"
        cutoff = fold.selection_cutoff
        report(f"{label}: coverage and account starts", base)
        cuts = {s.name: session_coverage(con, upto=s.end)[1] for s in fold.segments()}
        starts = {s.name: segment_starts(s, cov_start, cuts[s.name]) for s in fold.segments()}
        record: dict[str, Any] = {**fold.to_dict(), "starts": {k: {"count": len(v), "sha256": starts_digest(v)} for k, v in starts.items()},
                                  "warnings": []}
        defs_in_use = sorted(definitions)

        # ---- 1. training: Research-style candidate selection (nothing dated after the training segment is requested) ----
        train_ids = {d: matched(d, fold.training, cutoff) for d in defs_in_use}
        train_union = sorted({i for ids in train_ids.values() for i in ids})
        if len(train_union) > MAX_EVENTS_PER_FOLD:
            raise ValueError(f"{label} needs {len(train_union):,} events; limit is {MAX_EVENTS_PER_FOLD:,}")
        training_arms: list[ArmMetrics] = []
        training_inputs: dict[str, str] = {}
        if len(starts["training"]) >= rules.min_starts:
            for direction in manifest.directions:
                report(f"{label}: replay training opportunities ({direction}, {TRAINING_EXIT})", base + span * 0.05)
                master = cache.book(con, train_union, direction, TRAINING_EXIT, check=check)
                training_inputs[f"{direction}/{TRAINING_EXIT}"] = book_digest(master)
            for number, arm in enumerate(arms):
                report(f"{label}: training arm {number + 1}/{len(arms)}", base + span * (0.10 + 0.35 * number / len(arms)))
                ids = train_ids[arm.definition.id]
                book = cache.book(con, ids, arm.direction, TRAINING_EXIT, check=check)
                results = run_accounts(book, starts["training"], rulebook, risk_runtime[arm.risk_id], fee, one_trade, check)
                passed, failed, expired, mean = tally(results)
                training_arms.append(ArmMetrics(arm.key, arm.definition.id, arm.risk_id, arm.direction, len(ids), len(results), passed,
                                                failed, expired, mean, TRAINING_EXIT, digest(sorted(ids))))
        else:
            record["warnings"].append(f"training segment has {len(starts['training'])} eligible account starts; floor is {rules.min_starts}")
        stage1 = shortlist(training_arms, size=rules.shortlist_size, min_support=rules.min_training_support, min_starts=rules.min_starts)
        stage1["arms"] = [{**row, **arm_description(arm_by_key[row["candidate_key"]], risk_labels)} for row in stage1["arms"]]
        record["training"] = {"segment": fold.training.to_dict(), "exit_policy": TRAINING_EXIT, "arms_evaluated": len(training_arms),
                              "events_requested": len(train_union), **stage1}

        # ---- 2. inner validation: deployment (exit policy) selection among the shortlist ------------------------------
        inner_metrics: list[ArmMetrics] = []
        inner_inputs: dict[str, str] = {}
        if stage1["shortlist"] and len(starts["inner"]) >= rules.min_starts:
            for rank, key in enumerate(stage1["shortlist"], 1):
                arm = arm_by_key[key]
                ids = matched(arm.definition.id, fold.inner, cutoff)
                for exit_name in EXIT_ORDER:
                    report(f"{label}: inner validation {key} / {exit_name}", base + span * 0.50)
                    book = cache.book(con, ids, arm.direction, exit_name, check=check)
                    inner_inputs[f"{key}/{exit_name}"] = book_digest(book)
                    results = run_accounts(book, starts["inner"], rulebook, risk_runtime[arm.risk_id], fee, one_trade, check)
                    passed, failed, expired, mean = tally(results)
                    inner_metrics.append(ArmMetrics(key, arm.definition.id, arm.risk_id, arm.direction, len(ids), len(results), passed,
                                                    failed, expired, mean, exit_name, digest(sorted(ids)), training_rank=rank))
        elif stage1["shortlist"]:
            record["warnings"].append(f"inner segment has {len(starts['inner'])} eligible account starts; floor is {rules.min_starts}")
        stage2 = select_deployment(inner_metrics, min_support=rules.min_inner_support, min_starts=rules.min_starts)
        stage2["deployments"] = [{**row, **arm_description(arm_by_key[row["candidate_key"]], risk_labels)} for row in stage2["deployments"]]
        record["inner"] = {"segment": fold.inner.to_dict(), **stage2}

        # ---- 3. freeze (and hash everything selection saw) --------------------------------------------------------------
        selected = stage2["selected"]
        frozen = None
        if selected is not None:
            arm = arm_by_key[selected["candidate_key"]]
            target, management = EXIT_POLICIES[selected["exit_policy"]]
            frozen = {**arm_description(arm, risk_labels), "exit_policy": selected["exit_policy"], "target_r": target,
                      "management": management.canonical(), "account": manifest.account.to_dict(),
                      "execution": manifest.execution.to_dict(), "selection_rule": rules.to_dict(), "manifest_id": manifest_id,
                      "setup_predicates": [p.canonical() for p in arm.definition.predicates]}
        record["frozen"] = frozen
        selection_view = {"training_segment": fold.training.to_dict(), "inner_segment": fold.inner.to_dict(),
                          "starts": {k: record["starts"][k] for k in ("training", "inner")}, "training": record["training"],
                          "inner": record["inner"], "frozen": frozen, "manifest_id": manifest_id}
        record["selection_inputs"] = {"training_books": training_inputs, "inner_books": inner_inputs,
                                      "membership": {d: digest(sorted(ids)) for d, ids in train_ids.items()}}
        record["selection_digest"] = digest(semantic({**selection_view, "inputs": record["selection_inputs"]}))
        if frozen is None:
            if len(starts["training"]) < rules.min_starts:
                reason = f"the training segment has fewer than {rules.min_starts} eligible account starts"
            elif not stage1["shortlist"]:
                reason = "no training arm met the support floors"
            elif len(starts["inner"]) < rules.min_starts:
                reason = f"the inner-validation segment has fewer than {rules.min_starts} eligible account starts"
            else:
                reason = "no inner-validation deployment met the support floors"
            record.update(state=STATE_NO_SELECTION, no_selection_reason=reason)
        else:
            record["state"] = STATE_COMPLETE

        # ---- 4. outer test: evaluated once, after the freeze -------------------------------------------------------------
        report(f"{label}: outer test {fold.test_year}", base + span * 0.75)
        outer: dict[str, Any] = {"segment": fold.outer.to_dict(), "starts": record["starts"]["outer"]}
        if frozen is not None:
            arm = arm_by_key[frozen["candidate_key"]]
            ids = matched(arm.definition.id, fold.outer, fold.outer.end)
            book = cache.book(con, ids, arm.direction, frozen["exit_policy"], check=check)
            results = run_accounts(book, starts["outer"], rulebook, risk_runtime[arm.risk_id], fee, one_trade, check)
            outer["test"] = full_metrics(results, rulebook, risk_runtime[arm.risk_id], len(ids), starts["outer"])
            outer["test_fingerprint"] = book_digest(book)
        if manifest.reference is not None:
            ref = manifest.reference
            ref_arm = next(a for a in arms if a.entry_key == ref.candidate and a.risk_index == ref.risk_index and a.direction == ref.direction)
            ids = matched(ref_arm.definition.id, fold.outer, fold.outer.end)
            book = cache.book(con, ids, ref.direction, ref.exit, check=check)
            results = run_accounts(book, starts["outer"], rulebook, risk_runtime[ref_arm.risk_id], fee, one_trade, check)
            outer["reference"] = {**arm_description(ref_arm, risk_labels), "exit_policy": ref.exit,
                                  **full_metrics(results, rulebook, risk_runtime[ref_arm.risk_id], len(ids), starts["outer"])}
            # Exported for auditors and for exact-reproducibility comparisons.  NOT part of the study identity: nested-walkforward-v1 identities
            # cover only the frozen deployment's outer book (a versioned change would be needed to fold this in).
            outer["reference_fingerprint"] = book_digest(book)
        record["outer"] = outer
        fold_records.append(record)

    report("Aggregate the actually selected folds", 98)
    aggregate = aggregate_folds(fold_records, manifest)
    identity = study_identity(request.walkforward_version, test_years=request.test_years, manifest=manifest.canonical(con), manifest_id=manifest_id,
                              folds=fold_records,
                              versions={"walkforward": request.walkforward_version, "prop_simulator": PROP_SIMULATOR_VERSION,
                                        "managed_exit": MANAGED_EXIT_VERSION, "catalog": CATALOG_VERSION, "universe": OPPORTUNITY_UNIVERSE_VERSION,
                                        "window_days": EVALUATION_WINDOW_DAYS, "entry_convention": "v1-first-eligible-open-reference-mirror"})
    check()
    return {"study_id": study_id_of(identity), "request_id": request.request_id, "request": request.to_dict(),
            "identity": identity, "manifest": {**manifest.to_dict(), "manifest_id": manifest_id, "arms": [arm_description(a, risk_labels) for a in arms]},
            "folds": fold_records, "aggregate": aggregate, "plan": planned, "cache": cache.stats(), "limitations": LIMITATIONS,
            "notices": ["Retrospective historical process validation; see limitations.",
                        "One result per process, replaced by the next study and lost on restart. Export JSON to retain the report."],
            "runtime_seconds": time.perf_counter() - began}


# ---------------------------------------------------------------------------------------------------------------------
# Across folds
# ---------------------------------------------------------------------------------------------------------------------


def _pooled(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    evaluations = sum(r["evaluations"] for r in rows)
    counts = {name: sum(r["counts"][name] for r in rows) for name in (STATUS_PASSED, STATUS_FAILED, STATUS_EXPIRED)}
    return {"folds": len(rows), "evaluations": evaluations, "counts": counts,
            "pass_pct": None if not evaluations else 100.0 * counts[STATUS_PASSED] / evaluations,
            "fail_pct": None if not evaluations else 100.0 * counts[STATUS_FAILED] / evaluations,
            "expire_pct": None if not evaluations else 100.0 * counts[STATUS_EXPIRED] / evaluations,
            "mean_ending_pnl_weighted": None if not evaluations else sum(r["mean_ending_pnl"] * r["evaluations"] for r in rows) / evaluations,
            "trades_taken": sum(r["trades_taken"] for r in rows),
            "per_fold_pass_pct": [r["pass_pct"] for r in rows],
            "per_fold_pass_pct_distribution": distribution([r["pass_pct"] for r in rows])}


def aggregate_folds(folds: Sequence[Mapping[str, Any]], manifest: Manifest) -> dict[str, Any]:
    """Across-fold facts about the ACTUALLY selected strategies; nothing from an unselected candidate is added in."""
    complete = [f for f in folds if f["state"] == STATE_COMPLETE]
    selected_rows = [f["outer"]["test"] for f in complete if f["outer"].get("test", {}).get("evaluations")]
    reference_rows = [f["outer"]["reference"] for f in folds if f["outer"].get("reference", {}).get("evaluations")]
    frozen = [f["frozen"] for f in complete]
    pooled = _pooled(selected_rows) if selected_rows else None
    reference = _pooled(reference_rows) if reference_rows else None
    both = [f for f in complete if f["outer"].get("test", {}).get("evaluations") and f["outer"].get("reference", {}).get("evaluations")]
    return {
        "folds": len(folds), "completed_folds": len(complete), "no_selection_folds": [f["test_year"] for f in folds if f["state"] == STATE_NO_SELECTION],
        "no_selection_reasons": {str(f["test_year"]): f["no_selection_reason"] for f in folds if f["state"] == STATE_NO_SELECTION},
        "exit_policy_frequency": dict(Counter(x["exit_policy"] for x in frozen)),
        "candidate_recurrence": dict(Counter(x["setup_definition_id"] for x in frozen)),
        "risk_policy_frequency": dict(Counter(x["risk_policy_id"] for x in frozen)),
        "direction_frequency": dict(Counter(x["direction"] for x in frozen)),
        "same_deployment_as_previous_fold": sum(1 for a, b in zip(complete, complete[1:])
                                                if (a["frozen"]["candidate_key"], a["frozen"]["exit_policy"]) == (b["frozen"]["candidate_key"], b["frozen"]["exit_policy"])),
        "selected_pooled_outer": pooled, "reference_pooled_outer": reference,
        "selected_minus_reference_pp_on_folds_with_both": None if not both else (
            _pooled([f["outer"]["test"] for f in both])["pass_pct"] - _pooled([f["outer"]["reference"] for f in both])["pass_pct"]),
        "by_year": [{"test_year": f["test_year"], "state": f["state"],
                     "selected": None if f["frozen"] is None else {k: f["frozen"][k] for k in ("setup", "risk", "direction", "exit_policy")},
                     "outer_pass_pct": (f["outer"].get("test") or {}).get("pass_pct"),
                     "reference_pass_pct": (f["outer"].get("reference") or {}).get("pass_pct")} for f in folds],
        "interpretation": "Descriptive only. Starts inside a year overlap; pooled counts add disjoint test years of the frozen choices and "
                          "are neither independent histories nor an executable sequential account.",
    }
