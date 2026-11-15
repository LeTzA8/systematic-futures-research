"""Simulator Sensitivity Study (``simulator-sensitivity-v1``): does an unknowable intrabar order change the conclusion?

One frozen Automation result, the controlled A/B/C exit policies of the Exit Policy Diagnostic (Fixed 2R, Fixed 3R, Managed 3R),
Original / Reverse / paired fair-random directions, Discovery and Confirmation, each read under three scenarios (S0 the
authoritative simulator, S1 adverse and S2 favourable resolution of ambiguous bars).  The strategy, data, risk policy, fees,
slippage, rulebook, starts and random assignments are identical in every scenario; only the booking of the ambiguous bars
differs.

Everything stateful is recomputed per scenario by the ONE shared account simulator: a trade booked differently changes the
balance, hence later position sizes, the trailing threshold, daily-loss lockouts, minimum-day counts, pass / fail and which later
trades are still taken.  Market outcomes are cached per immutable (scenario, policy, direction); account states never are.

Nothing here searches, ranks scenarios by their pass rates, or selects a favourable model.  Scenarios describe uncertainty.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import time
from typing import Any

from src.automation.engine import resolve_definition
from src.baseline.config import BaselineRequest, digest, random_side
from src.baseline.engine import (
    BaselineCancelled,
    compact_account_summary,
    freeze_starts,
    frozen_opportunity_ids,
    frozen_rulebook,
    load_replay_source,
    resolve_source,
    selected_book,
    source_contract,
)
from src.baseline.exit_diagnostic import diagnostic_policies, paired_effects
from src.baseline.statistics import compare, distribution
from src.perf import modes
from src.perf.accounts import AccountEvaluator
from src.perf.telemetry import StudyTelemetry
from src.replay.exit_management import MANAGED_EXIT_VERSION
from src.replay.fees import get_fee_profile
from src.research.path_simulator import EVALUATION_WINDOW_DAYS
from src.research.prop_simulator import (
    PROP_SIMULATOR_VERSION,
    aggregate_prop_results,
    load_replayed_prop_trades,
    simulate_prop_evaluation,
    trade_book_mix,
)
from src.research.risk_policies import RiskPolicyDefinition
from src.research.setup_definitions import CATALOG_VERSION, OPPORTUNITY_UNIVERSE_VERSION
from src.sensitivity.intrabar import SEQUENCES_VERSION
from src.sensitivity.scenarios import (
    ALTERNATIVES,
    ID_PREFIX,
    QUALIFICATION,
    S0,
    SCENARIOS,
    SENSITIVITY_VERSION,
)
from src.sensitivity.source import ScenarioReplaySource

# Three scenarios of the designated 1,000-trial diagnostic (12,390,732 evaluations each) fit.
MAX_SENSITIVITY_EVALUATIONS = 40_000_000
BASE = S0.id

NOTICES = [
    "Scenario sensitivity, not confidence intervals and not guaranteed bounds: account outcomes are stateful, so a better or worse single-trade booking does not guarantee a better or worse account.",
    "S1 and S2 differ from S0 only on bars the authoritative walker books AMBIGUOUS. The strategy, data, fills, fees, slippage, sizing, rulebook, starts and random assignments are identical in every scenario.",
    "The export's determinate count means the two canonical monotone sequences agree. Gap-open constraints can force an outcome, but canonical agreement does not exclude other OHLC-consistent oscillations, especially around break-even activation.",
    "Break-even may take effect the moment its arm level is touched (the reading behind the authoritative arming-bar rules); trailing and profit-lock stops are never active inside the bar that calculated them.",
    "NO_EXIT is unchanged in every scenario. Its exposure is audited, not re-booked: the existing order-time settlement is not an executable liquidation and no replacement policy has been validated.",
    "This deployment was selected using historical optimization; comparisons are conditional on it. Confirmation was examined during prior research. Overlapping starts share history.",
    "Account-taken exposure and the resolution-versus-propagation split are measured on the deterministic Original and Reverse arms; random arms report affected / unchanged / status-changed accounts against S0.",
    "One result per process, replaced by the next study and lost on restart. Export JSON to retain the report.",
]


@dataclass(frozen=True)
class SensitivityRequest(BaselineRequest):
    """Seed and trial count only; the source, policies and scenarios are frozen by the study version."""

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "sensitivity_version": SENSITIVITY_VERSION}

    @property
    def request_id(self) -> str:
        return ID_PREFIX + digest(self.to_dict())[:20]


def planned_evaluations(starts: dict[str, Any], policies: int, trials: int) -> int:
    """Account evaluations the study will run: every start, policy and scenario, Original + Reverse + each random trial."""
    return sum(len(v) for v in starts.values()) * policies * len(SCENARIOS) * (2 + trials)


def account_signature(result: Any) -> tuple:
    """What makes two account results the same account path for sensitivity purposes."""
    return (result.outcome, round(result.terminal_balance, 2), result.trades_taken, result.trades_settled,
            None if result.outcome_session is None else str(result.outcome_session))


def compare_accounts(base: list[Any], alt: list[Any]) -> dict[str, Any]:
    """Account-by-account comparison of the same starts under two scenarios (no field is imputed or reused)."""
    if len(base) != len(alt):
        raise ValueError("Scenario comparison needs the same starts")
    affected = status_changed = 0
    transitions: Counter[str] = Counter()
    for a, b in zip(base, alt):
        if account_signature(a) != account_signature(b):
            affected += 1
        if a.outcome != b.outcome:
            status_changed += 1
            transitions[f"{a.outcome}->{b.outcome}"] += 1
    return {"accounts": len(base), "affected": affected, "status_changed": status_changed,
            "unchanged": len(base) - affected, "transitions": dict(sorted(transitions.items()))}


def merge_counts(into: dict[str, Any], part: dict[str, Any]) -> None:
    for key in ("accounts", "affected", "status_changed", "unchanged"):
        into[key] = into.get(key, 0) + part[key]
    transitions = Counter(into.get("transitions", {}))
    transitions.update(part["transitions"])
    into["transitions"] = dict(sorted(transitions.items()))


def deterministic_trace(result: Any, outcome_by_id: dict[str, str]) -> dict[str, Any]:
    """Compact, record-free view of one deterministic account for exposure and propagation analysis."""
    taken = tuple((r.setup_id, r.contracts) for r in result.records if r.trade_number is not None)
    return {"signature": account_signature(result), "taken": taken,
            "ambiguous": sum(outcome_by_id.get(sid) == "AMBIGUOUS" for sid, _ in taken),
            "no_exit": sum(outcome_by_id.get(sid) == "NO_EXIT" for sid, _ in taken)}


def exposure(traces: list[dict[str, Any]], results: list[Any]) -> dict[str, Any]:
    """Accounts whose TAKEN trades include an unresolved outcome (a count of accounts, not of trades)."""
    amb = [t["ambiguous"] > 0 for t in traces]
    nex = [t["no_exit"] > 0 for t in traces]
    either = [a or n for a, n in zip(amb, nex)]
    return {"accounts": len(traces), "with_ambiguous": sum(amb), "with_no_exit": sum(nex), "with_either": sum(either),
            "passing_with_either": sum(1 for e, r in zip(either, results) if e and r.outcome == "PASSED"),
            "ambiguous_trades_taken": sum(t["ambiguous"] for t in traces),
            "no_exit_trades_taken": sum(t["no_exit"] for t in traces)}


def classify_changes(base: list[dict[str, Any]], alt: list[dict[str, Any]], changed_ids: set[str]) -> dict[str, Any]:
    """Why did an account differ?  ``resolution_only``: the same trades were taken at the same size and the only difference is
    the booked outcome of a trade whose booking changed.  ``propagated``: the account's own state moved (a trade taken or skipped
    differently, or sized differently), so the change reached beyond the trades whose booking changed."""
    resolution_only = propagated = no_changed_trade_in_path = 0
    for a, b in zip(base, alt):
        if a["signature"] == b["signature"]:
            continue
        if a["taken"] == b["taken"]:
            if any(sid in changed_ids for sid, _ in a["taken"]):
                resolution_only += 1
            else:
                no_changed_trade_in_path += 1       # an invariant breach: a path moved without a trade that changed
        else:
            propagated += 1
    return {"affected": resolution_only + propagated + no_changed_trade_in_path, "resolution_only": resolution_only,
            "propagated": propagated, "unexplained": no_changed_trade_in_path}


def trade_signature(trade: Any) -> tuple:
    return (trade.outcome_gross, trade.gross_r, trade.outcome_slipped, trade.fill_price, trade.exit_price,
            None if trade.exit_ts is None else str(trade.exit_ts), str(trade.exit_session))


def changed_trade_ids(base_book: Any, alt_book: Any) -> set[str]:
    base = {t.setup_id: trade_signature(t) for t in base_book.trades}
    alt = {t.setup_id: trade_signature(t) for t in alt_book.trades}
    return {sid for sid in base.keys() | alt.keys() if base.get(sid) != alt.get(sid)}


def sign_counts(values: list[float]) -> dict[str, int]:
    return {"positive": sum(v > 0 for v in values), "zero": sum(v == 0 for v in values), "negative": sum(v < 0 for v in values)}


def ranking(left: float, right: float) -> str:
    return "tie" if left == right else ("left" if left > right else "right")


def robustness_summary(period: dict[str, Any], scenarios=SCENARIOS) -> dict[str, Any]:
    """Facts that answer: does the Managed-3R-versus-Fixed-3R conclusion move with the scenario?  No verdict is computed."""
    out: dict[str, Any] = {"management_difference_pp": {}, "ranking": {}, "sign_changed_vs_S0": {}, "ranking_changed_vs_S0": {}}
    base_diff: dict[str, float] = {}
    base_rank: dict[str, str] = {}
    for scenario in scenarios:
        effect = period["scenarios"][scenario.id]["paired_policy_effects"]["management"]
        diffs = {"original": effect["original"], "reverse": effect["reverse"],
                 "random_median": effect["random_distribution_pp"]["median"]}
        negative = sign_counts(effect["trial_differences_pp"])["negative"]
        out["management_difference_pp"][scenario.id] = {**diffs, "random_negative_trials": negative,
                                                       "random_trials": len(effect["trial_differences_pp"])}
        rank = {k: ("fixed_3r" if v < 0 else "managed_3r" if v > 0 else "tie") for k, v in diffs.items()}
        out["ranking"][scenario.id] = rank
        if scenario.id == BASE:
            base_diff, base_rank = diffs, rank
    for scenario in scenarios:
        if scenario.id == BASE:
            continue
        diffs = out["management_difference_pp"][scenario.id]
        out["sign_changed_vs_S0"][scenario.id] = {
            k: (diffs[k] > 0) != (base_diff[k] > 0) or (diffs[k] == 0) != (base_diff[k] == 0) for k in base_diff}
        out["ranking_changed_vs_S0"][scenario.id] = {k: out["ranking"][scenario.id][k] != base_rank[k] for k in base_rank}
    return out


def run_sensitivity(con: Any, request: SensitivityRequest, *, progress: Any = None, cancel: Any = None) -> dict[str, Any]:
    if not isinstance(request, SensitivityRequest):
        raise ValueError("The sensitivity study requires a separately versioned SensitivityRequest")
    return _run_study(con, request, progress=progress, cancel=cancel)


def _run_study(con: Any, request: BaselineRequest, *, progress=None, cancel=None, next_bar_be=False):
    # Local study definitions: legacy version, scenarios and identity remain exactly as before.
    scenarios = SCENARIOS
    alternatives = ALTERNATIVES
    study_version = SENSITIVITY_VERSION
    id_prefix = ID_PREFIX
    qualification = QUALIFICATION
    notices = NOTICES
    if next_bar_be:
        from src.sensitivity.next_bar_be import S3, VERSION, QUALIFICATION as qualification, NOTICES as notices, ImmutableOutcomeBook
        scenarios, alternatives = (S0, S3), ("S3",)
        study_version, id_prefix = VERSION, "NBBE-"
    began = time.perf_counter()
    perf_settings = modes.current()
    telemetry = StudyTelemetry(perf_settings) if perf_settings.fast else None

    def check() -> None:
        if cancel and cancel():
            raise BaselineCancelled("Sensitivity study cancelled")

    def report(message: str, pct: float) -> None:
        check()
        if progress:
            progress(message, pct)

    report("Resolve exact frozen Automation result", 1)
    run, row, spec = resolve_source(con, request.run_id, request.result_id)
    contract = source_contract(run, row)
    if digest(contract) != request.source_digest:
        raise ValueError("Exact source configuration changed after request creation")
    definition = resolve_definition(con, spec.setup_definition_id, spec.predicate_ids)
    starts, bounds = freeze_starts(con, spec, run)
    policies = diagnostic_policies(spec)                  # refuses any source that is not exactly the stored Managed 3R
    total = (sum(len(v) for v in starts.values()) * 4 * (2 + request.trials) if next_bar_be
             else planned_evaluations(starts, len(policies), request.trials))
    if total > MAX_SENSITIVITY_EVALUATIONS:
        raise ValueError(f"Study requires {total:,} account evaluations; limit is {MAX_SENSITIVITY_EVALUATIONS:,}. "
                         "Benchmark smaller trial counts on Windows first")
    report("Resolve full pre-account eligible opportunity universe", 3)
    ids = frozen_opportunity_ids(con, definition, starts)
    report("Validate and batch-load canonical bars for both sides", 5)
    shared, fingerprint, canonical_sides = load_replay_source(con, ids, spec, check)
    rulebook = frozen_rulebook(spec)
    risk = spec.risk_policy
    runtime_policy = RiskPolicyDefinition.build(name="Frozen sensitivity risk", type=risk["type"], parameters=risk["parameters"]).runtime()
    fee = get_fee_profile(spec.execution["fee_profile"])

    # --- market books: one per (scenario, policy, direction), prepared once, never per trial ---------------------------
    sources = {s.id: ScenarioReplaySource(shared, s) for s in scenarios}
    books: dict[str, dict[str, dict[str, Any]]] = {s.id: {} for s in scenarios}
    quality: dict[str, dict[str, dict[str, Any]]] = {s.id: {} for s in scenarios}
    cache: dict[str, Any] = {}
    steps = 8 if next_bar_be else len(scenarios) * len(policies) * 2
    step = 0
    for scenario in scenarios:
        for name, (target, management) in policies.items():
            books[scenario.id][name], quality[scenario.id][name] = {}, {}
            if next_bar_be and scenario.id != BASE and name != "managed_3r":
                books[scenario.id][name] = books[BASE][name]
                quality[scenario.id][name] = quality[BASE][name]
                continue
            for direction in ("original", "reverse"):
                report(f"Prepare {scenario.id} / {name} / {direction} replay", 8 + 14 * step / steps)
                step += 1
                key = digest({"data": fingerprint, "scenario": scenario.definition(), "direction": direction, "target": target,
                              "exit": management.to_dict(), "execution": spec.execution, "sensitivity": study_version})
                if key not in cache:
                    cache[key] = load_replayed_prop_trades(
                        con, setup_ids=ids, target_r=target, exit_management=management,
                        penalty_profile=spec.execution["penalty_profile"], direction_mode=direction,
                        execution_model_version=spec.execution["execution_model_version"],
                        resolution=spec.execution["resolution"], source=sources[scenario.id])
                if next_bar_be:
                    cache[key] = ImmutableOutcomeBook.freeze(cache[key])
                book = books[scenario.id][name][direction] = cache[key]
                quality[scenario.id][name][direction] = {
                    **book.replay_quality, "execution_book": trade_book_mix(book),
                    "ambiguous_fraction_of_eligible": book.replay_quality["gross_counts"].get("AMBIGUOUS", 0) / len(ids)}
    changed = {alt: {name: {d: changed_trade_ids(books[BASE][name][d], books[alt][name][d]) for d in ("original", "reverse")}
                     for name in policies} for alt in alternatives}
    trade_diagnostics = {s.id: {name: {d: sources[BASE if next_bar_be and name != "managed_3r" else s.id].layers((d, target, management)) for d in ("original", "reverse")}
                                for name, (target, management) in policies.items()} for s in scenarios}
    del shared, sources                                    # bars are no longer needed; trials hold immutable outcomes only

    completed = 0
    evaluator = AccountEvaluator(fee)                      # fast only when BACKTEST_PERF_MODE says so; the default keeps the loop below

    def evaluate(book: Any, dates: list[Any], *, trace: bool = False) -> tuple[dict[str, Any], dict[str, Any], list[Any]]:
        nonlocal completed
        if evaluator.fast:
            def advance() -> None:
                nonlocal completed
                completed += 1
                if completed % 25 == 0:
                    report(f"Chronological account evaluations {completed:,} / {total:,}", 22 + 75 * completed / total)
            results = evaluator.simulate_starts(
                book, dates, rulebook, runtime_policy, window_days=EVALUATION_WINDOW_DAYS,
                one_trade_per_session=spec.one_trade_per_session, record_trades=trace, before_each=check, after_each=advance)
            summary = aggregate_prop_results(results, rulebook, runtime_policy)
            return compact_account_summary(results, summary), summary, results
        results = []
        sizing_cache: dict = {}                            # scoped to one batch; account-derived budgets are authoritative inputs
        for start in dates:
            check()
            results.append(simulate_prop_evaluation(
                book, start, rulebook, runtime_policy, fee, window_days=EVALUATION_WINDOW_DAYS,
                one_trade_per_session=spec.one_trade_per_session, record_trades=trace, record_curves=False,
                _sizing_cache=sizing_cache))
            completed += 1
            if completed % 25 == 0:
                report(f"Chronological account evaluations {completed:,} / {total:,}", 22 + 75 * completed / total)
        summary = aggregate_prop_results(results, rulebook, runtime_policy)
        return compact_account_summary(results, summary), summary, results

    names = list(policies)
    output: dict[str, Any] = {p: {"starts": [str(d) for d in dates], "evaluations_per_trial": len(dates), "scenarios": {},
                                  "scenario_effects": {}} for p, dates in starts.items()}
    parity = {"candidate_direction": spec.direction, "reference_cell": f"managed_3r / {spec.direction} under S0",
              "historical_data_certified": False, "period_summaries": {}, "stored_trade_book": "not applicable for managed exits"}

    # --- deterministic Original / Reverse arms, with the account traces exposure and propagation need -------------------
    report("Run canonical Original and Reverse accounts under every scenario", 22)
    traces: dict[tuple, list[dict[str, Any]]] = {}
    det_results: dict[tuple, list[Any]] = {}
    for period, dates in starts.items():
        for scenario in scenarios:
            exits = output[period]["scenarios"].setdefault(scenario.id, {"exits": {}})["exits"]
            for name in names:
                item = exits[name] = {"random_trials": []}
                for direction in ("original", "reverse"):
                    book = books[scenario.id][name][direction]
                    if next_bar_be and scenario.id != BASE and name != "managed_3r":
                        item[direction] = output[period]["scenarios"][BASE]["exits"][name][direction]
                        traces[(period, scenario.id, name, direction)] = traces[(period, BASE, name, direction)]
                        det_results[(period, scenario.id, name, direction)] = det_results[(period, BASE, name, direction)]
                        continue
                    compact, summary, results = evaluate(book, dates, trace=True)
                    outcome_by_id = {t.setup_id: t.outcome_slipped for t in book.trades}
                    cell_traces = [deterministic_trace(r, outcome_by_id) for r in results]
                    for r in results:
                        r.records = []                    # the trace holds what is needed; do not keep per-trade rows
                    traces[(period, scenario.id, name, direction)] = cell_traces
                    det_results[(period, scenario.id, name, direction)] = results
                    item[direction] = {**compact, "summary": summary, "exposure": exposure(cell_traces, results)}
                    if scenario.id == BASE:
                        item[direction]["per_start"] = [
                            {"start": str(r.start_date), "outcome": r.outcome, "ending_pnl": r.terminal_pnl,
                             "trades_taken": r.trades_taken, "max_drawdown": r.max_drawdown_usd} for r in results]
                        if name == "managed_3r" and direction == spec.direction:
                            stored = row.get(f"{period}_metrics", {})
                            if stored != summary:
                                raise ValueError(f"S0 selected candidate {period} disagrees with the stored Automation outcome; "
                                                 "validate source data and simulator parity on Windows")
                            parity["period_summaries"][period] = "S0 equals the stored Automation aggregate"

    # --- deterministic scenario effects: affected / changed accounts, and why ----------------------------------------------
    for period, dates in starts.items():
        for alt in alternatives:
            effects = output[period]["scenario_effects"].setdefault(alt, {})
            for name in names:
                cell = effects[name] = {}
                for direction in ("original", "reverse"):
                    base_key, alt_key = (period, BASE, name, direction), (period, alt, name, direction)
                    comparison = compare_accounts(det_results[base_key], det_results[alt_key])
                    why = classify_changes(traces[base_key], traces[alt_key], changed[alt][name][direction])
                    moved = [{"start": str(a.start_date),
                              "s0": {"outcome": a.outcome, "ending_pnl": a.terminal_pnl, "trades_taken": a.trades_taken},
                              "scenario": {"outcome": b.outcome, "ending_pnl": b.terminal_pnl, "trades_taken": b.trades_taken}}
                             for a, b in zip(det_results[base_key], det_results[alt_key])
                             if account_signature(a) != account_signature(b)]
                    cell[direction] = {
                        "pass_pct": output[period]["scenarios"][alt]["exits"][name][direction]["pass_pct"],
                        "pass_pct_s0": output[period]["scenarios"][BASE]["exits"][name][direction]["pass_pct"],
                        "pass_difference_pp": (output[period]["scenarios"][alt]["exits"][name][direction]["pass_pct"]
                                               - output[period]["scenarios"][BASE]["exits"][name][direction]["pass_pct"]),
                        "accounts": comparison, "why_affected": why, "changed_trades_in_universe": len(changed[alt][name][direction]),
                        "changed_starts": moved}
                cell["random"] = {"differences_pp": [], "accounts": {}}

    # --- paired random trials: one coin map per trial serves every scenario, policy and period -----------------------------
    runner = None
    if telemetry:
        telemetry.phase("preparation_and_deterministic_accounts")
    if perf_settings.parallel:
        # Independent whole trials on a bounded, ordered pool; the loop below is the serial reference they must equal.
        from src.perf.study_kernels import StudyTrialContext
        from src.perf.trials import TrialRunner, TrialsCancelled
        context = StudyTrialContext(
            seed=request.seed, ids=ids, canonical_sides=canonical_sides, books=books, starts=starts, rulebook=rulebook,
            policy=runtime_policy, fee=fee, one_trade_per_session=spec.one_trade_per_session, names=list(names),
            scenario_ids=[s.id for s in scenarios], base_id=BASE, next_bar_be=next_bar_be)
        runner = TrialRunner(context, "src.perf.study_kernels:sensitivity_trial", settings=perf_settings,
                             label="NBBE" if next_bar_be else "SENS", cancel_check=lambda: bool(cancel and cancel()))
        try:
            for trial, payload in runner.run(range(request.trials)):
                report(f"Randomized paired trial {trial + 1:,} / {request.trials:,}", 22 + 75 * completed / total)
                for period, scenario_id, name, compact, difference, accounts in payload["records"]:
                    output[period]["scenarios"][scenario_id]["exits"][name]["random_trials"].append(compact)
                    if difference is not None:
                        cell = output[period]["scenario_effects"][scenario_id][name]["random"]
                        cell["differences_pp"].append(difference)
                        merge_counts(cell["accounts"], accounts)
                completed += payload["evaluations"]
        except TrialsCancelled as exc:
            raise BaselineCancelled("Baseline cancelled") from exc
    else:
        for trial in range(request.trials):
            report(f"Randomized paired trial {trial + 1:,} / {request.trials:,}", 22 + 75 * completed / total)
            assigned = {sid: random_side(request.seed, trial, sid) for sid in ids}
            per_trial_base: dict[tuple, Any] = {}
            per_trial_books: dict[str, Any] = {}
            for scenario in scenarios:
                for name in names:
                    if next_bar_be and scenario.id != BASE and name != "managed_3r":
                        book, mix = per_trial_books[name]
                    else:
                        book = selected_book(ids, assigned, canonical_sides, books[scenario.id][name])
                        if next_bar_be:
                            book = ImmutableOutcomeBook.freeze(book)
                        mix = {**trade_book_mix(book), "eligible": len(ids), "unavailable_or_invalid": len(ids) - len(book),
                               "ambiguous_fraction_of_eligible": sum(t.outcome_gross == "AMBIGUOUS" for t in book.trades) / len(ids)}
                        if next_bar_be and scenario.id == BASE:
                            per_trial_books[name] = (book, mix)
                    for period, dates in starts.items():
                        if next_bar_be and scenario.id != BASE and name != "managed_3r":
                            compact, results = per_trial_base[(period, name)]
                        else:
                            compact, _, results = evaluate(book, dates)
                            compact.update(trial=trial, execution_mix=mix)
                        output[period]["scenarios"][scenario.id]["exits"][name]["random_trials"].append(compact)
                        if scenario.id == BASE:
                            per_trial_base[(period, name)] = (compact, results)
                        else:
                            base_compact, base_results = per_trial_base[(period, name)]
                            cell = output[period]["scenario_effects"][scenario.id][name]["random"]
                            cell["differences_pp"].append(compact["pass_pct"] - base_compact["pass_pct"])
                            merge_counts(cell["accounts"], compare_accounts(base_results, results))
    if telemetry:
        telemetry.phase("random_trials")

    report("Aggregate paired distributions and scenario comparisons", 98)
    for period, data in output.items():
        for scenario in scenarios:
            block = data["scenarios"][scenario.id]
            for name, item in block["exits"].items():
                trials = item["random_trials"]
                item["random_distributions"] = {key: distribution([t[key] for t in trials]) for key in
                    ("pass_pct", "fail_pct", "expire_pct", "mean_ending_pnl", "median_ending_pnl", "median_drawdown", "trades_taken")}
                rates = [t["pass_pct"] for t in trials]
                item["comparisons"] = {d: compare(item[d]["pass_pct"], rates) for d in ("original", "reverse")}
            block["paired_policy_effects"] = paired_effects(block)
        for alt in alternatives:
            for name in names:
                random_cell = data["scenario_effects"][alt][name]["random"]
                diffs = random_cell["differences_pp"]
                random_cell.update(distribution_pp=distribution(diffs), signs=sign_counts(diffs),
                                   affected_fraction=(random_cell["accounts"]["affected"] / random_cell["accounts"]["accounts"]
                                                      if random_cell["accounts"].get("accounts") else None))
            effects_alt = data["scenarios"][alt]["paired_policy_effects"]["management"]
            effects_base = data["scenarios"][BASE]["paired_policy_effects"]["management"]
            change = [a - b for a, b in zip(effects_alt["trial_differences_pp"], effects_base["trial_differences_pp"])]
            data["scenario_effects"][alt]["management_effect_change_vs_S0"] = {
                "original_pp": effects_alt["original"] - effects_base["original"],
                "reverse_pp": effects_alt["reverse"] - effects_base["reverse"],
                "random_distribution_pp": distribution(change), "trial_differences_pp": change}
        data["robustness"] = robustness_summary(data, scenarios)

    if completed != total:
        raise RuntimeError(f"Evaluation plan mismatch: {completed} != {total}")
    identity = {
        "request": request.to_dict(), "source": contract,
        "definition": {"id": definition.id, "universe": definition.opportunity_universe,
                       "predicates": [p.canonical() for p in definition.predicates], "version": definition.version},
        "data_fingerprint": fingerprint, "starts": {p: data["starts"] for p, data in output.items()},
        "window_days": EVALUATION_WINDOW_DAYS, "prop_version": PROP_SIMULATOR_VERSION, "catalog_version": CATALOG_VERSION,
        "universe_version": OPPORTUNITY_UNIVERSE_VERSION, "managed_exit_version": MANAGED_EXIT_VERSION,
        "entry_convention": "v1-first-eligible-open-reference-mirror", "sensitivity_version": study_version,
        "sequences_version": None if next_bar_be else SEQUENCES_VERSION, "scenarios": [s.definition() for s in scenarios],
        "exit_policies": {n: {"target_r": t, "exit": m.canonical()} for n, (t, m) in policies.items()},
    }
    if next_bar_be:
        identity["account_plan"] = {"unique_arms": ["S0/fixed_2r", "S0/fixed_3r", "S0/managed_3r", "S3/managed_3r"],
                                    "shared_controls": ["fixed_2r", "fixed_3r"]}
    check()
    return {
        "study_id": id_prefix + digest(identity)[:20], "request_id": request.request_id, "request": request.to_dict(),
        "identity": identity, "source_candidate": dict(spec.candidate), "frozen_deployment": asdict(spec),
        "setup_definition": definition.to_dict(), "period_bounds": bounds, "periods": output, "parity": parity,
        "opportunity_count": len(ids), "opportunity_ids_digest": digest(ids), "quality": quality,
        "trade_diagnostics": trade_diagnostics,
        "scenarios": [s.definition() for s in scenarios], "qualification": qualification,
        "exit_policies": {n: {"target_r": t, "exit": m.to_dict()} for n, (t, m) in policies.items()},
        "workload": {**({"unique_account_arms": 4, "shared_controls": ["fixed_2r", "fixed_3r"]} if next_bar_be else {}),
                     "account_evaluations": total, "limit": MAX_SENSITIVITY_EVALUATIONS, "market_books": len(cache),
                     "scope": "study-local; market outcomes only; no account state is shared between scenarios"},
        "cache": {"books": len(cache), "scope": "study-local; market outcomes only; no account P&L"},
        "notices": notices, "runtime_seconds": time.perf_counter() - began,
        "statistics": {"sd": "population ddof=0", "percentiles": "linear interpolation",
                       "tails": "ties included; (1+count)/(B+1)", "percentile": "midrank, half weight for ties"},
        **({"performance": telemetry.block(evaluations=completed, runner=runner, evaluator=evaluator)} if telemetry else {}),
    }
