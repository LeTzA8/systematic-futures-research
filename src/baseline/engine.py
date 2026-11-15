"""Six frozen experiment cells; execution and account mathematics remain shared."""
from dataclasses import asdict
from datetime import date, timedelta
import time

from src.automation import store
from src.automation.engine import frozen_deployment, resolve_definition
from src.automation.config import parse_periods_config, parse_execution_config
from src.automation.grid import DeploymentConfig, AccountConfig
from src.automation.exit_space import ExitConfig
from types import SimpleNamespace
from src.baseline.config import BASELINE_VERSION, MAX_ACCOUNT_EVALUATIONS, digest, random_side
from src.perf import modes
from src.perf.accounts import AccountEvaluator
from src.perf.telemetry import StudyTelemetry
from src.baseline.statistics import compare, distribution
from src.replay.exit_management import ExitManagement, MANAGED_EXIT_VERSION
from src.replay.fees import get_fee_profile
from src.replay.results import ReplayCoverageMissingError
from src.replay.managed_trades import ManagedReplaySource, bars_available
from src.research.path_simulator import EVALUATION_WINDOW_DAYS, get_eligible_start_dates, market_data_session_coverage
from src.research.prop_simulator import (
    PROP_SIMULATOR_VERSION, PropRuleBook, PropTradeBook, aggregate_prop_results,
    load_replayed_prop_trades, load_prop_trades, simulate_prop_evaluation, trade_book_mix,
)
from src.research.risk_policies import RiskPolicyDefinition
from src.research.setup_matches import resolve_setup_matches
from src.research.setup_definitions import CATALOG_VERSION, OPPORTUNITY_UNIVERSE_VERSION

NOTICES = [
    "Same-opportunity random-direction baseline: tests direction at the setups' own times, not random market entry times.",
    "This deployment was selected using historical optimization. Comparisons are conditional on the chosen configuration and do not correct for the earlier search process.",
    "Confirmation has already been examined during prior research; it is not a pristine untouched holdout.",
    "Overlapping evaluation starts share history. Random trials reuse the same observations; Monte Carlo variability is not a confidence interval for future pass probability.",
    "Entry v1: first eligible bar open with adverse slippage. Mirrored stops preserve planned structural distance; gaps can make realized risk differ by side.",
    "AMBIGUOUS and NO_EXIT retain the authoritative account treatment: flat minus fees. No intrabar ordering is inferred.",
    "One result per process, replaced by the next study and lost on restart. Export JSON to retain the report.",
    "Old Automation runs did not store an input-data fingerprint or explicit start list. Summary agreement cannot certify unchanged historical inputs; independent Windows parity validation is required.",
]


class BaselineCancelled(RuntimeError):
    pass


def source_contract(run, row):
    spec = frozen_deployment(run, row)
    # Presentation-only names do not participate in mathematical identity.
    def semantic(value):
        if isinstance(value, dict):
            return {k: semantic(v) for k, v in value.items()
                    if k not in {"name", "display_name", "label", "setup_label", "strategy_label", "notes", "description"}}
        if isinstance(value, (list, tuple)):
            return [semantic(v) for v in value]
        return value
    return semantic({"run_id": run["run_id"], "result_id": row["result_id"],
                     "deployment": asdict(spec), "source": run.get("config", {}).get("source"),
                     "versions": {k: run.get("metadata", {}).get(k) for k in
                                  ("engine_version", "simulator_version", "replay_version", "managed_exit_version")}})


def resolve_source(con, run_id, result_id):
    run, row = store.get_run(con, run_id), store.get_result(con, run_id, result_id)
    if run is None or row is None:
        raise ValueError("Exact source Automation run/result is missing")
    if run.get("status") != "COMPLETE":
        raise ValueError("Source Automation run is not complete")
    spec = frozen_deployment(run, row)
    if spec.legacy or not row.get("candidate_key"):
        raise ValueError("Baseline needs a frozen version-2 Research candidate, not a legacy sweep")
    candidates = run.get("config", {}).get("candidates", [])
    from src.automation.candidates import ResearchCandidate
    matches = [c for c in candidates if ResearchCandidate.from_payload(c).candidate_key() == row["candidate_key"]]
    if len(matches) != 1:
        raise ValueError("Frozen candidate provenance cannot be resolved uniquely")
    c = ResearchCandidate.from_payload(matches[0])
    if (c.setup_definition_id != spec.setup_definition_id or c.direction != spec.direction
            or c.risk_policy.type != spec.risk_policy["type"]
            or c.risk_policy.to_dict()["parameters"] != spec.risk_policy["parameters"]):
        raise ValueError("Source candidate semantics disagree with the stored result")
    if spec.direction not in ("original", "reverse"):
        raise ValueError("Unsupported frozen candidate direction")
    execution = parse_execution_config(spec.execution)
    if execution.resolution != "1m" or execution.execution_model_version != "v1":
        raise ValueError("Baseline v1 requires canonical 1m bars and entry execution v1")
    if execution.managed_exit_version != MANAGED_EXIT_VERSION:
        raise ValueError("Stored managed-exit version is incompatible")
    meta = run.get("metadata", {})
    if meta.get("simulator_version") != PROP_SIMULATOR_VERSION:
        raise ValueError("Stored account simulator version is incompatible")
    spec.exit_management.validate_against_target(spec.target_r)
    periods = parse_periods_config(spec.periods)  # refuse overlapping membership
    rulebook = PropRuleBook.from_mapping(spec.frozen_rulebook)
    if rulebook.daily_loss_limit_usd != spec.dll_usd or rulebook.minimum_trading_days != spec.minimum_trading_days:
        raise ValueError("Frozen account fields disagree with the stored rulebook")
    # Validate the EXISTING immutable result hash without expanding or searching its grid.
    identity_config = SimpleNamespace(run_id=lambda: run["run_id"], execution=execution, periods=periods)
    deployment = DeploymentConfig(0, 0, c, ExitConfig(spec.target_r, spec.exit_management),
        AccountConfig(spec.dll_usd, spec.one_trade_per_session, spec.minimum_trading_days), rulebook)
    if deployment.result_id(identity_config) != row["result_id"]:
        raise ValueError("Exact source configuration no longer matches its immutable Automation result identity")
    return run, row, spec


def freeze_starts(con, spec, run):
    if not bars_available(con):
        raise ValueError("Canonical 1m bars are missing; validate coverage on Windows")
    cov_start, cov_end = market_data_session_coverage(con, resolution=spec.execution["resolution"])
    p = parse_periods_config(spec.periods)
    bounds = {"discovery": (p.discovery_start or cov_start, p.discovery_end),
              "confirmation": (p.confirmation_start, p.confirmation_end or cov_end)}
    starts = {name: get_eligible_start_dates(a, b, window_days=EVALUATION_WINDOW_DAYS,
               coverage_start=cov_start, coverage_end=cov_end) for name, (a, b) in bounds.items()}
    for name, dates in starts.items():
        recorded = run.get("metadata", {}).get(f"{name}_starts_count")
        if recorded is None or recorded != len(dates):
            raise ValueError(f"{name.title()} evaluation start count changed or was not recorded; verify frozen source coverage on Windows")
    if not all(starts.values()):
        raise ValueError("Both frozen periods require at least one eligible evaluation start")
    if set(starts["discovery"]) & set(starts["confirmation"]):
        raise ValueError("Discovery and Confirmation start memberships overlap")
    return starts, {n: {"start": str(a), "end": str(b)} for n, (a, b) in bounds.items()}


def selected_book(ordered_ids, assigned_sides, canonical_sides, books):
    """Choose cached direction-specific trades AFTER every eligible event has a coin flip."""
    maps = {d: {t.setup_id: t for t in book.trades} for d, book in books.items()}
    trades = []
    for sid in ordered_ids:
        d = "original" if assigned_sides[sid] == canonical_sides[sid] else "reverse"
        trade = maps[d].get(sid)
        if trade is not None:
            trades.append(trade)
    return PropTradeBook.from_sorted(trades)


def frozen_opportunity_ids(con, definition, starts):
    """Every pre-account eligible opportunity inside the union of the frozen evaluation windows, chronologically.

    Membership never depends on executed trades, account survival or a future fill.  Shared by Baseline, the Exit Policy
    Diagnostic and the Simulator Sensitivity study so all of them study exactly the same opportunities.
    """
    all_ids = list(resolve_setup_matches(con, definition).opportunity_ids)
    if not all_ids:
        raise ValueError("Frozen SetupDefinition has no eligible opportunities")
    if len(all_ids) > 100_000:
        raise ValueError("Eligible universe exceeds baseline v1 resource limit of 100,000 opportunities")
    # Retain events in the union of the frozen windows, which fit wholly inside
    # their own periods under the shared start-date convention. No duplicated membership.
    rows = con.execute("SELECT setup_id, session_date, order_creation_ts FROM setups WHERE setup_id IN (SELECT unnest(?)) ORDER BY order_creation_ts, setup_id", [all_ids]).fetchall()
    if len(rows) != len(all_ids):
        raise ValueError("Canonical matched opportunities are missing from setups")
    spans = [(min(v), max(v) + timedelta(days=EVALUATION_WINDOW_DAYS-1)) for v in starts.values()]
    ids = [str(sid) for sid, session, ts in rows if any(a <= session <= b for a, b in spans)]
    if not ids:
        raise ValueError("No eligible opportunities in frozen evaluation windows")
    return ids


def load_replay_source(con, ids, spec, check=None):
    """Batch-load the canonical bars of ``ids`` once; refuse missing coverage or malformed stops. -> (source, fingerprint, sides)."""
    source = ManagedReplaySource(con, ids, resolution=spec.execution["resolution"], check_callback=check)
    if source.unknown_ids or source.without_bars:
        raise ValueError(f"Required canonical bars missing: {source.coverage()}. Validate coverage on Windows; no replay build is launched")
    source.validate_structural_geometry()
    fingerprint = source.data_fingerprint()
    canonical_sides = {sid: source.canonical_side_of(sid) for sid in ids}
    return source, fingerprint, canonical_sides


def frozen_rulebook(spec):
    """The frozen Automation account rulebook as a PropRuleBook (no field is re-derived)."""
    rb = spec.frozen_rulebook
    return PropRuleBook(
        rulebook_id="baseline_frozen", display_name="Frozen Automation rulebook",
        starting_balance_usd=rb["starting_balance_usd"], profit_target_usd=rb["profit_target_usd"],
        max_loss_usd=rb["max_loss_usd"], trailing_mode=rb["trailing_mode"],
        trailing_lock_threshold_usd=rb.get("trailing_lock_threshold_usd"),
        daily_loss_limit_usd=spec.dll_usd, minimum_trading_days=spec.minimum_trading_days,
    )


def compact_account_summary(results, summary):
    """The compact per-cell account metrics every study reports, from shared account results and their shared aggregate."""
    counts = summary["counts"]
    return {"evaluations": len(results), "counts": counts,
            "pass_pct": 100*counts["PASSED"]/len(results), "fail_pct": 100*counts["FAILED"]/len(results),
            "expire_pct": 100*counts["EXPIRED"]/len(results),
            "mean_ending_pnl": sum(r.terminal_pnl for r in results)/len(results),
            "median_ending_pnl": summary["terminal_pnl"]["median"],
            "median_drawdown": summary["max_drawdown_usd"]["median"],
            "trades_taken": sum(r.trades_taken for r in results), "trade_layers": summary["trade_layers"],
            "pass_days_median": summary["pass_days"]["median"], "fail_days_median": summary["fail_days"]["median"]}


def run_baseline(con, request, *, progress=None, cancel=None):
    return _run_comparison(con, request, progress=progress, cancel=cancel)


def _run_comparison(con, request, *, progress=None, cancel=None, diagnostic=False):
    began = time.perf_counter()
    perf_settings = modes.current()
    telemetry = StudyTelemetry(perf_settings) if perf_settings.fast else None
    def check():
        if cancel and cancel():
            raise BaselineCancelled("Baseline cancelled")
    def report(message, pct):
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
    exits = {"selected": (spec.target_r, spec.exit_management), "fixed_2r": (2.0, ExitManagement())}
    selected_name, study_prefix, evaluation_limit = "selected", "BASE-", MAX_ACCOUNT_EVALUATIONS
    if diagnostic:
        from src.baseline.exit_diagnostic import diagnostic_policies, MAX_DIAGNOSTIC_EVALUATIONS, ObservedReplaySource, paired_effects
        exits = diagnostic_policies(spec)
        selected_name, study_prefix, evaluation_limit = "managed_3r", "EXIT-", MAX_DIAGNOSTIC_EVALUATIONS
    total = sum(len(s) for s in starts.values()) * len(exits) * (2 + request.trials)
    if total > evaluation_limit:
        raise ValueError(f"Study requires {total:,} account evaluations; limit is {evaluation_limit:,}. Benchmark on Windows before larger studies")
    report("Resolve full pre-account eligible opportunity universe", 3)
    ids = frozen_opportunity_ids(con, definition, starts)
    report("Validate and batch-load canonical bars for both sides", 5)
    source, fingerprint, canonical_sides = load_replay_source(con, ids, spec, check)
    if diagnostic:
        source = ObservedReplaySource(source)
    rulebook = frozen_rulebook(spec)
    risk = spec.risk_policy
    policy = RiskPolicyDefinition.build(name="Frozen baseline risk", type=risk["type"], parameters=risk["parameters"]).runtime()
    fee = get_fee_profile(spec.execution["fee_profile"])
    cache, books, quality = {}, {}, {}
    for i, (name, (target, management)) in enumerate(exits.items()):
        books[name], quality[name] = {}, {}
        for j, direction in enumerate(("original", "reverse")):
            report(f"Prepare {name} / {direction} direction-specific replay", 8 + (i*2+j)*(2 if diagnostic else 3))
            key = digest({"data": fingerprint, "direction": direction, "target": target,
                          "exit": management.to_dict(), "execution": spec.execution, "baseline": BASELINE_VERSION})
            if key not in cache:
                cache[key] = load_replayed_prop_trades(
                    con, setup_ids=ids, target_r=target, exit_management=management,
                    penalty_profile=spec.execution["penalty_profile"], direction_mode=direction,
                    execution_model_version=spec.execution["execution_model_version"], resolution=spec.execution["resolution"], source=source)
            book = books[name][direction] = cache[key]
            quality[name][direction] = {**book.replay_quality, "execution_book": trade_book_mix(book),
                                       "ambiguous_fraction_of_eligible": book.replay_quality["gross_counts"].get("AMBIGUOUS", 0)/len(ids)}
    trade_diagnostics = None
    if diagnostic:
        trade_diagnostics = {name: {direction: source.diagnostics[(direction, target, management)]
                                  for direction in ("original", "reverse")}
                             for name, (target, management) in exits.items()}
        for layers in (layers for policy in trade_diagnostics.values() for layers in policy.values()):
            layers.setdefault("slipped", layers["gross"])
    # Bars are no longer needed; trials only hold immutable outcomes and compact metrics.
    del source
    completed = 0
    evaluator = AccountEvaluator(fee)  # fast only when BACKTEST_PERF_MODE says so; the default keeps the loop below
    def evaluate(book, dates):
        nonlocal completed
        if evaluator.fast:
            def advance():
                nonlocal completed
                completed += 1
                if completed % 25 == 0:
                    report(f"Chronological account evaluations {completed:,} / {total:,}", 22 + 75*completed/total)
            results = evaluator.simulate_starts(
                book, dates, rulebook, policy, window_days=EVALUATION_WINDOW_DAYS,
                one_trade_per_session=spec.one_trade_per_session, before_each=check, after_each=advance)
            summary = aggregate_prop_results(results, rulebook, policy)
            return compact_account_summary(results, summary), summary, results
        results = []
        sizing_cache = {}  # scoped to one batch; account-derived budgets are authoritative cache inputs
        for start in dates:
            check()
            results.append(simulate_prop_evaluation(
                book, start, rulebook, policy, fee, window_days=EVALUATION_WINDOW_DAYS,
                one_trade_per_session=spec.one_trade_per_session, record_curves=False, _sizing_cache=sizing_cache))
            completed += 1
            if completed % 25 == 0:
                report(f"Chronological account evaluations {completed:,} / {total:,}", 22 + 75*completed/total)
        summary = aggregate_prop_results(results, rulebook, policy)
        return compact_account_summary(results, summary), summary, results
    output = {p: {"starts": [str(d) for d in dates], "evaluations_per_trial": len(dates), "exits": {}} for p, dates in starts.items()}
    parity = {"candidate_direction": spec.direction, "reference_cell": "A" if spec.direction == "original" else "C",
              "historical_data_certified": False, "period_summaries": {}, "stored_trade_book": "not applicable for managed exits"}
    if diagnostic:
        parity["reference_cell"] = f"managed_3r / {spec.direction}"
    if not spec.exit_management.is_managed:
        # Fixed paths must agree with authoritative stored coverage when available.
        # Missing stored coverage is explicit, never substituted for a parity claim.
        try:
            authoritative = load_prop_trades(con, setup_ids=ids, target_r=spec.target_r,
                penalty_profile=spec.execution["penalty_profile"], execution_model_version=spec.execution["execution_model_version"],
                resolution=spec.execution["resolution"], direction_mode=spec.direction)
        except ReplayCoverageMissingError as exc:
            parity["stored_trade_book"] = f"Unavailable: {exc}; Windows parity required"
        else:
            def signature(book):
                import math
                return [{k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                         for k, v in asdict(t).items()} for t in book.trades]
            if digest(signature(authoritative)) != digest(signature(books[selected_name][spec.direction])):
                raise ValueError("Generated selected fixed-target trade book disagrees with authoritative stored replay")
            parity["stored_trade_book"] = "exact agreement"
    report("Run canonical Original and Reverse accounts", 22)
    for period, dates in starts.items():
        for name in exits:
            item = output[period]["exits"][name] = {"random_trials": []}
            for direction in ("original", "reverse"):
                compact, summary, paths = evaluate(books[name][direction], dates)
                item[direction] = {**compact, "summary": summary, "per_start": [
                    {"start": str(r.start_date), "outcome": r.outcome, "ending_pnl": r.terminal_pnl,
                     "trades_taken": r.trades_taken, "max_drawdown": r.max_drawdown_usd} for r in paths]}
                if name == selected_name and direction == spec.direction:
                    stored = row.get(f"{period}_metrics", {})
                    # Labels/rounding do not justify a different mathematical outcome.
                    if stored != summary:
                        raise ValueError(f"Selected candidate {period} baseline disagrees with stored Automation outcome; validate source data and simulator parity on Windows")
                    parity["period_summaries"][period] = "all shared aggregate metrics agree"
    runner = None
    if telemetry:
        telemetry.phase("preparation_and_canonical_accounts")
    if perf_settings.parallel:
        # Independent whole trials on a bounded, ordered pool; the loop below is the serial reference they must equal.
        from src.perf.study_kernels import StudyTrialContext
        from src.perf.trials import TrialRunner, TrialsCancelled
        context = StudyTrialContext(seed=request.seed, ids=ids, canonical_sides=canonical_sides, books=books, starts=starts,
                                    rulebook=rulebook, policy=policy, fee=fee, one_trade_per_session=spec.one_trade_per_session)
        runner = TrialRunner(context, "src.perf.study_kernels:baseline_trial", settings=perf_settings,
                             label=study_prefix.rstrip("-"), cancel_check=lambda: bool(cancel and cancel()))
        try:
            for trial, payload in runner.run(range(request.trials)):
                report(f"Randomized paired trial {trial+1:,} / {request.trials:,}", 22 + 75*completed/total)
                for period, name, compact in payload["cells"]:
                    output[period]["exits"][name]["random_trials"].append(compact)
                completed += payload["evaluations"]
        except TrialsCancelled as exc:
            raise BaselineCancelled("Baseline cancelled") from exc
    else:
        for trial in range(request.trials):
            report(f"Randomized paired trial {trial+1:,} / {request.trials:,}", 22 + 75*completed/total)
            assigned = {sid: random_side(request.seed, trial, sid) for sid in ids}
            for name in exits:
                book = selected_book(ids, assigned, canonical_sides, books[name])
                mix = {**trade_book_mix(book), "eligible": len(ids), "unavailable_or_invalid": len(ids)-len(book),
                       "ambiguous_fraction_of_eligible": sum(t.outcome_gross == "AMBIGUOUS" for t in book.trades)/len(ids)}
                for period, dates in starts.items():
                    compact, _, _ = evaluate(book, dates)
                    compact.update(trial=trial, execution_mix=mix)
                    output[period]["exits"][name]["random_trials"].append(compact)
    if telemetry:
        telemetry.phase("random_trials")
    report("Aggregate paired distributions and Monte Carlo comparisons", 98)
    for period, data in output.items():
        for name, item in data["exits"].items():
            trials = item["random_trials"]
            item["random_distributions"] = {key: distribution([t[key] for t in trials]) for key in
                ("pass_pct", "fail_pct", "expire_pct", "mean_ending_pnl", "median_ending_pnl", "median_drawdown", "trades_taken")}
            rates = [t["pass_pct"] for t in trials]
            item["comparisons"] = {d: compare(item[d]["pass_pct"], rates) for d in ("original", "reverse")}
        if diagnostic:
            data["paired_policy_effects"] = paired_effects(data)
            continue
        left, right = data["exits"]["selected"], data["exits"]["fixed_2r"]
        differences = [a["pass_pct"]-b["pass_pct"] for a,b in zip(left["random_trials"], right["random_trials"])]
        data["paired_exit_effect"] = {"random_selected_minus_fixed_2r_pp": distribution(differences),
            "trial_differences_pp": differences,
            **{d: left[d]["pass_pct"]-right[d]["pass_pct"] for d in ("original", "reverse")}}
    identity = {"request": request.to_dict(), "source": contract, "definition": {"id": definition.id, "universe": definition.opportunity_universe,
                    "predicates": [p.canonical() for p in definition.predicates], "version": definition.version},
                "data_fingerprint": fingerprint, "starts": {p: data["starts"] for p,data in output.items()},
                "window_days": EVALUATION_WINDOW_DAYS, "prop_version": PROP_SIMULATOR_VERSION,
                "catalog_version": CATALOG_VERSION, "universe_version": OPPORTUNITY_UNIVERSE_VERSION,
                "managed_exit_version": MANAGED_EXIT_VERSION, "entry_convention": "v1-first-eligible-open-reference-mirror"}
    if diagnostic:
        identity["exit_policies"] = {n: {"target_r": t, "exit": m.canonical()} for n, (t, m) in exits.items()}
    check()
    return {"study_id": study_prefix+digest(identity)[:20], "request_id": request.request_id,
            "request": request.to_dict(), "identity": identity, "source_candidate": dict(spec.candidate),
            "frozen_deployment": asdict(spec), "setup_definition": definition.to_dict(), "period_bounds": bounds, "periods": output, "parity": parity,
            "opportunity_count": len(ids), "opportunity_ids_digest": digest(ids), "quality": quality,
            "exit_policies": {n: {"target_r": t, "exit": m.to_dict()} for n,(t,m) in exits.items()},
            "cache": {"books": len(cache), "scope": "study-local; market outcomes only; no account P&L"},
            "notices": ([n.replace("One result per process", "One diagnostic result per process (separate from Baseline Comparison)") for n in NOTICES] if diagnostic else NOTICES) + (["Controlled exits: B − A isolates target choice; C − B isolates management. Source must store the exact C policy.",
                "AMBIGUOUS books zero gross minus round-trip fees; NO_EXIT books zero gross minus entry-only fees using the existing order-time fallback.",
                "Trade diagnostics summarize the union of eligible market events before account filters, not account-taken exposure."] if diagnostic else []), "runtime_seconds": time.perf_counter()-began,
            **({"trade_diagnostics": trade_diagnostics} if diagnostic else {}),
            "statistics": {"sd": "population ddof=0", "percentiles": "linear interpolation",
                           "tails": "ties included; (1+count)/(B+1)", "percentile": "midrank, half weight for ties"},
            **({"performance": telemetry.block(evaluations=completed, runner=runner, evaluator=evaluator)} if telemetry else {})}
