"""Optional, post-hoc S3 (next-bar break-even) execution-model sensitivity for ALREADY FROZEN Level A choices.

``nested-wf-s3-diagnostic-v1``.  This is NOT a fourth exit candidate and NOT part of the walk-forward: it takes a finished
``nested-walkforward-v1`` result, looks only at the deployment each fold froze, and asks one question about that fold's outer year:
*had the same trades been replayed under the documented next-bar break-even timing (S3) instead of the authoritative S0 timing,
how would the accounts have ended?*

Isolation, by construction:

* ``run_walkforward`` never imports or calls this module; selection cannot see an S3 number.  The Level A result passed in is not
  modified, and every Level A identity (``study_id``, ``selection_digest``, ``test_fingerprint``) is untouched.
* Only a COMPLETE fold whose frozen exit is Managed 3R is replayed.  S3 changes nothing for a fixed target (the shared study design
  evaluates Fixed 2R / Fixed 3R once and shares them), so those folds report ``applicable: false`` and nothing is simulated.
* The S0 side is recomputed through the same adapter and must reproduce the study's own outer trade book (SHA-256) and the study's own
  outer account counts; if it does not, the diagnostic refuses to report (``DiagnosticParityError``) rather than compare against
  something the study did not evaluate.
* The same opportunities, directions, starts, fees, risk policy, rulebook and account simulator are used; only the resolver of the
  break-even arming bar differs.  Every affected account is recomputed chronologically; no account state is carried across scenarios.

Interpretation (stated in every result): S3 is a documented execution reading, not a bound and not a strategy.  The S3 historical
Confirmation period, if it has already been examined, is not untouched out-of-sample evidence.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date
from typing import Any, Callable, Mapping, Optional

from src.nested_walkforward.books import WalkForwardCoverageError, book_digest, trade_signature
from src.nested_walkforward.engine import STATE_COMPLETE, full_metrics, run_accounts
from src.nested_walkforward.manifest import EXIT_POLICIES, WALKFORWARD_VERSION, Manifest, ManifestError, digest
from src.replay.fees import get_fee_profile
from src.replay.managed_trades import ManagedReplaySource
from src.research.prop_simulator import STATUS_EXPIRED, STATUS_FAILED, STATUS_PASSED, load_replayed_prop_trades
from src.research.setup_matches import resolve_setup_matches
from src.sensitivity.next_bar_be import S3, VERSION as S3_VERSION
from src.sensitivity.scenarios import S0
from src.sensitivity.source import ScenarioReplaySource

DIAGNOSTIC_VERSION = "nested-wf-s3-diagnostic-v1"
ID_PREFIX = "WFS3-"
MANAGED_EXIT = "managed_3r"

LABELS = [
    "Execution-model sensitivity of choices that were already frozen. S3 took no part in training, inner validation or the freeze, "
    "and the Level A result it is computed from is unchanged.",
    "S3 is a documented next-bar break-even reading of one-minute OHLC, not a bound, a strategy or a live execution claim.",
    "A historical Confirmation period that earlier studies examined is not untouched out-of-sample evidence; S3 numbers on those years "
    "are historically examined.",
    "Only Managed 3R is affected; Fixed 2R and Fixed 3R are identical under S0 and S3. The Fixed 3R control of the frozen candidate is evaluated "
    "once under S0 and shared by both views; no fixed target is replayed under S3.",
]


class DiagnosticParityError(ValueError):
    """The S0 recomputation does not reproduce what the Level A study evaluated, so no S3 comparison is reported."""


class DiagnosticCancelled(RuntimeError):
    pass


def _counts(block: Mapping[str, Any]) -> dict[str, int]:
    return {s: int(block["counts"][s]) for s in (STATUS_PASSED, STATUS_FAILED, STATUS_EXPIRED)}


def _summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    return {"evaluations": metrics["evaluations"], "counts": _counts(metrics), "pass_pct": metrics["pass_pct"], "fail_pct": metrics["fail_pct"],
            "expire_pct": metrics["expire_pct"], "mean_ending_pnl": metrics["mean_ending_pnl"], "trades_taken": metrics["trades_taken"]}


def run_s3_diagnostic(con: Any, study: Mapping[str, Any], *, progress: Optional[Callable[[str, float], None]] = None,
                      cancel: Optional[Callable[[], bool]] = None) -> dict[str, Any]:
    """The S3 sensitivity of every frozen Managed 3R deployment in ``study`` (a ``run_walkforward`` result)."""
    if study.get("identity", {}).get("versions", {}).get("walkforward") != WALKFORWARD_VERSION:
        raise ManifestError(f"the S3 diagnostic reads '{WALKFORWARD_VERSION}' results only")
    source_study = deepcopy(dict(study))                       # nothing below can reach back into the caller's result
    manifest = Manifest.from_payload(source_study["request"]["manifest"])
    arms = {a.key: a for a in manifest.resolve(con)}
    rulebook, fee, one_trade = manifest.account.rulebook(), get_fee_profile(manifest.execution.fee_profile), manifest.account.one_trade_per_session
    folds = source_study["folds"]

    def check() -> None:
        if cancel and cancel():
            raise DiagnosticCancelled("S3 diagnostic cancelled")

    rows: list[dict[str, Any]] = []
    for index, fold in enumerate(folds):
        check()
        if progress:
            progress(f"S3 diagnostic: fold {index + 1}/{len(folds)} (test {fold['test_year']})", 100.0 * index / max(len(folds), 1))
        row: dict[str, Any] = {"test_year": fold["test_year"], "fold_id": fold["fold_id"]}
        frozen = fold["frozen"]
        if fold["state"] != STATE_COMPLETE or frozen is None:
            rows.append({**row, "applicable": False, "reason": "no deployment was frozen for this fold (NO_SELECTION), so there is nothing to replay"})
            continue
        if frozen["exit_policy"] != MANAGED_EXIT:
            rows.append({**row, "applicable": False, "exit_policy": frozen["exit_policy"], "s0": _summary(fold["outer"]["test"]),
                         "reason": "the frozen exit is a fixed target: S3 changes only Managed 3R break-even arming-bar precedence, so S3 equals S0 by "
                                   "construction and nothing was replayed"})
            continue
        arm = arms[frozen["candidate_key"]]
        target, management = EXIT_POLICIES[MANAGED_EXIT]
        outer = fold["outer"]
        starts = [date.fromisoformat(p["start"]) for p in outer["test"].get("per_start", [])]
        if not starts:
            rows.append({**row, "applicable": False, "reason": "the frozen deployment has no outer account to replay"})
            continue
        if digest([str(d) for d in starts]) != fold["starts"]["outer"]["sha256"]:
            raise DiagnosticParityError(f"fold {fold['test_year']}: the per-start list does not hash to the study's recorded outer starts")
        segment = outer["segment"]
        ids = resolve_setup_matches(con, arm.definition, period=(segment["start"], segment["end"])).opportunity_ids
        source = ManagedReplaySource(con, ids, resolution=manifest.execution.resolution, check_callback=check)
        if source.unknown_ids or source.without_bars:
            raise WalkForwardCoverageError(f"fold {fold['test_year']}: canonical bars are missing for {len(source.unknown_ids)} unknown and "
                                           f"{len(source.without_bars)} unreplayable event(s): {source.coverage()}")
        books, results = {}, {}
        risk = _risk_runtime(manifest, arm)
        for scenario in (S0, S3):
            view = ScenarioReplaySource(source, scenario)
            books[scenario.id] = load_replayed_prop_trades(
                con, setup_ids=ids, target_r=target, exit_management=management, penalty_profile=manifest.execution.penalty_profile,
                direction_mode=arm.direction, execution_model_version=manifest.execution.execution_model_version,
                resolution=manifest.execution.resolution, source=view)
            accounts = run_accounts(books[scenario.id], starts, rulebook, risk, fee, one_trade, check)
            results[scenario.id] = (accounts, full_metrics(accounts, rulebook, risk, len(ids), starts))
        # the shared Fixed 3R control: the same candidate, events, starts and accounts, evaluated ONCE under S0 (S3 cannot change a fixed target)
        control_target, control_management = EXIT_POLICIES["fixed_3r"]
        control_book = load_replayed_prop_trades(
            con, setup_ids=ids, target_r=control_target, exit_management=control_management, penalty_profile=manifest.execution.penalty_profile,
            direction_mode=arm.direction, execution_model_version=manifest.execution.execution_model_version,
            resolution=manifest.execution.resolution, source=ScenarioReplaySource(source, S0))
        control_metrics = full_metrics(run_accounts(control_book, starts, rulebook, risk, fee, one_trade, check), rulebook, risk, len(ids), starts)
        s0_book, s3_book = books[S0.id], books[S3.id]
        if book_digest(s0_book) != outer["test_fingerprint"]:
            raise DiagnosticParityError(f"fold {fold['test_year']}: the S0 trade book is not the book the study evaluated (SHA-256 differs)")
        s0_metrics, s3_metrics = results[S0.id][1], results[S3.id][1]
        if _counts(s0_metrics) != _counts(outer["test"]) or s0_metrics["mean_ending_pnl"] != outer["test"]["mean_ending_pnl"]:
            raise DiagnosticParityError(f"fold {fold['test_year']}: the S0 accounts do not reproduce the study's outer result")
        by_id = {t.setup_id: t for t in s0_book.trades}
        changed_trades = sorted(t.setup_id for t in s3_book.trades if t.setup_id in by_id and trade_signature(t) != trade_signature(by_id[t.setup_id]))
        gained = sorted(t.setup_id for t in s3_book.trades if t.setup_id not in by_id)
        lost = sorted(t.setup_id for t in s0_book.trades if t.setup_id not in {x.setup_id for x in s3_book.trades})
        s0_by_start = {p["start"]: p for p in s0_metrics["per_start"]}
        changed_accounts = sorted(p["start"] for p in s3_metrics["per_start"]
                                  if (p["outcome"], p["ending_pnl"]) != (s0_by_start[p["start"]]["outcome"], s0_by_start[p["start"]]["ending_pnl"]))
        transitions: dict[str, int] = {}
        for p in s3_metrics["per_start"]:
            key = f"{s0_by_start[p['start']]['outcome']}->{p['outcome']}"
            transitions[key] = transitions.get(key, 0) + 1
        rows.append({
            **row, "applicable": True, "exit_policy": MANAGED_EXIT, "candidate_key": frozen["candidate_key"], "direction": arm.direction,
            "opportunities": len(ids), "starts": len(starts), "s0": _summary(s0_metrics), "s3": _summary(s3_metrics),
            "s3_minus_s0_pass_pp": s3_metrics["pass_pct"] - s0_metrics["pass_pct"],
            "s3_minus_s0_mean_ending_pnl": s3_metrics["mean_ending_pnl"] - s0_metrics["mean_ending_pnl"],
            "control_fixed_3r_s0": _summary(control_metrics), "s3_minus_control_fixed_3r_pp": s3_metrics["pass_pct"] - control_metrics["pass_pct"],
            "changed_market_trades": changed_trades, "trades_only_in_s3": gained, "trades_only_in_s0": lost,
            "accounts_with_a_different_result": len(changed_accounts), "status_transitions_s0_to_s3": dict(sorted(transitions.items())),
            "s0_reproduces_the_study": True,
            "s3_per_start": [{"start": p["start"], "outcome": p["outcome"], "ending_pnl": p["ending_pnl"], "trades_taken": p["trades_taken"]}
                             for p in s3_metrics["per_start"]]})
    applicable = [r for r in rows if r["applicable"]]
    pooled = None
    if applicable:
        evaluations = sum(r["s0"]["evaluations"] for r in applicable)
        pooled = {"folds": len(applicable), "evaluations": evaluations,
                  "s0_pass_pct": 100.0 * sum(r["s0"]["counts"][STATUS_PASSED] for r in applicable) / evaluations,
                  "s3_pass_pct": 100.0 * sum(r["s3"]["counts"][STATUS_PASSED] for r in applicable) / evaluations}
        pooled["s3_minus_s0_pp"] = pooled["s3_pass_pct"] - pooled["s0_pass_pct"]
    identity = {"diagnostic_version": DIAGNOSTIC_VERSION, "s3_version": S3_VERSION, "source_study_id": source_study["study_id"],
                "folds": [{"test_year": r["test_year"], "applicable": r["applicable"], "s3_counts": r.get("s3", {}).get("counts")} for r in rows]}
    if progress:
        progress("S3 diagnostic complete", 100.0)
    return {"diagnostic_id": ID_PREFIX + digest(identity)[:20], "diagnostic_version": DIAGNOSTIC_VERSION, "s3_version": S3_VERSION,
            "source_study_id": source_study["study_id"], "source_request_id": source_study["request_id"], "labels": LABELS,
            "folds": rows, "pooled_applicable_folds": pooled}


def _risk_runtime(manifest: Manifest, arm: Any) -> Any:
    for entry in manifest.risk_policies:
        definition = entry.definition()
        if definition.id == arm.risk_id:
            return definition.runtime()
    raise ManifestError(f"the frozen risk policy {arm.risk_id} is not in the study's manifest")
