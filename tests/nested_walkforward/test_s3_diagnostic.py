"""The optional S3 diagnostic: a post-hoc, isolated execution-model sensitivity of choices Level A already froze.

Hand-derived world (``audit_world.managed_world``), ES, one contract, Moderate penalties, prop-firm fees:

* ``M1``      Managed 3R arms at 2.5R, a previous-bar trail exits at 5023.5 from a 5000.5 fill: +23.0 points = +$1,150.00 - $4.50 = +$1,145.50.
              Fixed 2R wins +$1,045.50; Fixed 3R never resolves (NO_EXIT).  Three Managed wins = $3,436.50, three Fixed-2R wins = $3,136.50.
* ``ARMSTOP`` the first bar reaches the 2.5R arm and the live stop.  S0: AMBIGUOUS, booked flat minus the $4.50 round-turn fee.  S3: the live
              stop is hit: -$554.50.
"""

from __future__ import annotations

import copy
import inspect
import json
from datetime import date
from pathlib import Path
from unittest import mock

import pytest

from src.nested_walkforward import books, engine, folds, manifest as manifest_module, selection
from src.nested_walkforward import s3_diagnostic as diagnostic
from src.nested_walkforward.engine import WalkForwardRequest, run_walkforward
from src.nested_walkforward.manifest import EXIT_POLICIES, ManifestError, SelectionRules
from tests.nested_walkforward import audit_reference as ref
from tests.nested_walkforward import leakage_checks as lc
from tests.nested_walkforward.audit_world import abc_manifest, managed_manifest, managed_world
from tests.nested_walkforward import world as w


@pytest.fixture(scope="module")
def managed():
    con, events = managed_world()
    study = run_walkforward(con, WalkForwardRequest(managed_manifest(), (2015,)))
    yield con, events, study
    con.close()
    lc.close_worlds()


def test_managed_3r_is_the_strict_inner_winner_of_the_managed_world(managed):
    _con, _events, study = managed
    fold = study["folds"][0]
    rows = {r["exit_policy"]: r for r in fold["inner"]["deployments"]}
    assert (rows["managed_3r"]["passed"], rows["managed_3r"]["mean_ending_pnl"]) == (238, 3436.5)             # 3 x 1,145.50
    assert (rows["fixed_2r"]["passed"], rows["fixed_2r"]["mean_ending_pnl"]) == (238, 3136.5)                 # 3 x 1,045.50
    assert rows["fixed_3r"]["passed"] == 0 and rows["fixed_3r"]["expired"] == 238                              # never resolves
    assert fold["frozen"]["exit_policy"] == "managed_3r"


def oracle_counts(events, starts, kind_of):
    w.PNL.setdefault("M1", {"original": {"managed_3r": 1145.50}})
    w.PNL.setdefault("AS0", {"original": {"managed_3r": -4.50}})
    w.PNL.setdefault("AS3", {"original": {"managed_3r": -554.50}})
    mapped = [w.Event(e.setup_id, e.session, e.level, kind_of(e)) for e in events]
    tally = {"PASSED": 0, "FAILED": 0, "EXPIRED": 0}
    pnl = 0
    for start in starts:
        result = w.oracle_account([e for e in mapped if ref.in_window(e.session, start)], start, direction="original", exit_policy="managed_3r", policy="fixed500")
        tally[result["outcome"]] += 1
        pnl += result["balance"] - 5_000_000
    return tally, pnl / len(starts) / 100.0


def test_s0_reproduces_the_study_and_both_scenarios_match_an_independent_oracle(managed):
    con, events, study = managed
    result = diagnostic.run_s3_diagnostic(con, study)
    row = result["folds"][0]
    outer = [e for e in events if e.session.year == 2015 and e.level == "Tue"]
    starts = [date.fromisoformat(p["start"]) for p in study["folds"][0]["outer"]["test"]["per_start"]]
    assert starts == ref.starts(date(2015, 1, 1), date(2015, 12, 31), date(2011, 12, 31), date(2017, 12, 31))
    s0_counts, s0_mean = oracle_counts(outer, starts, lambda e: "AS0" if e.kind == "ARMSTOP" else "M1")
    s3_counts, s3_mean = oracle_counts(outer, starts, lambda e: "AS3" if e.kind == "ARMSTOP" else "M1")
    assert row["s0_reproduces_the_study"] and row["s0"]["counts"] == study["folds"][0]["outer"]["test"]["counts"] == s0_counts
    assert row["s3"]["counts"] == s3_counts
    assert abs(row["s0"]["mean_ending_pnl"] - s0_mean) < 1e-6 and abs(row["s3"]["mean_ending_pnl"] - s3_mean) < 1e-6
    assert row["s3"]["counts"]["PASSED"] < row["s0"]["counts"]["PASSED"] and row["s3_minus_s0_pass_pp"] < 0
    assert abs(result["pooled_applicable_folds"]["s3_minus_s0_pp"] - row["s3_minus_s0_pass_pp"]) < 1e-9


def test_the_fixed_3r_control_is_shared_s0_and_matches_the_oracle(managed):
    """Fixed 3R never resolves on M1 (NO_EXIT, -$2.25) and stops out on ARMSTOP (-$554.50) under S0 and S3 alike."""
    con, events, study = managed
    row = diagnostic.run_s3_diagnostic(con, study)["folds"][0]
    outer = [e for e in events if e.session.year == 2015 and e.level == "Tue"]
    starts = [date.fromisoformat(p["start"]) for p in study["folds"][0]["outer"]["test"]["per_start"]]
    w.PNL.setdefault("FC", {"original": {"fixed_3r": -2.25}})
    w.PNL.setdefault("FA", {"original": {"fixed_3r": -554.50}})
    mapped = [w.Event(e.setup_id, e.session, e.level, "FA" if e.kind == "ARMSTOP" else "FC") for e in outer]
    want = {"PASSED": 0, "FAILED": 0, "EXPIRED": 0}
    for start in starts:
        want[w.oracle_account([e for e in mapped if ref.in_window(e.session, start)], start, direction="original", exit_policy="fixed_3r", policy="fixed500")["outcome"]] += 1
    assert row["control_fixed_3r_s0"]["counts"] == want
    assert abs(row["s3_minus_control_fixed_3r_pp"] - (row["s3"]["pass_pct"] - row["control_fixed_3r_s0"]["pass_pct"])) < 1e-9
    assert row["control_fixed_3r_s0"]["counts"]["PASSED"] == 0 and row["s3"]["counts"]["PASSED"] > 0                       # Managed 3R under S3 still beats the control here


def test_only_the_arming_bar_trades_change(managed):
    con, events, study = managed
    row = diagnostic.run_s3_diagnostic(con, study)["folds"][0]
    armstop = sorted(e.setup_id for e in events if e.kind == "ARMSTOP" and e.session.year == 2015)
    assert len(armstop) == 17 and row["changed_market_trades"] == armstop                  # exactly the scripted arming-bar events, no others
    assert row["trades_only_in_s0"] == [] and row["trades_only_in_s3"] == []              # no opportunity appears or disappears
    assert row["opportunities"] == 52 and row["starts"] == 238
    assert sum(row["status_transitions_s0_to_s3"].values()) == 238
    assert row["accounts_with_a_different_result"] == sum(
        1 for p, q in zip(study["folds"][0]["outer"]["test"]["per_start"], row["s3_per_start"]) if (p["outcome"], p["ending_pnl"]) != (q["outcome"], q["ending_pnl"]))


def test_fixed_exit_and_no_selection_folds_are_reported_not_applicable_and_replay_nothing():
    con, _events = lc.world("base"), None
    fixed = run_walkforward(con, WalkForwardRequest(abc_manifest(), (2015,)))
    tight = run_walkforward(con, WalkForwardRequest(abc_manifest(selection=SelectionRules(
        shortlist_size=2, min_training_support=40, min_inner_support=60, min_starts=20, min_training_years=1)), (2015,)))
    with mock.patch.object(diagnostic, "ManagedReplaySource", side_effect=AssertionError("nothing may be replayed")):
        rows = [diagnostic.run_s3_diagnostic(con, fixed)["folds"][0], diagnostic.run_s3_diagnostic(con, tight)["folds"][0]]
    assert [r["applicable"] for r in rows] == [False, False]
    assert rows[0]["exit_policy"] == "fixed_3r" and "fixed target" in rows[0]["reason"] and rows[0]["s0"]["evaluations"] == 238
    assert "NO_SELECTION" in rows[1]["reason"]
    assert diagnostic.run_s3_diagnostic(con, fixed)["pooled_applicable_folds"] is None


def test_selection_cannot_see_the_diagnostic_and_the_study_is_untouched_by_it(managed):
    con, _events, study = managed
    # structure: no walk-forward module imports or mentions S3 / the diagnostic
    for module in (engine, books, folds, selection, manifest_module):
        text = inspect.getsource(module)
        assert "s3_diagnostic" not in text and "next_bar_be" not in text and "NextBarBE" not in text, module.__name__
    before = copy.deepcopy(study)
    first = diagnostic.run_s3_diagnostic(con, study)
    assert study == before                                                                      # the study object is not modified
    # behaviour: the walk-forward runs unchanged with the diagnostic made impossible to call
    with mock.patch.object(diagnostic, "run_s3_diagnostic", side_effect=AssertionError("selection must not call the diagnostic")):
        again = run_walkforward(con, WalkForwardRequest(managed_manifest(), (2015,)))
    strip = lambda r: {k: v for k, v in r.items() if k != "runtime_seconds"}
    assert strip(again) == strip(study) and again["study_id"] == study["study_id"]
    assert again["folds"][0]["selection_digest"] == study["folds"][0]["selection_digest"]
    assert diagnostic.run_s3_diagnostic(con, again)["diagnostic_id"] == first["diagnostic_id"]


def test_s3_is_not_an_exit_policy_candidate_or_part_of_any_level_a_identity(managed):
    _con, _events, study = managed
    assert tuple(EXIT_POLICIES) == ("fixed_2r", "fixed_3r", "managed_3r")
    assert "S3" not in json.dumps(study["identity"]) and "next-bar" not in json.dumps(study["manifest"]).lower()
    assert study["identity"]["versions"]["walkforward"] == "nested-walkforward-v1"
    assert diagnostic.DIAGNOSTIC_VERSION != study["identity"]["versions"]["walkforward"] and diagnostic.ID_PREFIX != "WFN-"


@pytest.mark.parametrize("tamper", [
    lambda s: s["folds"][0]["outer"].__setitem__("test_fingerprint", "0" * 64),
    lambda s: s["folds"][0]["outer"]["test"]["counts"].__setitem__("PASSED", s["folds"][0]["outer"]["test"]["counts"]["PASSED"] + 1),
    lambda s: s["folds"][0]["outer"]["test"].__setitem__("mean_ending_pnl", s["folds"][0]["outer"]["test"]["mean_ending_pnl"] + 1.0),
    lambda s: s["folds"][0]["starts"]["outer"].__setitem__("sha256", "0" * 64),
], ids=["different trade book", "different pass count", "different mean", "different starts"])
def test_a_study_the_diagnostic_cannot_reproduce_is_refused_not_compared(managed, tamper):
    con, _events, study = managed
    bad = copy.deepcopy(study)
    tamper(bad)
    with pytest.raises(diagnostic.DiagnosticParityError):
        diagnostic.run_s3_diagnostic(con, bad)


def test_other_versions_are_refused_cancellation_is_honoured_and_the_output_is_strict_json(managed):
    con, _events, study = managed
    old = copy.deepcopy(study)
    old["identity"]["versions"]["walkforward"] = "nested-walkforward-v0"
    with pytest.raises(ManifestError):
        diagnostic.run_s3_diagnostic(con, old)
    with pytest.raises(diagnostic.DiagnosticCancelled):
        diagnostic.run_s3_diagnostic(con, study, cancel=lambda: True)
    messages = []
    result = diagnostic.run_s3_diagnostic(con, study, progress=lambda m, p: messages.append((m, p)))
    json.dumps(result, allow_nan=False)
    assert messages[-1] == ("S3 diagnostic complete", 100.0) and result["diagnostic_id"].startswith("WFS3-")


def test_the_labels_state_what_the_numbers_are_not(managed):
    con, _events, study = managed
    text = " ".join(diagnostic.run_s3_diagnostic(con, study)["labels"]).lower()
    for phrase in ("already frozen", "took no part in training", "not a bound", "historically examined", "not untouched", "only managed 3r", "evaluated once under s0"):
        assert phrase in text, phrase
