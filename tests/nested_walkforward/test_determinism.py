"""Determinism and reproducibility of the Level A study: ties, ordering, hash randomisation, empty sets, cancellation, failure, export.

Nothing here uses randomness in the study itself (there is none).  What is tested is that every ordering the code could observe by
accident (manifest order, dictionary order, set iteration under different ``PYTHONHASHSEED``, the other folds of the request) leaves
the selection, the digests and the study identity untouched.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from src.nested_walkforward.books import TradeCache
from src.nested_walkforward.engine import WalkForwardCancelled, WalkForwardRequest, run_walkforward
from src.nested_walkforward.manifest import CandidateEntry, Manifest, PROVENANCE_RETROSPECTIVE
from tests.nested_walkforward import audit_reference as ref
from tests.nested_walkforward import leakage_checks as lc
from tests.nested_walkforward.audit_world import (
    FIXED_500,
    abc_manifest,
    abc_world,
    dated_world,
    baseline_manifest,
    entries,
    tie_entries,
    tie_manifest,
    tie_world,
)
from src.research import research_v2_predicates as registry
from tests.nested_walkforward.leakage_checks import A, B, whole

BULL = registry.build_setup_definition(("direction.bullish",)).id        # the tie world's two candidates
BEAR = registry.build_setup_definition(("direction.bearish",)).id

ROOT = Path(__file__).resolve().parents[2]


def run(con, years, manifest, **kw):
    return run_walkforward(con, WalkForwardRequest(manifest, tuple(years)), **kw)


def stable(result: dict) -> str:
    return json.dumps({k: v for k, v in result.items() if k != "runtime_seconds"}, sort_keys=True, default=str)


@pytest.fixture(scope="module", autouse=True)
def _release_worlds():
    yield
    lc.close_worlds()


# --- exact ties ----------------------------------------------------------------------------------------------------------------------------

def test_an_exact_tie_is_decided_by_the_candidate_key_then_the_training_rank_then_the_exit_order():
    con = tie_world()
    try:
        fold = run(con, (2015,), tie_manifest())["folds"][0]
    finally:
        con.close()
    rows = {(r["setup_definition_id"], r["direction"]): r for r in fold["training"]["arms"]}
    tue, wed = rows[(BULL, "original")], rows[(BEAR, "original")]
    numbers = lambda r: (r["passed"], r["failed"], r["expired"], r["mean_ending_pnl"], r["support"])
    assert numbers(tue) == numbers(wed) and tue["passed"] > 0                       # the world really is an exact tie
    # the key the engine reports is the documented function of (definition, risk policy, direction); recompute it independently
    risk_id = tue["risk_policy_id"]
    key_of = lambda definition, direction: "WFC-" + ref.digest([definition, risk_id, direction])[:16]
    assert tue["candidate_key"] == key_of(BULL, "original") and wed["candidate_key"] == key_of(BEAR, "original")
    winner = min(tue["candidate_key"], wed["candidate_key"])
    assert fold["training"]["shortlist"] == sorted([tue["candidate_key"], wed["candidate_key"]])      # smaller key ranks first
    assert fold["training"]["tie_trace"][0]["separated_by"] == "candidate key (lexicographic)"
    # deployment: the two candidates tie again on the inner year, so the TRAINING RANK (not the key) decides, and Fixed 3R beats Fixed 2R on cents
    assert fold["frozen"]["candidate_key"] == winner and fold["frozen"]["exit_policy"] == "fixed_3r"
    inner_top = fold["inner"]["deployments"][:2]
    assert [r["exit_policy"] for r in inner_top] == ["fixed_3r", "managed_3r"] and inner_top[0]["mean_ending_pnl"] == inner_top[1]["mean_ending_pnl"]
    assert fold["inner"]["tie_trace"][0]["separated_by"] == "exit policy order"


def test_candidate_names_manifest_order_and_direction_order_change_nothing():
    con = tie_world()
    try:
        base = run(con, (2015, 2016), tie_manifest())
        permuted = tie_manifest(candidates=tie_entries()[::-1], directions=("reverse", "original"))
        other = run(con, (2015, 2016), permuted)
    finally:
        con.close()
    assert [whole(f) for f in base["folds"]] == [whole(f) for f in other["folds"]]
    assert base["study_id"] == other["study_id"] and base["request_id"] == other["request_id"]


# --- ordering and hash randomisation ----------------------------------------------------------------------------------------------------

def test_the_study_is_identical_under_different_hash_seeds():
    snippet = (
        "import sys, json, warnings\n"
        "warnings.filterwarnings('ignore')\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from tests.nested_walkforward.audit_world import abc_world, abc_manifest\n"
        "from src.nested_walkforward.engine import WalkForwardRequest, run_walkforward\n"
        "con, _ = abc_world()\n"
        "r = run_walkforward(con, WalkForwardRequest(abc_manifest(), (2015, 2016)))\n"
        "print(json.dumps({'study': r['study_id'], 'digests': [f['selection_digest'] for f in r['folds']],\n"
        "                  'fingerprints': [f['outer'].get('test_fingerprint') for f in r['folds']],\n"
        "                  'frozen': [f['frozen']['candidate_key'] for f in r['folds']]}))\n")
    outputs = []
    for seed in ("0", "4242"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run([sys.executable, "-c", snippet], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr[-2000:]
        outputs.append(json.loads(done.stdout.strip().splitlines()[-1]))
    con, _events = lc._WORLDS.get("base") or abc_world()
    try:
        here = run(con, (2015, 2016), abc_manifest())
    finally:
        if "base" not in lc._WORLDS:
            con.close()
    outputs.append({"study": here["study_id"], "digests": [f["selection_digest"] for f in here["folds"]],
                    "fingerprints": [f["outer"].get("test_fingerprint") for f in here["folds"]], "frozen": [f["frozen"]["candidate_key"] for f in here["folds"]]})
    assert outputs[0] == outputs[1] == outputs[2]


def reverse_keys(value):
    if isinstance(value, dict):
        return {k: reverse_keys(v) for k, v in reversed(list(value.items()))}
    if isinstance(value, list):
        return [reverse_keys(v) for v in value]
    return value


def test_dictionary_and_list_order_of_a_manifest_payload_never_changes_its_identity():
    manifest = abc_manifest()
    payload = manifest.to_dict()
    scrambled = reverse_keys(payload)
    scrambled["candidates"] = scrambled["candidates"][::-1]
    scrambled["directions"] = scrambled["directions"][::-1]
    again = Manifest.from_payload(scrambled)
    assert again.manifest_id() == manifest.manifest_id()
    assert WalkForwardRequest(again, (2016, 2015)).request_id == WalkForwardRequest(manifest, (2015, 2016)).request_id
    assert WalkForwardRequest.parse({"test_years": [2016, 2015], "manifest": scrambled}).request_id == WalkForwardRequest(manifest, (2015, 2016)).request_id


def test_a_fold_is_the_same_whichever_other_years_the_request_names():
    con, _events = abc_world()
    try:
        early = run(con, (2015, 2016), abc_manifest())
        late = run(con, (2016, 2017), abc_manifest())
        solo = run(con, (2016,), abc_manifest())
    finally:
        con.close()
    pick = lambda result: whole(next(f for f in result["folds"] if f["test_year"] == 2016))
    assert pick(early) == pick(late) == pick(solo)
    assert len({early["request_id"], late["request_id"], solo["request_id"]}) == 3          # but each request, and each study, is its own identity
    assert len({early["study_id"], late["study_id"], solo["study_id"]}) == 3


def test_a_source_edit_that_changes_a_replayed_trade_changes_the_identity_and_one_that_no_replay_reads_does_not():
    """Documented limitation: the identity hashes the trade books selection used and the outer book reported, not every raw bar."""
    base_con, _ = abc_world()
    edited_con, _ = abc_world()
    unread_con, _ = abc_world()
    try:
        base = run(base_con, (2015,), abc_manifest())
        # a bar that a replay reads (the first bar of a Wednesday win in 2014): the high no longer reaches the 3R target
        edited_con.execute("UPDATE bars_1m SET high = 5010.0 WHERE instrument = 'ES' AND CAST(ts_event AS DATE) = DATE '2014-03-05'")
        changed = run(edited_con, (2015,), abc_manifest())
        # a daily filler bar no replay reads
        unread_con.execute("UPDATE bars_1m SET high = high + 1 WHERE instrument = 'NQ' AND CAST(ts_event AS DATE) = DATE '2014-03-05'")
        same = run(unread_con, (2015,), abc_manifest())
    finally:
        for c in (base_con, edited_con, unread_con):
            c.close()
    assert changed["study_id"] != base["study_id"] and changed["folds"][0]["selection_digest"] != base["folds"][0]["selection_digest"]
    assert same["study_id"] == base["study_id"]


# --- empty sets, cancellation, failure, export ----------------------------------------------------------------------------------------

def test_a_candidate_set_with_no_opportunities_is_an_explicit_no_selection_and_not_an_error():
    nothing = CandidateEntry("friday", "no Friday events exist in this world", PROVENANCE_RETROSPECTIVE, predicate_ids=("weekday.fri",))
    con, _events = abc_world()
    try:
        result = run(con, (2015, 2016), abc_manifest(candidates=[nothing]))
    finally:
        con.close()
    for fold in result["folds"]:
        assert fold["state"] == "NO_SELECTION" and fold["no_selection_reason"] == "no training arm met the support floors"
        assert fold["frozen"] is None and fold["inner"]["selected"] is None and "test" not in fold["outer"]
        assert all(r["support"] == 0 and r["passed"] == 0 for r in fold["training"]["arms"])
    aggregate = result["aggregate"]
    assert aggregate["completed_folds"] == 0 and aggregate["no_selection_folds"] == [2015, 2016] and aggregate["selected_pooled_outer"] is None
    assert result["cache"]["events_replayed"] == {}                                           # not one event was replayed
    json.dumps(result, allow_nan=False)                                                       # strictly serialisable


@pytest.mark.parametrize("stage, marker", [("training", "training arm 2/"), ("inner validation", "inner validation"), ("outer", "outer test 2015")])
def test_cancellation_at_every_stage_publishes_nothing_and_leaves_no_state_behind(stage, marker):
    con, _events = abc_world()
    try:
        reference = run(con, (2015,), abc_manifest())
        flag = {"stop": False}

        def progress(message, pct):
            if marker in message:
                flag["stop"] = True

        with pytest.raises(WalkForwardCancelled):
            run(con, (2015,), abc_manifest(), progress=progress, cancel=lambda: flag["stop"])
        assert flag["stop"], f"the {stage} stage was never reached"
        again = run(con, (2015,), abc_manifest())                                                # nothing of the cancelled run survives
    finally:
        con.close()
    assert stable(again) == stable(reference)


def test_an_engine_failure_in_any_stage_propagates_and_returns_no_partial_result():
    con, _events = abc_world()
    try:
        real, calls = TradeCache.book, {"n": 0}

        def failing(self, *a, **kw):
            calls["n"] += 1
            if calls["n"] == 9:                                                                   # inside the inner stage
                raise RuntimeError("replay worker failed")
            return real(self, *a, **kw)

        with mock.patch.object(TradeCache, "book", failing):
            with pytest.raises(RuntimeError, match="replay worker failed"):
                run(con, (2015,), abc_manifest())
        assert calls["n"] >= 9
        again = run(con, (2015,), abc_manifest())
    finally:
        con.close()
    assert again["folds"][0]["state"] == "COMPLETE"


def test_the_result_is_natively_json_serialisable_and_survives_an_export_round_trip_unchanged():
    con, _events = abc_world()
    try:
        result = run(con, (2015, 2016), abc_manifest())
    finally:
        con.close()
    text = json.dumps(result, allow_nan=False)                                                    # no default=str: every value is native JSON
    assert json.loads(text) == json.loads(json.dumps(json.loads(text), allow_nan=False))
    reloaded = json.loads(text)
    assert reloaded["study_id"] == result["study_id"] and reloaded["folds"][0]["selection_digest"] == result["folds"][0]["selection_digest"]
    assert json.dumps(reloaded, sort_keys=True) == json.dumps(json.loads(json.dumps(result, sort_keys=True)), sort_keys=True)


def test_known_limitation_the_reference_arm_is_exported_with_a_fingerprint_but_is_not_part_of_the_study_identity():
    """nested-walkforward-v1 identities cover the frozen deployment's outer book only.  A change that touches nothing but the
    reference arm's outer trades moves the reported reference result and ``reference_fingerprint`` while ``study_id`` stays equal; folding it
    into the identity needs a versioned change, so this test pins the current contract."""
    from src.nested_walkforward.manifest import ReferenceArm
    manifest = abc_manifest(reference=ReferenceArm("C_thu", 0, "original", "fixed_2r"))
    same, _ = abc_world()
    other, _ = abc_world(outer={"Thu": lambda n: "D3"})                  # only the reference candidate's outer trades change
    try:
        a, b = run(same, (2015,), manifest), run(other, (2015,), manifest)
    finally:
        same.close()
        other.close()
    fa, fb = a["folds"][0], b["folds"][0]
    assert fa["frozen"] == fb["frozen"] and fa["outer"]["test_fingerprint"] == fb["outer"]["test_fingerprint"]
    assert fa["outer"]["reference"]["counts"] != fb["outer"]["reference"]["counts"]
    assert fa["outer"]["reference_fingerprint"] != fb["outer"]["reference_fingerprint"]
    assert a["study_id"] == b["study_id"]                                  # the documented gap: an auditor must compare reference_fingerprint too
