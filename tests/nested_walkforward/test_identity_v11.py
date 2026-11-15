"""``nested-walkforward-v1.1``: the study identity that also binds every fold's reference-arm outer book.

``nested-walkforward-v1`` hashes each fold's frozen-deployment outer book (``test_fingerprint``) but not the reference arm's
(``reference_fingerprint``): rewriting only the bars the reference arm uses changed its result and its fingerprint while ``study_id`` stayed.
v1.1 closes that gap and nothing else.  These tests pin the causal property (a reference-only scientific change MUST move the v1.1 identity
and MUST NOT move the v1 identity), pinned v1 request identities of the bundled default manifest, and that every other
field of a v1 and a v1.1 export is identical.  Nothing here touches ``data/``: worlds are in-memory DuckDB.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

from src.nested_walkforward import engine
from src.nested_walkforward.engine import WalkForwardRequest, run_walkforward, study_id_of, study_identity
from src.nested_walkforward.manifest import (
    IDENTITY_VERSION_V1_1,
    WALKFORWARD_VERSION,
    WALKFORWARD_VERSION_V1_1,
    WALKFORWARD_VERSIONS,
    ManifestError,
    ReferenceArm,
    SelectionRules,
    reference_manifest,
)
from tests.nested_walkforward.audit_world import abc_manifest, abc_world, entries

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("audit_nested_walkforward_export", ROOT / "scripts" / "audit_nested_walkforward_export.py")
auditor = importlib.util.module_from_spec(_spec)
sys.modules.setdefault(_spec.name, auditor)
_spec.loader.exec_module(auditor)

V1, V11 = WALKFORWARD_VERSION, WALKFORWARD_VERSION_V1_1
REF = ReferenceArm("C_thu", 0, "original", "fixed_2r")            # Thursday is never frozen in this world, so mutating it moves the reference book alone
YEARS = (2015, 2016)


def manifest(**kw):
    return abc_manifest(reference=REF, **kw)


def study(version, years=YEARS, man=None, **tables):
    """The strict-JSON export of a study of the A/B/C world; keyword arguments override a stage table (see ``abc_kind``)."""
    con, _events = abc_world(**tables)
    try:
        return json.loads(json.dumps(run_walkforward(con, WalkForwardRequest(man or manifest(), tuple(years), version)), allow_nan=False))
    finally:
        con.close()


def rebuilt(version, result):
    """The identity block and id recomputed from an export's own fold records by the production builder."""
    identity = study_identity(version, test_years=result["identity"]["test_years"], manifest=result["identity"]["manifest"],
                              manifest_id=result["identity"]["manifest_id"], folds=result["folds"],
                              versions={**result["identity"]["versions"], "walkforward": version})
    return identity, study_id_of(identity)


def fingerprints(result):
    return [(f["selection_digest"], f["outer"].get("test_fingerprint"), f["outer"].get("reference_fingerprint")) for f in result["folds"]]


@pytest.fixture(scope="module")
def runs():
    """Every study the tests compare, built once; ``<name>_1`` is v1, ``<name>_11`` is v1.1, from the same world."""
    out = {}
    scenarios = {
        "base": dict(years=YEARS),
        "ref15": dict(years=YEARS, outer={"Thu": lambda n: "D3"}),                  # only the 2015 reference book changes (fold 2015's outer year)
        "ref16": dict(years=YEARS, later={"Thu": lambda n: "W3"}),                  # only the 2016 reference book changes (fold 2016's outer year)
        "frozen15": dict(years=(2015,), outer={"Wed": lambda n: "W3"}),             # the frozen deployment's outer book changes
        "training": dict(years=(2015,), training={"Tue": lambda n: "D3"}),       # the selection side changes
        "inner": dict(years=(2015,), inner={"Wed": lambda n: "D3"}),
        "one": dict(years=(2015,)),
    }
    for name, spec in scenarios.items():
        spec = dict(spec)
        years = spec.pop("years")
        for tag, version in (("1", V1), ("11", V11)):
            out[f"{name}_{tag}"] = study(version, years, **spec)
    return out


# --- the version plumbing ---------------------------------------------------------------------------------------------------------------------

def test_v1_is_the_default_and_the_only_other_version_is_v1_1():
    assert WALKFORWARD_VERSIONS == ("nested-walkforward-v1", "nested-walkforward-v1.1") and WALKFORWARD_VERSION == "nested-walkforward-v1"
    request = WalkForwardRequest(reference_manifest(), (2015,))
    assert request.walkforward_version == V1 and request.to_dict()["walkforward_version"] == V1
    assert WalkForwardRequest.parse({"test_years": [2015]}).walkforward_version == V1                      # omitted -> v1: nothing opts in implicitly
    assert WalkForwardRequest.parse({"test_years": [2015], "walkforward_version": V11}).walkforward_version == V11


@pytest.mark.parametrize("bad", ["nested-walkforward-v2", "nested-walkforward-v1.2", "", "NESTED-WALKFORWARD-V1", None, 1, 1.1, ["nested-walkforward-v1.1"], True])
def test_an_unknown_or_malformed_version_is_refused(bad):
    with pytest.raises(ManifestError):
        WalkForwardRequest.parse({"test_years": [2015], "walkforward_version": bad})
    with pytest.raises(ManifestError):
        WalkForwardRequest(reference_manifest(), (2015,), bad)


def test_the_default_manifest_request_ids_are_pinned():
    """Regression pins: the identities of the bundled default manifest (computed without any data).

    Re-pinned for the public edition: the managed exit policy now uses the illustrative +2.25R arm level.
    """
    manifest_ = reference_manifest()
    assert manifest_.manifest_id() == "MAN-e5c6631f1d9fad38"
    assert WalkForwardRequest(manifest_, (2015,)).request_id == "WFN-05d4de23b293b5f4366c"
    assert WalkForwardRequest(manifest_, (2015, 2016)).request_id == "WFN-4fd242f9682a84b85b72"
    assert WalkForwardRequest(manifest_, (2015,), V1).request_id == WalkForwardRequest(manifest_, (2015,)).request_id          # spelling the default changes nothing


def test_v1_and_v1_1_requests_are_different_requests():
    manifest_ = reference_manifest()
    assert WalkForwardRequest(manifest_, (2015,), V11).request_id != WalkForwardRequest(manifest_, (2015,), V1).request_id
    assert WalkForwardRequest(manifest_, (2015,), V11).request_id == WalkForwardRequest(manifest_, (2015,), V11).request_id
    assert WalkForwardRequest(manifest_, (2015, 2016), V11).request_id != WalkForwardRequest(manifest_, (2015,), V11).request_id


def test_the_manifest_contract_is_the_same_under_both_versions(runs):
    """A version changes the identity contract, not the frozen candidate set: every MAN- id and manifest block is identical."""
    a, b = runs["base_1"], runs["base_11"]
    assert a["manifest"] == b["manifest"] and a["identity"]["manifest"] == b["identity"]["manifest"] and a["identity"]["manifest_id"] == b["identity"]["manifest_id"]


# --- the builder -----------------------------------------------------------------------------------------------------------------------------------

def test_the_builder_reproduces_the_engines_own_ids(runs):
    for name in ("base", "one", "ref15", "frozen15"):
        for tag, version in (("1", V1), ("11", V11)):
            result = runs[f"{name}_{tag}"]
            identity, study_id = rebuilt(version, result)
            assert identity == result["identity"] and study_id == result["study_id"], (name, version)


# --- v1.1 is deterministic and version-distinct ---------------------------------------------------------------------------------------------------

def test_the_same_v1_1_study_run_again_has_the_same_identity(runs):
    again = study(V11, YEARS)
    first = runs["base_11"]
    assert again["runtime_seconds"] != first["runtime_seconds"]                                            # two real runs: their clocks differ, their identities do not
    assert again["study_id"] == first["study_id"] and again["request_id"] == first["request_id"] and again["identity"] == first["identity"]
    assert fingerprints(again) == fingerprints(first)


def test_v1_1_ids_are_version_distinct_for_identical_scientific_results(runs):
    one, eleven = runs["base_1"], runs["base_11"]
    assert one["study_id"] != eleven["study_id"] and one["request_id"] != eleven["request_id"]
    assert fingerprints(one) == fingerprints(eleven)                                                       # same science, different identity contract
    assert eleven["identity"]["versions"]["walkforward"] == V11 and eleven["identity"]["identity_version"] == IDENTITY_VERSION_V1_1
    assert "identity_version" not in one["identity"] and one["identity"]["versions"]["walkforward"] == V1
    # the identity blocks could not hash alike even if a v1.1 block were stripped back to the v1 keys: the version string inside differs
    stripped = copy.deepcopy(eleven["identity"])
    del stripped["identity_version"]
    for row in stripped["folds"]:
        del row["reference_fingerprint"]
    assert study_id_of(stripped) != one["study_id"]


def leaf_paths(a, b, path="$"):
    if type(a) is not type(b):
        yield path
    elif isinstance(a, dict):
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                yield f"{path}.{key}"
            else:
                yield from leaf_paths(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, list):
        if len(a) != len(b):
            yield path + ".len"
        for i, (x, y) in enumerate(zip(a, b)):
            yield from leaf_paths(x, y, f"{path}[{i}]")
    elif a != b:
        yield path


def test_a_v1_and_a_v1_1_export_differ_only_in_the_identity_metadata(runs):
    """The whole export is compared; the whitelist of differing paths is exact (nothing missing, nothing extra)."""
    one, eleven = runs["base_1"], runs["base_11"]
    folds = len(one["folds"])
    allowed = {"$.study_id", "$.request_id", "$.request.walkforward_version", "$.plan.walkforward_version", "$.identity.versions.walkforward",
               "$.identity.identity_version", "$.runtime_seconds"} | {f"$.identity.folds[{i}].reference_fingerprint" for i in range(folds)}
    assert set(leaf_paths(one, eleven)) == allowed
    for i in range(folds):                                                                                   # the unchanged members of the identity, one by one
        a, b = one["identity"]["folds"][i], eleven["identity"]["folds"][i]
        assert {k: v for k, v in b.items() if k != "reference_fingerprint"} == a
        assert b["reference_fingerprint"] == eleven["folds"][i]["outer"]["reference_fingerprint"]
    for key in ("test_years", "manifest", "manifest_id"):
        assert one["identity"][key] == eleven["identity"][key]
    assert {k: v for k, v in eleven["identity"]["versions"].items() if k != "walkforward"} == {k: v for k, v in one["identity"]["versions"].items() if k != "walkforward"}


# --- the causal property: a reference-only change moves v1.1 and only v1.1 ---------------------------------------------------------------------------

@pytest.mark.parametrize("name, changed", [("ref15", 0), ("ref16", 1)], ids=["the 2015 reference book in a two-fold study", "the 2016 reference book in a two-fold study"])
def test_a_reference_only_change_moves_the_v1_1_identity_and_not_the_v1_identity(runs, name, changed):
    base1, base11, m1, m11 = runs["base_1"], runs["base_11"], runs[f"{name}_1"], runs[f"{name}_11"]
    for index in range(2):
        b, m = fingerprints(base11)[index], fingerprints(m11)[index]
        assert b[:2] == m[:2], "the selection side and the frozen deployment's outer book must be untouched"
        assert (b[2] != m[2]) == (index == changed), f"only fold {index} reference_fingerprint may move"
    assert m1["study_id"] == base1["study_id"], "v1 is blind to the reference book (the demonstrated defect)"
    assert m11["study_id"] != base11["study_id"], "v1.1 binds it"
    assert m1["request_id"] == base1["request_id"] and m11["request_id"] == base11["request_id"]            # the request did not change, the result did
    assert m1["folds"][changed]["outer"]["reference"] != base1["folds"][changed]["outer"]["reference"]        # a real change of the reference arm's result


def test_changing_the_frozen_deployments_book_moves_both_identities(runs):
    base1, base11, m1, m11 = runs["one_1"], runs["one_11"], runs["frozen15_1"], runs["frozen15_11"]
    assert fingerprints(base11)[0][0] == fingerprints(m11)[0][0] and fingerprints(base11)[0][1] != fingerprints(m11)[0][1]
    assert m1["study_id"] != base1["study_id"] and m11["study_id"] != base11["study_id"]


@pytest.mark.parametrize("name", ["training", "inner"])
def test_a_selection_side_change_moves_both_identities(runs, name):
    base1, base11, m1, m11 = runs["one_1"], runs["one_11"], runs[f"{name}_1"], runs[f"{name}_11"]
    assert fingerprints(base11)[0][0] != fingerprints(m11)[0][0]                                           # the selection digest moved
    assert m1["study_id"] != base1["study_id"] and m11["study_id"] != base11["study_id"]


def test_a_changed_manifest_or_version_contract_moves_the_identity(runs):
    base = runs["one_11"]

    def edited(change):
        identity = copy.deepcopy(base["identity"])
        change(identity)
        return study_id_of(identity)

    assert edited(lambda i: None) == base["study_id"]
    moved = {edited(lambda i: i["manifest"]["selection"].__setitem__("min_starts", 21)),             # a floor
             edited(lambda i: i.__setitem__("manifest_id", "MAN-0000000000000000")),                  # the manifest identity
             edited(lambda i: i["versions"].__setitem__("prop_simulator", "3")),                      # the simulator contract
             edited(lambda i: i["versions"].__setitem__("window_days", 31)),
             edited(lambda i: i.__setitem__("test_years", [2014])),
             edited(lambda i: i["manifest"]["account"].__setitem__("max_loss_usd", 2500.0))}
    assert len(moved) == 6 and base["study_id"] not in moved


def test_each_fold_of_a_multi_fold_study_is_bound_individually(runs):
    base = runs["base_11"]
    ids = {study_id_of(rebuilt(V11, base)[0])}
    for fold in range(len(base["folds"])):
        for key in ("selection_digest", "test_fingerprint", "reference_fingerprint"):
            tampered = copy.deepcopy(base)
            holder = tampered["folds"][fold] if key == "selection_digest" else tampered["folds"][fold]["outer"]
            holder[key] = "0" * 64
            ids.add(rebuilt(V11, tampered)[1])
    assert len(ids) == 1 + 3 * len(base["folds"])                                                           # every one of the six edits gives a different, new id


# --- telemetry, ordering and one/multi-fold -----------------------------------------------------------------------------------------------------

def test_runtime_progress_and_cache_telemetry_do_not_enter_the_identity(runs):
    base = runs["base_11"]
    other = copy.deepcopy(base)
    other["runtime_seconds"] = 12345.0
    other["cache"] = {"events_replayed": {"x": 1}, "cached_outcomes": 1}
    other["notices"] = ["something else"]
    other["plan"]["size"]["workload"] = "large"
    for fold in other["folds"]:
        fold["warnings"] = ["telemetry"]
        fold["outer"]["test"]["mean_ending_pnl"] += 1.0                                                     # a derived number; the BOOK is what the fingerprint binds
    assert rebuilt(V11, other)[1] == base["study_id"]


def test_dictionary_and_candidate_order_do_not_change_the_identity(runs):
    base = runs["one_11"]
    shuffled = copy.deepcopy(base)
    rng = random.Random(7)

    def reorder(node):
        if isinstance(node, dict):
            items = list(node.items())
            rng.shuffle(items)
            return {k: reorder(v) for k, v in items}
        if isinstance(node, list):
            return [reorder(v) for v in node]
        return node

    shuffled["folds"] = reorder(shuffled["folds"])
    assert rebuilt(V11, shuffled)[1] == base["study_id"]
    reversed_candidates = study(V11, (2015,), man=manifest(candidates=list(reversed(entries()))))
    assert reversed_candidates["study_id"] == base["study_id"] and reversed_candidates["request_id"] == base["request_id"]


def test_one_fold_and_multi_fold_identities_bind_every_fold(runs):
    one, two = runs["one_11"], runs["base_11"]
    assert len(one["identity"]["folds"]) == 1 and len(two["identity"]["folds"]) == 2
    assert two["identity"]["folds"][0] == one["identity"]["folds"][0]                                       # a fold's row does not depend on the other folds requested
    assert one["study_id"] != two["study_id"] and one["request_id"] != two["request_id"]


# --- malformed or missing fingerprints are refused by v1.1 ----------------------------------------------------------------------------------------

BAD_FINGERPRINTS = [None, "", "abc", "A" * 64, "g" * 64, "0" * 63, "0" * 65, 123, ["0" * 64], {"x": "0" * 64}, True]


@pytest.mark.parametrize("bad", BAD_FINGERPRINTS, ids=lambda v: repr(v)[:20])
def test_v1_1_refuses_a_missing_or_malformed_reference_fingerprint(runs, bad):
    broken = copy.deepcopy(runs["base_11"])
    broken["folds"][1]["outer"]["reference_fingerprint"] = bad
    with pytest.raises(ManifestError, match="reference_fingerprint"):
        rebuilt(V11, broken)
    assert rebuilt(V1, broken)[1] == runs["base_1"]["study_id"], "v1 never read the field"


def test_v1_1_refuses_a_fold_with_no_reference_fingerprint_key(runs):
    broken = copy.deepcopy(runs["base_11"])
    del broken["folds"][0]["outer"]["reference_fingerprint"]
    with pytest.raises(ManifestError, match="reference_fingerprint"):
        rebuilt(V11, broken)


def test_a_manifest_without_a_reference_arm_binds_none_and_refuses_a_stray_fingerprint():
    result = study(V11, (2015,), man=abc_manifest())
    assert result["identity"]["folds"][0]["reference_fingerprint"] is None and "reference" not in result["folds"][0]["outer"]
    assert auditor.audit(result).findings == []
    stray = copy.deepcopy(result)
    stray["folds"][0]["outer"]["reference_fingerprint"] = "0" * 64
    with pytest.raises(ManifestError, match="reference_fingerprint"):
        rebuilt(V11, stray)


def test_the_test_fingerprint_is_required_exactly_when_the_fold_is_complete():
    selection = SelectionRules(shortlist_size=2, min_training_support=40, min_inner_support=60, min_starts=20, min_training_years=1)   # a NO_SELECTION world
    result = study(V11, (2015, 2016), man=manifest(selection=selection))
    states = {f["state"] for f in result["folds"]}
    assert "NO_SELECTION" in states
    assert all(f["outer"].get("test_fingerprint") is None and _is_hex(f["outer"]["reference_fingerprint"]) for f in result["folds"] if f["state"] == "NO_SELECTION")
    assert auditor.audit(result).findings == [] and rebuilt(V11, result)[1] == result["study_id"]
    forged = copy.deepcopy(result)
    next(f for f in forged["folds"] if f["state"] == "NO_SELECTION")["outer"]["test_fingerprint"] = "0" * 64
    with pytest.raises(ManifestError, match="test_fingerprint"):
        rebuilt(V11, forged)
    complete = study(V11, (2015,))
    assert complete["folds"][0]["state"] == "COMPLETE"
    complete["folds"][0]["outer"]["test_fingerprint"] = None                                                # a COMPLETE fold must carry its frozen book's fingerprint
    with pytest.raises(ManifestError, match="test_fingerprint"):
        rebuilt(V11, complete)


def _is_hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


# --- the independent auditor reads both contracts -----------------------------------------------------------------------------------------------

def test_the_auditor_accepts_honest_v1_and_v1_1_exports(runs):
    for name in ("base_1", "base_11", "one_1", "one_11", "ref15_1", "ref15_11", "frozen15_11"):
        report = auditor.audit(runs[name])
        assert report.findings == [] and report.checks > 40, (name, report.findings)


def v11_tamper(runs_, edit, base="base_11"):
    payload = copy.deepcopy(runs_[base])
    edit(payload)
    return auditor.audit(payload)


V11_TAMPERS = [
    ("the fold's reference_fingerprint is changed, the identity is not",
     lambda p: p["folds"][0]["outer"].__setitem__("reference_fingerprint", "1" * 64), {"identity"}),
    ("the fold's reference_fingerprint is changed and the study id is re-signed, the identity row is not",
     lambda p: (p["folds"][1]["outer"].__setitem__("reference_fingerprint", "2" * 64), p.__setitem__("study_id", "WFN-" + auditor.digest(p["identity"])[:20])), {"identity"}),
    ("the identity row is changed to match, the study id is not",
     lambda p: (p["folds"][0]["outer"].__setitem__("reference_fingerprint", "3" * 64), p["identity"]["folds"][0].__setitem__("reference_fingerprint", "3" * 64)), {"identity"}),
    ("everything is consistent but the study id is replaced", lambda p: p.__setitem__("study_id", "WFN-" + "0" * 20), {"identity"}),
    ("the fold record loses its reference_fingerprint", lambda p: p["folds"][0]["outer"].pop("reference_fingerprint"), {"identity"}),
    ("the identity row loses its reference_fingerprint", lambda p: p["identity"]["folds"][0].pop("reference_fingerprint"), {"identity"}),
    ("the reference_fingerprint is upper case", lambda p: (p["folds"][0]["outer"].__setitem__("reference_fingerprint", p["folds"][0]["outer"]["reference_fingerprint"].upper()),
                                                          p["identity"]["folds"][0].__setitem__("reference_fingerprint", p["identity"]["folds"][0]["reference_fingerprint"].upper())), {"identity"}),
    ("the reference_fingerprint is truncated", lambda p: (p["folds"][0]["outer"].__setitem__("reference_fingerprint", "abc"), p["identity"]["folds"][0].__setitem__("reference_fingerprint", "abc")), {"identity"}),
    ("the identity_version marker is removed", lambda p: p["identity"].pop("identity_version"), {"identity"}),
    ("the identity_version marker names another contract", lambda p: p["identity"].__setitem__("identity_version", "nested-wf-identity-v1"), {"identity"}),
    ("the identity claims v1.1 while the request says v1", lambda p: p["request"].__setitem__("walkforward_version", V1), {"identity"}),
    ("the plan names another version", lambda p: p["plan"].__setitem__("walkforward_version", V1), {"identity"}),
    ("the export is relabelled v1 (v1.1 keys remain)", lambda p: p["identity"]["versions"].__setitem__("walkforward", V1), {"identity"}),
    ("an unknown version is declared", lambda p: p["identity"]["versions"].__setitem__("walkforward", "nested-walkforward-v9"), {"identity"}),
    ("a stray key is added to the identity block", lambda p: p["identity"].__setitem__("telemetry", {"runtime_seconds": 1.0}), {"identity"}),
    ("a test_fingerprint is removed from a COMPLETE fold", lambda p: (p["folds"][0]["outer"].__setitem__("test_fingerprint", None), p["identity"]["folds"][0].__setitem__("test_fingerprint", None)), {"identity"}),
]


@pytest.mark.parametrize("label, edit, expected", V11_TAMPERS, ids=[t[0] for t in V11_TAMPERS])
def test_every_v1_1_identity_tamper_is_reported(runs, label, edit, expected):
    report = v11_tamper(runs, edit)
    assert report.findings, f"nothing reported for: {label}"
    assert report.categories & expected, (label, sorted(report.categories))



# --- a forger who RE-SIGNS the study id: only the identity-contract checks can object --------------------------------------------------------------------
#
# Editing the identity and leaving the study id alone is caught by the digest check.  A forger who recomputes the id from the edited identity passes that
# check, so each of these edits must be caught by the auditor's own contract checks (key sets, markers, formats, agreement with the fold record).

def resign(payload):
    payload["study_id"] = "WFN-" + auditor.digest(payload["identity"])[:20]


def set_both(payload, fold, key, value):
    """Change a fingerprint in the fold record AND in the identity row (so they agree)."""
    payload["folds"][fold]["outer"][key] = value
    payload["identity"]["folds"][fold][key] = value


@pytest.fixture(scope="module")
def special_runs():
    no_reference = study(V11, (2015,), man=abc_manifest())
    selection = SelectionRules(shortlist_size=2, min_training_support=40, min_inner_support=60, min_starts=20, min_training_years=1)
    no_selection = study(V11, (2015, 2016), man=manifest(selection=selection))
    assert any(f["state"] == "NO_SELECTION" for f in no_selection["folds"])
    return {"no_reference": no_reference, "no_selection": no_selection}


RESIGNED = [
    ("an upper-case reference_fingerprint", "base_11", lambda p: set_both(p, 0, "reference_fingerprint", p["folds"][0]["outer"]["reference_fingerprint"].upper())),
    ("a truncated reference_fingerprint", "base_11", lambda p: set_both(p, 0, "reference_fingerprint", "abc")),
    ("a non-string reference_fingerprint", "base_11", lambda p: set_both(p, 1, "reference_fingerprint", 7)),
    ("an erased reference_fingerprint although the manifest names a reference arm", "base_11", lambda p: set_both(p, 0, "reference_fingerprint", None)),
    ("an erased test_fingerprint on a COMPLETE fold", "base_11", lambda p: set_both(p, 0, "test_fingerprint", None)),
    ("a malformed test_fingerprint on a COMPLETE fold", "base_11", lambda p: set_both(p, 1, "test_fingerprint", "xyz")),
    ("a stray key in the identity block", "base_11", lambda p: p["identity"].__setitem__("telemetry", {"runtime_seconds": 1.0})),
    ("a stray key in an identity row", "base_11", lambda p: p["identity"]["folds"][0].__setitem__("runtime_seconds", 1.0)),
    ("the identity row loses its reference_fingerprint key", "base_11", lambda p: p["identity"]["folds"][0].pop("reference_fingerprint")),
    ("the identity_version marker removed", "base_11", lambda p: p["identity"].pop("identity_version")),
    ("the identity_version marker naming another contract", "base_11", lambda p: p["identity"].__setitem__("identity_version", "nested-wf-identity-v1")),
    ("an unknown version declared in the identity and the request", "base_11",
     lambda p: (p["identity"]["versions"].__setitem__("walkforward", "nested-walkforward-v9"), p["request"].__setitem__("walkforward_version", "nested-walkforward-v9"))),
    ("a fold row bound to another fold record's reference book", "base_11", lambda p: p["identity"]["folds"][0].__setitem__("reference_fingerprint", p["folds"][1]["outer"]["reference_fingerprint"])),
]


@pytest.mark.parametrize("label, base, edit", RESIGNED, ids=[t[0] for t in RESIGNED])
def test_a_resigned_identity_edit_is_still_reported(runs, label, base, edit):
    payload = copy.deepcopy(runs[base])
    edit(payload)
    resign(payload)
    report = auditor.audit(payload)
    assert "identity" in report.categories, f"nothing reported for: {label}"
    assert all(path[0] != "identity" or "study_id" not in path[1] for path in report.findings), "the study id was re-signed: its digest check cannot be what fired"


def test_a_stray_reference_fingerprint_is_reported_when_the_manifest_names_no_reference_arm(special_runs):
    payload = copy.deepcopy(special_runs["no_reference"])
    assert auditor.audit(payload).findings == []
    set_both(payload, 0, "reference_fingerprint", "0" * 64)
    resign(payload)
    assert "identity" in auditor.audit(payload).categories


def test_a_test_fingerprint_is_reported_on_a_no_selection_fold_and_missing_on_a_complete_one(special_runs):
    payload = copy.deepcopy(special_runs["no_selection"])
    assert auditor.audit(payload).findings == []
    index = next(i for i, f in enumerate(payload["folds"]) if f["state"] == "NO_SELECTION")
    set_both(payload, index, "test_fingerprint", "0" * 64)
    resign(payload)
    assert "identity" in auditor.audit(payload).categories


def test_a_v1_export_relabelled_v1_1_is_reported(runs):
    payload = copy.deepcopy(runs["base_1"])
    payload["identity"]["versions"]["walkforward"] = V11
    payload["request"]["walkforward_version"] = V11
    payload["study_id"] = "WFN-" + auditor.digest(payload["identity"])[:20]
    assert "identity" in auditor.audit(payload).categories                                                   # its identity lacks every v1.1 key


def test_a_changed_reference_fingerprint_is_invisible_to_a_v1_export_and_visible_to_a_v1_1_export(runs):
    """The defect in one assertion: the v1 contract cannot notice it, the v1.1 contract does."""
    v1, v11 = copy.deepcopy(runs["base_1"]), copy.deepcopy(runs["base_11"])
    v1["folds"][0]["outer"]["reference_fingerprint"] = "4" * 64
    v11["folds"][0]["outer"]["reference_fingerprint"] = "4" * 64
    assert auditor.audit(v1).findings == []
    assert "identity" in auditor.audit(v11).categories


def test_the_auditor_still_checks_the_selection_side_of_a_v1_1_export(runs):
    payload = copy.deepcopy(runs["base_11"])
    payload["folds"][0]["selection_digest"] = "f" * 64
    assert {"digest", "identity"} & auditor.audit(payload).categories


def test_the_s3_diagnostic_reads_v1_results_only_and_says_so(runs):
    from src.nested_walkforward.s3_diagnostic import run_s3_diagnostic
    with pytest.raises(ManifestError, match="nested-walkforward-v1"):
        run_s3_diagnostic(None, runs["base_11"])
