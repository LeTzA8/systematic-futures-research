"""Independent audit of an exported nested walk-forward (Level A) study: re-derive what the study claims from the JSON alone.

    python scripts/audit_nested_walkforward_export.py WFN-....json [--sessions sessions.json] [--coverage-sessions raw.json] [--quiet]

The auditor imports NOTHING from ``src`` (standard library only), so it shares no code with the engine it audits.  It re-implements
the documented rules and checks the export against them:

* fold geometry          training = first covered session .. Dec 31 of Y-2, inner = Y-1, outer = Y; contiguous; the cut-off is the
                         end of the inner year; ``fold_id`` recomputed
* eligible account starts every outer start lies in the outer year, its whole 30-day path ends inside it, starts are unique and
                         chronological, the list is complete against an independent CME session calendar, and its count and SHA-256
                         equal what the study recorded.  With ``--sessions`` the outer start list is also compared EXACTLY with the
                         list this auditor derives itself (see "Session lists" below)
* ranking                the training and deployment tables re-ranked with comparators written from the documented rule, aliases, floors,
                         shortlist, selected deployment and the NO_SELECTION reason all re-derived from the exported numbers
* digests                ``selection_digest`` recomputed from the exported selection view and inputs, ``study_id`` from the identity
* identity contract      ``nested-walkforward-v1`` (the historical contract: per fold the selection digest and the frozen deployment's outer
                         ``test_fingerprint``) and ``nested-walkforward-v1.1`` (the same plus each fold's ``reference_fingerprint`` and an
                         ``identity_version`` marker) are both recognised; the identity block must carry exactly the keys of its version, the
                         request and the plan must name the same version, and for v1.1 the identity row must bind the SAME reference
                         fingerprint as the fold record, a well-formed 64-hex value whenever the manifest names a reference arm.  Recomputing
                         an identity from an exported fingerprint proves the identity BINDING only; that the fingerprint equals the real
                         market replay is a separate check that needs the data and the engine (the Windows audits re-derive the books).
* reported scores        outer pass / fail / expiry counts, mean ending P&L and trades re-tallied from the per-start list
* aggregation            pooled outer totals re-summed

Session lists.  ``--sessions`` is a JSON list of ISO dates: the session dates that actually have market bars, extracted from the data by
an independent query, RESTRICTED to the frozen start-calendar convention (weekdays except New Year's Day and Christmas, observed on the
adjacent weekday, and Good Friday).  These are the days an account may START on.  The auditor also needs to know how far the data reaches
for each segment: the engine hands a segment the coverage ``min(segment end, last bar session on or before the segment end)`` and admits a
start only when its whole 30-calendar-day window ``[D, D + 29]`` ends on or before that date.  So the last admissible start of a segment
that ends on a Saturday (2016-12-31) or on a day without bars (2014-12-31) is 29 days before the last SESSION, not before the segment end.
By default the auditor takes the last session on or before the segment end from the ``--sessions`` list itself; it never infers coverage
from the exported starts.  ``--coverage-sessions`` optionally supplies the RAW bar sessions (every session with a bar, unrestricted) for
that coverage only: use it when a bar session exists that the frozen calendar does not use as a start day (for example 2021-12-31, a
New-Year's-observed Friday with bars) so that the coverage matches the engine's.  A list with no session inside a segment means empty
coverage and is a finding, never permission to accept any start list.  Passing the raw list as ``--sessions`` is a diagnostic: it holds
days the frozen calendar excludes (partial Good Friday sessions, one-bar Sunday strays) and reports them as start-list differences.

It cannot re-run the market replay or the account simulator (that needs the data and the engine); what it proves is that the numbers
the study reports are internally consistent, obey the frozen selection rule, and could not have used a window that leaves its
segment.  Exit status 0: no finding.  1: at least one finding (listed).  2: the file could not be read.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import cmp_to_key
import hashlib
import json
import re
import sys
from typing import Any, Optional, Sequence

WINDOW_DAYS = 30
WALKFORWARD_V1 = "nested-walkforward-v1"
WALKFORWARD_V1_1 = "nested-walkforward-v1.1"
IDENTITY_V1_1 = "nested-wf-identity-v1.1"
HEX64 = re.compile(r"^[0-9a-f]{64}$")
IDENTITY_KEYS = {WALKFORWARD_V1: {"test_years", "manifest", "manifest_id", "folds", "versions"},
                 WALKFORWARD_V1_1: {"test_years", "manifest", "manifest_id", "folds", "versions", "identity_version"}}
IDENTITY_ROW_KEYS = {WALKFORWARD_V1: {"fold_id", "selection_digest", "test_fingerprint", "starts"},
                     WALKFORWARD_V1_1: {"fold_id", "selection_digest", "test_fingerprint", "reference_fingerprint", "starts"}}
EXIT_ORDER = ("fixed_2r", "fixed_3r", "managed_3r")
TARGET_R = {"fixed_2r": 2.0, "fixed_3r": 3.0, "managed_3r": 3.0}
STATUSES = ("PASSED", "FAILED", "EXPIRED")
PRESENTATION_KEYS = frozenset({"entry", "setup", "risk", "rationale", "name", "label"})
RANK_NAMES = ("passed (more)", "failed (fewer)", "mean ending P&L cents (higher)", "support (more)", "candidate key (lexicographic)")


# --- the report --------------------------------------------------------------------------------------------------------------------


@dataclass
class Report:
    findings: list[tuple[str, str, str]] = field(default_factory=list)       # (category, where, message)
    checks: int = 0

    def check(self, ok: bool, category: str, where: str, message: str) -> bool:
        self.checks += 1
        if not ok:
            self.findings.append((category, where, message))
        return bool(ok)

    @property
    def categories(self) -> set[str]:
        return {c for c, _w, _m in self.findings}


# --- digests (the documented definition: SHA-256 of canonical JSON) --------------------------------------------------------------------


def stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def semantic(value: Any) -> Any:
    """Identity and digests hash what a thing IS: display names and prose are dropped, recursively."""
    if isinstance(value, dict):
        return {k: semantic(v) for k, v in value.items() if k not in PRESENTATION_KEYS}
    if isinstance(value, (list, tuple)):
        return [semantic(v) for v in value]
    return value


# --- calendar (written here; Gregorian Easter by the anonymous algorithm) ------------------------------------------------------------------


def easter_sunday(year: int) -> date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    return date(year, month, day + 1)


def observed(day: date) -> date:
    return day - timedelta(days=1) if day.weekday() == 5 else day + timedelta(days=1) if day.weekday() == 6 else day


def sessions_between(first: date, last: date) -> list[date]:
    """Weekdays except New Year's Day and Christmas Day (observed on the adjacent weekday) and Good Friday."""
    closed = set()
    for year in range(first.year - 1, last.year + 2):
        closed |= {observed(date(year, 1, 1)), observed(date(year, 12, 25)), easter_sunday(year) - timedelta(days=2)}
    out, day = [], first
    while day <= last:
        if day.weekday() < 5 and day not in closed:
            out.append(day)
        day += timedelta(days=1)
    return out


def last_covered_session(coverage: Sequence[date], segment_end: date) -> Optional[date]:
    """The last session on or before ``segment_end`` in ``coverage`` (None when the list has none)."""
    earlier = [d for d in coverage if d <= segment_end]
    return max(earlier) if earlier else None


def expected_starts(sessions: Sequence[date], segment_start: date, segment_end: date,
                    coverage: Optional[Sequence[date]] = None) -> tuple[list[date], Optional[date]]:
    """(starts, effective coverage end) the frozen rule admits in ``[segment_start, segment_end]``.

    A start ``D`` is admitted when it is a supplied session on or after the segment start and its whole 30-calendar-day window
    ``[D, D + 29]`` ends on or before ``effective_end = min(segment_end, last coverage session on or before segment_end)``.
    ``coverage`` defaults to ``sessions``.  The end is never taken from an exported start.  If the coverage list has no session inside
    the segment the coverage is EMPTY and ``(([]), None)`` comes back: that is a different situation from a valid shorter coverage and
    the caller must not treat it as permission to accept any start list.
    """
    last = last_covered_session(sessions if coverage is None else coverage, segment_end)
    if last is None or last < segment_start:
        return [], None
    effective_end = min(segment_end, last)
    latest_start = effective_end - timedelta(days=WINDOW_DAYS - 1)
    return [d for d in sessions if segment_start <= d <= latest_start], effective_end


# --- ranking (comparators written from the documented sentence) ----------------------------------------------------------------------------


def _cmp(a: Any, b: Any) -> int:
    return (a > b) - (a < b)


def cents(value: float) -> int:
    return int(round(value * 100))


def _numbers(x: dict, y: dict) -> int:
    if x["passed"] != y["passed"]:
        return _cmp(y["passed"], x["passed"])
    if x["failed"] != y["failed"]:
        return _cmp(x["failed"], y["failed"])
    if cents(x["mean_ending_pnl"]) != cents(y["mean_ending_pnl"]):
        return _cmp(cents(y["mean_ending_pnl"]), cents(x["mean_ending_pnl"]))
    if x["support"] != y["support"]:
        return _cmp(y["support"], x["support"])
    return 0


def compare_training(x: dict, y: dict) -> int:
    return _numbers(x, y) or _cmp(x["candidate_key"], y["candidate_key"])


def compare_deployment(x: dict, y: dict) -> int:
    first = _numbers(x, y)
    if first:
        return first
    if x["training_rank"] != y["training_rank"]:
        return _cmp(x["training_rank"], y["training_rank"])
    if x["exit_policy"] != y["exit_policy"]:
        return _cmp(EXIT_ORDER.index(x["exit_policy"]), EXIT_ORDER.index(y["exit_policy"]))
    return _cmp(x["candidate_key"], y["candidate_key"])


# --- the audit -----------------------------------------------------------------------------------------------------------------------------


def iso(value: str) -> date:
    return date.fromisoformat(value)


def audit(payload: dict, sessions: Optional[Sequence[str]] = None, coverage_sessions: Optional[Sequence[str]] = None) -> Report:
    r = Report()
    try:
        _audit(payload, sessions, r, coverage_sessions)
    except (KeyError, TypeError, ValueError, IndexError) as exc:          # a malformed export is itself a finding
        r.check(False, "structure", "export", f"the export does not have the documented structure: {type(exc).__name__}: {exc}")
    return r


def _audit(payload: dict, sessions: Optional[Sequence[str]], r: Report, coverage_sessions: Optional[Sequence[str]] = None) -> None:
    manifest = payload["manifest"]
    rules = manifest["selection"]
    folds = payload["folds"]
    calendar = None if sessions is None else sorted({iso(s) for s in sessions})
    coverage = None if coverage_sessions is None else sorted({iso(s) for s in coverage_sessions})
    if coverage is not None:
        r.check(calendar is not None, "starts", "inputs", "--coverage-sessions only qualifies a --sessions list: give both or neither")

    years = [f["test_year"] for f in folds]
    r.check(years == sorted(set(years)) and years == payload["request"]["test_years"] == payload["identity"]["test_years"],
            "identity", "request", "the folds, the request and the identity must name the same sorted unique test years")
    r.check(payload["identity"]["manifest_id"] == manifest["manifest_id"], "identity", "manifest", "manifest id differs between identity and manifest")
    r.check(payload["study_id"] == "WFN-" + digest(payload["identity"])[:20], "identity", "study_id", "study_id is not the digest of the identity block")
    r.check(len(manifest["arms"]) == len(manifest["candidates"]) * len(manifest["risk_policies"]) * len(manifest["directions"]), "manifest", "arms",
            "the number of arms is not candidates x risk policies x directions")
    r.check(len(payload["identity"]["folds"]) == len(folds), "identity", "folds", "identity lists a different number of folds")
    _identity_contract(payload, folds, manifest, r)

    first_training_start = None
    for index, fold in enumerate(folds):
        where = f"fold {fold['test_year']}"
        year = fold["test_year"]
        training, inner, outer_seg = fold["training"]["segment"], fold["inner"]["segment"], fold["outer"]["segment"]

        # geometry
        t_start, t_end = iso(training["start"]), iso(training["end"])
        first_training_start = first_training_start or t_start
        r.check(t_start == first_training_start, "geometry", where, "training must begin at the first covered session in every fold")
        r.check(t_end == date(year - 2, 12, 31), "geometry", where, f"training must end on 31 Dec {year - 2}, not {training['end']}")
        r.check((iso(inner["start"]), iso(inner["end"])) == (date(year - 1, 1, 1), date(year - 1, 12, 31)), "geometry", where, "inner must be the calendar year before the test year")
        r.check((iso(outer_seg["start"]), iso(outer_seg["end"])) == (date(year, 1, 1), date(year, 12, 31)), "geometry", where, "outer must be the test calendar year")
        r.check(iso(inner["start"]) == t_end + timedelta(days=1) and iso(outer_seg["start"]) == iso(inner["end"]) + timedelta(days=1), "geometry", where,
                "segments must be contiguous and not overlap")
        r.check(fold["selection_cutoff"] == inner["end"], "geometry", where, "the selection cut-off must be the last day of the inner year")
        r.check((t_end - t_start).days >= 365.25 * rules["min_training_years"], "geometry", where, "training is shorter than the manifest's minimum")
        r.check(fold["fold_id"] == "FOLD-" + digest([training, inner, outer_seg])[:12], "identity", where, "fold_id is not the digest of the three segments")

        # starts
        for name, segment in (("training", training), ("inner", inner), ("outer", outer_seg)):
            block = fold["starts"][name]
            r.check(isinstance(block["count"], int) and block["count"] >= 0, "starts", f"{where} {name}", "start count missing")
        identity_row = payload["identity"]["folds"][index]
        r.check(identity_row["fold_id"] == fold["fold_id"] and identity_row["selection_digest"] == fold["selection_digest"]
                and identity_row["test_fingerprint"] == fold["outer"].get("test_fingerprint") and identity_row["starts"] == fold["starts"],
                "identity", where, "the identity block disagrees with the fold record")

        _training_stage(fold, rules, where, r)
        selected = _inner_stage(fold, rules, where, r)
        _freeze(fold, selected, rules, where, r)
        _digest(fold, manifest["manifest_id"], where, r)
        _outer(fold, outer_seg, calendar, where, r, coverage)

    _aggregate(payload, r)


def _is_hex64(value: Any) -> bool:
    return isinstance(value, str) and HEX64.match(value) is not None


def _identity_contract(payload: dict, folds: list, manifest: dict, r: Report) -> None:
    """The identity block must be exactly what its declared version hashes (v1: historical; v1.1: reference-complete)."""
    identity = payload["identity"]
    version = identity["versions"]["walkforward"]
    if not r.check(version in IDENTITY_KEYS, "identity", "version", f"unsupported walk-forward version {version!r}: this auditor reads {sorted(IDENTITY_KEYS)}"):
        return
    r.check(payload["request"].get("walkforward_version") == version and payload.get("plan", {}).get("walkforward_version", version) == version,
            "identity", "version", "the request, the plan and the identity name different walk-forward versions")
    r.check(set(identity) == IDENTITY_KEYS[version], "identity", "version",
            f"the identity block does not carry exactly the {version} keys (extra {sorted(set(identity) - IDENTITY_KEYS[version])}, missing {sorted(IDENTITY_KEYS[version] - set(identity))})")
    r.check(all(isinstance(row, dict) and set(row) == IDENTITY_ROW_KEYS[version] for row in identity["folds"]), "identity", "version",
            f"an identity fold row does not carry exactly the {version} keys")
    if version != WALKFORWARD_V1_1:
        return
    r.check(identity.get("identity_version") == IDENTITY_V1_1, "identity", "version", f"a {version} identity must declare identity_version {IDENTITY_V1_1!r}")
    names_reference = manifest.get("reference") is not None
    for fold, row in zip(folds, identity["folds"]):
        where = f"fold {fold['test_year']}"
        recorded = fold["outer"].get("reference_fingerprint")
        r.check(_is_hex64(recorded) if names_reference else recorded is None, "identity", where,
                "reference_fingerprint must be a 64-hex digest exactly when the manifest names a reference arm (and absent otherwise)")
        r.check(row.get("reference_fingerprint") == recorded, "identity", where, "the identity binds a different reference_fingerprint than the fold record carries")
        complete = fold["state"] == "COMPLETE"
        tested = fold["outer"].get("test_fingerprint")
        r.check(_is_hex64(tested) if complete else tested is None, "identity", where, "test_fingerprint must be a 64-hex digest exactly when the fold is COMPLETE")


def _training_stage(fold: dict, rules: dict, where: str, r: Report) -> None:
    stage = fold["training"]
    arms = stage["arms"]
    r.check(stage["exit_policy"] == "fixed_2r", "rule", where, "training must rank at Fixed 2R")
    by_key = {a["candidate_key"]: a for a in arms}
    r.check(len(by_key) == len(arms), "rule", where, "duplicate candidate keys in the training table")
    for a in arms:
        r.check(a["candidate_key"] == "WFC-" + digest([a["setup_definition_id"], a["risk_policy_id"], a["direction"]])[:16], "identity", where,
                f"candidate key {a['candidate_key']} is not the digest of (definition, risk policy, direction)")
        r.check(a["passed"] + a["failed"] + a["expired"] == a["evaluations"], "consistency", where, f"{a['candidate_key']}: outcomes do not sum to evaluations")
        r.check(a["evaluations"] in (0, fold["starts"]["training"]["count"]), "consistency", where, f"{a['candidate_key']}: evaluations differ from the training start count")
        floor_ok = a["evaluations"] >= rules["min_starts"] and a["support"] >= rules["min_training_support"]
        r.check(a["eligible"] == (floor_ok and a["alias_of"] is None), "rule", where, f"{a['candidate_key']}: eligibility disagrees with the floors/aliases")
        if a["alias_of"]:
            keeper = by_key.get(a["alias_of"])
            same = keeper is not None and all(keeper[k] == a[k] for k in ("risk_policy_id", "direction", "support", "passed", "failed", "expired", "mean_ending_pnl"))
            r.check(same and keeper["alias_of"] is None and keeper["candidate_key"] < a["candidate_key"], "rule", where,
                    f"{a['candidate_key']}: an alias must have the keeper's risk, direction and numbers and the keeper must hold the smaller key")
    eligible = sorted([a for a in arms if a["eligible"]], key=cmp_to_key(compare_training))
    r.check([a["candidate_key"] for a in eligible] == stage["ranked"], "ranking", where, "the training ranking is not the frozen lexicographic order")
    r.check(stage["shortlist"] == stage["ranked"][: rules["shortlist_size"]], "ranking", where, "the shortlist is not the top of the ranking")
    r.check(stage["eligible"] == len(eligible), "ranking", where, "the number of eligible arms is wrong")
    for position, a in enumerate(eligible, 1):
        r.check(by_key[a["candidate_key"]]["rank"] == position, "ranking", where, f"{a['candidate_key']}: rank field is not its position")
    r.check(all(a["rank"] is None for a in arms if not a["eligible"]), "ranking", where, "an ineligible arm carries a rank")
    if fold["training"]["arms_evaluated"]:
        r.check(fold["starts"]["training"]["count"] >= rules["min_starts"], "rule", where, "arms were evaluated although the training start floor was not met")


def _inner_stage(fold: dict, rules: dict, where: str, r: Report) -> Optional[dict]:
    stage = fold["inner"]
    shortlist = fold["training"]["shortlist"]
    rows = stage["deployments"]
    r.check({row["candidate_key"] for row in rows} <= set(shortlist), "leakage", where, "inner validation ranked a candidate that training did not shortlist")
    expected = {(k, e) for k in shortlist for e in EXIT_ORDER} if fold["starts"]["inner"]["count"] >= rules["min_starts"] else set()
    r.check({(row["candidate_key"], row["exit_policy"]) for row in rows} == expected, "rule", where, "the inner table is not exactly shortlist x the three exit policies")
    for row in rows:
        r.check(row["training_rank"] == shortlist.index(row["candidate_key"]) + 1, "rule", where, f"{row['candidate_key']}: training rank is not its shortlist position")
        r.check(row["passed"] + row["failed"] + row["expired"] == row["evaluations"] == fold["starts"]["inner"]["count"], "consistency", where,
                f"{row['candidate_key']}/{row['exit_policy']}: outcomes or evaluations disagree with the inner start count")
        floor_ok = row["evaluations"] >= rules["min_starts"] and row["support"] >= rules["min_inner_support"]
        r.check(row["eligible"] == floor_ok, "rule", where, f"{row['candidate_key']}/{row['exit_policy']}: eligibility disagrees with the inner floors")
    ranked = sorted([row for row in rows if row["eligible"]], key=cmp_to_key(compare_deployment))
    for position, row in enumerate(ranked, 1):
        r.check(row["rank"] == position, "ranking", where, f"{row['candidate_key']}/{row['exit_policy']}: rank field is not its position")
    want = None if not ranked else {"candidate_key": ranked[0]["candidate_key"], "exit_policy": ranked[0]["exit_policy"]}
    r.check(stage["selected"] == want, "ranking", where, "the selected deployment is not the top of the frozen deployment order")
    return want


def _freeze(fold: dict, selected: Optional[dict], rules: dict, where: str, r: Report) -> None:
    frozen = fold["frozen"]
    if selected is None:
        r.check(frozen is None and fold["state"] == "NO_SELECTION", "rule", where, "no deployment was selected, so the fold must be NO_SELECTION with no frozen choice")
        if fold["state"] == "NO_SELECTION":
            floor = rules["min_starts"]
            if fold["starts"]["training"]["count"] < floor:
                reason = f"the training segment has fewer than {floor} eligible account starts"
            elif not fold["training"]["shortlist"]:
                reason = "no training arm met the support floors"
            elif fold["starts"]["inner"]["count"] < floor:
                reason = f"the inner-validation segment has fewer than {floor} eligible account starts"
            else:
                reason = "no inner-validation deployment met the support floors"
            r.check(fold.get("no_selection_reason") == reason, "rule", where, "the NO_SELECTION reason does not follow the documented precedence")
        r.check("test" not in fold["outer"], "leakage", where, "a NO_SELECTION fold must not carry an outer test of a deployment")
        return
    r.check(fold["state"] == "COMPLETE" and frozen is not None, "rule", where, "a selected deployment must be a COMPLETE fold with a frozen choice")
    if frozen is not None:
        r.check((frozen["candidate_key"], frozen["exit_policy"]) == (selected["candidate_key"], selected["exit_policy"]), "leakage", where,
                "the frozen deployment is not the inner-validation winner")
        r.check(frozen["target_r"] == TARGET_R[frozen["exit_policy"]], "rule", where, "the frozen target does not match its exit policy")
        row = next(a for a in fold["training"]["arms"] if a["candidate_key"] == frozen["candidate_key"])
        r.check((row["setup_definition_id"], row["risk_policy_id"], row["direction"]) == (frozen["setup_definition_id"], frozen["risk_policy_id"], frozen["direction"]),
                "rule", where, "the frozen choice does not describe the training arm it names")


def _digest(fold: dict, manifest_id: str, where: str, r: Report) -> None:
    view = {"training_segment": fold["training"]["segment"], "inner_segment": fold["inner"]["segment"],
            "starts": {k: fold["starts"][k] for k in ("training", "inner")}, "training": fold["training"], "inner": fold["inner"],
            "frozen": fold["frozen"], "manifest_id": manifest_id}
    r.check(fold["selection_digest"] == digest(semantic({**view, "inputs": fold["selection_inputs"]})), "digest", where,
            "selection_digest is not the digest of the exported selection view and inputs")


def _outer(fold: dict, segment: dict, calendar: Optional[list[date]], where: str, r: Report, coverage: Optional[list[date]] = None) -> None:
    outer = fold["outer"]
    r.check(outer["starts"] == fold["starts"]["outer"], "consistency", where, "the outer record carries a different start summary")
    if fold["frozen"] is not None:
        r.check("test" in outer and "test_fingerprint" in outer, "rule", where, "a frozen choice must be evaluated on the outer year")
        if "test" in outer:
            _per_start(outer["test"], segment, fold["starts"]["outer"], calendar, f"{where} outer test", r, coverage)
    if outer.get("reference"):
        _per_start(outer["reference"], segment, fold["starts"]["outer"], calendar, f"{where} reference", r, coverage)


def _per_start(block: dict, segment: dict, starts: dict, calendar: Optional[list[date]], where: str, r: Report,
               coverage: Optional[list[date]] = None) -> None:
    rows = block.get("per_start")
    if rows is None:                                                       # an arm with no account at all carries no per-start list
        r.check(block.get("evaluations", 0) == 0, "starts", where, "an evaluated arm must list its accounts")
        return
    days = [iso(p["start"]) for p in rows]
    seg_start, seg_end = iso(segment["start"]), iso(segment["end"])
    r.check(days == sorted(set(days)), "starts", where, "start dates must be unique and chronological")
    r.check(all(seg_start <= d for d in days), "leakage", where, "an account starts before its segment")
    late = [d for d in days if d + timedelta(days=WINDOW_DAYS - 1) > seg_end]
    r.check(not late, "leakage", where, f"{len(late)} account window(s) end after the segment ({late[:1]}): they would settle trades of the next segment")
    r.check(len(rows) == block["evaluations"] == starts["count"], "starts", where, "the per-start list, evaluations and the recorded start count disagree")
    r.check(digest([str(d) for d in days]) == starts["sha256"], "starts", where, "the start list does not hash to the recorded SHA-256")
    if days:
        expected = [d for d in sessions_between(days[0], days[-1])]
        r.check(days == expected, "starts", where, "the starts are not exactly the CME sessions between the first and the last start (a start is missing or is not a session)")
    if calendar is not None:
        want, effective_end = expected_starts(calendar, seg_start, seg_end, coverage)
        if effective_end is None:
            r.check(False, "starts", where, "the supplied session list has no session inside this segment: coverage is empty, so the starts cannot be verified and are not accepted")
        else:
            missing, extra = [str(d) for d in want if d not in set(days)], [str(d) for d in days if d not in set(want)]
            r.check(days == want, "starts", where,
                    "the starts differ from the independent list built from the supplied session calendar "
                    f"(coverage ends {effective_end}, last admissible start {effective_end - timedelta(days=WINDOW_DAYS - 1)}; "
                    f"expected but missing {missing[:3]}{'…' if len(missing) > 3 else ''}, present but not admitted {extra[:3]}{'…' if len(extra) > 3 else ''}"
                    f"{'; same dates, different order or repeats' if not missing and not extra else ''})")
    tally = {s: sum(p["outcome"] == s for p in rows) for s in STATUSES}
    r.check(all(p["outcome"] in STATUSES for p in rows), "consistency", where, "an account has an unknown outcome")
    r.check(block["counts"] == tally, "score", where, "outcome counts do not equal the tally of the per-start list")
    if rows:
        r.check(abs(block["mean_ending_pnl"] - sum(p["ending_pnl"] for p in rows) / len(rows)) < 1e-6, "score", where, "mean ending P&L is not the mean of the per-start list")
        r.check(block["trades_taken"] == sum(p["trades_taken"] for p in rows), "score", where, "trades taken is not the sum of the per-start list")
        r.check(abs(block["pass_pct"] - 100.0 * tally["PASSED"] / len(rows)) < 1e-9, "score", where, "pass percentage is not passed / evaluations")


def _aggregate(payload: dict, r: Report) -> None:
    folds = payload["folds"]
    aggregate = payload["aggregate"]
    complete = [f for f in folds if f["state"] == "COMPLETE"]
    r.check(aggregate["completed_folds"] == len(complete) and aggregate["folds"] == len(folds), "aggregate", "study", "fold counts disagree with the fold records")
    r.check(aggregate["no_selection_folds"] == [f["test_year"] for f in folds if f["state"] == "NO_SELECTION"], "aggregate", "study", "no-selection folds differ")
    tested = [f["outer"]["test"] for f in complete if f["outer"].get("test", {}).get("evaluations")]
    pooled = aggregate["selected_pooled_outer"]
    if not tested:
        r.check(pooled is None, "aggregate", "study", "pooled outer results exist although no fold was tested")
        return
    r.check(pooled["evaluations"] == sum(t["evaluations"] for t in tested), "aggregate", "study", "pooled evaluations are not the sum over the selected folds")
    r.check(pooled["counts"] == {s: sum(t["counts"][s] for t in tested) for s in STATUSES}, "aggregate", "study", "pooled counts are not the sum over the selected folds")
    r.check(pooled["folds"] == len(tested), "aggregate", "study", "pooled fold count wrong")
    r.check(aggregate["exit_policy_frequency"] == _count([f["frozen"]["exit_policy"] for f in complete]), "aggregate", "study", "exit policy frequencies differ")


def _count(values: Sequence[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out


# --- command line ----------------------------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", help="a nested walk-forward export (JSON)")
    parser.add_argument("--sessions", help="JSON list of ISO dates: bar sessions extracted from the data and restricted to the frozen start-calendar convention; "
                                          "the outer start lists are compared with the list derived from it exactly")
    parser.add_argument("--coverage-sessions", help="optional JSON list of ISO dates: ALL bar sessions (unrestricted), used only to find the last session "
                                                    "on or before each segment end; default: the --sessions list")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(list(argv))
    try:
        with open(args.export, encoding="utf-8") as handle:
            payload = json.load(handle)
        sessions = coverage_sessions = None
        if args.sessions:
            with open(args.sessions, encoding="utf-8") as handle:
                sessions = json.load(handle)
        if args.coverage_sessions:
            with open(args.coverage_sessions, encoding="utf-8") as handle:
                coverage_sessions = json.load(handle)
    except (OSError, ValueError) as exc:
        print(f"cannot read input: {exc}", file=sys.stderr)
        return 2
    report = audit(payload, sessions, coverage_sessions)
    if not args.quiet or report.findings:
        print(f"{report.checks} checks, {len(report.findings)} finding(s)")
    for category, where, message in report.findings:
        print(f"  [{category}] {where}: {message}")
    return 1 if report.findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
