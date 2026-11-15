"""The predeclared calendar rule for the first historical (Windows) pilot of the Level A walk-forward: ``nested-wf-pilot-v1``.

Written BEFORE any historical fold has been run.  The rule decides which test years the pilot uses from the calendar alone: its only
inputs are the list of eligible test years (a function of data AVAILABILITY, ``folds.eligible_test_years``) and, for the single permitted
advance in Stage 1, whether a fold ended ``NO_SELECTION`` -- a state decided by event counts, start counts and the manifest's support
floors, never by a pass rate, P&L or any other outcome.  Nothing here reads a result, so the pilot years cannot be chosen for how they
look, and the functions take no parameter through which an outcome could enter.

Why the EARLIEST eligible years: they have the least training history to replay, so they are the cheapest way to exercise the whole chain
(training -> inner validation -> freeze -> outer test, cache, digests, export) on real data.  Every historical year has already been examined by
earlier research (any year that was used to choose a design is already examined), so
no year is "unseen"; the pilot checks machinery, and its pass rates are not evidence of an edge.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

PILOT_VERSION = "nested-wf-pilot-v1"
MAX_STAGE1_ATTEMPTS = 3

RULE = (
    "Stage 1: ONE fold, the earliest eligible test year. Only if that fold ends NO_SELECTION (a support-floor outcome, decided by counts) "
    f"advance to the next eligible year, at most {MAX_STAGE1_ATTEMPTS} attempts in all; if none yields a COMPLETE fold the pilot is inconclusive "
    "and stops (no floor, manifest or rule is relaxed). Stage 2, only after every Stage 1 gate passes: the Stage 1 year and the next eligible year. "
    "Stage 3, only after every Stage 2 gate passes: the full eligible schedule, in one request of at most 12 folds. "
    "No year is added, dropped or reordered for any reason that involves an outcome."
)

STAGE_GATES: dict[int, tuple[str, ...]] = {
    1: (
        "G1 production isolation: 0 production DuckDB connections and unchanged DB/WAL/canonical hashes before and after",
        "G2 synthetic regressions of the nested walk-forward, its leakage battery and its mutation tests pass on the Windows host",
        "G3 the plan (nothing replayed) is correct and bounded: it matches independent calendar and SQL arithmetic, bar coverage is complete for every event the "
        "fold needs, every training and inner segment is above its start floor and every support floor is valid, the workload is inside the hard admission guards "
        "(MAX_PLANNED_EVALUATIONS, MAX_EVENTS_PER_FOLD), and the resource preflight (replay windows, bar rows, memory estimate) is consistent with the planned "
        "execution; the small / moderate / large workload label is advisory and is not a gate",
        "G4 the fold is COMPLETE (not NO_SELECTION) so the whole chain was exercised",
        "G5 scripts/audit_nested_walkforward_export.py reports 0 findings on the export, with the exact session calendar supplied from the bars",
        "G6 one full training -> inner -> outer chain is re-derived by hand or by a separate script from the raw replayed trades and matches every reported count",
        "G7 a second run of the identical request reproduces study_id, selection_digest and test_fingerprint exactly",
        "G8 no selection input is dated after the inner year (the replay-request spy) and the outer year is not replayed before the freeze",
        "G9 runtime, peak memory and the largest single replay request are recorded and sit inside the plan's estimates",
        "G10 cancellation during training, inner validation and outer test each end cleanly with no partial result, and production integrity is rechecked",
    ),
    2: (
        "G11 the Stage 1 fold, re-run inside the two-fold request, is byte-identical (composition independence on real data)",
        "G12 the event cache replayed each event once across both folds and the cached trades equal a fresh replay of a sample",
        "G13 the exported study audits with 0 findings and reproduces exactly on a second run",
        "G14 selected deployments, support, instability and fold-to-fold variability are inspected and reported without any hindsight change",
    ),
}


def stage1_attempt_years(eligible_years: Sequence[int]) -> list[int]:
    """The years Stage 1 may use, in order: the earliest eligible years, at most ``MAX_STAGE1_ATTEMPTS``."""
    years = sorted(set(int(y) for y in eligible_years))
    if not years:
        raise ValueError("no eligible test year: the history is too short for a fold")
    return years[:MAX_STAGE1_ATTEMPTS]


def stage2_years(stage1_year: int, eligible_years: Sequence[int]) -> list[int]:
    """The Stage 1 year and the next eligible year."""
    years = sorted(set(int(y) for y in eligible_years))
    if stage1_year not in years:
        raise ValueError(f"{stage1_year} is not an eligible test year")
    later = [y for y in years if y > stage1_year]
    if not later:
        raise ValueError(f"{stage1_year} has no later eligible year for Stage 2")
    return [stage1_year, later[0]]


def stage3_years(eligible_years: Sequence[int]) -> list[int]:
    years = sorted(set(int(y) for y in eligible_years))
    if not years or len(years) > 12:
        raise ValueError("the full schedule must name 1 to 12 eligible years")
    return years


def request_payload(test_years: Sequence[int], manifest: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """The JSON a pilot posts: the named years and, unless a frozen manifest is supplied, the default ``wf-reference-v1``."""
    payload: dict[str, Any] = {"test_years": [int(y) for y in test_years]}
    if manifest is not None:
        payload["manifest"] = manifest
    return payload
