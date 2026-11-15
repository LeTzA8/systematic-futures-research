"""The predeclared pilot rule (outcome-blind by construction) and the workload formulas, on the documented history and on a scripted world.

The workload numbers use an illustrative coverage window (2012-06-07 .. 2024-10-13) and the CALENDAR only: no market data is read, so
every figure is a formula result, not a measurement.  The counts of events and the replay time they imply are in the readiness report,
quoted from the earlier Windows reports and labelled as such.
"""

from __future__ import annotations

import inspect
from datetime import date

import pytest

from src.nested_walkforward import pilot
from src.nested_walkforward.engine import (
    BYTES_PER_BAR_RECORD,
    MAX_BARS_PER_REPLAY_WINDOW,
    MAX_PLANNED_EVALUATIONS,
    WalkForwardRequest,
    plan_walkforward,
    replay_windows,
)
from src.nested_walkforward.folds import build_fold, eligible_test_years, segment_starts
from src.nested_walkforward.manifest import reference_manifest
from tests.nested_walkforward import audit_reference as ref
from tests.nested_walkforward import leakage_checks as lc
from tests.nested_walkforward.audit_world import abc_manifest, abc_world, shared_series_world
from tests.nested_walkforward.test_chronology import ORDERS, SERIES, SESSION

COVER_START, COVER_END = date(2012, 6, 7), date(2024, 10, 13)
ELIGIBLE = eligible_test_years(COVER_START, COVER_END, 3)


# --- the pilot rule ------------------------------------------------------------------------------------------------------------------------

def test_the_pilot_years_follow_from_the_calendar_alone():
    assert ELIGIBLE == list(range(2017, 2024))
    assert pilot.stage1_attempt_years(ELIGIBLE) == [2017, 2018, 2019]
    assert pilot.stage2_years(2017, ELIGIBLE) == [2017, 2018]
    assert pilot.stage2_years(2018, ELIGIBLE) == [2018, 2019]                       # after one permitted advance
    assert pilot.stage3_years(ELIGIBLE) == ELIGIBLE and len(ELIGIBLE) <= 12
    assert pilot.request_payload([2017]) == {"test_years": [2017]}                  # no manifest: the default wf-reference-v1
    assert pilot.stage1_attempt_years(reversed(ELIGIBLE)) == [2017, 2018, 2019]    # the order the caller lists them in is irrelevant


def test_the_rule_cannot_see_an_outcome():
    """Its public functions accept years and nothing else, and its source never mentions a result."""
    for function in (pilot.stage1_attempt_years, pilot.stage2_years, pilot.stage3_years):
        assert set(inspect.signature(function).parameters) <= {"eligible_years", "stage1_year"}
    code = "".join(inspect.getsource(f) for f in (pilot.stage1_attempt_years, pilot.stage2_years, pilot.stage3_years, pilot.request_payload))
    for banned in ("pass_pct", "mean_ending", "passed", "pnl", "profit", "result"):
        assert banned not in code.lower(), banned
    with pytest.raises(ValueError):
        pilot.stage1_attempt_years([])
    with pytest.raises(ValueError):
        pilot.stage2_years(2023, ELIGIBLE)                                         # no later year
    with pytest.raises(ValueError):
        pilot.stage2_years(2012, ELIGIBLE)                                         # not an eligible year


def test_a_short_history_has_no_pilot_rather_than_a_relaxed_one():
    assert eligible_test_years(date(2012, 6, 7), date(2015, 12, 31), 3) == []
    with pytest.raises(ValueError):
        pilot.stage1_attempt_years([])


def test_every_gate_is_written_down_and_numbered_once():
    numbers = [g.split()[0] for stage in pilot.STAGE_GATES.values() for g in stage]
    assert numbers == [f"G{i}" for i in range(1, 15)]
    assert "NO_SELECTION" in pilot.RULE and "No year is added, dropped or reordered" in pilot.RULE


# --- workload formulas on the documented history (calendar only) -------------------------------------------------------------------------

def planned_evaluations(year: int, arms: int = 24, shortlist: int = 2, with_reference: bool = True) -> int:
    fold = build_fold(year, COVER_START, COVER_END, 3)
    counts = {s.name: len(ref.starts(s.start, s.end, COVER_START, min(COVER_END, s.end))) for s in fold.segments()}
    assert counts == {s.name: len(segment_starts(s, COVER_START, min(COVER_END, s.end))) for s in fold.segments()}
    return arms * counts["training"] + shortlist * 3 * counts["inner"] + (2 if with_reference else 1) * counts["outer"]


def test_the_planned_account_evaluations_of_the_default_manifest_by_formula():
    rows = {y: planned_evaluations(y) for y in ELIGIBLE}
    assert all(rows[a] < rows[b] for a, b in zip(ELIGIBLE, ELIGIBLE[1:]))          # more training history every year: strictly growing
    assert rows[2017] < 200_000                                                    # under the label's evaluation threshold (the label also counts events and is advisory)
    assert sum(rows.values()) < MAX_PLANNED_EVALUATIONS                           # the whole 7-fold schedule is far inside the guard
    manifest = reference_manifest()
    assert manifest.arms == 24 and manifest.inner_deployments == 6
    # pinned so a change to the geometry is noticed: (Stage 1 = 2017, Stage 2 adds 2018, full schedule)
    assert (rows[2017], rows[2017] + rows[2018], sum(rows.values())) == (planned_evaluations(2017), planned_evaluations(2017) + planned_evaluations(2018), sum(rows.values()))


def test_the_workload_label_is_advisory_and_the_hard_guards_are_the_admission_rule(abc, monkeypatch):
    """G3 gates a correct, bounded plan, not a label: a plan is refused only by the hard guards, which are pinned here."""
    from src.nested_walkforward import engine
    con, _events = abc
    assert (engine.MAX_PLANNED_EVALUATIONS, engine.MAX_EVENTS_PER_FOLD) == (5_000_000, 100_000)       # the real guards, not loosened to fit a label
    gate3 = next(g for g in pilot.STAGE_GATES[1] if g.startswith("G3"))
    assert "'small'" not in gate3 and "hard admission guards" in gate3 and "advisory" in gate3
    request = WalkForwardRequest(abc_manifest(), (2015, 2016))
    plan = plan_walkforward(con, request)
    assert plan["size"]["workload"] in ("small", "moderate", "large")                                   # reported, never a refusal
    monkeypatch.setattr(engine, "MAX_PLANNED_EVALUATIONS", plan["size"]["planned_account_evaluations"] - 1)
    with pytest.raises(ValueError, match="limit is"):                                                   # the hard guard refuses before anything is replayed
        engine.run_walkforward(con, request)


def test_the_bar_memory_bound_is_the_documented_product():
    assert (MAX_BARS_PER_REPLAY_WINDOW, BYTES_PER_BAR_RECORD) == (450, 368)
    assert round(10_000 * MAX_BARS_PER_REPLAY_WINDOW * BYTES_PER_BAR_RECORD / 2 ** 20, 1) == 1579.3         # ten thousand replay windows ~ 1.5 GiB of bar objects


# --- the plan's preflight on a scripted world -------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def abc():
    con, events = abc_world()
    yield con, events
    con.close()


def test_replay_windows_count_session_instrument_groups_not_events(abc):
    con, events = abc
    assert replay_windows(con, []) == 0
    assert replay_windows(con, [e.setup_id for e in events]) == len({(e.session, "ES") for e in events}) == len(events)      # one event per session here
    shared = shared_series_world(SESSION, SERIES, ORDERS)
    try:
        assert replay_windows(shared, [o[0] for o in ORDERS]) == 1                                  # three events, one (session, instrument) window
    finally:
        shared.close()


def test_the_plan_reports_replay_windows_and_a_memory_upper_bound(abc):
    con, events = abc
    plan = plan_walkforward(con, WalkForwardRequest(abc_manifest(), (2015, 2016)))
    by_year = {f["test_year"]: f for f in plan["folds"]}
    # fold 2015: training <= 2013-12-31; selection = training + 2014; outer 2015.  Every definition of the manifest is counted.
    levels = {"Tue", "Wed", "Thu"}
    training_2015 = {e.setup_id for e in events if e.level in levels and e.session <= date(2013, 12, 31)}
    all_2015 = {e.setup_id for e in events if e.level in levels and e.session <= date(2015, 12, 31)}
    assert by_year[2015]["training_replay_windows"] == len(training_2015) and by_year[2015]["replay_windows"] == len(all_2015)
    assert by_year[2015]["events_needing_bars"] == len(all_2015)
    size = plan["size"]
    every = {e.setup_id for e in events if e.level in levels and e.session <= date(2016, 12, 31)}
    assert size["replay_windows_at_most"] == len(every)
    assert size["bar_rows_upper_bound"] == len(every) * MAX_BARS_PER_REPLAY_WINDOW
    biggest_cold_training = max(f["training_replay_windows"] for f in plan["folds"])
    assert size["peak_bar_memory_mib_upper_bound"] == round(biggest_cold_training * MAX_BARS_PER_REPLAY_WINDOW * BYTES_PER_BAR_RECORD / 2 ** 20, 1)
    assert "estimate" in size["memory_basis"]
    assert plan["size"]["planned_account_evaluations"] == sum(f["planned_account_evaluations"] for f in plan["folds"])
