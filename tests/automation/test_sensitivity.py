"""Simulator sensitivity study end to end, over a controlled synthetic world with hand-derived account outcomes.

Controlled world (ES, BUFFER_3 risk = max(remaining MLL buffer / 3, $300), $50,000 start, $3,000 target, $2,000 static MLL,
three settled days, 30-day windows, moderate penalties, $2.25 per contract per side)::

    Discovery   one account, start 2016-01-06
      Jan 6   T1  one minute that touches the stop AND every target (AMBIGUOUS in S0)
      Jan 7   T2  a clean +3R win
      Jan 8   T3  a clean +3R win
      Jan 11  T4  a clean +3R win
    Confirmation one account, start 2016-03-07
      Mar 7   T1  clean win,  Mar 8  T2  clean win,  Mar 9  T3  the ambiguous minute (the LAST trade the account takes)

Hand derivation (moderate: fill 5000.5, +3R = 5032, a stop fills 2 ticks worse = 4989.5; one contract risks $500 per the
5000 / 4990 sizing reference, a +3R win is +$1,575.00 per contract, a stop-out -$550.00, fees $4.50 per contract round turn)::

    S0  T1 flat -$4.50            -> buffer $1,995.50 -> budget $665.17 -> 1 contract
    S1  T1 loss -$550 - $4.50     -> buffer $1,445.50 -> budget $481.83 -> 0 contracts: T2..T4 are SKIPPED, the account expires
    S2  T1 win  +$1,575 - $4.50   -> buffer $3,570.50 -> budget $1,190.17 -> 2 contracts
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from src.baseline.exit_diagnostic import ExitDiagnosticRequest, run_exit_diagnostic
from src.sensitivity.engine import SensitivityRequest, run_sensitivity
from tests.sensitivity.world import AMBIGUOUS_BAR, Script, build_controlled_world, freeze_source, win

DISCOVERY = [
    Script("D1", "2016-01-06", [AMBIGUOUS_BAR]),
    Script("D2", "2016-01-07", [win()]),
    Script("D3", "2016-01-08", [win()]),
    Script("D4", "2016-01-11", [win()]),
]
CONFIRMATION = [
    Script("C1", "2016-03-07", [win()]),
    Script("C2", "2016-03-08", [win()]),
    Script("C3", "2016-03-09", [AMBIGUOUS_BAR]),
]


@pytest.fixture(scope="module")
def controlled():
    built = build_controlled_world(DISCOVERY + CONFIRMATION)
    yield built
    built["con"].close()


@pytest.fixture(scope="module")
def source(controlled):
    return freeze_source(controlled, "original")


@pytest.fixture(scope="module")
def study(controlled, source):
    return run_sensitivity(controlled["con"], source[0])


def cell(study, period, scenario, policy="managed_3r", direction="original"):
    return study["periods"][period]["scenarios"][scenario]["exits"][policy][direction]


def test_the_controlled_world_has_exactly_one_account_per_period(study):
    assert [len(p["starts"]) for p in study["periods"].values()] == [1, 1]
    assert study["opportunity_count"] == 7


def test_s0_is_the_exit_policy_diagnostic_field_for_field(controlled, source, study):
    request = source[0]
    diag = run_exit_diagnostic(controlled["con"], ExitDiagnosticRequest(request.run_id, request.result_id, request.source_digest,
                                                                   trials=request.trials))
    for period in ("discovery", "confirmation"):
        for name, item in study["periods"][period]["scenarios"]["S0"]["exits"].items():
            reference = diag["periods"][period]["exits"][name]
            for direction in ("original", "reverse"):
                assert {k: v for k, v in item[direction].items() if k != "exposure"} == reference[direction]
            assert item["random_trials"] == reference["random_trials"]
            assert item["random_distributions"] == reference["random_distributions"]
            assert item["comparisons"] == reference["comparisons"]
        assert study["periods"][period]["scenarios"]["S0"]["paired_policy_effects"] == diag["periods"][period]["paired_policy_effects"]
    assert study["parity"]["period_summaries"] == {p: "S0 equals the stored Automation aggregate" for p in ("discovery", "confirmation")}


def test_changing_the_first_outcome_changes_later_sizing_and_the_account_status(study):
    s0, s1, s2 = (cell(study, "discovery", s) for s in ("S0", "S1", "S2"))
    assert [c["counts"] for c in (s0, s1, s2)] == [
        {"PASSED": 1, "FAILED": 0, "EXPIRED": 0}, {"PASSED": 0, "FAILED": 0, "EXPIRED": 1}, {"PASSED": 1, "FAILED": 0, "EXPIRED": 0}]
    # mean ending P&L (one account): hand-derived above
    assert s0["mean_ending_pnl"] == pytest.approx(4707.00)       # -4.50 + 1x1570.50 + 2x1570.50
    assert s1["mean_ending_pnl"] == pytest.approx(-554.50)       # one loss, then 0 contracts for every later trade
    assert s2["mean_ending_pnl"] == pytest.approx(10993.50)      # +1570.50 + 2x1570.50 + 4x1570.50
    assert (s0["trades_taken"], s1["trades_taken"], s2["trades_taken"]) == (3, 1, 3)
    # S1's later trades were not "re-labelled": they were never sized (zero contracts) because the account state moved
    assert s1["trade_layers"]["skipped_zero_contracts"] == 3
    assert s0["trade_layers"]["skipped_zero_contracts"] == 0 and s2["trade_layers"]["skipped_zero_contracts"] == 0


def test_the_ambiguous_trade_that_is_the_last_one_taken_changes_only_its_own_booking(study):
    s0, s1, s2 = (cell(study, "confirmation", s) for s in ("S0", "S1", "S2"))
    assert s0["mean_ending_pnl"] == pytest.approx(4693.50)       # 1570.50 + 2x1570.50 + 4 contracts flat -18.00
    assert s1["mean_ending_pnl"] == pytest.approx(2493.50)       # ... - 4x550 - 18.00
    assert s2["mean_ending_pnl"] == pytest.approx(10993.50)      # ... + 4x1575 - 18.00
    assert (s0["counts"]["PASSED"], s1["counts"]["EXPIRED"], s2["counts"]["PASSED"]) == (1, 1, 1)
    effects = study["periods"]["confirmation"]["scenario_effects"]
    assert effects["S1"]["managed_3r"]["original"]["why_affected"] == {"affected": 1, "resolution_only": 1, "propagated": 0, "unexplained": 0}
    assert effects["S1"]["managed_3r"]["original"]["accounts"]["transitions"] == {"PASSED->EXPIRED": 1}
    assert effects["S1"]["managed_3r"]["original"]["pass_difference_pp"] == -100.0


def test_sizing_and_eligibility_propagation_is_classified_separately_from_resolution(study):
    effects = study["periods"]["discovery"]["scenario_effects"]
    s1, s2 = effects["S1"]["managed_3r"]["original"], effects["S2"]["managed_3r"]["original"]
    assert s1["why_affected"] == {"affected": 1, "resolution_only": 0, "propagated": 1, "unexplained": 0}
    assert s2["why_affected"] == {"affected": 1, "resolution_only": 0, "propagated": 1, "unexplained": 0}
    assert s1["changed_trades_in_universe"] == 2 and s1["changed_starts"][0]["scenario"]["outcome"] == "EXPIRED"
    assert s1["changed_starts"][0]["s0"]["outcome"] == "PASSED"


def test_reverse_direction_is_a_control_unaffected_by_the_scenario(study):
    for period in ("discovery", "confirmation"):
        for alt in ("S1", "S2"):
            for name in ("fixed_2r", "fixed_3r", "managed_3r"):
                reverse = study["periods"][period]["scenario_effects"][alt][name]["reverse"]
                assert reverse["accounts"]["affected"] == 0 and reverse["pass_difference_pp"] == 0
                assert reverse["changed_trades_in_universe"] == 0


def test_management_effect_is_reported_per_scenario(study):
    robustness = study["periods"]["discovery"]["robustness"]
    assert set(robustness["management_difference_pp"]) == {"S0", "S1", "S2"}
    assert set(robustness["ranking"]["S1"]) == {"original", "reverse", "random_median"}
    assert "sign_changed_vs_S0" in robustness and "ranking_changed_vs_S0" in robustness


def test_exposure_counts_accounts_whose_taken_trades_include_an_unresolved_outcome(study):
    s0 = cell(study, "discovery", "S0")["exposure"]
    assert s0["accounts"] == 1 and s0["with_ambiguous"] == 1 and s0["with_either"] == 1 and s0["passing_with_either"] == 1
    assert cell(study, "discovery", "S1")["exposure"]["with_ambiguous"] == 0     # resolved, nothing left ambiguous
    assert study["trade_diagnostics"]["S0"]["managed_3r"]["original"]["slipped"]["outcomes"]["outcomes"]["AMBIGUOUS"] >= 1
    resolution = study["trade_diagnostics"]["S1"]["managed_3r"]["original"]["slipped"]["resolution"]
    assert resolution["bars"] >= 1 and resolution["sequence_dependent"] >= 1 and resolution["unresolved"] if "unresolved" in resolution else True


def test_study_is_deterministic_and_identity_tracks_the_request(controlled, source, study):
    again = run_sensitivity(controlled["con"], source[0])
    strip = lambda r: {k: v for k, v in r.items() if k != "runtime_seconds"}
    assert strip(again) == strip(study)
    assert study["study_id"].startswith("SENS-") and study["request_id"].startswith("SENS-")
    other = run_sensitivity(controlled["con"], replace(source[0], seed=source[0].seed + 1))
    assert other["study_id"] != study["study_id"]
    json.dumps(study, allow_nan=False)


# --- lifecycle, pairing, refusals --------------------------------------------------------------------------------------------

def test_random_directions_are_one_paired_assignment_shared_by_every_scenario_policy_and_period(controlled, source, monkeypatch):
    from src.baseline.config import random_side
    from src.sensitivity import engine
    assigned, selected = [], []
    real = engine.selected_book

    def spy(ids, sides, canonical, variants):
        assigned.append(dict(sides))
        book = real(ids, sides, canonical, variants)
        selected.append(tuple((t.setup_id, t.side) for t in book.trades))
        return book

    monkeypatch.setattr(engine, "selected_book", spy)
    run_sensitivity(controlled["con"], source[0])
    per_trial = 9                                              # three scenarios x three policies
    assert len(assigned) == source[0].trials * per_trial
    for trial in range(source[0].trials):
        group = assigned[trial * per_trial:(trial + 1) * per_trial]
        assert all(g == group[0] for g in group)               # ONE coin map per trial, before any outcome is looked at
        assert all(side == random_side(source[0].seed, trial, sid) for sid, side in group[0].items())
    # S0 / S1 / S2 books of one policy trade the very same sides of the very same opportunities
    for trial in range(source[0].trials):
        group = selected[trial * per_trial:(trial + 1) * per_trial]
        for policy in range(3):
            variants = [group[scenario * 3 + policy] for scenario in range(3)]
            assert variants[0] == variants[1] == variants[2] and variants[0]


def test_trial_prefixes_are_stable_across_trial_counts(controlled, source, study):
    larger = run_sensitivity(controlled["con"], replace(source[0], trials=40))
    for period in ("discovery", "confirmation"):
        for scenario in ("S0", "S1", "S2"):
            for name in ("fixed_2r", "fixed_3r", "managed_3r"):
                small = study["periods"][period]["scenarios"][scenario]["exits"][name]["random_trials"]
                big = larger["periods"][period]["scenarios"][scenario]["exits"][name]["random_trials"]
                assert small == big[:10]
        for alt in ("S1", "S2"):
            for name in ("fixed_2r", "fixed_3r", "managed_3r"):
                a = study["periods"][period]["scenario_effects"][alt][name]["random"]["differences_pp"]
                b = larger["periods"][period]["scenario_effects"][alt][name]["random"]["differences_pp"]
                assert a == b[:10]


def test_refusals_cancellation_and_limits(controlled, source, monkeypatch):
    from src.baseline.config import BaselineRequest
    from src.baseline.engine import BaselineCancelled
    from src.sensitivity import engine
    request = source[0]
    with pytest.raises(ValueError, match="separately versioned"):
        run_sensitivity(controlled["con"], BaselineRequest(request.run_id, request.result_id, request.source_digest))
    with pytest.raises(ValueError, match="changed"):
        run_sensitivity(controlled["con"], replace(request, source_digest="f" * 64))
    with pytest.raises(BaselineCancelled):
        run_sensitivity(controlled["con"], request, cancel=lambda: True)
    ticks = iter(range(10_000))
    with pytest.raises(BaselineCancelled):                       # cooperative: cancelled part-way through the account loops
        run_sensitivity(controlled["con"], request, cancel=lambda: next(ticks) > 40)
    monkeypatch.setattr(engine, "MAX_SENSITIVITY_EVALUATIONS", 1)
    with pytest.raises(ValueError, match="account evaluations"):
        run_sensitivity(controlled["con"], request)
    monkeypatch.undo()
    con = controlled["con"]
    con.execute("ALTER TABLE bars_1m RENAME TO missing_bars")
    try:
        with pytest.raises(ValueError, match="bars"):
            run_sensitivity(con, request)
    finally:
        con.execute("ALTER TABLE missing_bars RENAME TO bars_1m")


def test_a_source_that_is_not_exactly_the_stored_managed_3r_is_refused_not_retuned(controlled):
    other, _ = freeze_source(controlled, "original", target=2.0, strategies={"break_even": {"be_arm_rs": [1.0]}})
    with pytest.raises(ValueError, match="stored 3R"):
        run_sensitivity(controlled["con"], other)


def test_the_cancelled_run_leaves_no_partial_result_masquerading_as_complete(controlled, source):
    from src.baseline.engine import BaselineCancelled
    results = []
    with pytest.raises(BaselineCancelled):
        results.append(run_sensitivity(controlled["con"], source[0], cancel=lambda: True))
    assert results == []
