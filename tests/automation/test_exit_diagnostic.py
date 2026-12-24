"""Controlled three-policy study over synthetic in-memory market/account inputs."""
from dataclasses import replace
import pandas as pd
import json
from types import SimpleNamespace

import pytest

from src.automation import store
from src.automation.config import parse_automation_config
from src.automation.engine import run_automation
from src.baseline.config import BaselineRequest, digest, random_side
from src.baseline.engine import run_baseline, source_contract, resolve_source, BaselineCancelled
from src.baseline.exit_diagnostic import (
    ExitDiagnosticRequest, MANAGED_3R, diagnostic_policies, run_exit_diagnostic, outcome_diagnostics,
)
from src.replay.exit_management import ExitManagement
from src.replay.fixed_r import FixedRPolicy, replay_setup
from tests.automation.conftest import payload, candidate, BUFFER_3
from tests.replay.test_managed_exit import LONG, bars


def diagnostic_source(world, direction="original"):
    data = payload([candidate(world["es"], direction, BUFFER_3)], targets=(3.0,),
        strategies={"be_then_trail": {"be_arm_rs": [2.25], "trail_arm_rs": [2.5], "trail_modes": ["r_distance"], "trail_distance_rs": [0.75]}},
        dlls_usd=[None], one_trade_per_session=[False], min_trading_days=[3])
    data["periods"] = {"discovery_start": "2016-01-06", "discovery_end": "2016-02-04",
                       "confirmation_start": "2016-03-07", "confirmation_end": "2016-04-05"}
    result = run_automation(world["con"], parse_automation_config(data))
    store.save_run(world["con"], result, runtime_seconds=0)
    run, row, _ = resolve_source(world["con"], result.run_id, result.rows[0]["result_id"])
    req = ExitDiagnosticRequest(result.run_id, row["result_id"], digest(source_contract(run, row)), trials=10)
    return req, row


@pytest.mark.parametrize("direction", ["original", "reverse"])
def test_three_policies_same_starts_paired_random_shared_account_and_selected_parity(world, direction, monkeypatch):
    from src.baseline import engine
    from src.replay.managed_trades import ManagedReplaySource
    request, row = diagnostic_source(world, direction)
    calls, assigned, books = [], [], []
    real_outcomes, real_selected = ManagedReplaySource.outcomes, engine.selected_book
    def outcomes(self, **kwargs):
        calls.append((kwargs["direction_mode"], kwargs["target_r"], kwargs["exit_management"]))
        return real_outcomes(self, **kwargs)
    def selected(ids, sides, canonical, variants):
        assigned.append(dict(sides))
        book = real_selected(ids, sides, canonical, variants)
        books.append(tuple((t.setup_id, t.side) for t in book.trades))
        return book
    monkeypatch.setattr(ManagedReplaySource, "outcomes", outcomes)
    monkeypatch.setattr(engine, "selected_book", selected)
    result = run_exit_diagnostic(world["con"], request)
    assert len(calls) == 12  # six books, gross + moderate; never per trial
    assert result["cache"]["books"] == 6
    assert result["request_id"].startswith("EXIT-") and result["study_id"].startswith("EXIT-")
    assert request.request_id != BaselineRequest(request.run_id, request.result_id, request.source_digest, trials=10).request_id
    for trial in range(10):
        assert assigned[trial*3] == assigned[trial*3+1] == assigned[trial*3+2]
        assert books[trial*3] == books[trial*3+1] == books[trial*3+2]
        assert all(side == random_side(request.seed, trial, sid) for sid, side in assigned[trial*3].items())
    baseline = run_baseline(world["con"], BaselineRequest(request.run_id, request.result_id, request.source_digest, trials=10))
    pinned_digest = {"original": "971c8cbd9f624b1974e7de778d123a257f881fc598de72365b733ea6f63801aa",
                         "reverse": "20538e870bbf81f8fdf3b54cdc4d377d619bfdf042b060ac09b90de5bab2674c"}
    # Whole six-cell golden JSON of this synthetic world. Fresh fixture creation time and
    # elapsed runtime are presentation/audit metadata, not experiment identity.
    stable = {k: v for k, v in baseline.items() if k != "runtime_seconds"}
    stable["setup_definition"] = {k: v for k, v in stable["setup_definition"].items() if k != "created_at"}
    assert digest(stable) == pinned_digest[direction]
    for period, data in result["periods"].items():
        assert data["starts"] == baseline["periods"][period]["starts"]
        assert set(data["exits"]) == {"fixed_2r", "fixed_3r", "managed_3r"}
        assert data["exits"]["managed_3r"][direction]["summary"] == row[period+"_metrics"]
        assert data["exits"]["fixed_2r"] == baseline["periods"][period]["exits"]["fixed_2r"]
        assert data["exits"]["managed_3r"] == baseline["periods"][period]["exits"]["selected"]
        for effect in data["paired_policy_effects"].values():
            a, b = (data["exits"][effect[k]] for k in ("left", "right"))
            expected = [x["pass_pct"]-y["pass_pct"] for x, y in zip(a["random_trials"], b["random_trials"])]
            assert effect["trial_differences_pp"] == expected
            assert effect["random_distribution_pp"]["n"] == 10
        effects = data["paired_policy_effects"]
        for d in ("original", "reverse"):
            assert effects["target"][d] + effects["management"][d] == pytest.approx(effects["combined"][d])
    assert result["exit_policies"]["managed_3r"]["exit"] == MANAGED_3R.to_dict()
    assert result["identity"]["exit_policies"]["fixed_3r"]["target_r"] == 3
    json.dumps(result, allow_nan=False)
    again = run_exit_diagnostic(world["con"], request)
    assert again["periods"] == result["periods"] and again["study_id"] == result["study_id"]
    other = run_exit_diagnostic(world["con"], replace(request, seed=request.seed+1))
    assert other["study_id"] != result["study_id"]


def test_targets_management_geometry_and_arming_are_distinct():
    path = bars((5000,5004,4998,5003), (5003,5021,5002,5020), (5020,5026,5018,5024), (5024,5025,5017,5019))
    a = replay_setup(LONG,path,FixedRPolicy(2))
    b = replay_setup(LONG,path,FixedRPolicy(3))
    c = replay_setup(LONG,path,FixedRPolicy(3,exit_management=MANAGED_3R))
    assert a.outcome == "WIN" and a.target_price == 5020
    assert b.outcome == "NO_EXIT" and b.target_price == c.target_price == 5030
    assert c.outcome == "MANAGED_EXIT" and c.exit_reason == "TRAIL_STOP" and c.exit_price == 5018.5
    assert c.be_active and c.break_even_trigger_r == 2.25
    observed = outcome_diagnostics([a,b,c])
    assert observed["recorded_be_active"] == 1 and observed["recorded_be_active_exit_reasons"] == {"TRAIL_STOP": 1}
    assert observed["resolved_realized_r_before_fees"]["n"] == 2
    assert observed["resolved_holding_minutes"]["n"] == 2
    # Fixed 3R actually reaches its own target, and Reverse has its own mirrored side.
    further = path + [replace(bars((5020,5030,5019,5029))[0],ts_event=path[-1].ts_event+pd.Timedelta(minutes=1))]
    assert replay_setup(LONG,further,FixedRPolicy(3)).outcome == "WIN"
    assert replay_setup(LONG,path,FixedRPolicy(3,direction_mode="reverse")).outcome == "LOSS"
    ambiguous = bars((5000,5026,4999,5002))
    assert replay_setup(LONG,ambiguous,FixedRPolicy(3,exit_management=MANAGED_3R)).outcome == "AMBIGUOUS"
    assert replay_setup(LONG,ambiguous,FixedRPolicy(3)).outcome == "NO_EXIT"
    for target, management in ((2,ExitManagement()),(3,ExitManagement()),(3,MANAGED_3R)):
        assert replay_setup(LONG,bars((5000,5031,4989,5002)),FixedRPolicy(target,exit_management=management)).outcome == "AMBIGUOUS"


@pytest.mark.parametrize("target,management", [(2,ExitManagement()),(3,ExitManagement()),
    (3,replace(MANAGED_3R,be_arm_r=1.5)), (4,MANAGED_3R)])
def test_refuses_incompatible_sources_instead_of_retuning(target, management):
    with pytest.raises(ValueError,match="stored 3R"):
        diagnostic_policies(SimpleNamespace(target_r=target,exit_management=management))


def test_source_version_coverage_limits_and_cancel(world, monkeypatch):
    from src.baseline import engine
    req, _ = diagnostic_source(world)
    with pytest.raises(ValueError,match="changed"):
        run_exit_diagnostic(world["con"],replace(req,source_digest="f"*64))
    with pytest.raises(BaselineCancelled):
        run_exit_diagnostic(world["con"],req,cancel=lambda:True)
    with pytest.raises(ValueError,match="separately versioned"):
        run_exit_diagnostic(world["con"],BaselineRequest(req.run_id,req.result_id,req.source_digest))
    from src.baseline import exit_diagnostic
    monkeypatch.setattr(exit_diagnostic,"MAX_DIAGNOSTIC_EVALUATIONS",1)
    with pytest.raises(ValueError,match="account evaluations"):
        run_exit_diagnostic(world["con"],req)
    monkeypatch.undo()
    con=world["con"]
    con.execute("ALTER TABLE bars_1m RENAME TO missing_bars")
    try:
        with pytest.raises(ValueError,match="bars"):
            run_exit_diagnostic(con,req)
    finally:
        con.execute("ALTER TABLE missing_bars RENAME TO bars_1m")


def test_random_trial_prefixes_and_1000_synthetic_trials(world):
    request,_=diagnostic_source(world)
    small=run_exit_diagnostic(world["con"],request)
    medium=run_exit_diagnostic(world["con"],replace(request,trials=100))
    large=run_exit_diagnostic(world["con"],replace(request,trials=1000))
    for period in ("discovery","confirmation"):
        for name in ("fixed_2r","fixed_3r","managed_3r"):
            a=small["periods"][period]["exits"][name]["random_trials"]
            b=medium["periods"][period]["exits"][name]["random_trials"]
            c=large["periods"][period]["exits"][name]["random_trials"]
            assert a == b[:10] and b == c[:100]
            assert large["periods"][period]["exits"][name]["random_distributions"]["pass_pct"]["n"] == 1000
    print(f"Synthetic diagnostic: 1000 trials, {large['opportunity_count']} events, two starts, {large['runtime_seconds']:.3f}s")
