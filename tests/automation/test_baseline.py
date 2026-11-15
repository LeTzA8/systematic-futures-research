"""Six cells on synthetic canonical bars, exact authoritative Automation parity."""
from dataclasses import asdict, replace
import pytest
from src.automation.config import parse_automation_config
from src.automation.engine import run_automation
from src.automation import store
from src.baseline.config import BaselineRequest, digest
from src.baseline.engine import run_baseline, resolve_source, source_contract
from tests.automation.conftest import candidate, payload, BUFFER_3


def source(world, direction="original", strategies=None, risk=None):
    config = parse_automation_config(payload([candidate(world["es"], direction, risk)], strategies=strategies,
        dlls_usd=[None], one_trade_per_session=[True], min_trading_days=[0]))
    result = run_automation(world["con"], config)
    store.save_run(world["con"], result, runtime_seconds=0)
    row = result.rows[0]
    run, stored, spec = resolve_source(world["con"], result.run_id, row["result_id"])
    req = BaselineRequest(result.run_id, row["result_id"], digest(source_contract(run, stored)), trials=10)
    return req, config, row


@pytest.mark.parametrize("direction", ["original", "reverse"])
@pytest.mark.parametrize("strategies", [None, {"break_even": {"be_arm_rs": [1.0]}},
    {"r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]}},
    {"prev_bar_trail": {"trail_arm_rs": [1.0]}},
    {"be_then_trail": {"be_arm_rs": [0.5], "trail_arm_rs": [1.0], "trail_modes": ["prev_bar"]}},
    {"profit_lock": {"lock_arm_rs": [1.0], "lock_rs": [0.5]}}])
def test_six_cells_are_reproducible_paired_and_match_authoritative_automation(world, direction, strategies):
    req, config, row = source(world, direction, strategies, BUFFER_3)
    result = run_baseline(world["con"], req)
    assert result["parity"]["reference_cell"] == ("A" if direction == "original" else "C")
    assert result["parity"]["historical_data_certified"] is False
    assert result["cache"]["books"] == (2 if strategies is None else 4)
    assert result["source_candidate"]["risk_policy"] == row["risk_policy"]
    for period in ("discovery", "confirmation"):
        item = result["periods"][period]
        selected = item["exits"]["selected"]
        assert selected[direction]["summary"]["counts"] == row[period+"_metrics"]["counts"]
        assert selected[direction]["summary"]["terminal_pnl"] == row[period+"_metrics"]["terminal_pnl"]
        assert len(item["starts"]) == row[period+"_metrics"]["evaluations"]
        assert len(selected["random_trials"]) == 10
        fixed = item["exits"]["fixed_2r"]
        assert item["paired_exit_effect"]["trial_differences_pp"] == [a["pass_pct"]-b["pass_pct"] for a,b in zip(selected["random_trials"], fixed["random_trials"])]
        if strategies is None:
            assert selected["random_trials"] == fixed["random_trials"]
    again = run_baseline(world["con"], req)
    assert result["study_id"] == again["study_id"]
    assert result["periods"] == again["periods"]
    other = run_baseline(world["con"], replace(req, seed=req.seed+1))
    assert result["study_id"] != other["study_id"]


def test_source_change_coverage_and_cancel_are_explicit(world):
    from src.baseline.engine import BaselineCancelled
    req, _, _ = source(world)
    with pytest.raises(ValueError, match="changed"):
        run_baseline(world["con"], replace(req, source_digest="f"*64))
    with pytest.raises(BaselineCancelled):
        run_baseline(world["con"], req, cancel=lambda: True)
    con = world["con"]
    con.execute("ALTER TABLE bars_1m RENAME TO unavailable_bars")
    try:
        with pytest.raises(ValueError, match="bars|coverage"):
            run_baseline(con, req)
    finally:
        con.execute("ALTER TABLE unavailable_bars RENAME TO bars_1m")
