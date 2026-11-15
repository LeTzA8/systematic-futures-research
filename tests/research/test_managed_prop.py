"""Managed exits in the shared Prop simulator and Simulate, on a synthetic world with real one-minute bars.

The properties that matter:

* a managed replay GENERATED from the bars equals the STORED replay wherever a stored one exists (fixed target, both
  directions, both penalties, and the legacy break-even results) -- so a generated result can never drift from the stored
  state machine;
* a managed exit reaches the account through the same sizing / fee / penalty / account code as every other trade;
* nothing is substituted: unsupported requests are explicit errors, and bars that are missing are reported.
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from src.replay.exit_management import (
    ExitManagement, STRATEGY_BE_THEN_TRAIL, STRATEGY_PREV_BAR_TRAIL, STRATEGY_PROFIT_LOCK, STRATEGY_R_TRAIL, TRAIL_PREV_BAR,
)
from src.replay.execution_analysis import PRICED_OUTCOMES, slipped_trade_dollar, slipped_trade_dollars
from src.replay.fees import get_fee_profile
from src.replay.managed_trades import ManagedReplaySource, ManagedReplayUnavailable
from src.replay.results import (
    load_direction_slipped_results, load_managed_results, run_fixed_r_all_setups,
)
from src.research.prop_simulator import load_managed_prop_trades
from src.research.setup_matches import load_definition_or_raise, resolve_setup_matches
from src.research.setup_simulation import ReplayCoverageError, simulate_setup
from src.research.simulation_request import SimulationRequestError, parse_simulation_request
from tests.combination_fixtures import build_combination_db, synthetic_combination_rows
from tests.managed_fixtures import build_managed_db

COLUMNS = ["setup_id", "side", "outcome", "fill_price", "exit_time", "exit_price", "structural_stop_price",
           "effective_target_r", "target_price", "bars_examined"]


@pytest.fixture(scope="module")
def env():
    from src.research.setup_definitions import Predicate, SetupDefinition, init_setup_definition_tables, save_setup_definition

    con = build_managed_db(synthetic_combination_rows(), lambda rows, target_rs=(2.0,): build_combination_db(rows, target_rs))
    init_setup_definition_tables(con)
    saved = save_setup_definition(
        con, SetupDefinition.build(name="ES setups", predicates=[Predicate("instrument", "=", "ES")])
    )
    ids = resolve_setup_matches(con, load_definition_or_raise(con, saved.id)).opportunity_ids
    yield {"con": con, "setup_id": saved.id, "ids": ids}
    con.close()


def _frame(outcomes) -> pd.DataFrame:
    frame = pd.DataFrame([o.to_dict() for o in outcomes])[COLUMNS].sort_values("setup_id").reset_index(drop=True)
    frame["exit_time"] = pd.to_datetime(frame["exit_time"], utc=True).dt.as_unit("us")     # DuckDB stores microseconds
    for column in ("fill_price", "exit_price", "structural_stop_price", "effective_target_r", "target_price"):
        frame[column] = pd.to_numeric(frame[column])
    return frame


def _stored(frame: pd.DataFrame, ids) -> pd.DataFrame:
    frame = frame[frame["setup_id"].isin(ids)][COLUMNS].sort_values("setup_id").reset_index(drop=True)
    frame["exit_time"] = pd.to_datetime(frame["exit_time"], utc=True).dt.as_unit("us")     # DuckDB stores microseconds
    for column in ("fill_price", "exit_price", "structural_stop_price", "effective_target_r", "target_price"):
        frame[column] = pd.to_numeric(frame[column])
    return frame


# --- a generated replay equals the stored one ---------------------------------------------------------------------------


@pytest.mark.parametrize("direction", ("original", "reverse"))
@pytest.mark.parametrize("penalty", ("zero", "moderate"))
def test_a_generated_fixed_target_replay_equals_the_stored_replay(env, direction, penalty):
    source = ManagedReplaySource(env["con"], env["ids"])
    generated = _frame(source.outcomes(direction_mode=direction, target_r=2.0, exit_management=None, slippage=penalty))
    stored = _stored(load_direction_slipped_results(
        env["con"], direction_mode=direction, target_r=2.0, slippage_profile=penalty), env["ids"])
    pd.testing.assert_frame_equal(generated, stored, check_dtype=False)
    assert len(generated) == len(env["ids"]) > 100
    assert {"WIN", "LOSS"} <= set(generated["outcome"])


def test_generated_break_even_equals_the_stored_legacy_managed_results(env):
    con = env["con"]
    run_fixed_r_all_setups(target_r=2.0, con=con, persist=True, break_even_trigger_r=1.0)
    source = ManagedReplaySource(con, env["ids"])
    generated = _frame(source.outcomes(
        direction_mode="original", target_r=2.0, exit_management=ExitManagement.break_even(1.0), slippage="zero"))
    stored = _stored(load_managed_results(con, target_r=2.0, break_even_trigger_r=1.0), env["ids"])
    pd.testing.assert_frame_equal(generated, stored, check_dtype=False)
    assert "BREAK_EVEN" in set(generated["outcome"])


# --- the account books a managed exit through the same code --------------------------------------------------------------


def _em_trail():
    return ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=1.0, trail_distance_r=0.5)


def test_the_managed_trade_book_contains_priced_managed_exits_and_never_invalid_or_no_data_rows(env):
    book = load_managed_prop_trades(
        env["con"], setup_ids=env["ids"], target_r=2.0, exit_management=_em_trail(), penalty_profile="moderate")
    kinds = {t.outcome_slipped for t in book.trades}
    assert {"WIN", "LOSS", "MANAGED_EXIT"} <= kinds
    assert not ({"INVALID_AT_ENTRY", "NO_DATA"} & {t.outcome_gross for t in book.trades})
    assert book.managed_coverage["without_bars"] == 0 and book.managed_coverage["unknown_ids"] == []
    for trade in book.trades:
        if trade.exit_ts is not None:
            assert trade.exit_ts >= trade.order_ts
        if trade.outcome_slipped in PRICED_OUTCOMES:
            assert trade.fill_price == trade.fill_price and trade.exit_price == trade.exit_price   # finite prices
    exits = [t for t in book.trades if t.outcome_slipped == "MANAGED_EXIT"]
    # A trail exit is a stop: it can be a profit or (when the stop was still below the entry) a smaller loss.
    pnl = [(t.exit_price - t.fill_price) * (1 if t.side == "buy" else -1) for t in exits]
    assert any(v > 0 for v in pnl)


def test_the_managed_trade_loader_refuses_the_fixed_target_and_unsupported_resolutions(env):
    with pytest.raises(ValueError, match="stored results"):
        load_managed_prop_trades(env["con"], setup_ids=env["ids"], target_r=2.0, exit_management=ExitManagement(),
                                 penalty_profile="moderate")
    with pytest.raises(ManagedReplayUnavailable, match="one-minute bars only"):
        load_managed_prop_trades(env["con"], setup_ids=env["ids"], target_r=2.0, exit_management=_em_trail(),
                                 penalty_profile="moderate", resolution="1s")
    with pytest.raises(ValueError, match="strictly below"):
        load_managed_prop_trades(env["con"], setup_ids=env["ids"], target_r=1.0, exit_management=_em_trail(),
                                 penalty_profile="moderate")


def test_priced_outcomes_book_dollars_and_ambiguous_or_no_exit_book_only_fees():
    fees = get_fee_profile("zero_fee")
    for outcome in ("WIN", "LOSS", "BREAK_EVEN", "MANAGED_EXIT"):
        net, fee = slipped_trade_dollar(contracts=2, instrument="ES", is_buy=True, outcome_slipped=outcome,
                                        fill_price=5000.0, exit_price=5007.0, fee_profile=fees)
        assert (net, fee) == (700.0, 0.0), outcome                      # 7 pts x $50 x 2
    for outcome in ("AMBIGUOUS", "NO_EXIT"):
        net, _ = slipped_trade_dollar(contracts=2, instrument="ES", is_buy=True, outcome_slipped=outcome,
                                      fill_price=5000.0, exit_price=5007.0, fee_profile=fees)
        assert net == 0.0
    vector = slipped_trade_dollars(
        contracts=[2, 2], instrument=["ES", "ES"], is_buy=[True, False], outcome_slipped=["MANAGED_EXIT", "BREAK_EVEN"],
        fill_price=[5000.0, 5000.0], exit_price=[5007.0, 4995.0], fee_profile=fees)
    assert list(vector["net_pnl_usd"]) == [700.0, 500.0]


# --- Simulate: the same SimulationRequest / ExecutionPolicy -----------------------------------------------------------------


def _payload(env, **execution):
    return {
        "setup_definition_id": env["setup_id"], "mode": "prop", "starts_mode": "all",
        "period": {"start": "2016-01-01", "end": "2019-12-31"},
        "execution_policy": {"direction": "original", "penalty_profile": "moderate", **execution},
        "replay_policy": {"target_r": 2.0, "execution_model_version": "v1", "resolution": "1m"},
        "risk_policy": {"type": "fixed", "risk_usd": 300.0},
        "rulebook": {"starting_balance_usd": 50000.0, "profit_target_usd": 3000.0, "max_loss_usd": 2000.0,
                     "trailing_mode": "static", "trailing_lock_threshold_usd": None,
                     "daily_loss_limit_usd": None, "minimum_trading_days": 0},
        "include_paths": True,
    }


def test_simulate_runs_a_managed_exit_in_prop_mode_deterministically_with_full_provenance(env):
    em = _em_trail()
    request = parse_simulation_request(_payload(env, exit_management=em.canonical()), env["con"])
    first = simulate_setup(env["con"], request)
    second = simulate_setup(env["con"], parse_simulation_request(_payload(env, exit_management=em.canonical()), env["con"]))
    assert json.dumps(first["summary"], sort_keys=True, default=str) == json.dumps(second["summary"], sort_keys=True, default=str)
    assert first["summary"]["evaluations"] > 0 and first["prop_supported"] is True
    assert first["exit_management"]["label"] == "R trail 0.5R after 1R"
    assert first["managed_replay"]["without_bars"] == 0
    assert first["simulation"]["execution_policy"]["exit_management"] == em.canonical()
    assert first["simulation"]["execution_policy"]["lens_label"] == "Original · R trail 0.5R after 1R"
    assert first["replay_coverage"]["layers"][0]["key"] == "managed_bars"
    # A different exit is a different simulation (identity) with different results.
    plain = simulate_setup(env["con"], parse_simulation_request(_payload(env), env["con"]))
    assert plain["simulation"]["simulation_id"] != first["simulation"]["simulation_id"]
    assert plain["summary"]["pct"] != first["summary"]["pct"] or plain["summary"]["terminal_pnl"] != first["summary"]["terminal_pnl"]
    assert "exit_management" not in plain["simulation"]["execution_policy"]          # unmanaged identity untouched


def test_every_managed_strategy_runs_through_simulate_for_both_directions(env):
    exits = (
        ExitManagement.break_even(1.0),
        ExitManagement(strategy=STRATEGY_PREV_BAR_TRAIL, trail_arm_r=1.0),
        ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.0, lock_r=0.5),
        ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=0.5, trail_arm_r=1.0, trail_mode=TRAIL_PREV_BAR),
    )
    for direction in ("original", "reverse"):
        for em in exits:
            result = simulate_setup(env["con"], parse_simulation_request(
                _payload(env, direction=direction, exit_management=em.canonical()), env["con"]))
            assert result["summary"]["evaluations"] > 0, (direction, em.label())
            assert result["direction_mode"] == direction


def test_the_unmanaged_simulation_identity_is_unchanged_by_the_new_field(env):
    request = parse_simulation_request(_payload(env), env["con"])
    assert set(request.execution_policy.canonical()) == {"direction", "break_even_trigger_r", "fee_profile", "penalty_profile"}
    assert request.execution_policy.managed_exit is None


def test_invalid_managed_requests_are_explicit_errors_not_fallbacks(env):
    em = _em_trail().canonical()
    with pytest.raises(SimulationRequestError, match="Prop Evaluation mode"):
        parse_simulation_request({**_payload(env, exit_management=em), "mode": "strategy"}, env["con"])
    bad_resolution = _payload(env, exit_management=em)
    bad_resolution["replay_policy"]["resolution"] = "1s"
    with pytest.raises(SimulationRequestError, match="one-minute bars only"):
        parse_simulation_request(bad_resolution, env["con"])
    with pytest.raises(SimulationRequestError, match="not both"):
        parse_simulation_request(_payload(env, exit_management=em, break_even_trigger_r=1.0), env["con"])
    with pytest.raises(SimulationRequestError, match="strictly below"):
        parse_simulation_request(_payload(env, exit_management={"strategy": "break_even", "be_arm_r": 2.0}), env["con"])
    with pytest.raises(SimulationRequestError, match="Unknown exit_management"):
        parse_simulation_request(_payload(env, exit_management={**em, "stop": 3}), env["con"])
    with pytest.raises(SimulationRequestError, match="does not apply"):
        parse_simulation_request(_payload(env, exit_management={"strategy": "break_even", "be_arm_r": 1.0, "lock_r": 0.5}), env["con"])


# --- missing bars are reported, never hidden ---------------------------------------------------------------------------------


def test_setups_without_bars_are_reported_as_partial_coverage_and_never_traded():
    rows = synthetic_combination_rows(start="2016-01-04", end="2016-04-29")
    con = build_managed_db(rows, lambda r, target_rs=(2.0,): build_combination_db(r, target_rs))
    try:
        victim = str(rows["session_date"].iloc[len(rows) // 2])
        stripped = con.execute(
            "SELECT setup_id FROM setups WHERE CAST(session_date AS VARCHAR) = ?", [victim]).fetchall()
        stripped = [r[0] for r in stripped]
        assert stripped
        con.execute("DELETE FROM bars_1m WHERE CAST(ts_event AS DATE) = CAST(? AS DATE)", [victim])
        ids = [r[0] for r in con.execute("SELECT setup_id FROM setups ORDER BY setup_id").fetchall()]
        source = ManagedReplaySource(con, ids)
        coverage = source.coverage()
        assert coverage["without_bars"] == len(stripped) and set(source.without_bars) == set(stripped)
        outcomes = {o.setup_id: o for o in source.outcomes(
            direction_mode="original", target_r=2.0, exit_management=_em_trail(), slippage="zero")}
        assert all(outcomes[s].outcome == "NO_DATA" for s in stripped)
        book = load_managed_prop_trades(con, setup_ids=ids, target_r=2.0, exit_management=_em_trail(),
                                        penalty_profile="zero", source=source)
        assert not ({t.setup_id for t in book.trades} & set(stripped))
        assert book.managed_coverage["without_bars"] == len(stripped)
        # An unknown setup id is reported as unknown, not silently dropped.
        assert ManagedReplaySource(con, ids[:3] + ["SYN-NOT-A-SETUP"]).coverage()["unknown_ids"] == ["SYN-NOT-A-SETUP"]
    finally:
        con.close()


def test_missing_bar_relation_is_an_explicit_error():
    import duckdb

    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE setups (setup_id VARCHAR)")
    with pytest.raises(ManagedReplayUnavailable, match="bars_1m"):
        ManagedReplaySource(con, ["x"])
    con.close()
