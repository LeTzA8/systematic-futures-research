"""SimulationRequest: separation of the five concepts, validation, backend defaults and semantic identity."""

from __future__ import annotations

from datetime import date

import duckdb
import pytest

from src.research.risk_policies import DEFAULT_PROP_RISK_POLICY_ID, DEFAULT_STRATEGY_RISK_POLICY_ID
from src.research.simulation_request import (
    ExecutionPolicy,
    PeriodSpec,
    SimulationRequestError,
    StartsSpec,
    TradingPolicy,
    parse_simulation_request,
    simulation_identity,
)

SETUP = "SD-0123456789abcdef"
PERIOD = (date(2023, 1, 1), date(2026, 7, 24))


@pytest.fixture(scope="module")
def con():
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()


def parse(con, **payload):
    return parse_simulation_request({"setup_definition_id": SETUP, **payload}, con)


def sim_id(con, **payload):
    return simulation_identity(parse(con, **payload), PERIOD)


# -- 29/42. ALL eligible starts is the backend default -----------------------------------------------


def test_unspecified_starts_mode_means_all_eligible_starts(con):
    request = parse(con)
    assert request.starts == StartsSpec(None) and request.starts.mode == "all" and request.starts.requested is None


def test_explicit_all_and_null_are_the_same_as_unspecified(con):
    assert parse(con, starts_mode="all").starts.requested is None
    assert parse(con, starts_mode=None).starts.requested is None
    assert parse(con, starts_mode="ALL").starts.mode == "all"


@pytest.mark.parametrize("count", [50, 100, 250, "37"])
def test_sampling_is_an_explicit_choice(con, count):
    request = parse(con, starts_mode="sample", starts_count=count)
    assert request.starts.mode == "sample" and request.starts.requested == int(count)


@pytest.mark.parametrize("payload", [
    {"starts_mode": "sample"}, {"starts_mode": "sample", "starts_count": 0}, {"starts_mode": "sample", "starts_count": -5},
    {"starts_mode": "sample", "starts_count": "x"}, {"starts_mode": "all", "starts_count": 100}, {"starts_mode": "everything"},
])
def test_invalid_start_selection_is_a_request_error(con, payload):
    with pytest.raises(SimulationRequestError):
        parse(con, **payload)


# -- defaults and the five concepts ------------------------------------------------------------------


def test_defaults_are_strategy_mode_full_period_original_unmanaged_no_trading_cap(con):
    request = parse(con)
    assert request.mode == "strategy" and request.period == PeriodSpec() and request.period.mode == "full"
    assert request.trading_policy == TradingPolicy(one_trade_per_session=False)
    assert request.execution_policy == ExecutionPolicy("original", None, "prop_firm_standard", "moderate")
    assert request.replay_policy.target_r == 2.0 and request.rulebook is None
    assert request.risk_policy.id == DEFAULT_STRATEGY_RISK_POLICY_ID


def test_prop_mode_defaults_to_the_current_buffer_policy_and_the_custom_50k_rulebook(con):
    request = parse(con, mode="prop")
    assert request.risk_policy.id == DEFAULT_PROP_RISK_POLICY_ID
    assert request.rulebook.rulebook_id == "custom_50k" and request.rulebook.is_official is False


def test_strategy_mode_carries_no_account_rulebook(con):
    assert parse(con, mode="strategy", rulebook="custom_150k").rulebook is None


def test_one_trade_per_session_is_a_trading_policy_not_a_setup_condition(con):
    request = parse(con, trading_policy={"one_trade_per_session": True})
    assert request.trading_policy.one_trade_per_session is True
    assert "one trade per session" in request.trading_policy.describe().lower()
    with pytest.raises(SimulationRequestError, match="Unknown trading policy"):
        parse(con, trading_policy={"max_trades": 1})


def test_period_forms(con):
    assert parse(con, period="full").period == PeriodSpec()
    assert parse(con, period="2023-01-01..2024-01-01").period == PeriodSpec(date(2023, 1, 1), date(2024, 1, 1))
    assert parse(con, period={"start": "2023-01-01"}).period == PeriodSpec(date(2023, 1, 1), None)
    for bad in ("2024-01-01..2023-01-01", "yesterday", "2023-13-01..", {"start": "x"}):
        with pytest.raises(SimulationRequestError):
            parse(con, period=bad)


# -- 43. validation errors ---------------------------------------------------------------------------


@pytest.mark.parametrize("payload,message", [
    ({"mode": "optimizer"}, "Unsupported simulation mode"),
    ({"execution_policy": {"direction": "sideways"}}, "direction_mode"),
    ({"execution_policy": {"break_even_trigger_r": -1}}, "positive"),
    ({"execution_policy": {"break_even_trigger_r": 2.0}}, "strictly below target_r"),
    ({"execution_policy": {"fee_profile": "free_lunch"}}, "fee profile"),
    ({"execution_policy": {"penalty_profile": "tsunami"}}, "slippage profile"),
    ({"replay_policy": {"target_r": 0}}, "target_r"),
    ({"replay_policy": {"resolution": "1h"}}, "resolution"),
    ({"risk_policy": "RP-unknown"}, "Invalid risk policy"),
    ({"risk_policy": {"type": "fixed", "risk_usd": -1}}, "Invalid risk policy"),
    ({"mode": "prop", "rulebook": "official_topstep"}, "Unknown rulebook"),
    ({"mode": "prop", "rulebook": {"starting_balance_usd": 50000, "profit_target_usd": 3000, "max_loss_usd": 60000}}, "max_loss"),
    ({"mystery": 1}, "Unknown field"),
])
def test_invalid_configuration_is_a_clear_request_error(con, payload, message):
    with pytest.raises(SimulationRequestError, match=message):
        parse(con, **payload)


def test_missing_setup_and_non_object_bodies_are_request_errors(con):
    with pytest.raises(SimulationRequestError, match="setup_definition_id is required"):
        parse_simulation_request({}, con)
    with pytest.raises(SimulationRequestError, match="JSON object"):
        parse_simulation_request(None, con)


def test_buffer_risk_in_strategy_mode_is_refused_because_it_needs_an_account(con):
    with pytest.raises(SimulationRequestError, match="needs an account rulebook"):
        parse(con, mode="strategy", risk_policy="buffer_div4_floor200")
    assert parse(con, mode="prop", risk_policy="fixed_200").risk_policy.type == "fixed"


def test_break_even_below_target_is_accepted_with_reverse(con):
    request = parse(con, execution_policy={"direction": "reverse", "break_even_trigger_r": 1.0})
    assert request.execution_policy.direction == "reverse" and request.execution_policy.break_even_trigger_r == 1.0


# -- 17. identity is semantic, never a human name ---------------------------------------------------


def test_identity_ignores_names_aliases_and_equal_parameter_spellings(con):
    base = sim_id(con, mode="prop")
    assert sim_id(con, mode="prop", risk_policy={"type": "buffer_divisor", "divisor": 4.0, "floor_usd": "200", "name": "x"}) == base
    assert sim_id(con, mode="prop", risk_policy="buffer_div4_floor200") == base
    assert sim_id(con, mode="prop", rulebook={**parse(con, mode="prop").rulebook.to_dict(), "display_name": "Renamed"}) == base
    assert sim_id(con, mode="prop", starts_mode="all") == base
    assert sim_id(con, mode="prop", execution_policy={"penalty_profile": "MODERATE"}) == base
    assert base.startswith("SIM-")


@pytest.mark.parametrize("override", [
    {"mode": "prop"},
    {"risk_policy": {"type": "fixed", "risk_usd": 250}},
    {"execution_policy": {"fee_profile": "zero_fee"}},
    {"execution_policy": {"fee_profile": "retail_standard"}},
    {"execution_policy": {"penalty_profile": "heavy"}},
    {"execution_policy": {"direction": "reverse"}},
    {"execution_policy": {"break_even_trigger_r": 1.0}},
    {"replay_policy": {"target_r": 3.0}},
    {"trading_policy": {"one_trade_per_session": True}},
    {"starts_mode": "sample", "starts_count": 100},
    {"starts_mode": "sample", "starts_count": 50},
    {"setup_definition_id": "SD-ffffffffffffffff"},
])
def test_each_simulation_affecting_input_changes_identity(con, override):
    assert sim_id(con, **override) != sim_id(con)


def test_rulebook_and_account_comparison_change_prop_identity_only(con):
    prop = sim_id(con, mode="prop")
    assert sim_id(con, mode="prop", rulebook="custom_100k") != prop
    assert sim_id(con, mode="prop", compare_accounts=True) != prop
    assert sim_id(con, mode="strategy", rulebook="custom_100k") == sim_id(con, mode="strategy")
    assert sim_id(con, mode="strategy", compare_accounts=True) == sim_id(con, mode="strategy")


def test_resolved_period_is_part_of_identity_but_display_options_are_not(con):
    request = parse(con)
    assert simulation_identity(request, PERIOD) != simulation_identity(request, (PERIOD[0], date(2026, 8, 1)))
    assert simulation_identity(parse(con, include_paths=False), PERIOD) == simulation_identity(request, PERIOD)
    assert simulation_identity(parse(con, detail_start_date="2023-02-01"), PERIOD) == simulation_identity(request, PERIOD)
