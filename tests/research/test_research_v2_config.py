"""Research V2 run configuration: the finite risk grid, the frozen fixed settings and run identity."""

from __future__ import annotations

import pytest

from src.research.research_v2_config import (
    DEFAULT_BUFFER_DIVISORS,
    DEFAULT_BUFFER_FLOORS_USD,
    DEFAULT_FIXED_RISK_USD,
    DEFAULT_MIN_SUPPORT,
    ENGINE_VERSION,
    MAX_RISK_POLICIES,
    ResearchV2Config,
    ResearchV2ConfigError,
    parse_config,
    parse_risk_grid,
)
from src.research.risk_policies import RiskPolicyDefinition, TYPE_BUFFER, TYPE_FIXED, builtin_by_preset_key
from src.research.prop_simulator import PROP_SIMULATOR_VERSION


# --- the risk grid is finite, explicit and canonical ------------------------------------------------------------


def test_the_default_risk_grid_is_exactly_the_specified_values():
    assert DEFAULT_FIXED_RISK_USD == (100.0, 200.0, 300.0, 400.0, 500.0)
    assert DEFAULT_BUFFER_DIVISORS == (2.0, 3.0, 4.0, 5.0, 6.0)
    assert DEFAULT_BUFFER_FLOORS_USD == (100.0, 200.0, 300.0, 400.0)
    config = parse_config({})
    policies = config.policies()
    assert len(policies) == 5 + 5 * 4
    fixed = [p for p in policies if p.type == TYPE_FIXED]
    buffer = [p for p in policies if p.type == TYPE_BUFFER]
    assert [p.parameters["risk_usd"] for p in fixed] == [100.0, 200.0, 300.0, 400.0, 500.0]
    assert {(p.parameters["divisor"], p.parameters["floor_usd"]) for p in buffer} == {
        (d, f) for d in (2.0, 3.0, 4.0, 5.0, 6.0) for f in (100.0, 200.0, 300.0, 400.0)}


def test_the_grid_is_exactly_what_the_run_configuration_selects_and_nothing_is_generated():
    config = parse_config({"risk": {"fixed": [150, 350], "buffer": {"divisors": [4], "floors": [250, 450]}}})
    policies = config.policies()
    assert [(p.type, dict(p.parameters)) for p in policies] == [
        (TYPE_FIXED, {"risk_usd": 150.0}), (TYPE_FIXED, {"risk_usd": 350.0}),
        (TYPE_BUFFER, {"divisor": 4.0, "floor_usd": 250.0}), (TYPE_BUFFER, {"divisor": 4.0, "floor_usd": 450.0})]
    assert config.canonical()["risk_grid"] == {"fixed_usd": [150.0, 350.0], "buffer": {"divisors": [4.0], "floors_usd": [250.0, 450.0]}}
    assert len(config.canonical()["risk_policy_ids"]) == 4                        # no intermediate value was ever added


def test_every_grid_policy_is_a_canonical_risk_policy_with_the_existing_validation():
    for policy in parse_config({}).policies():
        rebuilt = RiskPolicyDefinition.build(name="x", type=policy.type, parameters=policy.parameters)
        assert rebuilt.id == policy.id and policy.id.startswith("RP-")
        runtime = policy.runtime()
        assert runtime.to_dict()["policy"] == policy.type
    # the existing preset is the same policy as the grid's "Buffer / 3 · $300 floor"
    current = builtin_by_preset_key("buffer_div3_floor300")
    assert current.id in {p.id for p in parse_config({}).policies()}
    assert builtin_by_preset_key("fixed_300").id in {p.id for p in parse_config({}).policies()}


@pytest.mark.parametrize("risk,message", [
    ({"fixed": [-5]}, "positive"), ({"fixed": [0]}, "positive"), ({"fixed": ["abc"]}, "number"),
    ({"buffer": {"divisors": [0], "floors": [100]}}, "positive"), ({"buffer": {"divisors": [3], "floors": [-1]}}, "non-negative"),
    ({"buffer": {"divisors": [3], "floors": []}}, "divisor AND at least one floor"),
    ({"fixed": [], "buffer": {"divisors": [], "floors": []}}, "at least one risk policy"),
    ({"mystery": 1}, "Unknown risk field"),
])
def test_invalid_risk_grids_are_rejected_with_a_clear_message(risk, message):
    with pytest.raises(ResearchV2ConfigError, match=message):
        parse_config({"risk": risk})


def test_semantically_identical_policies_collapse_to_one():
    config = parse_config({"risk": {"fixed": [300, 300.0, "300", 300.00], "buffer": {"divisors": [3, 3.0, "3"], "floors": [300, 300.0]}}})
    assert len(config.policies()) == 2
    assert len({p.id for p in config.policies()}) == 2


def test_a_runaway_grid_is_refused():
    divisors = list(range(1, 30))
    floors = list(range(0, 20))
    with pytest.raises(ResearchV2ConfigError, match=str(MAX_RISK_POLICIES)):
        parse_risk_grid({"fixed": [], "buffer": {"divisors": divisors, "floors": floors}})


# --- fixed run settings -----------------------------------------------------------------------------------------


def test_defaults_match_the_specification():
    config = parse_config({})
    assert config.target_r == 2.0 and config.break_even is None and config.max_depth == 3
    assert config.min_support == DEFAULT_MIN_SUPPORT == 250
    assert config.directions == ("original", "reverse")
    assert config.fee_profile == "prop_firm_standard" and config.penalty_profile == "moderate"
    assert config.one_trade_per_session is False
    assert config.discovery_end.isoformat() == "2019-12-31" and config.confirmation_start.isoformat() == "2020-01-01"
    assert config.rulebook.rulebook_id == "custom_50k" and config.rulebook.daily_loss_limit_usd is None
    assert config.families and len(config.predicate_ids()) == 16


def test_directions_can_be_original_reverse_or_both():
    assert parse_config({"directions": ["original"]}).directions == ("original",)
    assert parse_config({"directions": ["reverse"]}).directions == ("reverse",)
    assert parse_config({"directions": ["reverse", "original"]}).directions == ("original", "reverse")
    for bad in ([], ["sideways"], "original"):
        with pytest.raises(ResearchV2ConfigError):
            parse_config({"directions": bad})


def test_break_even_is_never_searched_and_is_refused_clearly():
    assert parse_config({"break_even": None}).break_even is None
    assert parse_config({"break_even": "off"}).break_even is None
    with pytest.raises(ResearchV2ConfigError, match="Break-even is not searched"):
        parse_config({"break_even": 1.0})


def test_other_universes_are_not_offered():
    with pytest.raises(ResearchV2ConfigError, match="unavailable"):
        parse_config({"opportunity_universe": "other_source_v2"})


def test_the_search_depth_is_between_zero_and_three_and_support_is_positive():
    assert parse_config({"max_depth": 0}).max_depth == 0 and parse_config({"max_depth": 2}).max_depth == 2
    for bad in ({"max_depth": 4}, {"max_depth": -1}, {"max_depth": "x"}, {"min_support": 0}, {"min_support": 2.5}, {"screening_starts": 3}):
        with pytest.raises(ResearchV2ConfigError):
            parse_config(bad)


def test_periods_default_to_the_repository_convention_and_reject_nonsense():
    config = parse_config({"discovery_end": "2021-12-31"})
    assert config.confirmation_start.isoformat() == "2022-01-01"
    for bad in ({"discovery_end": "tomorrow"}, {"discovery_start": "2020-01-01", "discovery_end": "2019-12-31"},
                {"confirmation_end": "2019-06-01"}):
        with pytest.raises(ResearchV2ConfigError):
            parse_config(bad)


def test_the_rulebook_is_a_preset_or_a_full_object_including_the_daily_loss_limit():
    assert parse_config({"rulebook": "custom_100k"}).rulebook.starting_balance_usd == 100_000.0
    config = parse_config({"rulebook": {"rulebook_id": "custom_50k", "daily_loss_limit_usd": 1000}})
    assert config.rulebook.daily_loss_limit_usd == 1000.0
    assert config.canonical()["rulebook"]["daily_loss_limit_usd"] == 1000.0
    with pytest.raises(ResearchV2ConfigError):
        parse_config({"rulebook": "official_topstep"})
    with pytest.raises(ResearchV2ConfigError, match="max_loss"):
        parse_config({"rulebook": {"starting_balance_usd": 50000, "profit_target_usd": 3000, "max_loss_usd": 90000}})


def test_unknown_fields_are_rejected():
    with pytest.raises(ResearchV2ConfigError, match="Unknown field"):
        parse_config({"optimize_everything": True})


# --- identity and the frozen configuration ----------------------------------------------------------------------


def test_the_run_records_the_versions_it_depends_on():
    canonical = parse_config({}).canonical()
    assert canonical["prop_simulator_version"] == PROP_SIMULATOR_VERSION == "2"
    assert canonical["engine_version"] == ENGINE_VERSION and canonical["registry_version"] == "research-predicates-v1"
    assert canonical["opportunity_universe"] == "canonical_setups_v1"
    assert canonical["trading_policy"] == {"one_trade_per_session": False}
    assert canonical["screening"]["starts"] == 100 and canonical["retention"]["rule"] == "epsilon_pareto_pass_fail"


def test_run_id_is_deterministic_and_depends_on_every_searched_or_fixed_setting():
    base = parse_config({}).run_id({"x": 1})
    assert base == parse_config({}).run_id({"x": 1}) and base.startswith("RV2-")
    assert base != parse_config({}).run_id({"x": 2})                                # a different data span is a different run
    for change in ({"min_support": 100}, {"max_depth": 2}, {"target_r": 3}, {"directions": ["original"]}, {"penalty_profile": "light"},
                   {"one_trade_per_session": True}, {"risk": {"fixed": [300]}}, {"discovery_end": "2021-12-31"},
                   {"rulebook": {"rulebook_id": "custom_50k", "daily_loss_limit_usd": 600}}, {"families": ["weekday"]},
                   {"screening_starts": 250}, {"fee_profile": "zero_fee"}):
        assert parse_config(change).run_id({"x": 1}) != base, change


def test_run_id_ignores_parallelism_and_display_only_fields():
    base = parse_config({}).run_id({"x": 1})
    assert parse_config({"workers": 8}).run_id({"x": 1}) == base
    assert parse_config({"name": "my run"}).run_id({"x": 1}) == base


def test_the_display_configuration_adds_labels_without_changing_the_frozen_one():
    config = parse_config({})
    display, canonical = config.display(), config.canonical()
    assert all(display[key] == value for key, value in canonical.items())
    assert display["direction_labels"] == ["Original", "Reverse"] and display["rulebook_display_name"] == "Custom 50K"
    assert len(display["risk_policies"]) == 25 and display["risk_policies"][0]["label"] == "Fixed $100 per trade"
