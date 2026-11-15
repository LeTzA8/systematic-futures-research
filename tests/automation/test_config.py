"""Automation configuration: fixed Research candidates, deployment search space, identity, validation (pure)."""

from __future__ import annotations

import json

import pytest

from src.automation.candidates import ResearchCandidate, normalize_candidates, risk_from_mapping
from src.automation.config import (
    AUTOMATION_ENGINE_VERSION,
    LARGE_EXPERIMENT_CONFIGURATIONS,
    VERY_LARGE_EXPERIMENT_CONFIGURATIONS,
    AccountSearchSpace,
    AutomationConfigError,
    BaseRuleBookConfig,
    ExecutionConfig,
    parse_automation_config,
)

FIXED = {"type": "fixed", "parameters": {"risk_usd": 300}}
BUFFER = {"type": "buffer_divisor", "parameters": {"divisor": 3, "floor_usd": 300}}


def cand(setup="SD-A", direction="original", risk=FIXED, **extra):
    return {"setup_definition_id": setup, "direction": direction, "risk_policy": risk, **extra}


def config(candidates=None, **overrides):
    payload = {"candidates": candidates or [cand()], **overrides}
    return parse_automation_config(payload)


# --- the fixed candidate -----------------------------------------------------------------------------------------------------


def test_the_candidate_is_setup_plus_risk_plus_direction_and_none_of_them_is_in_the_search_space():
    cfg = config([cand("SD-A", "reverse", BUFFER, source_research_run_id="RV-1", source_research_result_id="RR-1")],
                 exit_space={"target_rs": [1, 2], "strategies": {"fixed_target": {}, "break_even": {"be_arm_rs": [0.5]}}})
    canonical = cfg.canonical()
    assert canonical["automation_version"] == 2 and canonical["engine_version"] == AUTOMATION_ENGINE_VERSION
    [candidate] = canonical["candidates"]
    assert candidate["setup_definition_id"] == "SD-A" and candidate["direction"] == "reverse"
    assert candidate["risk_policy"] == {"type": "buffer_divisor", "parameters": {"divisor": 3.0, "floor_usd": 300.0}}
    assert candidate["source_research_run_id"] == "RV-1" and candidate["source_research_result_id"] == "RR-1"
    # The swept dimensions are deployment ones only.
    assert set(canonical["exit_space"]) == {"target_rs", "strategies"}
    assert set(canonical["account_space"]) >= {"dlls_usd", "one_trade_per_session", "min_trading_days"}
    assert "directions" not in json.dumps(canonical["exit_space"]) and "risk_sweep" not in json.dumps(canonical)


def test_expansion_never_alters_the_candidate_it_was_given():
    from src.automation.grid import iter_deployments

    cfg = config([cand("SD-A", "reverse", BUFFER), cand("SD-B", "original", FIXED)],
                 exit_space={"target_rs": [1, 2, 3], "strategies": {"fixed_target": {}, "r_trail": {"trail_arm_rs": [0.5, 1.0], "trail_distance_rs": [0.5]}}},
                 account_space={"dlls_usd": [None, 500], "one_trade_per_session": [False, True], "min_trading_days": [0, 3]})
    before = [json.dumps(c.canonical(), sort_keys=True) for c in cfg.candidates]
    seen = set()
    for _, _, deployment in iter_deployments(cfg):
        seen.add((deployment.candidate.setup_definition_id, deployment.candidate.direction,
                  json.dumps(deployment.candidate.risk_policy.semantic(), sort_keys=True)))
    assert [json.dumps(c.canonical(), sort_keys=True) for c in cfg.candidates] == before
    assert seen == {("SD-A", "reverse", json.dumps(risk_from_mapping(BUFFER).semantic(), sort_keys=True)),
                    ("SD-B", "original", json.dumps(risk_from_mapping(FIXED).semantic(), sort_keys=True))}


def test_old_style_payloads_that_swept_risk_and_direction_are_refused_with_an_explanation():
    with pytest.raises(AutomationConfigError, match="no longer sweeps Direction or Risk Policy"):
        parse_automation_config({"setup_definition_id": "SD-A", "search_space": {"directions": ["original", "reverse"]}})
    for field in ("directions", "risk_sweep", "risk"):
        with pytest.raises(AutomationConfigError, match="Direction and Risk Policy belong to the fixed Research candidate"):
            AccountSearchSpace.from_payload({field: ["original"]})
    with pytest.raises(AutomationConfigError, match="break-even is an exit strategy"):
        config(execution={"break_even": 1.0})


def test_a_candidate_needs_all_three_fixed_parts():
    for broken in ({"direction": "original", "risk_policy": FIXED},                     # no setup
                   {"setup_definition_id": "SD-A", "risk_policy": FIXED},                # no direction
                   {"setup_definition_id": "SD-A", "direction": "original"},             # no risk policy
                   {"setup_definition_id": "SD-A", "direction": "sideways", "risk_policy": FIXED}):
        with pytest.raises(AutomationConfigError):
            parse_automation_config({"candidates": [broken]})
    with pytest.raises(AutomationConfigError, match="At least one Research candidate"):
        parse_automation_config({"candidates": []})
    with pytest.raises(AutomationConfigError, match="Invalid candidate risk policy"):
        parse_automation_config({"candidates": [cand(risk={"type": "fixed", "parameters": {"risk_usd": 0}})]})


# --- duplicates ----------------------------------------------------------------------------------------------------------------


def test_candidates_differing_only_in_risk_or_direction_are_different_candidates_not_duplicates():
    cfg = config([cand("SD-A", "original", FIXED), cand("SD-A", "reverse", BUFFER), cand("SD-A", "original", BUFFER),
                  cand("SD-A", "reverse", FIXED)])
    assert len(cfg.candidates) == 4 and cfg.source.duplicates == ()
    assert len({c.candidate_key() for c in cfg.candidates}) == 4


def test_semantic_duplicates_collapse_deterministically_and_keep_every_result_id_as_provenance():
    entries = [cand("SD-A", "original", FIXED, source_research_run_id="RV", source_research_result_id=rid)
               for rid in ("RR-9", "RR-1", "RR-5")]
    for order in (entries, list(reversed(entries))):
        cfg = config(order)
        [only] = cfg.candidates
        assert only.source_research_result_id == "RR-1"                       # the first in deterministic order
        assert only.merged_research_result_ids == ("RR-5", "RR-9")
        [duplicate] = cfg.source.duplicates
        assert duplicate["kept"] == "RR-1" and duplicate["merged"] == ["RR-5", "RR-9"] and duplicate["occurrences"] == 3
    assert config(entries).run_id() == config(list(reversed(entries))).run_id()


def test_duplicates_without_research_provenance_are_still_reported():
    cfg = config([cand("SD-A", "original", FIXED), cand("SD-A", "original", FIXED)])
    assert len(cfg.candidates) == 1 and cfg.source.duplicates[0]["occurrences"] == 2


def test_normalize_candidates_orders_candidates_sharing_a_replay_next_to_each_other():
    parsed = [ResearchCandidate.from_payload(cand(s, d, r)) for s, d, r in
              (("SD-B", "original", FIXED), ("SD-A", "reverse", FIXED), ("SD-A", "original", BUFFER), ("SD-A", "original", FIXED))]
    ordered, _ = normalize_candidates(parsed)
    assert [(c.setup_definition_id, c.direction) for c in ordered] == [
        ("SD-A", "original"), ("SD-A", "original"), ("SD-A", "reverse"), ("SD-B", "original")]


# --- DLL / one trade / minimum days --------------------------------------------------------------------------------------------


def test_dll_fractions_of_the_mll_resolve_to_exact_frozen_dollars_and_deduplicate():
    cfg = config(account_space={"dlls_usd": [None, 1000, 1500], "dll_fractions_of_mll": [0.25, 0.5, 1.0]},
                 base_rulebook={"max_loss_usd": 2000})
    assert cfg.dll_values == (None, 500.0, 1000.0, 1500.0, 2000.0)            # 50% of $2,000 == the absolute $1,000
    assert [r["usd"] for r in cfg.dll_resolution] == [500.0, 1000.0, 2000.0]
    canonical = cfg.canonical()["account_space"]
    assert canonical["dlls_resolved_usd"] == [None, 500.0, 1000.0, 1500.0, 2000.0]
    # A fraction does not stay dynamic: a different MLL freezes different dollars and is a different run.
    other = config(account_space={"dlls_usd": [None, 1000, 1500], "dll_fractions_of_mll": [0.25, 0.5, 1.0]},
                   base_rulebook={"max_loss_usd": 2500})
    assert other.dll_values != cfg.dll_values and other.run_id() != cfg.run_id()


def test_dll_one_trade_and_minimum_days_validation():
    for bad in ({"dlls_usd": [0]}, {"dlls_usd": [-500]}, {"dlls_usd": ["abc"]}, {"dlls_usd": []},
                {"dll_fractions_of_mll": [0]}, {"dll_fractions_of_mll": [1.5]}, {"dll_fractions_of_mll": [-0.5]},
                {"min_trading_days": [-1]}, {"min_trading_days": []}, {"min_trading_days": [1.5]},
                {"one_trade_per_session": []}, {"one_trade_per_session": ["maybe"]}):
        with pytest.raises(AutomationConfigError):
            AccountSearchSpace.from_payload(bad)
    ok = AccountSearchSpace.from_payload({"dlls_usd": ["off", 750, 750.0], "one_trade_per_session": [True, False, "on"],
                                          "min_trading_days": [5, 0, 5, 2]})
    assert ok.dlls_usd == (None, 750.0) and ok.one_trade_per_session == (False, True) and ok.min_trading_days == (0, 2, 5)
    default = AccountSearchSpace.from_payload(None)
    assert default.dlls_usd == (None,) and default.one_trade_per_session == (False,) and default.min_trading_days == (0,)


# --- identity ------------------------------------------------------------------------------------------------------------------


BASE_EXIT = {"target_rs": [2.0], "strategies": {"r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]}}}


def test_changing_any_semantic_field_changes_the_run_identity_and_nothing_else_does():
    base = config(exit_space=BASE_EXIT)
    assert base.run_id().startswith("AUT-") and base.run_id() == config(exit_space=json.loads(json.dumps(BASE_EXIT))).run_id()
    changes = {
        "exit target": config(exit_space={**BASE_EXIT, "target_rs": [3.0]}),
        "trail arm": config(exit_space={"target_rs": [2.0], "strategies": {"r_trail": {"trail_arm_rs": [1.5], "trail_distance_rs": [0.5]}}}),
        "trail distance": config(exit_space={"target_rs": [2.0], "strategies": {"r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.75]}}}),
        "strategy": config(exit_space={"target_rs": [2.0], "strategies": {"prev_bar_trail": {"trail_arm_rs": [1.0]}}}),
        "risk": config([cand(risk=BUFFER)], exit_space=BASE_EXIT),
        "direction": config([cand(direction="reverse")], exit_space=BASE_EXIT),
        "setup": config([cand(setup="SD-B")], exit_space=BASE_EXIT),
        "provenance": config([cand(source_research_run_id="RV-1", source_research_result_id="RR-1")], exit_space=BASE_EXIT),
        "dll": config(exit_space=BASE_EXIT, account_space={"dlls_usd": [750]}),
        "one trade": config(exit_space=BASE_EXIT, account_space={"one_trade_per_session": [True]}),
        "min days": config(exit_space=BASE_EXIT, account_space={"min_trading_days": [3]}),
        "rulebook": config(exit_space=BASE_EXIT, base_rulebook={"profit_target_usd": 3500}),
        "fee": config(exit_space=BASE_EXIT, execution={"fee_profile": "retail_standard"}),
        "penalty": config(exit_space=BASE_EXIT, execution={"penalty_profile": "heavy"}),
        "periods": config(exit_space=BASE_EXIT, periods={"discovery_end": "2021-12-31"}),
    }
    ids = {name: c.run_id() for name, c in changes.items()}
    assert base.run_id() not in ids.values() and len(set(ids.values())) == len(ids), ids
    # Labels are names, not identity.
    assert config([cand(setup_label="Whatever it is called")], exit_space=BASE_EXIT).run_id() == base.run_id()


def test_the_prop_simulator_version_is_part_of_the_run_identity_and_matches_the_shared_simulator(monkeypatch):
    import src.automation.config as cfg_module
    from src.automation import compat

    base = config(exit_space=BASE_EXIT)
    base_id = base.run_id()                              # computed (and cached) BEFORE the version changes
    assert base.canonical()["prop_simulator_version"] == compat.PROP_SIMULATOR_VERSION
    try:
        from src.research.prop_simulator import PROP_SIMULATOR_VERSION as shared
    except ImportError:                                  # a logic-only checkout: the pure fallback is the only definition
        pass
    else:
        assert compat.PROP_SIMULATOR_VERSION == shared    # the real simulator's version is used when it can be imported
    monkeypatch.setattr(cfg_module, "PROP_SIMULATOR_VERSION", "999")
    bumped = config(exit_space=BASE_EXIT)
    assert bumped.canonical()["prop_simulator_version"] == "999" and bumped.run_id() != base_id


def test_every_deployment_identity_covers_candidate_exit_account_rulebook_execution_and_versions():
    from src.automation.grid import iter_deployments

    cfg = config([cand("SD-A"), cand("SD-A", risk=BUFFER)], exit_space={"target_rs": [2.0], "strategies": {
        "fixed_target": {}, "break_even": {"be_arm_rs": [0.5, 1.0]}}},
        account_space={"dlls_usd": [None, 500], "one_trade_per_session": [False, True], "min_trading_days": [0, 3]})
    deployments = [d for _, _, d in iter_deployments(cfg)]
    ids = [d.result_id(cfg) for d in deployments]
    assert len(ids) == len(set(ids)) == 2 * 3 * 8
    canonical = deployments[0].canonical(cfg)
    assert {"run_id", "candidate", "target_r", "exit", "managed_exit_version", "dll_usd", "one_trade_per_session",
            "minimum_trading_days", "rulebook", "execution", "periods", "simulator_version", "engine_version"} <= set(canonical)
    assert canonical["execution"]["managed_exit_version"] == "managed-exit-v1"


# --- fixed execution -------------------------------------------------------------------------------------------------------------


def test_the_penalty_profile_is_one_fixed_moderate_scenario_and_fee_and_penalty_are_never_swept():
    cfg = config()
    assert cfg.execution.penalty_profile == "moderate" and cfg.execution.fee_profile == "prop_firm_standard"
    assert cfg.execution.resolution == "1m"
    heavy = config(execution={"penalty_profile": "heavy"})
    assert heavy.execution.penalty_profile == "heavy"
    with pytest.raises(AutomationConfigError, match="Unknown field"):
        parse_automation_config({"candidates": [cand()], "penalty_profiles": ["zero", "light", "moderate"]})
    with pytest.raises(AutomationConfigError):
        ExecutionConfig(penalty_profile="martian")
    with pytest.raises(AutomationConfigError):
        ExecutionConfig(fee_profile="free-money")
    with pytest.raises(AutomationConfigError, match="Unsupported managed exit version"):
        ExecutionConfig(managed_exit_version="managed-exit-v0")


def test_managed_exits_require_one_minute_replay_and_fixed_targets_may_use_either_resolution():
    with pytest.raises(AutomationConfigError, match="one-minute bars only"):
        config(exit_space={"target_rs": [2.0], "strategies": {"break_even": {"be_arm_rs": [1.0]}}}, execution={"resolution": "1s"})
    assert config(exit_space={"target_rs": [2.0], "strategies": {"fixed_target": {}}}, execution={"resolution": "1s"}).execution.resolution == "1s"
    with pytest.raises(AutomationConfigError, match="Unsupported resolution"):
        ExecutionConfig(resolution="5m")


def test_base_rulebook_validation():
    with pytest.raises(AutomationConfigError):
        BaseRuleBookConfig(starting_balance_usd=50000, max_loss_usd=50000)
    with pytest.raises(AutomationConfigError):
        BaseRuleBookConfig(trailing_mode="magic_trailing")
    with pytest.raises(AutomationConfigError, match="Unsupported trailing mode"):
        BaseRuleBookConfig(trailing_mode="intraday")


# --- sizing ----------------------------------------------------------------------------------------------------------------------


def test_the_experiment_size_is_the_exact_product_with_a_per_strategy_breakdown():
    cfg = config([cand("SD-A", "original", FIXED), cand("SD-A", "reverse", FIXED), cand("SD-B", "original", FIXED)],
                 exit_space={"target_rs": [1, 2], "strategies": {"fixed_target": {}, "break_even": {"be_arm_rs": [0.5, 1.0]}}},
                 account_space={"dlls_usd": [None, 1000], "one_trade_per_session": [False, True], "min_trading_days": [0, 1, 3]})
    size = cfg.size()
    # exit configs: fixed x2 + BE (t=1: 0.5; t=2: 0.5, 1.0) = 2 + 3 = 5 ; account: 2 x 2 x 3 = 12 ; candidates: 3
    assert size["candidate_count"] == 3 and size["exit_configurations_per_candidate"] == 5
    assert size["account_configurations"] == 12 and size["configurations_per_candidate"] == 60
    assert size["total_configurations"] == 180 == 3 * 5 * 12
    assert {row["strategy"]: row["configurations"] for row in size["exit_breakdown"]} == {"fixed_target": 2, "break_even": 3}
    assert size["replay_groups"] == 3 and size["managed_replays"] == 3 * 3 and size["warning"] is None


def test_large_and_very_large_experiments_warn_but_are_never_blocked():
    # 12 candidates x (every strategy at its defaults) x a wide account space
    candidates = [cand(f"SD-{i}", d) for i in range(6) for d in ("original", "reverse")]
    cfg = config(candidates, exit_space={"strategies": {s: {} for s in (
        "fixed_target", "break_even", "r_trail", "prev_bar_trail", "be_then_trail", "profit_lock")}},
        account_space={"dlls_usd": [None, 500, 1000], "one_trade_per_session": [False, True], "min_trading_days": [0, 3]})
    size = cfg.size()
    assert size["total_configurations"] >= VERY_LARGE_EXPERIMENT_CONFIGURATIONS
    assert size["warning"] == "very_large" and "Very large experiment" in size["warning_message"]
    mid = config([cand("SD-A")], exit_space={"strategies": {s: {} for s in ("fixed_target", "break_even", "r_trail", "prev_bar_trail", "be_then_trail")}},
                 account_space={"dlls_usd": [None, 500, 750], "one_trade_per_session": [False, True], "min_trading_days": [0, 1, 2, 3, 5]})
    assert LARGE_EXPERIMENT_CONFIGURATIONS <= mid.size()["total_configurations"] < VERY_LARGE_EXPERIMENT_CONFIGURATIONS
    assert mid.size()["warning"] == "large" and mid.display()["size"]["warning"] == "large"


# --- serialisation ---------------------------------------------------------------------------------------------------------------


def test_the_canonical_form_round_trips_to_the_same_identity():
    cfg = config([cand("SD-A", "reverse", BUFFER, source_research_run_id="RV", source_research_result_id="RR-1", setup_label="A"),
                  cand("SD-B", "original", FIXED, source_research_run_id="RV", source_research_result_id="RR-2")],
                 exit_space={"target_rs": [1.25, 2.0], "strategies": {"fixed_target": {}, "profit_lock": {"lock_arm_rs": [1.0], "lock_rs": [0, 0.5]}}},
                 account_space={"dlls_usd": [None, 750], "dll_fractions_of_mll": [0.5], "one_trade_per_session": [False, True], "min_trading_days": [0, 3]},
                 source={"mode": "research_run", "research_run_id": "RV", "selection": "pareto", "requested_result_ids": ["RR-1", "RR-2"]})
    canonical = json.loads(json.dumps(cfg.canonical()))
    again = parse_automation_config({
        "candidates": canonical["candidates"], "source": canonical["source"], "exit_space": canonical["exit_space"],
        "account_space": {k: canonical["account_space"][k] for k in ("dlls_usd", "dll_fractions_of_mll", "one_trade_per_session", "min_trading_days")},
        "base_rulebook": canonical["base_rulebook"], "execution": canonical["execution"], "periods": canonical["periods"],
    })
    assert again.run_id() == cfg.run_id() and again.canonical() == cfg.canonical()
