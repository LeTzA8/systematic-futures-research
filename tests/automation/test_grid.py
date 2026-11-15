"""Batch planner: N Research candidates x M valid deployment configurations is exactly N x M, with provenance (pure)."""

from __future__ import annotations

from src.automation.config import parse_automation_config
from src.automation.grid import (
    candidate_groups,
    count_configurations,
    expand_account_configs,
    expand_exit_configs,
    iter_deployments,
)

FIXED = {"type": "fixed", "parameters": {"risk_usd": 300}}
BUFFER = {"type": "buffer_divisor", "parameters": {"divisor": 3, "floor_usd": 300}}


def batch(n_setups=3):
    candidates = []
    for i in range(n_setups):
        for direction, risk in (("original", FIXED), ("reverse", BUFFER), ("original", BUFFER)):
            candidates.append({"setup_definition_id": f"SD-{i}", "direction": direction, "risk_policy": risk,
                               "source_research_run_id": "RV-1", "source_research_result_id": f"RR-{i}-{direction}-{risk['type']}"})
    return parse_automation_config({
        "candidates": candidates,
        "exit_space": {"target_rs": [1.0, 2.0], "strategies": {
            "fixed_target": {}, "break_even": {"be_arm_rs": [0.5, 1.0]},
            "r_trail": {"trail_arm_rs": [0.5], "trail_distance_rs": [0.25, 0.5]}}},
        "account_space": {"dlls_usd": [None, 1000], "one_trade_per_session": [False, True], "min_trading_days": [0, 3]},
        "source": {"mode": "research_run", "research_run_id": "RV-1", "selection": "pareto"},
    })


def test_n_candidates_times_m_valid_configurations_is_exactly_n_times_m_with_provenance():
    cfg = batch()
    n = len(cfg.candidates)
    exits = expand_exit_configs(cfg)
    accounts = expand_account_configs(cfg)
    # fixed x 2 targets + BE (t=1: 0.5; t=2: 0.5, 1.0) + R trail (1 arm x 2 distances) x 2 targets = 2 + 3 + 4
    assert n == 9 and len(exits) == 2 + 3 + 4 and len(accounts) == 8
    rows = list(iter_deployments(cfg))
    assert len(rows) == n * len(exits) * len(accounts) == count_configurations(cfg) == cfg.size()["total_configurations"]
    per_candidate: dict[str, int] = {}
    for _, _, deployment in rows:
        per_candidate[deployment.candidate.candidate_key()] = per_candidate.get(deployment.candidate.candidate_key(), 0) + 1
        # provenance travels with every deployment
        assert deployment.candidate.source_research_run_id == "RV-1"
        assert deployment.candidate.source_research_result_id.startswith("RR-")
    assert set(per_candidate.values()) == {len(exits) * len(accounts)} and len(per_candidate) == n


def test_the_expansion_order_is_deterministic_and_indexes_are_dense():
    cfg = batch()
    first = [(d.config_index, d.result_id(cfg)) for _, _, d in iter_deployments(cfg)]
    second = [(d.config_index, d.result_id(cfg)) for _, _, d in iter_deployments(batch())]
    assert first == second
    assert [i for i, _ in first] == list(range(len(first)))
    assert len({r for _, r in first}) == len(first)


def test_candidates_sharing_a_setup_and_direction_are_one_replay_group_sharing_every_book():
    cfg = batch()
    groups = candidate_groups(cfg)
    assert [(g.setup_definition_id, g.direction, len(g.candidates)) for g in groups] == [
        ("SD-0", "original", 2), ("SD-0", "reverse", 1), ("SD-1", "original", 2), ("SD-1", "reverse", 1),
        ("SD-2", "original", 2), ("SD-2", "reverse", 1)]
    # Within one (group, exit) chunk, every candidate of the group x every account configuration, in that order.
    chunks: dict[tuple[int, int], list] = {}
    for group_index, exit_index, deployment in iter_deployments(cfg):
        chunks.setdefault((group_index, exit_index), []).append(deployment)
    sizes = {len(v) for (g, _), v in chunks.items() if len(groups[g].candidates) == 2}
    assert sizes == {2 * 8}
    first_chunk = chunks[(0, 0)]
    assert [d.account for d in first_chunk[:8]] == expand_account_configs(cfg)


def test_a_deployment_carries_its_exit_and_account_configuration_and_a_matching_frozen_rulebook():
    cfg = batch(1)
    for _, _, d in iter_deployments(cfg):
        assert d.rulebook.daily_loss_limit_usd == d.account.dll_usd
        assert d.rulebook.minimum_trading_days == d.account.minimum_trading_days
        em = d.exit.exit_management
        assert (em.strategy != "break_even") or em.be_arm_r < d.exit.target_r
        record = d.to_dict(cfg)
        assert record["exit"]["strategy"] == em.strategy and record["target_r"] == d.exit.target_r
        assert record["candidate"]["source_research_result_id"] == d.candidate.source_research_result_id
