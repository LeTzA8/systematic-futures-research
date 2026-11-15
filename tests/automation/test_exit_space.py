"""The exit search space is a CONDITIONAL grid: only valid, strategy-specific configurations, deterministically ordered."""

from __future__ import annotations

import json

import pytest

from src.automation.config import AutomationConfigError
from src.automation.exit_space import (
    DEFAULT_BE_ARM_RS, DEFAULT_LOCK_ARM_RS, DEFAULT_LOCK_RS, DEFAULT_TARGET_RS, DEFAULT_TRAIL_ARM_RS,
    DEFAULT_TRAIL_DISTANCE_RS, ExitSearchSpace,
)


def space(strategies, targets=(1.0, 2.0, 3.0)):
    return ExitSearchSpace.from_payload({"target_rs": list(targets), "strategies": strategies})


def by_strategy(configs):
    out = {}
    for c in configs:
        out.setdefault(c.strategy, []).append(c)
    return out


def test_a_fixed_target_carries_no_management_fields_whatever_else_is_selected():
    configs = by_strategy(space({"fixed_target": {}, "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5]}}).expand())
    for config in configs["fixed_target"]:
        assert config.exit_management.canonical() == {"strategy": "fixed_target"}


def test_a_previous_bar_trail_has_no_distance_and_an_r_trail_always_has_one():
    configs = by_strategy(space({"prev_bar_trail": {"trail_arm_rs": [1.0]}, "r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5, 1.0]}}).expand())
    assert all(c.exit_management.trail_distance_r is None for c in configs["prev_bar_trail"])
    assert all(c.exit_management.trail_distance_r in (0.5, 1.0) for c in configs["r_trail"])


def test_be_then_trail_obeys_trail_arm_at_or_after_be_arm_and_a_distance_only_in_r_distance_mode():
    sp = space({"be_then_trail": {"be_arm_rs": [0.5, 1.0, 1.5], "trail_arm_rs": [0.5, 1.0, 1.5, 2.0],
                                  "trail_modes": ["r_distance", "prev_bar"], "trail_distance_rs": [0.5]}}, targets=(3.0,))
    configs = sp.expand()
    assert configs, "the grid must not be empty"
    for c in configs:
        em = c.exit_management
        assert em.trail_arm_r >= em.be_arm_r, em.label()
        assert (em.trail_distance_r is not None) == (em.trail_mode == "r_distance")
    # 3 BE arms x 4 trail arms = 12 pairs, of which trail >= be: 3 + 3 + 2 + ... counted exactly:
    pairs = {(c.exit_management.be_arm_r, c.exit_management.trail_arm_r) for c in configs}
    assert pairs == {(be, tr) for be in (0.5, 1.0, 1.5) for tr in (0.5, 1.0, 1.5, 2.0) if tr >= be}
    assert len(configs) == len(pairs) * 2                  # each pair in both trail modes (one distance)


def test_every_arm_point_is_strictly_below_the_target_it_is_paired_with():
    configs = space({"break_even": {"be_arm_rs": [0.5, 1.0, 1.5, 2.0, 2.5]},
                     "profit_lock": {"lock_arm_rs": [1.0, 2.0, 3.0], "lock_rs": [0.0, 0.5]}}, targets=(1.0, 2.0, 3.0)).expand()
    for c in configs:
        for arm in c.exit_management.arm_points:
            assert arm < c.target_r, (c.label(), arm)
    # BE arm 2.0 only exists for the 3R target; BE arms 2.5 as well; nothing below the 1R target arms at 1R.
    assert {c.target_r for c in configs if c.strategy == "break_even" and c.exit_management.be_arm_r == 2.5} == {3.0}
    assert not [c for c in configs if c.target_r == 1.0 and c.strategy == "break_even" and c.exit_management.be_arm_r >= 1.0]


def test_profit_lock_requires_the_lock_below_its_arm_and_allows_a_zero_lock():
    configs = space({"profit_lock": {"lock_arm_rs": [1.0, 1.5], "lock_rs": [0.0, 0.5, 1.0, 1.25]}}, targets=(3.0,)).expand()
    assert all(c.exit_management.lock_r < c.exit_management.lock_arm_r for c in configs)
    assert any(c.exit_management.lock_r == 0.0 for c in configs)
    assert {(c.exit_management.lock_arm_r, c.exit_management.lock_r) for c in configs} == {
        (1.0, 0.0), (1.0, 0.5), (1.5, 0.0), (1.5, 0.5), (1.5, 1.0), (1.5, 1.25)}


def test_a_strategy_toggled_off_with_false_is_not_selected_and_true_means_its_defaults():
    off = space({"fixed_target": {}, "break_even": False, "r_trail": False})
    assert {c.strategy for c in off.expand()} == {"fixed_target"}
    on = space({"fixed_target": False, "break_even": True})
    assert {c.strategy for c in on.expand()} == {"break_even"}
    assert all(c.exit_management.be_arm_r < c.target_r for c in on.expand())          # defaults, arm strictly below target
    with pytest.raises(AutomationConfigError):
        space({"fixed_target": False, "break_even": False})                                        # nothing left to run


def test_the_count_shown_to_the_user_is_the_number_of_valid_configurations_and_exclusions_are_counted():
    sp = space({"fixed_target": {}, "break_even": {"be_arm_rs": [0.5, 1.0, 2.5]}}, targets=(1.0, 2.0, 3.0))
    breakdown = {row["strategy"]: row for row in sp.breakdown()}
    assert breakdown["fixed_target"]["configurations"] == 3 and breakdown["fixed_target"]["excluded"] == 0
    # t=1: arm 0.5 only; t=2: 0.5, 1.0; t=3: 0.5, 1.0, 2.5 -> 6 valid of 9, 3 excluded.
    assert breakdown["break_even"]["configurations"] == 6 and breakdown["break_even"]["excluded"] == 3
    assert sp.count() == len(sp.expand()) == 9


def test_the_expansion_is_deterministic_ordered_and_free_of_duplicates():
    payload = {"target_rs": [3.0, 1.0, 2.0, 2.0], "strategies": {
        "r_trail": {"trail_arm_rs": [1.5, 0.5], "trail_distance_rs": [0.75, 0.25]}, "fixed_target": {},
        "break_even": {"be_arm_rs": [1.0, 0.5, 0.5]}}}
    first, second = ExitSearchSpace.from_payload(payload), ExitSearchSpace.from_payload(json.loads(json.dumps(payload)))
    keys = [c.key() for c in first.expand()]
    assert keys == [c.key() for c in second.expand()] and len(keys) == len(set(keys))
    targets = [c.target_r for c in first.expand()]
    assert targets == sorted(targets)                                    # target ascending
    order = [c.strategy for c in first.expand() if c.target_r == 3.0]
    assert order == sorted(order, key=["fixed_target", "break_even", "r_trail"].index)  # strategy order
    assert first.to_dict() == second.to_dict()


def test_arbitrary_positive_target_values_serialise_deterministically_and_are_never_rounded():
    sp = ExitSearchSpace.from_payload({"target_rs": [1.25, "0.875", 7, 1.1], "strategies": {"fixed_target": {}}})
    assert sp.target_rs == (0.875, 1.1, 1.25, 7.0)
    assert [c.target_r for c in sp.expand()] == [0.875, 1.1, 1.25, 7.0]            # 1.25R is NOT turned into 1.5R
    assert sp.to_dict()["target_rs"] == [0.875, 1.1, 1.25, 7.0]
    assert json.dumps(sp.to_dict(), sort_keys=True) == json.dumps(
        ExitSearchSpace.from_payload({"target_rs": [7, 1.1, 0.875, 1.25], "strategies": {"fixed_target": {}}}).to_dict(), sort_keys=True)


def test_the_documented_defaults():
    assert DEFAULT_TARGET_RS == (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
    assert DEFAULT_BE_ARM_RS == (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
    assert DEFAULT_TRAIL_ARM_RS == (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
    assert DEFAULT_TRAIL_DISTANCE_RS == (0.25, 0.5, 0.75, 1.0, 1.5)
    assert DEFAULT_LOCK_ARM_RS == (1.0, 1.5, 2.0, 2.5, 3.0) and DEFAULT_LOCK_RS == (0.0, 0.25, 0.5, 0.75, 1.0)
    default = ExitSearchSpace.from_payload(None)
    assert default.target_rs == DEFAULT_TARGET_RS and default.selected_strategies == ("fixed_target",)
    full = ExitSearchSpace.from_payload({"strategies": {s: {} for s in (
        "fixed_target", "break_even", "r_trail", "prev_bar_trail", "be_then_trail", "profit_lock")}})
    assert full.count() > 500 and full.has_managed_strategy                   # every strategy, every default


@pytest.mark.parametrize("payload, message", [
    ({"target_rs": [0], "strategies": {"fixed_target": {}}}, "positive"),
    ({"target_rs": [-1.5], "strategies": {"fixed_target": {}}}, "positive"),
    ({"target_rs": [], "strategies": {"fixed_target": {}}}, "at least one"),
    ({"target_rs": [2.0], "strategies": {}}, "at least one exit strategy"),
    ({"target_rs": [2.0], "strategies": {"martingale": {}}}, "Unknown exit strategy"),
    ({"target_rs": [2.0], "strategies": {"break_even": {"be_arm_rs": [-0.5]}}}, "positive"),
    ({"target_rs": [2.0], "strategies": {"break_even": {"be_arm_rs": []}}}, "at least one"),
    ({"target_rs": [2.0], "strategies": {"r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0]}}}, "positive"),
    ({"target_rs": [2.0], "strategies": {"r_trail": {"trail_arm_rs": [-1.0], "trail_distance_rs": [0.5]}}}, "positive"),
    ({"target_rs": [2.0], "strategies": {"profit_lock": {"lock_arm_rs": [1.0], "lock_rs": [-0.25]}}}, "non-negative"),
    ({"target_rs": [2.0], "strategies": {"r_trail": {"trail_arm_rs": [1.0], "trail_distance_rs": [0.5], "stop": 1}}}, "Unknown R Trail field"),
    ({"target_rs": [2.0], "strategies": {"break_even": {"be_arm_rs": [2.0]}}}, "no valid exit configuration"),   # arm >= every target
    ({"target_rs": [2.0], "strategies": {"be_then_trail": {"be_arm_rs": [1.5], "trail_arm_rs": [1.0], "trail_modes": ["prev_bar"]}}}, "no valid exit configuration"),
    ({"target_rs": [2.0], "strategies": {"be_then_trail": {"trail_modes": ["sideways"]}}}, "trail_modes"),
    ({"target_rs": [2.0], "strategies": {"be_then_trail": {"trail_modes": []}}}, "at least one trail mode"),
    ({"directions": ["original"]}, "Unknown exit_space"),
    ({"target_rs": [2.0], "risk": {"fixed": [100]}}, "Unknown exit_space"),
])
def test_invalid_exit_spaces_are_rejected_with_a_reason(payload, message):
    with pytest.raises(AutomationConfigError, match=message):
        ExitSearchSpace.from_payload(payload)
