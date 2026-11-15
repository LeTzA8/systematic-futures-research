"""ExitManagement: the one shared description of managed exits (validation, conditional fields, identity)."""

from __future__ import annotations

import pytest

from src.replay.exit_management import (
    FIXED_TARGET,
    MANAGED_EXIT_VERSION,
    STRATEGY_BE_THEN_TRAIL,
    STRATEGY_BREAK_EVEN,
    STRATEGY_FIXED_TARGET,
    STRATEGY_PREV_BAR_TRAIL,
    STRATEGY_PROFIT_LOCK,
    STRATEGY_R_TRAIL,
    TRAIL_PREV_BAR,
    TRAIL_R_DISTANCE,
    ExitManagement,
    ExitManagementError,
)


def test_fixed_target_carries_no_management_fields():
    assert FIXED_TARGET.canonical() == {"strategy": "fixed_target"}
    assert not FIXED_TARGET.is_managed
    for field, value in (("be_arm_r", 1.0), ("trail_arm_r", 1.0), ("trail_distance_r", 0.5), ("lock_arm_r", 1.5), ("lock_r", 0.5)):
        with pytest.raises(ExitManagementError, match="does not apply"):
            ExitManagement(strategy=STRATEGY_FIXED_TARGET, **{field: value})


def test_each_strategy_requires_its_own_parameters_and_rejects_foreign_ones():
    # Previous-bar trail has no distance; R trail has no lock; break-even has no trail arm.
    with pytest.raises(ExitManagementError, match="does not apply"):
        ExitManagement(strategy=STRATEGY_PREV_BAR_TRAIL, trail_arm_r=1.0, trail_distance_r=0.5)
    with pytest.raises(ExitManagementError, match="does not apply"):
        ExitManagement(strategy=STRATEGY_BREAK_EVEN, be_arm_r=1.0, trail_arm_r=2.0)
    with pytest.raises(ExitManagementError, match="does not apply"):
        ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=1.0, trail_distance_r=0.5, lock_r=0.5)
    for strategy, kwargs in (
        (STRATEGY_BREAK_EVEN, {}),
        (STRATEGY_R_TRAIL, {"trail_arm_r": 1.0}),                       # distance missing
        (STRATEGY_R_TRAIL, {"trail_distance_r": 0.5}),                  # arm missing
        (STRATEGY_PREV_BAR_TRAIL, {}),
        (STRATEGY_PROFIT_LOCK, {"lock_arm_r": 1.5}),
        (STRATEGY_BE_THEN_TRAIL, {"be_arm_r": 1.0, "trail_arm_r": 2.0}),  # mode missing
    ):
        with pytest.raises(ExitManagementError, match="requires"):
            ExitManagement(strategy=strategy, **kwargs)


def test_trail_modes_are_implied_or_explicit_and_distance_follows_the_mode():
    r = ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=1.5, trail_distance_r=0.5)
    assert r.trail_mode == TRAIL_R_DISTANCE
    p = ExitManagement(strategy=STRATEGY_PREV_BAR_TRAIL, trail_arm_r=1.5)
    assert p.trail_mode == TRAIL_PREV_BAR and p.trail_distance_r is None
    with pytest.raises(ExitManagementError, match="uses trail_mode"):
        ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=1.0, trail_distance_r=0.5, trail_mode=TRAIL_PREV_BAR)
    # BE -> Trail: the distance exists exactly when the mode is R distance.
    ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=2.0, trail_mode=TRAIL_R_DISTANCE, trail_distance_r=0.5)
    ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=2.0, trail_mode=TRAIL_PREV_BAR)
    with pytest.raises(ExitManagementError, match="only applies to an R-distance"):
        ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=2.0, trail_mode=TRAIL_PREV_BAR, trail_distance_r=0.5)
    with pytest.raises(ExitManagementError, match="requires trail_distance_r"):
        ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=2.0, trail_mode=TRAIL_R_DISTANCE)


def test_invalid_numbers_are_rejected():
    for bad in (0, -0.5, float("nan"), float("inf"), "abc", None):
        with pytest.raises(ExitManagementError):
            ExitManagement(strategy=STRATEGY_BREAK_EVEN, be_arm_r=bad)
    with pytest.raises(ExitManagementError, match="positive"):
        ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=1.0, trail_distance_r=0)       # distance <= 0
    with pytest.raises(ExitManagementError, match="positive"):
        ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=-1.0, trail_distance_r=0.5)    # negative arm
    with pytest.raises(ExitManagementError, match="non-negative"):
        ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.5, lock_r=-0.25)
    with pytest.raises(ExitManagementError, match="Unknown exit strategy"):
        ExitManagement(strategy="martingale")


def test_be_then_trail_requires_the_trail_arm_at_or_after_the_break_even_arm():
    ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.5, trail_arm_r=1.5, trail_mode=TRAIL_PREV_BAR)   # equal is fine
    with pytest.raises(ExitManagementError, match="must be at least be_arm_r"):
        ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.5, trail_arm_r=1.0, trail_mode=TRAIL_PREV_BAR)


def test_profit_lock_requires_lock_below_arm_and_allows_zero():
    ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.5, lock_r=0)           # 0R lock is break-even-like
    ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.5, lock_r=1.25)
    for lock in (1.5, 2.0):
        with pytest.raises(ExitManagementError, match="must be below lock_arm_r"):
            ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.5, lock_r=lock)


def test_every_arm_point_must_be_strictly_below_the_hard_target():
    em = ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=2.0, trail_mode=TRAIL_PREV_BAR)
    em.validate_against_target(2.5)
    with pytest.raises(ExitManagementError, match="trail_arm_r.*strictly below"):
        em.validate_against_target(2.0)                    # equal to the target can never arm first
    with pytest.raises(ExitManagementError, match="be_arm_r"):
        ExitManagement.break_even(2.0).validate_against_target(1.5)
    FIXED_TARGET.validate_against_target(0.5)              # nothing to arm


def test_identity_is_deterministic_normalised_and_changes_with_every_semantic_field():
    a = ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=1.5, trail_distance_r=0.5)
    same = ExitManagement(strategy="R_TRAIL", trail_arm_r="1.5", trail_distance_r=0.5000000001)  # noise below 1e-6 is dropped
    assert a == same and a.policy_id() == same.policy_id() and a.canonical() == same.canonical()
    assert a.policy_id().startswith("XP-")

    variants = [
        ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=1.75, trail_distance_r=0.5),
        ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=1.5, trail_distance_r=0.75),
        ExitManagement(strategy=STRATEGY_PREV_BAR_TRAIL, trail_arm_r=1.5),
        ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=1.5, trail_mode=TRAIL_R_DISTANCE, trail_distance_r=0.5),
        ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.25, trail_arm_r=1.5, trail_mode=TRAIL_R_DISTANCE, trail_distance_r=0.5),
        ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=1.5, trail_mode=TRAIL_PREV_BAR),
        ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.5, lock_r=0.5),
        ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.5, lock_r=0.25),
        ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.0, lock_r=0.5),
        ExitManagement.break_even(1.0),
        FIXED_TARGET,
    ]
    ids = {v.policy_id() for v in variants} | {a.policy_id()}
    assert len(ids) == len(variants) + 1, "any semantic difference must produce a different identity"
    # The semantics version is part of the identity: the same parameters under other rules are a different policy.
    assert MANAGED_EXIT_VERSION in ("managed-exit-v1",)


def test_payload_round_trip_is_strict():
    em = ExitManagement(strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=2.0, trail_mode=TRAIL_R_DISTANCE, trail_distance_r=0.5)
    assert ExitManagement.from_payload(em.canonical()) == em
    assert ExitManagement.from_payload(em.to_dict()) == em           # display fields tolerated
    assert ExitManagement.from_payload(None) == FIXED_TARGET
    assert ExitManagement.from_payload({"strategy": "break_even", "be_arm_r": "1.5"}) == ExitManagement.break_even(1.5)
    with pytest.raises(ExitManagementError, match="Unknown exit_management field"):
        ExitManagement.from_payload({"strategy": "r_trail", "trail_arm_r": 1, "trail_distance_r": 0.5, "stop_loss": 1})
    with pytest.raises(ExitManagementError, match="must be an object"):
        ExitManagement.from_payload([1, 2])


def test_labels_are_readable_and_distinct():
    assert FIXED_TARGET.label() == "Fixed target"
    assert ExitManagement.break_even(1.25).label() == "Break-even @ 1.25R"
    assert ExitManagement(strategy=STRATEGY_R_TRAIL, trail_arm_r=1.5, trail_distance_r=0.5).label() == "R trail 0.5R after 1.5R"
    assert ExitManagement(strategy=STRATEGY_PREV_BAR_TRAIL, trail_arm_r=2.0).label() == "Previous 1m bar trail after 2R"
    assert ExitManagement(strategy=STRATEGY_PROFIT_LOCK, lock_arm_r=1.5, lock_r=0.5).label() == "Lock +0.5R @ 1.5R"
    assert ExitManagement(
        strategy=STRATEGY_BE_THEN_TRAIL, be_arm_r=1.0, trail_arm_r=2.0, trail_mode=TRAIL_R_DISTANCE, trail_distance_r=0.75
    ).label() == "BE @ 1R → R trail 0.75R after 2R"
