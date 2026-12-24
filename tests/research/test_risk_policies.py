"""Risk policy definitions: validation, canonical identity, immutable saved presets, runtime equivalence.

A RiskPolicyDefinition is the saved form of the two policies ``prop_simulator`` already implements.  These
tests pin that it adds identity and storage without changing a single sizing number.
"""

from __future__ import annotations

import duckdb
import pytest

from src.research.prop_simulator import (
    CURRENT_RISK_PRESET_ID,
    RISK_POLICY_PRESETS,
    FixedDollarRiskPolicy,
    RemainingBufferRiskPolicy,
)
from src.research.risk_policies import (
    BUILTIN_RISK_POLICIES,
    DEFAULT_PROP_RISK_POLICY_ID,
    DEFAULT_STRATEGY_RISK_POLICY_ID,
    RiskPolicyDefinition,
    RiskPolicyError,
    clone_risk_policy,
    init_risk_policy_table,
    list_risk_policies,
    load_risk_policy,
    resolve_risk_policy,
    save_risk_policy,
)


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()


def buffer(name="Buffer", divisor=3, floor=300):
    return RiskPolicyDefinition.build(name=name, type="buffer_divisor", parameters={"divisor": divisor, "floor_usd": floor})


def fixed(name="Fixed", usd=300):
    return RiskPolicyDefinition.build(name=name, type="fixed", parameters={"risk_usd": usd})


# -- 10/11. validation ------------------------------------------------------------------------------


@pytest.mark.parametrize("usd", [0, -1, float("nan"), float("inf"), "abc"])
def test_fixed_dollar_rejects_non_positive_or_non_finite_risk(usd):
    with pytest.raises(RiskPolicyError):
        fixed(usd=usd)


def test_fixed_dollar_requires_its_one_parameter_and_rejects_strangers():
    with pytest.raises(RiskPolicyError, match="Missing parameter"):
        RiskPolicyDefinition.build(name="x", type="fixed", parameters={})
    with pytest.raises(RiskPolicyError, match="Unknown parameter"):
        RiskPolicyDefinition.build(name="x", type="fixed", parameters={"risk_usd": 300, "divisor": 3})


def test_buffer_divisor_floor_accepts_a_zero_floor():
    assert buffer(divisor=6, floor=0).describe() == "Remaining buffer / 6, $0 floor"


# -- 15/16. invalid divisor / floor -----------------------------------------------------------------


@pytest.mark.parametrize("divisor", [0, -3, float("nan"), float("inf"), "x"])
def test_invalid_divisor_is_rejected(divisor):
    with pytest.raises(RiskPolicyError):
        buffer(divisor=divisor)


@pytest.mark.parametrize("floor", [-1, -0.01, float("nan"), float("inf"), "x"])
def test_invalid_floor_is_rejected(floor):
    with pytest.raises(RiskPolicyError):
        buffer(floor=floor)


def test_unknown_type_and_blank_name_are_rejected():
    with pytest.raises(RiskPolicyError, match="Unknown risk policy type"):
        RiskPolicyDefinition.build(name="x", type="martingale", parameters={})
    with pytest.raises(RiskPolicyError, match="name is required"):
        fixed(name="  ")


# -- 17/18. canonical identity ----------------------------------------------------------------------


def test_identity_is_a_function_of_type_and_parameters_only():
    a = buffer("One", 3, 300)
    b = buffer("Another name", 3.0, "300")
    assert a.id == b.id and a.id.startswith("RP-")
    assert a.semantic() == b.semantic()


def test_every_parameter_and_the_type_change_identity():
    ids = {buffer().id, buffer(divisor=4).id, buffer(floor=250).id, fixed().id, fixed(usd=250).id}
    assert len(ids) == 5
    assert fixed(usd=300).id != buffer(divisor=1, floor=300).id


def test_equal_parameters_map_to_one_identity_regardless_of_provenance():
    manual = buffer()
    cloned = clone_risk_policy(manual, name="A clone")
    assert cloned.id == manual.id and cloned.provenance["source_risk_policy_id"] == manual.id


# -- runtime equivalence ----------------------------------------------------------------------------


def test_runtime_is_the_existing_simulator_policy_object():
    assert buffer(divisor=3, floor=300).runtime() == RemainingBufferRiskPolicy(3.0, 300.0)
    assert fixed(usd=250).runtime() == FixedDollarRiskPolicy(250.0)
    policy = buffer(divisor=6, floor=0).runtime()
    assert policy.risk_budget_usd(remaining_buffer_usd=1800, balance_usd=0) == 300.0
    assert policy.risk_budget_usd(remaining_buffer_usd=0, balance_usd=0) == 0.0


# -- built-in presets -------------------------------------------------------------------------------


def test_builtin_presets_reproduce_the_existing_presets_exactly():
    by_key = {p.provenance["preset_key"]: p for p in BUILTIN_RISK_POLICIES}
    assert set(by_key) == set(RISK_POLICY_PRESETS)
    for key, (label, policy) in RISK_POLICY_PRESETS.items():
        assert by_key[key].name == label and by_key[key].runtime() == policy and by_key[key].builtin
    assert by_key[CURRENT_RISK_PRESET_ID].id == DEFAULT_PROP_RISK_POLICY_ID
    assert by_key["fixed_200"].id == DEFAULT_STRATEGY_RISK_POLICY_ID
    assert dict(by_key["fixed_200"].parameters) == {"risk_usd": 200.0}
    assert dict(by_key[CURRENT_RISK_PRESET_ID].parameters) == {"divisor": 4.0, "floor_usd": 200.0}


def test_builtins_resolve_without_touching_the_database(con):
    assert load_risk_policy(con, DEFAULT_PROP_RISK_POLICY_ID).builtin
    assert con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'risk_policy_definitions_v1'").fetchone()[0] == 0


# -- 12/13/14. saved preset round trip, clone, immutability -----------------------------------------


def test_saved_preset_round_trips(con):
    saved = save_risk_policy(con, buffer("Buffer / 6 · no floor", 6, 0))
    loaded = load_risk_policy(con, saved.id)
    assert loaded is not None and not loaded.builtin
    assert (loaded.id, loaded.name, loaded.type, dict(loaded.parameters)) == (
        saved.id, "Buffer / 6 · no floor", "buffer_divisor", {"divisor": 6.0, "floor_usd": 0.0})
    assert loaded.created_at and loaded.runtime() == RemainingBufferRiskPolicy(6.0, 0.0)
    assert [p.id for p in list_risk_policies(con)][-1] == saved.id


def test_saving_the_same_parameters_again_never_overwrites_or_renames(con):
    first = save_risk_policy(con, buffer("First name", 5, 100))
    again = save_risk_policy(con, buffer("Second name", 5, 100))
    assert again.id == first.id and again.name == "First name" and again.created_at == first.created_at
    assert con.execute("SELECT count(*) FROM risk_policy_definitions_v1").fetchone()[0] == 1


def test_saving_a_builtin_does_not_persist_a_row(con):
    init_risk_policy_table(con)
    saved = save_risk_policy(con, buffer("Mine", 4, 200))
    assert saved.builtin and saved.name != "Mine"
    assert con.execute("SELECT count(*) FROM risk_policy_definitions_v1").fetchone()[0] == 0


def test_clone_creates_a_new_draft_and_leaves_the_source_untouched(con):
    source = save_risk_policy(con, buffer("Source", 4, 200))
    draft = clone_risk_policy(source, name="Edited", parameters={"divisor": 8, "floor_usd": 200})
    assert draft.id != source.id and draft.created_at is None
    assert load_risk_policy(con, draft.id) is None          # a draft is not saved until asked
    saved = save_risk_policy(con, draft)
    assert load_risk_policy(con, source.id).parameters == source.parameters
    assert dict(saved.parameters) == {"divisor": 8.0, "floor_usd": 200.0}


def test_stored_rows_cannot_be_edited_through_the_api_surface(con):
    saved = save_risk_policy(con, fixed("Original", 275))
    assert not any(name.startswith(("update_", "edit_", "rename_")) for name in dir(__import__("src.research.risk_policies", fromlist=["x"])))
    assert load_risk_policy(con, saved.id).name == "Original"


# -- resolution forms -------------------------------------------------------------------------------


def test_resolve_accepts_ids_legacy_preset_keys_and_inline_parameters(con):
    saved = save_risk_policy(con, fixed("Mine", 400))
    assert resolve_risk_policy(con, saved.id).id == saved.id
    assert resolve_risk_policy(con, {"id": saved.id}).id == saved.id
    assert resolve_risk_policy(con, "buffer_div4_floor200").id == DEFAULT_PROP_RISK_POLICY_ID
    inline = resolve_risk_policy(con, {"type": "buffer_divisor", "divisor": 4, "floor_usd": 200})
    assert inline.id == DEFAULT_PROP_RISK_POLICY_ID
    assert resolve_risk_policy(con, {"policy": "fixed", "risk_usd": 400}).id == saved.id


def test_resolve_rejects_unknown_ids_and_bad_shapes(con):
    with pytest.raises(RiskPolicyError, match="not found"):
        resolve_risk_policy(con, "RP-doesnotexist")
    with pytest.raises(RiskPolicyError):
        resolve_risk_policy(con, 5)
    with pytest.raises(RiskPolicyError):
        resolve_risk_policy(con, {"type": "buffer_divisor", "divisor": 0, "floor_usd": 1})
