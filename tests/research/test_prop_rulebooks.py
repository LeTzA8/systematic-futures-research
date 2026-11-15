"""Reusable Prop rulebooks: validation, semantic identity, immutability, additive storage, read-only reads."""

from __future__ import annotations

import duckdb
import pytest

from src.research.prop_rulebooks import (
    BUILTIN_PROP_RULEBOOKS,
    RULEBOOK_TABLE,
    PropRulebookDefinition,
    PropRulebookError,
    PropRulebookNotFoundError,
    clone_prop_rulebook,
    list_prop_rulebooks,
    load_prop_rulebook,
    require_prop_rulebook,
    rulebook_definition_id,
    save_prop_rulebook,
)
from src.research.prop_simulator import PROP_RULEBOOK_PRESETS, PropRuleBook
from src.research.research_v2_config import parse_config
from src.research.simulation_request import resolve_rulebook
from src.research.store_utils import table_exists

VALUES = {
    "starting_balance_usd": 50_000, "profit_target_usd": 3_500, "max_loss_usd": 2_250, "trailing_mode": "eod",
    "trailing_lock_threshold_usd": 50_500, "daily_loss_limit_usd": 1_200, "minimum_trading_days": 3,
}


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()


def build(name="My rulebook", **overrides):
    return PropRulebookDefinition.build(name=name, values={**VALUES, **overrides})


# ---- built-in templates ----------------------------------------------------------------------------------------------


def test_builtin_templates_are_exactly_the_code_presets():
    assert [d.template_key for d in BUILTIN_PROP_RULEBOOKS] == list(PROP_RULEBOOK_PRESETS)
    for definition in BUILTIN_PROP_RULEBOOKS:
        preset = PROP_RULEBOOK_PRESETS[definition.template_key]
        assert definition.builtin and definition.rulebook_id == preset.rulebook_id
        assert definition.to_prop_rulebook() == preset                                   # identical simulator object
        payload = definition.to_dict()
        assert payload["rulebook_id"] == preset.rulebook_id and payload["display_name"] == preset.display_name
        assert payload["starting_balance_usd"] == preset.starting_balance_usd and payload["is_official"] is False


def test_builtin_templates_are_not_mutated_by_saving_anything(con):
    before = {key: preset.to_dict() for key, preset in PROP_RULEBOOK_PRESETS.items()}
    save_prop_rulebook(con, build())
    save_prop_rulebook(con, build("Another", max_loss_usd=2_000))
    assert {key: preset.to_dict() for key, preset in PROP_RULEBOOK_PRESETS.items()} == before


# ---- identity --------------------------------------------------------------------------------------------------------


def test_identity_is_semantic_and_name_free():
    first, renamed = build("First"), build("Renamed", )
    assert first.id == renamed.id and first.id.startswith("PR-") and len(first.id) == 3 + 16
    assert build(max_loss_usd=2_300).id != first.id
    assert build(daily_loss_limit_usd=None).id != first.id                                # DLL on/off is a different rulebook
    assert build(trailing_lock_threshold_usd=None).id != first.id
    assert build(minimum_trading_days=0).id != first.id
    assert rulebook_definition_id(VALUES) == first.id


def test_equivalent_spellings_resolve_to_the_same_identity():
    spelled = {**VALUES, "starting_balance_usd": "50000", "profit_target_usd": 3500.0, "daily_loss_limit_usd": "1200",
               "trailing_lock_threshold_usd": 50500.0, "minimum_trading_days": "3"}
    assert PropRulebookDefinition.build(name="x", values=spelled).id == build().id


def test_blank_nullable_fields_are_none_never_zero():
    definition = build(trailing_lock_threshold_usd="", daily_loss_limit_usd="off")
    assert definition.values["trailing_lock_threshold_usd"] is None and definition.values["daily_loss_limit_usd"] is None
    book = definition.to_prop_rulebook()
    assert book.trailing_lock_threshold_usd is None and book.daily_loss_limit_usd is None
    assert definition.to_dict()["daily_loss_limit_usd"] is None


def test_a_saved_rulebook_with_template_values_resolves_to_the_template(con):
    preset = PROP_RULEBOOK_PRESETS["custom_50k"]
    definition = PropRulebookDefinition.from_prop_rulebook(preset, name="My 50K")
    saved = save_prop_rulebook(con, definition)
    assert saved.builtin and saved.template_key == "custom_50k"
    assert not table_exists(con, RULEBOOK_TABLE)                                          # nothing was stored


# ---- validation is the simulator's own ------------------------------------------------------------------------------


@pytest.mark.parametrize(("overrides", "message"), (
    ({"starting_balance_usd": 0}, "starting_balance_usd must be positive"),
    ({"profit_target_usd": -1}, "profit_target_usd must be positive"),
    ({"max_loss_usd": 0}, "max_loss_usd must be positive"),
    ({"max_loss_usd": 60_000}, "smaller than starting_balance_usd"),
    ({"trailing_mode": "intraday"}, "Unsupported trailing mode"),
    ({"trailing_mode": "nonsense"}, "Unknown trailing mode"),
    ({"trailing_mode": "static"}, "only applies to a trailing drawdown mode"),            # a lock with a static drawdown
    ({"trailing_lock_threshold_usd": 40_000}, "cannot be below the initial failure threshold"),
    ({"daily_loss_limit_usd": 0}, "daily_loss_limit_usd must be positive"),
    ({"minimum_trading_days": -1}, "cannot be negative"),
    ({"starting_balance_usd": None}, "Missing rulebook field"),
))
def test_invalid_rulebooks_are_rejected_with_the_simulators_own_message(overrides, message):
    with pytest.raises(PropRulebookError, match=message):
        build(**overrides)


def test_a_name_and_known_fields_only():
    with pytest.raises(PropRulebookError, match="name is required"):
        PropRulebookDefinition.build(name="  ", values=VALUES)
    with pytest.raises(PropRulebookError, match="Unknown rulebook field"):
        PropRulebookDefinition.build(name="x", values={**VALUES, "is_official": True})


def test_static_drawdown_with_no_lock_and_dll_off_is_valid():
    definition = build(trailing_mode="static", trailing_lock_threshold_usd=None, daily_loss_limit_usd=None)
    assert definition.to_prop_rulebook().trailing_mode == "static"


# ---- storage ---------------------------------------------------------------------------------------------------------


def test_reads_never_create_the_table(con):
    assert list_prop_rulebooks(con) == list(BUILTIN_PROP_RULEBOOKS)
    assert load_prop_rulebook(con, "PR-0000000000000000") is None
    assert load_prop_rulebook(con, "custom_50k").builtin
    assert not table_exists(con, RULEBOOK_TABLE)


def test_save_load_list_round_trip(con):
    saved = save_prop_rulebook(con, build("Saved one"))
    assert table_exists(con, RULEBOOK_TABLE) and saved.created_at
    loaded = load_prop_rulebook(con, saved.id)
    assert loaded.name == "Saved one" and loaded.values == build().values and loaded.provenance == {"kind": "manual"}
    assert loaded.to_prop_rulebook().daily_loss_limit_usd == 1_200.0
    listed = list_prop_rulebooks(con)
    assert [d.id for d in listed[:3]] == [d.id for d in BUILTIN_PROP_RULEBOOKS] and listed[3].id == saved.id
    assert require_prop_rulebook(con, saved.id).id == saved.id
    with pytest.raises(PropRulebookNotFoundError):
        require_prop_rulebook(con, "PR-ffffffffffffffff")


def test_nullable_values_round_trip_through_storage(con):
    saved = save_prop_rulebook(con, build("No lock, no DLL", trailing_lock_threshold_usd=None, daily_loss_limit_usd=None))
    loaded = load_prop_rulebook(con, saved.id)
    assert loaded.values["trailing_lock_threshold_usd"] is None and loaded.values["daily_loss_limit_usd"] is None
    assert load_prop_rulebook(con, saved.id).to_dict()["daily_loss_limit_usd"] is None


def test_saving_the_same_values_again_returns_the_first_record_and_never_overwrites(con):
    first = save_prop_rulebook(con, build("First name"))
    again = save_prop_rulebook(con, build("Second name", ))
    assert again.id == first.id and again.name == "First name"
    assert con.execute(f"SELECT count(*) FROM {RULEBOOK_TABLE}").fetchone()[0] == 1


def test_different_values_create_a_new_record_and_the_old_one_is_unchanged(con):
    first = save_prop_rulebook(con, build("Original"))
    second = save_prop_rulebook(con, build("Tighter", max_loss_usd=2_000))
    assert second.id != first.id
    assert con.execute(f"SELECT count(*) FROM {RULEBOOK_TABLE}").fetchone()[0] == 2
    assert load_prop_rulebook(con, first.id).values == build().values


def test_clone_is_an_unsaved_draft_with_provenance_and_never_touches_the_source(con):
    source = save_prop_rulebook(con, build("Source"))
    draft = clone_prop_rulebook(source, name="Copy of Source", values={"max_loss_usd": 2_000})
    assert draft.id != source.id and draft.values["max_loss_usd"] == 2_000.0
    assert draft.provenance == {"kind": "clone", "source_rulebook_definition_id": source.id}
    assert con.execute(f"SELECT count(*) FROM {RULEBOOK_TABLE}").fetchone()[0] == 1     # a draft is not stored
    unchanged = clone_prop_rulebook(source, name="Exact copy")
    assert unchanged.id == source.id                                                      # same values, same identity


# ---- a run never depends on a saved rulebook -------------------------------------------------------------------------


def test_historical_research_config_is_unchanged_by_later_rulebook_saves_and_renames(con):
    """A Research run freezes the full values; creating or 'renaming' rulebooks afterwards cannot change its meaning."""
    book = build("Frozen at run time").to_prop_rulebook()
    config = parse_config({"rulebook": book.to_dict(), "families": [], "max_depth": 0})
    frozen = config.canonical()["rulebook"]
    run_id = config.run_id({"fingerprint": 1})

    save_prop_rulebook(con, build("Frozen at run time"))
    save_prop_rulebook(con, build("Looser", max_loss_usd=2_500, profit_target_usd=4_000))
    renamed = save_prop_rulebook(con, build("Renamed later"))
    assert renamed.name == "Frozen at run time"                                         # even a re-save keeps the first name

    again = parse_config({"rulebook": book.to_dict(), "families": [], "max_depth": 0})
    assert again.canonical()["rulebook"] == frozen and again.run_id({"fingerprint": 1}) == run_id
    assert frozen == {
        "starting_balance_usd": 50_000.0, "profit_target_usd": 3_500.0, "max_loss_usd": 2_250.0, "trailing_mode": "eod",
        "trailing_lock_threshold_usd": 50_500.0, "daily_loss_limit_usd": 1_200.0, "minimum_trading_days": 3,
    }


def test_run_identity_depends_on_rulebook_values_not_on_its_name_or_id():
    values = build().to_prop_rulebook().to_dict()
    renamed = {**values, "rulebook_id": "custom", "display_name": "Anything else", "notes": "different"}
    a = parse_config({"rulebook": values, "families": [], "max_depth": 0})
    b = parse_config({"rulebook": renamed, "families": [], "max_depth": 0})
    assert a.run_id() == b.run_id()
    c = parse_config({"rulebook": {**values, "max_loss_usd": 2_000.0}, "families": [], "max_depth": 0})
    assert c.run_id() != a.run_id()


def test_a_saved_rulebook_is_accepted_as_a_full_inline_rulebook_by_the_simulator_and_research():
    book = build("Saved").to_prop_rulebook()
    assert resolve_rulebook(book.to_dict()) == book or resolve_rulebook(book.to_dict()).to_dict() == book.to_dict()
    assert isinstance(parse_config({"rulebook": book.to_dict()}).rulebook, PropRuleBook)


def test_dll_off_and_on_round_trip_into_the_research_config():
    on = parse_config({"rulebook": build().to_prop_rulebook().to_dict()})
    off = parse_config({"rulebook": build(daily_loss_limit_usd=None).to_prop_rulebook().to_dict()})
    assert on.rulebook.daily_loss_limit_usd == 1_200.0 and off.rulebook.daily_loss_limit_usd is None
    assert on.canonical()["rulebook"]["daily_loss_limit_usd"] == 1_200.0 and off.canonical()["rulebook"]["daily_loss_limit_usd"] is None
    assert on.run_id() != off.run_id()
