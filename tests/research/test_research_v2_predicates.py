"""Research V2 predicate registry: a small, explicit, human-readable, version-controlled search vocabulary.

The snapshot test pins the ENTIRE searchable universe, so adding or changing a predicate is a deliberate,
reviewable act (bump REGISTRY_VERSION and this list together).
"""

from __future__ import annotations

import ast
import itertools
from pathlib import Path

import pandas as pd
import pytest

from src.research import research_v2_predicates as reg
from src.research.feature_catalog import feature_catalog
from src.research.setup_definitions import ORIGIN_GATE_FEATURE_IDS, build_match_query
from src.research.setup_matches import resolve_setup_matches

# (id, feature, operator, value): the complete v1 universe.
SNAPSHOT = [
    ("sequence.first", "setup_sequence", "=", 1),
    ("sequence.second", "setup_sequence", "=", 2),
    ("sequence.third_or_later", "setup_sequence", ">=", 3),
    ("market.es", "instrument", "=", "ES"),
    ("market.nq", "instrument", "=", "NQ"),
    ("direction.bullish", "side", "=", "buy"),
    ("direction.bearish", "side", "=", "sell"),
    ("weekday.mon", "session_weekday", "=", 1),
    ("weekday.tue", "session_weekday", "=", 2),
    ("weekday.wed", "session_weekday", "=", 3),
    ("weekday.thu", "session_weekday", "=", 4),
    ("weekday.fri", "session_weekday", "=", 5),
    ("risk.ge8", "risk_ticks", ">=", 8),
    ("risk.ge16", "risk_ticks", ">=", 16),
    ("risk.ge24", "risk_ticks", ">=", 24),
    ("risk.ge32", "risk_ticks", ">=", 32),
]
FAMILIES = ["opportunity_sequence", "market", "direction", "weekday", "risk_size"]


# --- the universe is explicit and reviewable --------------------------------------------------------------------


def test_the_entire_v1_predicate_universe_is_pinned():
    assert [(d.id, d.feature_id, d.operator, d.value) for d in reg.predicates()] == SNAPSHOT
    assert reg.REGISTRY_VERSION == "research-predicates-v1" and len(reg.predicates()) == 16
    assert [family.id for family in reg.FAMILIES] == FAMILIES


def test_the_risk_grid_is_a_fixed_list_and_nothing_is_derived_from_data():
    assert reg.RISK_GRID_TICKS == (8, 16, 24, 32)
    assert [int(d.value) for d in reg.predicates_in_family("risk_size")] == [8, 16, 24, 32]
    assert all(d.operator == ">=" and d.feature_id == "risk_ticks" for d in reg.predicates_in_family("risk_size"))
    tree = ast.parse(Path(reg.__file__).read_text(encoding="utf-8"))
    imported = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    imported |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    assert not imported & {"duckdb", "numpy", "pandas"}                       # no data access at all
    called = {node.func.attr for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)}
    assert not called & {"execute", "quantile", "percentile", "unique", "value_counts", "cut", "qcut"}


def test_every_predicate_is_human_readable_with_a_fixed_operator_and_value():
    for definition in reg.predicates():
        assert definition.human_visible is True
        assert len(definition.label.strip()) >= 3 and len(definition.display_text.strip()) >= 5
        assert len(definition.definition.strip()) >= 20 and len(definition.rationale.strip()) >= 10
        assert definition.operator in ("=", ">=") and definition.value is not None
        assert definition.exclusivity_group == definition.family and definition.version == 1
        assert definition.catalog_predicate().feature_id == definition.feature_id        # accepted by the Feature Catalog itself
    for family in reg.FAMILIES:
        assert family.description.strip() and family.rationale.strip()
    reg.validate_registry()


def test_opportunity_sequence_is_the_unfiltered_stream_number():
    family = reg.FAMILY_BY_ID["opportunity_sequence"]
    assert "FULL opportunity stream before any setup filter" in family.description and "never renumbers" in family.description
    assert reg.get_predicate("sequence.third_or_later").operator == ">="


def test_direction_is_a_single_family():
    assert sum(1 for d in reg.predicates() if d.feature_id == "side") == 2


# --- exclusions -------------------------------------------------------------------------------------------------


def test_only_the_closed_predicate_vocabulary_is_searchable():
    summary = reg.registry_summary()
    assert [item["group"] for item in summary["not_searched"]][0] == "Origin conditions"
    forbidden = ("age", "distance", "state", "timeframe", "touch", "reclaim_count", "inside", "aligned")
    for definition in reg.predicates():
        assert not any(word in definition.feature_id for word in forbidden)


def test_origin_conditions_are_required_never_searchable_predicates():
    assert not any(d.feature_id.startswith("origin.") for d in reg.predicates())
    required = {c["feature_id"] for c in reg.required_origin_conditions()}
    assert required == set(ORIGIN_GATE_FEATURE_IDS) == {"origin.signal_event", "origin.positive_structural_risk"}
    assert reg.catalog_coverage()["origin.signal_event"]["status"] == "excluded"
    signal = next(c for c in reg.required_origin_conditions() if c["feature_id"] == "origin.signal_event")
    assert signal["value"] is True and "Signal" in signal["label"]


def test_numeric_and_state_features_are_excluded_and_every_catalog_feature_is_decided():
    coverage = reg.catalog_coverage()
    assert all(entry["status"] in ("searchable", "excluded") for entry in coverage.values()), {
        k: v for k, v in coverage.items() if v["status"] == "undecided"}
    searchable = {k for k, v in coverage.items() if v["status"] == "searchable"}
    assert searchable == {"setup_sequence", "instrument", "side", "session_weekday", "risk_ticks"}
    for feature_id in ("return_30m", "range_60m_ticks", "minutes_since_open", "session_date", "outcome.first_stop_touch_ts_1s"):
        assert coverage[feature_id]["status"] == "excluded" and coverage[feature_id]["reason"]
    state_words = ("balance", "buffer", "prior_trade", "dll", "one_trade", "risk_state", "execution_state", "timestamp")
    assert not any(word in d.feature_id for d in reg.predicates() for word in state_words)


def test_the_search_depth_is_up_to_three_additional_conditions():
    assert reg.MAX_SEARCH_DEPTH == 3
    assert reg.registry_summary()["max_search_depth"] == 3


# --- contradiction / redundancy rules ---------------------------------------------------------------------------


@pytest.mark.parametrize("pair", [
    ("market.es", "market.nq"), ("direction.bullish", "direction.bearish"), ("weekday.mon", "weekday.tue"),
    ("weekday.thu", "weekday.fri"), ("sequence.first", "sequence.second"), ("sequence.second", "sequence.third_or_later"),
])
def test_values_of_one_exclusive_family_never_coexist(pair):
    with pytest.raises(reg.ContradictionError, match="can never both hold"):
        reg.canonicalize(pair)
    assert reg.is_valid_conjunction(pair) is False


def test_exclusive_families_never_coexist_for_every_pair_in_every_family():
    for family in reg.FAMILIES:
        members = [d.id for d in reg.predicates_in_family(family.id)]
        for a, b in itertools.combinations(members, 2):
            if family.kind == reg.KIND_EXCLUSIVE:
                with pytest.raises(reg.ContradictionError):
                    reg.canonicalize([a, b])


def test_risk_ge24_canonicalizes_or_rejects_the_weaker_threshold_in_the_same_rule():
    assert reg.canonicalize(["risk.ge16", "risk.ge24"]) == ("risk.ge24",)
    assert reg.canonicalize(["risk.ge24", "risk.ge8", "risk.ge32", "risk.ge16"]) == ("risk.ge32",)
    assert reg.canonicalize(["market.es", "risk.ge16", "risk.ge24"]) == ("market.es", "risk.ge24")
    with pytest.raises(reg.ResearchPredicateError, match="redundant"):
        reg.canonicalize(["risk.ge16", "risk.ge24"], redundant="reject")
    assert reg.is_valid_conjunction(["risk.ge16", "risk.ge24"]) is False
    assert reg.is_valid_conjunction(["risk.ge24"]) is True


def test_canonical_order_is_stable_across_every_permutation():
    ids = ["risk.ge24", "weekday.tue", "direction.bullish", "market.es"]
    expected = ("market.es", "direction.bullish", "weekday.tue", "risk.ge24")
    for permutation in itertools.permutations(ids):
        assert reg.canonicalize(permutation) == expected
    assert reg.canonicalize(["market.es", "market.es"]) == ("market.es",)


def test_unknown_predicates_are_rejected():
    with pytest.raises(reg.ResearchPredicateError, match="Unknown research predicate"):
        reg.canonicalize(["not_a_predicate"])
    with pytest.raises(reg.ResearchPredicateError):
        reg.canonicalize(["origin.signal_event"])
    with pytest.raises(reg.ResearchPredicateError):
        reg.get_predicate("risk.ge7")                        # no thresholds outside the explicit grid


def test_exact_combination_counts_by_depth():
    rows = {row["depth"]: row for row in reg.combination_counts()}
    assert [rows[k]["raw"] for k in range(4)] == [1, 16, 120, 560]
    assert [rows[k]["valid"] for k in range(4)] == [1, 16, 99, 296]
    assert [rows[k]["removed_by_family_rules"] for k in range(4)] == [0, 0, 21, 264]
    # the valid count equals brute-force enumeration with canonicalisation
    ids = [d.id for d in reg.predicates()]
    for k in (2, 3):
        brute = sum(1 for combo in itertools.combinations(ids, k) if reg.is_valid_conjunction(combo))
        assert brute == rows[k]["valid"]


# --- full setups -----------------------------------------------------------------------------------------------


def test_a_research_candidate_becomes_a_full_setup_that_never_hides_the_origin_conditions():
    conditions = reg.full_setup_conditions(["market.es", "risk.ge16"])
    assert len(conditions["required"]) == 2 and len(conditions["research"]) == 2 and conditions["total"] == 4
    definition = reg.build_setup_definition(["market.es", "risk.ge16"])
    assert len(definition.predicates) == 4
    assert {p.feature_id for p in definition.predicates} >= set(ORIGIN_GATE_FEATURE_IDS) | {"instrument", "risk_ticks"}
    assert definition.opportunity_universe == "canonical_setups_v1"
    assert definition.provenance["kind"] == "research_v2" and definition.provenance["research_predicates"] == ["market.es", "risk.ge16"]


def test_setup_definition_identity_depends_on_the_predicates_never_the_name_or_order():
    a = reg.build_setup_definition(["market.es", "risk.ge16"], name="one")
    b = reg.build_setup_definition(["risk.ge16", "market.es"], name="two")
    c = reg.build_setup_definition(["risk.ge16"], name="one")
    assert a.id == b.id and a.id != c.id
    assert len(reg.build_setup_definition([]).predicates) == 2          # depth 0: the origin conditions alone
    with pytest.raises(reg.ResearchPredicateError):
        reg.build_setup_definition(["risk.ge16", "risk.ge24"])          # a stored definition is never redundant


# --- the predicates mean what the Feature Catalog says (synthetic population) -----------------------------------


@pytest.fixture
def db(combination_rows, combination_db):
    con = combination_db(combination_rows)
    con.execute("ALTER TABLE setups ADD COLUMN structural_stop_ticks INTEGER")
    con.execute("UPDATE setups SET structural_stop_ticks = risk_ticks")
    return con


def _expected_mask(frame: pd.DataFrame, predicate_id: str) -> pd.Series:
    d = reg.get_predicate(predicate_id)
    column = {"setup_sequence": "setup_sequence", "instrument": "instrument", "side": "side",
              "session_weekday": "weekday", "risk_ticks": "risk_ticks"}[d.feature_id]
    if d.operator == "=":
        return frame[column] == d.value
    return frame[column] >= d.value


def test_each_predicate_selects_exactly_what_an_independent_computation_selects(db):
    frame = db.execute("""
        SELECT s.setup_id, s.setup_sequence, s.instrument, s.side, s.risk_ticks, isodow(s.session_date) AS weekday
        FROM setups_sequenced s""").df()
    for definition in reg.predicates():
        setup = reg.build_setup_definition([definition.id])
        matched = set(resolve_setup_matches(db, setup).opportunity_ids)
        expected = set(frame.loc[_expected_mask(frame, definition.id).fillna(False), "setup_id"])
        assert matched == expected, definition.id
        assert matched, f"the synthetic population should exercise {definition.id}"


def test_opportunity_sequence_filtering_never_renumbers(db):
    first = set(resolve_setup_matches(db, reg.build_setup_definition(["sequence.first"])).opportunity_ids)
    second = resolve_setup_matches(db, reg.build_setup_definition(["sequence.second"]))
    later = resolve_setup_matches(db, reg.build_setup_definition(["sequence.third_or_later"]))
    master = dict(db.execute("SELECT setup_id, setup_sequence FROM setups_sequenced").fetchall())
    assert all(master[s] == 1 for s in first)
    assert all(item.legacy_setup_sequence == 2 for item in second.opportunities)
    assert later.opportunities and all(item.legacy_setup_sequence >= 3 for item in later.opportunities)
    filtered = resolve_setup_matches(db, reg.build_setup_definition(["sequence.second", "market.es"]))
    assert all(item.legacy_setup_sequence == master[item.opportunity_id] == 2 for item in filtered.opportunities)


def test_the_three_sequence_values_partition_every_opportunity(db):
    total = db.execute("SELECT count(*) FROM setups_sequenced").fetchone()[0]
    counts = [len(resolve_setup_matches(db, reg.build_setup_definition([pid]))) for pid in
              ("sequence.first", "sequence.second", "sequence.third_or_later")]
    assert sum(counts) == total and all(counts)


def test_the_five_weekdays_partition_every_opportunity(db):
    total = db.execute("SELECT count(*) FROM setups_sequenced").fetchone()[0]
    counts = [len(resolve_setup_matches(db, reg.build_setup_definition([pid]))) for pid in
              ("weekday.mon", "weekday.tue", "weekday.wed", "weekday.thu", "weekday.fri")]
    assert sum(counts) == total and all(counts)


def test_risk_thresholds_are_nested_populations(db):
    sizes = [len(resolve_setup_matches(db, reg.build_setup_definition([pid]))) for pid in ("risk.ge8", "risk.ge16", "risk.ge24", "risk.ge32")]
    assert sizes == sorted(sizes, reverse=True) and sizes[0] > sizes[-1] > 0


def test_ticks_are_ticks_not_dollars():
    assert all("ticks" in d.display_text for d in reg.predicates_in_family("risk_size"))
    assert "not dollars" in reg.FAMILY_BY_ID["risk_size"].description


def test_build_match_query_accepts_every_predicate(db):
    for definition in reg.predicates():
        setup = reg.build_setup_definition([definition.id])
        sql, params = build_match_query(db, setup)
        assert "setups_sequenced" in sql and isinstance(params, list)
