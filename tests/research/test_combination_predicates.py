"""Candidate predicate generation and the boolean predicate matrix.

Predicates come from the Results Explorer registry; numeric thresholds come
from DISCOVERY quantiles only; each matrix column is the registry's own SQL.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.research import combination_config as cfg
from src.research import combination_matrix as matrix_module
from src.research.combination_matrix import (
    PredicateDraft,
    evaluate_predicate_matrix,
    finalize_predicates,
    generate_predicate_drafts,
    load_population,
    split_population,
)
from src.research.combination_search import SearchConfig, plan_search
from src.replay.slicing import FILTER_DEFINITIONS, validate_filters

DISCOVERY_END = "2018-12-31"


def _numeric(values: dict[str, list[float]]) -> dict[str, np.ndarray]:
    """Discovery arrays for every numeric field (unlisted fields: a harmless constant)."""
    out = {name: np.array([1.0, 2.0, 3.0, 4.0, 5.0]) for name in cfg.NUMERIC_FIELDS}
    out.update({name: np.asarray(v, dtype=np.float64) for name, v in values.items()})
    return out


def _by_field(drafts: list[PredicateDraft], field: str) -> list[tuple[str, object]]:
    return [(d.operator, d.value) for d in drafts if d.field == field]


# ---------------------------------------------------------------------------
# Categorical predicates
# ---------------------------------------------------------------------------


def test_categorical_predicates_come_from_the_registry():
    drafts = generate_predicate_drafts(_numeric({}))
    assert _by_field(drafts, "setup_sequence") == [("=", 1), ("<=", 2), ("<=", 3)]  # registry presets
    assert _by_field(drafts, "instrument") == [("=", "NQ"), ("=", "ES")]
    assert _by_field(drafts, "side") == [("=", "buy"), ("=", "sell")]
    sources = {d.source for d in drafts if d.field in cfg.CATEGORICAL_FIELDS}
    assert sources == {"preset", "category"}


def test_session_date_is_never_a_search_predicate():
    drafts = generate_predicate_drafts(_numeric({}))
    assert "session_date" not in {d.field for d in drafts}


def test_every_generated_predicate_is_accepted_by_the_results_explorer():
    drafts = generate_predicate_drafts(_numeric({"return_30m": [-0.00123456, 0.0, 0.0004, 0.002, 0.01]}))
    for d in drafts:
        (validated,) = validate_filters([{"field": d.field, "operator": d.operator, "value": d.value}])
        assert (validated.operator, validated.value) == (d.operator, d.value)
        assert d.label == FILTER_DEFINITIONS[d.field].display(d.operator, d.value)


def test_canonical_order_follows_registry_then_operator_then_value():
    drafts = generate_predicate_drafts(_numeric({}))
    fields = [d.field for d in drafts]
    registry_order = [f for f in FILTER_DEFINITIONS if f in fields]
    assert list(dict.fromkeys(fields)) == registry_order
    for field in cfg.NUMERIC_FIELDS:
        keys = [({"<=": 1, ">=": 2}[op], v) for op, v in _by_field(drafts, field)]
        assert keys == sorted(keys)


# ---------------------------------------------------------------------------
# Numeric thresholds: discovery quantiles
# ---------------------------------------------------------------------------


def test_integer_thresholds_are_snapped_discovery_quantiles():
    depth = np.array([1, 1, 2, 3, 3, 4, 5, 8, 13, 40], dtype=float)
    drafts = generate_predicate_drafts(_numeric({"risk_ticks": depth}))
    expected = []
    for level, op in cfg.QUANTILE_GRID:
        q = np.quantile(depth, level)
        expected.append((op, math.floor(q) if op == "<=" else math.ceil(q)))
    assert _by_field(drafts, "risk_ticks") == sorted(set(expected), key=lambda t: ({"<=": 1, ">=": 2}[t[0]], t[1]))
    for d in drafts:
        if d.field == "risk_ticks":
            assert d.source == "quantile" and isinstance(d.value, int)
            assert all(abs(raw - np.quantile(depth, lvl)) < 1e-12 for lvl, raw in zip(d.quantile_levels, d.raw_quantiles))


@pytest.mark.parametrize("seed", range(5))
def test_integer_snapping_selects_exactly_the_raw_quantile_population(seed):
    rng = np.random.default_rng(seed)
    values = rng.geometric(0.15, 500).astype(float)
    drafts = generate_predicate_drafts(_numeric({"range_60m_ticks": values}))
    for d in (d for d in drafts if d.field == "range_60m_ticks"):
        for raw in d.raw_quantiles:
            if d.operator == "<=":
                assert np.array_equal(values <= d.value, values <= raw)
            else:
                assert np.array_equal(values >= d.value, values >= raw)


def test_continuous_thresholds_rounded_to_display_precision():
    ret = np.linspace(-0.004, 0.004, 101) ** 3 * 1e5
    drafts = generate_predicate_drafts(_numeric({"return_30m": ret}))
    for d in drafts:
        if d.field == "return_30m":
            assert d.value == round(d.raw_quantiles[0], 6)
    labels = [d.label for d in drafts if d.field == "return_30m"]
    assert labels and all(label.endswith("%") for label in labels)


def test_duplicate_thresholds_are_merged():
    # Q20 and Q40 are both 0 -> one "<= 0" predicate carrying both quantile levels.
    values = np.array([0, 0, 0, 0, 0, 0, 1, 2, 3, 9], dtype=float)
    drafts = generate_predicate_drafts(_numeric({"risk_ticks": values}))
    le_zero = [d for d in drafts if d.field == "risk_ticks" and d.operator == "<=" and d.value == 0]
    assert len(le_zero) == 1 and le_zero[0].quantile_levels == (0.2, 0.4)
    keys = [(d.field, d.operator, d.value) for d in drafts]
    assert len(keys) == len(set(keys))


def test_exact_thresholds_for_small_support_integer_counts(monkeypatch):
    # No exact thresholds are configured by default; the mechanism adds them where the quantile cut points collapse.
    assert cfg.EXACT_THRESHOLDS == {}
    monkeypatch.setattr(matrix_module, "EXACT_THRESHOLDS", {"minutes_since_open": (("<=", 1), (">=", 2))})
    counts = np.array([0] * 60 + [1] * 25 + [2] * 10 + [5] * 5, dtype=float)  # Q20=Q40=0, Q60=0.4, Q80=1
    drafts = generate_predicate_drafts(_numeric({"minutes_since_open": counts}))
    found = {(d.operator, d.value): d.source for d in drafts if d.field == "minutes_since_open"}
    assert found == {("<=", 0): "quantile", ("<=", 1): "exact", (">=", 1): "quantile", (">=", 2): "exact"}


def test_nulls_are_excluded_from_quantiles_not_imputed():
    values = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=float)
    with_nulls = np.concatenate([values, np.full(40, np.nan)])
    a = generate_predicate_drafts(_numeric({"range_60m_ticks": values}))
    b = generate_predicate_drafts(_numeric({"range_60m_ticks": with_nulls}))
    assert _by_field(a, "range_60m_ticks") == _by_field(b, "range_60m_ticks")
    # Replacing NULL with 0 would move the lower quantiles; the generator must not do that.
    c = generate_predicate_drafts(_numeric({"range_60m_ticks": np.nan_to_num(with_nulls)}))
    assert _by_field(c, "range_60m_ticks") != _by_field(a, "range_60m_ticks")


def test_all_null_feature_yields_no_quantile_predicates():
    drafts = generate_predicate_drafts(_numeric({"return_30m": [np.nan, np.nan]}))
    assert _by_field(drafts, "return_30m") == []


# ---------------------------------------------------------------------------
# Dimension groups
# ---------------------------------------------------------------------------


def test_each_field_is_its_own_dimension_group_unless_configured(monkeypatch):
    group = cfg.dimension_group
    fields = (*cfg.CATEGORICAL_FIELDS, *cfg.NUMERIC_FIELDS)
    assert cfg.DIMENSION_GROUPS == {}
    assert len({group(f) for f in fields}) == len(fields) == 7
    monkeypatch.setitem(cfg.DIMENSION_GROUPS, "return_30m", "context")
    monkeypatch.setitem(cfg.DIMENSION_GROUPS, "range_60m_ticks", "context")
    assert group("return_30m") == group("range_60m_ticks") == "context"
    assert group("instrument") == "instrument" and group("side") == "side"


# ---------------------------------------------------------------------------
# Matrix + pruning
# ---------------------------------------------------------------------------


def test_finalize_drops_unsupported_constant_and_duplicate_columns():
    drafts = [
        PredicateDraft("instrument", "=", "NQ", "category"),
        PredicateDraft("instrument", "=", "ES", "category"),
        PredicateDraft("side", "=", "buy", "category"),
        PredicateDraft("setup_sequence", "=", 1, "category"),
        PredicateDraft("risk_ticks", ">=", 30, "quantile"),
    ]
    #          NQ     ES     buy    seq1   risk>=30
    matrix = np.array([
        [True, False, True, True, False],
        [True, False, True, True, False],
        [False, True, True, False, False],
        [True, False, True, True, True],   # confirmation row: risk>=30 true only here
    ])
    discovery = np.array([True, True, True, False])
    predicates, kept, dropped = finalize_predicates(drafts, matrix, discovery)
    assert [p.label for p in predicates] == ["Instrument = NQ", "Instrument = ES"]
    assert [p.predicate_id for p in predicates] == ["P0001", "P0002"]
    assert kept.shape == (4, 2) and kept.flags.f_contiguous
    reasons = {d["label"]: d["reason"] for d in dropped}
    assert reasons["Side = buy"] == "every discovery setup satisfies it"
    assert reasons["Setup sequence = 1"] == "same discovery population as 'Instrument = NQ'"
    # Support is judged on discovery rows only: risk >= 30 is TRUE only in confirmation.
    assert reasons["Risk ≥ 30 ticks"] == "no discovery setup satisfies it"
    assert [p.discovery_support for p in predicates] == [2, 1]


def test_matrix_shape_alignment_and_null_semantics(combination_rows, combination_db):
    con = combination_db(combination_rows)
    population = load_population(con, 2.0)
    split = split_population(population, DISCOVERY_END)
    drafts = generate_predicate_drafts({k: v[split.discovery] for k, v in population.numeric.items()})
    matrix = evaluate_predicate_matrix(con, population, drafts)
    assert matrix.shape == (len(population), len(drafts))
    assert matrix.dtype == np.bool_ and matrix.flags.f_contiguous
    assert len(set(population.setup_ids)) == len(population) == len(combination_rows)

    by_id = combination_rows.set_index("setup_id").loc[population.setup_ids]
    for j, d in enumerate(drafts):
        if d.field not in cfg.NUMERIC_FIELDS:
            continue
        raw = population.numeric[d.field]
        expected = (raw <= d.value) if d.operator == "<=" else (raw >= d.value)
        expected &= ~np.isnan(raw)  # NULL never satisfies a comparison
        assert np.array_equal(matrix[:, j], expected), d.label
        if d.field != "risk_ticks":  # canonical, never NULL
            assert not matrix[~by_id["has_features"].to_numpy(), j].any(), "missing feature rows must be FALSE"


def test_plan_reports_counts_and_frozen_predicates(combination_rows, combination_db):
    con = combination_db(combination_rows)
    plan = plan_search(con, SearchConfig(discovery_end=DISCOVERY_END))
    report = plan.report()
    assert report["loaded_setups"] == len(combination_rows)
    assert report["split"]["discovery_setups"] + report["split"]["confirmation_setups"] == len(combination_rows)
    assert report["predicate_count"] == len(plan.predicates) == plan.matrix.shape[1]
    assert report["generated_predicates"] == len(plan.predicates) + len(plan.dropped_predicates)
    assert report["constraints"] == {"min_total": 250, "min_decided": 250, "min_retained_pct": 2.0}
