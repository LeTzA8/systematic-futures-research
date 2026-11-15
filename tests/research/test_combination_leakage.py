"""Discovery / confirmation separation.

Thresholds, pruning, metrics, eligibility, ranks, the Pareto frontier and the
confirmation selection must be functions of DISCOVERY data only. Each test
builds two databases that differ in exactly one period and compares.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research.combination_search import SearchConfig, plan_search, run_search

DISCOVERY_END = "2018-12-31"
CONFIG = SearchConfig(discovery_end=DISCOVERY_END, min_total=30, min_decided=30, min_retained_pct=1.0, top_k=10)


def _in_confirmation(rows: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(rows["session_date"]) > pd.Timestamp(DISCOVERY_END)


def _predicates(plan) -> list[tuple]:
    return [(p.predicate_id, p.field, p.operator, p.value, p.raw_quantiles) for p in plan.predicates]


def _discovery_view(results: pd.DataFrame) -> pd.DataFrame:
    """Every stored column that search_discovery produces (all but confirmation metrics and run_id)."""
    keep = [c for c in results.columns if not c.startswith("confirmation_") and c != "run_id"]
    return results[keep + ["confirmation_evaluated"]].reset_index(drop=True)


def _search(con):
    return run_search(con, CONFIG, persist=False)


def test_changing_confirmation_features_changes_no_discovery_output(combination_rows, combination_db):
    base = combination_db(combination_rows)
    shifted_rows = combination_rows.copy()
    conf = _in_confirmation(shifted_rows)
    shifted_rows.loc[conf, "minutes_since_open"] *= 10
    shifted_rows.loc[conf, "range_60m_ticks"] = shifted_rows.loc[conf, "range_60m_ticks"] + 500
    shifted_rows.loc[conf & (shifted_rows.index % 2 == 0), "return_30m"] = None
    shifted = combination_db(shifted_rows)

    plan_a, plan_b = plan_search(base, CONFIG), plan_search(shifted, CONFIG)
    assert _predicates(plan_a) == _predicates(plan_b)  # thresholds frozen from discovery
    assert plan_a.dropped_predicates == plan_b.dropped_predicates
    assert np.array_equal(plan_a.matrix[plan_a.split.discovery], plan_b.matrix[plan_b.split.discovery])

    a, b = _search(base), _search(shifted)
    pd.testing.assert_frame_equal(_discovery_view(a["results"]), _discovery_view(b["results"]))
    assert a["discovery_baseline"] == b["discovery_baseline"]
    # The confirmation side did change, so the comparison above is not vacuous.
    conf_cols = ["confirmation_total", "confirmation_win_rate"]
    assert not a["results"][conf_cols].equals(b["results"][conf_cols])


def test_changing_confirmation_outcomes_changes_no_discovery_ranking(combination_rows, combination_db):
    base = combination_db(combination_rows)
    flipped_rows = combination_rows.copy()
    conf = _in_confirmation(flipped_rows)
    flipped_rows.loc[conf, "outcome"] = flipped_rows.loc[conf, "outcome"].map(
        {"WIN": "LOSS", "LOSS": "WIN"}).fillna(flipped_rows.loc[conf, "outcome"])
    flipped = combination_db(flipped_rows)

    a, b = _search(base), _search(flipped)
    pd.testing.assert_frame_equal(_discovery_view(a["results"]), _discovery_view(b["results"]))
    for column in ("rank_expectancy", "rank_wilson_low", "rank_win_rate", "rank_decided", "is_pareto",
                   "selection_reasons"):
        assert a["results"][column].equals(b["results"][column]), column
    assert a["confirmation_baseline"]["wins"] == b["confirmation_baseline"]["losses"]
    evaluated = a["results"].confirmation_evaluated
    assert not np.allclose(a["results"].loc[evaluated, "confirmation_win_rate"],
                           b["results"].loc[evaluated, "confirmation_win_rate"])


def test_changing_discovery_data_changes_thresholds_and_ranking(combination_rows, combination_db):
    base = combination_db(combination_rows)
    changed_rows = combination_rows.copy()
    disc = ~_in_confirmation(changed_rows)
    changed_rows.loc[disc, "minutes_since_open"] *= 3
    changed_rows.loc[disc & (changed_rows.index % 3 == 0), "outcome"] = "WIN"
    changed = combination_db(changed_rows)

    plan_a, plan_b = plan_search(base, CONFIG), plan_search(changed, CONFIG)
    depth_a = [(p.operator, p.value) for p in plan_a.predicates if p.field == "minutes_since_open"]
    depth_b = [(p.operator, p.value) for p in plan_b.predicates if p.field == "minutes_since_open"]
    assert depth_a != depth_b

    a, b = _search(base), _search(changed)
    assert a["discovery_baseline"] != b["discovery_baseline"]
    top_a = a["results"].sort_values("rank_expectancy").query("rank_expectancy > 0").candidate_id.head(10).tolist()
    top_b = b["results"].sort_values("rank_expectancy").query("rank_expectancy > 0").candidate_id.head(10).tolist()
    assert top_a != top_b


def test_confirmation_uses_the_frozen_discovery_thresholds(combination_rows, combination_db):
    rows = combination_rows.copy()
    conf = _in_confirmation(rows)
    rows.loc[conf, "minutes_since_open"] *= 10  # confirmation distribution far to the right
    con = combination_db(rows)
    plan = plan_search(con, CONFIG)

    depth = plan.population.numeric["minutes_since_open"]
    upper = [p for p in plan.predicates if p.field == "minutes_since_open" and p.operator == ">="]
    assert upper
    confirmation = plan.confirmation_set()
    conf_depth = depth[plan.split.confirmation]
    disc_depth = depth[plan.split.discovery]
    for p in upper:
        level = p.quantile_levels[0]
        # Threshold is the snapped DISCOVERY quantile...
        assert p.value == int(np.ceil(np.quantile(disc_depth[~np.isnan(disc_depth)], level)))
        # ...never a confirmation quantile...
        assert p.value != int(np.ceil(np.nanquantile(conf_depth, level)))
        # ...and the confirmation column applies exactly that frozen value.
        expected = np.nan_to_num(conf_depth, nan=-np.inf) >= p.value
        assert np.array_equal(confirmation.X[:, p.index], expected)


def test_confirmation_period_is_untouched_by_candidate_generation(combination_rows, combination_db):
    """Deleting every confirmation row leaves predicates and discovery output unchanged."""
    full = combination_db(combination_rows)
    discovery_only_rows = combination_rows[~_in_confirmation(combination_rows)]
    # Keep one late setup so a confirmation period still exists.
    last = combination_rows[_in_confirmation(combination_rows)].tail(1)
    trimmed = combination_db(pd.concat([discovery_only_rows, last]))
    assert _predicates(plan_search(full, CONFIG)) == _predicates(plan_search(trimmed, CONFIG))
    a, b = _search(full), _search(trimmed)
    view_a, view_b = _discovery_view(a["results"]), _discovery_view(b["results"])
    pd.testing.assert_frame_equal(view_a.drop(columns=["confirmation_evaluated"]),
                                  view_b.drop(columns=["confirmation_evaluated"]))


@pytest.mark.parametrize("field", ["risk_ticks", "minutes_since_open", "return_30m"])
def test_quantiles_come_from_discovery_rows_only(combination_rows, combination_db, field):
    con = combination_db(combination_rows)
    plan = plan_search(con, CONFIG)
    values = plan.population.numeric[field][plan.split.discovery]
    values = values[~np.isnan(values)]
    for p in (p for p in plan.predicates if p.field == field and p.source == "quantile"):
        for level, raw in zip(p.quantile_levels, p.raw_quantiles):
            assert raw == float(np.quantile(values, level))
