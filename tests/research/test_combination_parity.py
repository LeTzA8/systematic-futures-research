"""Parity with the Results Explorer, no-replay guarantees, storage and the CLI."""

from __future__ import annotations

import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.research import combination_store as store
from src.research.combination_matrix import ROW_ORDER, ResultsNotAvailableError
from src.research.combination_search import SearchConfig, period_filters, plan_search, run_search
from src.replay.slicing import population_query, slice_population

DISCOVERY_END = "2018-12-31"
CONFIG = SearchConfig(discovery_end=DISCOVERY_END, min_total=30, min_decided=30, min_retained_pct=1.0, top_k=10)
COUNTS = ("total", "wins", "losses", "ambiguous", "no_exit", "invalid_at_entry", "no_data", "decided")


def period_filter(plan, period: str) -> list[dict]:
    return period_filters(plan.split.discovery_end, plan.split.confirmation_start)[period]


def _find(plan, field, operator=None, value=None) -> int:
    for p in plan.predicates:
        if p.field == field and (operator is None or p.operator == operator) and (value is None or p.value == value):
            return p.index
    raise LookupError(field)


# ---------------------------------------------------------------------------
# Matrix columns vs the slicer's own SQL
# ---------------------------------------------------------------------------


def test_every_matrix_column_equals_the_slicer_population(combination_rows, combination_db):
    con = combination_db(combination_rows)
    plan = plan_search(con, CONFIG)
    for p in plan.predicates:
        sql, params = population_query("s.setup_id", 2.0, [p.spec()], order_by=ROW_ORDER)
        expected = {row[0] for row in con.execute(sql, params).fetchall()}
        assert set(plan.population.setup_ids[plan.matrix[:, p.index]]) == expected, p.label


def test_row_order_matches_between_population_and_matrix(combination_rows, combination_db):
    con = combination_db(combination_rows)
    plan = plan_search(con, CONFIG)
    sql, params = population_query("s.setup_id", 2.0, None, order_by=ROW_ORDER)
    ordered = [row[0] for row in con.execute(sql, params).fetchall()]
    assert list(plan.population.setup_ids) == ordered
    assert list(plan.discovery_set().setup_ids) + list(plan.confirmation_set().setup_ids) == ordered


# ---------------------------------------------------------------------------
# Statistics vs slice_population
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("period", ["discovery", "confirmation", "all"])
def test_representative_rules_match_results_explorer(combination_rows, combination_db, explorer_parity, period):
    con = combination_db(combination_rows)
    plan = plan_search(con, CONFIG)
    first = _find(plan, "setup_sequence", "=", 1)
    depth_hi = _find(plan, "minutes_since_open", ">=")
    body_hi = _find(plan, "range_60m_ticks", ">=")
    range_lo = _find(plan, "range_60m_ticks", "<=")
    ret_lo = _find(plan, "return_30m", "<=")
    rules = [
        (first,),
        (depth_hi,),
        tuple(sorted((first, body_hi))),
        tuple(sorted((first, depth_hi, range_lo))),
        tuple(sorted((_find(plan, "instrument", "=", "NQ"), _find(plan, "side", "=", "sell"), ret_lo))),
        tuple(sorted((_find(plan, "risk_ticks", ">="), _find(plan, "instrument", "=", "ES")))),
    ]
    for rule in rules:
        explorer_parity(con, plan, rule, period)


def test_stored_candidates_match_results_explorer(combination_rows, combination_db, explorer_parity):
    con = combination_db(combination_rows)
    result = run_search(con, CONFIG)
    df = result["results"]
    plan = plan_search(con, CONFIG)
    index_of = {p.predicate_id: p.index for p in plan.predicates}
    sample = pd.concat([df[df.confirmation_evaluated].head(15), df.sample(15, random_state=3)])
    for row in sample.itertuples():
        specs = json.loads(row.predicate_spec_json)
        disc = slice_population(con, 2.0, specs + period_filter(plan, "discovery"))["filtered"]
        assert (row.discovery_total, row.discovery_wins, row.discovery_losses) == \
            (disc["total"], disc["wins"], disc["losses"])
        conjunction = tuple(index_of[p] for p in row.predicate_ids.split(","))
        explorer_parity(con, plan, conjunction, "discovery")
        if row.confirmation_evaluated:
            conf = slice_population(con, 2.0, specs + period_filter(plan, "confirmation"))["filtered"]
            assert (row.confirmation_total, row.confirmation_wins, row.confirmation_losses) == \
                (conf["total"], conf["wins"], conf["losses"])


def test_baselines_match_results_explorer(combination_rows, combination_db):
    con = combination_db(combination_rows)
    result = run_search(con, CONFIG, persist=False)
    plan = plan_search(con, CONFIG)
    for period, baseline in (("discovery", result["discovery_baseline"]),
                             ("confirmation", result["confirmation_baseline"])):
        explorer = slice_population(con, 2.0, period_filter(plan, period))["filtered"]
        assert {k: baseline[k] for k in COUNTS} == {k: explorer[k] for k in COUNTS}
        assert baseline["expectancy_r"] == pytest.approx(explorer["expectancy_r"], rel=1e-12)


# ---------------------------------------------------------------------------
# Never replay, never bars, never write inputs
# ---------------------------------------------------------------------------


def _input_fingerprint(con) -> tuple:
    return (
        con.execute("SELECT count(*), max(evaluated_at), sum(hash(setup_id || outcome)) FROM fixed_r_results").fetchone(),
        con.execute("SELECT count(*), sum(hash(setup_id || coalesce(CAST(minutes_since_open AS VARCHAR), '')))"
                    " FROM setup_features").fetchone(),
        con.execute("SELECT count(*), sum(hash(setup_id)) FROM setups").fetchone(),
    )


def test_search_never_replays_reads_bars_or_writes_inputs(combination_rows, combination_db, no_replay):
    con = combination_db(combination_rows)  # bars_1m / bars_1s views raise when read
    before = _input_fingerprint(con)
    result = run_search(con, CONFIG)
    assert result["candidates_evaluated"] > 0 and store.run_exists(con, result["run_id"])
    assert _input_fingerprint(con) == before


def test_missing_target_asks_for_evaluation_instead_of_replaying(combination_rows, combination_db, no_replay):
    con = combination_db(combination_rows)
    with pytest.raises(ResultsNotAvailableError, match="Evaluate all setups for this target first"):
        run_search(con, SearchConfig(target_r=3.0, discovery_end=DISCOVERY_END))


def test_separate_targets_are_never_mixed(combination_rows, combination_db):
    rows = combination_rows
    con = combination_db(rows, target_rs=(2.0, 1.0))
    # Make +1R outcomes different from +2R ones.
    con.execute("UPDATE fixed_r_results SET outcome = 'WIN', effective_target_r = 1.0 "
                "WHERE abs(target_r - 1.0) < 1e-9 AND outcome = 'LOSS' AND hash(setup_id) % 2 = 0")
    two = run_search(con, CONFIG, persist=False)
    one = run_search(con, SearchConfig(**{**CONFIG.__dict__, "target_r": 1.0}), persist=False)
    assert two["discovery_baseline"]["total"] == one["discovery_baseline"]["total"] == int((
        pd.to_datetime(rows.session_date) <= pd.Timestamp(DISCOVERY_END)).sum())
    assert two["discovery_baseline"]["wins"] != one["discovery_baseline"]["wins"]
    assert two["run_id"] != one["run_id"]


def test_features_must_be_built(combination_rows, combination_db):
    from src.research.combination_matrix import CombinationSearchError

    con = combination_db(combination_rows)
    con.execute("DELETE FROM setup_features")
    with pytest.raises(CombinationSearchError, match="not been built"):
        plan_search(con, CONFIG)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


def test_run_is_stored_reproducibly(combination_rows, combination_db):
    con = combination_db(combination_rows)
    first = run_search(con, CONFIG)
    run = store.get_run(con, first["run_id"])
    assert run["candidates_evaluated"] == len(first["results"])
    assert run["discovery_end"] == DISCOVERY_END and run["confirmation_start"] == "2019-01-01"
    assert run["config"]["min_decided"] == 30 and run["config"]["thresholds"]["quantile_grid"][0] == [0.2, "<="]
    assert run["config"]["engine_version"] == run["engine_version"]
    assert run["discovery_baseline"]["total"] == run["discovery_setups"]
    assert run["search_space"]["exclusions"] == first["exclusions"]

    predicates = store.get_predicates(con, first["run_id"])
    assert [p["predicate_id"] for p in predicates] == [f"P{i + 1:04d}" for i in range(run["predicate_count"])]
    assert all(p["quantile_levels"] for p in predicates if p["source"] == "quantile")

    views = {v: store.get_candidates(con, first["run_id"], v, limit=5000)["matching"] for v in store.CANDIDATE_VIEWS}
    assert views == {"confirmation": run["confirmation_candidates"], "pareto": run["pareto_candidates"],
                     "eligible": run["eligible_candidates"], "all": run["candidates_evaluated"]}
    nan_count = con.execute("SELECT count(*) FROM combination_results WHERE isnan(discovery_expectancy_r) "
                            "OR isnan(confirmation_win_rate) OR isnan(discovery_decided_pct)").fetchone()[0]
    assert nan_count == 0  # undefined values are NULL, never NaN

    again = run_search(con, CONFIG)
    assert again["already_existed"] and again["run_id"] == first["run_id"]
    assert con.execute("SELECT count(*) FROM combination_runs").fetchone()[0] == 1

    replaced = run_search(con, CONFIG, force=True)
    assert not replaced["already_existed"] and replaced["run_id"] == first["run_id"]
    assert con.execute("SELECT count(*) FROM combination_results").fetchone()[0] == run["candidates_evaluated"]

    other = run_search(con, SearchConfig(**{**CONFIG.__dict__, "max_depth": 2}))
    assert other["run_id"] != first["run_id"]
    assert [r["run_id"] for r in store.list_runs(con)] == [other["run_id"], first["run_id"]]


def test_candidate_reader_is_sorted_and_allowlisted(combination_rows, combination_db):
    con = combination_db(combination_rows)
    run_id = run_search(con, CONFIG)["run_id"]
    rows = store.get_candidates(con, run_id, "eligible", sort="discovery_wilson_low", limit=50)["rows"]
    values = [r["discovery_wilson_low"] for r in rows]
    assert values == sorted(values, reverse=True) and len(rows) == 50
    assert isinstance(rows[0]["filters"], list) and rows[0]["filters"][0]["field"]
    with pytest.raises(ValueError):
        store.get_candidates(con, run_id, "eligible", sort="discovery_wilson_low; DROP TABLE setups")
    with pytest.raises(ValueError):
        store.get_candidates(con, run_id, "everything")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.fixture
def cli_db_path(tmp_path, combination_rows, combination_db_builder, monkeypatch):
    """A file database holding the synthetic population; init_research_db opens it."""
    import src.research_db as research_db

    path = tmp_path / "research.duckdb"
    combination_db_builder(combination_rows, con=duckdb.connect(str(path))).close()
    monkeypatch.setattr(research_db, "init_research_db", lambda db_path=None, **_: duckdb.connect(str(path)))
    return path


def _cli(argv):
    from src.cli import main

    return main(["search-combinations", *argv])


def test_cli_check_reports_plan_and_writes_nothing(cli_db_path, capsys):
    assert _cli(["--check", "--discovery-end", DISCOVERY_END]) == 0
    out = capsys.readouterr().out
    from tests.combination_fixtures import synthetic_combination_rows

    for text in (f"Loaded setups: {len(synthetic_combination_rows()):,}", "Discovery:", "Confirmation:", "Candidate predicates:",
                 "depth 3: theoretical", "total candidates:", "decided >= 250", "nothing was evaluated"):
        assert text in out, text
    con = duckdb.connect(str(cli_db_path))
    assert "combination_runs" not in {t[0] for t in con.execute("SHOW TABLES").fetchall()}
    con.close()


def test_cli_run_stores_and_reports(cli_db_path, capsys):
    argv = ["--discovery-end", DISCOVERY_END, "--min-decided", "30", "--min-total", "30",
            "--min-retained-pct", "1", "--max-depth", "2", "--top-k-confirmation", "5"]
    assert _cli(argv) == 0
    out = capsys.readouterr().out
    assert "Eligible candidates:" in out and "Pareto candidates:" in out and "Stored run CR-" in out
    assert _cli(argv) == 0
    assert "already stored" in capsys.readouterr().out
    con = duckdb.connect(str(cli_db_path))
    run = con.execute("SELECT max_depth, min_decided, top_k FROM combination_runs").fetchall()
    con.close()
    assert run == [(2, 30, 5)]


def test_cli_missing_target_exits_with_clear_message(cli_db_path, capsys):
    assert _cli(["--target-r", "7", "--check"]) == 2
    assert "Evaluate all setups for this target first." in capsys.readouterr().err


def test_cli_rejects_depth_four(cli_db_path, capsys):
    assert _cli(["--max-depth", "4", "--check"]) == 2
    assert "max_depth" in capsys.readouterr().err
