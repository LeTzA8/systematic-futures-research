"""GET endpoints are reads: they never create a table or view and never insert a row.

Run against a synthetic database that has never saved a setup, a risk policy, a rulebook or a Research run, so any hidden
initialisation (the historical pattern: ``CREATE TABLE IF NOT EXISTS`` / "ensure the default row" on a read) would show up as
a new catalog entry or row.  Writes stay explicit: only a POST creates its store.
"""

from __future__ import annotations

import pytest

import src.dashboard.app as dashboard_app
from src.research.setup_definitions import current_setup_definition
from tests.combination_fixtures import prepare_simulation_db

STORES = ("setup_definitions_v2", "setup_definition_predicates_v2", "risk_policy_definitions_v1", "prop_rulebook_definitions_v1",
          "research_v2_runs", "research_v2_results", "automation_runs", "automation_results", "research_automation_pipelines")


@pytest.fixture
def api(combination_rows, combination_db, no_replay, monkeypatch):
    con = combination_db(combination_rows)
    prepare_simulation_db(con)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        yield client, con


def catalog(con) -> set[tuple[str, str]]:
    return {(row[0], row[1]) for row in con.execute("SELECT table_name, table_type FROM information_schema.tables").fetchall()}


def row_counts(con) -> dict[str, int]:
    return {name: con.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0] for name, kind in sorted(catalog(con)) if kind == "BASE TABLE"}


READS = (
    "/api/strategies/setups",
    "/api/strategies/setups?include_match_counts=1",
    "/api/strategies/setups/{current}",
    "/api/strategies/setups/{current}/matches",
    "/api/strategies/setups/{current}/simulation-handoff",
    "/api/strategies/setups/SD-0000000000000000",
    "/api/risk-policies",
    "/api/risk-policies/RP-0000000000000000",
    "/api/prop-rulebooks",
    "/api/prop-rulebooks/PR-0000000000000000",
    "/api/simulations/options",
    "/api/research/v2",
    "/api/research/v2/runs/RV2-none",
    "/api/research/v2/runs/RV2-none/results",
    "/api/research/v2/status",
    "/api/automation/options",
    "/api/automation/status",
    "/api/automation/coverage/build/status",
    "/api/automation/runs",
    "/api/automation/runs/AUT-none",
    "/api/automation/runs/AUT-none?view=groups&facets=1&page=2&page_size=25&exit_strategy=r_trail",
    "/api/automation/research-runs",
    "/api/automation/research-runs/RV2-none/candidates",
    "/api/automation/runs/AUT-none/results/AR-none",
    "/api/automation/runs/AUT-none/results/AR-none/detail",
    "/api/automation/runs/AUT-none/results/AR-none/simulate-url",
    "/api/automation/runs/AUT-none/candidates",
    "/api/automation/runs/AUT-none?view=source_runs&source_run=RV2-none&source_result=R1",
    "/api/automation/pipelines",
    "/api/automation/pipelines/status",
    "/api/automation/pipelines/PIPE-none",
    "/api/features",
    "/api/settings/data",
    "/api/system/status",
    "/api/overview",
    "/simulate?setup={current}",
    "/settings",
    "/research/v2",
    "/automation/runs",
    "/automation/new",
    "/automation/pipelines",
    "/automation/pipelines/new",
    "/automation/pipelines/PIPE-none",
    "/strategies/setups",
    "/strategies/setups/{current}",
)


def test_reads_create_nothing_and_insert_nothing(api) -> None:
    client, con = api
    current = current_setup_definition().id
    before_catalog, before_rows = catalog(con), row_counts(con)
    assert not any(name in {t for t, _ in before_catalog} for name in STORES)

    for template in READS:
        path = template.format(current=current)
        assert client.get(path).status_code in (200, 404), path

    assert catalog(con) == before_catalog                                     # no table, no view created or replaced
    assert row_counts(con) == before_rows                                     # no row inserted (e.g. the "current setup")


def test_the_current_setup_is_listed_from_code_before_anything_is_saved(api) -> None:
    client, con = api
    listed = client.get("/api/strategies/setups").get_json()["definitions"]
    current = current_setup_definition()
    assert [d["id"] for d in listed] == [current.id] and listed[0]["name"] == "All canonical setups"
    detail = client.get(f"/api/strategies/setups/{current.id}")
    assert detail.status_code == 200 and detail.get_json()["match_summary"]["count"] >= 0
    assert "setup_definitions_v2" not in {t for t, _ in catalog(con)}


def test_an_explicit_write_creates_its_store_and_the_canonical_current_setup_wins_its_name(api) -> None:
    client, con = api
    from src.research import research_v2_predicates as registry
    from src.research.setup_definitions import save_setup_definition

    baseline = registry.build_setup_definition([])                              # a Research baseline result, saved first
    assert baseline.id == current_setup_definition().id and baseline.name != current_setup_definition().name
    saved = save_setup_definition(con, baseline)
    assert saved.name == "All canonical setups"                            # the canonical record, whichever route saves it
    assert con.execute("SELECT count(*) FROM setup_definitions_v2").fetchone()[0] == 1
    listed = client.get("/api/strategies/setups").get_json()["definitions"]
    assert [d["name"] for d in listed] == ["All canonical setups"]

    rulebook = client.post("/api/prop-rulebooks", json={
        "name": "x", "starting_balance_usd": 50000, "profit_target_usd": 3000, "max_loss_usd": 2000, "trailing_mode": "static"})
    policy = client.post("/api/risk-policies", json={"name": "y", "type": "fixed", "parameters": {"risk_usd": 275}})
    assert rulebook.status_code == 201 and policy.status_code == 201
    present = {t for t, _ in catalog(con)}
    assert {"prop_rulebook_definitions_v1", "risk_policy_definitions_v1"} <= present
