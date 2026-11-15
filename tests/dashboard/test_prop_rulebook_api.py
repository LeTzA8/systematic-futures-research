"""Reusable Prop rulebooks over HTTP: list, save, load, clone; additive storage; GETs never write."""

from __future__ import annotations

import pytest

import src.dashboard.app as dashboard_app
from src.research.prop_rulebooks import RULEBOOK_TABLE
from src.research.store_utils import table_exists
from tests.combination_fixtures import prepare_simulation_db

BODY = {
    "name": "50K · $2,250 MLL · DLL $1,200", "starting_balance_usd": 50000, "profit_target_usd": 3500, "max_loss_usd": 2250,
    "trailing_mode": "eod", "trailing_lock_threshold_usd": 50500, "daily_loss_limit_usd": 1200, "minimum_trading_days": 3,
}


@pytest.fixture
def api(combination_rows, combination_db, no_replay, monkeypatch):
    con = combination_db(combination_rows)
    prepare_simulation_db(con)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        yield client, con


def tables(con) -> set[str]:
    return {row[0] for row in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def test_the_listing_is_read_only_and_leads_with_the_three_templates(api):
    client, con = api
    before = tables(con)
    data = client.get("/api/prop-rulebooks").get_json()

    assert [r["rulebook_id"] for r in data["rulebooks"]] == ["custom_50k", "custom_100k", "custom_150k"]
    first = data["rulebooks"][0]
    assert first["builtin"] is True and first["display_name"] == "Custom 50K" and first["immutable"] is True
    assert (first["starting_balance_usd"], first["profit_target_usd"], first["max_loss_usd"]) == (50000.0, 3000.0, 2000.0)
    assert first["trailing_mode"] == "eod" and first["trailing_lock_threshold_usd"] == 50000.0
    assert first["daily_loss_limit_usd"] is None and first["minimum_trading_days"] == 0 and first["is_official"] is False
    assert [m["id"] for m in data["trailing_modes"]] == ["static", "eod", "realized"]
    assert "intraday" in data["unsupported_trailing_modes"]
    assert tables(con) == before and not table_exists(con, RULEBOOK_TABLE)               # nothing was created by reading


def test_save_then_list_load_and_options_include_the_saved_rulebook(api):
    client, con = api
    created = client.post("/api/prop-rulebooks", json=BODY)
    saved = created.get_json()

    assert created.status_code == 201 and saved["already_saved"] is False and saved["builtin"] is False
    assert saved["id"].startswith("PR-") and saved["rulebook_id"] == saved["id"] and saved["created_at"]
    assert saved["daily_loss_limit_usd"] == 1200.0 and saved["trailing_lock_threshold_usd"] == 50500.0
    assert table_exists(con, RULEBOOK_TABLE)

    listed = client.get("/api/prop-rulebooks").get_json()["rulebooks"]
    assert [r["id"] for r in listed][-1] == saved["id"] and len(listed) == 4
    assert client.get(f"/api/prop-rulebooks/{saved['id']}").get_json()["name"] == BODY["name"]
    assert client.get("/api/prop-rulebooks/custom_100k").get_json()["builtin"] is True

    simulate_options = client.get("/api/simulations/options").get_json()
    research_options = client.get("/api/research/v2").get_json()["options"]
    for options in (simulate_options, research_options):
        assert [r["rulebook_id"] for r in options["rulebooks"]][-1] == saved["id"]
        assert options["rulebooks"][-1]["display_name"] == BODY["name"] and options["rulebooks"][-1]["builtin"] is False
        assert [m["id"] for m in options["trailing_modes"]] == ["static", "eod", "realized"]


def test_saving_the_same_values_is_idempotent_and_the_first_name_wins(api):
    client, con = api
    first = client.post("/api/prop-rulebooks", json=BODY).get_json()
    again = client.post("/api/prop-rulebooks", json={**BODY, "name": "A different name"})

    assert again.status_code == 200 and again.get_json()["already_saved"] is True
    assert again.get_json()["id"] == first["id"] and again.get_json()["name"] == BODY["name"]
    assert con.execute(f"SELECT count(*) FROM {RULEBOOK_TABLE}").fetchone()[0] == 1
    other = client.post("/api/prop-rulebooks", json={**BODY, "max_loss_usd": 2000})
    assert other.status_code == 201 and other.get_json()["id"] != first["id"]
    assert con.execute(f"SELECT count(*) FROM {RULEBOOK_TABLE}").fetchone()[0] == 2


def test_dll_off_and_no_lock_round_trip_as_null(api):
    client, _ = api
    body = {**BODY, "name": "Plain", "trailing_lock_threshold_usd": None, "daily_loss_limit_usd": None}
    saved = client.post("/api/prop-rulebooks", json=body).get_json()
    assert saved["daily_loss_limit_usd"] is None and saved["trailing_lock_threshold_usd"] is None
    loaded = client.get(f"/api/prop-rulebooks/{saved['id']}").get_json()
    assert loaded["daily_loss_limit_usd"] is None and loaded["trailing_lock_threshold_usd"] is None
    blank = client.post("/api/prop-rulebooks", json={**body, "name": "Blank strings", "trailing_lock_threshold_usd": "", "daily_loss_limit_usd": ""})
    assert blank.get_json()["id"] == saved["id"]                                             # blank means none, same identity


@pytest.mark.parametrize(("change", "message"), (
    ({"name": ""}, "name is required"),
    ({"max_loss_usd": 60000}, "smaller than starting_balance_usd"),
    ({"trailing_mode": "intraday"}, "Unsupported trailing mode"),
    ({"trailing_mode": "static"}, "only applies to a trailing drawdown mode"),
    ({"daily_loss_limit_usd": -5}, "must be positive"),
    ({"starting_balance_usd": None}, "Missing rulebook field"),
    ({"profit_target_usd": "abc"}, "profit_target_usd"),
))
def test_invalid_rulebooks_are_a_400_with_a_message_and_store_nothing(api, change, message):
    client, con = api
    response = client.post("/api/prop-rulebooks", json={**BODY, **change})
    assert response.status_code == 400 and message in response.get_json()["error"]
    assert not table_exists(con, RULEBOOK_TABLE)


def test_clone_returns_an_unsaved_draft_and_never_changes_the_source(api):
    client, con = api
    source = client.post("/api/prop-rulebooks", json=BODY).get_json()
    cloned = client.post(f"/api/prop-rulebooks/{source['id']}/clone", json={"name": "Looser", "max_loss_usd": 2500})
    draft = cloned.get_json()["draft"]

    assert cloned.status_code == 200 and draft["id"] != source["id"] and draft["max_loss_usd"] == 2500.0
    assert draft["provenance"] == {"kind": "clone", "source_rulebook_definition_id": source["id"]}
    assert cloned.get_json()["save_url"] == "/api/prop-rulebooks"
    assert con.execute(f"SELECT count(*) FROM {RULEBOOK_TABLE}").fetchone()[0] == 1          # a draft is not stored
    assert client.get(f"/api/prop-rulebooks/{source['id']}").get_json()["max_loss_usd"] == 2250.0
    template_clone = client.post("/api/prop-rulebooks/custom_50k/clone", json={}).get_json()["draft"]
    assert template_clone["name"] == "Copy of Custom 50K" and template_clone["max_loss_usd"] == 2000.0


def test_cloning_with_a_saved_clone_provenance_is_recorded(api):
    client, _ = api
    source = client.post("/api/prop-rulebooks", json=BODY).get_json()
    saved = client.post("/api/prop-rulebooks", json={
        **BODY, "name": "From clone", "max_loss_usd": 2400, "provenance": {"kind": "clone", "source_rulebook_definition_id": source["id"]},
    }).get_json()
    assert saved["provenance"] == {"kind": "clone", "source_rulebook_definition_id": source["id"]}
    forged = client.post("/api/prop-rulebooks", json={**BODY, "name": "Forged", "max_loss_usd": 2300, "provenance": {"kind": "builtin_template"}}).get_json()
    assert forged["provenance"] == {"kind": "manual"}                                         # only a clone link is accepted


def test_unknown_rulebooks_are_404(api):
    client, _ = api
    assert client.get("/api/prop-rulebooks/PR-0000000000000000").status_code == 404
    assert client.post("/api/prop-rulebooks/PR-0000000000000000/clone", json={}).status_code == 404


def test_templates_are_never_mutated_by_saving(api):
    client, _ = api
    before = client.get("/api/prop-rulebooks").get_json()["rulebooks"]
    client.post("/api/prop-rulebooks", json=BODY)
    client.post("/api/prop-rulebooks", json={**BODY, "name": "Looser", "max_loss_usd": 2500})
    after = client.get("/api/prop-rulebooks").get_json()["rulebooks"][:3]
    assert after == before
