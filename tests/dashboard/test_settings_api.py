"""Settings: the page, the read-only Data / Signal facts, and what Settings reuses (risk policies, execution profiles, System)."""

from __future__ import annotations

import re

import pytest

import src.dashboard.app as dashboard_app
from src.research.prop_rulebooks import RULEBOOK_TABLE
from src.research.store_utils import table_exists


@pytest.fixture
def api(combination_rows, combination_db, no_replay, monkeypatch):
    con = combination_db(combination_rows)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        yield client, con


def tables(con) -> set[str]:
    return {row[0] for row in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


def test_settings_page_has_exactly_the_five_sections(api) -> None:
    client, _ = api
    html = client.get("/settings").get_data(as_text=True)

    labels = re.findall(r"data-settings-tab='(\w+)'>([^<]+)<", html)
    assert labels == [
        ("rulebooks", "Prop Rulebooks"), ("risk", "Risk Policies"), ("execution", "Execution Profiles"),
        ("data", "Data / Signal"), ("system", "System"),
    ]
    sections = re.findall(r"data-settings-section='(\w+)'", html)
    assert sections == ["rulebooks", "risk", "execution", "data", "system"]
    assert "js/pages/settings/index.js" in html and "css/settings.css" in html
    assert "data-system-page" in html and "id='system-refresh'" in html                  # the existing status sections, included
    for forbidden in ("Combination", "Candidate", "V2", "Stability", "Walk-Forward"):
        assert forbidden not in html, forbidden


def test_system_page_and_settings_share_one_set_of_status_sections(api) -> None:
    client, _ = api
    system = client.get("/system").get_data(as_text=True)
    settings = client.get("/settings").get_data(as_text=True)

    section_ids = ("system-health", "system-database", "system-datasets", "system-derived", "system-replay", "system-research",
                   "system-versions", "system-jobs", "system-diagnostics")
    for section_id in section_ids:
        assert f"id='{section_id}'" in system and f"id='{section_id}'" in settings, section_id
    assert "js/pages/system.js" in system and "data-system-page" in system


def test_data_settings_are_read_only_facts_about_the_one_opportunity_universe(api) -> None:
    client, con = api
    before = tables(con)
    response = client.get("/api/settings/data")
    data = response.get_json()

    assert response.status_code == 200 and data["editable"] is False and "not editable" in data["notice"]
    universe = data["opportunity_universe"]
    assert universe["id"] == "canonical_setups_v1" and universe["display_name"] == "Canonical Setups v1"
    assert len(universe["origin_gates"]) == 2 and "does not contain events from other sources" in universe["scope_note"]
    expected = con.execute("SELECT count(*) FROM setups").fetchone()[0]
    first, last = con.execute("SELECT min(session_date), max(session_date) FROM setups").fetchone()
    assert data["setups"]["count"] == expected and data["setups"]["first_session"] == str(first) and data["setups"]["last_session"] == str(last)
    assert [item["resolution"] for item in data["resolutions"]] == ["1m", "1s"]
    assert data["builds"]["feature_catalog_version"] and data["builds"]["setup_features"]["expected_version"]
    assert data["system_href"] == "/settings#system"
    assert tables(con) == before                                                          # reading wrote nothing


def test_there_is_no_way_to_change_the_signal_source_over_http(api) -> None:
    client, _ = api
    for method in ("post", "put", "patch", "delete"):
        assert getattr(client, method)("/api/settings/data", json={"signal_version": "x"}).status_code == 405
    assert client.get("/api/settings/signal").status_code == 404


def test_settings_reads_never_create_the_rulebook_table(api) -> None:
    client, con = api
    for path in ("/settings", "/api/prop-rulebooks", "/api/settings/data", "/api/risk-policies", "/api/replay/fee-profiles",
                 "/api/replay/slippage-profiles"):
        assert client.get(path).status_code == 200, path
    assert not table_exists(con, RULEBOOK_TABLE)


def test_settings_lists_the_risk_policies_and_execution_profiles_it_inspects(api) -> None:
    client, _ = api
    policies = client.get("/api/risk-policies").get_json()
    assert [p["builtin"] for p in policies["policies"][:2]] == [True, True] and {t["id"] for t in policies["types"]} == {"fixed", "buffer_divisor"}
    fees = client.get("/api/replay/fee-profiles").get_json()["profiles"]
    penalties = client.get("/api/replay/slippage-profiles").get_json()["profiles"]
    assert {"prop_firm_standard"} <= {p["name"] for p in fees} and "default_total_per_side" in fees[0]
    assert [p["name"] for p in penalties] == ["zero", "light", "moderate", "heavy", "stress"]
