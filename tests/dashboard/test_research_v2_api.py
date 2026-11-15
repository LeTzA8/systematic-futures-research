"""Research V2 dashboard API: an additive Prop setup/risk/direction workflow.

The one deliberately tiny run searches only the baseline, one fixed policy,
and Original gross replay.  It exercises the real persistence and handoff routes
without turning an API test into a long combinatorial account simulation.
"""

from __future__ import annotations

import pytest

import src.dashboard.app as dashboard_app
from tests.combination_fixtures import prepare_simulation_db


SMALL = {
    "target_r": 2.0,
    "families": [],
    "max_depth": 0,
    "min_support": 40,
    "directions": ["original"],
    "risk": {"fixed": [200], "buffer": {"divisors": [], "floors": []}},
    "penalty_profile": "zero",
    "discovery_end": "2018-12-31",
    "screening_starts": 20,
}


@pytest.fixture
def api(combination_rows, combination_db, no_replay, monkeypatch):
    con = combination_db(combination_rows)
    prepare_simulation_db(con)
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        yield client, con


def payload(response):
    text = response.get_data(as_text=True)
    assert "NaN" not in text and "Infinity" not in text
    return response.get_json()


def test_v2_options_are_the_closed_human_readable_v1_registry(api):
    client, _ = api
    response = client.get("/api/research/v2")
    data = payload(response)
    assert response.status_code == 200 and data["runs"] == []
    assert [family["label"] for family in data["options"]["families"]] == [
        "Opportunity sequence", "Market", "Direction", "Weekday", "Risk size",
    ]
    assert data["options"]["risk_grid"]["policy_count"] == 25
    assert data["options"]["exclusions"] == [
        "No broader opportunity universe", "No ML", "No continuous risk optimizer",
    ]


def test_v2_plan_run_result_promotion_and_simulator_handoff(api):
    client, con = api
    estimate = client.post("/api/research/v2/estimate", json=SMALL)
    planned = payload(estimate)
    assert estimate.status_code == 200
    assert planned["search"]["predicate_count"] == 0 and planned["setup_risk_direction_pairs"] == 1
    coverage = planned["replay_coverage"]["original"]
    assert coverage["status"] in {"complete", "partial"}
    assert coverage["with_stored_outcome"] + coverage["without_stored_outcome"] == planned["opportunities"]

    started = client.post("/api/research/v2/run", json=SMALL)
    run = payload(started)
    assert started.status_code == 200 and run["status"] == "COMPLETE" and run["result_count"] == 1
    run_id = run["run_id"]
    assert con.execute("SELECT count(*) FROM research_v2_runs").fetchone()[0] == 1

    listing = payload(client.get(f"/api/research/v2/runs/{run_id}/results?period=discovery&sort=pass"))
    assert listing["total"] == 1
    row = listing["rows"][0]
    assert row["predicate_ids"] == [] and row["setup_conditions"]["total"] == 2
    assert row["simulator_urls"] == {}                 # setup must be saved explicitly before the handoff

    promoted = payload(client.post(row["save_setup_url"], json={}))
    assert promoted["setup_definition"]["id"] == row["setup_definition_id"]
    assert "mode=prop" in promoted["simulator_urls"]["discovery"]
    assert "direction=original" in promoted["simulator_urls"]["confirmation"]
    saved_risk = payload(client.post(row["save_risk_policy_url"], json={}))
    assert saved_risk["risk_policy"]["parameters"] == {"risk_usd": 200.0}

    detail = payload(client.get(f"/api/research/v2/runs/{run_id}/results/{row['result_id']}"))
    assert detail["setup_saved"] is True and set(detail["simulator_urls"]) == {"discovery", "confirmation"}
    assert client.get(f"/research/v2/runs/{run_id}").status_code == 200
    assert client.get(f"/research/v2/runs/{run_id}/results/{row['result_id']}").status_code == 200
