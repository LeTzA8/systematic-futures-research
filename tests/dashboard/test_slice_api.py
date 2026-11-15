"""Flask REST API tests for the generic results-slicing endpoint."""

from __future__ import annotations

import pytest

from src.dashboard.app import app

# Needs the private research database (setups parquet and stored results); not runnable from a clean checkout.
pytestmark = pytest.mark.real_data


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_filter_definitions_endpoint_lists_registry(client) -> None:
    res = client.get("/api/analysis/filter-definitions")
    assert res.status_code == 200
    data = res.get_json()
    fields = {d["field"] for d in data["dimensions"]}
    expected_core = {
        "setup_sequence",
        "session_weekday",
        "instrument",
        "side",
        # Numeric research dimensions
        "risk_ticks",
        "minutes_since_open",
        "return_30m",
        "range_60m_ticks",
        # Period filter (e.g. a combination-search discovery / confirmation period)
        "session_date",
    }
    assert expected_core.issubset(fields)
    assert "features_status" in data
    numeric = [d for d in data["dimensions"] if d["value_type"] == "number"]
    assert all(d["observed"] is not None for d in numeric)


def test_slice_no_filters_matches_stored_results_summary(client) -> None:
    res = client.post("/api/analysis/slice", json={"target_r": 2.0, "filters": []})
    assert res.status_code == 200
    data = res.get_json()
    assert data["available"] is True
    assert data["filtered"]["total"] == data["baseline"]["total"]
    assert data["baseline"]["total"] > 0
    assert data["filter_description"] == "All setups (no filters)"
    assert data["filters"] == []


def test_slice_with_single_filter_reduces_population(client) -> None:
    res = client.post(
        "/api/analysis/slice",
        json={
            "target_r": 2.0,
            "filters": [{"field": "setup_sequence", "operator": "<=", "value": 1}],
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["available"] is True
    assert 0 < data["filtered"]["total"] < data["baseline"]["total"]
    assert data["filtered"]["retained_pct"] < 100.0
    assert data["filter_description"] == "Setup sequence ≤ 1"


def test_slice_with_conjunction(client) -> None:
    res = client.post(
        "/api/analysis/slice",
        json={
            "target_r": 2.0,
            "filters": [
                {"field": "setup_sequence", "operator": "<=", "value": 1},
                {"field": "instrument", "operator": "=", "value": "NQ"},
                {"field": "session_weekday", "operator": "=", "value": 2},
            ],
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["filtered"]["total"] <= data["baseline"]["total"]
    assert len(data["filters"]) == 3
    assert "filter_id" in data and len(data["filter_id"]) == 6


def test_slice_unknown_field_returns_400(client) -> None:
    res = client.post(
        "/api/analysis/slice",
        json={"target_r": 2.0, "filters": [{"field": "not_real", "operator": "=", "value": 1}]},
    )
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_slice_invalid_target_r_returns_400(client) -> None:
    res = client.post("/api/analysis/slice", json={"target_r": "abc", "filters": []})
    assert res.status_code == 400


def test_slice_unevaluated_target_r_reports_unavailable(client) -> None:
    """A target_r that has never been replayed/stored must not trigger a replay."""
    res = client.post("/api/analysis/slice", json={"target_r": 2.1234, "filters": []})
    assert res.status_code == 200
    data = res.get_json()
    assert data["available"] is False
    assert "Evaluate all setups first" in data["message"]
    assert data["filtered"] is None


def test_slice_clear_filters_returns_baseline_population(client) -> None:
    with_filter = client.post(
        "/api/analysis/slice",
        json={"target_r": 2.0, "filters": [{"field": "instrument", "operator": "=", "value": "NQ"}]},
    ).get_json()
    cleared = client.post("/api/analysis/slice", json={"target_r": 2.0, "filters": []}).get_json()

    assert cleared["filtered"]["total"] == cleared["baseline"]["total"]
    assert with_filter["baseline"]["total"] == cleared["baseline"]["total"]


def test_slice_numeric_feature_filter_never_grows_population(client) -> None:
    res = client.post(
        "/api/analysis/slice",
        json={
            "target_r": 2.0,
            "filters": [
                {"field": "setup_sequence", "operator": "=", "value": 1},
                {"field": "range_60m_ticks", "operator": ">=", "value": 100},
                {"field": "return_30m", "operator": "between", "value": [-0.002, 0.001]},
            ],
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["filtered"]["total"] <= data["baseline"]["total"]
    assert data["filter_description"] == (
        "Setup sequence = 1 AND 60m Range ≥ 100 ticks AND 30m Return -0.20% to +0.10%"
    )


def test_slice_invalid_numeric_filter_returns_400(client) -> None:
    res = client.post(
        "/api/analysis/slice",
        json={"target_r": 2.0, "filters": [{"field": "range_60m_ticks", "operator": "between", "value": [9, 2]}]},
    )
    assert res.status_code == 400
    assert "reversed" in res.get_json()["error"]
