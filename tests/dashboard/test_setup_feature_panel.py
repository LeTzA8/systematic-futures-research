"""Backend tests for the per-setup feature inspector (/api/setup/<id> -> features, feature_panel).

Each test uses a throwaway DuckDB file whose views point at the canonical Parquet
data, plus hand-inserted setup_features rows, so the real research.duckdb is never
opened (and a running dashboard's lock does not matter).
"""

from __future__ import annotations

import json
import math

import pytest

import src.dashboard.app as dashboard_app
from src.dashboard.queries import get_dashboard_db
from src.replay.slicing import format_feature_value
from src.research.feature_schema import FEATURE_COLUMNS, FEATURE_VERSION, TABLE_COLUMNS
from tests.tiering import PRIVATE_DATA_PRESENT, PRIVATE_DATA_SKIP_REASON

DERIVED_A = {
    "minutes_since_open": 12,
    "return_30m": -0.0018,
    "range_60m_ticks": 164,
}
DERIVED_B = {  # every NULL-able feature NULL, others distinct from A
    "minutes_since_open": 1,
    "return_30m": None,
    "range_60m_ticks": None,
}


def _insert(con, setup_id, values, version=FEATURE_VERSION):
    row = {"setup_id": setup_id, "feature_version": version, **values}
    con.execute(
        f"INSERT INTO setup_features ({', '.join(TABLE_COLUMNS)}) VALUES ({', '.join('?' * len(TABLE_COLUMNS))})",
        [row[c] for c in TABLE_COLUMNS],
    )


@pytest.fixture
def env(tmp_path, monkeypatch):
    # Needs the private canonical setups (data/setups); the pure formatting tests below do not.
    if not PRIVATE_DATA_PRESENT:
        pytest.skip(PRIVATE_DATA_SKIP_REASON)
    con = get_dashboard_db(tmp_path / "research.duckdb")
    ids = [r[0] for r in con.execute("SELECT setup_id FROM setups_sequenced ORDER BY setup_id LIMIT 4").fetchall()]
    a, b, stale, missing = ids
    _insert(con, a, DERIVED_A)
    _insert(con, b, DERIVED_B)
    _insert(con, stale, {**DERIVED_A, "range_60m_ticks": 99}, version="v0-stale")
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as client:
        yield {"con": con, "client": client, "a": a, "b": b, "stale": stale, "missing": missing}
    con.close()


def _get(client, setup_id) -> dict:
    res = client.get(f"/api/setup/{setup_id}")
    assert res.status_code == 200
    # Strict JSON: NaN / Infinity must never be emitted.
    return json.loads(res.get_data(as_text=True), parse_constant=lambda c: pytest.fail(f"non-JSON constant {c}"))


def _displays(data) -> dict[str, str]:
    return {item["field"]: item["display"] for g in data["feature_panel"]["groups"] for item in g["items"]}


def test_setup_response_contains_stored_feature_values(env):
    data = _get(env["client"], env["a"])
    assert data["setup_id"] == env["a"]
    assert data["feature_panel"]["setup_id"] == env["a"]
    assert data["feature_panel"]["available"] is True
    assert data["feature_panel"]["message"] is None
    assert data["feature_panel"]["feature_version"] == FEATURE_VERSION
    for name, value in DERIVED_A.items():
        assert data["features"][name] == pytest.approx(value), name
    assert set(data["features"]) == {"risk_ticks", *FEATURE_COLUMNS}
    # Existing flat setup fields are untouched.
    assert data["entry_price"] is not None and data["signal_ts_sgt"]


def test_panel_groups_labels_and_order_follow_registry(env):
    data = _get(env["client"], env["a"])
    groups = data["feature_panel"]["groups"]
    assert [g["category"] for g in groups] == ["Setup Geometry", "Market Context"]
    assert [i["label"] for i in groups[0]["items"]] == ["Risk"]
    assert [i["label"] for i in groups[1]["items"]] == ["Minutes Since Open", "30m Return", "60m Range"]
    assert all(i["description"] for g in groups for i in g["items"])


def test_display_strings_for_stored_values(env):
    shown = _displays(_get(env["client"], env["a"]))
    assert shown["minutes_since_open"] == "12 min"
    assert shown["return_30m"] == "-0.18%"
    assert shown["range_60m_ticks"] == "164 ticks"


def test_risk_ticks_comes_from_canonical_setup_row(env):
    data = _get(env["client"], env["a"])
    canonical = env["con"].execute("SELECT risk_ticks FROM setups WHERE setup_id = ?", [env["a"]]).fetchone()[0]
    assert data["features"]["risk_ticks"] == canonical == data["risk_ticks"]
    assert "risk_ticks" not in TABLE_COLUMNS
    risk_item = data["feature_panel"]["groups"][0]["items"][0]
    assert risk_item["source"] == "canonical" and risk_item["display"] == f"{canonical} ticks"


def test_nulls_serialize_as_json_null_and_render_as_dash(env):
    data = _get(env["client"], env["b"])
    shown = _displays(data)
    for name in ("return_30m", "range_60m_ticks"):
        assert data["features"][name] is None
        assert shown[name] == "—"
    items = {i["field"]: i for g in data["feature_panel"]["groups"] for i in g["items"]}
    assert "missing" in items["return_30m"]["null_hint"]


@pytest.mark.parametrize("which", ["stale", "missing"])
def test_stale_or_missing_feature_row_is_never_shown(env, which):
    data = _get(env["client"], env[which])
    assert data["setup_id"] == env[which] == data["feature_panel"]["setup_id"]
    assert data["feature_panel"]["available"] is False
    assert all(data["features"][name] is None for name in FEATURE_COLUMNS)  # the v0 row's 99 is not used
    assert data["features"]["risk_ticks"] is not None  # canonical value still shown
    assert FEATURE_VERSION in data["feature_panel"]["message"]


def test_missing_feature_table_does_not_break_setup_endpoint(env):
    env["con"].execute("DROP TABLE setup_features")
    env["con"].execute("DROP TABLE setup_features_build")
    data = _get(env["client"], env["a"])
    assert data["setup_id"] == env["a"] and data["entry_price"] is not None
    assert data["feature_panel"]["available"] is False
    assert "not been built" in data["feature_panel"]["message"]
    assert all(v == "—" for k, v in _displays(data).items() if k != "risk_ticks")


def test_feature_lookup_failure_degrades_to_unavailable(env, monkeypatch):
    def boom(con, setup_id):
        raise RuntimeError("feature store offline")

    monkeypatch.setattr(dashboard_app, "get_setup_features", boom)
    data = _get(env["client"], env["a"])
    assert data["setup_id"] == env["a"] and data["entry_price"] is not None
    assert data["feature_panel"]["available"] is False
    assert "feature store offline" in data["feature_panel"]["message"]


def test_setup_and_feature_row_stay_aligned_across_setups(env):
    for setup_id, expected in ((env["a"], DERIVED_A), (env["b"], DERIVED_B), (env["a"], DERIVED_A)):
        data = _get(env["client"], setup_id)
        assert data["setup_id"] == data["feature_panel"]["setup_id"] == setup_id
        assert data["features"]["range_60m_ticks"] == expected["range_60m_ticks"]
        assert data["features"]["minutes_since_open"] == expected["minutes_since_open"]


def test_unknown_setup_still_404(env):
    assert env["client"].get("/api/setup/SIG-19000101-0001").status_code == 404


@pytest.mark.parametrize(
    "quantity, value, text",
    [
        ("ticks", 18, "18 ticks"),
        ("ticks", 1, "1 tick"),
        ("ticks", 12.5, "12.5 ticks"),
        ("bars", 0, "0 bars"),
        ("bars", 1, "1 bar"),
        ("bars", 3, "3 bars"),
        ("minutes", 12, "12 min"),
        ("fraction", 0.571, "57.1%"),
        ("fraction", 1.0, "100.0%"),
        ("return", -0.0018, "-0.18%"),
        ("return", 0.0032, "+0.32%"),
        ("return", -0.000001, "0.00%"),
        ("ticks", None, "—"),
        ("fraction", math.nan, "—"),
    ],
)
def test_format_feature_value(quantity, value, text):
    assert format_feature_value(quantity, value) == text
