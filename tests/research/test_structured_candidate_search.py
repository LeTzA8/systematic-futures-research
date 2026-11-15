"""Structured conjunction search: condition count + selected predicates over stored candidates.

Runs on a synthetic in-memory research database; it never touches data/research.duckdb.
"""

from __future__ import annotations

from datetime import datetime, timezone

import duckdb
import pytest

import src.dashboard.app as dashboard_app
from src.research.combination_store import (
    PREDICATE_COLUMNS,
    RESULT_COLUMNS,
    get_candidates,
    init_combination_tables,
)

RUN_ID = "CR-struct"
LABELS = {
    "P0001": ("Monday", "weekday", "setup"),
    "P0002": ("ES market", "market", "setup"),
    "P0003": ("Range >= 1427", "range", "setup"),
    "P0004": ("Risk >= 8", "risk", "setup"),
    "P0005": ("Buy side", "side", "setup"),
}
# candidate id -> (stored predicate_ids, stored depth). C4 is stored in non-canonical order and
# C10 carries a deliberately wrong ``depth`` to prove the count comes from the predicate list.
CANDIDATES = {
    "C01": ("P0001", 1),
    "C02": ("P0002", 1),
    "C03": ("P0003", 1),
    "C04": ("P0002,P0001", 2),
    "C05": ("P0002,P0003", 2),
    "C06": ("P0002,P0004", 2),
    "C07": ("P0001,P0002,P0003", 3),
    "C08": ("P0001,P0002,P0004", 3),
    "C09": ("P0002,P0004,P0005", 3),
    "C10": ("P0003,P0004", 1),  # real count is 2
}


def _fill(con, run_id, candidates):
    for index, (cid, (pids, depth)) in enumerate(candidates.items()):
        names = [LABELS[p][0] for p in pids.split(",")]
        row = {name: None for name, _ in RESULT_COLUMNS}
        row.update(
            run_id=run_id,
            candidate_id=cid,
            filter_id=f"f_{cid.lower()}",
            depth=depth,
            predicate_ids=pids,
            predicate_spec_json="[]",
            filter_description=" AND ".join(names),
            eligible=True,
            is_pareto=False,
            confirmation_evaluated=index % 2 == 0,
            discovery_expectancy_r=1.0 - index * 0.01,
        )
        cols = ", ".join(row)
        con.execute(f"INSERT INTO combination_results ({cols}) VALUES ({', '.join('?' for _ in row)})", list(row.values()))


@pytest.fixture
def con():
    connection = duckdb.connect(":memory:")
    init_combination_tables(connection)
    connection.execute(
        "INSERT INTO combination_runs (run_id, created_at, engine_version, feature_version, target_r, "
        "execution_model_version, resolution, discovery_end, confirmation_start, max_depth, min_total, "
        "min_decided, min_retained_pct, top_k) VALUES (?, ?, 'v1', 'v2', 2.0, 'v1', '1m', DATE '2019-12-31', "
        "DATE '2020-01-01', 3, 30, 30, 1.0, 5)",
        [RUN_ID, datetime(2026, 1, 1, tzinfo=timezone.utc)],
    )
    for position, (pid, (label, group, source)) in enumerate(LABELS.items()):
        row = {name: None for name, _ in PREDICATE_COLUMNS}
        row.update(
            run_id=RUN_ID, predicate_id=pid, position=position, dimension_group=group, field=group, operator=">=",
            value_json="1", label=label, source=source, discovery_support=10, discovery_support_pct=1.0,
        )
        connection.execute(
            f"INSERT INTO combination_predicates ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})", list(row.values())
        )
    _fill(connection, RUN_ID, CANDIDATES)
    # A second run proves filters never leak across runs.
    _fill(connection, "CR-other", {"X01": ("P0001", 1)})
    yield connection
    connection.close()


def ids(result):
    return {row["candidate_id"] for row in result["rows"]}


def search(con, **kwargs):
    return get_candidates(con, RUN_ID, view="all", **kwargs)


# --- count filter -----------------------------------------------------------------------


def test_any_condition_count_returns_everything(con):  # 1
    assert search(con)["matching"] == len(CANDIDATES)  # unfiltered path
    assert search(con, condition_count=None, predicate_ids=[])["matching"] == len(CANDIDATES)


@pytest.mark.parametrize("count, expected", [(1, {"C01", "C02", "C03"}), (2, {"C04", "C05", "C06", "C10"}), (3, {"C07", "C08", "C09"})])
def test_exact_condition_counts(con, count, expected):  # 2-4
    result = search(con, condition_count=count)
    assert ids(result) == expected and result["matching"] == len(expected)


@pytest.mark.parametrize("bad", [0, -1, 4, 99])
def test_invalid_count_rejected(con, bad):  # 5
    with pytest.raises(ValueError, match="condition_count"):
        search(con, condition_count=bad)


def test_count_uses_actual_predicate_list_not_depth_column(con):  # 6
    assert "C10" not in ids(search(con, condition_count=1))
    assert "C10" in ids(search(con, condition_count=2))


# --- structured predicates --------------------------------------------------------------


def test_one_selected_predicate_contains(con):  # 7
    assert ids(search(con, predicate_ids=["P0002"])) == {"C02", "C04", "C05", "C06", "C07", "C08", "C09"}


def test_two_selected_predicates_contains(con):  # 8
    assert ids(search(con, predicate_ids=["P0001", "P0002"])) == {"C04", "C07", "C08"}


def test_three_selected_predicates(con):  # 9
    assert ids(search(con, predicate_ids=["P0001", "P0002", "P0003"])) == {"C07"}
    assert ids(search(con, predicate_ids=["P0001", "P0002", "P0003"], predicate_match="exact")) == {"C07"}


def test_contains_allows_extra_predicates_and_exact_does_not(con):  # 10, 11
    contains = ids(search(con, predicate_ids=["P0001", "P0002"], predicate_match="contains"))
    exact = ids(search(con, predicate_ids=["P0001", "P0002"], predicate_match="exact"))
    assert contains == {"C04", "C07", "C08"}
    assert exact == {"C04"}
    assert exact < contains


def test_predicate_order_is_irrelevant(con):  # 12
    forward = search(con, predicate_ids=["P0001", "P0002"], predicate_match="exact")
    backward = search(con, predicate_ids=["P0002", "P0001"], predicate_match="exact")
    assert ids(forward) == ids(backward) == {"C04"}  # C04 is stored as "P0002,P0001"


def test_unknown_predicate_rejected(con):  # 13
    with pytest.raises(ValueError, match="Unknown predicate id.*P9999"):
        search(con, predicate_ids=["P0001", "P9999"])
    with pytest.raises(ValueError, match="Unknown predicate"):
        search(con, predicate_ids=["P0001' OR 1=1 --"])


def test_duplicate_predicate_ids_collapse(con):  # 14
    result = search(con, predicate_ids=["P0002", "p0002", "P0002"], predicate_match="exact")
    assert ids(result) == {"C02"}
    assert result["structure"]["predicate_ids"] == ["P0002"]


def test_unknown_match_mode_rejected(con):
    with pytest.raises(ValueError, match="predicate_match"):
        search(con, predicate_ids=["P0001"], predicate_match="any")


def test_filters_do_not_leak_across_runs(con):
    assert "X01" not in ids(search(con, predicate_ids=["P0001"]))


# --- combinations -----------------------------------------------------------------------


def test_exactly_one_plus_one_predicate(con):  # 15
    assert ids(search(con, condition_count=1, predicate_ids=["P0002"])) == {"C02"}


def test_exactly_two_plus_one_predicate(con):  # 16
    assert ids(search(con, condition_count=2, predicate_ids=["P0002"])) == {"C04", "C05", "C06"}


def test_exactly_two_plus_two_predicates(con):  # 17
    assert ids(search(con, condition_count=2, predicate_ids=["P0002", "P0001"])) == {"C04"}


def test_contains_two_predicates_at_depth_three(con):  # 18
    assert ids(search(con, condition_count=3, predicate_ids=["P0001", "P0002"])) == {"C07", "C08"}


def test_impossible_two_predicates_at_depth_one_skips_the_query(con):  # 19
    result = search(con, condition_count=1, predicate_ids=["P0001", "P0002"])
    assert result["matching"] == 0 and result["rows"] == []
    assert "1 total condition" in result["conflict"] and "2 different predicates" in result["conflict"]


def test_exact_mode_derives_the_count(con):  # 20
    result = search(con, predicate_ids=["P0001", "P0002", "P0003"], predicate_match="exact")
    assert result["structure"]["condition_count"] == 3
    contradiction = search(con, condition_count=2, predicate_ids=["P0001", "P0002", "P0003"], predicate_match="exact")
    assert contradiction["matching"] == 0 and "exact conjunction" in contradiction["conflict"].lower()
    consistent = search(con, condition_count=2, predicate_ids=["P0001", "P0002"], predicate_match="exact")
    assert ids(consistent) == {"C04"} and "conflict" not in consistent


def test_exact_with_no_predicates_is_just_the_count_filter(con):
    assert ids(search(con, condition_count=1, predicate_match="exact")) == {"C01", "C02", "C03"}


def test_more_predicates_than_run_depth_is_a_conflict(con):
    result = search(con, predicate_ids=["P0001", "P0002", "P0003", "P0004"])
    assert result["matching"] == 0 and "up to 3" in result["conflict"]


# --- free text interaction --------------------------------------------------------------


def test_free_text_alone_unchanged(con):  # 21
    assert ids(search(con, search_query="ES market")) == {"C02", "C04", "C05", "C06", "C07", "C08", "C09"}
    assert "structure" in search(con, search_query="ES market") and search(con, search_query="ES market")["structure"] is None


def test_free_text_plus_count(con):  # 22
    assert ids(search(con, search_query="es market", condition_count=2)) == {"C04", "C05", "C06"}


def test_free_text_plus_predicate(con):  # 23
    assert ids(search(con, search_query="Range", predicate_ids=["P0002"])) == {"C05", "C07"}


def test_free_text_plus_two_predicates(con):  # 24
    assert ids(search(con, search_query="Range", predicate_ids=["P0002", "P0001"])) == {"C07"}


def test_free_text_plus_exact_conjunction(con):  # 25
    assert ids(search(con, search_query="monday", predicate_ids=["P0001", "P0002"], predicate_match="exact")) == {"C04"}
    assert ids(search(con, search_query="risk", predicate_ids=["P0001", "P0002"], predicate_match="exact")) == set()


# --- paging -----------------------------------------------------------------------------


def test_offset_pagination_with_structured_filters_has_no_duplicates(con):  # 26-29
    pages = [search(con, predicate_ids=["P0002"], limit=3, offset=offset) for offset in (0, 3, 6, 9)]
    assert {page["matching"] for page in pages} == {7}
    collected = [row["candidate_id"] for page in pages for row in page["rows"]]
    assert len(collected) == 7 and len(set(collected)) == 7
    assert set(collected) == ids(search(con, predicate_ids=["P0002"]))
    count_pages = [search(con, condition_count=2, limit=2, offset=offset) for offset in (0, 2, 4)]
    flat = [row["candidate_id"] for page in count_pages for row in page["rows"]]
    assert len(flat) == len(set(flat)) == 4


def test_structured_filter_orders_by_requested_sort(con):
    rows = search(con, condition_count=2, sort="discovery_expectancy_r", descending=True)["rows"]
    values = [row["discovery_expectancy_r"] for row in rows]
    assert values == sorted(values, reverse=True)


def test_exact_candidate_id_priority_survives_structured_filters(con):  # 30
    prefix = search(con, search_query="C0", condition_count=2, limit=10)
    assert prefix["matching"] == 3 and ids(prefix) == {"C04", "C05", "C06"}  # C10 is not a C0 id
    exact = search(con, search_query="c06", predicate_ids=["P0002"], sort="discovery_expectancy_r", descending=False)
    assert exact["rows"][0]["candidate_id"] == "C06" and exact["matching"] == 1


# --- API --------------------------------------------------------------------------------


@pytest.fixture
def client(con, monkeypatch):
    monkeypatch.setattr(dashboard_app, "_db_con", con)
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as test_client:
        yield test_client


def api(client, query):
    return client.get(f"/api/research/combinations/runs/{RUN_ID}/candidates?view=confirmation&{query}")


def test_api_condition_count_and_repeated_predicates(client):
    body = api(client, "condition_count=2&predicate=P0002&predicate=P0001&predicate_match=exact").get_json()
    assert body["matching"] == 1 and body["rows"][0]["candidate_id"] == "C04"
    assert body["structure"] == {"condition_count": 2, "predicate_ids": ["P0002", "P0001"], "predicate_match": "exact"}


def test_api_accepts_comma_separated_predicate_ids(client):
    body = api(client, "predicate_ids=P0001,P0002").get_json()
    assert {row["candidate_id"] for row in body["rows"]} == {"C04", "C07", "C08"}


def test_api_structured_search_ignores_the_view_like_free_text_search(client):
    body = api(client, "condition_count=1").get_json()
    assert body["matching"] == 3  # C02 is not confirmation-evaluated, still found


def test_api_rejects_bad_input_with_400(client):
    assert "Unknown predicate" in api(client, "predicate=P9999").get_json()["error"]
    assert api(client, "condition_count=banana").status_code == 400
    assert api(client, "condition_count=7").status_code == 400
    assert api(client, "predicate=P0001&predicate_match=any").status_code == 400


def test_api_conflict_is_a_200_with_message(client):
    response = api(client, "condition_count=1&predicate=P0001&predicate=P0002")
    body = response.get_json()
    assert response.status_code == 200 and body["matching"] == 0 and body["conflict"]


def test_api_condition_count_any_is_unfiltered(client):
    assert api(client, "condition_count=any").get_json()["matching"] == 5  # confirmation view
