"""Static contract for the Research Run structured-search controls (markup, URL state, request lifecycle).

Behavioural coverage (chips, Back/Forward, stale responses, layout) was exercised in a real browser;
these checks pin the pieces that behaviour depends on.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.dashboard.app import app

STATIC = Path(__file__).resolve().parents[2] / "src" / "dashboard" / "static"
RUN_JS = (STATIC / "js" / "pages" / "research-run.js").read_text(encoding="utf-8")
URL_JS = (STATIC / "js" / "core" / "url.js").read_text(encoding="utf-8")


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def test_run_page_has_structured_search_controls(client) -> None:
    html = client.get("/research/runs/CR-dummy").data.decode("utf-8")
    for element_id in (
        "research-candidate-search-input",  # the free-text search is kept
        "research-condition-count",
        "research-condition-input",
        "research-condition-listbox",
        "research-condition-chips",
        "research-predicate-match",
        "research-clear-search",
        "research-search-conflict",
        "research-search-summary",
    ):
        assert f"id='{element_id}'" in html, element_id
    assert "value='contains'" in html and "value='exact'" in html
    assert "role='combobox'" in html and "role='listbox'" in html


def test_structured_filters_are_url_state_and_sent_as_ids() -> None:
    for token in ("'condition_count'", "'predicate_match'", "predicate: state.predicates", "params.append('predicate'"):
        assert token in RUN_JS, token
    assert "Array.isArray(value)" in URL_JS  # repeated params


def test_structured_changes_share_the_stale_response_lifecycle() -> None:
    assert RUN_JS.count("++state.requestVersion") == 1  # one request lifecycle for every filter
    assert "commitFilters" in RUN_JS and "state.controller?.abort()" in RUN_JS
    assert "version !== state.requestVersion" in RUN_JS
    assert "popstate" in RUN_JS  # Back/Forward restores filters


def test_conflicting_filters_skip_the_request() -> None:
    conflict_branch = RUN_JS.index("if (state.conflict) {")
    fetch_call = RUN_JS.index("await fetchJson(`/api/research/combinations/runs/")
    assert conflict_branch < fetch_call
