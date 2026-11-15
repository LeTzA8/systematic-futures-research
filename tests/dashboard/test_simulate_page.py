"""Top-level Simulate: one page, the Setup Dataset chosen on it, one redirect from the old setup-specific route.

Route and hand-off contracts only (no database, no browser); the browser flows are in ``test_simulate_ui.py``.
"""

from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import pytest

import src.dashboard.app as dashboard_app
from src.research.prop_simulator import PROP_RULEBOOK_PRESETS, PropRuleBook
from src.research.research_v2_config import ResearchV2Config

SETUP_ID = "SD-0123456789abcdef"


@pytest.fixture
def client():
    dashboard_app.app.config["TESTING"] = True
    with dashboard_app.app.test_client() as test_client:
        yield test_client


def test_simulate_page_renders_the_setup_dataset_picker_above_the_simulator(client) -> None:
    response = client.get("/simulate")
    html = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "id='sim-setup-select'" in html and "Setup Dataset" in html
    assert html.index("sim-setup-select") < html.index("id='sim-form'")           # the picker leads the page
    assert "id='sim-form'" in html and "id='sim-run'" in html                      # the existing simulator, not a copy
    assert "js/pages/strategies/simulate.js" in html
    assert "data-setup-definition-id=''" in html


def test_simulate_page_preselects_the_setup_from_the_query(client) -> None:
    html = client.get(f"/simulate?setup={SETUP_ID}&mode=prop").get_data(as_text=True)

    assert f"data-setup-definition-id='{SETUP_ID}'" in html


def test_the_old_setup_specific_route_is_one_redirect_into_the_same_page(client) -> None:
    response = client.get(f"/strategies/setups/{SETUP_ID}/simulate?mode=prop&target_r=2&direction=reverse&dll=1000")

    assert response.status_code == 302
    target = urlparse(response.headers["Location"])
    assert target.path == "/simulate"                                              # one hop: no second redirect
    assert parse_qs(target.query) == {
        "setup": [SETUP_ID], "mode": ["prop"], "target_r": ["2"], "direction": ["reverse"], "dll": ["1000"],
    }
    assert client.get(response.headers["Location"]).status_code == 200


def test_the_old_route_keeps_every_repeated_parameter_and_does_not_let_a_query_override_the_path_setup(client) -> None:
    response = client.get(f"/strategies/setups/{SETUP_ID}/simulate?setup=SD-other&period=2020-01-01..2024-12-31")

    query = parse_qs(urlparse(response.headers["Location"]).query)
    assert query["setup"] == [SETUP_ID] and query["period"] == ["2020-01-01..2024-12-31"]


def _row(rulebook: PropRuleBook, **overrides):
    config = ResearchV2Config(rulebook=rulebook, **overrides).display()
    run = {"run_id": "RV2-abc123", "config": config}
    row = {
        "setup_definition_id": SETUP_ID, "result_id": "res-1", "direction": "reverse",
        "risk_policy": {"type": "buffer_divisor", "parameters": {"divisor": 4.0, "floor_usd": 200.0}, "label": "Buffer"},
    }
    return run, row


def _handoff(run, row, period="confirmation") -> dict[str, str]:
    with dashboard_app.app.test_request_context():
        url = dashboard_app._research_v2_simulator_url(run, row, period)
    parsed = urlparse(url)
    assert parsed.path == "/simulate"
    return {key: values[0] for key, values in parse_qs(parsed.query).items()}


def test_research_handoff_lands_on_simulate_and_carries_every_frozen_value() -> None:
    rulebook = PropRuleBook(
        "custom", "Custom 50K", 50_000.0, 3_500.0, 2_250.0, "eod", 50_500.0, 1_200.0, 3,
    )
    run, row = _row(
        rulebook, target_r=2.0, one_trade_per_session=True, fee_profile="prop_firm_standard", penalty_profile="heavy",
    )
    params = _handoff(run, row)

    assert params["setup"] == SETUP_ID and params["from_run"] == "RV2-abc123" and params["from_result"] == "res-1"
    assert params["mode"] == "prop" and params["direction"] == "reverse" and params["one_trade"] == "1"
    assert (params["balance"], params["target"], params["max_loss"]) == ("50000.0", "3500.0", "2250.0")
    assert params["trailing"] == "eod" and params["trail_lock"] == "50500.0"
    assert params["dll"] == "1200.0" and params["min_days"] == "3"
    assert params["rulebook"] == "custom"                                           # these values equal no template"    assert params["fee_profile"] == "prop_firm_standard" and params["penalty_profile"] == "heavy"
    assert params["target_r"] == "2.0" and params["starts"] == "all"
    assert params["risk_policy"] == "draft" and params["risk_type"] == "buffer_divisor"
    assert params["divisor"] == "4.0" and params["floor"] == "200.0"
    assert params["period"].startswith("2020-01-01..")                              # the confirmation window


def test_research_handoff_states_dll_off_and_no_trail_lock_explicitly() -> None:
    rulebook = PropRuleBook("custom", "Custom", 50_000.0, 3_000.0, 2_000.0, "eod", None, None, 0)
    run, row = _row(rulebook)
    row["direction"] = "original"
    params = _handoff(run, row, "discovery")

    assert params["dll"] == "off" and params["trail_lock"] == "none"               # absent is never ambiguous
    assert "one_trade" not in params and params["direction"] == "original"
    assert params["period"].endswith("2019-12-31")


def test_the_handoff_never_depends_on_a_mutable_preset() -> None:
    """A hand-off built from a run whose rulebook was a preset still lists every value, not just the preset id."""
    preset = PROP_RULEBOOK_PRESETS["custom_100k"]
    run, row = _row(preset)
    params = _handoff(run, row)

    assert (params["balance"], params["target"], params["max_loss"]) == ("100000.0", "6000.0", "3000.0")
    assert params["trailing"] == "eod" and params["trail_lock"] == "100000.0" and params["dll"] == "off"
    assert params["rulebook"] == "custom_100k"                                      # equal to a template: it is named, and still fully listed
