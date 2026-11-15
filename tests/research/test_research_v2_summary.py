"""What a Research V2 run page says about a stored run: the exact risk grid it searched and the conditions it ran under.

The summaries are built from the run's own frozen record only.  A value the record does not carry is "Not recorded"; it is
never read from today's defaults, so an old run keeps meaning what it meant when it ran.
"""

from __future__ import annotations

import pytest

from src.research import research_v2_config as config_module
from src.research.research_v2_config import ResearchV2Config, parse_config
from src.research.research_v2_summary import (
    NOT_RECORDED,
    frozen_run_summary,
    risk_policy_summary,
    risk_search_summary,
    run_conditions_summary,
)
from tests.research_v2_run_fixtures import build_run

CUSTOM_PAYLOAD = {
    "target_r": 3.0,
    "directions": ["reverse"],
    "min_support": 120,
    "screening_starts": 40,
    "risk": {"fixed": [150, 250, 1250], "buffer": {"divisors": [2.5, 4], "floors": [0, 275]}},
    "rulebook": {
        "rulebook_id": "custom", "display_name": "Custom 100K · Modified", "starting_balance_usd": 100000, "profit_target_usd": 6500,
        "max_loss_usd": 3500, "trailing_mode": "realized", "trailing_lock_threshold_usd": 101000, "daily_loss_limit_usd": 1800,
        "minimum_trading_days": 5,
    },
    "one_trade_per_session": True,
    "fee_profile": "retail_standard",
    "penalty_profile": "heavy",
    "discovery_end": "2021-06-30",
}


def run_of(config: ResearchV2Config, **kwargs) -> dict:
    """The run record a page is built from (``research_v2_store.get_run`` shape): stored config + stored metadata."""
    result = build_run(config, run_id="RV2-test", **kwargs)
    return {"config": result.metadata["config"], "metadata": result.metadata}


def conditions(summary: dict) -> dict[str, str]:
    return {row["label"]: row["value"] for row in summary["conditions"]}


def test_the_default_risk_grid_is_summarised_exactly():
    summary = frozen_run_summary(run_of(ResearchV2Config()))["risk_search"]
    assert summary == {
        "recorded": True,
        "fixed_usd": ["$100", "$200", "$300", "$400", "$500"],
        "divisors": ["2", "3", "4", "5", "6"],
        "floors_usd": ["$100", "$200", "$300", "$400"],
        "policy_count": 25,
    }


def test_a_custom_risk_grid_shows_the_frozen_custom_values_and_their_policy_count():
    summary = frozen_run_summary(run_of(parse_config(CUSTOM_PAYLOAD)))["risk_search"]
    assert summary == {
        "recorded": True,
        "fixed_usd": ["$150", "$250", "$1,250"],
        "divisors": ["2.5", "4"],
        "floors_usd": ["$0", "$275"],
        "policy_count": 7,                                  # 3 fixed + 2 divisors x 2 floors
    }


def test_a_fixed_only_grid_lists_no_buffer_values():
    config = parse_config({**CUSTOM_PAYLOAD, "risk": {"fixed": [200], "buffer": {"divisors": [], "floors": []}}})
    summary = frozen_run_summary(run_of(config))["risk_search"]
    assert summary["fixed_usd"] == ["$200"] and summary["divisors"] == [] and summary["floors_usd"] == [] and summary["policy_count"] == 1


def test_run_conditions_use_the_frozen_configuration_not_the_defaults():
    summary = conditions(frozen_run_summary(run_of(parse_config(CUSTOM_PAYLOAD))))
    assert summary == {
        "Direction search": "Reverse",
        "Target R": "+3R",
        "Prop rulebook": "Custom 100K · Modified",
        "Starting balance": "$100,000",
        "Profit target": "$6,500",
        "MLL / max loss": "$3,500 (realised trailing, locks at $101,000)",
        "DLL": "On · $1,800 (session lockout)",
        "Minimum trading days": "5 days",
        "One trade per session": "On",
        "Fee profile": "retail_standard",
        "Penalty / slippage profile": "Heavy 4t",
        "Screening starts": "40",
        "Minimum support": "120 discovery opportunities",
        "Discovery period": "2012-01-04 → 2021-06-30",
        "Confirmation period": "2021-07-01 → 2025-05-30",
    }


def test_default_run_conditions_read_like_the_default_account():
    summary = conditions(frozen_run_summary(run_of(ResearchV2Config())))
    assert summary["Direction search"] == "Both" and summary["Target R"] == "+2R"
    assert summary["Prop rulebook"] == "Custom 50K" and summary["Starting balance"] == "$50,000" and summary["Profit target"] == "$3,000"
    assert summary["MLL / max loss"] == "$2,000 (EOD trailing, locks at $50,000)"
    assert summary["DLL"] == "Off" and summary["Minimum trading days"] == "0 days" and summary["One trade per session"] == "Off"
    assert summary["Penalty / slippage profile"] == "Moderate 2t" and summary["Screening starts"] == "100"
    assert summary["Minimum support"] == "250 discovery opportunities"


def test_the_summary_follows_the_stored_record_when_todays_defaults_change(monkeypatch):
    run = run_of(ResearchV2Config())                          # stored while the defaults were the specified grid
    monkeypatch.setattr(config_module, "DEFAULT_FIXED_RISK_USD", (111.0, 222.0))
    monkeypatch.setattr(config_module, "DEFAULT_BUFFER_DIVISORS", (7.0,))
    monkeypatch.setattr(config_module, "DEFAULT_BUFFER_FLOORS_USD", (999.0,))
    monkeypatch.setattr(config_module, "DEFAULT_TARGET_R", 9.0)
    assert len(ResearchV2Config().policies()) == 3            # the "current" default grid really did change
    summary = frozen_run_summary(run)
    assert summary["risk_search"]["fixed_usd"] == ["$100", "$200", "$300", "$400", "$500"]
    assert summary["risk_search"]["policy_count"] == 25
    assert conditions(summary)["Target R"] == "+2R"


@pytest.mark.parametrize("missing", ["risk_grid", "rulebook", "trading_policy", "periods", "screening", "fee_profile", "penalty_profile"])
def test_an_old_record_without_a_field_says_not_recorded_and_never_substitutes_a_default(missing):
    def strip(config: dict) -> None:
        config.pop(missing)
        if missing == "rulebook":
            config.pop("rulebook_display_name")

    def strip_metadata(metadata: dict) -> None:
        metadata.pop("period")
        metadata.pop("risk_policies")

    summary = frozen_run_summary(run_of(ResearchV2Config(), edit_config=strip, edit_metadata=strip_metadata))
    if missing == "risk_grid":
        assert summary["risk_search"] == {"recorded": False}
    shown = conditions(summary)
    expected_gaps = {
        "risk_grid": [],
        "rulebook": ["Prop rulebook", "Starting balance", "Profit target", "MLL / max loss", "DLL", "Minimum trading days"],
        "trading_policy": ["One trade per session"],
        "periods": ["Discovery period", "Confirmation period"],
        "screening": ["Screening starts"],
        "fee_profile": ["Fee profile"],
        "penalty_profile": ["Penalty / slippage profile"],
    }[missing]
    assert expected_gaps == [label for label, value in shown.items() if value == NOT_RECORDED]


def test_a_run_with_no_stored_configuration_reports_every_condition_as_not_recorded():
    summary = frozen_run_summary({"config": None, "metadata": None})
    assert summary["risk_search"] == {"recorded": False}
    assert len(summary["conditions"]) == 15 and {row["value"] for row in summary["conditions"]} == {NOT_RECORDED}
    assert run_conditions_summary(None) == summary["conditions"] and risk_search_summary(None) == {"recorded": False}


def test_the_policy_count_comes_from_the_stored_record_before_it_is_derived_from_the_grid():
    config = ResearchV2Config().display()
    assert risk_search_summary(config, {"risk_policies": 7})["policy_count"] == 7
    assert risk_search_summary(config, {})["policy_count"] == 25                     # stored canonical policy ids
    config.pop("risk_policy_ids"), config.pop("risk_policies")
    assert risk_search_summary(config, {})["policy_count"] == 25                     # 5 fixed + 5 divisors x 4 floors


def test_the_exact_candidate_risk_policy_is_described_separately_from_the_grid():
    buffer = risk_policy_summary({"type": "buffer_divisor", "parameters": {"divisor": 3.0, "floor_usd": 300.0}, "label": "ignored"})
    assert buffer == {"title": "Remaining Buffer / 3", "details": ["Floor: $300"], "formula": "Risk per trade = max(remaining MLL buffer / 3, $300)."}
    fixed = risk_policy_summary({"type": "fixed", "parameters": {"risk_usd": 200.0}, "label": "ignored"})
    assert fixed["title"] == "Fixed Dollar" and fixed["details"] == ["Risk: $200 per trade"]
    fractional = risk_policy_summary({"type": "buffer_divisor", "parameters": {"divisor": 2.5, "floor_usd": 1250.0}})
    assert fractional["title"] == "Remaining Buffer / 2.5" and fractional["details"] == ["Floor: $1,250"]
    unknown = risk_policy_summary({"type": "future_policy", "parameters": {}, "label": "Future policy 7"})
    assert unknown == {"title": "Future policy 7", "details": [], "formula": ""}
    assert risk_policy_summary(None)["title"] == NOT_RECORDED
