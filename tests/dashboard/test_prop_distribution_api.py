"""Prop Evaluation result payload: every account path, the ending-balance distribution and the DLL lockout diagnostics.

Runs on the synthetic research database through the generic ``POST /api/simulations`` route (and the candidate
adapter, which must carry the same data).  No path is sampled: the chart payload holds all of them.
"""

from __future__ import annotations

import json
from urllib.parse import urlencode

import numpy as np
import pytest

from src.research.prop_simulator import PROP_SIMULATOR_VERSION
from tests.dashboard.test_setup_simulation_api import (  # noqa: F401  (the `sim` fixture is reused as-is)
    _json,
    current_id,
    sim,
    simulate,
    zero_penalty,
)

# A $100 daily limit is reached by any losing trade (the risk budget is at least $300), so lockouts certainly occur.
TIGHT_DLL = {"rulebook_id": "custom_50k", "daily_loss_limit_usd": 100}


def prop(sim, **extra):
    return _json(simulate(sim, mode="prop", **{**zero_penalty(), **extra}))


def prop_current(sim, **extra):
    """The Current setup matches every opportunity (several per session), so a lockout has trades to refuse."""
    return prop(sim, setup_definition_id=current_id(), **extra)


@pytest.fixture
def locked(sim):
    data = prop_current(sim, rulebook=TIGHT_DLL)
    assert data["summary"]["dll"]["paths_with_lockout"] > 0, "the fixture must exercise the lockout"
    assert data["summary"]["dll"]["opportunities_skipped"] > 0, "...and the refusal of later opportunities"
    return data


# ---------------------------------------------------------------------------
# All paths, all terminal balances
# ---------------------------------------------------------------------------


def test_the_payload_holds_every_path_curve_with_no_sampling(sim):
    data = prop(sim)
    paths, ap = data["paths"], data["account_paths"]
    n = len(paths)
    assert n == data["selected_start_count"] == data["eligible_start_count"] > 0             # default: ALL eligible starts
    assert ap["path_count"] == n and ap["path_ids"] == [p["path_id"] for p in paths]
    assert len(ap["row_offsets"]) == n + 1 and ap["row_offsets"][-1] == len(ap["x"]) == len(ap["y"])
    assert ap["window_days"] == 30 and ap["format"] == "step_points_csr_v2"
    assert len(ap["end_x"]) == n
    for i, row in enumerate(paths):
        lo, hi = ap["row_offsets"][i], ap["row_offsets"][i + 1]
        xs, ys = ap["x"][lo:hi], ap["y"][lo:hi]
        assert hi - lo >= 2 and xs == sorted(xs) and 0 <= xs[0] and xs[-1] <= 30
        assert (xs[0], ys[0]) == (0, 50_000.0) and ys[-1] == row["terminal_balance"]
        assert xs[-1] == ap["end_x"][i]
        if row["outcome"] == "EXPIRED":
            assert xs[-1] == 30.0
        else:
            assert xs[-1] < 30.0 and row["outcome_day"] - 1 <= xs[-1] < row["outcome_day"]       # ends on its outcome day


def test_every_terminal_balance_is_in_the_distribution_and_the_histogram_total_equals_n(sim):
    data = prop(sim)
    summary, paths = data["summary"], data["paths"]
    dist = summary["terminal_balance_distribution"]
    balances = np.array([p["terminal_balance"] for p in paths])
    assert dist["stats"]["n"] == dist["histogram"]["n"] == len(paths) == summary["evaluations"]
    assert sum(b["count"] for b in dist["histogram"]["bins"]) == len(paths)
    assert dist["stats"]["mean"] == pytest.approx(balances.mean(), abs=0.01)
    assert dist["stats"]["median"] == pytest.approx(float(np.median(balances)), abs=0.01)
    assert dist["stats"]["std"] == pytest.approx(balances.std(), abs=0.01)                    # population std (ddof = 0)
    assert dist["stats"]["min"] == balances.min() and dist["stats"]["max"] == balances.max()
    # outcome grouping partitions the histogram exactly and agrees with the outcome counts
    for outcome, count in summary["counts"].items():
        assert sum(b["groups"][outcome] for b in dist["histogram"]["bins"]) == count
    for b in dist["histogram"]["bins"]:
        assert sum(b["groups"].values()) == b["count"]
    assert sum(summary["counts"].values()) == len(paths)


def test_zero_trade_and_expired_paths_stay_in_the_ending_balance_population(sim):
    data = prop(sim, period={"start": None, "end": None})
    paths = data["paths"]
    zero = [p for p in paths if p["trades_taken"] + p["trades_skipped"] == 0]
    assert zero and all(p["terminal_balance"] == 50_000.0 and p["outcome"] == "EXPIRED" for p in zero)
    assert data["summary"]["terminal_balance_distribution"]["histogram"]["n"] == len(paths)   # nothing is excluded


def test_histogram_metadata_documents_the_binning_and_the_fitted_normal_is_only_a_reference(sim):
    dist = prop(sim)["summary"]["terminal_balance_distribution"]
    hist = dist["histogram"]
    assert hist["method"] in {"freedman_diaconis", "scott", "single_value"} and hist["bin_count"] == len(hist["bins"]) >= 1
    assert hist["bin_width"] > 0 and isinstance(hist["capped"], bool)
    assert "Freedman-Diaconis" in dist["definitions"] and "ddof = 0" in dist["definitions"]
    fit = hist["fitted_normal"]
    if fit is not None:
        assert fit["label"] == "Fitted normal reference" and (fit["mean"], fit["std"]) == (dist["stats"]["mean"], dist["stats"]["std"])
        assert len(fit["expected_counts"]) == hist["bin_count"] and "does not imply" in fit["note"]
    text = json.dumps(dist).lower()
    assert "normally distributed" not in text.replace("does not imply the data are normally distributed", "")


def test_percentile_bands_and_reference_lines_come_from_the_backend(sim):
    data = prop(sim)
    bands = data["account_paths"]["percentile_bands"]
    assert bands["x"] == list(range(31)) and all(len(v) == 31 for v in bands["values"].values())
    assert bands["values"]["p50"][0] == 50_000.0
    final = [p["terminal_balance"] for p in data["paths"]]
    assert bands["values"]["p50"][-1] == pytest.approx(float(np.median(final)), abs=0.01)
    assert data["account_paths"]["reference_lines"] == {
        "starting_balance_usd": 50_000.0, "profit_target_balance_usd": 53_000.0,
        "initial_failure_threshold_usd": 48_000.0, "trailing_lock_threshold_usd": 50_000.0,
    }


def test_path_rows_and_curves_are_not_recomputed_between_requests(sim):
    first, second = prop(sim), prop(sim)
    assert first["account_paths"] == second["account_paths"] and first["paths"] == second["paths"]


def test_without_paths_the_chart_payload_is_omitted_but_the_summary_keeps_the_distribution(sim):
    data = prop(sim, include_paths=False)
    assert data["paths"] == [] and data["account_paths"] is None
    assert data["summary"]["terminal_balance_distribution"]["histogram"]["n"] == data["summary"]["evaluations"]


def test_payload_size_is_compact_and_reported(sim):
    data = prop(sim)
    ap = data["account_paths"]
    size = len(json.dumps(ap, separators=(",", ":")))
    # CSR step points: bytes grow with settled trades, not with paths x days.
    assert size / len(ap["x"]) < 40
    assert len(ap["x"]) < sum(p["trades_settled"] + 2 for p in data["paths"]) + len(data["paths"])


def test_the_candidate_adapter_carries_the_same_chart_payload(sim):
    served = _json(sim["client"].get(f"{sim['candidate_api']}/prop-paths?{urlencode({'penalty_profile': 'zero'})}"))
    assert served["account_paths"]["path_count"] == len(served["paths"]) == served["summary"]["evaluations"]
    assert served["summary"]["terminal_balance_distribution"]["stats"]["n"] == len(served["paths"])


def test_strategy_results_carry_no_prop_account_data(sim):
    data = _json(simulate(sim, mode="strategy", **zero_penalty()))
    assert "account_paths" not in data and "terminal_balance_distribution" not in json.dumps(data["summary"])


# ---------------------------------------------------------------------------
# Daily loss limit: a lockout, never a failure
# ---------------------------------------------------------------------------


def test_a_daily_loss_limit_never_fails_an_account_and_never_appears_as_a_failure_reason(locked):
    summary, paths = locked["summary"], locked["paths"]
    assert set(summary["failure_reasons"]) <= {"MLL"}
    assert {p["failure_reason"] for p in paths} <= {None, "MLL"}
    assert all(p["failure_reason"] is None for p in paths if p["outcome"] != "FAILED")
    assert sum(summary["counts"].values()) == len(paths) == summary["evaluations"]


def test_dll_counters_agree_across_rows_summary_and_layers(locked):
    summary, paths = locked["summary"], locked["paths"]
    dll = summary["dll"]
    per_path = [p["dll_lockouts"] for p in paths]
    assert dll["enabled"] is True and dll["limit_usd"] == 100
    assert dll["total_lockouts"] == sum(per_path) > 0
    assert dll["paths_with_lockout"] == sum(1 for v in per_path if v) and dll["max_lockouts_per_path"] == max(per_path)
    assert dll["mean_lockouts_per_path"] == pytest.approx(np.mean(per_path), abs=1e-4)
    assert dll["median_lockouts_per_path"] == float(np.median(per_path))
    skipped = sum(p["skipped_dll_lockout"] for p in paths)
    assert dll["opportunities_skipped"] == skipped == summary["trade_layers"]["skipped_dll_lockout"]
    assert locked["layers"]["per_evaluation_totals"]["skipped_dll_lockout"] == skipped
    assert dll["pct_paths_with_lockout"] == pytest.approx(dll["paths_with_lockout"] / len(paths) * 100, abs=0.01)
    assert 0 <= dll["sessions_losing_opportunities"] <= dll["total_lockouts"]


def test_the_lockout_changes_only_dll_affected_paths(sim, locked):
    off = prop_current(sim)                                            # Custom 50K has no daily loss limit
    assert off["summary"]["dll"]["enabled"] is False and off["summary"]["dll"]["total_lockouts"] == 0
    assert off["summary"]["trade_layers"]["skipped_dll_lockout"] == 0
    by_start = {p["start_date"]: p for p in off["paths"]}
    keys = ("outcome", "terminal_balance", "trades_taken", "trades_settled", "outcome_day", "max_drawdown_usd")
    untouched = [p for p in locked["paths"] if p["dll_lockouts"] == 0]
    assert untouched                                                   # windows that never reached the limit are identical
    for row in untouched:
        before = by_start[row["start_date"]]
        assert {k: row[k] for k in keys} == {k: before[k] for k in keys}


def test_path_detail_exposes_the_lockout_and_the_skipped_opportunities(sim, locked):
    row = next(p for p in locked["paths"] if p["skipped_dll_lockout"] > 0)
    detail = prop_current(sim, rulebook=TIGHT_DLL, detail_start_date=row["start_date"])["detail"]
    assert detail["dll_lockouts"] == row["dll_lockouts"] == len(detail["dll_lockout_dates"]) > 0
    statuses = [t["status"] for t in detail["trades"]]
    assert statuses.count("SKIPPED_DLL_LOCKOUT") == row["skipped_dll_lockout"] == detail["skipped_dll_lockout"]
    assert any(t["dll_locked"] for t in detail["trades"] if t["status"] == "SETTLED")
    skipped = [t for t in detail["trades"] if t["status"] == "SKIPPED_DLL_LOCKOUT"]
    assert all(t["contracts"] == 0 and t["net_pnl_usd"] is None and t["state_after"] == "ACTIVE" for t in skipped)
    assert detail["curve"][0][1] == 50_000.0 and detail["curve"][-1][1] == row["terminal_balance"]


def test_prop_identity_carries_the_account_rules_version_and_strategy_identity_does_not(sim):
    prop_run = prop(sim)["simulation"]
    strategy_run = _json(simulate(sim, mode="strategy", **zero_penalty()))["simulation"]
    assert prop_run["config"]["prop_simulator_version"] == PROP_SIMULATOR_VERSION
    assert "prop_simulator_version" not in strategy_run["config"]
    assert prop(sim, rulebook=TIGHT_DLL)["simulation"]["simulation_id"] != prop_run["simulation_id"]


def test_the_candidate_adapter_applies_the_same_lockout(sim):
    query = urlencode({"penalty_profile": "zero", "daily_loss_limit_usd": "100"})
    served = _json(sim["client"].get(f"{sim['candidate_api']}/prop-paths?{query}"))
    assert served["summary"]["dll"]["enabled"] is True and served["summary"]["dll"]["paths_with_lockout"] > 0
    assert set(served["summary"]["failure_reasons"]) <= {"MLL"}
