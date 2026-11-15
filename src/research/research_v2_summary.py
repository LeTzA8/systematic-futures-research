"""Readable summaries of what a stored Research V2 run froze.

Everything here reads ONLY the run's stored configuration and metadata (or one result row's stored risk policy).  A value
the stored run does not carry is reported as not recorded; it is never filled in from today's defaults, because a run
page has to say what THAT run searched, however the defaults have changed since.  Nothing here reads the database, runs
a simulation or touches a run's identity.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from src.replay.slippage import SLIPPAGE_PROFILE_LABELS
from src.research.prop_simulator import TRAILING_EOD, TRAILING_REALIZED, TRAILING_STATIC
from src.research.risk_policies import TYPE_BUFFER, TYPE_FIXED

NOT_RECORDED = "Not recorded"
NOT_SEARCHED = "Not searched"

_DIRECTION_LABELS = {"original": "Original", "reverse": "Reverse"}
_TRAILING_LABELS = {TRAILING_STATIC: "static drawdown", TRAILING_EOD: "EOD trailing", TRAILING_REALIZED: "realised trailing"}


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _num(value: float) -> str:
    """``100.0`` -> ``100``, ``2.5`` -> ``2.5``, ``50000.0`` -> ``50,000``."""
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.2f}".rstrip("0").rstrip(".")


def _usd(value: Any) -> str:
    number = _number(value)
    return NOT_RECORDED if number is None else f"${_num(number)}"


def _usd_list(values: Any) -> list[str]:
    return [_usd(value) for value in values] if isinstance(values, Sequence) and not isinstance(values, str) else []


def _num_list(values: Any) -> list[str]:
    numbers = [_number(value) for value in values] if isinstance(values, Sequence) and not isinstance(values, str) else []
    return [_num(number) for number in numbers if number is not None]


def risk_search_summary(config: Mapping[str, Any] | None, metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The exact risk grid a run searched: fixed dollars, buffer divisors, buffer floors and the policy count."""
    grid = (config or {}).get("risk_grid")
    if not isinstance(grid, Mapping):
        return {"recorded": False}
    buffer = grid.get("buffer") if isinstance(grid.get("buffer"), Mapping) else {}
    fixed, divisors, floors = grid.get("fixed_usd") or [], buffer.get("divisors") or [], buffer.get("floors_usd") or []
    count = _number((metadata or {}).get("risk_policies"))
    if count is None:
        stored_policies = (config or {}).get("risk_policy_ids") or (config or {}).get("risk_policies")
        count = len(stored_policies) if isinstance(stored_policies, Sequence) and stored_policies else len(fixed) + len(divisors) * len(floors)
    return {
        "recorded": True,
        "fixed_usd": _usd_list(fixed),
        "divisors": _num_list(divisors),
        "floors_usd": _usd_list(floors),
        "policy_count": int(count),
    }


def _direction_text(directions: Any) -> str:
    if not isinstance(directions, Sequence) or isinstance(directions, str) or not directions:
        return NOT_RECORDED
    chosen = {str(item) for item in directions}
    if chosen == set(_DIRECTION_LABELS):
        return "Both"
    return _DIRECTION_LABELS.get(next(iter(chosen)), NOT_RECORDED) if len(chosen) == 1 else NOT_RECORDED


def _drawdown_text(rulebook: Mapping[str, Any]) -> str:
    mode = str(rulebook.get("trailing_mode") or "")
    text = _TRAILING_LABELS.get(mode)
    if text is None:
        return ""
    lock = _number(rulebook.get("trailing_lock_threshold_usd"))
    return f" ({text}{'' if lock is None else f', locks at ${_num(lock)}'})"


def _dll_text(rulebook: Mapping[str, Any]) -> str:
    if "daily_loss_limit_usd" not in rulebook:
        return NOT_RECORDED
    limit = _number(rulebook["daily_loss_limit_usd"])
    return "Off" if limit is None else f"On · ${_num(limit)} (session lockout)"


def _days_text(value: Any) -> str:
    days = _number(value)
    return NOT_RECORDED if days is None else f"{int(days)} day{'' if int(days) == 1 else 's'}"


def _period_text(config_periods: Any, side: str, metadata: Mapping[str, Any]) -> str:
    """The span a period actually covered (resolved when the run started), else the configured bounds."""
    resolved = (metadata.get("period") or {}).get(side) if isinstance(metadata.get("period"), Mapping) else None
    if isinstance(resolved, Mapping) and resolved.get("start") and resolved.get("end"):
        return f"{resolved['start']} → {resolved['end']}"
    if not isinstance(config_periods, Mapping):
        return NOT_RECORDED
    start, end = config_periods.get(f"{side}_start"), config_periods.get(f"{side}_end")
    return f"{start or 'start of data'} → {end or 'end of data'}"


def _penalty_text(name: Any) -> str:
    return NOT_RECORDED if not name else SLIPPAGE_PROFILE_LABELS.get(str(name), str(name))


def _on_off(value: Any) -> str:
    return NOT_RECORDED if not isinstance(value, bool) else ("On" if value else "Off")


def run_conditions_summary(config: Mapping[str, Any] | None, metadata: Mapping[str, Any] | None = None) -> list[dict[str, str]]:
    """The frozen context that decides how a run's numbers read, as ordered ``label`` / ``value`` pairs."""
    config, metadata = config or {}, metadata or {}
    rulebook = config.get("rulebook") if isinstance(config.get("rulebook"), Mapping) else {}
    trading = config.get("trading_policy") if isinstance(config.get("trading_policy"), Mapping) else {}
    screening = config.get("screening") if isinstance(config.get("screening"), Mapping) else {}
    target_r, support, starts = _number(config.get("target_r")), _number(config.get("min_support")), _number(screening.get("starts"))
    mll = _usd(rulebook.get("max_loss_usd"))
    rows = [
        ("Direction search", _direction_text(config.get("directions"))),
        ("Target R", NOT_RECORDED if target_r is None else f"+{_num(target_r)}R"),
        ("Prop rulebook", config.get("rulebook_display_name") or NOT_RECORDED),
        ("Starting balance", _usd(rulebook.get("starting_balance_usd"))),
        ("Profit target", _usd(rulebook.get("profit_target_usd"))),
        ("MLL / max loss", mll if mll == NOT_RECORDED else mll + _drawdown_text(rulebook)),
        ("DLL", _dll_text(rulebook)),
        ("Minimum trading days", _days_text(rulebook.get("minimum_trading_days"))),
        ("One trade per session", _on_off(trading.get("one_trade_per_session"))),
        ("Fee profile", config.get("fee_profile") or NOT_RECORDED),
        ("Penalty / slippage profile", _penalty_text(config.get("penalty_profile"))),
        ("Screening starts", NOT_RECORDED if starts is None else _num(starts)),
        ("Minimum support", NOT_RECORDED if support is None else f"{_num(support)} discovery opportunities"),
        ("Discovery period", _period_text(config.get("periods"), "discovery", metadata)),
        ("Confirmation period", _period_text(config.get("periods"), "confirmation", metadata)),
    ]
    return [{"label": label, "value": str(value)} for label, value in rows]


def frozen_run_summary(run: Mapping[str, Any]) -> dict[str, Any]:
    """Risk space + run conditions of one stored run (``research_v2_store.get_run``), from the run's own record."""
    config, metadata = run.get("config"), run.get("metadata")
    config = config if isinstance(config, Mapping) else None
    metadata = metadata if isinstance(metadata, Mapping) else {}
    return {"risk_search": risk_search_summary(config, metadata), "conditions": run_conditions_summary(config, metadata)}


def risk_policy_summary(policy: Mapping[str, Any] | None) -> dict[str, Any]:
    """The exact RiskPolicy one result used, e.g. ``Remaining Buffer / 3`` + ``Floor: $300``."""
    policy = policy if isinstance(policy, Mapping) else {}
    parameters = policy.get("parameters") if isinstance(policy.get("parameters"), Mapping) else {}
    if policy.get("type") == TYPE_FIXED and _number(parameters.get("risk_usd")) is not None:
        risk = _usd(parameters["risk_usd"])
        return {"title": "Fixed Dollar", "details": [f"Risk: {risk} per trade"], "formula": f"Every trade risks {risk}."}
    if policy.get("type") == TYPE_BUFFER and _number(parameters.get("divisor")) is not None and _number(parameters.get("floor_usd")) is not None:
        divisor, floor = _num(float(parameters["divisor"])), _usd(parameters["floor_usd"])
        return {
            "title": f"Remaining Buffer / {divisor}",
            "details": [f"Floor: {floor}"],
            "formula": f"Risk per trade = max(remaining MLL buffer / {divisor}, {floor}).",
        }
    return {"title": policy.get("label") or NOT_RECORDED, "details": [], "formula": ""}
