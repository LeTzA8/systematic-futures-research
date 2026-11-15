"""A scenario's view of one shared :class:`~src.replay.managed_trades.ManagedReplaySource`, plus the NO_EXIT exposure audit.

The wrapper loads nothing: the canonical bars and setups are the study's single shared copy.  It only decides, per replay call,
which resolver (if any) the shared walker is given, and it records what the call produced.  ``S0`` passes no resolver, so the
authoritative replay runs untouched.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pandas as pd

from src.baseline.exit_diagnostic import outcome_diagnostics
from src.baseline.statistics import distribution
from src.replay.slippage import get_slippage_profile
from src.sensitivity.scenarios import Scenario

STALENESS_BUCKETS = (0, 1, 5, 15, 60)       # minutes between the last observed bar's end and the replay boundary
MINUTE = pd.Timedelta(minutes=1)


def no_exit_audit(source: Any, outcomes: Sequence[Any]) -> dict[str, Any]:
    """Describe what the NO_EXIT trades of one replay call look like against the bars; nothing here is booked.

    A NO_EXIT trade reached the replay boundary (16:00 CT) with neither stop nor target.  The account books it flat minus an
    entry-only fee and settles it at the ORDER time (the existing fallback): the position is treated as closed before it was even
    filled.  A responsible alternative would liquidate at the boundary, which needs an executable price and time.  This audit
    measures whether the bars supply them: how stale the last observed bar is, how many minutes are unobserved on the way, and
    where the last observed close sat relative to the fill (an unbooked mark, in R).
    """
    staleness: list[float] = []
    gaps_total = gapped = 0
    max_gap = 0
    marks: list[float] = []
    no_mark = 0
    for outcome in outcomes:
        if outcome.outcome != "NO_EXIT":
            continue
        records, start, boundary = source.replay_window(str(outcome.setup_id))
        window = records[start:]
        if not window:
            no_mark += 1
            continue
        last = window[-1]
        staleness.append(max(0.0, (boundary - (pd.Timestamp(last.ts_event) + MINUTE)).total_seconds() / 60.0))
        trade_gaps = 0
        for before, after in zip(window, window[1:]):
            missing = int((pd.Timestamp(after.ts_event) - pd.Timestamp(before.ts_event)) / MINUTE) - 1
            if missing > 0:
                trade_gaps += missing
                max_gap = max(max_gap, missing)
        gaps_total += trade_gaps
        gapped += trade_gaps > 0
        if outcome.fill_price is not None and outcome.risk_points:
            sign = 1 if str(outcome.side).lower() == "buy" else -1
            marks.append(sign * (float(last.close) - float(outcome.fill_price)) / float(outcome.risk_points))
    n = len(staleness)
    buckets = {f"<= {b} min": sum(1 for v in staleness if v <= b) for b in STALENESS_BUCKETS}
    buckets["> 60 min"] = sum(1 for v in staleness if v > STALENESS_BUCKETS[-1])
    return {
        "no_exit_trades": n + no_mark,
        "with_executable_mark": n,
        "without_any_bar_after_order": no_mark,
        "last_bar_staleness_minutes": {"buckets": buckets, "max": max(staleness) if staleness else None},
        "with_unobserved_minutes": gapped,
        "unobserved_minutes_total": gaps_total,
        "max_unobserved_minutes_in_one_run": max_gap,
        "unbooked_mark_r_before_costs": distribution(marks),
        "booked_by_the_account": "flat minus an entry-only fee, settled at the ORDER time (existing fallback; not an executable exit)",
    }


class ScenarioReplaySource:
    """One scenario's replay calls over the study's shared source; ``records`` keeps what each call produced."""

    def __init__(self, source: Any, scenario: Scenario) -> None:
        self._source = source
        self.scenario = scenario
        self.records: dict[tuple, dict[str, Any]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._source, name)

    def outcomes(self, **kwargs: Any) -> list[Any]:
        resolver = self.scenario.resolver()
        result = self._source.outcomes(**kwargs, ambiguity=resolver)
        layer = "gross" if get_slippage_profile(kwargs.get("slippage")).name == "zero" else "slipped"
        key = (kwargs["direction_mode"], kwargs["target_r"], kwargs["exit_management"])
        self.records.setdefault(key, {})[layer] = {
            "outcomes": outcome_diagnostics(result),
            "resolution": None if resolver is None else dict(sorted(resolver.counts.items())),
            "no_exit": no_exit_audit(self._source, result),
        }
        return result

    def layers(self, key: tuple) -> Mapping[str, Any]:
        layers = dict(self.records[key])
        layers.setdefault("slipped", layers["gross"])        # a zero-penalty slipped layer equals gross
        return layers
