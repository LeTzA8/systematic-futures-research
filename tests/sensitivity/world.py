"""Controlled synthetic worlds: scripted OHLC for designated setups, in an in-memory DuckDB, shaped like the real pipeline's.

Nothing here touches the project's database or data directory.  Each :class:`Script` is ONE setup together with the exact one-
minute bars that follow its order time (the first bar's open is the entry reference and the fill), so every expected outcome in
a test can be derived by hand from the bars and the rules.

Geometry for the standard ES scripts (tick 0.25, $12.50 per tick, $50 per point)::

    long, entry 5000, structural stop 4990 -> R = 10 points = 40 ticks   (one contract risks $500)
    gross   : stop 4990, +2R 5020, +3R 5030, BE arm (2.25R) 5022.5
    moderate: fill 5000.5 (2 adverse entry ticks), R = 42 ticks, +3R = 5032, stop fills 2 ticks worse (4989.5)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import pandas as pd

from tests.combination_fixtures import NY, build_combination_db

FEATURES = dict(minutes_since_open=5, return_30m=0.0, range_60m_ticks=80)

# one bar per day outside every replay window: gives the 30-day calendar its market-data coverage
FILLER_START, FILLER_END = "2015-12-01", "2016-12-31"


@dataclass(frozen=True)
class Script:
    """A setup and the bars that follow its order time: (open, high, low, close) rows, one per minute."""

    setup_id: str
    session: str                                   # 'YYYY-MM-DD' (a weekday)
    bars: Sequence[tuple[float, float, float, float] | None]
    side: str = "buy"
    instrument: str = "ES"
    risk_ticks: int = 40
    minute: int = 1                                # minutes after 09:30 New York

    @property
    def order_ts(self) -> pd.Timestamp:
        return (pd.Timestamp(self.session).tz_localize(NY) + pd.Timedelta(hours=9, minutes=30 + self.minute)).tz_convert("UTC")


def win(entry: float = 5000.0, *, up: float = 33.0) -> tuple[float, float, float, float]:
    """One bar that rallies cleanly through the +3R target (and the +2R target) without touching the stop."""
    return (entry, entry + up, entry + 1.0, entry + up - 1.0)


def quiet(n: int, *, base: float = 5000.0) -> list[tuple[float, float, float, float]]:
    """``n`` bars that stay between the stop and every target (nothing resolves, nothing is ambiguous)."""
    return [(base + 2.0, base + 6.0, base + 1.0, base + 4.0)] * n


AMBIGUOUS_BAR = (5000.0, 5033.0, 4989.0, 5005.0)    # touches the stop (4990 / 4989.5) AND every target in one minute


def build_market(scripts: Sequence[Script], *, filler: tuple[str, str] | None = None):
    """In-memory DuckDB holding only the market layer of ``scripts``: setups with geometry, their bars, and calendar coverage."""
    from src.research_db import create_setups_sequenced_view

    rows = pd.DataFrame.from_records([{
        "setup_id": s.setup_id, "session_date": pd.Timestamp(s.session).date(), "order_creation_ts": s.order_ts,
        "instrument": s.instrument, "side": s.side, "risk_ticks": s.risk_ticks, "outcome": "WIN", "has_features": True, **FEATURES} for s in scripts])
    con = build_combination_db(rows, target_rs=(2.0,))
    con.execute("DELETE FROM fixed_r_results")
    con.execute("DROP VIEW bars_1m")
    bar_rows = []
    for s in scripts:
        for k, row in enumerate(s.bars):
            if row is None:                         # a missing minute: the feed has a hole here
                continue
            o, h, l, c = row
            bar_rows.append({"instrument": s.instrument, "ts_event": s.order_ts + pd.Timedelta(minutes=k),
                             "open": float(o), "high": float(h), "low": float(l), "close": float(c), "volume": 100.0})
    first, last = filler or (FILLER_START, FILLER_END)
    filler = pd.date_range(f"{first} 23:00:00+00", f"{last} 23:00:00+00", freq="D")
    bar_rows += [{"instrument": "NQ", "ts_event": ts, "open": 15000.0, "high": 15001.0, "low": 14999.0, "close": 15000.0,
                  "volume": 1.0} for ts in filler]
    bars = pd.DataFrame.from_records(bar_rows)
    con.register("_bars", bars)
    con.execute("CREATE TABLE bars_1m AS SELECT * FROM _bars")
    con.unregister("_bars")

    con.execute("ALTER TABLE setups ADD COLUMN entry_price DOUBLE")
    con.execute("ALTER TABLE setups ADD COLUMN structural_stop_price DOUBLE")
    con.execute("UPDATE setups SET entry_price = b.open FROM bars_1m b "
                "WHERE b.instrument = setups.instrument AND b.ts_event = setups.order_creation_ts")
    con.execute("UPDATE setups SET structural_stop_price = CASE WHEN side = 'buy' THEN entry_price - risk_ticks * 0.25 "
                "ELSE entry_price + risk_ticks * 0.25 END")
    con.execute("ALTER TABLE setups ADD COLUMN structural_stop_ticks INTEGER")
    con.execute("UPDATE setups SET structural_stop_ticks = risk_ticks")
    con.execute("ALTER TABLE setups ADD COLUMN confirm_ts TIMESTAMPTZ")
    con.execute("UPDATE setups SET confirm_ts = order_creation_ts - INTERVAL 1 MINUTE")
    create_setups_sequenced_view(con)
    return con


def build_controlled_world(scripts: Sequence[Script]) -> dict:
    """In-memory research world for ``scripts`` plus the saved SetupDefinition / Research run an Automation source needs."""
    from src.research.setup_definitions import Predicate, SetupDefinition, init_setup_definition_tables, save_setup_definition
    from tests.automation.conftest import BUFFER_3, FIXED_300, RESEARCH_RUN_ID, seed_research_run

    con = build_market(scripts)
    init_setup_definition_tables(con)
    es_setups = save_setup_definition(
        con, SetupDefinition.build(name="ES setups", predicates=[Predicate("instrument", "=", "ES")]))
    entries = [
        {"result_id": "RR-ES-ORIG-BUF3", "setup_id": es_setups.id, "label": "ES setups", "direction": "original",
         "risk": BUFFER_3, "pareto": True, "d_pass": 50.0},
        {"result_id": "RR-ES-REV-BUF3", "setup_id": es_setups.id, "label": "ES setups", "direction": "reverse",
         "risk": BUFFER_3, "pareto": True, "d_pass": 40.0},
        {"result_id": "RR-ES-ORIG-F300", "setup_id": es_setups.id, "label": "ES setups", "direction": "original",
         "risk": FIXED_300, "pareto": False, "d_pass": 30.0},
    ]
    seed_research_run(con, RESEARCH_RUN_ID, entries, period={
        "discovery": {"start": None, "end": "2016-02-29"}, "confirmation": {"start": "2016-03-01", "end": None}})
    return {"con": con, "es": es_setups.id, "run_id": RESEARCH_RUN_ID, "scripts": list(scripts)}


def freeze_source(world: dict, direction: str = "original", *, risk=None, periods=None, trials: int = 10, seed: int | None = None,
                  target: float = 3.0, strategies=None):
    """Run + save an Automation result for exactly the stored Managed 3R policy, and return its Sensitivity request."""
    from src.automation import store
    from src.automation.config import parse_automation_config
    from src.automation.engine import run_automation
    from src.baseline.config import DEFAULT_SEED, digest
    from src.baseline.engine import resolve_source, source_contract
    from src.sensitivity.engine import SensitivityRequest
    from tests.automation.conftest import BUFFER_3, candidate, payload

    data = payload([candidate(world["es"], direction, risk or BUFFER_3)], targets=(target,),
                   strategies=strategies or {"be_then_trail": {"be_arm_rs": [2.25], "trail_arm_rs": [2.5], "trail_modes": ["r_distance"], "trail_distance_rs": [0.75]}},
                   dlls_usd=[None], one_trade_per_session=[False], min_trading_days=[3])
    data["periods"] = periods or {"discovery_start": "2016-01-06", "discovery_end": "2016-02-04",
                                  "confirmation_start": "2016-03-07", "confirmation_end": "2016-04-05"}
    result = run_automation(world["con"], parse_automation_config(data))
    store.save_run(world["con"], result, runtime_seconds=0, replace=True)
    run, row, _ = resolve_source(world["con"], result.run_id, result.rows[0]["result_id"])
    return SensitivityRequest(result.run_id, row["result_id"], digest(source_contract(run, row)), trials=trials,
                              **({} if seed is None else {"seed": seed})), row
