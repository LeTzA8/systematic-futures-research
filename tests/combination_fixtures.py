"""Combination-search test fixtures: a synthetic research population in DuckDB.

Registered for every test directory via ``pytest_plugins`` in the root conftest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

NY = "America/New_York"

SYNTHETIC_FEATURES = ("minutes_since_open", "return_30m", "range_60m_ticks")


def synthetic_combination_rows(seed: int = 7, start: str = "2016-01-04", end: str = "2019-12-31") -> pd.DataFrame:
    """One row per synthetic setup: canonical columns, feature values and a +2R outcome.

    Includes NULL features and setups lacking a feature row.  Win probability rises with
    the risk distance so rankings are not pure noise.
    """
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, end)
    sessions = np.sort(rng.choice(len(days), size=int(len(days) * 0.5), replace=False))

    def missing(p: float) -> bool:
        return bool(rng.random() < p)

    records = []
    for day_index in sessions:
        session = days[day_index]
        minutes = np.sort(rng.choice(np.arange(1, 45), size=int(rng.integers(1, 5)), replace=False))
        for k, minute in enumerate(minutes):
            side = str(rng.choice(["buy", "sell"]))
            risk_ticks = int(2 + rng.geometric(0.08))
            ny = pd.Timestamp(session.date()).tz_localize(NY) + pd.Timedelta(hours=9, minutes=30 + int(minute))
            p_win = 0.25 + min(risk_ticks, 24) * 0.01 + (0.03 if side == "sell" else 0.0)
            u = rng.random()
            if u < 0.003:
                outcome = "INVALID_AT_ENTRY"
            elif u < 0.008:
                outcome = "NO_EXIT"
            elif u < 0.045:
                outcome = "AMBIGUOUS"
            else:
                outcome = "WIN" if rng.random() < p_win else "LOSS"
            records.append({
                "setup_id": f"SYN-{session:%Y%m%d}-{k + 1:02d}",
                "session_date": session.date(),
                "order_creation_ts": ny.tz_convert("UTC"),
                "instrument": str(rng.choice(["NQ", "ES"], p=[0.64, 0.36])),
                "side": side,
                "risk_ticks": risk_ticks,
                "outcome": outcome,
                "has_features": not missing(0.01),
                "minutes_since_open": int(minute),
                "return_30m": None if missing(0.02) else float(rng.normal(0.0, 0.0015)),
                "range_60m_ticks": None if missing(0.02) else int(5 + rng.geometric(0.02)),
            })
    return pd.DataFrame.from_records(records)


def build_combination_db(rows: pd.DataFrame, target_rs=(2.0,), con=None):
    """DuckDB with a setups table, setups_sequenced view, fixed_r_results and setup_features.

    In-memory unless ``con`` is given. Bar views are tripwires that raise if read.
    """
    import duckdb

    from src.research.feature_schema import FEATURE_VERSION, TABLE_COLUMNS, init_setup_features_table
    from src.research_db import create_setups_sequenced_view
    from src.replay.fixed_r import FixedROutcome
    from src.replay.results import init_results_table, save_results

    con = con or duckdb.connect(":memory:")
    con.execute("SET TimeZone='UTC'")
    setup_cols = ["setup_id", "session_date", "order_creation_ts", "instrument", "side", "risk_ticks"]
    frame = rows[setup_cols].assign(signal_ts=rows["order_creation_ts"] - pd.Timedelta(minutes=1))
    con.register("_setups", frame)
    con.execute("CREATE TABLE setups AS SELECT * FROM _setups")
    con.unregister("_setups")
    create_setups_sequenced_view(con)
    con.execute("CREATE VIEW bars_1m AS SELECT error('bars_1m read') AS x")
    con.execute("CREATE VIEW bars_1s AS SELECT error('bars_1s read') AS x")

    init_results_table(con)
    for target_r in target_rs:
        outcomes = []
        for r in rows.itertuples(index=False):
            ts = pd.Timestamp(r.order_creation_ts)
            outcomes.append(FixedROutcome(
                setup_id=r.setup_id, policy_name="FixedR", target_r=float(target_r), execution_model_version="v1",
                resolution="1m", side=r.side, instrument=r.instrument, signal_entry_reference=100.0,
                order_creation_ts=ts, fill_time=ts, fill_price=100.0, structural_stop_price=95.0,
                risk_points=r.risk_ticks * 0.25, risk_ticks=int(r.risk_ticks),
                target_distance_ticks=int(round(target_r * r.risk_ticks)),
                effective_target_r=None if r.outcome == "INVALID_AT_ENTRY" else float(target_r),
                target_price=110.0, outcome=r.outcome, exit_time=ts + pd.Timedelta(minutes=5), exit_price=None,
                exit_reason=r.outcome, bars_examined=5,
            ))
        save_results(con, outcomes)

    init_setup_features_table(con)
    featured = rows[rows["has_features"]]
    features = pd.DataFrame(
        {"setup_id": featured["setup_id"], "feature_version": FEATURE_VERSION,
         **{name: featured[name] for name in SYNTHETIC_FEATURES}},
        columns=list(TABLE_COLUMNS),
    )
    con.register("_features", features)
    con.execute("INSERT INTO setup_features SELECT * FROM _features")
    con.unregister("_features")
    return con


@pytest.fixture
def combination_rows() -> pd.DataFrame:
    return synthetic_combination_rows()


@pytest.fixture
def combination_db_builder():
    """The raw builder, for tests that need a file database: builder(rows, con=...)."""
    return build_combination_db


@pytest.fixture
def combination_db():
    """Factory: combination_db(rows, target_rs=(2.0,)) -> DuckDB connection (closed after the test)."""
    opened = []

    def _build(rows: pd.DataFrame, target_rs=(2.0,)):
        con = build_combination_db(rows, target_rs)
        opened.append(con)
        return con

    yield _build
    for con in opened:
        con.close()


def prepare_simulation_db(con) -> None:
    """Give a combination database what a simulation needs: exit prices and market-data coverage.

    Same preparation the dashboard simulation tests apply (dollar P&L needs exit prices, the 30-day window
    calendar needs bar coverage, the shipped schema carries ``structural_stop_ticks`` and ``confirm_ts``).
    """
    from src.research_db import create_setups_sequenced_view

    con.execute("UPDATE fixed_r_results SET exit_price = CASE outcome WHEN 'WIN' THEN 110.0 WHEN 'LOSS' THEN 95.0 END")
    con.execute("DROP VIEW bars_1m")
    con.execute(
        "CREATE TABLE bars_1m AS SELECT gs AS ts_event FROM "
        "generate_series(TIMESTAMPTZ '2012-01-01 23:00:00+00', TIMESTAMPTZ '2022-12-31 23:00:00+00', INTERVAL 1 DAY) AS t(gs)"
    )
    con.execute("ALTER TABLE setups ADD COLUMN structural_stop_ticks INTEGER")
    con.execute("UPDATE setups SET structural_stop_ticks = risk_ticks")
    con.execute("ALTER TABLE setups ADD COLUMN confirm_ts TIMESTAMPTZ")
    con.execute("UPDATE setups SET confirm_ts = order_creation_ts - INTERVAL 1 MINUTE")
    create_setups_sequenced_view(con)


def add_original_penalty_results(con, profile: str = "moderate", target_r: float = 2.0) -> None:
    """Stored Original execution-penalty rows for the synthetic population (the gross rows relabelled)."""
    from src.replay.results import init_slipped_results_table

    init_slipped_results_table(con)
    con.execute(
        """
        INSERT INTO slipped_fixed_r_results (
            setup_id, policy_name, target_r, slippage_profile, execution_model_version, resolution, side, instrument,
            signal_entry_reference, order_creation_ts, fill_time, fill_price, raw_fill_price, structural_stop_price,
            stop_trigger_price, target_trigger_price, risk_points, risk_ticks, target_distance_ticks, effective_target_r,
            target_price, outcome, exit_time, exit_price, exit_reason, bars_examined)
        SELECT setup_id, policy_name, target_r, ?, execution_model_version, resolution, side, instrument,
               signal_entry_reference, order_creation_ts, fill_time, fill_price, fill_price, structural_stop_price,
               structural_stop_price, target_price, risk_points, risk_ticks, target_distance_ticks, effective_target_r,
               target_price, outcome, exit_time, exit_price, exit_reason, bars_examined
        FROM fixed_r_results WHERE abs(target_r - ?) < 0.0001
        """,
        [profile, target_r],
    )


_REVERSE_OUTCOME = {"WIN": "LOSS", "LOSS": "WIN"}


def add_reverse_results(con, *, profiles=("moderate",), mirror: str = "invert", target_r: float = 2.0, flip_setups=()) -> None:
    """Reversed Fixed-R outcomes for the synthetic population, in the real tables' schema.

    The synthetic originals trade entry 100 / stop 95 / target 110 on the stored side.  The mirror is the
    authoritative geometry: opposite side, same entry reference, stop reflected to 105, target 90.

    ``mirror="invert"``  a reversed trade wins exactly when the original lost (and vice versa);
    ``mirror="twin"``    a reversed trade has the original's outcome and the same P&L per contract -- an exact
                         economic twin, so Original and Reverse accounts must be identical;
    ``flip_setups``      setup IDs whose reversed outcome is inverted relative to the chosen mirror.

    Non-zero ``profiles`` also fill ``reverse_slipped_fixed_r_results`` (entry 2 ticks adverse for the
    "moderate" profile, otherwise 1), so a penalised Reverse account has stored dollars.
    """
    from src.replay.fixed_r import FixedROutcome
    from src.replay.results import save_reverse_results, save_reverse_slipped_results

    rows = con.execute(
        "SELECT f.setup_id, f.side, f.instrument, f.order_creation_ts, f.outcome, f.exit_time, f.risk_ticks, "
        "f.target_distance_ticks, f.effective_target_r FROM fixed_r_results f "
        "WHERE abs(f.target_r - ?) < 0.0001 ORDER BY f.setup_id", [target_r]).fetchall()
    flip = set(flip_setups)

    def reverse_outcome(setup_id: str, outcome: str) -> str:
        inverted = _REVERSE_OUTCOME.get(outcome, outcome)
        twin = outcome
        chosen = inverted if mirror == "invert" else twin
        if setup_id in flip:
            chosen = _REVERSE_OUTCOME.get(chosen, chosen)
        return chosen

    def build(profile: str | None) -> list:
        ticks = 0 if profile is None else (2 if profile == "moderate" else 1)
        out = []
        for setup_id, side, inst, ts, outcome, exit_time, risk_ticks, target_ticks, eff in rows:
            reverse_side = "sell" if side == "buy" else "buy"
            fill = 100.0 + (ticks * 0.25 if reverse_side == "buy" else -ticks * 0.25)
            new_outcome = reverse_outcome(setup_id, outcome)
            exit_price = None
            if new_outcome in ("WIN", "LOSS"):
                # sell: target below, stop above; buy: target above, stop below.
                win_price, loss_price = (90.0, 105.0) if reverse_side == "sell" else (110.0, 95.0)
                exit_price = win_price if new_outcome == "WIN" else loss_price
                if mirror == "twin":
                    # Equal P&L per contract to the original.  The synthetic originals exit at 110 (WIN) / 95
                    # (LOSS) whatever the side, so an original sell "wins" -10 points; the twin reproduces
                    # exactly the original's points on the reversed side.
                    original_exit = 110.0 if new_outcome == "WIN" else 95.0
                    pts = original_exit - 100.0 if side == "buy" else 100.0 - original_exit
                    exit_price = fill + pts if reverse_side == "buy" else fill - pts
            out.append(FixedROutcome(
                setup_id=setup_id, policy_name="FixedR", target_r=float(target_r), execution_model_version="v1",
                resolution="1m", side=reverse_side, instrument=inst, signal_entry_reference=100.0,
                order_creation_ts=pd.Timestamp(ts), fill_time=pd.Timestamp(ts), fill_price=fill,
                structural_stop_price=105.0 if reverse_side == "sell" else 95.0, risk_points=risk_ticks * 0.25,
                risk_ticks=int(risk_ticks), target_distance_ticks=target_ticks, effective_target_r=eff,
                target_price=90.0 if reverse_side == "sell" else 110.0, outcome=new_outcome,
                exit_time=exit_time, exit_price=exit_price, exit_reason=new_outcome, bars_examined=5,
                slippage_profile_name=profile,
            ))
        return out

    save_reverse_results(con, build(None))
    for profile in profiles:
        save_reverse_slipped_results(con, build(profile))


_PARITY_COUNTS = ("total", "wins", "losses", "ambiguous", "no_exit", "invalid_at_entry", "no_data", "decided")


def assert_matches_explorer(con, plan, conjunction, period: str) -> dict:
    """Engine statistics for one rule == Results Explorer statistics for the same filters + period.

    Returns both sides for reporting.
    """
    from src.research.combination_matrix import evaluation_set
    from src.research.combination_search import count_conjunctions, period_filters, population_metrics
    from src.replay.slicing import slice_population

    rows = {"discovery": plan.split.discovery, "confirmation": plan.split.confirmation,
            "all": np.ones(len(plan.population), dtype=bool)}[period]
    data = evaluation_set(plan.population, plan.matrix, rows, period)
    engine = {k: v[0] for k, v in population_metrics(count_conjunctions(data, [conjunction]), len(data)).items()}

    specs = [plan.predicates[j].spec() for j in conjunction]
    extra = period_filters(plan.split.discovery_end, plan.split.confirmation_start)[period]
    explorer = slice_population(con, plan.config.target_r, specs + extra)["filtered"]
    period_total = slice_population(con, plan.config.target_r, extra)["filtered"]["total"]

    label = " AND ".join(plan.predicates[j].label for j in conjunction) + f" [{period}]"
    for key in _PARITY_COUNTS:
        assert int(engine[key]) == explorer[key], (label, key)
    if explorer["decided"]:
        assert engine["win_rate"] == explorer["win_rate"], label
        assert engine["net_r"] == pytest.approx(explorer["net_r"], rel=1e-12, abs=1e-12), label
        assert engine["expectancy_r"] == pytest.approx(explorer["expectancy_r"], rel=1e-12, abs=1e-12), label
        ci = explorer["win_rate_ci_95"]
        assert (round(engine["wilson_low"] * 100, 2), round(engine["wilson_high"] * 100, 2)) == (ci["low"], ci["high"])
    else:
        assert np.isnan(engine["win_rate"]) and explorer["win_rate"] is None
    if explorer["total"]:
        assert engine["decided_pct"] == pytest.approx(explorer["decided_pct"], rel=1e-12)
    assert engine["retained_pct"] == pytest.approx(explorer["total"] / period_total * 100.0, rel=1e-12)
    return {"label": label, "engine": engine, "explorer": explorer}


@pytest.fixture
def explorer_parity():
    return assert_matches_explorer


@pytest.fixture
def no_replay(monkeypatch):
    """Replay entry points raise: the combination engine must never call them."""
    install_no_replay(monkeypatch)


def install_no_replay(monkeypatch) -> None:
    """The body of :func:`no_replay`, callable with any ``MonkeyPatch`` (module-scoped fixtures build their own)."""
    import src.replay.fixed_r as fixed_r
    import src.replay.results as results

    def _no_replay(*args, **kwargs):
        raise AssertionError("combination search must never invoke the replay engine")

    for module, name in ((results, "run_fixed_r_all_setups"), (results, "replay_fixed_r_setup"),
                         (results, "replay_setup"), (results, "iterate_bars"), (fixed_r, "replay_setup")):
        monkeypatch.setattr(module, name, _no_replay)
