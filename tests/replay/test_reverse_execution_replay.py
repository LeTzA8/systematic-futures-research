"""Reverse execution-penalty replay: the existing reverse geometry composed with the existing slippage.

Prop Evaluation sizes and settles each trade from fee- and penalty-adjusted dollars, so a Reverse account needs
the same stored penalty outcomes Original has.  ``batch_run_slipped_fixed_r(direction_mode="reverse")`` produces
them with the authoritative engine and writes ONLY the additive ``reverse_slipped_fixed_r_results`` table.
Nothing here invents a reverse definition: every stored row must equal a direct ``replay_setup`` of
``build_reversed_trade_geometry`` under the same profile.
"""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from src.replay.fixed_r import FixedRPolicy, build_reversed_trade_geometry, replay_setup
from src.replay.path import BarRecord, ReplayConfig
from src.replay.results import (
    REVERSE_SLIPPED_TABLE,
    ReplayCancelledError,
    ReplayCoverageMissingError,
    batch_run_slipped_fixed_r,
    init_slipped_results_table,
    load_direction_slipped_results,
    load_reverse_slipped_results,
    load_slipped_results,
    save_reverse_results,
)

SESSION_OPEN = pd.Timestamp("2026-02-06 14:30:00+00:00")   # 08:30 Chicago, inside the replay window
PROFILES = ("light", "moderate", "heavy", "stress")


def _bars(rows):
    return [
        BarRecord(SESSION_OPEN + pd.Timedelta(minutes=i), o, h, l, c, 10.0)
        for i, (o, h, l, c) in enumerate(rows)
    ]


# setup -> bars.  The original LONG (entry 100, stop 99) wins at 102 on the 3rd bar; the mirrored SHORT
# (stop 101) is stopped out by the 2nd bar.  The second setup is the opposite way round.
SETUPS = {
    "S-LONG": dict(side="buy", instrument="NQ", entry_price=100.0, structural_stop_price=99.0,
                   bars=[(100.0, 100.5, 99.75, 100.25), (100.25, 101.25, 100.0, 101.0), (101.0, 102.5, 100.75, 102.0)]),
    "S-SHORT": dict(side="sell", instrument="ES", entry_price=5000.0, structural_stop_price=5001.0,
                    bars=[(5000.0, 5000.25, 4999.5, 4999.75), (4999.75, 5000.0, 4997.5, 4998.0), (4998.0, 4998.5, 4997.0, 4997.5)]),
}


@pytest.fixture
def replay_db():
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone='UTC'")
    setups, bars = [], []
    for k, (setup_id, spec) in enumerate(SETUPS.items()):
        order_ts = SESSION_OPEN + pd.Timedelta(days=k * 7)
        setups.append({
            "setup_id": setup_id, "session_date": order_ts.date(), "side": spec["side"], "instrument": spec["instrument"],
            "entry_price": spec["entry_price"], "structural_stop_price": spec["structural_stop_price"],
            "order_creation_ts": order_ts, "signal_ts": order_ts - pd.Timedelta(minutes=2),
        })
        for i, (o, h, l, c) in enumerate(spec["bars"]):
            bars.append({"instrument": spec["instrument"], "ts_event": order_ts + pd.Timedelta(minutes=i),
                         "open": o, "high": h, "low": l, "close": c, "volume": 10.0})
    con.register("_s", pd.DataFrame(setups))
    con.execute("CREATE TABLE setups AS SELECT * FROM _s")
    con.register("_b", pd.DataFrame(bars))
    con.execute("CREATE TABLE bars_1m AS SELECT * FROM _b")
    con.execute("CREATE VIEW bars_1s AS SELECT * FROM bars_1m WHERE false")
    yield con
    con.close()


def _setup_row(con, setup_id):
    return con.execute("SELECT * FROM setups WHERE setup_id = ?", [setup_id]).df().iloc[0]


def _bars_for(con, setup_id):
    row = _setup_row(con, setup_id)
    return [BarRecord(pd.Timestamp(t), o, h, l, c, v) for t, o, h, l, c, v in con.execute(
        "SELECT ts_event, open, high, low, close, volume FROM bars_1m WHERE instrument = ? ORDER BY ts_event",
        [row["instrument"]]).fetchall()]


def test_reverse_batch_equals_a_direct_replay_of_the_reversed_geometry_for_every_profile(replay_db):
    batch_run_slipped_fixed_r(replay_db, target_rs=(2.0,), slippage_profiles=PROFILES, direction_mode="reverse")
    stored = replay_db.execute(f"SELECT * FROM {REVERSE_SLIPPED_TABLE}").df()
    assert len(stored) == len(SETUPS) * len(PROFILES)
    for setup_id in SETUPS:
        setup = _setup_row(replay_db, setup_id)
        bars = [b for b in _bars_for(replay_db, setup_id) if b.ts_event >= pd.Timestamp(setup["order_creation_ts"])]
        for profile in PROFILES:
            direct = replay_setup(build_reversed_trade_geometry(setup), bars, FixedRPolicy(target_r=2.0, direction_mode="reverse"),
                                  ReplayConfig(), slippage=profile)
            row = stored[(stored["setup_id"] == setup_id) & (stored["slippage_profile"] == profile)].iloc[0]
            for column in ("side", "outcome", "fill_price", "exit_price", "structural_stop_price", "target_price",
                           "risk_ticks", "effective_target_r", "entry_slippage_ticks", "stop_slippage_ticks"):
                expected = getattr(direct, column)
                assert row[column] == expected or (pd.isna(row[column]) and expected is None), (setup_id, profile, column)


def test_reverse_geometry_is_the_authoritative_mirror_not_an_outcome_inversion(replay_db):
    batch_run_slipped_fixed_r(replay_db, target_rs=(2.0,), slippage_profiles=("light",), direction_mode="reverse")
    rows = replay_db.execute(f"SELECT * FROM {REVERSE_SLIPPED_TABLE} ORDER BY setup_id").df().set_index("setup_id")
    long_row, short_row = rows.loc["S-LONG"], rows.loc["S-SHORT"]
    assert long_row["side"] == "sell" and long_row["structural_stop_price"] == 101.0 and long_row["signal_entry_reference"] == 100.0
    assert short_row["side"] == "buy" and short_row["structural_stop_price"] == 4999.0
    assert long_row["outcome"] == "LOSS" and long_row["exit_reason"] == "STOP"           # the original winner is the reverse loser here
    assert short_row["outcome"] == "LOSS"


def test_original_batch_is_unchanged_and_never_writes_the_reverse_table(replay_db):
    init_slipped_results_table(replay_db)
    batch_run_slipped_fixed_r(replay_db, target_rs=(2.0,), slippage_profiles=("moderate",))
    original = replay_db.execute("SELECT * FROM slipped_fixed_r_results").df()
    assert set(original["side"]) == {"buy", "sell"} and len(original) == len(SETUPS)
    for setup_id, spec in SETUPS.items():
        assert original[original["setup_id"] == setup_id].iloc[0]["side"] == spec["side"]
    assert replay_db.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [REVERSE_SLIPPED_TABLE]).fetchone()[0] == 0


def test_reverse_batch_writes_only_its_own_table(replay_db):
    init_slipped_results_table(replay_db)
    before = {t: replay_db.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
              for t in ("setups", "bars_1m", "fixed_r_results", "slipped_fixed_r_results")}
    batch_run_slipped_fixed_r(replay_db, target_rs=(2.0,), slippage_profiles=("light", "moderate"), direction_mode="reverse")
    after = {t: replay_db.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in before}
    assert before == after
    assert replay_db.execute(f"SELECT count(*) FROM {REVERSE_SLIPPED_TABLE}").fetchone()[0] == 2 * len(SETUPS)


def test_rerunning_the_reverse_batch_upserts_instead_of_duplicating(replay_db):
    for _ in range(2):
        batch_run_slipped_fixed_r(replay_db, target_rs=(2.0,), slippage_profiles=("light",), direction_mode="reverse")
    assert replay_db.execute(f"SELECT count(*) FROM {REVERSE_SLIPPED_TABLE}").fetchone()[0] == len(SETUPS)


def test_loader_dispatch_never_substitutes_one_direction_for_the_other(replay_db):
    batch_run_slipped_fixed_r(replay_db, target_rs=(2.0,), slippage_profiles=("light",))                       # Original only
    original = load_direction_slipped_results(replay_db, direction_mode="original", target_r=2.0, slippage_profile="light")
    reverse = load_direction_slipped_results(replay_db, direction_mode="reverse", target_r=2.0, slippage_profile="light")
    assert len(original) == len(SETUPS) and reverse.empty                       # no reverse table yet: empty, not Original
    batch_run_slipped_fixed_r(replay_db, target_rs=(2.0,), slippage_profiles=("light",), direction_mode="reverse")
    reverse = load_direction_slipped_results(replay_db, direction_mode="reverse", target_r=2.0, slippage_profile="light")
    original = load_slipped_results(replay_db, target_r=2.0, slippage_profile="light")
    sides = {r.setup_id: r.side for r in original.itertuples()}
    assert {r.setup_id: r.side for r in reverse.itertuples()} == {k: ("sell" if v == "buy" else "buy") for k, v in sides.items()}
    with pytest.raises(ValueError, match="direction_mode"):
        load_direction_slipped_results(replay_db, direction_mode="inverse")


def test_zero_penalty_reverse_is_the_stored_reverse_outcome_itself(replay_db):
    outcome = replay_setup(build_reversed_trade_geometry(_setup_row(replay_db, "S-LONG")), _bars_for(replay_db, "S-LONG"),
                           FixedRPolicy(target_r=2.0, direction_mode="reverse"), ReplayConfig())
    save_reverse_results(replay_db, [outcome])
    zero = load_reverse_slipped_results(replay_db, target_r=2.0, slippage_profile="zero")
    assert list(zero["setup_id"]) == ["S-LONG"] and zero.iloc[0]["slippage_profile"] == "zero"
    assert zero.iloc[0]["outcome"] == outcome.outcome and zero.iloc[0]["side"] == "sell"
    assert load_reverse_slipped_results(replay_db, target_r=2.0, slippage_profile="ideal").shape[0] == 1


def test_a_cancelled_reverse_batch_persists_nothing(replay_db):
    with pytest.raises(ReplayCancelledError):
        batch_run_slipped_fixed_r(replay_db, target_rs=(2.0,), slippage_profiles=("light",), direction_mode="reverse",
                                  cancel_check=lambda: True)
    assert replay_db.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [REVERSE_SLIPPED_TABLE]).fetchone()[0] == 0


def test_progress_is_reported_and_an_invalid_direction_is_rejected(replay_db):
    seen = []
    batch_run_slipped_fixed_r(replay_db, target_rs=(2.0,), slippage_profiles=("light",), direction_mode="reverse",
                              progress_callback=lambda done, total: seen.append((done, total)))
    assert seen and seen[-1][0] == seen[-1][1] == len(SETUPS)
    with pytest.raises(ValueError, match="direction_mode"):
        batch_run_slipped_fixed_r(replay_db, target_rs=(2.0,), slippage_profiles=("light",), direction_mode="sideways")


def test_coverage_error_carries_the_remedy_in_its_payload():
    error = ReplayCoverageMissingError("nothing stored", table="reverse_slipped_fixed_r_results", direction_mode="reverse",
                                       target_r=2.0, profile="moderate", remedy="run the generator")
    payload = error.to_dict()
    assert payload["code"] == "replay_coverage_missing" and payload["table"] == "reverse_slipped_fixed_r_results"
    assert payload["error"].endswith("run the generator") and payload["profile"] == "moderate"
