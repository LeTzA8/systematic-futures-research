"""The bundled example signal turns synthetic one-minute bars into canonical setups the replay layer accepts."""

import pandas as pd
import pytest

from src.replay.fixed_r import FixedRPolicy, replay_setup
from src.replay.path import BarRecord
from src.signals import CANONICAL_SETUP_COLUMNS, export_canonical_setups, generate_example_setups
from src.signals.example import MIN_RANGE_TICKS

START = pd.Timestamp("2024-03-04 14:30:00", tz="UTC")   # 09:30 New York


def make_frame(rows, instrument="ES"):
    index = pd.DatetimeIndex([START + pd.Timedelta(minutes=i) for i in range(len(rows))], name="ts_event")
    frame = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=index)
    frame["volume"] = 1.0
    frame["symbol"] = f"{instrument}H4"
    return frame


QUIET = (5000.00, 5000.50, 4999.50, 5000.25)
UP_BAR = (5000.00, 5005.00, 5000.00, 5004.75)       # 20 ticks, closes up
DOWN_BAR = (5004.75, 5005.00, 5000.00, 5000.25)     # 20 ticks, closes down


def test_a_wide_up_bar_creates_a_buy_one_minute_later_with_the_stop_at_the_bar_low():
    frame = make_frame([QUIET, UP_BAR, QUIET, QUIET])
    setups, report = generate_example_setups({"ES": frame})
    assert report == {"accepted_setups": 1}
    (setup,) = setups
    assert setup.side == "buy" and setup.instrument == "ES"
    assert setup.signal_ts == setup.confirm_ts == START + pd.Timedelta(minutes=1)
    assert setup.order_creation_ts == setup.confirm_ts + pd.Timedelta(minutes=1)
    assert (setup.entry_price, setup.structural_stop_price) == (5004.75, 5000.00)
    assert setup.risk_ticks == 19 and setup.risk_points == 4.75


def test_a_wide_down_bar_creates_a_sell_with_the_stop_at_the_bar_high():
    setups, _ = generate_example_setups({"ES": make_frame([DOWN_BAR, QUIET])})
    (setup,) = setups
    assert setup.side == "sell" and setup.structural_stop_price == 5005.00


def test_narrow_bars_create_nothing_and_the_threshold_is_in_ticks():
    narrow = (5000.00, 5000.00 + (MIN_RANGE_TICKS - 1) * 0.25, 5000.00, 5001.00)
    exact = (5000.00, 5000.00 + MIN_RANGE_TICKS * 0.25, 5000.00, 5001.00)
    assert generate_example_setups({"ES": make_frame([narrow])})[0] == []
    assert len(generate_example_setups({"ES": make_frame([exact])})[0]) == 1


def test_at_most_one_setup_per_instrument_per_hour():
    frame = make_frame([UP_BAR, QUIET, DOWN_BAR] + [QUIET] * 57 + [UP_BAR])
    setups, _ = generate_example_setups({"ES": frame})
    assert [s.side for s in setups] == ["buy", "buy"]
    assert setups[1].signal_ts - setups[0].signal_ts == pd.Timedelta(minutes=60)


def test_prices_off_the_tick_grid_are_rejected_not_rounded():
    off_grid = (5000.00, 5005.10, 5000.00, 5004.75)
    with pytest.raises(ValueError, match="not aligned to tick size"):
        generate_example_setups({"ES": make_frame([off_grid])})


def test_the_table_has_exactly_the_canonical_columns_and_round_trips_through_parquet(tmp_path):
    setups, _ = generate_example_setups({"ES": make_frame([UP_BAR]), "NQ": make_frame([DOWN_BAR], "NQ")})
    path = export_canonical_setups(setups, tmp_path / "setups" / "canonical_setups.parquet")
    table = pd.read_parquet(path)
    assert list(table.columns) == CANONICAL_SETUP_COLUMNS
    assert sorted(table["instrument"]) == ["ES", "NQ"]


def test_a_generated_setup_replays_to_a_target_win():
    fill_bar = (5004.00, 5006.00, 5003.00, 5005.00)         # trades through the 5004.75 entry
    run_bar = (5005.00, 5030.00, 5004.00, 5029.00)          # reaches the +1R target
    frame = make_frame([QUIET, UP_BAR, fill_bar, run_bar])
    (setup,) = generate_example_setups({"ES": frame})[0]
    bars = [
        BarRecord(ts_event=ts, open=r.open, high=r.high, low=r.low, close=r.close, volume=r.volume)
        for ts, r in frame.loc[setup.order_creation_ts:].iterrows()
    ]
    result = replay_setup(setup.to_dict(), bars, FixedRPolicy(target_r=1.0))
    assert result.outcome == "WIN"
