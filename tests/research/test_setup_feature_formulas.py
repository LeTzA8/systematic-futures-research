"""Exact-answer tests for each setup feature (src.research.setup_features).

Every test builds a tiny synthetic traded-instrument frame and a canonical-style
setup dict whose entry/stop are derived from those bars, so the only thing under
test is the feature formula and its window/NULL/look-ahead policy.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from src.research.feature_schema import FEATURE_COLUMNS, TABLE_COLUMNS
from src.research.setup_features import SetupFeatures, compute_setup_features

NY = "America/New_York"
DAY = "2024-03-12"  # a normal Tuesday, EDT (UTC-4)


def ny(clock: str, day: str = DAY) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {clock}", tz=NY)


def flat_bars(day: str = DAY, price: float = 100.0, contract: str = "NQM4") -> pd.DataFrame:
    """Complete 1m frame 07:00-11:00 NY; every bar o=c=price, h=price+0.5, l=price-0.5."""
    index = pd.date_range(ny("07:00", day), ny("11:00", day), freq="min", inclusive="left")
    return pd.DataFrame(
        {"open": price, "high": price + 0.5, "low": price - 0.5, "close": price, "contract": contract},
        index=index,
    )


def set_bar(frame: pd.DataFrame, ts: pd.Timestamp, o: float, h: float, l: float, c: float) -> None:
    frame.loc[ts, ["open", "high", "low", "close"]] = [o, h, l, c]


def make_setup(
    bars: pd.DataFrame,
    *,
    side: str,
    signal: pd.Timestamp,
    confirm: pd.Timestamp,
    day: str = DAY,
    **overrides,
) -> dict:
    """Canonical-style setup: entry is the confirming bar's close, the stop is the extreme of the signal window."""
    window = bars.loc[signal:confirm]
    stop = float(window["low"].min() if side == "buy" else window["high"].max())
    setup = {
        "setup_id": "TEST-0001",
        "session_date": date.fromisoformat(day),
        "side": side,
        "instrument": "NQ",
        "instrument_contract": "NQM4",
        "signal_ts": signal.tz_convert("UTC"),
        "confirm_ts": confirm.tz_convert("UTC"),
        "order_creation_ts": (confirm + pd.Timedelta(minutes=1)).tz_convert("UTC"),
        "entry_price": float(bars.at[confirm, "close"]),
        "structural_stop_price": stop,
    }
    setup.update(overrides)
    return setup


def compute(setup: dict, bars: pd.DataFrame):
    return compute_setup_features(setup, bars)


def long_setup(bars: pd.DataFrame | None = None):
    """A long whose confirming bar is 09:40 (order at 09:41)."""
    bars = flat_bars() if bars is None else bars
    set_bar(bars, ny("09:40"), 100.0, 100.5, 98.0, 99.75)
    return bars, make_setup(bars, side="buy", signal=ny("09:40"), confirm=ny("09:40"))


# ---------------------------------------------------------------------------
# Schema / risk_ticks passthrough
# ---------------------------------------------------------------------------


def test_feature_table_does_not_duplicate_canonical_fields():
    for canonical in ("risk_ticks", "instrument", "side"):
        assert canonical not in TABLE_COLUMNS
        assert canonical not in SetupFeatures.__dataclass_fields__
    assert TABLE_COLUMNS[:2] == ("setup_id", "feature_version")
    assert FEATURE_COLUMNS == ("minutes_since_open", "return_30m", "range_60m_ticks")


def test_valid_setup_has_no_validation_issues():
    bars, setup = long_setup()
    assert compute(setup, bars).issues == []


# ---------------------------------------------------------------------------
# Timing checks
# ---------------------------------------------------------------------------


def test_order_not_one_minute_after_confirmation_is_reported():
    bars, setup = long_setup()
    setup["order_creation_ts"] = setup["order_creation_ts"] + pd.Timedelta(minutes=1)
    assert "order_creation_not_confirm_plus_1m" in [c for c, _ in compute(setup, bars).issues]


def test_confirmation_before_signal_is_reported():
    bars, setup = long_setup()
    setup["signal_ts"] = setup["confirm_ts"] + pd.Timedelta(minutes=1)
    assert "timing_order_invalid" in [c for c, _ in compute(setup, bars).issues]


def test_contract_mismatch_is_reported():
    bars, setup = long_setup()
    setup["instrument_contract"] = "NQH4"
    assert "contract_mismatch" in [c for c, _ in compute(setup, bars).issues]


# ---------------------------------------------------------------------------
# minutes_since_open (timezone-aware, DST-safe)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("order_clock, expected", [("09:31", 1), ("09:45", 15), ("10:00", 30), ("10:14", 44), ("11:00", 90)])
def test_minutes_since_open(order_clock, expected):
    bars = flat_bars()
    order = ny(order_clock)
    confirm = order - pd.Timedelta(minutes=1)
    set_bar(bars, confirm, 100.0, 100.5, 98.0, 99.75)
    setup = make_setup(bars, side="buy", signal=confirm, confirm=confirm)
    assert compute(setup, bars).features.minutes_since_open == expected


@pytest.mark.parametrize(
    "day, utc_clock",
    [
        ("2024-03-08", "14:45"),  # Friday before spring-forward: EST, 09:45 NY = 14:45 UTC
        ("2024-03-11", "13:45"),  # Monday after spring-forward: EDT, 09:45 NY = 13:45 UTC
        ("2024-11-01", "13:45"),  # Friday before fall-back: EDT
        ("2024-11-04", "14:45"),  # Monday after fall-back: EST
    ],
)
def test_minutes_since_open_across_dst(day, utc_clock):
    bars = flat_bars(day=day)
    order = pd.Timestamp(f"{day} {utc_clock}", tz="UTC")
    confirm = order - pd.Timedelta(minutes=1)
    set_bar(bars, confirm.tz_convert(NY), 100.0, 100.5, 98.0, 99.75)
    setup = make_setup(bars, side="buy", signal=confirm, confirm=confirm, day=day)
    result = compute(setup, bars)
    # A naive "09:30 == 14:30 UTC" assumption would give 15 or 75 minutes on half of these.
    assert result.features.minutes_since_open == 15
    assert result.issues == []


# ---------------------------------------------------------------------------
# return_30m
# ---------------------------------------------------------------------------


def test_return_30m_first_open_to_last_close():
    bars, setup = long_setup()  # order at 09:41 -> window [09:11, 09:41)
    bars.at[ny("09:11"), "open"] = 100.0
    bars.at[ny("09:40"), "close"] = 99.75
    set_bar(bars, ny("09:10"), 50.0, 50.0, 50.0, 50.0)  # just outside the window
    result = compute(setup, bars)
    assert result.features.return_30m == pytest.approx(99.75 / 100.0 - 1.0)


def test_return_30m_excludes_bar_starting_at_order_creation():
    bars, setup = long_setup()
    before = compute(setup, bars).features.return_30m
    set_bar(bars, ny("09:41"), 100.0, 500.0, 1.0, 400.0)  # the bar that starts at T
    assert compute(setup, bars).features.return_30m == before


def test_return_30m_incomplete_window_is_null_not_forward_filled():
    bars, setup = long_setup()
    bars = bars.drop(ny("09:25"))
    result = compute(setup, bars)
    assert result.features.return_30m is None
    assert result.null_reasons["return_30m"] == "incomplete_30m_window"


def test_return_30m_contract_change_in_window_is_null():
    bars, setup = long_setup()
    bars.loc[bars.index < ny("09:20"), "contract"] = "NQH4"
    result = compute(setup, bars)
    assert result.features.return_30m is None
    assert result.null_reasons["return_30m"] == "contract_change_in_window"


# ---------------------------------------------------------------------------
# range_60m_ticks
# ---------------------------------------------------------------------------


def test_range_60m_ticks_max_high_min_low():
    bars, setup = long_setup()  # window [08:41, 09:41)
    set_bar(bars, ny("08:41"), 100.0, 103.0, 100.0, 100.0)  # window high 103.0
    set_bar(bars, ny("09:00"), 100.0, 100.0, 96.5, 100.0)  # window low 96.5
    set_bar(bars, ny("08:40"), 100.0, 110.0, 90.0, 100.0)  # just outside the window
    assert compute(setup, bars).features.range_60m_ticks == 26  # (103.0 - 96.5) / 0.25


def test_range_60m_excludes_bar_starting_at_order_creation():
    bars, setup = long_setup()
    before = compute(setup, bars).features.range_60m_ticks
    set_bar(bars, ny("09:41"), 100.0, 500.0, 1.0, 100.0)
    assert compute(setup, bars).features.range_60m_ticks == before


def test_range_60m_incomplete_window_is_null():
    bars, setup = long_setup()
    bars = bars.drop(ny("08:45"))
    result = compute(setup, bars)
    assert result.features.range_60m_ticks is None
    assert result.null_reasons["range_60m_ticks"] == "incomplete_60m_window"
    assert result.features.return_30m is not None  # the 30m window is unaffected


# ---------------------------------------------------------------------------
# Look-ahead: nothing at or after order_creation_ts may change any feature
# ---------------------------------------------------------------------------


def test_features_invariant_to_all_bars_at_or_after_order_creation():
    bars, setup = long_setup()
    order = pd.Timestamp(setup["order_creation_ts"])
    baseline = compute(setup, bars)
    rng = np.random.default_rng(7)
    future = bars.index >= order
    noise = rng.integers(-400, 400, size=(int(future.sum()), 1)) * 0.25
    bars.loc[future, ["open", "high", "low", "close"]] = 100.0 + noise + np.array([0.0, 50.0, -50.0, 0.0])
    perturbed = compute(setup, bars)
    assert perturbed.features == baseline.features
    assert baseline.max_bar_ts_used < order
    assert not [c for c, _ in baseline.issues if c == "lookahead_bar_used"]
