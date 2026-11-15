"""Canonical event extraction and strict next-minute windows; SELECT-only data access."""
from __future__ import annotations

from collections import Counter
from typing import Any, Callable
import hashlib
import math
import pandas as pd
import numpy as np

from src.market_data.instruments import get_instrument_spec
from src.replay.path import get_replay_session_boundary
from src.research.setup_definitions import build_match_query, MATCH_ORDER_SQL
from src.research.setup_matches import load_definition_or_raise
from .config import StudyRequest
from .inference import check_cancel

CHICAGO = "America/Chicago"


def utc(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError("Missing timestamp")
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def period_of(anchor: pd.Timestamp, config: StudyRequest) -> str:
    return "discovery" if anchor.tz_convert(CHICAGO).date().isoformat() <= config.discovery_end else "confirmation"


def week_of(day: Any) -> str:
    iso = pd.Timestamp(day).date().isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def extract_events(con, config: StudyRequest) -> list[dict[str, Any]]:
    """Membership uses only canonical point-in-time metadata, never bars or replay outcomes."""
    if config.setup_definition_id:
        definition = load_definition_or_raise(con, config.setup_definition_id)
        base, params = build_match_query(con, definition, read_only=True)
    else:
        base, params = "FROM setups_sequenced s", []
    events = con.execute(f"SELECT s.* {base} ORDER BY {MATCH_ORDER_SQL}", params).df().to_dict("records")
    if len({str(e["setup_id"]) for e in events}) != len(events):
        raise ValueError("Canonical opportunity identities are duplicated; verify source relations")
    selected = []
    for event in events:
        try:
            anchor = utc(event["order_creation_ts"])
            day = anchor.tz_convert(CHICAGO).date().isoformat()
            period = period_of(anchor, config)
        except (ValueError, TypeError):
            # Invalid timestamps remain visible as explicit exclusions, not silently dropped.
            selected.append(event)
            continue
        if (config.start and day < config.start) or (config.end and day > config.end):
            continue
        if config.period != "all" and period != config.period:
            continue
        selected.append(event)
    return selected


def load_bar_batches(con, events: list[dict[str, Any]], max_horizon: int,
                     cancel: Callable[[], bool] | None = None) -> dict[str, pd.DataFrame]:
    """Merge overlapping intervals, read per instrument/year in bounded batches (no N+1)."""
    intervals: dict[tuple[str,int], list[tuple[pd.Timestamp,pd.Timestamp]]] = {}
    for event in events:
        try:
            start = utc(event["order_creation_ts"])
            symbol = str(event["instrument"]).upper()
            get_instrument_spec(symbol)
        except (ValueError, TypeError):
            continue
        intervals.setdefault((symbol,start.year), []).append((start,start+pd.Timedelta(minutes=max_horizon)))
    frames: dict[str,list[pd.DataFrame]] = {}
    for (symbol,_), windows in sorted(intervals.items()):
        check_cancel(cancel)
        merged: list[list[pd.Timestamp]] = []
        for start,end in sorted(windows):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1],end)
            else:
                merged.append([start,end])
        for offset in range(0,len(merged),250):
            check_cancel(cancel)
            batch = merged[offset:offset+250]
            predicate = " OR ".join("(ts_event >= ? AND ts_event < ?)" for _ in batch)
            params = [symbol, *(v for interval in batch for v in interval)]
            # Contract is mandatory: never measure a stitched roll jump as market movement.
            frame = con.execute(f"SELECT ts_event, open, high, low, close, contract FROM bars_1m "
                                f"WHERE instrument = ? AND ({predicate}) ORDER BY ts_event", params).df()
            frames.setdefault(symbol,[]).append(frame)
    result = {}
    for symbol,parts in frames.items():
        frame = pd.concat(parts,ignore_index=True)
        frame["ts_event"] = pd.to_datetime(frame["ts_event"], utc=True)
        # Multiple observations at one timestamp are ambiguous; never silently deduplicate.
        frame = frame.set_index("ts_event").sort_index()
        result[symbol] = frame
    return result


def measure_event(event: dict[str,Any], bars: pd.DataFrame, horizon: int,
                  config: StudyRequest) -> tuple[dict[str,Any] | None,str | None]:
    try:
        anchor = utc(event["order_creation_ts"])
        confirmed = utc(event["confirm_ts"])+pd.Timedelta(minutes=1)
        if anchor != confirmed or anchor != anchor.floor("min"):
            return None,"invalid_confirmation_anchor"
        sign = {"buy": 1,"sell": -1}[str(event["side"]).lower()]
        spec = get_instrument_spec(str(event["instrument"]))
    except (ValueError,TypeError,KeyError):
        return None,"invalid_event_metadata"
    end = anchor+pd.Timedelta(minutes=horizon)
    if end > get_replay_session_boundary(anchor):
        return None,"session_boundary"
    split = pd.Timestamp(config.discovery_end, tz=CHICAGO)+pd.DateOffset(days=1)
    if period_of(anchor,config) == "discovery" and end > split.tz_convert("UTC"):
        return None,"period_boundary"
    if config.end and end > (pd.Timestamp(config.end,tz=CHICAGO)+pd.DateOffset(days=1)).tz_convert("UTC"):
        return None,"period_boundary"
    if bars.empty or anchor not in bars.index:
        return None,"missing_anchor"
    window = bars.iloc[bars.index.searchsorted(anchor, side="left"):bars.index.searchsorted(end, side="left")]
    if window.index.duplicated().any():
        return None,"duplicate_bars"
    expected = pd.date_range(anchor, periods=horizon, freq="min")
    if len(window) != horizon or not window.index.equals(expected):
        return None,"missing_future_bars"
    data = window[["open","high","low","close"]].to_numpy(dtype=float)
    if not np.all(np.isfinite(data)) or np.any(data <= 0):
        return None,"invalid_prices"
    if np.any(data[:,1] < data.max(axis=1)) or np.any(data[:,2] > data.min(axis=1)):
        return None,"invalid_ohlc"
    contract = event.get("instrument_contract")
    if not isinstance(contract,str) or not contract or not (window["contract"] == contract).all():
        return None,"contract_mismatch"
    entry = float(data[0,0])
    raw = float(data[-1,3]-entry)
    stop = event.get("structural_stop_price")
    try:
        risk = sign*(entry-float(stop))
        risk = risk if math.isfinite(risk) and risk > 0 and float(stop) > 0 else None
    except (TypeError,ValueError):
        risk = None
    favorable = data[:,1]-entry if sign == 1 else entry-data[:,2]
    adverse = entry-data[:,2] if sign == 1 else data[:,1]-entry
    mfe,mae = max(0,float(favorable.max())),max(0,float(adverse.max()))
    mfe_bar = int(np.argmax(favorable))+1 if mfe > 0 else None
    mae_bar = int(np.argmax(adverse))+1 if mae > 0 else None
    day = anchor.tz_convert(CHICAGO).date().isoformat()
    return {"setup_id": str(event["setup_id"]), "anchor_ts": anchor.isoformat(),
            "confirmation_ts": confirmed.isoformat(), "endpoint_ts": end.isoformat(),
            "session_date": str(event["session_date"])[:10], "day": day, "week": week_of(day),
            "year": anchor.tz_convert(CHICAGO).year, "period": period_of(anchor,config),
            "instrument": spec.symbol, "side": str(event["side"]).lower(),
            "entry_price": entry,
            "raw_change": raw,"signed_change": sign*raw,"risk_points": risk,
            "raw_ticks": raw/spec.tick_size, "return_ticks": sign*raw/spec.tick_size,
            "return_r": sign*raw/risk if risk else None, "raw_r": raw/risk if risk else None,
            "mfe_ticks": mfe/spec.tick_size,"mae_ticks": mae/spec.tick_size,
            "mfe_r": mfe/risk if risk else None,"mae_r": mae/risk if risk else None,
            "time_to_mfe_bar": mfe_bar,"time_to_mae_bar": mae_bar,
            "extreme_order": "ambiguous_same_bar" if mfe_bar == mae_bar and mfe_bar else "bar_precision_only",
            },None


def measure(con, config: StudyRequest, *, progress: Callable[[str,float],None] | None = None,
            cancel: Callable[[],bool] | None = None) -> dict[str,Any]:
    events = extract_events(con,config)
    if progress:
        progress("Loading canonical price intervals",5)
    bars = load_bar_batches(con,events,max(config.horizons),cancel)
    observations = {h: [] for h in config.horizons}
    exclusions = {h: Counter() for h in config.horizons}
    digest = hashlib.sha256()
    # Fingerprint all selected metadata, including excluded events; path fingerprint includes
    # OHLC and contract, not only endpoint/extrema. No raw bars are persisted in results.
    for event in events:
        digest.update(repr(sorted((k,str(v)) for k,v in event.items())).encode())
    for symbol,frame in sorted(bars.items()):
        digest.update(symbol.encode())
        digest.update(pd.util.hash_pandas_object(frame,index=True).values.tobytes())
    empty = pd.DataFrame()
    for i,event in enumerate(events):
        check_cancel(cancel)
        for h in config.horizons:
            observation,reason = measure_event(event,bars.get(str(event["instrument"]).upper(),empty),h,config)
            if reason:
                exclusions[h][reason] += 1
            else:
                observations[h].append(observation)
        if progress and i % 100 == 0:
            progress("Measuring completed signal windows",10+30*(i+1)/max(1,len(events)))
    return {"total_events": len(events),"observations": observations,
            "exclusions": {h:dict(counts) for h,counts in exclusions.items()},
            "data_fingerprint": digest.hexdigest(),
            "source_days": len({str(e["session_date"])[:10] for e in events})}
