"""Managed replays generated on demand from the canonical one-minute bars.

Fixed-target outcomes are stored (``fixed_r_results`` and its penalty / reverse siblings).  Managed outcomes are not: the
parameter space (strategy x target x arm points x trail distances x direction x penalty) is far too large to store for every
setup, and every outcome is a pure function of a setup's own bars.  So a managed replay is *generated* here, for exactly the
setups a caller asks about, by the one shared replay state machine (:func:`src.replay.fixed_r.replay_setup`).  Nothing is
persisted and the canonical bars and stored results are never touched.

A :class:`ManagedReplaySource` loads the requested setups and their bar slices once; ``outcomes`` can then be called for many
(direction, target, exit management, penalty) combinations without touching the database again.  The grouping and slicing
mirror ``run_fixed_r_all_setups`` (bars from the group's first order time to the replay boundary, each setup replayed forward
from its own order time), so a fixed-target replay generated here equals the stored one.

Only complete one-minute history exists for the whole research period, so managed replays are one-minute only: requesting
another resolution is an explicit error, never a silent fallback.
"""

from __future__ import annotations

import bisect
import itertools
from typing import Any, Mapping, Optional, Sequence
import uuid

import duckdb
import pandas as pd

from src.replay.exit_management import ExitManagement
from src.replay.fixed_r import FixedROutcome, FixedRPolicy, build_reversed_trade_geometry, replay_setup
from src.replay.path import BarRecord, ReplayConfig, get_replay_session_boundary
from src.replay.slippage import get_slippage_profile

MANAGED_RESOLUTION = "1m"
SUPPORTED_EXECUTION_MODEL = "v1"

# What the managed replay needs from the canonical ``setups`` relation.
_REQUIRED_SETUP_COLUMNS = (
    "setup_id", "session_date", "instrument", "order_creation_ts", "side", "entry_price", "structural_stop_price",
)


class ManagedReplayUnavailable(ValueError):
    """A managed replay cannot be generated for the request (explicit; never replaced by another configuration)."""


def require_managed_resolution(resolution: str, execution_model_version: str = SUPPORTED_EXECUTION_MODEL) -> None:
    """Raise unless the request is one the managed replay can honour exactly."""
    if str(resolution).strip().lower() != MANAGED_RESOLUTION:
        raise ManagedReplayUnavailable(
            f"Managed exits are replayed on one-minute bars only (requested resolution '{resolution}'): complete "
            "sub-minute history does not exist for the whole research period, and intrabar order is never inferred."
        )
    if str(execution_model_version) != SUPPORTED_EXECUTION_MODEL:
        raise ManagedReplayUnavailable(
            f"Unsupported execution model version '{execution_model_version}'. Supported: {SUPPORTED_EXECUTION_MODEL}."
        )


def bars_available(con: duckdb.DuckDBPyConnection, resolution: str = MANAGED_RESOLUTION) -> bool:
    """Whether the canonical bar relation for ``resolution`` exists (a read-only catalog lookup)."""
    name = "bars_1m" if str(resolution).lower() == "1m" else "bars_1s"
    row = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_schema = 'main' AND table_name = ?", [name]
    ).fetchone()
    return bool(row and row[0])


def _utc(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _setup_frame(con: duckdb.DuckDBPyConnection, ids: Sequence[str]) -> tuple[pd.DataFrame, list[str]]:
    """The requested setups from the canonical ``setups`` relation, plus the ids it does not hold."""
    columns = {c[0] for c in con.execute("SELECT * FROM setups LIMIT 0").description}
    missing = [c for c in _REQUIRED_SETUP_COLUMNS if c not in columns]
    if missing:
        raise ManagedReplayUnavailable(f"The setups relation lacks column(s) a replay needs: {', '.join(missing)}")
    frame = con.execute(
        "SELECT * FROM setups WHERE setup_id IN (SELECT unnest(?)) ORDER BY order_creation_ts, setup_id", [list(ids)]
    ).df()
    known = set(frame["setup_id"].astype(str))
    return frame, [s for s in ids if s not in known]


def _session_groups(frame: pd.DataFrame, config: ReplayConfig):
    """``(instrument, group, order times, first order time, replay boundary)`` per (session, instrument), as the stored replay groups them."""
    for (_session, instrument), group in frame.groupby(["session_date", "instrument"], sort=False):
        order_times = [_utc(ts) for ts in group["order_creation_ts"]]
        first = min(order_times)
        boundary = get_replay_session_boundary(first, exit_time=config.exit_time, tz_name=config.timezone)
        yield str(instrument).upper(), group, order_times, first, boundary


_FETCH_CHUNK = 100_000


def _window_frame(spans: Sequence[tuple[str, pd.Timestamp, pd.Timestamp]]) -> pd.DataFrame:
    """``(instrument, start, end)`` windows as a frame the bar joins read (``k`` is the window's position)."""
    return pd.DataFrame({
        "k": range(len(spans)), "instrument": [s[0] for s in spans], "s": [s[1] for s in spans], "e": [s[2] for s in spans],
    })


def _bars_by_window(con: duckdb.DuckDBPyConnection, spans: Sequence[tuple[str, pd.Timestamp, pd.Timestamp]], check_callback=None) -> list[list[BarRecord]]:
    """The one-minute bars of every ``(instrument, start, end)`` window, ``start <= ts_event < end``, in time order.

    ONE range join reads the bars once.  A query per window costs about ten milliseconds whatever the window holds (the bar view
    re-expands its parquet files every time), so a setup with a thousand trading sessions used to spend most of a run just
    opening files.  The rows, their order and their grouping are exactly those of one query per window.
    """
    out: list[list[BarRecord]] = [[] for _ in spans]
    if not spans:
        return out
    name = f"_bar_windows_{uuid.uuid4().hex[:8]}"
    con.register(name, _window_frame(spans))
    try:
        cursor = con.execute(
            f"SELECT w.k, b.ts_event, b.open, b.high, b.low, b.close, b.volume FROM {name} w JOIN bars_1m b "
            "ON b.instrument = w.instrument AND b.ts_event >= w.s AND b.ts_event < w.e ORDER BY w.k, b.ts_event"
        )
        while True:
            if check_callback:
                check_callback()
            chunk = cursor.fetchmany(_FETCH_CHUNK)
            if not chunk:
                break
            for k, ts, o, h, l, c, v in chunk:
                out[k].append(BarRecord(ts_event=pd.Timestamp(ts), open=float(o), high=float(h), low=float(l), close=float(c),
                                        volume=float(v) if v is not None else 0.0))
    finally:
        con.unregister(name)
    return out


def _last_bar_before(con: duckdb.DuckDBPyConnection, spans: Sequence[tuple[str, pd.Timestamp]]) -> list[Optional[pd.Timestamp]]:
    """For every ``(instrument, boundary)``: the timestamp of the latest bar strictly before the boundary (``None`` when none).

    One ``ASOF`` join answers it for all windows at once.  A setup is replayable exactly when this bar is at or after its order
    time, which is what the replay's ``bisect`` start index decides.
    """
    out: list[Optional[pd.Timestamp]] = [None] * len(spans)
    if not spans:
        return out
    name = f"_bar_bounds_{uuid.uuid4().hex[:8]}"
    con.register(name, _window_frame([(instrument, boundary, boundary) for instrument, boundary in spans]))
    try:
        rows = con.execute(
            f"SELECT w.k, b.ts_event FROM {name} w ASOF LEFT JOIN bars_1m b ON w.instrument = b.instrument AND w.e > b.ts_event"
        ).fetchall()
    finally:
        con.unregister(name)
    for k, ts in rows:
        out[k] = None if ts is None else _utc(ts)
    return out


class ManagedReplaySource:
    """The setups (and their bar slices) of one opportunity set, replayable under any managed policy.

    ``setup_ids`` is the matched opportunity set.  Setups the ``setups`` relation does not hold are reported in
    :attr:`unknown_ids`; setups without any bar at or after their order time replay as ``NO_DATA`` exactly as in the stored
    replay and are listed in :attr:`without_bars`.
    """

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        setup_ids: Sequence[str],
        *,
        resolution: str = MANAGED_RESOLUTION,
        config: Optional[ReplayConfig] = None,
        check_callback=None,
    ) -> None:
        require_managed_resolution(resolution)
        if not bars_available(con, resolution):
            raise ManagedReplayUnavailable(
                "Canonical one-minute bars (bars_1m) are not available in this database, so managed exits cannot be replayed."
            )
        self._check_callback = check_callback
        self.resolution = MANAGED_RESOLUTION
        self._config = config or ReplayConfig(resolution=self.resolution)
        ids = [str(s) for s in dict.fromkeys(str(s) for s in setup_ids)]
        self.requested_ids: list[str] = ids
        self._rows: dict[str, dict[str, Any]] = {}
        self._bars: dict[str, tuple[Sequence[BarRecord], int]] = {}
        self._reversed: dict[str, dict[str, Any]] = {}
        self._boundaries: dict[str, pd.Timestamp] = {}
        self.unknown_ids: list[str] = []
        self.without_bars: list[str] = []
        if ids:
            self._load(con, ids)

    # -- loading ----------------------------------------------------------------------------------------------------

    def _load(self, con: duckdb.DuckDBPyConnection, ids: Sequence[str]) -> None:
        frame, self.unknown_ids = _setup_frame(con, ids)
        windows = list(_session_groups(frame, self._config))
        bars = _bars_by_window(con, [(instrument, first, boundary) for instrument, _g, _o, first, boundary in windows], self._check_callback)
        for (instrument, group, order_times, first, boundary), records in zip(windows, bars):
            times = [b.ts_event for b in records]
            for (_, row), order_ts in zip(group.iterrows(), order_times):
                record = row.to_dict()
                setup_id = str(record["setup_id"])
                start = bisect.bisect_left(times, order_ts)
                self._rows[setup_id] = record
                self._bars[setup_id] = (records, start)
                self._boundaries[setup_id] = boundary
                if start >= len(records):
                    self.without_bars.append(setup_id)

    # -- replay -----------------------------------------------------------------------------------------------------

    @property
    def setup_ids(self) -> list[str]:
        """The setups that exist, in the order they were requested."""
        return [s for s in self.requested_ids if s in self._rows]

    def session_date_of(self, setup_id: str) -> Any:
        """The setup's session date, exactly as the ``setups`` relation holds it."""
        return self._rows[setup_id]["session_date"]

    def replay_window(self, setup_id: str) -> tuple[Sequence[BarRecord], int, pd.Timestamp]:
        """Read-only audit access: the shared bar slice, the index of the first bar at/after the order time, the boundary."""
        records, start = self._bars[setup_id]
        return records, start, self._boundaries[setup_id]

    def canonical_side_of(self, setup_id: str) -> str:
        """Canonical decision before any future fill or account-state filter."""
        return str(self._rows[setup_id]["side"]).lower()

    def validate_structural_geometry(self) -> None:
        """Reject malformed point-in-time stops before constructing counterfactuals."""
        import math
        for sid, row in self._rows.items():
            entry, stop = float(row["entry_price"]), float(row["structural_stop_price"])
            side = self.canonical_side_of(sid)
            if (side not in ("buy", "sell") or not math.isfinite(entry) or not math.isfinite(stop)
                    or (entry - stop if side == "buy" else stop - entry) < 0.25):
                raise ManagedReplayUnavailable(f"Invalid structural stop geometry for opportunity {sid}")

    def data_fingerprint(self) -> str:
        """Digest ordered replay inputs and each shared bar window once; no persistent data cache."""
        import hashlib
        import json
        digest = hashlib.sha256()
        seen = set()
        for sid in sorted(self._rows):
            if self._check_callback:
                self._check_callback()
            digest.update(json.dumps(self._rows[sid], sort_keys=True, default=str).encode())
            records, start = self._bars[sid]
            digest.update(str(start).encode())
            if id(records) not in seen:
                seen.add(id(records))
                for bar in records:
                    digest.update(repr((str(bar.ts_event), bar.open, bar.high, bar.low, bar.close, bar.volume)).encode())
        return digest.hexdigest()

    def _setup_row(self, setup_id: str, direction_mode: str) -> Mapping[str, Any]:
        row = self._rows[setup_id]
        if direction_mode != "reverse":
            return row
        reversed_row = self._reversed.get(setup_id)
        if reversed_row is None:
            reversed_row = self._reversed[setup_id] = build_reversed_trade_geometry(row)
        return reversed_row

    def outcomes(
        self,
        *,
        direction_mode: str,
        target_r: float,
        exit_management: Optional[ExitManagement],
        slippage: Any = None,
        ambiguity: Any = None,
    ) -> list[FixedROutcome]:
        """One replay outcome per known setup, in request order, for one exact (direction, target, exit, penalty).

        ``exit_management`` of ``None`` / fixed target is the plain fixed-R replay (the stored one, regenerated).
        ``ambiguity`` is the opt-in resolver of explicitly versioned sensitivity studies; ``None`` is the authoritative replay.
        """
        direction = str(direction_mode).strip().lower()
        if direction not in ("original", "reverse"):
            raise ManagedReplayUnavailable(f"direction_mode must be 'original' or 'reverse', got '{direction_mode}'")
        policy = FixedRPolicy(target_r=float(target_r), direction_mode=direction, exit_management=exit_management)
        profile = get_slippage_profile(slippage)
        out: list[FixedROutcome] = []
        for setup_id in self.setup_ids:
            if self._check_callback:
                self._check_callback()
            records, start = self._bars[setup_id]
            bars = itertools.islice(records, start, None)
            out.append(replay_setup(self._setup_row(setup_id, direction), bars, policy, self._config, slippage=profile,
                                    ambiguity=ambiguity))
        return out

    def coverage(self) -> dict[str, Any]:
        """What the bars cover, with the exact setups that have none (these replay as NO_DATA, as in the stored replay)."""
        return {
            "requested": len(self.requested_ids),
            "known": len(self._rows),
            "unknown_ids": list(self.unknown_ids),
            "with_bars": len(self._rows) - len(self.without_bars),
            "without_bars": len(self.without_bars),
            "without_bars_sample": self.without_bars[:10],
        }


def managed_bars_coverage(
    con: duckdb.DuckDBPyConnection, setup_ids: Sequence[str], resolution: str = MANAGED_RESOLUTION,
) -> dict[str, Any]:
    """Exact bar coverage of a setup set for managed replays, as a preflight: no bar is loaded into memory.

    Uses the same (session, instrument) grouping and replay boundary as :class:`ManagedReplaySource`, but asks the database ONE
    question for every group at once (the last bar before each boundary): a setup has bars exactly when that bar is at or after
    its order time, which is what the replay's ``bisect`` start index decides.  The result has the shape of
    :meth:`ManagedReplaySource.coverage` (a test pins the two against each other).
    """
    ids = [str(s) for s in dict.fromkeys(str(s) for s in setup_ids)]

    def unavailable(reason: str) -> dict[str, Any]:
        return {"available": False, "reason": reason, "requested": len(ids), "known": 0, "unknown_ids": ids[:10],
                "with_bars": 0, "without_bars": len(ids), "without_bars_sample": ids[:10]}

    if str(resolution).strip().lower() != MANAGED_RESOLUTION:
        return unavailable(f"Managed exits need one-minute bars, not '{resolution}'")
    if not bars_available(con, resolution):
        return unavailable("The canonical one-minute bars (bars_1m) are not available in this database")
    if not ids:
        return {"available": True, "reason": None, "requested": 0, "known": 0, "unknown_ids": [], "with_bars": 0,
                "without_bars": 0, "without_bars_sample": []}
    frame, unknown = _setup_frame(con, ids)
    without: list[str] = []
    windows = list(_session_groups(frame, ReplayConfig(resolution=MANAGED_RESOLUTION)))
    last_bars = _last_bar_before(con, [(instrument, boundary) for instrument, _g, _o, _first, boundary in windows])
    for (instrument, group, order_times, first, boundary), last_ts in zip(windows, last_bars):
        for setup_id, order_ts in zip(group["setup_id"], order_times):
            if last_ts is None or last_ts < order_ts:
                without.append(str(setup_id))
    return {
        "available": True, "reason": None, "requested": len(ids), "known": len(frame), "unknown_ids": unknown,
        "with_bars": len(frame) - len(without), "without_bars": len(without), "without_bars_sample": without[:10],
    }
