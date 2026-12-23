"""Compressed Sparse Row (CSR) path storage and parallel Numba parameter-grid scanning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .trailing import K_TIME, NOLOCK, bounds_admissible, bounds_continuous


@dataclass(frozen=True)
class CSRPathStore:
    """Contiguous CSR array representation of integer-tick OHLC event paths."""

    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    offsets: np.ndarray
    end_px: np.ndarray
    end_kind: np.ndarray
    risk_ticks: np.ndarray

    @property
    def n_events(self) -> int:
        return len(self.end_px)

    @property
    def n_bars(self) -> int:
        return len(self.o)


@dataclass(frozen=True)
class GridScanResult:
    """Aggregate net-R metrics across a Cartesian grid of trailing-stop parameters."""

    configs: np.ndarray
    mean_adm_lo_r: np.ndarray
    mean_adm_hi_r: np.ndarray
    mean_canon_exp_r: np.ndarray
    mean_canon_lo_r: np.ndarray
    mean_canon_hi_r: np.ndarray
    n_events: int
    n_configs: int


@njit(parallel=True, cache=True)
def _scan_kernel(
    o, h, l, c, offsets, end_px, end_kind, risk_ticks,
    stop_ticks_arr, act_ticks_arr, trail_ticks_arr, target_ticks_arr, slip,
):
    n_cfg = len(stop_ticks_arr)
    n_ev = len(end_px)
    out_adm_lo = np.zeros(n_cfg, dtype=np.float64)
    out_adm_hi = np.zeros(n_cfg, dtype=np.float64)
    out_can_exp = np.zeros(n_cfg, dtype=np.float64)
    out_can_lo = np.zeros(n_cfg, dtype=np.float64)
    out_can_hi = np.zeros(n_cfg, dtype=np.float64)

    for ci in prange(n_cfg):
        st_a = np.empty(1, dtype=np.int64)
        st_d = np.empty(1, dtype=np.int64)
        st_l = np.empty(1, dtype=np.int64)
        st_a[0] = act_ticks_arr[ci]
        st_d[0] = trail_ticks_arr[ci]
        st_l[0] = NOLOCK
        stop0 = stop_ticks_arr[ci]
        target = target_ticks_arr[ci]

        s_alo = 0.0
        s_ahi = 0.0
        s_cexp = 0.0
        s_clo = 0.0
        s_chi = 0.0
        for ei in range(n_ev):
            i0 = offsets[ei]
            i1 = offsets[ei + 1]
            n = i1 - i0
            inv_r = 1.0 / risk_ticks[ei]
            alo, _, ahi, _ = bounds_admissible(
                o[i0:i1], h[i0:i1], l[i0:i1], c[i0:i1],
                n, end_px[ei], end_kind[ei], stop0, st_a, st_d, st_l, 1, target, slip,
            )
            clo, _, _, chi, _, _, cexp, _, _, _ = bounds_continuous(
                o[i0:i1], h[i0:i1], l[i0:i1], c[i0:i1],
                n, end_px[ei], end_kind[ei], stop0, st_a, st_d, st_l, 1, target, slip,
            )
            s_alo += alo * inv_r
            s_ahi += ahi * inv_r
            s_cexp += cexp * inv_r
            s_clo += clo * inv_r
            s_chi += chi * inv_r

        inv_n = 1.0 / n_ev
        out_adm_lo[ci] = s_alo * inv_n
        out_adm_hi[ci] = s_ahi * inv_n
        out_can_exp[ci] = s_cexp * inv_n
        out_can_lo[ci] = s_clo * inv_n
        out_can_hi[ci] = s_chi * inv_n

    return out_adm_lo, out_adm_hi, out_can_exp, out_can_lo, out_can_hi


def scan_csr_grid(
    store: CSRPathStore,
    stop_ticks: np.ndarray | list[int],
    act_ticks: np.ndarray | list[int],
    trail_ticks: np.ndarray | list[int],
    target_ticks: np.ndarray | list[int],
    slip_ticks: int = 1,
) -> GridScanResult:
    """Evaluate a batch of single-stage trailing-stop configs across ``store`` in parallel."""
    st = np.asarray(stop_ticks, dtype=np.int64)
    ac = np.asarray(act_ticks, dtype=np.int64)
    tr = np.asarray(trail_ticks, dtype=np.int64)
    tg = np.asarray(target_ticks, dtype=np.int64)
    n_cfg = len(st)
    if not (len(ac) == len(tr) == len(tg) == n_cfg):
        raise ValueError("All configuration arrays must have equal length.")

    alo, ahi, cexp, clo, chi = _scan_kernel(
        store.o, store.h, store.l, store.c,
        store.offsets, store.end_px, store.end_kind, store.risk_ticks,
        st, ac, tr, tg, int(slip_ticks),
    )
    configs = np.column_stack([st, ac, tr, tg])
    return GridScanResult(
        configs=configs,
        mean_adm_lo_r=alo,
        mean_adm_hi_r=ahi,
        mean_canon_exp_r=cexp,
        mean_canon_lo_r=clo,
        mean_canon_hi_r=chi,
        n_events=store.n_events,
        n_configs=n_cfg,
    )


def generate_synthetic_tick_bars(
    n_events: int,
    n_bars: int = 30,
    ticks_per_bar: int = 20,
    risk_ticks: int = 20,
    seed: int = 0,
) -> tuple[CSRPathStore, np.ndarray, np.ndarray]:
    """Generate symmetric random-walk tick paths and aggregate them into OHLC bars.

    Returns ``(store, tick_paths, tick_offsets)`` where ``tick_paths`` holds the exact
    underlying ordered tick sequence for ground-truth comparison against OHLC bounds.
    """
    rng = np.random.default_rng(seed)
    total_bars = n_events * n_bars
    total_ticks = total_bars * ticks_per_bar

    o = np.empty(total_bars, dtype=np.int32)
    h = np.empty(total_bars, dtype=np.int32)
    l = np.empty(total_bars, dtype=np.int32)
    c = np.empty(total_bars, dtype=np.int32)
    offsets = np.arange(0, (n_events + 1) * n_bars, n_bars, dtype=np.int64)
    end_px = np.empty(n_events, dtype=np.int32)
    end_kind = np.full(n_events, K_TIME, dtype=np.int32)
    risks = np.full(n_events, int(risk_ticks), dtype=np.float64)

    tick_paths = np.empty(total_ticks, dtype=np.int32)
    tick_offsets = np.arange(0, (n_events + 1) * n_bars * ticks_per_bar, n_bars * ticks_per_bar, dtype=np.int64)

    steps = rng.choice(np.array([-1, 1], dtype=np.int32), size=(n_events, n_bars * ticks_per_bar))
    for ei in range(n_events):
        # Start each event at relative tick 0 (entry fill).
        path = np.cumsum(steps[ei], dtype=np.int32)
        path -= path[0]
        t0 = tick_offsets[ei]
        tick_paths[t0 : t0 + len(path)] = path
        bars_view = path.reshape(n_bars, ticks_per_bar)
        b0 = offsets[ei]
        o[b0 : b0 + n_bars] = bars_view[:, 0]
        h[b0 : b0 + n_bars] = bars_view.max(axis=1)
        l[b0 : b0 + n_bars] = bars_view.min(axis=1)
        c[b0 : b0 + n_bars] = bars_view[:, -1]
        end_px[ei] = path[-1]

    store = CSRPathStore(o=o, h=h, l=l, c=c, offsets=offsets, end_px=end_px, end_kind=end_kind, risk_ticks=risks)
    return store, tick_paths, tick_offsets
